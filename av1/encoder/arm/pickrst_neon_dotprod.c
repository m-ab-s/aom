/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <arm_neon.h>
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/sum_neon.h"
#include "aom_ports/mem.h"
#include "av1/common/restoration.h"

// Exact unsigned u8 dot-product Wiener stats:
//   M[i]    = sum(w*x*y_i)   - avg*(sum(w*x)   + sum(w*y_i)) + N*avg^2
//   H[i, j] = sum(w*y_i*y_j) - avg*(sum(w*y_i) + sum(w*y_j)) + N*avg^2
// where N = width * height = sum(w), and tap index is c * win + r.
// Operates directly on raw uint8_t pixels (no dgd_avg/src_avg buffers).
//
// Overflow bound for uint32x4_t vdotq_u32 accumulators:
//   One lane adds at most 4 * 255 * 255 = 260,100 per vdotq_u32 call.
//   A 128x16 tile has 8 * 16 = 128 calls -> max lane = 33,292,800 << 2^32.
//   All horizontal reductions widen to 64-bit via horizontal_long_add_u32x4 or
//   vpadalq_u32 + horizontal_add_u64x2 (never 32-bit vaddvq_u32).

#define WIENER_DOTPROD_TILE_W 128
#define WIENER_DOTPROD_TILE_H 16
#define WIENER_DOTPROD_STRIP_DS 64
#define WIENER_DOTPROD_STRIP_H 128
#define WIENER_DOTPROD_BORDER_PAD 144

static_assert(WIENER_WIN == 7 && WIENER_WIN_CHROMA == 5,
              "NEON DotProd Wiener stats assume 7x7 and 5x5 windows");
static_assert(WIENER_STATS_DOWNSAMPLE_FACTOR == 4,
              "Downsampled Wiener stats assume factor 4");
static_assert(WIENER_DOTPROD_TILE_W % 16 == 0 &&
                  WIENER_DOTPROD_STRIP_DS % 16 == 0,
              "Tile and strip widths must be multiples of 16");
static_assert(WIENER_DOTPROD_BORDER_PAD >=
                  WIENER_DOTPROD_STRIP_H + WIENER_WIN - 1,
              "Border strip buffer too small");
static_assert((WIENER_DOTPROD_TILE_W / 16) * WIENER_DOTPROD_TILE_H * 4LL * 255 *
                      255 <=
                  UINT32_MAX,
              "Tile accumulator could overflow uint32_t");

DECLARE_ALIGNED(16, static const uint8_t,
                kLaneIdx[16]) = { 0, 1, 2,  3,  4,  5,  6,  7,
                                  8, 9, 10, 11, 12, 13, 14, 15 };

static inline void accum_u64(int64_t *dst, uint32x4_t acc) {
  *dst += (int64_t)horizontal_long_add_u32x4(acc);
}

static inline void accum_scaled_u64(int64_t *dst, uint32x4_t acc,
                                    int64_t scale) {
  *dst += scale * (int64_t)horizontal_long_add_u32x4(acc);
}

// Marked AOM_NOINLINE to avoid duplicating the vectorized reduction across the
// three cold border helpers.
static AOM_NOINLINE uint64_t sum_u8_line(const uint8_t *ptr, int len) {
  const uint8x16_t ones = vdupq_n_u8(1);
  // 16384 px = 1024 vecs -> max lane 1024 * 4 * 255 = 1,044,480 << 2^32.
  const int tile_len = 16384;
  uint64x2_t sum_u64 = vdupq_n_u64(0);
  uint64_t tail = 0;
  for (int t0 = 0; t0 < len; t0 += tile_len) {
    const int n = AOMMIN(tile_len, len - t0);
    const int vec_n = n & ~15;
    const uint8_t *p = ptr + t0;
    uint32x4_t acc = vdupq_n_u32(0);
    for (int i = 0; i < vec_n; i += 16) {
      acc = vdotq_u32(acc, vld1q_u8(p + i), ones);
    }
    sum_u64 = vpadalq_u32(sum_u64, acc);
    for (int i = vec_n; i < n; ++i) {
      tail += p[i];
    }
  }
  return horizontal_add_u64x2(sum_u64) + tail;
}

// Marked AOM_NOINLINE to keep the main dispatcher compact while preserving a
// tight vdotq_u32 + vpadalq_u32 row scan.
// Per-row lane bound: (width / 16) * 4 * 255 (<= 4,177,920 at width <= 65536).
static AOM_NOINLINE uint8_t find_average_neon_dotprod(const uint8_t *src,
                                                      int src_stride, int width,
                                                      int height) {
  assert(width > 0 && height > 0);
  const uint8x16_t ones = vdupq_n_u8(1);
  const int vec_w = width & ~15;
  uint64x2_t total_vec = vdupq_n_u64(0);
  uint64_t total_tail = 0;

  for (int y = 0; y < height; ++y) {
    const uint8_t *row = src + (ptrdiff_t)y * src_stride;
    uint32x4_t acc = vdupq_n_u32(0);
    for (int x = 0; x < vec_w; x += 16) {
      acc = vdotq_u32(acc, vld1q_u8(row + x), ones);
    }
    total_vec = vpadalq_u32(total_vec, acc);
    for (int x = vec_w; x < width; ++x) {
      total_tail += row[x];
    }
  }
  const uint64_t sum = horizontal_add_u64x2(total_vec) + total_tail;
  return (uint8_t)(sum / ((uint64_t)width * (uint64_t)height));
}

// Handles the rightmost rem = (width & 15) columns without out-of-bounds reads.
// Marked AOM_NOINLINE so the four hot full-vector area tile kernels stay
// compact and free of tail-buffer stack spills.
static AOM_NOINLINE void area_tail_u8(const uint8_t *dgd_win, int dgd_stride,
                                      const uint8_t *src_start, int src_stride,
                                      int rem, int n_rows, int row_step,
                                      int scale, int win, bool is_2d,
                                      int64_t *M, int64_t *H, int64_t *sumX,
                                      int64_t sumY0[WIENER_WIN]) {
  assert(rem > 0 && rem < 16);
  assert(n_rows > 0 && row_step > 0);
  assert(!is_2d || scale == 1);
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  const int w2 = win * win;
  const int d_len = rem + win - 1;
  const int64_t scale64 = (int64_t)scale;
  const uint8x16_t ones = vdupq_n_u8(1);
  const uint32x4_t zero32 = vdupq_n_u32(0);
  const uint8x16_t mask =
      vcltq_u8(vld1q_u8(kLaneIdx), vdupq_n_u8((uint8_t)rem));
  DECLARE_ALIGNED(16, uint8_t, s_buf[16]);
  DECLARE_ALIGNED(16, uint8_t, d_buf[WIENER_WIN][32]);
  uint8x16_t d0[WIENER_WIN];

  memset(s_buf, 0, sizeof(s_buf));
  memset(d_buf, 0, sizeof(d_buf));
  for (int r = 0; r < WIENER_WIN; ++r) d0[r] = vdupq_n_u8(0);

  for (int y = 0; y < n_rows; ++y) {
    const ptrdiff_t row_off = (ptrdiff_t)y * row_step;
    const uint8_t *d_base = dgd_win + row_off * dgd_stride;
    const uint8_t *s_row = src_start + row_off * src_stride;
    for (int i = 0; i < rem; ++i) s_buf[i] = s_row[i];
    const uint8x16_t s = vld1q_u8(s_buf);
    accum_scaled_u64(sumX, vdotq_u32(zero32, s, ones), scale64);

    for (int r = 0; r < win; ++r) {
      const uint8_t *dr = d_base + (ptrdiff_t)r * dgd_stride;
      for (int i = 0; i < d_len; ++i) d_buf[r][i] = dr[i];
      d0[r] = vandq_u8(vld1q_u8(d_buf[r]), mask);
      if (!is_2d || r == 0) {
        accum_scaled_u64(&sumY0[r], vdotq_u32(zero32, d0[r], ones), scale64);
      }
      for (int c = 0; c < win; ++c) {
        accum_scaled_u64(&M[c * win + r],
                         vdotq_u32(zero32, s, vld1q_u8(d_buf[r] + c)), scale64);
      }
    }

    if (is_2d) {
      // Top row: H[(0, 0), (c1, r1)].
      for (int r1 = 0; r1 < win; ++r1) {
        for (int c1 = 0; c1 < win; ++c1) {
          accum_u64(&H[c1 * win + r1],
                    vdotq_u32(zero32, d0[0], vld1q_u8(d_buf[r1] + c1)));
        }
      }
      // Left column: H[(0, r0), (c1, 0)] for r0 >= 1, c1 >= 1.
      for (int r0 = 1; r0 < win; ++r0) {
        for (int c1 = 1; c1 < win; ++c1) {
          accum_u64(&H[r0 * w2 + c1 * win],
                    vdotq_u32(zero32, d0[r0], vld1q_u8(d_buf[0] + c1)));
        }
      }
    } else {
      // All col0 = 0 upper-triangle entries: H[(0, r0), (c1, r1)].
      for (int r0 = 0; r0 < win; ++r0) {
        for (int c1 = 0; c1 < win; ++c1) {
          const int r1_start = (c1 == 0) ? r0 : 0;
          for (int r1 = r1_start; r1 < win; ++r1) {
            accum_scaled_u64(
                &H[r0 * w2 + c1 * win + r1],
                vdotq_u32(zero32, d0[r0], vld1q_u8(d_buf[r1] + c1)), scale64);
          }
        }
      }
    }
  }
}

// =============================================================================
// Downsampled path (ds = 1, WIENER_STATS_DOWNSAMPLE_FACTOR == 4):
// 1D horizontal shift-invariance. Computes col0 = 0 entries + M in tiled area
// kernels and derives col0 > 0 entries from left/right column borders.
// =============================================================================

// Processes one L1-sized tile (n_x <= 128, multiple of 16; n_y <= 16).
// Marked AOM_NOINLINE to isolate register allocation and prevent the compiler
// from 8x-peeling the inner 16-px/iter vdotq_u32 loops.
static AOM_NOINLINE void area_ds_win5_tile(
    const uint8_t *dgd_win, ptrdiff_t dgd_stride, const uint8_t *src_start,
    ptrdiff_t src_stride, int n_x, int n_y, int64_t scale64,
    int64_t *restrict M, int64_t *restrict H, int64_t *restrict sumX,
    int64_t *restrict sumY0) {
  assert(n_x > 0 && n_x <= WIENER_DOTPROD_TILE_W && (n_x & 15) == 0);
  assert(n_y > 0 && n_y <= WIENER_DOTPROD_TILE_H);
  const int win = WIENER_WIN_CHROMA;
  const int w2 = win * win;
  const uint8x16_t ones = vdupq_n_u8(1);

  // Pass 0: c1 = 0 upper triangle (15 accs) + sumY0[0..4] (5 accs).
  {
    uint32x4_t h[15];
    uint32x4_t sy[5];
    for (int i = 0; i < 15; ++i) h[i] = vdupq_n_u32(0);
    for (int r = 0; r < 5; ++r) sy[r] = vdupq_n_u32(0);

    int y = 0;
    do {
      const uint8_t *d_base =
          dgd_win +
          (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y) * dgd_stride;
      int x = 0;
      do {
        const uint8_t *dx = d_base + x;
        const uint8x16_t d0 = vld1q_u8(dx);
        const uint8x16_t d1 = vld1q_u8(dx + dgd_stride);
        const uint8x16_t d2 = vld1q_u8(dx + 2 * dgd_stride);
        const uint8x16_t d3 = vld1q_u8(dx + 3 * dgd_stride);
        const uint8x16_t d4 = vld1q_u8(dx + 4 * dgd_stride);
        sy[0] = vdotq_u32(sy[0], d0, ones);
        sy[1] = vdotq_u32(sy[1], d1, ones);
        sy[2] = vdotq_u32(sy[2], d2, ones);
        sy[3] = vdotq_u32(sy[3], d3, ones);
        sy[4] = vdotq_u32(sy[4], d4, ones);
        h[0] = vdotq_u32(h[0], d0, d0);
        h[1] = vdotq_u32(h[1], d0, d1);
        h[2] = vdotq_u32(h[2], d0, d2);
        h[3] = vdotq_u32(h[3], d0, d3);
        h[4] = vdotq_u32(h[4], d0, d4);
        h[5] = vdotq_u32(h[5], d1, d1);
        h[6] = vdotq_u32(h[6], d1, d2);
        h[7] = vdotq_u32(h[7], d1, d3);
        h[8] = vdotq_u32(h[8], d1, d4);
        h[9] = vdotq_u32(h[9], d2, d2);
        h[10] = vdotq_u32(h[10], d2, d3);
        h[11] = vdotq_u32(h[11], d2, d4);
        h[12] = vdotq_u32(h[12], d3, d3);
        h[13] = vdotq_u32(h[13], d3, d4);
        h[14] = vdotq_u32(h[14], d4, d4);
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    int idx = 0;
    for (int r0 = 0; r0 < 5; ++r0) {
      accum_scaled_u64(&sumY0[r0], sy[r0], scale64);
      for (int r1 = r0; r1 < 5; ++r1) {
        accum_scaled_u64(&H[r0 * w2 + r1], h[idx++], scale64);
      }
    }
  }

  // Pass 1: H[(0, 0..4), (1..4, r1)] for each r1 = 0..4 (20 accs).
  for (int r1 = 0; r1 < 5; ++r1) {
    uint32x4_t acc[5][4];
    for (int r0 = 0; r0 < 5; ++r0) {
      for (int c = 0; c < 4; ++c) acc[r0][c] = vdupq_n_u32(0);
    }
    int y = 0;
    do {
      const uint8_t *d_base =
          dgd_win +
          (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y) * dgd_stride;
      const uint8_t *d_r1 = d_base + r1 * dgd_stride;
      int x = 0;
      do {
        const uint8x16_t b1 = vld1q_u8(d_r1 + x + 1);
        const uint8x16_t b2 = vld1q_u8(d_r1 + x + 2);
        const uint8x16_t b3 = vld1q_u8(d_r1 + x + 3);
        const uint8x16_t b4 = vld1q_u8(d_r1 + x + 4);
        for (int r0 = 0; r0 < 5; ++r0) {
          const uint8x16_t a = vld1q_u8(d_base + r0 * dgd_stride + x);
          acc[r0][0] = vdotq_u32(acc[r0][0], a, b1);
          acc[r0][1] = vdotq_u32(acc[r0][1], a, b2);
          acc[r0][2] = vdotq_u32(acc[r0][2], a, b3);
          acc[r0][3] = vdotq_u32(acc[r0][3], a, b4);
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    for (int r0 = 0; r0 < 5; ++r0) {
      for (int c = 0; c < 4; ++c) {
        accum_scaled_u64(&H[r0 * w2 + (c + 1) * win + r1], acc[r0][c], scale64);
      }
    }
  }

  // Pass 2a: M[0..4][0..2] (15 accs) + sumX (1 acc).
  {
    uint32x4_t m[3][5];
    uint32x4_t sx = vdupq_n_u32(0);
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 5; ++c) m[r][c] = vdupq_n_u32(0);
    }
    int y = 0;
    do {
      const ptrdiff_t row_y = (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y);
      const uint8_t *d_base = dgd_win + row_y * dgd_stride;
      const uint8_t *s_row = src_start + row_y * src_stride;
      int x = 0;
      do {
        const uint8x16_t s = vld1q_u8(s_row + x);
        sx = vdotq_u32(sx, s, ones);
        for (int r = 0; r < 3; ++r) {
          const uint8_t *dr = d_base + r * dgd_stride + x;
          for (int c = 0; c < 5; ++c) {
            m[r][c] = vdotq_u32(m[r][c], s, vld1q_u8(dr + c));
          }
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    accum_scaled_u64(sumX, sx, scale64);
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 5; ++c) {
        accum_scaled_u64(&M[c * win + r], m[r][c], scale64);
      }
    }
  }

  // Pass 2b: M[0..4][3..4] (10 accs).
  {
    uint32x4_t m[2][5];
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 5; ++c) m[r][c] = vdupq_n_u32(0);
    }
    int y = 0;
    do {
      const ptrdiff_t row_y = (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y);
      const uint8_t *d_base = dgd_win + row_y * dgd_stride;
      const uint8_t *s_row = src_start + row_y * src_stride;
      int x = 0;
      do {
        const uint8x16_t s = vld1q_u8(s_row + x);
        for (int r = 0; r < 2; ++r) {
          const uint8_t *dr = d_base + (r + 3) * dgd_stride + x;
          for (int c = 0; c < 5; ++c) {
            m[r][c] = vdotq_u32(m[r][c], s, vld1q_u8(dr + c));
          }
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 5; ++c) {
        accum_scaled_u64(&M[c * win + (r + 3)], m[r][c], scale64);
      }
    }
  }
}

// Processes one L1-sized tile (n_x <= 128, multiple of 16; n_y <= 16).
// Marked AOM_NOINLINE to isolate register allocation and prevent 8x peeling.
static AOM_NOINLINE void area_ds_win7_tile(
    const uint8_t *dgd_win, ptrdiff_t dgd_stride, const uint8_t *src_start,
    ptrdiff_t src_stride, int n_x, int n_y, int64_t scale64,
    int64_t *restrict M, int64_t *restrict H, int64_t *restrict sumX,
    int64_t *restrict sumY0) {
  assert(n_x > 0 && n_x <= WIENER_DOTPROD_TILE_W && (n_x & 15) == 0);
  assert(n_y > 0 && n_y <= WIENER_DOTPROD_TILE_H);
  const int win = WIENER_WIN;
  const int w2 = win * win;
  const uint8x16_t ones = vdupq_n_u8(1);

  // Pass 0a: c1 = 0, r0 = 0..2 upper triangle (7 + 6 + 5 = 18 accs).
  {
    uint32x4_t h[18];
    for (int i = 0; i < 18; ++i) h[i] = vdupq_n_u32(0);

    int y = 0;
    do {
      const uint8_t *d_base =
          dgd_win +
          (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y) * dgd_stride;
      int x = 0;
      do {
        const uint8_t *dx = d_base + x;
        const uint8x16_t d0 = vld1q_u8(dx);
        const uint8x16_t d1 = vld1q_u8(dx + dgd_stride);
        const uint8x16_t d2 = vld1q_u8(dx + 2 * dgd_stride);
        const uint8x16_t d3 = vld1q_u8(dx + 3 * dgd_stride);
        const uint8x16_t d4 = vld1q_u8(dx + 4 * dgd_stride);
        const uint8x16_t d5 = vld1q_u8(dx + 5 * dgd_stride);
        const uint8x16_t d6 = vld1q_u8(dx + 6 * dgd_stride);
        h[0] = vdotq_u32(h[0], d0, d0);
        h[1] = vdotq_u32(h[1], d0, d1);
        h[2] = vdotq_u32(h[2], d0, d2);
        h[3] = vdotq_u32(h[3], d0, d3);
        h[4] = vdotq_u32(h[4], d0, d4);
        h[5] = vdotq_u32(h[5], d0, d5);
        h[6] = vdotq_u32(h[6], d0, d6);
        h[7] = vdotq_u32(h[7], d1, d1);
        h[8] = vdotq_u32(h[8], d1, d2);
        h[9] = vdotq_u32(h[9], d1, d3);
        h[10] = vdotq_u32(h[10], d1, d4);
        h[11] = vdotq_u32(h[11], d1, d5);
        h[12] = vdotq_u32(h[12], d1, d6);
        h[13] = vdotq_u32(h[13], d2, d2);
        h[14] = vdotq_u32(h[14], d2, d3);
        h[15] = vdotq_u32(h[15], d2, d4);
        h[16] = vdotq_u32(h[16], d2, d5);
        h[17] = vdotq_u32(h[17], d2, d6);
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    int idx = 0;
    for (int r0 = 0; r0 < 3; ++r0) {
      for (int r1 = r0; r1 < 7; ++r1) {
        accum_scaled_u64(&H[r0 * w2 + r1], h[idx++], scale64);
      }
    }
  }

  // Pass 0b: c1 = 0, r0 = 3..6 (10 accs) + sumY0[0..6] (7) + sumX (1).
  {
    uint32x4_t h[10];
    uint32x4_t sy[7];
    uint32x4_t sx = vdupq_n_u32(0);
    for (int i = 0; i < 10; ++i) h[i] = vdupq_n_u32(0);
    for (int r = 0; r < 7; ++r) sy[r] = vdupq_n_u32(0);

    int y = 0;
    do {
      const ptrdiff_t row_y = (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y);
      const uint8_t *d_base = dgd_win + row_y * dgd_stride;
      const uint8_t *s_row = src_start + row_y * src_stride;
      int x = 0;
      do {
        const uint8_t *dx = d_base + x;
        sx = vdotq_u32(sx, vld1q_u8(s_row + x), ones);
        sy[0] = vdotq_u32(sy[0], vld1q_u8(dx), ones);
        sy[1] = vdotq_u32(sy[1], vld1q_u8(dx + dgd_stride), ones);
        sy[2] = vdotq_u32(sy[2], vld1q_u8(dx + 2 * dgd_stride), ones);
        const uint8x16_t d3 = vld1q_u8(dx + 3 * dgd_stride);
        const uint8x16_t d4 = vld1q_u8(dx + 4 * dgd_stride);
        const uint8x16_t d5 = vld1q_u8(dx + 5 * dgd_stride);
        const uint8x16_t d6 = vld1q_u8(dx + 6 * dgd_stride);
        sy[3] = vdotq_u32(sy[3], d3, ones);
        sy[4] = vdotq_u32(sy[4], d4, ones);
        sy[5] = vdotq_u32(sy[5], d5, ones);
        sy[6] = vdotq_u32(sy[6], d6, ones);
        h[0] = vdotq_u32(h[0], d3, d3);
        h[1] = vdotq_u32(h[1], d3, d4);
        h[2] = vdotq_u32(h[2], d3, d5);
        h[3] = vdotq_u32(h[3], d3, d6);
        h[4] = vdotq_u32(h[4], d4, d4);
        h[5] = vdotq_u32(h[5], d4, d5);
        h[6] = vdotq_u32(h[6], d4, d6);
        h[7] = vdotq_u32(h[7], d5, d5);
        h[8] = vdotq_u32(h[8], d5, d6);
        h[9] = vdotq_u32(h[9], d6, d6);
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    accum_scaled_u64(sumX, sx, scale64);
    for (int r = 0; r < 7; ++r) accum_scaled_u64(&sumY0[r], sy[r], scale64);
    int idx = 0;
    for (int r0 = 3; r0 < 7; ++r0) {
      for (int r1 = r0; r1 < 7; ++r1) {
        accum_scaled_u64(&H[r0 * w2 + r1], h[idx++], scale64);
      }
    }
  }

  // Pass 1: for each r1 = 0..6, compute H[(0, 0..6), (1..6, r1)] + M[0..6][r1].
  for (int r1 = 0; r1 < 7; ++r1) {
    // r0 = 0..2 and r0 = 3..5 (18 accs each).
    for (int r0_base = 0; r0_base < 6; r0_base += 3) {
      uint32x4_t acc[3][6];
      for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < 6; ++c) acc[i][c] = vdupq_n_u32(0);
      }
      int y = 0;
      do {
        const uint8_t *d_base =
            dgd_win +
            (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y) * dgd_stride;
        const uint8_t *d_r1 = d_base + r1 * dgd_stride;
        int x = 0;
        do {
          const uint8x16_t b1 = vld1q_u8(d_r1 + x + 1);
          const uint8x16_t b2 = vld1q_u8(d_r1 + x + 2);
          const uint8x16_t b3 = vld1q_u8(d_r1 + x + 3);
          const uint8x16_t b4 = vld1q_u8(d_r1 + x + 4);
          const uint8x16_t b5 = vld1q_u8(d_r1 + x + 5);
          const uint8x16_t b6 = vld1q_u8(d_r1 + x + 6);
          for (int i = 0; i < 3; ++i) {
            const uint8x16_t a =
                vld1q_u8(d_base + (r0_base + i) * dgd_stride + x);
            acc[i][0] = vdotq_u32(acc[i][0], a, b1);
            acc[i][1] = vdotq_u32(acc[i][1], a, b2);
            acc[i][2] = vdotq_u32(acc[i][2], a, b3);
            acc[i][3] = vdotq_u32(acc[i][3], a, b4);
            acc[i][4] = vdotq_u32(acc[i][4], a, b5);
            acc[i][5] = vdotq_u32(acc[i][5], a, b6);
          }
          x += 16;
        } while (x < n_x);
      } while (++y < n_y);

      for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < 6; ++c) {
          accum_scaled_u64(&H[(r0_base + i) * w2 + (c + 1) * win + r1],
                           acc[i][c], scale64);
        }
      }
    }

    // r0 = 6 (6 accs) + M[0..6][r1] (7 accs).
    {
      uint32x4_t acc[6];
      uint32x4_t m[7];
      for (int c = 0; c < 6; ++c) acc[c] = vdupq_n_u32(0);
      for (int c = 0; c < 7; ++c) m[c] = vdupq_n_u32(0);

      int y = 0;
      do {
        const ptrdiff_t row_y = (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y);
        const uint8_t *d_base = dgd_win + row_y * dgd_stride;
        const uint8_t *d_r1 = d_base + r1 * dgd_stride;
        const uint8_t *d_r6 = d_base + 6 * dgd_stride;
        const uint8_t *s_row = src_start + row_y * src_stride;
        int x = 0;
        do {
          const uint8x16_t a = vld1q_u8(d_r6 + x);
          const uint8x16_t s = vld1q_u8(s_row + x);
          m[0] = vdotq_u32(m[0], s, vld1q_u8(d_r1 + x));
          for (int c = 1; c < 7; ++c) {
            const uint8x16_t bc = vld1q_u8(d_r1 + x + c);
            acc[c - 1] = vdotq_u32(acc[c - 1], a, bc);
            m[c] = vdotq_u32(m[c], s, bc);
          }
          x += 16;
        } while (x < n_x);
      } while (++y < n_y);

      for (int c = 0; c < 6; ++c) {
        accum_scaled_u64(&H[6 * w2 + (c + 1) * win + r1], acc[c], scale64);
      }
      for (int c = 0; c < 7; ++c) {
        accum_scaled_u64(&M[c * win + r1], m[c], scale64);
      }
    }
  }
}

// Marked AOM_NOINLINE so full-row and tail-row downsampled passes share one
// tiling dispatcher without inflating the caller frame.
static AOM_NOINLINE void dispatch_area_ds(
    int win, const uint8_t *dgd_win, int dgd_stride, const uint8_t *src_start,
    int src_stride, int width, int n_rows, int scale, int64_t *M, int64_t *H,
    int64_t *sumX, int64_t sumY0[WIENER_WIN]) {
  const int rem = width & 15;
  const int vec_w = width - rem;
  if (vec_w > 0) {
    for (int y0 = 0; y0 < n_rows; y0 += WIENER_DOTPROD_TILE_H) {
      const int n_y = AOMMIN(WIENER_DOTPROD_TILE_H, n_rows - y0);
      const ptrdiff_t row_y = (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y0);
      for (int x0 = 0; x0 < vec_w; x0 += WIENER_DOTPROD_TILE_W) {
        const int n_x = AOMMIN(WIENER_DOTPROD_TILE_W, vec_w - x0);
        const uint8_t *d_tile = dgd_win + row_y * dgd_stride + x0;
        const uint8_t *s_tile = src_start + row_y * src_stride + x0;
        if (win == WIENER_WIN) {
          area_ds_win7_tile(d_tile, dgd_stride, s_tile, src_stride, n_x, n_y,
                            scale, M, H, sumX, sumY0);
        } else {
          area_ds_win5_tile(d_tile, dgd_stride, s_tile, src_stride, n_x, n_y,
                            scale, M, H, sumX, sumY0);
        }
      }
    }
  }
  if (rem > 0) {
    area_tail_u8(dgd_win + vec_w, dgd_stride, src_start + vec_w, src_stride,
                 rem, n_rows, WIENER_STATS_DOWNSAMPLE_FACTOR, scale, win, false,
                 M, H, sumX, sumY0);
  }
}

// Prefix-sums horizontal column-shift deltas from col0 = 0 across col0 > 0.
// Marked AOM_NOINLINE so hborder_ds and hborder_2d share one compact copy.
static AOM_NOINLINE void propagate_hborder(
    int win, int64_t *restrict H, int64_t sumY[WIENER_WIN][WIENER_WIN]) {
  const int w2 = win * win;
  for (int c = 0; c < win - 1; ++c) {
    for (int r = 0; r < win; ++r) {
      sumY[c + 1][r] += sumY[c][r];
    }
  }
  for (int c0 = 0; c0 < win - 1; ++c0) {
    for (int c1 = c0; c1 < win - 1; ++c1) {
      for (int r0 = 0; r0 < win; ++r0) {
        const int r1_start = (c0 == c1) ? r0 : 0;
        const int src_row = c0 * win + r0;
        const int dst_row = (c0 + 1) * win + r0;
        for (int r1 = r1_start; r1 < win; ++r1) {
          const int src_col = c1 * win + r1;
          const int dst_col = (c1 + 1) * win + r1;
          H[dst_row * w2 + dst_col] += H[src_row * w2 + src_col];
        }
      }
    }
  }
}

// Marked AOM_NOINLINE to prevent duplicating the border loop for left/right
// edges and to keep stack usage minimal.
static AOM_NOINLINE void hborder_ds_side(
    const uint8_t *base, ptrdiff_t dgd_stride, int n_strip, int win,
    int64_t scale64,
    uint8_t buf[WIENER_WIN - 1][WIENER_WIN][WIENER_DOTPROD_STRIP_DS],
    int64_t *restrict H, int64_t sumY[WIENER_WIN][WIENER_WIN]) {
  assert(n_strip > 0 && n_strip <= WIENER_DOTPROD_STRIP_DS);
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  // Bound win and n_strip for release (-DNDEBUG) GCC -Wstringop-overflow.
  win = (win == WIENER_WIN) ? WIENER_WIN : WIENER_WIN_CHROMA;
  n_strip = AOMMAX(n_strip, 1);
  n_strip = AOMMIN(n_strip, WIENER_DOTPROD_STRIP_DS);
  const int n_pad = (n_strip + 15) & ~15;
  const int w2 = win * win;
  const uint8x16_t zero8 = vdupq_n_u8(0);
  for (int c = 0; c < win - 1; ++c) {
    for (int r = 0; r < win; ++r) {
      vst1q_u8(&buf[c][r][n_pad - 16], zero8);
    }
  }
  for (int k = 0; k < n_strip; ++k) {
    const uint8_t *row =
        base + (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * k) * dgd_stride;
    for (int r = 0; r < win; ++r) {
      const uint8_t *dr = row + r * dgd_stride;
      for (int c = 0; c < win - 1; ++c) buf[c][r][k] = dr[c];
    }
  }
  for (int c = 0; c < win - 1; ++c) {
    for (int r = 0; r < win; ++r) {
      sumY[c + 1][r] += scale64 * (int64_t)sum_u8_line(buf[c][r], n_pad);
    }
  }
  for (int c0 = 0; c0 < win - 1; ++c0) {
    for (int c1 = c0; c1 < win - 1; ++c1) {
      for (int r0 = 0; r0 < win; ++r0) {
        const uint8_t *a_ptr = buf[c0][r0];
        uint64_t dots[WIENER_WIN] = { 0 };
        if (win == WIENER_WIN) {
          uint32x4_t acc[WIENER_WIN];
          for (int r1 = 0; r1 < WIENER_WIN; ++r1) acc[r1] = vdupq_n_u32(0);
          for (int k = 0; k < n_pad; k += 16) {
            const uint8x16_t a = vld1q_u8(a_ptr + k);
            for (int r1 = 0; r1 < WIENER_WIN; ++r1) {
              acc[r1] = vdotq_u32(acc[r1], a, vld1q_u8(buf[c1][r1] + k));
            }
          }
          for (int r1 = 0; r1 < WIENER_WIN; ++r1) {
            dots[r1] = horizontal_long_add_u32x4(acc[r1]);
          }
        } else {
          uint32x4_t acc[WIENER_WIN_CHROMA];
          for (int r1 = 0; r1 < WIENER_WIN_CHROMA; ++r1) {
            acc[r1] = vdupq_n_u32(0);
          }
          for (int k = 0; k < n_pad; k += 16) {
            const uint8x16_t a = vld1q_u8(a_ptr + k);
            for (int r1 = 0; r1 < WIENER_WIN_CHROMA; ++r1) {
              acc[r1] = vdotq_u32(acc[r1], a, vld1q_u8(buf[c1][r1] + k));
            }
          }
          for (int r1 = 0; r1 < WIENER_WIN_CHROMA; ++r1) {
            dots[r1] = horizontal_long_add_u32x4(acc[r1]);
          }
        }
        const int r1_start = (c0 == c1) ? r0 : 0;
        const int row_idx = (c0 + 1) * win + r0;
        const int col_base = (c1 + 1) * win;
        for (int r1 = r1_start; r1 < win; ++r1) {
          H[row_idx * w2 + col_base + r1] += scale64 * (int64_t)dots[r1];
        }
      }
    }
  }
}

// Marked AOM_NOINLINE to isolate the 2.6 KiB strip buffer from the caller.
static AOM_NOINLINE void hborder_ds(const uint8_t *dgd_win, int dgd_stride,
                                    int width, int full_rows, int tail_weight,
                                    int win, int64_t *H,
                                    int64_t sumY[WIENER_WIN][WIENER_WIN]) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  const int w2 = win * win;
  DECLARE_ALIGNED(16, uint8_t,
                  buf[WIENER_WIN - 1][WIENER_WIN][WIENER_DOTPROD_STRIP_DS]);

  for (int y0 = 0; y0 < full_rows; y0 += WIENER_DOTPROD_STRIP_DS) {
    const int n_strip = AOMMIN(WIENER_DOTPROD_STRIP_DS, full_rows - y0);
    const uint8_t *row_l =
        dgd_win + (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * y0) * dgd_stride;
    hborder_ds_side(row_l + width, dgd_stride, n_strip, win,
                    WIENER_STATS_DOWNSAMPLE_FACTOR, buf, H, sumY);
    hborder_ds_side(row_l, dgd_stride, n_strip, win,
                    -WIENER_STATS_DOWNSAMPLE_FACTOR, buf, H, sumY);
  }

  if (tail_weight > 0) {
    const int64_t tail_weight64 = (int64_t)tail_weight;
    const uint8_t *row_l =
        dgd_win +
        (ptrdiff_t)(WIENER_STATS_DOWNSAMPLE_FACTOR * full_rows) * dgd_stride;
    const uint8_t *row_r = row_l + width;
    for (int c = 0; c < win - 1; ++c) {
      for (int r = 0; r < win; ++r) {
        const ptrdiff_t off = (ptrdiff_t)r * dgd_stride + c;
        sumY[c + 1][r] +=
            tail_weight64 * ((int64_t)row_r[off] - (int64_t)row_l[off]);
      }
    }
    for (int c0 = 0; c0 < win - 1; ++c0) {
      for (int c1 = c0; c1 < win - 1; ++c1) {
        for (int r0 = 0; r0 < win; ++r0) {
          const ptrdiff_t off0 = (ptrdiff_t)r0 * dgd_stride + c0;
          const int64_t left0 = row_l[off0];
          const int64_t right0 = row_r[off0];
          const int r1_start = (c0 == c1) ? r0 : 0;
          const int row_idx = (c0 + 1) * win + r0;
          const int col_base = (c1 + 1) * win;
          for (int r1 = r1_start; r1 < win; ++r1) {
            const ptrdiff_t off1 = (ptrdiff_t)r1 * dgd_stride + c1;
            H[row_idx * w2 + col_base + r1] +=
                tail_weight64 *
                (right0 * (int64_t)row_r[off1] - left0 * (int64_t)row_l[off1]);
          }
        }
      }
    }
  }

  propagate_hborder(win, H, sumY);
}

// =============================================================================
// Full-resolution path (ds = 0):
// 2D shift-invariance (area pass -> vertical border -> horizontal border).
// Average is derived directly from sumY[hw][hw] without a separate scan.
// =============================================================================

// Processes one L1-sized tile (n_x <= 128, multiple of 16; n_y <= 16).
// Marked AOM_NOINLINE to isolate register allocation and prevent 8x peeling.
static AOM_NOINLINE void area_2d_win5_tile(
    const uint8_t *dgd_win, ptrdiff_t dgd_stride, const uint8_t *src_start,
    ptrdiff_t src_stride, int n_x, int n_y, int64_t *restrict M,
    int64_t *restrict H, int64_t *restrict sumX, int64_t *restrict sumY00) {
  assert(n_x > 0 && n_x <= WIENER_DOTPROD_TILE_W && (n_x & 15) == 0);
  assert(n_y > 0 && n_y <= WIENER_DOTPROD_TILE_H);
  const int win = WIENER_WIN_CHROMA;
  const int w2 = win * win;
  const uint8x16_t ones = vdupq_n_u8(1);

  // r = 0: M[0..4][0], Top[0..4][0], sumX, sumY00 (12 accs).
  {
    uint32x4_t m[5], top[5];
    uint32x4_t sx = vdupq_n_u32(0);
    uint32x4_t sy00 = vdupq_n_u32(0);
    for (int c = 0; c < 5; ++c) {
      m[c] = vdupq_n_u32(0);
      top[c] = vdupq_n_u32(0);
    }
    int y = 0;
    do {
      const uint8_t *d0 = dgd_win + y * dgd_stride;
      const uint8_t *s_row = src_start + y * src_stride;
      int x = 0;
      do {
        const uint8x16_t s = vld1q_u8(s_row + x);
        const uint8x16_t d00 = vld1q_u8(d0 + x);
        sx = vdotq_u32(sx, s, ones);
        sy00 = vdotq_u32(sy00, d00, ones);
        m[0] = vdotq_u32(m[0], s, d00);
        top[0] = vdotq_u32(top[0], d00, d00);
        for (int c = 1; c < 5; ++c) {
          const uint8x16_t dc = vld1q_u8(d0 + x + c);
          m[c] = vdotq_u32(m[c], s, dc);
          top[c] = vdotq_u32(top[c], d00, dc);
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    accum_u64(sumX, sx);
    accum_u64(sumY00, sy00);
    for (int c = 0; c < 5; ++c) {
      accum_u64(&M[c * win], m[c]);
      accum_u64(&H[c * win], top[c]);
    }
  }

  // r = 1..4 in pairs (r = 1,2 and r = 3,4): 20 accs each.
  for (int r_base = 1; r_base < 5; r_base += 2) {
    uint32x4_t m[2][5], top[2][5];
    for (int i = 0; i < 2; ++i) {
      for (int c = 0; c < 5; ++c) {
        m[i][c] = vdupq_n_u32(0);
        top[i][c] = vdupq_n_u32(0);
      }
    }
    int y = 0;
    do {
      const uint8_t *d0 = dgd_win + y * dgd_stride;
      const uint8_t *s_row = src_start + y * src_stride;
      int x = 0;
      do {
        const uint8x16_t s = vld1q_u8(s_row + x);
        const uint8x16_t d00 = vld1q_u8(d0 + x);
        for (int i = 0; i < 2; ++i) {
          const uint8_t *dr = d0 + (r_base + i) * dgd_stride + x;
          for (int c = 0; c < 5; ++c) {
            const uint8x16_t dc = vld1q_u8(dr + c);
            m[i][c] = vdotq_u32(m[i][c], s, dc);
            top[i][c] = vdotq_u32(top[i][c], d00, dc);
          }
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    for (int i = 0; i < 2; ++i) {
      for (int c = 0; c < 5; ++c) {
        accum_u64(&M[c * win + (r_base + i)], m[i][c]);
        accum_u64(&H[c * win + (r_base + i)], top[i][c]);
      }
    }
  }

  // Left[1..4][1..4]: H[(0, r0), (c1, 0)] (16 accs).
  {
    uint32x4_t left[4][4];
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) left[r][c] = vdupq_n_u32(0);
    }
    int y = 0;
    do {
      const uint8_t *d0 = dgd_win + y * dgd_stride;
      int x = 0;
      do {
        const uint8x16_t b1 = vld1q_u8(d0 + x + 1);
        const uint8x16_t b2 = vld1q_u8(d0 + x + 2);
        const uint8x16_t b3 = vld1q_u8(d0 + x + 3);
        const uint8x16_t b4 = vld1q_u8(d0 + x + 4);
        for (int r = 0; r < 4; ++r) {
          const uint8x16_t a = vld1q_u8(d0 + (r + 1) * dgd_stride + x);
          left[r][0] = vdotq_u32(left[r][0], a, b1);
          left[r][1] = vdotq_u32(left[r][1], a, b2);
          left[r][2] = vdotq_u32(left[r][2], a, b3);
          left[r][3] = vdotq_u32(left[r][3], a, b4);
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    for (int r0 = 1; r0 < 5; ++r0) {
      for (int c1 = 1; c1 < 5; ++c1) {
        accum_u64(&H[r0 * w2 + c1 * win], left[r0 - 1][c1 - 1]);
      }
    }
  }
}

// Processes one L1-sized tile (n_x <= 128, multiple of 16; n_y <= 16).
// Marked AOM_NOINLINE to isolate register allocation and prevent 8x peeling.
static AOM_NOINLINE void area_2d_win7_tile(
    const uint8_t *dgd_win, ptrdiff_t dgd_stride, const uint8_t *src_start,
    ptrdiff_t src_stride, int n_x, int n_y, int64_t *restrict M,
    int64_t *restrict H, int64_t *restrict sumX, int64_t *restrict sumY00) {
  assert(n_x > 0 && n_x <= WIENER_DOTPROD_TILE_W && (n_x & 15) == 0);
  assert(n_y > 0 && n_y <= WIENER_DOTPROD_TILE_H);
  const int win = WIENER_WIN;
  const int w2 = win * win;
  const uint8x16_t ones = vdupq_n_u8(1);

  // r = 0: M[0..6][0], Top[0..6][0], sumX, sumY00 (16 accs).
  {
    uint32x4_t m[7], top[7];
    uint32x4_t sx = vdupq_n_u32(0);
    uint32x4_t sy00 = vdupq_n_u32(0);
    for (int c = 0; c < 7; ++c) {
      m[c] = vdupq_n_u32(0);
      top[c] = vdupq_n_u32(0);
    }
    int y = 0;
    do {
      const uint8_t *d0 = dgd_win + y * dgd_stride;
      const uint8_t *s_row = src_start + y * src_stride;
      int x = 0;
      do {
        const uint8x16_t s = vld1q_u8(s_row + x);
        const uint8x16_t d00 = vld1q_u8(d0 + x);
        sx = vdotq_u32(sx, s, ones);
        sy00 = vdotq_u32(sy00, d00, ones);
        m[0] = vdotq_u32(m[0], s, d00);
        top[0] = vdotq_u32(top[0], d00, d00);
        for (int c = 1; c < 7; ++c) {
          const uint8x16_t dc = vld1q_u8(d0 + x + c);
          m[c] = vdotq_u32(m[c], s, dc);
          top[c] = vdotq_u32(top[c], d00, dc);
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    accum_u64(sumX, sx);
    accum_u64(sumY00, sy00);
    for (int c = 0; c < 7; ++c) {
      accum_u64(&M[c * win], m[c]);
      accum_u64(&H[c * win], top[c]);
    }
  }

  // r = 1..6: 14 accs per row.
  for (int r = 1; r < 7; ++r) {
    uint32x4_t m[7], top[7];
    for (int c = 0; c < 7; ++c) {
      m[c] = vdupq_n_u32(0);
      top[c] = vdupq_n_u32(0);
    }
    int y = 0;
    do {
      const uint8_t *d0 = dgd_win + y * dgd_stride;
      const uint8_t *dr = d0 + r * dgd_stride;
      const uint8_t *s_row = src_start + y * src_stride;
      int x = 0;
      do {
        const uint8x16_t s = vld1q_u8(s_row + x);
        const uint8x16_t d00 = vld1q_u8(d0 + x);
        for (int c = 0; c < 7; ++c) {
          const uint8x16_t dc = vld1q_u8(dr + x + c);
          m[c] = vdotq_u32(m[c], s, dc);
          top[c] = vdotq_u32(top[c], d00, dc);
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    for (int c = 0; c < 7; ++c) {
      accum_u64(&M[c * win + r], m[c]);
      accum_u64(&H[c * win + r], top[c]);
    }
  }

  // Left[1..6][1..6] in 2 halves: r0 = 1..3 and r0 = 4..6 (18 accs each).
  for (int r_base = 1; r_base < 7; r_base += 3) {
    uint32x4_t left[3][6];
    for (int i = 0; i < 3; ++i) {
      for (int c = 0; c < 6; ++c) left[i][c] = vdupq_n_u32(0);
    }
    int y = 0;
    do {
      const uint8_t *d0 = dgd_win + y * dgd_stride;
      int x = 0;
      do {
        const uint8x16_t b1 = vld1q_u8(d0 + x + 1);
        const uint8x16_t b2 = vld1q_u8(d0 + x + 2);
        const uint8x16_t b3 = vld1q_u8(d0 + x + 3);
        const uint8x16_t b4 = vld1q_u8(d0 + x + 4);
        const uint8x16_t b5 = vld1q_u8(d0 + x + 5);
        const uint8x16_t b6 = vld1q_u8(d0 + x + 6);
        for (int i = 0; i < 3; ++i) {
          const uint8x16_t a = vld1q_u8(d0 + (r_base + i) * dgd_stride + x);
          left[i][0] = vdotq_u32(left[i][0], a, b1);
          left[i][1] = vdotq_u32(left[i][1], a, b2);
          left[i][2] = vdotq_u32(left[i][2], a, b3);
          left[i][3] = vdotq_u32(left[i][3], a, b4);
          left[i][4] = vdotq_u32(left[i][4], a, b5);
          left[i][5] = vdotq_u32(left[i][5], a, b6);
        }
        x += 16;
      } while (x < n_x);
    } while (++y < n_y);

    for (int i = 0; i < 3; ++i) {
      for (int c = 0; c < 6; ++c) {
        accum_u64(&H[(r_base + i) * w2 + (c + 1) * win], left[i][c]);
      }
    }
  }
}

// Accumulates sign * sum_{t=0}^{len-1} a[t] * b[t + s] into out[s * out_stride]
// for s in [s_start, win - 1]. Shared between vborder_2d and hborder_2d and
// marked AOM_NOINLINE to prevent unrolling explosion across cold border loops.
static AOM_NOINLINE void accum_dot_shifts_u8(const uint8_t *a, const uint8_t *b,
                                             int len, int win, int s_start,
                                             int sign, int64_t *out,
                                             int out_stride) {
  assert(len > 0 && (win == WIENER_WIN || win == WIENER_WIN_CHROMA));
  assert(s_start == 0 || s_start == 1);
  // 2048 px = 128 vecs -> max u32 lane = 128 * 4 * 255^2 = 33.3M << 2^32.
  const int tile_len = 2048;
  const int64_t sign64 = (int64_t)sign;

  for (int t0 = 0; t0 < len; t0 += tile_len) {
    const int n = AOMMIN(tile_len, len - t0);
    const int vec_n = n & ~15;
    const uint8_t *ap = a + t0;
    const uint8_t *bp = b + t0;
    uint64_t dots[WIENER_WIN] = { 0 };
    if (win == WIENER_WIN) {
      uint32x4_t acc[WIENER_WIN];
      for (int s = 0; s < WIENER_WIN; ++s) acc[s] = vdupq_n_u32(0);
      for (int t = 0; t < vec_n; t += 16) {
        const uint8x16_t va = vld1q_u8(ap + t);
        for (int s = 0; s < WIENER_WIN; ++s) {
          acc[s] = vdotq_u32(acc[s], va, vld1q_u8(bp + t + s));
        }
      }
      for (int s = 0; s < WIENER_WIN; ++s) {
        dots[s] = horizontal_long_add_u32x4(acc[s]);
      }
    } else {
      uint32x4_t acc[WIENER_WIN_CHROMA];
      for (int s = 0; s < WIENER_WIN_CHROMA; ++s) acc[s] = vdupq_n_u32(0);
      for (int t = 0; t < vec_n; t += 16) {
        const uint8x16_t va = vld1q_u8(ap + t);
        for (int s = 0; s < WIENER_WIN_CHROMA; ++s) {
          acc[s] = vdotq_u32(acc[s], va, vld1q_u8(bp + t + s));
        }
      }
      for (int s = 0; s < WIENER_WIN_CHROMA; ++s) {
        dots[s] = horizontal_long_add_u32x4(acc[s]);
      }
    }

    for (int s = s_start; s < win; ++s) {
      uint64_t sum = dots[s];
      for (int t = vec_n; t < n; ++t) {
        sum += (uint32_t)ap[t] * (uint32_t)bp[t + s];
      }
      out[s * out_stride] += sign64 * (int64_t)sum;
    }
  }
}

// Marked AOM_NOINLINE to avoid duplicating the border loop for top/bottom rows.
static AOM_NOINLINE void vborder_2d_side(const uint8_t *base,
                                         ptrdiff_t dgd_stride, int width,
                                         int win, int sign, int64_t *H,
                                         int64_t sumY[WIENER_WIN][WIENER_WIN]) {
  const int w2 = win * win;
  for (int r0 = 0; r0 < win - 1; ++r0) {
    const uint8_t *row0 = base + r0 * dgd_stride;
    sumY[0][r0 + 1] += (int64_t)sign * (int64_t)sum_u8_line(row0, width);
    for (int r1 = 0; r1 < win - 1; ++r1) {
      const uint8_t *row1 = base + r1 * dgd_stride;
      const int s_start = (r1 < r0) ? 1 : 0;
      accum_dot_shifts_u8(row0, row1, width, win, s_start, sign,
                          &H[(r0 + 1) * w2 + (r1 + 1)], win);
    }
  }
}

// Marked AOM_NOINLINE to keep cold O(W) border code compact. Accumulates
// (bottom - top) directly into zeroed H[(r0 + 1), (c1, r1 + 1)].
static AOM_NOINLINE void vborder_2d(const uint8_t *dgd_win, int dgd_stride,
                                    int width, int height, int win, int64_t *H,
                                    int64_t sumY[WIENER_WIN][WIENER_WIN]) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  const int w2 = win * win;

  vborder_2d_side(dgd_win + (ptrdiff_t)height * dgd_stride, dgd_stride, width,
                  win, 1, H, sumY);
  vborder_2d_side(dgd_win, dgd_stride, width, win, -1, H, sumY);

  for (int r = 0; r < win - 1; ++r) sumY[0][r + 1] += sumY[0][r];
  for (int r0 = 0; r0 < win - 1; ++r0) {
    for (int r1 = 0; r1 < win - 1; ++r1) {
      const int c1_start = (r1 < r0) ? 1 : 0;
      for (int c1 = c1_start; c1 < win; ++c1) {
        const int j0 = c1 * win + r1;
        H[(r0 + 1) * w2 + j0 + 1] += H[r0 * w2 + j0];
      }
    }
  }
}

// Marked AOM_NOINLINE to avoid duplicating the border loop for left/right cols.
static AOM_NOINLINE void hborder_2d_side(
    const uint8_t *base, ptrdiff_t dgd_stride, int n_strip, int win, int sign,
    uint8_t buf[WIENER_WIN - 1][WIENER_DOTPROD_BORDER_PAD], int64_t *H,
    int64_t sumY[WIENER_WIN][WIENER_WIN]) {
  assert(n_strip > 0 && n_strip <= WIENER_DOTPROD_STRIP_H);
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  // Bound win and n_strip for release (-DNDEBUG) GCC -Wstringop-overflow.
  win = (win == WIENER_WIN) ? WIENER_WIN : WIENER_WIN_CHROMA;
  n_strip = AOMMIN(n_strip, WIENER_DOTPROD_STRIP_H);
  const int w2 = win * win;
  const int n_rows = n_strip + win - 1;
  for (int k = 0; k < n_rows; ++k) {
    const uint8_t *row = base + k * dgd_stride;
    for (int c = 0; c < win - 1; ++c) buf[c][k] = row[c];
  }
  for (int c0 = 0; c0 < win - 1; ++c0) {
    sumY[c0 + 1][0] += (int64_t)sign * (int64_t)sum_u8_line(buf[c0], n_strip);
    const int row_base = (c0 + 1) * win;
    for (int c1 = c0; c1 < win - 1; ++c1) {
      const int col_base = (c1 + 1) * win;
      // Base r0 = 0, r1 = 0..win-1.
      accum_dot_shifts_u8(buf[c0], buf[c1], n_strip, win, 0, sign,
                          &H[row_base * w2 + col_base], 1);
      // Base r0 = 1..win-1, r1 = 0 for off-diagonal column blocks.
      if (c0 < c1) {
        accum_dot_shifts_u8(buf[c1], buf[c0], n_strip, win, 1, sign,
                            &H[row_base * w2 + col_base], w2);
      }
    }
  }
}

// Marked AOM_NOINLINE to isolate the border strip buffer from the caller.
// Exploits 1D vertical shift-invariance along the packed left/right columns so
// only r0 == 0 and r1 == 0 require dot products.
static AOM_NOINLINE void hborder_2d(const uint8_t *dgd_win, int dgd_stride,
                                    int width, int height, int win, int64_t *H,
                                    int64_t sumY[WIENER_WIN][WIENER_WIN]) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  const int w2 = win * win;
  DECLARE_ALIGNED(16, uint8_t, buf[WIENER_WIN - 1][WIENER_DOTPROD_BORDER_PAD]);

  for (int y0 = 0; y0 < height; y0 += WIENER_DOTPROD_STRIP_H) {
    const int n_strip = AOMMIN(WIENER_DOTPROD_STRIP_H, height - y0);
    const uint8_t *row_l = dgd_win + (ptrdiff_t)y0 * dgd_stride;
    hborder_2d_side(row_l + width, dgd_stride, n_strip, win, 1, buf, H, sumY);
    hborder_2d_side(row_l, dgd_stride, n_strip, win, -1, buf, H, sumY);
  }

  // Derive remaining r > 0 and (r0 > 0, r1 > 0) border deltas from corner rows.
  const uint8_t *top_l = dgd_win;
  const uint8_t *bot_l = dgd_win + (ptrdiff_t)height * dgd_stride;
  const uint8_t *top_r = top_l + width;
  const uint8_t *bot_r = bot_l + width;
  for (int c = 0; c < win - 1; ++c) {
    for (int r = 0; r < win - 1; ++r) {
      const ptrdiff_t off = (ptrdiff_t)r * dgd_stride + c;
      sumY[c + 1][r + 1] = sumY[c + 1][r] +
                           ((int64_t)bot_r[off] - (int64_t)top_r[off]) -
                           ((int64_t)bot_l[off] - (int64_t)top_l[off]);
    }
  }
  for (int c0 = 0; c0 < win - 1; ++c0) {
    for (int c1 = c0; c1 < win - 1; ++c1) {
      for (int r0 = 0; r0 < win - 1; ++r0) {
        const ptrdiff_t off0 = (ptrdiff_t)r0 * dgd_stride + c0;
        const int r1_start = (c0 == c1) ? r0 : 0;
        const int src_row = (c0 + 1) * win + r0;
        const int dst_row = src_row + 1;
        for (int r1 = r1_start; r1 < win - 1; ++r1) {
          const ptrdiff_t off1 = (ptrdiff_t)r1 * dgd_stride + c1;
          const int64_t delta_r = (int64_t)bot_r[off0] * (int64_t)bot_r[off1] -
                                  (int64_t)top_r[off0] * (int64_t)top_r[off1];
          const int64_t delta_l = (int64_t)bot_l[off0] * (int64_t)bot_l[off1] -
                                  (int64_t)top_l[off0] * (int64_t)top_l[off1];
          const int src_col = (c1 + 1) * win + r1;
          H[dst_row * w2 + src_col + 1] =
              H[src_row * w2 + src_col] + delta_r - delta_l;
        }
      }
    }
  }

  propagate_hborder(win, H, sumY);
}

// Marked AOM_NOINLINE to keep the caller frame small and avoid extra unrolling.
static AOM_NOINLINE void finalize_stats(
    int win, int width, int height, uint8_t avg, int64_t sumX,
    const int64_t sumY[WIENER_WIN][WIENER_WIN], int64_t *restrict M,
    int64_t *restrict H) {
  const int w2 = win * win;
  const int64_t num_pixels = (int64_t)width * (int64_t)height;
  const int64_t avg64 = (int64_t)avg;
  const int64_t n_avg2 = num_pixels * avg64 * avg64;
  int64_t sumY_flat[WIENER_WIN2];

  for (int idx = 0, c = 0, r = 0; idx < w2; ++idx) {
    sumY_flat[idx] = sumY[c][r];
    if (++r == win) {
      r = 0;
      ++c;
    }
  }
  for (int i = 0; i < w2; ++i) {
    M[i] = M[i] - avg64 * (sumX + sumY_flat[i]) + n_avg2;
  }
  for (int i = 0; i < w2; ++i) {
    const int64_t sy_i = sumY_flat[i];
    for (int j = i; j < w2; ++j) {
      const int64_t val =
          H[i * w2 + j] - avg64 * (sy_i + sumY_flat[j]) + n_avg2;
      H[i * w2 + j] = val;
      H[j * w2 + i] = val;
    }
  }
}

void av1_compute_stats_neon_dotprod(int wiener_win, const uint8_t *dgd,
                                    const uint8_t *src, int16_t *dgd_avg,
                                    int16_t *src_avg, int h_start, int h_end,
                                    int v_start, int v_end, int dgd_stride,
                                    int src_stride, int64_t *M, int64_t *H,
                                    int use_downsampled_wiener_stats) {
  (void)dgd_avg;
  (void)src_avg;
  assert(wiener_win == WIENER_WIN || wiener_win == WIENER_WIN_CHROMA);
  // Bound wiener_win for release (-DNDEBUG) GCC VRP across TU helpers.
  wiener_win = (wiener_win == WIENER_WIN) ? WIENER_WIN : WIENER_WIN_CHROMA;

  const int width = h_end - h_start;
  const int height = v_end - v_start;
  assert(width > 0 && height > 0);
  assert(M != H);
  const int hw = wiener_win >> 1;
  const int w2 = wiener_win * wiener_win;
  const uint8_t *dgd_win =
      dgd + (ptrdiff_t)(v_start - hw) * dgd_stride + (h_start - hw);
  const uint8_t *src_start = src + (ptrdiff_t)v_start * src_stride + h_start;

  int64_t sumX = 0;
  int64_t sumY[WIENER_WIN][WIENER_WIN];
  memset(sumY, 0, sizeof(sumY));
  memset(M, 0, sizeof(*M) * (size_t)w2);
  memset(H, 0, sizeof(*H) * (size_t)(w2 * w2));

  uint8_t avg;
  if (use_downsampled_wiener_stats) {
    avg = find_average_neon_dotprod(
        dgd + (ptrdiff_t)v_start * dgd_stride + h_start, dgd_stride, width,
        height);
    const int full_rows = height / WIENER_STATS_DOWNSAMPLE_FACTOR;
    const int tail_weight = height & (WIENER_STATS_DOWNSAMPLE_FACTOR - 1);
    if (full_rows > 0) {
      dispatch_area_ds(wiener_win, dgd_win, dgd_stride, src_start, src_stride,
                       width, full_rows, WIENER_STATS_DOWNSAMPLE_FACTOR, M, H,
                       &sumX, sumY[0]);
    }
    if (tail_weight > 0) {
      const ptrdiff_t tail_y =
          (ptrdiff_t)full_rows * WIENER_STATS_DOWNSAMPLE_FACTOR;
      dispatch_area_ds(wiener_win, dgd_win + tail_y * dgd_stride, dgd_stride,
                       src_start + tail_y * src_stride, src_stride, width, 1,
                       tail_weight, M, H, &sumX, sumY[0]);
    }
    hborder_ds(dgd_win, dgd_stride, width, full_rows, tail_weight, wiener_win,
               H, sumY);
  } else {
    const int rem = width & 15;
    const int vec_w = width - rem;
    if (vec_w > 0) {
      for (int y0 = 0; y0 < height; y0 += WIENER_DOTPROD_TILE_H) {
        const int n_y = AOMMIN(WIENER_DOTPROD_TILE_H, height - y0);
        for (int x0 = 0; x0 < vec_w; x0 += WIENER_DOTPROD_TILE_W) {
          const int n_x = AOMMIN(WIENER_DOTPROD_TILE_W, vec_w - x0);
          const uint8_t *d_tile = dgd_win + (ptrdiff_t)y0 * dgd_stride + x0;
          const uint8_t *s_tile = src_start + (ptrdiff_t)y0 * src_stride + x0;
          if (wiener_win == WIENER_WIN) {
            area_2d_win7_tile(d_tile, dgd_stride, s_tile, src_stride, n_x, n_y,
                              M, H, &sumX, &sumY[0][0]);
          } else {
            area_2d_win5_tile(d_tile, dgd_stride, s_tile, src_stride, n_x, n_y,
                              M, H, &sumX, &sumY[0][0]);
          }
        }
      }
    }
    if (rem > 0) {
      area_tail_u8(dgd_win + vec_w, dgd_stride, src_start + vec_w, src_stride,
                   rem, height, 1, 1, wiener_win, true, M, H, &sumX, sumY[0]);
    }
    vborder_2d(dgd_win, dgd_stride, width, height, wiener_win, H, sumY);
    hborder_2d(dgd_win, dgd_stride, width, height, wiener_win, H, sumY);
    avg = (uint8_t)((uint64_t)sumY[hw][hw] /
                    ((uint64_t)width * (uint64_t)height));
  }

  finalize_stats(wiener_win, width, height, avg, sumX, sumY, M, H);
}
