/*
 * Copyright (c) 2018, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <assert.h>
#include <immintrin.h>  // AVX2
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/x86/synonyms.h"
#include "aom_dsp/x86/synonyms_avx2.h"

#include "av1/common/restoration.h"
#include "av1/encoder/pickrst.h"

static inline __m256i convert_and_add_avx2(__m256i src) {
  const __m256i s0 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(src));
  const __m256i s1 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(src, 1));
  return _mm256_add_epi64(s0, s1);
}

// Horizontally sum 4 int64_t lanes in *a and store the scalar result.
static inline void store_hadd_one_64_avx2(int64_t *dst, const __m256i *a) {
  const __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(*a),
                                    _mm256_extracti128_si256(*a, 1));
  const __m128i tot = _mm_add_epi64(sum, _mm_srli_si128(sum, 8));
  _mm_storel_epi64((__m128i *)dst, tot);
}

// Widen 8 int32_t lanes in *a to int64_t and return their scalar sum.
static inline int64_t hadd_i32_to_i64_avx2(const __m256i *a) {
  const __m256i sum64 = convert_and_add_avx2(*a);
  int64_t out;
  store_hadd_one_64_avx2(&out, &sum64);
  return out;
}

// When we load 16 values of int16_t type and need less than 16 values for
// processing, the below mask is used to make the extra values zero.
static const int16_t mask_16bit[32] = {
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  // 16 elems
  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   // 16 elems
};

// Zero-extend a 256-bit mask of count leading all-ones int16_t elements.
static inline __m256i load_mask_16bit_avx2(int count) {
  assert(count >= 0 && count <= 16);
  return _mm256_loadu_si256((const __m256i *)(&mask_16bit[16 - count]));
}

#define WIENER_TILE_W 128
#define WIENER_DGD_W (WIENER_TILE_W + 32)

#if CONFIG_AV1_HIGHBITDEPTH
#define HBD_WIENER_TILE_H 16
#define HBD_WIENER_TILE_H_12B 4
#define HBD_WIENER_TILE_W WIENER_TILE_W
#define HBD_WIENER_DGD_H (HBD_WIENER_TILE_H + WIENER_WIN - 1)
#define HBD_WIENER_DGD_W WIENER_DGD_W
#define HBD_WIENER_STRIP 256
#define HBD_WIENER_STRIP_PAD (HBD_WIENER_STRIP + 32)
#define HBD_WIENER_MAX_PAIRS ((WIENER_WIN - 1) * WIENER_WIN / 2)
// Forward declaration for symmetry helper.
static inline void fill_lower_triag_elements_avx2(const int32_t wiener_win2,
                                                  int64_t *const H);

// Compute the truncated integer mean of the ROI in src.
// Process in 64-row bands and flush band_v to 64-bit sums to prevent
// int32_t accumulation overflow in band_v (for width <= 65536 at 12-bit:
// 64 * 4096 * 2 * 4095 = 2.147e9 < INT32_MAX).
static inline uint16_t find_average_highbd_avx2(const uint16_t *src,
                                                int h_start, int h_end,
                                                int v_start, int v_end,
                                                int stride) {
  const int width = h_end - h_start;
  const int height = v_end - v_start;
  assert(width > 0 && height > 0);
  const uint16_t *const base = src + (ptrdiff_t)v_start * stride + h_start;
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i sum_v = _mm256_setzero_si256();
  uint64_t sum = 0;

  const int w16 = width & ~15;
  int r = 0;
  do {
    const int band = AOMMIN(64, height - r);
    __m256i band_v = _mm256_setzero_si256();
    for (int i = 0; i < band; ++i) {
      const uint16_t *const row = base + (ptrdiff_t)(r + i) * stride;
      for (int j = 0; j < w16; j += 16) {
        const __m256i s = _mm256_loadu_si256((const __m256i *)(row + j));
        band_v = _mm256_add_epi32(band_v, _mm256_madd_epi16(s, ones));
      }
      for (int j = w16; j < width; ++j) {
        sum += row[j];
      }
    }
    sum_v = _mm256_add_epi64(sum_v, convert_and_add_avx2(band_v));
    r += band;
  } while (r < height);

  int64_t v_total;
  store_hadd_one_64_avx2(&v_total, &sum_v);
  sum += (uint64_t)v_total;
  return (uint16_t)(sum / ((uint64_t)width * (uint64_t)height));
}

// Subtract avg from len uint16_t pixels into int16_t dst; zero-pads a
// partial 16-pixel tail if len % 16 != 0 (callers pad shifted loads).
static inline void sub_avg_row_highbd_avx2(const uint16_t *src, int16_t *dst,
                                           int len, uint16_t avg) {
  const __m256i v_avg = _mm256_set1_epi16((int16_t)avg);
  int x = 0;
  for (; x <= len - 16; x += 16) {
    const __m256i s = _mm256_loadu_si256((const __m256i *)(src + x));
    _mm256_storeu_si256((__m256i *)(dst + x), _mm256_sub_epi16(s, v_avg));
  }
  if (x < len) {
    _mm256_storeu_si256((__m256i *)(dst + x), _mm256_setzero_si256());
    for (; x < len; ++x) {
      dst[x] = (int16_t)(src[x] - avg);
    }
  }
}

#endif  // CONFIG_AV1_HIGHBITDEPTH

// Wiener stats use a two-stage mean-subtracted border-delta formulation for
// 5x5 and 7x7 windows:
//  Non-DS: subtract ROI dgd average into int16_t tiles, accumulate M[c][r]
//     plus border blocks Top_acc and Left_acc, then reconstruct remaining
//     upper-triangular H blocks via row T/B and column L/R border deltas.
//  DS: row downsampling breaks vertical shift-invariance, so all column-0
//     blocks are accumulated directly and only column L/R deltas are used.
// Multiply-add 16 adjacent int16_t pixels against *w_ptr via madd_epi16,
// accumulating pairwise 32-bit products into *acc_a (M) and *acc_b (Top H).
static AOM_FORCE_INLINE void acc_dual_madd_step_avx2(const __m256i *a,
                                                     const __m256i *b,
                                                     const int16_t *w_ptr,
                                                     __m256i *acc_a,
                                                     __m256i *acc_b) {
  const __m256i w = _mm256_loadu_si256((const __m256i *)w_ptr);
  *acc_a = _mm256_add_epi32(*acc_a, _mm256_madd_epi16(*a, w));
  *acc_b = _mm256_add_epi32(*acc_b, _mm256_madd_epi16(*b, w));
}

// Accumulate 7x7 M, Top_acc (H[(0,0),(c,r)]), and Left_acc (H[(0,r),(c,0)])
// over one th x tw mean-subtracted tile. AOM_NOINLINE prevents inlining both
// tile kernels into compute_area_lowbd_win_avx2 under
// CONFIG_AV1_HIGHBITDEPTH=0, keeping its stack frame compact.
static AOM_NOINLINE void acc_area_win7_tile_avx2(
    const int16_t s_tile[][WIENER_TILE_W], const int16_t d_tile[][WIENER_DGD_W],
    int th, int tw, __m256i M_acc[WIENER_WIN][WIENER_WIN],
    __m256i Top_acc[WIENER_WIN][WIENER_WIN],
    __m256i Left_acc[WIENER_WIN][WIENER_WIN]) {
  assert(th > 0 && tw > 0 && tw <= WIENER_TILE_W);
  const int tw_full = tw & ~15;
  const int rem_w = tw & 15;

  // Pass 1a: accumulate rows r = 0..5 across all columns c = 0..6 (12 YMM
  // accumulators fit within 16 AVX2 registers without spills).
  for (int c = 0; c < 7; ++c) {
    __m256i m0 = _mm256_setzero_si256();
    __m256i m1 = m0, m2 = m0, m3 = m0, m4 = m0, m5 = m0;
    __m256i t0 = m0, t1 = m0, t2 = m0, t3 = m0, t4 = m0, t5 = m0;
    for (int y = 0; y < th; ++y) {
      const int16_t *sp = s_tile[y];
      const int16_t *dp = d_tile[y];
      const int16_t *d0p = d_tile[y + 0] + c;
      const int16_t *d1p = d_tile[y + 1] + c;
      const int16_t *d2p = d_tile[y + 2] + c;
      const int16_t *d3p = d_tile[y + 3] + c;
      const int16_t *d4p = d_tile[y + 4] + c;
      const int16_t *d5p = d_tile[y + 5] + c;
      for (int x = 0; x < tw_full; x += 16) {
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_load_si256((const __m256i *)(dp + x));
        acc_dual_madd_step_avx2(&s, &d, d0p + x, &m0, &t0);
        acc_dual_madd_step_avx2(&s, &d, d1p + x, &m1, &t1);
        acc_dual_madd_step_avx2(&s, &d, d2p + x, &m2, &t2);
        acc_dual_madd_step_avx2(&s, &d, d3p + x, &m3, &t3);
        acc_dual_madd_step_avx2(&s, &d, d4p + x, &m4, &t4);
        acc_dual_madd_step_avx2(&s, &d, d5p + x, &m5, &t5);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
        acc_dual_madd_step_avx2(&s, &d, d0p + x, &m0, &t0);
        acc_dual_madd_step_avx2(&s, &d, d1p + x, &m1, &t1);
        acc_dual_madd_step_avx2(&s, &d, d2p + x, &m2, &t2);
        acc_dual_madd_step_avx2(&s, &d, d3p + x, &m3, &t3);
        acc_dual_madd_step_avx2(&s, &d, d4p + x, &m4, &t4);
        acc_dual_madd_step_avx2(&s, &d, d5p + x, &m5, &t5);
      }
    }
    M_acc[c][0] = _mm256_add_epi64(M_acc[c][0], convert_and_add_avx2(m0));
    M_acc[c][1] = _mm256_add_epi64(M_acc[c][1], convert_and_add_avx2(m1));
    M_acc[c][2] = _mm256_add_epi64(M_acc[c][2], convert_and_add_avx2(m2));
    M_acc[c][3] = _mm256_add_epi64(M_acc[c][3], convert_and_add_avx2(m3));
    M_acc[c][4] = _mm256_add_epi64(M_acc[c][4], convert_and_add_avx2(m4));
    M_acc[c][5] = _mm256_add_epi64(M_acc[c][5], convert_and_add_avx2(m5));
    Top_acc[c][0] = _mm256_add_epi64(Top_acc[c][0], convert_and_add_avx2(t0));
    Top_acc[c][1] = _mm256_add_epi64(Top_acc[c][1], convert_and_add_avx2(t1));
    Top_acc[c][2] = _mm256_add_epi64(Top_acc[c][2], convert_and_add_avx2(t2));
    Top_acc[c][3] = _mm256_add_epi64(Top_acc[c][3], convert_and_add_avx2(t3));
    Top_acc[c][4] = _mm256_add_epi64(Top_acc[c][4], convert_and_add_avx2(t4));
    Top_acc[c][5] = _mm256_add_epi64(Top_acc[c][5], convert_and_add_avx2(t5));
  }

  // Pass 1b: finish row r = 6 for columns c = 0..5.
  {
    __m256i m0 = _mm256_setzero_si256();
    __m256i m1 = m0, m2 = m0, m3 = m0, m4 = m0, m5 = m0;
    __m256i t0 = m0, t1 = m0, t2 = m0, t3 = m0, t4 = m0, t5 = m0;
    for (int y = 0; y < th; ++y) {
      const int16_t *sp = s_tile[y];
      const int16_t *dp = d_tile[y];
      const int16_t *d6p = d_tile[y + 6];
      for (int x = 0; x < tw_full; x += 16) {
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_load_si256((const __m256i *)(dp + x));
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 0, &m0, &t0);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 1, &m1, &t1);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 2, &m2, &t2);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 3, &m3, &t3);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 4, &m4, &t4);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 5, &m5, &t5);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 0, &m0, &t0);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 1, &m1, &t1);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 2, &m2, &t2);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 3, &m3, &t3);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 4, &m4, &t4);
        acc_dual_madd_step_avx2(&s, &d, d6p + x + 5, &m5, &t5);
      }
    }
    M_acc[0][6] = _mm256_add_epi64(M_acc[0][6], convert_and_add_avx2(m0));
    M_acc[1][6] = _mm256_add_epi64(M_acc[1][6], convert_and_add_avx2(m1));
    M_acc[2][6] = _mm256_add_epi64(M_acc[2][6], convert_and_add_avx2(m2));
    M_acc[3][6] = _mm256_add_epi64(M_acc[3][6], convert_and_add_avx2(m3));
    M_acc[4][6] = _mm256_add_epi64(M_acc[4][6], convert_and_add_avx2(m4));
    M_acc[5][6] = _mm256_add_epi64(M_acc[5][6], convert_and_add_avx2(m5));
    Top_acc[0][6] = _mm256_add_epi64(Top_acc[0][6], convert_and_add_avx2(t0));
    Top_acc[1][6] = _mm256_add_epi64(Top_acc[1][6], convert_and_add_avx2(t1));
    Top_acc[2][6] = _mm256_add_epi64(Top_acc[2][6], convert_and_add_avx2(t2));
    Top_acc[3][6] = _mm256_add_epi64(Top_acc[3][6], convert_and_add_avx2(t3));
    Top_acc[4][6] = _mm256_add_epi64(Top_acc[4][6], convert_and_add_avx2(t4));
    Top_acc[5][6] = _mm256_add_epi64(Top_acc[5][6], convert_and_add_avx2(t5));
  }

  // Pass 1c: finish corner tap (c = 6, r = 6).
  {
    __m256i m6 = _mm256_setzero_si256();
    __m256i t6 = _mm256_setzero_si256();
    for (int y = 0; y < th; ++y) {
      const int16_t *sp = s_tile[y];
      const int16_t *dp = d_tile[y];
      const int16_t *d6p = d_tile[y + 6] + 6;
      for (int x = 0; x < tw_full; x += 16) {
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_load_si256((const __m256i *)(dp + x));
        acc_dual_madd_step_avx2(&s, &d, d6p + x, &m6, &t6);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
        acc_dual_madd_step_avx2(&s, &d, d6p + x, &m6, &t6);
      }
    }
    M_acc[6][6] = _mm256_add_epi64(M_acc[6][6], convert_and_add_avx2(m6));
    Top_acc[6][6] = _mm256_add_epi64(Top_acc[6][6], convert_and_add_avx2(t6));
  }

  // Pass 2: accumulate Left_acc[c][r] = sum d[y+r, x] * d[y, x+c] for
  // c,r >= 1, pairing row offsets (r, r+1) to share each dp + x + c load.
  for (int r = 1; r < 7; r += 2) {
    __m256i la1 = _mm256_setzero_si256();
    __m256i la2 = la1, la3 = la1, la4 = la1, la5 = la1, la6 = la1;
    __m256i lb1 = la1, lb2 = la1, lb3 = la1, lb4 = la1, lb5 = la1, lb6 = la1;
    for (int y = 0; y < th; ++y) {
      const int16_t *dp = d_tile[y];
      const int16_t *da = d_tile[y + r];
      const int16_t *db = d_tile[y + r + 1];
      for (int x = 0; x < tw_full; x += 16) {
        const __m256i dA = _mm256_load_si256((const __m256i *)(da + x));
        const __m256i dB = _mm256_load_si256((const __m256i *)(db + x));
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 1, &la1, &lb1);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 2, &la2, &lb2);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 3, &la3, &lb3);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 4, &la4, &lb4);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 5, &la5, &lb5);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 6, &la6, &lb6);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i dA = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(da + x)), tail_mask);
        const __m256i dB = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(db + x)), tail_mask);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 1, &la1, &lb1);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 2, &la2, &lb2);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 3, &la3, &lb3);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 4, &la4, &lb4);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 5, &la5, &lb5);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 6, &la6, &lb6);
      }
    }
    Left_acc[1][r] =
        _mm256_add_epi64(Left_acc[1][r], convert_and_add_avx2(la1));
    Left_acc[2][r] =
        _mm256_add_epi64(Left_acc[2][r], convert_and_add_avx2(la2));
    Left_acc[3][r] =
        _mm256_add_epi64(Left_acc[3][r], convert_and_add_avx2(la3));
    Left_acc[4][r] =
        _mm256_add_epi64(Left_acc[4][r], convert_and_add_avx2(la4));
    Left_acc[5][r] =
        _mm256_add_epi64(Left_acc[5][r], convert_and_add_avx2(la5));
    Left_acc[6][r] =
        _mm256_add_epi64(Left_acc[6][r], convert_and_add_avx2(la6));
    Left_acc[1][r + 1] =
        _mm256_add_epi64(Left_acc[1][r + 1], convert_and_add_avx2(lb1));
    Left_acc[2][r + 1] =
        _mm256_add_epi64(Left_acc[2][r + 1], convert_and_add_avx2(lb2));
    Left_acc[3][r + 1] =
        _mm256_add_epi64(Left_acc[3][r + 1], convert_and_add_avx2(lb3));
    Left_acc[4][r + 1] =
        _mm256_add_epi64(Left_acc[4][r + 1], convert_and_add_avx2(lb4));
    Left_acc[5][r + 1] =
        _mm256_add_epi64(Left_acc[5][r + 1], convert_and_add_avx2(lb5));
    Left_acc[6][r + 1] =
        _mm256_add_epi64(Left_acc[6][r + 1], convert_and_add_avx2(lb6));
  }
}

// Accumulate 5x5 M, Top_acc (H[(0,0),(c,r)]), and Left_acc (H[(0,r),(c,0)])
// over one th x tw mean-subtracted tile. AOM_NOINLINE prevents inlining into
// compute_area_lowbd_win_avx2 for the same stack-frame reason as
// acc_area_win7_tile_avx2().
static AOM_NOINLINE void acc_area_win5_tile_avx2(
    const int16_t s_tile[][WIENER_TILE_W], const int16_t d_tile[][WIENER_DGD_W],
    int th, int tw, __m256i M_acc[WIENER_WIN][WIENER_WIN],
    __m256i Top_acc[WIENER_WIN][WIENER_WIN],
    __m256i Left_acc[WIENER_WIN][WIENER_WIN]) {
  assert(th > 0 && tw > 0 && tw <= WIENER_TILE_W);
  const int tw_full = tw & ~15;
  const int rem_w = tw & 15;

  for (int c = 0; c < 5; ++c) {
    __m256i m0 = _mm256_setzero_si256();
    __m256i m1 = m0, m2 = m0, m3 = m0, m4 = m0;
    __m256i t0 = m0, t1 = m0, t2 = m0, t3 = m0, t4 = m0;
    for (int y = 0; y < th; ++y) {
      const int16_t *sp = s_tile[y];
      const int16_t *dp = d_tile[y];
      const int16_t *d0p = d_tile[y + 0] + c;
      const int16_t *d1p = d_tile[y + 1] + c;
      const int16_t *d2p = d_tile[y + 2] + c;
      const int16_t *d3p = d_tile[y + 3] + c;
      const int16_t *d4p = d_tile[y + 4] + c;
      for (int x = 0; x < tw_full; x += 16) {
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_load_si256((const __m256i *)(dp + x));
        acc_dual_madd_step_avx2(&s, &d, d0p + x, &m0, &t0);
        acc_dual_madd_step_avx2(&s, &d, d1p + x, &m1, &t1);
        acc_dual_madd_step_avx2(&s, &d, d2p + x, &m2, &t2);
        acc_dual_madd_step_avx2(&s, &d, d3p + x, &m3, &t3);
        acc_dual_madd_step_avx2(&s, &d, d4p + x, &m4, &t4);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
        acc_dual_madd_step_avx2(&s, &d, d0p + x, &m0, &t0);
        acc_dual_madd_step_avx2(&s, &d, d1p + x, &m1, &t1);
        acc_dual_madd_step_avx2(&s, &d, d2p + x, &m2, &t2);
        acc_dual_madd_step_avx2(&s, &d, d3p + x, &m3, &t3);
        acc_dual_madd_step_avx2(&s, &d, d4p + x, &m4, &t4);
      }
    }
    M_acc[c][0] = _mm256_add_epi64(M_acc[c][0], convert_and_add_avx2(m0));
    M_acc[c][1] = _mm256_add_epi64(M_acc[c][1], convert_and_add_avx2(m1));
    M_acc[c][2] = _mm256_add_epi64(M_acc[c][2], convert_and_add_avx2(m2));
    M_acc[c][3] = _mm256_add_epi64(M_acc[c][3], convert_and_add_avx2(m3));
    M_acc[c][4] = _mm256_add_epi64(M_acc[c][4], convert_and_add_avx2(m4));
    Top_acc[c][0] = _mm256_add_epi64(Top_acc[c][0], convert_and_add_avx2(t0));
    Top_acc[c][1] = _mm256_add_epi64(Top_acc[c][1], convert_and_add_avx2(t1));
    Top_acc[c][2] = _mm256_add_epi64(Top_acc[c][2], convert_and_add_avx2(t2));
    Top_acc[c][3] = _mm256_add_epi64(Top_acc[c][3], convert_and_add_avx2(t3));
    Top_acc[c][4] = _mm256_add_epi64(Top_acc[c][4], convert_and_add_avx2(t4));
  }

  // Accumulate Left_acc[c][r] for c,r >= 1, pairing rows (r, r+1).
  for (int r = 1; r < 5; r += 2) {
    __m256i la1 = _mm256_setzero_si256();
    __m256i la2 = la1, la3 = la1, la4 = la1;
    __m256i lb1 = la1, lb2 = la1, lb3 = la1, lb4 = la1;
    for (int y = 0; y < th; ++y) {
      const int16_t *dp = d_tile[y];
      const int16_t *da = d_tile[y + r];
      const int16_t *db = d_tile[y + r + 1];
      for (int x = 0; x < tw_full; x += 16) {
        const __m256i dA = _mm256_load_si256((const __m256i *)(da + x));
        const __m256i dB = _mm256_load_si256((const __m256i *)(db + x));
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 1, &la1, &lb1);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 2, &la2, &lb2);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 3, &la3, &lb3);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 4, &la4, &lb4);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i dA = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(da + x)), tail_mask);
        const __m256i dB = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(db + x)), tail_mask);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 1, &la1, &lb1);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 2, &la2, &lb2);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 3, &la3, &lb3);
        acc_dual_madd_step_avx2(&dA, &dB, dp + x + 4, &la4, &lb4);
      }
    }
    Left_acc[1][r] =
        _mm256_add_epi64(Left_acc[1][r], convert_and_add_avx2(la1));
    Left_acc[2][r] =
        _mm256_add_epi64(Left_acc[2][r], convert_and_add_avx2(la2));
    Left_acc[3][r] =
        _mm256_add_epi64(Left_acc[3][r], convert_and_add_avx2(la3));
    Left_acc[4][r] =
        _mm256_add_epi64(Left_acc[4][r], convert_and_add_avx2(la4));
    Left_acc[1][r + 1] =
        _mm256_add_epi64(Left_acc[1][r + 1], convert_and_add_avx2(lb1));
    Left_acc[2][r + 1] =
        _mm256_add_epi64(Left_acc[2][r + 1], convert_and_add_avx2(lb2));
    Left_acc[3][r + 1] =
        _mm256_add_epi64(Left_acc[3][r + 1], convert_and_add_avx2(lb3));
    Left_acc[4][r + 1] =
        _mm256_add_epi64(Left_acc[4][r + 1], convert_and_add_avx2(lb4));
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
// Reconstruct vertical shift blocks H[(0,r0+1), (c1,r1+1)] from
// H[(0,r0), (c1,r1)]: shifting both vertical offsets down by 1 subtracts
// the top boundary row T and adds the bottom boundary row B.
static void compute_vert_deltas_highbd_avx2(const uint16_t *dgd_win,
                                            int dgd_stride, int width,
                                            int height, uint16_t avg, int win,
                                            int64_t *H) {
  const int win2 = win * win;
  const int w1 = win - 1;
  // Per 256-pel strip, each int32 lane accumulates <= 32 signed madd_epi16
  // pairs (12-bit max: 16 * 4 * 4095^2 = 1.07e9 < INT32_MAX).
  assert(width > 0);
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  int64_t delta_v[WIENER_WIN][WIENER_WIN - 1][WIENER_WIN - 1];
  DECLARE_ALIGNED(32, int16_t, T_row[WIENER_WIN - 1][HBD_WIENER_STRIP_PAD]);
  DECLARE_ALIGNED(32, int16_t, B_row[WIENER_WIN - 1][HBD_WIENER_STRIP_PAD]);
  const __m256i zero = _mm256_setzero_si256();

  int x_base = 0;
  do {
    const int bw = AOMMIN(HBD_WIENER_STRIP, width - x_base);
    const int bw16 = bw & ~15;
    const int rem_w = bw & 15;
    const int dw = bw + w1;

    for (int r = 0; r < w1; ++r) {
      sub_avg_row_highbd_avx2(dgd_win + (ptrdiff_t)r * dgd_stride + x_base,
                              T_row[r], dw, avg);
      sub_avg_row_highbd_avx2(
          dgd_win + (ptrdiff_t)(height + r) * dgd_stride + x_base, B_row[r], dw,
          avg);
      _mm256_storeu_si256((__m256i *)(T_row[r] + dw), zero);
      _mm256_storeu_si256((__m256i *)(B_row[r] + dw), zero);
    }

    for (int c1 = 0; c1 < win; ++c1) {
      for (int r0 = 0; r0 < w1; ++r0) {
        const int r1_start = (c1 == 0) ? r0 : 0;
        __m256i acc[WIENER_WIN - 1];
        for (int r1 = 0; r1 < WIENER_WIN - 1; ++r1) acc[r1] = zero;

        for (int x = 0; x < bw16; x += 16) {
          const __m256i t0 =
              _mm256_load_si256((const __m256i *)(T_row[r0] + x));
          const __m256i b0 =
              _mm256_load_si256((const __m256i *)(B_row[r0] + x));
          for (int r1 = r1_start; r1 < w1; ++r1) {
            const __m256i t1 =
                _mm256_loadu_si256((const __m256i *)(T_row[r1] + x + c1));
            const __m256i b1 =
                _mm256_loadu_si256((const __m256i *)(B_row[r1] + x + c1));
            acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(b0, b1));
            acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(t0, t1));
          }
        }
        if (rem_w) {
          const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
          const int x = bw16;
          const __m256i t0 = _mm256_and_si256(
              _mm256_load_si256((const __m256i *)(T_row[r0] + x)), tail_mask);
          const __m256i b0 = _mm256_and_si256(
              _mm256_load_si256((const __m256i *)(B_row[r0] + x)), tail_mask);
          for (int r1 = r1_start; r1 < w1; ++r1) {
            const __m256i t1 =
                _mm256_loadu_si256((const __m256i *)(T_row[r1] + x + c1));
            const __m256i b1 =
                _mm256_loadu_si256((const __m256i *)(B_row[r1] + x + c1));
            acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(b0, b1));
            acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(t0, t1));
          }
        }
        for (int r1 = r1_start; r1 < w1; ++r1) {
          const int64_t dv = hadd_i32_to_i64_avx2(&acc[r1]);
          delta_v[c1][r0][r1] = (x_base == 0) ? dv : delta_v[c1][r0][r1] + dv;
        }
      }
    }
    x_base += HBD_WIENER_STRIP;
  } while (x_base < width);

  // Propagate vertical boundary deltas down each column block (for c1 = 0,
  // only r1 >= r0 lies in the upper triangle of H).
  for (int r0 = 0; r0 < w1; ++r0) {
    for (int r1 = r0; r1 < w1; ++r1) {
      H[(r0 + 1) * win2 + (r1 + 1)] = H[r0 * win2 + r1] + delta_v[0][r0][r1];
    }
  }
  for (int c1 = 1; c1 < win; ++c1) {
    for (int r0 = 0; r0 < w1; ++r0) {
      for (int r1 = 0; r1 < w1; ++r1) {
        H[(r0 + 1) * win2 + c1 * win + (r1 + 1)] =
            H[r0 * win2 + c1 * win + r1] + delta_v[c1][r0][r1];
      }
    }
  }
}

// Reconstruct remaining upper-triangular column blocks (c0+1, c1+1) from
// (c0, c1) for 0 <= c0 <= c1 < win - 1: shifting both horizontal offsets
// right by 1 subtracts left boundary column L and adds right column R.
static void compute_horiz_deltas_highbd_avx2(const uint16_t *dgd_win,
                                             int dgd_stride, int width,
                                             int height, uint16_t avg, int win,
                                             int64_t *H) {
  const int win2 = win * win;
  const int w1 = win - 1;
  assert(height > 0);
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  // Per 256-pel strip, each int32 lane accumulates <= 32 signed madd_epi16
  // pairs (12-bit max: 16 * 4 * 4095^2 = 1.07e9 < INT32_MAX).
  int64_t delta_h[HBD_WIENER_MAX_PAIRS][WIENER_WIN][WIENER_WIN];
  DECLARE_ALIGNED(32, int16_t, L_col[WIENER_WIN - 1][HBD_WIENER_STRIP_PAD]);
  DECLARE_ALIGNED(32, int16_t, R_col[WIENER_WIN - 1][HBD_WIENER_STRIP_PAD]);
  const __m256i zero = _mm256_setzero_si256();

  int y_base = 0;
  do {
    const int bh = AOMMIN(HBD_WIENER_STRIP, height - y_base);
    const int bh16 = bh & ~15;
    const int rem_h = bh & 15;
    const int dh = bh + w1;

    for (int y = 0; y < dh; ++y) {
      const uint16_t *lp = dgd_win + (ptrdiff_t)(y_base + y) * dgd_stride;
      const uint16_t *rp = lp + width;
      for (int c = 0; c < w1; ++c) {
        L_col[c][y] = (int16_t)(lp[c] - avg);
        R_col[c][y] = (int16_t)(rp[c] - avg);
      }
    }
    for (int c = 0; c < w1; ++c) {
      _mm256_storeu_si256((__m256i *)(L_col[c] + dh), zero);
      _mm256_storeu_si256((__m256i *)(R_col[c] + dh), zero);
    }

    int pair_idx = 0;
    for (int c0 = 0; c0 < w1; ++c0) {
      for (int c1 = c0; c1 < w1; ++c1, ++pair_idx) {
        for (int r0 = 0; r0 < win; ++r0) {
          const int r1_start = (c0 == c1) ? r0 : 0;
          __m256i acc[WIENER_WIN];
          for (int r1 = 0; r1 < WIENER_WIN; ++r1) acc[r1] = zero;

          for (int y = 0; y < bh16; y += 16) {
            const __m256i l0 =
                _mm256_loadu_si256((const __m256i *)(L_col[c0] + y + r0));
            const __m256i r0v =
                _mm256_loadu_si256((const __m256i *)(R_col[c0] + y + r0));
            for (int r1 = r1_start; r1 < win; ++r1) {
              const __m256i l1 =
                  _mm256_loadu_si256((const __m256i *)(L_col[c1] + y + r1));
              const __m256i r1v =
                  _mm256_loadu_si256((const __m256i *)(R_col[c1] + y + r1));
              acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(r0v, r1v));
              acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(l0, l1));
            }
          }
          if (rem_h) {
            const __m256i tail_mask = load_mask_16bit_avx2(rem_h);
            const int y = bh16;
            const __m256i l0 = _mm256_and_si256(
                _mm256_loadu_si256((const __m256i *)(L_col[c0] + y + r0)),
                tail_mask);
            const __m256i r0v = _mm256_and_si256(
                _mm256_loadu_si256((const __m256i *)(R_col[c0] + y + r0)),
                tail_mask);
            for (int r1 = r1_start; r1 < win; ++r1) {
              const __m256i l1 =
                  _mm256_loadu_si256((const __m256i *)(L_col[c1] + y + r1));
              const __m256i r1v =
                  _mm256_loadu_si256((const __m256i *)(R_col[c1] + y + r1));
              acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(r0v, r1v));
              acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(l0, l1));
            }
          }
          for (int r1 = r1_start; r1 < win; ++r1) {
            const int64_t dh_val = hadd_i32_to_i64_avx2(&acc[r1]);
            delta_h[pair_idx][r0][r1] =
                (y_base == 0) ? dh_val : delta_h[pair_idx][r0][r1] + dh_val;
          }
        }
      }
    }
    y_base += HBD_WIENER_STRIP;
  } while (y_base < height);

  int pair_idx = 0;
  for (int c0 = 0; c0 < w1; ++c0) {
    for (int c1 = c0; c1 < w1; ++c1, ++pair_idx) {
      const int src_blk = c0 * win * win2 + c1 * win;
      const int dst_blk = (c0 + 1) * win * win2 + (c1 + 1) * win;
      for (int r0 = 0; r0 < win; ++r0) {
        const int r1_start = (c0 == c1) ? r0 : 0;
        for (int r1 = r1_start; r1 < win; ++r1) {
          H[dst_blk + r0 * win2 + r1] =
              H[src_blk + r0 * win2 + r1] + delta_h[pair_idx][r0][r1];
        }
      }
    }
  }
}

static void compute_stats_highbd_win_avx2(const uint8_t *dgd8,
                                          const uint8_t *src8, int h_start,
                                          int h_end, int v_start, int v_end,
                                          int dgd_stride, int src_stride,
                                          int64_t *M, int64_t *H,
                                          aom_bit_depth_t bit_depth, int win) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(bit_depth == AOM_BITS_8 || bit_depth == AOM_BITS_10 ||
         bit_depth == AOM_BITS_12);
  const int width = h_end - h_start;
  const int height = v_end - v_start;
  assert(width > 0 && height > 0);
  const int win2 = win * win;
  const int halfwin = win >> 1;
  const uint16_t *src = CONVERT_TO_SHORTPTR(src8);
  const uint16_t *dgd = CONVERT_TO_SHORTPTR(dgd8);
  const uint16_t avg =
      find_average_highbd_avx2(dgd, h_start, h_end, v_start, v_end, dgd_stride);

  const uint16_t *src_start = src + (ptrdiff_t)v_start * src_stride + h_start;
  const uint16_t *dgd_win =
      dgd + (ptrdiff_t)(v_start - halfwin) * dgd_stride + (h_start - halfwin);

  DECLARE_ALIGNED(32, __m256i, M_acc[WIENER_WIN][WIENER_WIN]);
  DECLARE_ALIGNED(32, __m256i, Top_acc[WIENER_WIN][WIENER_WIN]);
  DECLARE_ALIGNED(32, __m256i, Left_acc[WIENER_WIN][WIENER_WIN]);
  const __m256i zero = _mm256_setzero_si256();
  for (int c = 0; c < win; ++c) {
    for (int r = 0; r < win; ++r) {
      M_acc[c][r] = zero;
      Top_acc[c][r] = zero;
      Left_acc[c][r] = zero;
    }
  }

  DECLARE_ALIGNED(32, int16_t, s_tile[HBD_WIENER_TILE_H][HBD_WIENER_TILE_W]);
  DECLARE_ALIGNED(32, int16_t, d_tile[HBD_WIENER_DGD_H][HBD_WIENER_DGD_W]);
  // Keep per-lane int32 sums within INT32_MAX: 12-bit 4x128 accumulates 32
  // pairs (32 * 2 * 4095^2 = 1.07e9); <= 10-bit 16x128 accumulates 128 pairs
  // (128 * 2 * 1023^2 = 2.68e8).
  const int tile_h_max =
      (bit_depth == AOM_BITS_12) ? HBD_WIENER_TILE_H_12B : HBD_WIENER_TILE_H;

  for (int y_base = 0; y_base < height; y_base += tile_h_max) {
    const int th = AOMMIN(tile_h_max, height - y_base);
    for (int x_base = 0; x_base < width; x_base += HBD_WIENER_TILE_W) {
      const int tw = AOMMIN(HBD_WIENER_TILE_W, width - x_base);
      const int dw = tw + win - 1;

      for (int y = 0; y < th; ++y) {
        sub_avg_row_highbd_avx2(
            src_start + (ptrdiff_t)(y_base + y) * src_stride + x_base,
            s_tile[y], tw, avg);
      }
      for (int y = 0; y < th + win - 1; ++y) {
        sub_avg_row_highbd_avx2(
            dgd_win + (ptrdiff_t)(y_base + y) * dgd_stride + x_base, d_tile[y],
            dw, avg);
        _mm256_storeu_si256((__m256i *)(d_tile[y] + dw), zero);
      }

      if (win == WIENER_WIN) {
        acc_area_win7_tile_avx2(s_tile, d_tile, th, tw, M_acc, Top_acc,
                                Left_acc);
      } else {
        acc_area_win5_tile_avx2(s_tile, d_tile, th, tw, M_acc, Top_acc,
                                Left_acc);
      }
    }
  }

  // Reduce border accumulators into M, top row of H, and left border of H.
  for (int c = 0; c < win; ++c) {
    for (int r = 0; r < win; ++r) {
      store_hadd_one_64_avx2(&M[c * win + r], &M_acc[c][r]);
      store_hadd_one_64_avx2(&H[c * win + r], &Top_acc[c][r]);
    }
  }
  for (int c = 1; c < win; ++c) {
    for (int r = 1; r < win; ++r) {
      store_hadd_one_64_avx2(&H[r * win2 + c * win], &Left_acc[c][r]);
    }
  }

  compute_vert_deltas_highbd_avx2(dgd_win, dgd_stride, width, height, avg, win,
                                  H);
  compute_horiz_deltas_highbd_avx2(dgd_win, dgd_stride, width, height, avg, win,
                                   H);

  // Scale upper-triangular H and M to 8-bit range before mirroring.
  if (bit_depth == AOM_BITS_10) {
    for (int i = 0; i < win2; ++i) {
      M[i] /= 4;
      for (int j = i; j < win2; ++j) {
        H[i * win2 + j] /= 4;
      }
    }
  } else if (bit_depth == AOM_BITS_12) {
    for (int i = 0; i < win2; ++i) {
      M[i] /= 16;
      for (int j = i; j < win2; ++j) {
        H[i * win2 + j] /= 16;
      }
    }
  }

  fill_lower_triag_elements_avx2(win2, H);
}

void av1_compute_stats_highbd_avx2(int wiener_win, const uint8_t *dgd8,
                                   const uint8_t *src8, int16_t *dgd_avg,
                                   int16_t *src_avg, int h_start, int h_end,
                                   int v_start, int v_end, int dgd_stride,
                                   int src_stride, int64_t *M, int64_t *H,
                                   aom_bit_depth_t bit_depth) {
  if (wiener_win == WIENER_WIN || wiener_win == WIENER_WIN_CHROMA) {
    (void)dgd_avg;
    (void)src_avg;
    compute_stats_highbd_win_avx2(dgd8, src8, h_start, h_end, v_start, v_end,
                                  dgd_stride, src_stride, M, H, bit_depth,
                                  wiener_win);
  } else {
    av1_compute_stats_highbd_c(wiener_win, dgd8, src8, dgd_avg, src_avg,
                               h_start, h_end, v_start, v_end, dgd_stride,
                               src_stride, M, H, bit_depth);
  }
}
#undef HBD_WIENER_MAX_PAIRS
#undef HBD_WIENER_STRIP_PAD
#undef HBD_WIENER_STRIP
#undef HBD_WIENER_DGD_W
#undef HBD_WIENER_DGD_H
#undef HBD_WIENER_TILE_W
#undef HBD_WIENER_TILE_H_12B
#undef HBD_WIENER_TILE_H
#endif  // CONFIG_AV1_HIGHBITDEPTH

static inline int32_t calc_sum_of_register(__m256i src) {
  const __m128i src_l = _mm256_castsi256_si128(src);
  const __m128i src_h = _mm256_extracti128_si256(src, 1);
  const __m128i sum = _mm_add_epi32(src_l, src_h);
  const __m128i dst0 = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
  const __m128i dst1 = _mm_add_epi32(dst0, _mm_srli_si128(dst0, 4));
  return _mm_cvtsi128_si32(dst1);
}

static inline void transpose_64bit_4x4_avx2(const __m256i *const src,
                                            __m256i *const dst) {
  // Unpack 64 bit elements. Goes from:
  // src[0]: 00 01 02 03
  // src[1]: 10 11 12 13
  // src[2]: 20 21 22 23
  // src[3]: 30 31 32 33
  // to:
  // reg0:    00 10 02 12
  // reg1:    20 30 22 32
  // reg2:    01 11 03 13
  // reg3:    21 31 23 33
  const __m256i reg0 = _mm256_unpacklo_epi64(src[0], src[1]);
  const __m256i reg1 = _mm256_unpacklo_epi64(src[2], src[3]);
  const __m256i reg2 = _mm256_unpackhi_epi64(src[0], src[1]);
  const __m256i reg3 = _mm256_unpackhi_epi64(src[2], src[3]);

  // Unpack 64 bit elements resulting in:
  // dst[0]: 00 10 20 30
  // dst[1]: 01 11 21 31
  // dst[2]: 02 12 22 32
  // dst[3]: 03 13 23 33
  dst[0] = _mm256_inserti128_si256(reg0, _mm256_castsi256_si128(reg1), 1);
  dst[1] = _mm256_inserti128_si256(reg2, _mm256_castsi256_si128(reg3), 1);
  dst[2] = _mm256_inserti128_si256(reg1, _mm256_extracti128_si256(reg0, 1), 0);
  dst[3] = _mm256_inserti128_si256(reg3, _mm256_extracti128_si256(reg2, 1), 0);
}

// When we load 32 values of int8_t type and need less than 32 values for
// processing, the below mask is used to make the extra values zero.
static const int8_t mask_8bit[32] = {
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  // 16 bytes
  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   // 16 bytes
};

static inline uint8_t calc_dgd_buf_avg_avx2(const uint8_t *src, int32_t h_start,
                                            int32_t h_end, int32_t v_start,
                                            int32_t v_end, int32_t stride) {
  const uint8_t *src_temp = src + v_start * stride + h_start;
  const __m256i zero = _mm256_setzero_si256();
  const int32_t width = h_end - h_start;
  const int32_t height = v_end - v_start;
  const int32_t wd_beyond_mul32 = width & 31;
  const int32_t wd_mul32 = width - wd_beyond_mul32;
  __m128i mask_low, mask_high;
  __m256i ss = zero;

  // When width is not multiple of 32, it still loads 32 and to make the data
  // which is extra (beyond required) as zero using the below mask.
  if (wd_beyond_mul32 >= 16) {
    mask_low = _mm_set1_epi8(-1);
    mask_high = _mm_loadu_si128((__m128i *)(&mask_8bit[32 - wd_beyond_mul32]));
  } else {
    mask_low = _mm_loadu_si128((__m128i *)(&mask_8bit[16 - wd_beyond_mul32]));
    mask_high = _mm_setzero_si128();
  }
  const __m256i mask =
      _mm256_inserti128_si256(_mm256_castsi128_si256(mask_low), mask_high, 1);

  int32_t proc_ht = 0;
  do {
    // Process width in multiple of 32.
    int32_t proc_wd = 0;
    while (proc_wd < wd_mul32) {
      const __m256i s_0 = _mm256_loadu_si256((__m256i *)(src_temp + proc_wd));
      const __m256i sad_0 = _mm256_sad_epu8(s_0, zero);
      ss = _mm256_add_epi32(ss, sad_0);
      proc_wd += 32;
    }

    // Process the remaining width.
    if (wd_beyond_mul32) {
      const __m256i s_0 = _mm256_loadu_si256((__m256i *)(src_temp + proc_wd));
      const __m256i s_m_0 = _mm256_and_si256(s_0, mask);
      const __m256i sad_0 = _mm256_sad_epu8(s_m_0, zero);
      ss = _mm256_add_epi32(ss, sad_0);
    }
    src_temp += stride;
    proc_ht++;
  } while (proc_ht < height);

  const uint32_t sum = calc_sum_of_register(ss);
  const uint8_t avg = sum / (width * height);
  return avg;
}

// Fills lower-triangular elements of H buffer from upper triangular elements of
// the same
static inline void fill_lower_triag_elements_avx2(const int32_t wiener_win2,
                                                  int64_t *const H) {
  for (int32_t i = 0; i < wiener_win2 - 1; i += 4) {
    __m256i in[4], out[4];

    in[0] = _mm256_loadu_si256((__m256i *)(H + (i + 0) * wiener_win2 + i + 1));
    in[1] = _mm256_loadu_si256((__m256i *)(H + (i + 1) * wiener_win2 + i + 1));
    in[2] = _mm256_loadu_si256((__m256i *)(H + (i + 2) * wiener_win2 + i + 1));
    in[3] = _mm256_loadu_si256((__m256i *)(H + (i + 3) * wiener_win2 + i + 1));

    transpose_64bit_4x4_avx2(in, out);

    _mm_storel_epi64((__m128i *)(H + (i + 1) * wiener_win2 + i),
                     _mm256_castsi256_si128(out[0]));
    _mm_storeu_si128((__m128i *)(H + (i + 2) * wiener_win2 + i),
                     _mm256_castsi256_si128(out[1]));
    _mm256_storeu_si256((__m256i *)(H + (i + 3) * wiener_win2 + i), out[2]);
    _mm256_storeu_si256((__m256i *)(H + (i + 4) * wiener_win2 + i), out[3]);

    for (int32_t j = i + 5; j < wiener_win2; j += 4) {
      in[0] = _mm256_loadu_si256((__m256i *)(H + (i + 0) * wiener_win2 + j));
      in[1] = _mm256_loadu_si256((__m256i *)(H + (i + 1) * wiener_win2 + j));
      in[2] = _mm256_loadu_si256((__m256i *)(H + (i + 2) * wiener_win2 + j));
      in[3] = _mm256_loadu_si256((__m256i *)(H + (i + 3) * wiener_win2 + j));

      transpose_64bit_4x4_avx2(in, out);

      _mm256_storeu_si256((__m256i *)(H + (j + 0) * wiener_win2 + i), out[0]);
      _mm256_storeu_si256((__m256i *)(H + (j + 1) * wiener_win2 + i), out[1]);
      _mm256_storeu_si256((__m256i *)(H + (j + 2) * wiener_win2 + i), out[2]);
      _mm256_storeu_si256((__m256i *)(H + (j + 3) * wiener_win2 + i), out[3]);
    }
  }
}

#if WIENER_STATS_DOWNSAMPLE_FACTOR != 4
#error "DS AVX2 Wiener kernels assume WIENER_STATS_DOWNSAMPLE_FACTOR == 4"
#endif

#define WIENER_TILE_H_LOWBD 16
#define WIENER_DGD_H_LOWBD (WIENER_TILE_H_LOWBD + WIENER_WIN - 1)
#define WIENER_DS_TILE_H 8
#define WIENER_DS_DGD_H \
  (WIENER_STATS_DOWNSAMPLE_FACTOR * (WIENER_DS_TILE_H - 1) + WIENER_WIN)
#define WIENER_DS_DGD_W (WIENER_TILE_W + 16)
#define WIENER_DS_STRIP 64
#define WIENER_DS_STRIP_PAD (WIENER_DS_STRIP + 16)
#define WIENER_STRIP 256
#define WIENER_STRIP_PAD (WIENER_STRIP + 32)

// Accumulate vertical shift-invariance border deltas B - T across one
// strip of width bw (<= 256: max 16 * 4 * 255^2 = 4.16e6 < INT32_MAX).
static inline void acc_vert_deltas_rows_avx2(
    const int16_t T_row[][WIENER_STRIP_PAD],
    const int16_t B_row[][WIENER_STRIP_PAD], int bw, int win, bool first_strip,
    int64_t delta_v[WIENER_WIN][WIENER_WIN - 1][WIENER_WIN - 1]) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(bw > 0 && bw <= WIENER_STRIP);
  const int w1 = win - 1;
  const int bw16 = bw & ~15;
  const int rem_w = bw & 15;
  const __m256i zero = _mm256_setzero_si256();

  for (int c1 = 0; c1 < win; ++c1) {
    for (int r0 = 0; r0 < w1; ++r0) {
      const int r1_start = (c1 == 0) ? r0 : 0;
      __m256i acc[WIENER_WIN - 1];
      for (int r1 = 0; r1 < WIENER_WIN - 1; ++r1) acc[r1] = zero;

      for (int x = 0; x < bw16; x += 16) {
        const __m256i t0 = _mm256_load_si256((const __m256i *)(T_row[r0] + x));
        const __m256i b0 = _mm256_load_si256((const __m256i *)(B_row[r0] + x));
        for (int r1 = r1_start; r1 < w1; ++r1) {
          const __m256i t1 =
              _mm256_loadu_si256((const __m256i *)(T_row[r1] + x + c1));
          const __m256i b1 =
              _mm256_loadu_si256((const __m256i *)(B_row[r1] + x + c1));
          acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(b0, b1));
          acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(t0, t1));
        }
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = bw16;
        const __m256i t0 = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(T_row[r0] + x)), tail_mask);
        const __m256i b0 = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(B_row[r0] + x)), tail_mask);
        for (int r1 = r1_start; r1 < w1; ++r1) {
          const __m256i t1 =
              _mm256_loadu_si256((const __m256i *)(T_row[r1] + x + c1));
          const __m256i b1 =
              _mm256_loadu_si256((const __m256i *)(B_row[r1] + x + c1));
          acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(b0, b1));
          acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(t0, t1));
        }
      }
      for (int r1 = r1_start; r1 < w1; ++r1) {
        const __m256i acc_v = acc[r1];
        const int64_t dv_val = hadd_i32_to_i64_avx2(&acc_v);
        delta_v[c1][r0][r1] =
            first_strip ? dv_val : delta_v[c1][r0][r1] + dv_val;
      }
    }
  }
}

// Reconstruct column-0 rows r0+1 from rows r0 using accumulated delta_v.
static inline void apply_vert_deltas_avx2(
    int win, const int64_t delta_v[WIENER_WIN][WIENER_WIN - 1][WIENER_WIN - 1],
    int64_t *H) {
  const int win2 = win * win;
  const int w1 = win - 1;
  for (int r0 = 0; r0 < w1; ++r0) {
    for (int r1 = r0; r1 < w1; ++r1) {
      H[(r0 + 1) * win2 + (r1 + 1)] = H[r0 * win2 + r1] + delta_v[0][r0][r1];
    }
  }
  for (int c1 = 1; c1 < win; ++c1) {
    for (int r0 = 0; r0 < w1; ++r0) {
      for (int r1 = 0; r1 < w1; ++r1) {
        H[(r0 + 1) * win2 + c1 * win + (r1 + 1)] =
            H[r0 * win2 + c1 * win + r1] + delta_v[c1][r0][r1];
      }
    }
  }
}

// Accumulate horizontal border deltas R - L across one strip of height bh
// (<= 256: max 16 * 4 * 255^2 = 4.16e6 < INT32_MAX) directly into the
// unpopulated off-column-0 upper-triangular blocks H[(c0 + 1, c1 + 1)],
// leaving column-0 blocks H[(0, c1)] intact.
static inline void acc_horiz_deltas_cols_avx2(
    const int16_t L_col[][WIENER_STRIP_PAD],
    const int16_t R_col[][WIENER_STRIP_PAD], int bh, int win, bool first_strip,
    int64_t *H) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(bh > 0 && bh <= WIENER_STRIP);
  const int win2 = win * win;
  const int w1 = win - 1;
  const int bh16 = bh & ~15;
  const int rem_h = bh & 15;
  const __m256i zero = _mm256_setzero_si256();

  for (int c0 = 0; c0 < w1; ++c0) {
    for (int c1 = c0; c1 < w1; ++c1) {
      const int dst_blk = (c0 + 1) * win * win2 + (c1 + 1) * win;
      for (int r0 = 0; r0 < win; ++r0) {
        const int r1_start = (c0 == c1) ? r0 : 0;
        __m256i acc[WIENER_WIN];
        for (int r1 = 0; r1 < WIENER_WIN; ++r1) acc[r1] = zero;

        for (int y = 0; y < bh16; y += 16) {
          const __m256i l0 =
              _mm256_loadu_si256((const __m256i *)(L_col[c0] + y + r0));
          const __m256i r0v =
              _mm256_loadu_si256((const __m256i *)(R_col[c0] + y + r0));
          for (int r1 = r1_start; r1 < win; ++r1) {
            const __m256i l1 =
                _mm256_loadu_si256((const __m256i *)(L_col[c1] + y + r1));
            const __m256i r1v =
                _mm256_loadu_si256((const __m256i *)(R_col[c1] + y + r1));
            acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(r0v, r1v));
            acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(l0, l1));
          }
        }
        if (rem_h) {
          const __m256i tail_mask = load_mask_16bit_avx2(rem_h);
          const int y = bh16;
          const __m256i l0 = _mm256_and_si256(
              _mm256_loadu_si256((const __m256i *)(L_col[c0] + y + r0)),
              tail_mask);
          const __m256i r0v = _mm256_and_si256(
              _mm256_loadu_si256((const __m256i *)(R_col[c0] + y + r0)),
              tail_mask);
          for (int r1 = r1_start; r1 < win; ++r1) {
            const __m256i l1 =
                _mm256_loadu_si256((const __m256i *)(L_col[c1] + y + r1));
            const __m256i r1v =
                _mm256_loadu_si256((const __m256i *)(R_col[c1] + y + r1));
            acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(r0v, r1v));
            acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(l0, l1));
          }
        }
        for (int r1 = r1_start; r1 < win; ++r1) {
          const __m256i acc_v = acc[r1];
          const int64_t dh_val = hadd_i32_to_i64_avx2(&acc_v);
          const int idx = dst_blk + r0 * win2 + r1;
          H[idx] = first_strip ? dh_val : H[idx] + dh_val;
        }
      }
    }
  }
}

// Prefix-sum H[(c0 + 1, c1 + 1)] += H[(c0, c1)] in ascending c0 order so
// staged horizontal deltas reconstruct all upper-triangular blocks in place.
static inline void apply_horiz_deltas_avx2(int win, int64_t *H) {
  const int win2 = win * win;
  const int w1 = win - 1;
  for (int c0 = 0; c0 < w1; ++c0) {
    for (int c1 = c0; c1 < w1; ++c1) {
      const int src_blk = c0 * win * win2 + c1 * win;
      const int dst_blk = (c0 + 1) * win * win2 + (c1 + 1) * win;
      for (int r0 = 0; r0 < win; ++r0) {
        const int r1_start = (c0 == c1) ? r0 : 0;
        for (int r1 = r1_start; r1 < win; ++r1) {
          H[dst_blk + r0 * win2 + r1] += H[src_blk + r0 * win2 + r1];
        }
      }
    }
  }
}

// Subtract avg from len uint8_t pixels into int16_t dst and zero-pad
// [len..zero_end) using AVX2 stores to avoid per-row memset@PLT calls.
// Zero stores write up to 15 elements past zero_end; dst must hold at least
// ((zero_end + 15) & ~15) elements.
static inline void sub_avg_row_lowbd_avx2(const uint8_t *src, int16_t *dst,
                                          int len, int zero_end, uint8_t avg) {
  assert(len > 0 && zero_end >= len && zero_end - (len & ~15) <= 32);
  const __m256i v_avg = _mm256_set1_epi16((int16_t)avg);
  int x = 0;
  for (; x <= len - 32; x += 32) {
    const __m256i s = _mm256_loadu_si256((const __m256i *)(src + x));
    const __m256i s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s));
    const __m256i s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(s, 1));
    _mm256_storeu_si256((__m256i *)(dst + x), _mm256_sub_epi16(s0, v_avg));
    _mm256_storeu_si256((__m256i *)(dst + x + 16), _mm256_sub_epi16(s1, v_avg));
  }
  if (x <= len - 16) {
    const __m256i s =
        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x)));
    _mm256_storeu_si256((__m256i *)(dst + x), _mm256_sub_epi16(s, v_avg));
    x += 16;
  }
  if (x < zero_end) {
    const __m256i zero = _mm256_setzero_si256();
    _mm256_storeu_si256((__m256i *)(dst + x), zero);
    if (x + 16 < zero_end) {
      _mm256_storeu_si256((__m256i *)(dst + x + 16), zero);
    }
  }
#if defined(__clang__)
  // len - x < 16; keep Clang from emitting dead 64-pel vector tail loops.
#pragma clang loop vectorize(disable) unroll(disable)
#endif
  for (; x < len; ++x) {
    dst[x] = (int16_t)((int)src[x] - avg);
  }
}

// Reconstruct vertical shift blocks in column 0 from Top/Bottom borders.
// AOM_NOINLINE keeps this helper's stack frame separate from sibling phases.
static AOM_NOINLINE void compute_vert_deltas_lowbd_avx2(const uint8_t *dgd_win,
                                                        int dgd_stride,
                                                        int width, int height,
                                                        uint8_t avg, int win,
                                                        int64_t *H) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(width > 0 && height > 0);
  const int w1 = win - 1;
  int64_t delta_v[WIENER_WIN][WIENER_WIN - 1][WIENER_WIN - 1];
  DECLARE_ALIGNED(32, int16_t, T_row[WIENER_WIN - 1][WIENER_STRIP_PAD]);
  DECLARE_ALIGNED(32, int16_t, B_row[WIENER_WIN - 1][WIENER_STRIP_PAD]);

  int x_base = 0;
  do {
    const int bw = AOMMIN(WIENER_STRIP, width - x_base);
    const int dw = bw + w1;
    // Pad at least 16 elements past dw (fitting within WIENER_STRIP_PAD = 288)
    // to cover shifted loads up to bw16 + w1 + 15.
    const int d_zero_end = dw + 16;
    for (int r = 0; r < w1; ++r) {
      sub_avg_row_lowbd_avx2(dgd_win + (ptrdiff_t)r * dgd_stride + x_base,
                             T_row[r], dw, d_zero_end, avg);
      sub_avg_row_lowbd_avx2(
          dgd_win + (ptrdiff_t)(height + r) * dgd_stride + x_base, B_row[r], dw,
          d_zero_end, avg);
    }
    acc_vert_deltas_rows_avx2(T_row, B_row, bw, win, x_base == 0, delta_v);
    x_base += WIENER_STRIP;
  } while (x_base < width);
  apply_vert_deltas_avx2(win, delta_v, H);
}

// Reconstruct off-column-0 upper-triangular H blocks via horizontal border
// deltas. AOM_NOINLINE keeps this frame separate from sibling phases.
static AOM_NOINLINE void compute_horiz_deltas_lowbd_avx2(const uint8_t *dgd_win,
                                                         int dgd_stride,
                                                         int width, int height,
                                                         uint8_t avg, int win,
                                                         int64_t *H) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(width > 0 && height > 0);
  const int w1 = win - 1;
  DECLARE_ALIGNED(32, int16_t, L_col[WIENER_WIN - 1][WIENER_STRIP_PAD]);
  DECLARE_ALIGNED(32, int16_t, R_col[WIENER_WIN - 1][WIENER_STRIP_PAD]);
  const __m256i zero = _mm256_setzero_si256();

  int y_base = 0;
  do {
    const int bh = AOMMIN(WIENER_STRIP, height - y_base);
    const int dh = bh + w1;
    for (int y = 0; y < dh; ++y) {
      const uint8_t *lp = dgd_win + (ptrdiff_t)(y_base + y) * dgd_stride;
      const uint8_t *rp = lp + width;
      for (int c = 0; c < w1; ++c) {
        L_col[c][y] = (int16_t)((int)lp[c] - avg);
        R_col[c][y] = (int16_t)((int)rp[c] - avg);
      }
    }
    for (int c = 0; c < w1; ++c) {
      _mm256_storeu_si256((__m256i *)(L_col[c] + dh), zero);
      _mm256_storeu_si256((__m256i *)(R_col[c] + dh), zero);
    }
    acc_horiz_deltas_cols_avx2(L_col, R_col, bh, win, y_base == 0, H);
    y_base += WIENER_STRIP;
  } while (y_base < height);
  apply_horiz_deltas_avx2(win, H);
}

// Accumulate M and the H border blocks Top_acc/Left_acc over 16x128
// mean-subtracted tiles; compute_vert_deltas_lowbd_avx2 and
// compute_horiz_deltas_lowbd_avx2 then reconstruct the remaining
// upper-triangular H blocks in sibling AOM_NOINLINE calls.
static AOM_NOINLINE void compute_area_lowbd_win_avx2(
    const uint8_t *dgd_win, const uint8_t *src_start, int width, int height,
    int dgd_stride, int src_stride, uint8_t avg, int64_t *M, int64_t *H,
    int win) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(width > 0 && height > 0);
  const int win2 = win * win;

  DECLARE_ALIGNED(32, __m256i, M_acc[WIENER_WIN][WIENER_WIN]);
  DECLARE_ALIGNED(32, __m256i, Top_acc[WIENER_WIN][WIENER_WIN]);
  DECLARE_ALIGNED(32, __m256i, Left_acc[WIENER_WIN][WIENER_WIN]);
  const size_t acc_bytes = sizeof(M_acc[0]) * win;
  memset(M_acc, 0, acc_bytes);
  memset(Top_acc, 0, acc_bytes);
  memset(Left_acc, 0, acc_bytes);

  // 16x128 tile: 128 madd pairs/lane, max 128 * 2 * 255^2 = 1.66e7 < INT32_MAX.
  DECLARE_ALIGNED(32, int16_t, s_tile[WIENER_TILE_H_LOWBD][WIENER_TILE_W]);
  DECLARE_ALIGNED(32, int16_t, d_tile[WIENER_DGD_H_LOWBD][WIENER_DGD_W]);
  for (int y_base = 0; y_base < height; y_base += WIENER_TILE_H_LOWBD) {
    const int th = AOMMIN(WIENER_TILE_H_LOWBD, height - y_base);
    for (int x_base = 0; x_base < width; x_base += WIENER_TILE_W) {
      const int tw = AOMMIN(WIENER_TILE_W, width - x_base);
      const int s_zero_end = (tw + 15) & ~15;
      const int dw = tw + win - 1;
      // Cover max shifted load index <= (s_zero_end - 16) + (win - 1) + 15 <=
      // s_zero_end + 5 within WIENER_DGD_W (160).
      const int d_zero_end = s_zero_end + 8;

      for (int y = 0; y < th; ++y) {
        sub_avg_row_lowbd_avx2(
            src_start + (ptrdiff_t)(y_base + y) * src_stride + x_base,
            s_tile[y], tw, s_zero_end, avg);
      }
      for (int y = 0; y < th + win - 1; ++y) {
        sub_avg_row_lowbd_avx2(
            dgd_win + (ptrdiff_t)(y_base + y) * dgd_stride + x_base, d_tile[y],
            dw, d_zero_end, avg);
      }

      if (win == WIENER_WIN) {
        acc_area_win7_tile_avx2(s_tile, d_tile, th, tw, M_acc, Top_acc,
                                Left_acc);
      } else {
        acc_area_win5_tile_avx2(s_tile, d_tile, th, tw, M_acc, Top_acc,
                                Left_acc);
      }
    }
  }

  for (int c = 0; c < win; ++c) {
    for (int r = 0; r < win; ++r) {
      store_hadd_one_64_avx2(&M[c * win + r], &M_acc[c][r]);
      store_hadd_one_64_avx2(&H[c * win + r], &Top_acc[c][r]);
    }
  }
  for (int c = 1; c < win; ++c) {
    for (int r = 1; r < win; ++r) {
      store_hadd_one_64_avx2(&H[r * win2 + c * win], &Left_acc[c][r]);
    }
  }
}

static inline void add_scaled_i32_to_i64_avx2(int64_t *dst, const __m256i *acc,
                                              int scale) {
  *dst += hadd_i32_to_i64_avx2(acc) * scale;
}

// Accumulate 7x7 M and column-0 H[(0, r0), (c1, r1)] across one
// stride-4 downsampled th x tw tile (8x128 tile: max 8 * 8 * 2 * 255^2 =
// 8.32e6 < INT32_MAX). Row downsampling breaks vertical shift-invariance while
// preserving horizontal shift-invariance, so all r0 = 0..6 rows are computed
// directly; lower-triangular entries in block (0, 0) are overwritten by
// fill_lower_triag_elements_avx2. AOM_NOINLINE keeps the specialized kernel
// from inlining into both full_rows and tail_weight call sites.
static AOM_NOINLINE void acc_area_ds_win7_tile_avx2(
    const int16_t s_tile[][WIENER_TILE_W],
    const int16_t d_tile[][WIENER_DS_DGD_W], int th, int tw, int scale,
    int64_t *M, int64_t *H) {
  assert(th > 0 && th <= WIENER_DS_TILE_H);
  assert(tw > 0 && tw <= WIENER_TILE_W);
  const int tw_full = tw & ~15;
  const int rem_w = tw & 15;

  for (int c1 = 0; c1 < WIENER_WIN; ++c1) {
    // Pass 1: s_tile and d_tile[4*k + 0] vs d_tile[4*k + 0..5] + c1.
    {
      __m256i m0 = _mm256_setzero_si256();
      __m256i m1 = m0, m2 = m0, m3 = m0, m4 = m0, m5 = m0;
      __m256i h0 = m0, h1 = m0, h2 = m0, h3 = m0, h4 = m0, h5 = m0;
      for (int k = 0; k < th; ++k) {
        const int16_t *sp = s_tile[k];
        const int16_t *dp = d_tile[4 * k + 0];
        const int16_t *d0p = d_tile[4 * k + 0] + c1;
        const int16_t *d1p = d_tile[4 * k + 1] + c1;
        const int16_t *d2p = d_tile[4 * k + 2] + c1;
        const int16_t *d3p = d_tile[4 * k + 3] + c1;
        const int16_t *d4p = d_tile[4 * k + 4] + c1;
        const int16_t *d5p = d_tile[4 * k + 5] + c1;
        for (int x = 0; x < tw_full; x += 16) {
          const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
          const __m256i d = _mm256_load_si256((const __m256i *)(dp + x));
          acc_dual_madd_step_avx2(&s, &d, d0p + x, &m0, &h0);
          acc_dual_madd_step_avx2(&s, &d, d1p + x, &m1, &h1);
          acc_dual_madd_step_avx2(&s, &d, d2p + x, &m2, &h2);
          acc_dual_madd_step_avx2(&s, &d, d3p + x, &m3, &h3);
          acc_dual_madd_step_avx2(&s, &d, d4p + x, &m4, &h4);
          acc_dual_madd_step_avx2(&s, &d, d5p + x, &m5, &h5);
        }
        if (rem_w) {
          const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
          const int x = tw_full;
          const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
          const __m256i d = _mm256_and_si256(
              _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
          acc_dual_madd_step_avx2(&s, &d, d0p + x, &m0, &h0);
          acc_dual_madd_step_avx2(&s, &d, d1p + x, &m1, &h1);
          acc_dual_madd_step_avx2(&s, &d, d2p + x, &m2, &h2);
          acc_dual_madd_step_avx2(&s, &d, d3p + x, &m3, &h3);
          acc_dual_madd_step_avx2(&s, &d, d4p + x, &m4, &h4);
          acc_dual_madd_step_avx2(&s, &d, d5p + x, &m5, &h5);
        }
      }
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN + 0], &m0, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN + 1], &m1, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN + 2], &m2, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN + 3], &m3, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN + 4], &m4, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN + 5], &m5, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN + 0], &h0, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN + 1], &h1, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN + 2], &h2, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN + 3], &h3, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN + 4], &h4, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN + 5], &h5, scale);
    }

    // Passes 2-4: pair (r0, r0+1) for r0 = 1, 3, 5 vs r1 = 0..5.
    for (int r0 = 1; r0 < WIENER_WIN; r0 += 2) {
      __m256i a0 = _mm256_setzero_si256();
      __m256i a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
      __m256i b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0, b5 = a0;
      for (int k = 0; k < th; ++k) {
        const int16_t *dap = d_tile[4 * k + r0];
        const int16_t *dbp = d_tile[4 * k + r0 + 1];
        const int16_t *d0p = d_tile[4 * k + 0] + c1;
        const int16_t *d1p = d_tile[4 * k + 1] + c1;
        const int16_t *d2p = d_tile[4 * k + 2] + c1;
        const int16_t *d3p = d_tile[4 * k + 3] + c1;
        const int16_t *d4p = d_tile[4 * k + 4] + c1;
        const int16_t *d5p = d_tile[4 * k + 5] + c1;
        for (int x = 0; x < tw_full; x += 16) {
          const __m256i da = _mm256_load_si256((const __m256i *)(dap + x));
          const __m256i db = _mm256_load_si256((const __m256i *)(dbp + x));
          acc_dual_madd_step_avx2(&da, &db, d0p + x, &a0, &b0);
          acc_dual_madd_step_avx2(&da, &db, d1p + x, &a1, &b1);
          acc_dual_madd_step_avx2(&da, &db, d2p + x, &a2, &b2);
          acc_dual_madd_step_avx2(&da, &db, d3p + x, &a3, &b3);
          acc_dual_madd_step_avx2(&da, &db, d4p + x, &a4, &b4);
          acc_dual_madd_step_avx2(&da, &db, d5p + x, &a5, &b5);
        }
        if (rem_w) {
          const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
          const int x = tw_full;
          const __m256i da = _mm256_and_si256(
              _mm256_load_si256((const __m256i *)(dap + x)), tail_mask);
          const __m256i db = _mm256_and_si256(
              _mm256_load_si256((const __m256i *)(dbp + x)), tail_mask);
          acc_dual_madd_step_avx2(&da, &db, d0p + x, &a0, &b0);
          acc_dual_madd_step_avx2(&da, &db, d1p + x, &a1, &b1);
          acc_dual_madd_step_avx2(&da, &db, d2p + x, &a2, &b2);
          acc_dual_madd_step_avx2(&da, &db, d3p + x, &a3, &b3);
          acc_dual_madd_step_avx2(&da, &db, d4p + x, &a4, &b4);
          acc_dual_madd_step_avx2(&da, &db, d5p + x, &a5, &b5);
        }
      }
      add_scaled_i32_to_i64_avx2(&H[r0 * WIENER_WIN2 + c1 * WIENER_WIN + 0],
                                 &a0, scale);
      add_scaled_i32_to_i64_avx2(&H[r0 * WIENER_WIN2 + c1 * WIENER_WIN + 1],
                                 &a1, scale);
      add_scaled_i32_to_i64_avx2(&H[r0 * WIENER_WIN2 + c1 * WIENER_WIN + 2],
                                 &a2, scale);
      add_scaled_i32_to_i64_avx2(&H[r0 * WIENER_WIN2 + c1 * WIENER_WIN + 3],
                                 &a3, scale);
      add_scaled_i32_to_i64_avx2(&H[r0 * WIENER_WIN2 + c1 * WIENER_WIN + 4],
                                 &a4, scale);
      add_scaled_i32_to_i64_avx2(&H[r0 * WIENER_WIN2 + c1 * WIENER_WIN + 5],
                                 &a5, scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2 + c1 * WIENER_WIN + 0], &b0, scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2 + c1 * WIENER_WIN + 1], &b1, scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2 + c1 * WIENER_WIN + 2], &b2, scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2 + c1 * WIENER_WIN + 3], &b3, scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2 + c1 * WIENER_WIN + 4], &b4, scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2 + c1 * WIENER_WIN + 5], &b5, scale);
    }

    // Pass 5: r1 = 6 (d_tile[4*k + 6] + c1) vs s_tile[k] and d_tile[4*k + 0..6]
    {
      __m256i m6 = _mm256_setzero_si256();
      __m256i h0 = m6, h1 = m6, h2 = m6, h3 = m6, h4 = m6, h5 = m6, h6 = m6;
      for (int k = 0; k < th; ++k) {
        const int16_t *sp = s_tile[k];
        const int16_t *dp0 = d_tile[4 * k + 0];
        const int16_t *dp1 = d_tile[4 * k + 1];
        const int16_t *dp2 = d_tile[4 * k + 2];
        const int16_t *dp3 = d_tile[4 * k + 3];
        const int16_t *dp4 = d_tile[4 * k + 4];
        const int16_t *dp5 = d_tile[4 * k + 5];
        const int16_t *dp6 = d_tile[4 * k + 6];
        const int16_t *w6p = dp6 + c1;
        for (int x = 0; x < tw_full; x += 16) {
          const __m256i w = _mm256_loadu_si256((const __m256i *)(w6p + x));
          m6 = _mm256_add_epi32(
              m6, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(sp + x)), w));
          h0 = _mm256_add_epi32(
              h0, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp0 + x)), w));
          h1 = _mm256_add_epi32(
              h1, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp1 + x)), w));
          h2 = _mm256_add_epi32(
              h2, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp2 + x)), w));
          h3 = _mm256_add_epi32(
              h3, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp3 + x)), w));
          h4 = _mm256_add_epi32(
              h4, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp4 + x)), w));
          h5 = _mm256_add_epi32(
              h5, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp5 + x)), w));
          h6 = _mm256_add_epi32(
              h6, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp6 + x)), w));
        }
        if (rem_w) {
          const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
          const int x = tw_full;
          const __m256i w = _mm256_and_si256(
              _mm256_loadu_si256((const __m256i *)(w6p + x)), tail_mask);
          m6 = _mm256_add_epi32(
              m6, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(sp + x)), w));
          h0 = _mm256_add_epi32(
              h0, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp0 + x)), w));
          h1 = _mm256_add_epi32(
              h1, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp1 + x)), w));
          h2 = _mm256_add_epi32(
              h2, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp2 + x)), w));
          h3 = _mm256_add_epi32(
              h3, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp3 + x)), w));
          h4 = _mm256_add_epi32(
              h4, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp4 + x)), w));
          h5 = _mm256_add_epi32(
              h5, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp5 + x)), w));
          h6 = _mm256_add_epi32(
              h6, _mm256_madd_epi16(
                      _mm256_load_si256((const __m256i *)(dp6 + x)), w));
        }
      }
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN + 6], &m6, scale);
      add_scaled_i32_to_i64_avx2(&H[0 * WIENER_WIN2 + c1 * WIENER_WIN + 6], &h0,
                                 scale);
      add_scaled_i32_to_i64_avx2(&H[1 * WIENER_WIN2 + c1 * WIENER_WIN + 6], &h1,
                                 scale);
      add_scaled_i32_to_i64_avx2(&H[2 * WIENER_WIN2 + c1 * WIENER_WIN + 6], &h2,
                                 scale);
      add_scaled_i32_to_i64_avx2(&H[3 * WIENER_WIN2 + c1 * WIENER_WIN + 6], &h3,
                                 scale);
      add_scaled_i32_to_i64_avx2(&H[4 * WIENER_WIN2 + c1 * WIENER_WIN + 6], &h4,
                                 scale);
      add_scaled_i32_to_i64_avx2(&H[5 * WIENER_WIN2 + c1 * WIENER_WIN + 6], &h5,
                                 scale);
      add_scaled_i32_to_i64_avx2(&H[6 * WIENER_WIN2 + c1 * WIENER_WIN + 6], &h6,
                                 scale);
    }
  }
}

// Accumulate 5x5 M and column-0 H[(0, r0), (c1, r1)] across one stride-4
// downsampled th x tw tile. AOM_NOINLINE keeps the specialized kernel from
// inlining into both full_rows and tail_weight call sites.
static AOM_NOINLINE void acc_area_ds_win5_tile_avx2(
    const int16_t s_tile[][WIENER_TILE_W],
    const int16_t d_tile[][WIENER_DS_DGD_W], int th, int tw, int scale,
    int64_t *M, int64_t *H) {
  assert(th > 0 && th <= WIENER_DS_TILE_H);
  assert(tw > 0 && tw <= WIENER_TILE_W);
  const int tw_full = tw & ~15;
  const int rem_w = tw & 15;

  for (int c1 = 0; c1 < WIENER_WIN_CHROMA; ++c1) {
    // Pass 1: s_tile and d_tile[4*k + 0] vs d_tile[4*k + 0..4] + c1.
    {
      __m256i m0 = _mm256_setzero_si256();
      __m256i m1 = m0, m2 = m0, m3 = m0, m4 = m0;
      __m256i h0 = m0, h1 = m0, h2 = m0, h3 = m0, h4 = m0;
      for (int k = 0; k < th; ++k) {
        const int16_t *sp = s_tile[k];
        const int16_t *dp = d_tile[4 * k + 0];
        const int16_t *d0p = d_tile[4 * k + 0] + c1;
        const int16_t *d1p = d_tile[4 * k + 1] + c1;
        const int16_t *d2p = d_tile[4 * k + 2] + c1;
        const int16_t *d3p = d_tile[4 * k + 3] + c1;
        const int16_t *d4p = d_tile[4 * k + 4] + c1;
        for (int x = 0; x < tw_full; x += 16) {
          const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
          const __m256i d = _mm256_load_si256((const __m256i *)(dp + x));
          acc_dual_madd_step_avx2(&s, &d, d0p + x, &m0, &h0);
          acc_dual_madd_step_avx2(&s, &d, d1p + x, &m1, &h1);
          acc_dual_madd_step_avx2(&s, &d, d2p + x, &m2, &h2);
          acc_dual_madd_step_avx2(&s, &d, d3p + x, &m3, &h3);
          acc_dual_madd_step_avx2(&s, &d, d4p + x, &m4, &h4);
        }
        if (rem_w) {
          const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
          const int x = tw_full;
          const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
          const __m256i d = _mm256_and_si256(
              _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
          acc_dual_madd_step_avx2(&s, &d, d0p + x, &m0, &h0);
          acc_dual_madd_step_avx2(&s, &d, d1p + x, &m1, &h1);
          acc_dual_madd_step_avx2(&s, &d, d2p + x, &m2, &h2);
          acc_dual_madd_step_avx2(&s, &d, d3p + x, &m3, &h3);
          acc_dual_madd_step_avx2(&s, &d, d4p + x, &m4, &h4);
        }
      }
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN_CHROMA + 0], &m0, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN_CHROMA + 1], &m1, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN_CHROMA + 2], &m2, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN_CHROMA + 3], &m3, scale);
      add_scaled_i32_to_i64_avx2(&M[c1 * WIENER_WIN_CHROMA + 4], &m4, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN_CHROMA + 0], &h0, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN_CHROMA + 1], &h1, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN_CHROMA + 2], &h2, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN_CHROMA + 3], &h3, scale);
      add_scaled_i32_to_i64_avx2(&H[c1 * WIENER_WIN_CHROMA + 4], &h4, scale);
    }

    // Passes 2-3: pair (r0, r0+1) for r0 = 1, 3 vs r1 = 0..4.
    for (int r0 = 1; r0 < WIENER_WIN_CHROMA; r0 += 2) {
      __m256i a0 = _mm256_setzero_si256();
      __m256i a1 = a0, a2 = a0, a3 = a0, a4 = a0;
      __m256i b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0;
      for (int k = 0; k < th; ++k) {
        const int16_t *dap = d_tile[4 * k + r0];
        const int16_t *dbp = d_tile[4 * k + r0 + 1];
        const int16_t *d0p = d_tile[4 * k + 0] + c1;
        const int16_t *d1p = d_tile[4 * k + 1] + c1;
        const int16_t *d2p = d_tile[4 * k + 2] + c1;
        const int16_t *d3p = d_tile[4 * k + 3] + c1;
        const int16_t *d4p = d_tile[4 * k + 4] + c1;
        for (int x = 0; x < tw_full; x += 16) {
          const __m256i da = _mm256_load_si256((const __m256i *)(dap + x));
          const __m256i db = _mm256_load_si256((const __m256i *)(dbp + x));
          acc_dual_madd_step_avx2(&da, &db, d0p + x, &a0, &b0);
          acc_dual_madd_step_avx2(&da, &db, d1p + x, &a1, &b1);
          acc_dual_madd_step_avx2(&da, &db, d2p + x, &a2, &b2);
          acc_dual_madd_step_avx2(&da, &db, d3p + x, &a3, &b3);
          acc_dual_madd_step_avx2(&da, &db, d4p + x, &a4, &b4);
        }
        if (rem_w) {
          const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
          const int x = tw_full;
          const __m256i da = _mm256_and_si256(
              _mm256_load_si256((const __m256i *)(dap + x)), tail_mask);
          const __m256i db = _mm256_and_si256(
              _mm256_load_si256((const __m256i *)(dbp + x)), tail_mask);
          acc_dual_madd_step_avx2(&da, &db, d0p + x, &a0, &b0);
          acc_dual_madd_step_avx2(&da, &db, d1p + x, &a1, &b1);
          acc_dual_madd_step_avx2(&da, &db, d2p + x, &a2, &b2);
          acc_dual_madd_step_avx2(&da, &db, d3p + x, &a3, &b3);
          acc_dual_madd_step_avx2(&da, &db, d4p + x, &a4, &b4);
        }
      }
      add_scaled_i32_to_i64_avx2(
          &H[r0 * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 0], &a0, scale);
      add_scaled_i32_to_i64_avx2(
          &H[r0 * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 1], &a1, scale);
      add_scaled_i32_to_i64_avx2(
          &H[r0 * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 2], &a2, scale);
      add_scaled_i32_to_i64_avx2(
          &H[r0 * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 3], &a3, scale);
      add_scaled_i32_to_i64_avx2(
          &H[r0 * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 4], &a4, scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 0], &b0,
          scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 1], &b1,
          scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 2], &b2,
          scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 3], &b3,
          scale);
      add_scaled_i32_to_i64_avx2(
          &H[(r0 + 1) * WIENER_WIN2_CHROMA + c1 * WIENER_WIN_CHROMA + 4], &b4,
          scale);
    }
  }
}

// Accumulate downsampled horizontal border deltas across one strip of bh
// sampled rows (<= 64: max 4 * 4 * 255^2 = 1.04e6 < INT32_MAX). Callers
// zero-pad [bh..bh+15], so all tail lanes in [0..bh) steps are zero.
static inline void acc_horiz_deltas_ds_cols_avx2(
    const int16_t L_col[][WIENER_WIN][WIENER_DS_STRIP_PAD],
    const int16_t R_col[][WIENER_WIN][WIENER_DS_STRIP_PAD], int bh, int win,
    bool first_strip, int64_t *H) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(bh > 0 && bh <= WIENER_DS_STRIP);
  const int win2 = win * win;
  const int w1 = win - 1;
  const __m256i zero = _mm256_setzero_si256();
  for (int c0 = 0; c0 < w1; ++c0) {
    for (int c1 = c0; c1 < w1; ++c1) {
      const int dst_blk = (c0 + 1) * win * win2 + (c1 + 1) * win;
      for (int r0 = 0; r0 < win; ++r0) {
        const int r1_start = (c0 == c1) ? r0 : 0;
        __m256i acc[WIENER_WIN];
        for (int r1 = 0; r1 < WIENER_WIN; ++r1) acc[r1] = zero;

        for (int k = 0; k < bh; k += 16) {
          const __m256i l0 =
              _mm256_load_si256((const __m256i *)(L_col[c0][r0] + k));
          const __m256i r0v =
              _mm256_load_si256((const __m256i *)(R_col[c0][r0] + k));
          for (int r1 = r1_start; r1 < win; ++r1) {
            const __m256i l1 =
                _mm256_load_si256((const __m256i *)(L_col[c1][r1] + k));
            const __m256i r1v =
                _mm256_load_si256((const __m256i *)(R_col[c1][r1] + k));
            acc[r1] = _mm256_add_epi32(acc[r1], _mm256_madd_epi16(r0v, r1v));
            acc[r1] = _mm256_sub_epi32(acc[r1], _mm256_madd_epi16(l0, l1));
          }
        }
        for (int r1 = r1_start; r1 < win; ++r1) {
          const __m256i acc_v = acc[r1];
          const int64_t dh_val = hadd_i32_to_i64_avx2(&acc_v);
          const int idx = dst_blk + r0 * win2 + r1;
          H[idx] = first_strip ? dh_val : H[idx] + dh_val;
        }
      }
    }
  }
}

// Reconstruct off-column-0 upper-triangular H blocks via downsampled border
// deltas. AOM_NOINLINE keeps this stack frame separate from the area phase.
static AOM_NOINLINE void compute_horiz_deltas_ds_lowbd_avx2(
    const uint8_t *dgd_win, int dgd_stride, int width, int full_rows,
    int tail_weight, uint8_t avg, int win, int64_t *H) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(width > 0);
  assert(full_rows >= 0 && tail_weight >= 0 &&
         tail_weight < WIENER_STATS_DOWNSAMPLE_FACTOR);
  assert(full_rows > 0 || tail_weight > 0);
  const int win2 = win * win;
  const int w1 = win - 1;
  DECLARE_ALIGNED(32, int16_t,
                  L_col[WIENER_WIN - 1][WIENER_WIN][WIENER_DS_STRIP_PAD]);
  DECLARE_ALIGNED(32, int16_t,
                  R_col[WIENER_WIN - 1][WIENER_WIN][WIENER_DS_STRIP_PAD]);
  const __m256i zero = _mm256_setzero_si256();
  if (full_rows > 0) {
    int k_base = 0;
    do {
      const int bh = AOMMIN(WIENER_DS_STRIP, full_rows - k_base);

      for (int k = 0; k < bh; ++k) {
        const int y = (k_base + k) * WIENER_STATS_DOWNSAMPLE_FACTOR;
        for (int r = 0; r < win; ++r) {
          const uint8_t *lp = dgd_win + (ptrdiff_t)(y + r) * dgd_stride;
          const uint8_t *rp = lp + width;
          for (int c = 0; c < w1; ++c) {
            L_col[c][r][k] = (int16_t)((int)lp[c] - avg);
            R_col[c][r][k] = (int16_t)((int)rp[c] - avg);
          }
        }
      }
      for (int c = 0; c < w1; ++c) {
        for (int r = 0; r < win; ++r) {
          _mm256_storeu_si256((__m256i *)(L_col[c][r] + bh), zero);
          _mm256_storeu_si256((__m256i *)(R_col[c][r] + bh), zero);
        }
      }

      acc_horiz_deltas_ds_cols_avx2(L_col, R_col, bh, win, k_base == 0, H);
      k_base += WIENER_DS_STRIP;
    } while (k_base < full_rows);

    for (int c0 = 0; c0 < w1; ++c0) {
      for (int c1 = c0; c1 < w1; ++c1) {
        const int dst_blk = (c0 + 1) * win * win2 + (c1 + 1) * win;
        for (int r0 = 0; r0 < win; ++r0) {
          const int r1_start = (c0 == c1) ? r0 : 0;
          for (int r1 = r1_start; r1 < win; ++r1) {
            H[dst_blk + r0 * win2 + r1] *= WIENER_STATS_DOWNSAMPLE_FACTOR;
          }
        }
      }
    }
  }

  if (tail_weight > 0) {
    int16_t L_tail[WIENER_WIN - 1][WIENER_WIN];
    int16_t R_tail[WIENER_WIN - 1][WIENER_WIN];
    const int y = full_rows * WIENER_STATS_DOWNSAMPLE_FACTOR;
    for (int r = 0; r < win; ++r) {
      const uint8_t *lp = dgd_win + (ptrdiff_t)(y + r) * dgd_stride;
      const uint8_t *rp = lp + width;
      for (int c = 0; c < w1; ++c) {
        L_tail[c][r] = (int16_t)((int)lp[c] - avg);
        R_tail[c][r] = (int16_t)((int)rp[c] - avg);
      }
    }
    for (int c0 = 0; c0 < w1; ++c0) {
      for (int c1 = c0; c1 < w1; ++c1) {
        const int dst_blk = (c0 + 1) * win * win2 + (c1 + 1) * win;
        for (int r0 = 0; r0 < win; ++r0) {
          const int r1_start = (c0 == c1) ? r0 : 0;
          for (int r1 = r1_start; r1 < win; ++r1) {
            const int32_t d = (int32_t)R_tail[c0][r0] * R_tail[c1][r1] -
                              (int32_t)L_tail[c0][r0] * L_tail[c1][r1];
            const int64_t tail_delta = (int64_t)d * tail_weight;
            const int idx = dst_blk + r0 * win2 + r1;
            H[idx] = (full_rows > 0) ? H[idx] + tail_delta : tail_delta;
          }
        }
      }
    }
  }

  apply_horiz_deltas_avx2(win, H);
}

// Downsampled Wiener stats sample every WIENER_STATS_DOWNSAMPLE_FACTOR-th
// pixel row with weight 4 across full_rows rows, plus one sampled row at
// full_rows * WIENER_STATS_DOWNSAMPLE_FACTOR weighted by tail_weight when
// tail_weight > 0. Accumulates M[c1][r] and column-0 H[(0, r0), (c1, r1)]
// directly into M and H (AOM_NOINLINE keeps this frame separate from delta
// reconstruction).
static AOM_NOINLINE void compute_area_ds_lowbd_avx2(
    const uint8_t *dgd_win, const uint8_t *src_start, int width, int full_rows,
    int tail_weight, int dgd_stride, int src_stride, uint8_t avg, int64_t *M,
    int64_t *H, int win) {
  assert(win == WIENER_WIN || win == WIENER_WIN_CHROMA);
  assert(width > 0);
  assert(full_rows >= 0 && tail_weight >= 0 &&
         tail_weight < WIENER_STATS_DOWNSAMPLE_FACTOR);
  assert(full_rows > 0 || tail_weight > 0);
  const int win2 = win * win;

  memset(M, 0, sizeof(*M) * win2);
  memset(H, 0, sizeof(*H) * win * win2);

  DECLARE_ALIGNED(32, int16_t, s_tile[WIENER_DS_TILE_H][WIENER_TILE_W]);
  DECLARE_ALIGNED(32, int16_t, d_tile[WIENER_DS_DGD_H][WIENER_DS_DGD_W]);

  if (full_rows > 0) {
    for (int k_base = 0; k_base < full_rows; k_base += WIENER_DS_TILE_H) {
      const int th = AOMMIN(WIENER_DS_TILE_H, full_rows - k_base);
      const int d_rows = WIENER_STATS_DOWNSAMPLE_FACTOR * (th - 1) + win;
      for (int x_base = 0; x_base < width; x_base += WIENER_TILE_W) {
        const int tw = AOMMIN(WIENER_TILE_W, width - x_base);
        const int s_zero_end = (tw + 15) & ~15;
        const int dw = tw + win - 1;
        // Cover max shifted load index <= (s_zero_end - 16) + (win - 1) + 15
        // <= s_zero_end + 5 within WIENER_DS_DGD_W (144).
        const int d_zero_end = s_zero_end + 8;

        for (int k = 0; k < th; ++k) {
          const int y = (k_base + k) * WIENER_STATS_DOWNSAMPLE_FACTOR;
          sub_avg_row_lowbd_avx2(src_start + (ptrdiff_t)y * src_stride + x_base,
                                 s_tile[k], tw, s_zero_end, avg);
        }
        for (int dy = 0; dy < d_rows; ++dy) {
          const int y = k_base * WIENER_STATS_DOWNSAMPLE_FACTOR + dy;
          sub_avg_row_lowbd_avx2(dgd_win + (ptrdiff_t)y * dgd_stride + x_base,
                                 d_tile[dy], dw, d_zero_end, avg);
        }

        if (win == WIENER_WIN) {
          acc_area_ds_win7_tile_avx2(s_tile, d_tile, th, tw,
                                     WIENER_STATS_DOWNSAMPLE_FACTOR, M, H);
        } else {
          acc_area_ds_win5_tile_avx2(s_tile, d_tile, th, tw,
                                     WIENER_STATS_DOWNSAMPLE_FACTOR, M, H);
        }
      }
    }
  }

  if (tail_weight > 0) {
    const int y_tail = full_rows * WIENER_STATS_DOWNSAMPLE_FACTOR;
    for (int x_base = 0; x_base < width; x_base += WIENER_TILE_W) {
      const int tw = AOMMIN(WIENER_TILE_W, width - x_base);
      const int s_zero_end = (tw + 15) & ~15;
      const int dw = tw + win - 1;
      const int d_zero_end = s_zero_end + 8;

      sub_avg_row_lowbd_avx2(
          src_start + (ptrdiff_t)y_tail * src_stride + x_base, s_tile[0], tw,
          s_zero_end, avg);
      for (int dy = 0; dy < win; ++dy) {
        sub_avg_row_lowbd_avx2(
            dgd_win + (ptrdiff_t)(y_tail + dy) * dgd_stride + x_base,
            d_tile[dy], dw, d_zero_end, avg);
      }
      if (win == WIENER_WIN) {
        acc_area_ds_win7_tile_avx2(s_tile, d_tile, 1, tw, tail_weight, M, H);
      } else {
        acc_area_ds_win5_tile_avx2(s_tile, d_tile, 1, tw, tail_weight, M, H);
      }
    }
  }
}

#undef WIENER_STRIP_PAD
#undef WIENER_STRIP
#undef WIENER_DS_STRIP_PAD
#undef WIENER_DS_STRIP
#undef WIENER_DS_DGD_W
#undef WIENER_DS_DGD_H
#undef WIENER_DS_TILE_H
#undef WIENER_DGD_H_LOWBD
#undef WIENER_TILE_H_LOWBD
#undef WIENER_DGD_W
#undef WIENER_TILE_W

void av1_compute_stats_avx2(int wiener_win, const uint8_t *dgd,
                            const uint8_t *src, int16_t *dgd_avg,
                            int16_t *src_avg, int h_start, int h_end,
                            int v_start, int v_end, int dgd_stride,
                            int src_stride, int64_t *M, int64_t *H,
                            int use_downsampled_wiener_stats) {
  if (wiener_win != WIENER_WIN && wiener_win != WIENER_WIN_CHROMA) {
    // Currently, libaom supports Wiener filter processing with window sizes as
    // WIENER_WIN_CHROMA(5) and WIENER_WIN(7). For any other window size, SIMD
    // support is not facilitated. Hence, invoke C function for the same.
    av1_compute_stats_c(wiener_win, dgd, src, dgd_avg, src_avg, h_start, h_end,
                        v_start, v_end, dgd_stride, src_stride, M, H,
                        use_downsampled_wiener_stats);
    return;
  }

  // Tiled stack-buffer accumulation does not use external scratch buffers.
  (void)dgd_avg;
  (void)src_avg;
  const int width = h_end - h_start;
  const int height = v_end - v_start;
  assert(width > 0 && height > 0);
  const int halfwin = wiener_win >> 1;
  const uint8_t avg =
      calc_dgd_buf_avg_avx2(dgd, h_start, h_end, v_start, v_end, dgd_stride);
  const uint8_t *src_start = src + (ptrdiff_t)v_start * src_stride + h_start;
  const uint8_t *dgd_win =
      dgd + (ptrdiff_t)(v_start - halfwin) * dgd_stride + (h_start - halfwin);

  // Run area accumulation and border-delta reconstruction as sibling
  // AOM_NOINLINE calls so their stack frames are not merged into this caller.
  if (use_downsampled_wiener_stats) {
    const int full_rows = height / WIENER_STATS_DOWNSAMPLE_FACTOR;
    const int tail_weight = height & (WIENER_STATS_DOWNSAMPLE_FACTOR - 1);
    compute_area_ds_lowbd_avx2(dgd_win, src_start, width, full_rows,
                               tail_weight, dgd_stride, src_stride, avg, M, H,
                               wiener_win);
    compute_horiz_deltas_ds_lowbd_avx2(dgd_win, dgd_stride, width, full_rows,
                                       tail_weight, avg, wiener_win, H);
  } else {
    // Non-DS: vertical deltas must finish column-0 rows from Top/Bottom
    // before horizontal deltas reconstruct off-column-0 blocks (c0+1, c1+1).
    compute_area_lowbd_win_avx2(dgd_win, src_start, width, height, dgd_stride,
                                src_stride, avg, M, H, wiener_win);
    compute_vert_deltas_lowbd_avx2(dgd_win, dgd_stride, width, height, avg,
                                   wiener_win, H);
    compute_horiz_deltas_lowbd_avx2(dgd_win, dgd_stride, width, height, avg,
                                    wiener_win, H);
  }
  fill_lower_triag_elements_avx2(wiener_win * wiener_win, H);
}

static inline __m256i pair_set_epi16(int a, int b) {
  return _mm256_set1_epi32(
      (int32_t)(((uint16_t)(a)) | (((uint32_t)(uint16_t)(b)) << 16)));
}

static inline __m256i load_shuffled_u8_to_epi16(const uint8_t *ptr) {
  const __m128i raw = xx_loadu_128(ptr);
  const __m128i shuffled = _mm_shuffle_epi32(raw, _MM_SHUFFLE(3, 1, 2, 0));
  return _mm256_cvtepu8_epi16(shuffled);
}

// Equivalent to calling load_shuffled_u8_to_epi16() on ptr and ptr + 16, but
// uses a single 32-byte load and an in-lane dword shuffle.
static inline void load_shuffled_u8_32_to_epi16(const uint8_t *ptr,
                                                __m256i *out_a,
                                                __m256i *out_b) {
  const __m256i raw = yy_loadu_256(ptr);
  const __m256i shuffled = _mm256_shuffle_epi32(raw, _MM_SHUFFLE(3, 1, 2, 0));
  *out_a = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(shuffled));
  *out_b = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(shuffled, 1));
}

static inline __m256i load_shuffled_u8_dual8_to_epi16(const uint8_t *ptrA,
                                                      const uint8_t *ptrB) {
  const __m128i rawA = _mm_loadl_epi64((const __m128i *)ptrA);
  const __m128i rawB = _mm_loadl_epi64((const __m128i *)ptrB);
  const __m128i raw_AB = _mm_unpacklo_epi64(rawA, rawB);
  const __m128i shuffled = _mm_shuffle_epi32(raw_AB, _MM_SHUFFLE(3, 1, 2, 0));
  return _mm256_cvtepu8_epi16(shuffled);
}

static AOM_FORCE_INLINE __m256i calc_proj_err_r0_r1_avx2(
    const __m256i *d0, const __m256i *s0, const __m256i *flt0_16b,
    const __m256i *flt1_16b, const __m256i *xq_coeff, const __m256i *rounding,
    int shift) {
  const __m256i u0 = _mm256_slli_epi16(*d0, SGRPROJ_RST_BITS);
  const __m256i v0 = _mm256_madd_epi16(
      *xq_coeff, _mm256_unpacklo_epi16(_mm256_sub_epi16(*flt0_16b, u0),
                                       _mm256_sub_epi16(*flt1_16b, u0)));
  const __m256i v1 = _mm256_madd_epi16(
      *xq_coeff, _mm256_unpackhi_epi16(_mm256_sub_epi16(*flt0_16b, u0),
                                       _mm256_sub_epi16(*flt1_16b, u0)));
  const __m256i vr = _mm256_packs_epi32(
      _mm256_srai_epi32(_mm256_add_epi32(v0, *rounding), shift),
      _mm256_srai_epi32(_mm256_add_epi32(v1, *rounding), shift));
  return _mm256_add_epi16(vr, _mm256_sub_epi16(*d0, *s0));
}

static AOM_FORCE_INLINE __m256i calc_proj_err_r0_or_r1_avx2(
    const __m256i *d0, const __m256i *s0, const __m256i *flt_16b,
    const __m256i *xq_coeff, const __m256i *rounding, int shift) {
  const __m256i v0 =
      _mm256_madd_epi16(*xq_coeff, _mm256_unpacklo_epi16(*flt_16b, *d0));
  const __m256i v1 =
      _mm256_madd_epi16(*xq_coeff, _mm256_unpackhi_epi16(*flt_16b, *d0));
  const __m256i vr_16b = _mm256_packs_epi32(
      _mm256_srai_epi32(_mm256_add_epi32(v0, *rounding), shift),
      _mm256_srai_epi32(_mm256_add_epi32(v1, *rounding), shift));
  return _mm256_add_epi16(vr_16b, _mm256_sub_epi16(*d0, *s0));
}

int64_t av1_lowbd_pixel_proj_error_avx2(
    const uint8_t *src8, int width, int height, int src_stride,
    const uint8_t *dat8, int dat_stride, int32_t *flt0, int flt0_stride,
    int32_t *flt1, int flt1_stride, int xq[2], const sgr_params_type *params) {
  int i, j, k;
  const int32_t shift = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
  const __m256i rounding = _mm256_set1_epi32(1 << (shift - 1));
  __m256i sum64 = _mm256_setzero_si256();
  const uint8_t *src = src8;
  const uint8_t *dat = dat8;
  int64_t err = 0;

  if (params->r[0] > 0 && params->r[1] > 0) {
    __m256i xq_coeff = pair_set_epi16(xq[0], xq[1]);
    if (width == 8) {
      __m256i sum32 = _mm256_setzero_si256();
      const int height_even = height & ~1;
      for (i = 0; i < height_even; i += 2) {
        const uint8_t *dat_rowB = dat + dat_stride;
        const uint8_t *src_rowB = src + src_stride;
        const int32_t *flt0_rowB = flt0 + flt0_stride;
        const int32_t *flt1_rowB = flt1 + flt1_stride;

        const __m256i d0 = load_shuffled_u8_dual8_to_epi16(dat, dat_rowB);
        const __m256i s0 = load_shuffled_u8_dual8_to_epi16(src, src_rowB);
        const __m256i flt0_16b =
            _mm256_packs_epi32(yy_loadu_256(flt0), yy_loadu_256(flt0_rowB));
        const __m256i flt1_16b =
            _mm256_packs_epi32(yy_loadu_256(flt1), yy_loadu_256(flt1_rowB));

        const __m256i e0 = calc_proj_err_r0_r1_avx2(
            &d0, &s0, &flt0_16b, &flt1_16b, &xq_coeff, &rounding, shift);
        const __m256i err0 = _mm256_madd_epi16(e0, e0);
        sum32 = _mm256_add_epi32(sum32, err0);

        dat += 2 * dat_stride;
        src += 2 * src_stride;
        flt0 += 2 * flt0_stride;
        flt1 += 2 * flt1_stride;
      }
      if (i < height) {
        for (k = 0; k < 8; ++k) {
          const int32_t u = (int32_t)(dat[k] << SGRPROJ_RST_BITS);
          int32_t v = xq[0] * (flt0[k] - u) + xq[1] * (flt1[k] - u);
          const int32_t e = ROUND_POWER_OF_TWO(v, shift) + dat[k] - src[k];
          err += ((int64_t)e * e);
        }
      }
      const __m256i sum64_0 =
          _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
      const __m256i sum64_1 =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64, _mm256_add_epi64(sum64_0, sum64_1));
    } else if (width == 16) {
      __m256i sum32_A = _mm256_setzero_si256();
      __m256i sum32_B = _mm256_setzero_si256();
      __m256i sum32_C = _mm256_setzero_si256();
      __m256i sum32_D = _mm256_setzero_si256();
      const int height_v4 = height & ~3;
      for (i = 0; i < height_v4; i += 4) {
        const uint8_t *dat_rowB = dat + dat_stride;
        const uint8_t *dat_rowC = dat_rowB + dat_stride;
        const uint8_t *dat_rowD = dat_rowC + dat_stride;
        const uint8_t *src_rowB = src + src_stride;
        const uint8_t *src_rowC = src_rowB + src_stride;
        const uint8_t *src_rowD = src_rowC + src_stride;
        const int32_t *flt0_rowB = flt0 + flt0_stride;
        const int32_t *flt0_rowC = flt0_rowB + flt0_stride;
        const int32_t *flt0_rowD = flt0_rowC + flt0_stride;
        const int32_t *flt1_rowB = flt1 + flt1_stride;
        const int32_t *flt1_rowC = flt1_rowB + flt1_stride;
        const int32_t *flt1_rowD = flt1_rowC + flt1_stride;

        // Row A
        {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat);
          const __m256i s0 = load_shuffled_u8_to_epi16(src);
          const __m256i flt0_16b =
              _mm256_packs_epi32(yy_loadu_256(flt0), yy_loadu_256(flt0 + 8));
          const __m256i flt1_16b =
              _mm256_packs_epi32(yy_loadu_256(flt1), yy_loadu_256(flt1 + 8));
          const __m256i e = calc_proj_err_r0_r1_avx2(
              &d0, &s0, &flt0_16b, &flt1_16b, &xq_coeff, &rounding, shift);
          sum32_A = _mm256_add_epi32(sum32_A, _mm256_madd_epi16(e, e));
        }
        // Row B
        {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat_rowB);
          const __m256i s0 = load_shuffled_u8_to_epi16(src_rowB);
          const __m256i flt0_16b = _mm256_packs_epi32(
              yy_loadu_256(flt0_rowB), yy_loadu_256(flt0_rowB + 8));
          const __m256i flt1_16b = _mm256_packs_epi32(
              yy_loadu_256(flt1_rowB), yy_loadu_256(flt1_rowB + 8));
          const __m256i e = calc_proj_err_r0_r1_avx2(
              &d0, &s0, &flt0_16b, &flt1_16b, &xq_coeff, &rounding, shift);
          sum32_B = _mm256_add_epi32(sum32_B, _mm256_madd_epi16(e, e));
        }
        // Row C
        {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat_rowC);
          const __m256i s0 = load_shuffled_u8_to_epi16(src_rowC);
          const __m256i flt0_16b = _mm256_packs_epi32(
              yy_loadu_256(flt0_rowC), yy_loadu_256(flt0_rowC + 8));
          const __m256i flt1_16b = _mm256_packs_epi32(
              yy_loadu_256(flt1_rowC), yy_loadu_256(flt1_rowC + 8));
          const __m256i e = calc_proj_err_r0_r1_avx2(
              &d0, &s0, &flt0_16b, &flt1_16b, &xq_coeff, &rounding, shift);
          sum32_C = _mm256_add_epi32(sum32_C, _mm256_madd_epi16(e, e));
        }
        // Row D
        {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat_rowD);
          const __m256i s0 = load_shuffled_u8_to_epi16(src_rowD);
          const __m256i flt0_16b = _mm256_packs_epi32(
              yy_loadu_256(flt0_rowD), yy_loadu_256(flt0_rowD + 8));
          const __m256i flt1_16b = _mm256_packs_epi32(
              yy_loadu_256(flt1_rowD), yy_loadu_256(flt1_rowD + 8));
          const __m256i e = calc_proj_err_r0_r1_avx2(
              &d0, &s0, &flt0_16b, &flt1_16b, &xq_coeff, &rounding, shift);
          sum32_D = _mm256_add_epi32(sum32_D, _mm256_madd_epi16(e, e));
        }

        dat += 4 * dat_stride;
        src += 4 * src_stride;
        flt0 += 4 * flt0_stride;
        flt1 += 4 * flt1_stride;
      }
      for (; i < height; ++i) {
        const __m256i d0 = load_shuffled_u8_to_epi16(dat);
        const __m256i s0 = load_shuffled_u8_to_epi16(src);
        const __m256i flt0_16b =
            _mm256_packs_epi32(yy_loadu_256(flt0), yy_loadu_256(flt0 + 8));
        const __m256i flt1_16b =
            _mm256_packs_epi32(yy_loadu_256(flt1), yy_loadu_256(flt1 + 8));
        const __m256i e = calc_proj_err_r0_r1_avx2(
            &d0, &s0, &flt0_16b, &flt1_16b, &xq_coeff, &rounding, shift);
        sum32_A = _mm256_add_epi32(sum32_A, _mm256_madd_epi16(e, e));

        dat += dat_stride;
        src += src_stride;
        flt0 += flt0_stride;
        flt1 += flt1_stride;
      }
      __m256i sum32 = _mm256_add_epi32(_mm256_add_epi32(sum32_A, sum32_B),
                                       _mm256_add_epi32(sum32_C, sum32_D));
      const __m256i sum64_0 =
          _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
      const __m256i sum64_1 =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64, _mm256_add_epi64(sum64_0, sum64_1));
    } else if (width >= 32 && (width % 32 == 0)) {
      int rows_per_batch = 4096 / width;
      if (rows_per_batch < 1) rows_per_batch = 1;
      for (i = 0; i < height;) {
        int rows_to_do = height - i;
        if (rows_to_do > rows_per_batch) rows_to_do = rows_per_batch;
        const int next_i = i + rows_to_do;
        __m256i sum32_A = _mm256_setzero_si256();
        __m256i sum32_B = _mm256_setzero_si256();
        for (; i < next_i; ++i) {
          for (j = 0; j <= width - 32; j += 32) {
            __m256i d_A, d_B, s_A, s_B;
            load_shuffled_u8_32_to_epi16(dat + j, &d_A, &d_B);
            load_shuffled_u8_32_to_epi16(src + j, &s_A, &s_B);
            const __m256i flt0_A = _mm256_packs_epi32(
                yy_loadu_256(flt0 + j), yy_loadu_256(flt0 + j + 8));
            const __m256i flt1_A = _mm256_packs_epi32(
                yy_loadu_256(flt1 + j), yy_loadu_256(flt1 + j + 8));
            const __m256i e_A = calc_proj_err_r0_r1_avx2(
                &d_A, &s_A, &flt0_A, &flt1_A, &xq_coeff, &rounding, shift);
            sum32_A = _mm256_add_epi32(sum32_A, _mm256_madd_epi16(e_A, e_A));

            const __m256i flt0_B = _mm256_packs_epi32(
                yy_loadu_256(flt0 + j + 16), yy_loadu_256(flt0 + j + 24));
            const __m256i flt1_B = _mm256_packs_epi32(
                yy_loadu_256(flt1 + j + 16), yy_loadu_256(flt1 + j + 24));
            const __m256i e_B = calc_proj_err_r0_r1_avx2(
                &d_B, &s_B, &flt0_B, &flt1_B, &xq_coeff, &rounding, shift);
            sum32_B = _mm256_add_epi32(sum32_B, _mm256_madd_epi16(e_B, e_B));
          }
          dat += dat_stride;
          src += src_stride;
          flt0 += flt0_stride;
          flt1 += flt1_stride;
        }
        __m256i sum32 = _mm256_add_epi32(sum32_A, sum32_B);
        const __m256i sum64_0 =
            _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
        const __m256i sum64_1 =
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
        sum64 = _mm256_add_epi64(sum64, _mm256_add_epi64(sum64_0, sum64_1));
      }
    } else {
      // General fallback
      for (i = 0; i < height; ++i) {
        __m256i sum32 = _mm256_setzero_si256();
        for (j = 0; j <= width - 16; j += 16) {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat + j);
          const __m256i s0 = load_shuffled_u8_to_epi16(src + j);
          const __m256i flt0_16b = _mm256_packs_epi32(
              yy_loadu_256(flt0 + j), yy_loadu_256(flt0 + j + 8));
          const __m256i flt1_16b = _mm256_packs_epi32(
              yy_loadu_256(flt1 + j), yy_loadu_256(flt1 + j + 8));
          const __m256i e0 = calc_proj_err_r0_r1_avx2(
              &d0, &s0, &flt0_16b, &flt1_16b, &xq_coeff, &rounding, shift);
          sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(e0, e0));
        }
        for (k = j; k < width; ++k) {
          const int32_t u = (int32_t)(dat[k] << SGRPROJ_RST_BITS);
          int32_t v = xq[0] * (flt0[k] - u) + xq[1] * (flt1[k] - u);
          const int32_t e = ROUND_POWER_OF_TWO(v, shift) + dat[k] - src[k];
          err += ((int64_t)e * e);
        }
        dat += dat_stride;
        src += src_stride;
        flt0 += flt0_stride;
        flt1 += flt1_stride;
        const __m256i sum64_0 =
            _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
        const __m256i sum64_1 =
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
        sum64 = _mm256_add_epi64(sum64, sum64_0);
        sum64 = _mm256_add_epi64(sum64, sum64_1);
      }
    }
  } else if (params->r[0] > 0 || params->r[1] > 0) {
    const int xq_active = (params->r[0] > 0) ? xq[0] : xq[1];
    const __m256i xq_coeff =
        pair_set_epi16(xq_active, -xq_active * (1 << SGRPROJ_RST_BITS));
    const int32_t *flt = (params->r[0] > 0) ? flt0 : flt1;
    const int flt_stride = (params->r[0] > 0) ? flt0_stride : flt1_stride;

    if (width == 8) {
      __m256i sum32 = _mm256_setzero_si256();
      const int height_even = height & ~1;
      for (i = 0; i < height_even; i += 2) {
        const uint8_t *dat_rowB = dat + dat_stride;
        const uint8_t *src_rowB = src + src_stride;
        const int32_t *flt_rowB = flt + flt_stride;

        const __m256i d0 = load_shuffled_u8_dual8_to_epi16(dat, dat_rowB);
        const __m256i s0 = load_shuffled_u8_dual8_to_epi16(src, src_rowB);
        const __m256i flt_16b =
            _mm256_packs_epi32(yy_loadu_256(flt), yy_loadu_256(flt_rowB));

        const __m256i e0 = calc_proj_err_r0_or_r1_avx2(
            &d0, &s0, &flt_16b, &xq_coeff, &rounding, shift);
        const __m256i err0 = _mm256_madd_epi16(e0, e0);
        sum32 = _mm256_add_epi32(sum32, err0);

        dat += 2 * dat_stride;
        src += 2 * src_stride;
        flt += 2 * flt_stride;
      }
      if (i < height) {
        for (k = 0; k < 8; ++k) {
          const int32_t u = (int32_t)(dat[k] << SGRPROJ_RST_BITS);
          int32_t v = xq_active * (flt[k] - u);
          const int32_t e = ROUND_POWER_OF_TWO(v, shift) + dat[k] - src[k];
          err += ((int64_t)e * e);
        }
      }
      const __m256i sum64_0 =
          _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
      const __m256i sum64_1 =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64, _mm256_add_epi64(sum64_0, sum64_1));
    } else if (width == 16) {
      __m256i sum32_A = _mm256_setzero_si256();
      __m256i sum32_B = _mm256_setzero_si256();
      __m256i sum32_C = _mm256_setzero_si256();
      __m256i sum32_D = _mm256_setzero_si256();
      const int height_v4 = height & ~3;
      for (i = 0; i < height_v4; i += 4) {
        const uint8_t *dat_rowB = dat + dat_stride;
        const uint8_t *dat_rowC = dat_rowB + dat_stride;
        const uint8_t *dat_rowD = dat_rowC + dat_stride;
        const uint8_t *src_rowB = src + src_stride;
        const uint8_t *src_rowC = src_rowB + src_stride;
        const uint8_t *src_rowD = src_rowC + src_stride;
        const int32_t *flt_rowB = flt + flt_stride;
        const int32_t *flt_rowC = flt_rowB + flt_stride;
        const int32_t *flt_rowD = flt_rowC + flt_stride;

        // Row A
        {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat);
          const __m256i s0 = load_shuffled_u8_to_epi16(src);
          const __m256i flt_16b =
              _mm256_packs_epi32(yy_loadu_256(flt), yy_loadu_256(flt + 8));
          const __m256i e = calc_proj_err_r0_or_r1_avx2(
              &d0, &s0, &flt_16b, &xq_coeff, &rounding, shift);
          sum32_A = _mm256_add_epi32(sum32_A, _mm256_madd_epi16(e, e));
        }
        // Row B
        {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat_rowB);
          const __m256i s0 = load_shuffled_u8_to_epi16(src_rowB);
          const __m256i flt_16b = _mm256_packs_epi32(
              yy_loadu_256(flt_rowB), yy_loadu_256(flt_rowB + 8));
          const __m256i e = calc_proj_err_r0_or_r1_avx2(
              &d0, &s0, &flt_16b, &xq_coeff, &rounding, shift);
          sum32_B = _mm256_add_epi32(sum32_B, _mm256_madd_epi16(e, e));
        }
        // Row C
        {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat_rowC);
          const __m256i s0 = load_shuffled_u8_to_epi16(src_rowC);
          const __m256i flt_16b = _mm256_packs_epi32(
              yy_loadu_256(flt_rowC), yy_loadu_256(flt_rowC + 8));
          const __m256i e = calc_proj_err_r0_or_r1_avx2(
              &d0, &s0, &flt_16b, &xq_coeff, &rounding, shift);
          sum32_C = _mm256_add_epi32(sum32_C, _mm256_madd_epi16(e, e));
        }
        // Row D
        {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat_rowD);
          const __m256i s0 = load_shuffled_u8_to_epi16(src_rowD);
          const __m256i flt_16b = _mm256_packs_epi32(
              yy_loadu_256(flt_rowD), yy_loadu_256(flt_rowD + 8));
          const __m256i e = calc_proj_err_r0_or_r1_avx2(
              &d0, &s0, &flt_16b, &xq_coeff, &rounding, shift);
          sum32_D = _mm256_add_epi32(sum32_D, _mm256_madd_epi16(e, e));
        }

        dat += 4 * dat_stride;
        src += 4 * src_stride;
        flt += 4 * flt_stride;
      }
      for (; i < height; ++i) {
        const __m256i d0 = load_shuffled_u8_to_epi16(dat);
        const __m256i s0 = load_shuffled_u8_to_epi16(src);
        const __m256i flt_16b =
            _mm256_packs_epi32(yy_loadu_256(flt), yy_loadu_256(flt + 8));
        const __m256i e = calc_proj_err_r0_or_r1_avx2(
            &d0, &s0, &flt_16b, &xq_coeff, &rounding, shift);
        sum32_A = _mm256_add_epi32(sum32_A, _mm256_madd_epi16(e, e));

        dat += dat_stride;
        src += src_stride;
        flt += flt_stride;
      }
      __m256i sum32 = _mm256_add_epi32(_mm256_add_epi32(sum32_A, sum32_B),
                                       _mm256_add_epi32(sum32_C, sum32_D));
      const __m256i sum64_0 =
          _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
      const __m256i sum64_1 =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64, _mm256_add_epi64(sum64_0, sum64_1));
    } else if (width >= 32 && (width % 32 == 0)) {
      int rows_per_batch = 4096 / width;
      if (rows_per_batch < 1) rows_per_batch = 1;
      for (i = 0; i < height;) {
        int rows_to_do = height - i;
        if (rows_to_do > rows_per_batch) rows_to_do = rows_per_batch;
        const int next_i = i + rows_to_do;
        __m256i sum32_A = _mm256_setzero_si256();
        __m256i sum32_B = _mm256_setzero_si256();
        for (; i < next_i; ++i) {
          for (j = 0; j <= width - 32; j += 32) {
            const __m256i d_A = load_shuffled_u8_to_epi16(dat + j);
            const __m256i s_A = load_shuffled_u8_to_epi16(src + j);
            const __m256i flt_A = _mm256_packs_epi32(yy_loadu_256(flt + j),
                                                     yy_loadu_256(flt + j + 8));
            const __m256i e_A = calc_proj_err_r0_or_r1_avx2(
                &d_A, &s_A, &flt_A, &xq_coeff, &rounding, shift);
            sum32_A = _mm256_add_epi32(sum32_A, _mm256_madd_epi16(e_A, e_A));

            const __m256i d_B = load_shuffled_u8_to_epi16(dat + j + 16);
            const __m256i s_B = load_shuffled_u8_to_epi16(src + j + 16);
            const __m256i flt_B = _mm256_packs_epi32(
                yy_loadu_256(flt + j + 16), yy_loadu_256(flt + j + 24));
            const __m256i e_B = calc_proj_err_r0_or_r1_avx2(
                &d_B, &s_B, &flt_B, &xq_coeff, &rounding, shift);
            sum32_B = _mm256_add_epi32(sum32_B, _mm256_madd_epi16(e_B, e_B));
          }
          dat += dat_stride;
          src += src_stride;
          flt += flt_stride;
        }
        __m256i sum32 = _mm256_add_epi32(sum32_A, sum32_B);
        const __m256i sum64_0 =
            _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
        const __m256i sum64_1 =
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
        sum64 = _mm256_add_epi64(sum64, _mm256_add_epi64(sum64_0, sum64_1));
      }
    } else {
      // General fallback
      for (i = 0; i < height; ++i) {
        __m256i sum32 = _mm256_setzero_si256();
        for (j = 0; j <= width - 16; j += 16) {
          const __m256i d0 = load_shuffled_u8_to_epi16(dat + j);
          const __m256i s0 = load_shuffled_u8_to_epi16(src + j);
          const __m256i flt_16b = _mm256_packs_epi32(yy_loadu_256(flt + j),
                                                     yy_loadu_256(flt + j + 8));
          const __m256i e0 = calc_proj_err_r0_or_r1_avx2(
              &d0, &s0, &flt_16b, &xq_coeff, &rounding, shift);
          sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(e0, e0));
        }
        for (k = j; k < width; ++k) {
          const int32_t u = (int32_t)(dat[k] << SGRPROJ_RST_BITS);
          int32_t v = xq_active * (flt[k] - u);
          const int32_t e = ROUND_POWER_OF_TWO(v, shift) + dat[k] - src[k];
          err += ((int64_t)e * e);
        }
        dat += dat_stride;
        src += src_stride;
        flt += flt_stride;
        const __m256i sum64_0 =
            _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
        const __m256i sum64_1 =
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
        sum64 = _mm256_add_epi64(sum64, sum64_0);
        sum64 = _mm256_add_epi64(sum64, sum64_1);
      }
    }
  } else {
    if (width == 8) {
      __m256i sum32 = _mm256_setzero_si256();
      const int height_even = height & ~1;
      for (i = 0; i < height_even; i += 2) {
        const uint8_t *dat_rowB = dat + dat_stride;
        const uint8_t *src_rowB = src + src_stride;

        const __m128i d_AB =
            _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)dat),
                               _mm_loadl_epi64((const __m128i *)dat_rowB));
        const __m128i s_AB =
            _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)src),
                               _mm_loadl_epi64((const __m128i *)src_rowB));
        const __m256i diff = _mm256_sub_epi16(_mm256_cvtepu8_epi16(d_AB),
                                              _mm256_cvtepu8_epi16(s_AB));
        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(diff, diff));
        dat += 2 * dat_stride;
        src += 2 * src_stride;
      }
      if (i < height) {
        const __m128i d_A = _mm_loadl_epi64((const __m128i *)dat);
        const __m128i s_A = _mm_loadl_epi64((const __m128i *)src);
        const __m256i diff = _mm256_sub_epi16(_mm256_cvtepu8_epi16(d_A),
                                              _mm256_cvtepu8_epi16(s_A));
        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(diff, diff));
      }
      const __m256i sum64_0 =
          _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
      const __m256i sum64_1 =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64_0, sum64_1);
    } else if (width >= 32 && (width % 32 == 0)) {
      __m256i sum32_A = _mm256_setzero_si256();
      __m256i sum32_B = _mm256_setzero_si256();
      for (i = 0; i < height; ++i) {
        for (j = 0; j <= width - 32; j += 32) {
          const __m256i d_A = _mm256_cvtepu8_epi16(xx_loadu_128(dat + j));
          const __m256i s_A = _mm256_cvtepu8_epi16(xx_loadu_128(src + j));
          const __m256i diff_A = _mm256_sub_epi16(d_A, s_A);
          sum32_A =
              _mm256_add_epi32(sum32_A, _mm256_madd_epi16(diff_A, diff_A));

          const __m256i d_B = _mm256_cvtepu8_epi16(xx_loadu_128(dat + j + 16));
          const __m256i s_B = _mm256_cvtepu8_epi16(xx_loadu_128(src + j + 16));
          const __m256i diff_B = _mm256_sub_epi16(d_B, s_B);
          sum32_B =
              _mm256_add_epi32(sum32_B, _mm256_madd_epi16(diff_B, diff_B));
        }
        dat += dat_stride;
        src += src_stride;
      }
      __m256i sum32 = _mm256_add_epi32(sum32_A, sum32_B);
      const __m256i sum64_0 =
          _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
      const __m256i sum64_1 =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64_0, sum64_1);
    } else if (width >= 16) {
      __m256i sum32_A = _mm256_setzero_si256();
      __m256i sum32_B = _mm256_setzero_si256();
      const int height_even = height & ~1;
      for (i = 0; i < height_even; i += 2) {
        const uint8_t *dat_rowB = dat + dat_stride;
        const uint8_t *src_rowB = src + src_stride;
        for (j = 0; j <= width - 16; j += 16) {
          const __m256i d_A = _mm256_cvtepu8_epi16(xx_loadu_128(dat + j));
          const __m256i s_A = _mm256_cvtepu8_epi16(xx_loadu_128(src + j));
          const __m256i diff_A = _mm256_sub_epi16(d_A, s_A);
          sum32_A =
              _mm256_add_epi32(sum32_A, _mm256_madd_epi16(diff_A, diff_A));

          const __m256i d_B = _mm256_cvtepu8_epi16(xx_loadu_128(dat_rowB + j));
          const __m256i s_B = _mm256_cvtepu8_epi16(xx_loadu_128(src_rowB + j));
          const __m256i diff_B = _mm256_sub_epi16(d_B, s_B);
          sum32_B =
              _mm256_add_epi32(sum32_B, _mm256_madd_epi16(diff_B, diff_B));
        }
        for (k = j; k < width; ++k) {
          const int32_t e_A = (int32_t)dat[k] - src[k];
          err += (int64_t)e_A * e_A;
          const int32_t e_B = (int32_t)dat_rowB[k] - src_rowB[k];
          err += (int64_t)e_B * e_B;
        }
        dat += 2 * dat_stride;
        src += 2 * src_stride;
      }
      if (i < height) {
        for (j = 0; j <= width - 16; j += 16) {
          const __m256i d_A = _mm256_cvtepu8_epi16(xx_loadu_128(dat + j));
          const __m256i s_A = _mm256_cvtepu8_epi16(xx_loadu_128(src + j));
          const __m256i diff_A = _mm256_sub_epi16(d_A, s_A);
          sum32_A =
              _mm256_add_epi32(sum32_A, _mm256_madd_epi16(diff_A, diff_A));
        }
        for (k = j; k < width; ++k) {
          const int32_t e_A = (int32_t)dat[k] - src[k];
          err += (int64_t)e_A * e_A;
        }
      }
      __m256i sum32 = _mm256_add_epi32(sum32_A, sum32_B);
      const __m256i sum64_0 =
          _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
      const __m256i sum64_1 =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64_0, sum64_1);
    } else {
      // General fallback
      for (i = 0; i < height; ++i) {
        for (k = 0; k < width; ++k) {
          const int32_t e = (int32_t)(dat[k]) - src[k];
          err += ((int64_t)e * e);
        }
        dat += dat_stride;
        src += src_stride;
      }
    }
  }
  int64_t sum[4];
  yy_storeu_256(sum, sum64);
  err += sum[0] + sum[1] + sum[2] + sum[3];
  return err;
}

// When params->r[0] > 0 and params->r[1] > 0. In this case all elements of
// C and H need to be computed.
static inline void calc_proj_params_r0_r1_avx2(
    const uint8_t *src8, int width, int height, int src_stride,
    const uint8_t *dat8, int dat_stride, int32_t *flt0, int flt0_stride,
    int32_t *flt1, int flt1_stride, int64_t H[2][2], int64_t C[2]) {
  const int size = width * height;
  const uint8_t *src = src8;
  const uint8_t *dat = dat8;
  __m256i h00, h01, h11, c0, c1;
  const __m256i zero = _mm256_setzero_si256();
  h01 = h11 = c0 = c1 = h00 = zero;

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 8) {
      const __m256i u_load = _mm256_cvtepu8_epi32(
          _mm_loadl_epi64((__m128i *)(dat + i * dat_stride + j)));
      const __m256i s_load = _mm256_cvtepu8_epi32(
          _mm_loadl_epi64((__m128i *)(src + i * src_stride + j)));
      __m256i f1 = _mm256_loadu_si256((__m256i *)(flt0 + i * flt0_stride + j));
      __m256i f2 = _mm256_loadu_si256((__m256i *)(flt1 + i * flt1_stride + j));
      __m256i d = _mm256_slli_epi32(u_load, SGRPROJ_RST_BITS);
      __m256i s = _mm256_slli_epi32(s_load, SGRPROJ_RST_BITS);
      s = _mm256_sub_epi32(s, d);
      f1 = _mm256_sub_epi32(f1, d);
      f2 = _mm256_sub_epi32(f2, d);

      const __m256i h00_even = _mm256_mul_epi32(f1, f1);
      const __m256i h00_odd = _mm256_mul_epi32(_mm256_srli_epi64(f1, 32),
                                               _mm256_srli_epi64(f1, 32));
      h00 = _mm256_add_epi64(h00, h00_even);
      h00 = _mm256_add_epi64(h00, h00_odd);

      const __m256i h01_even = _mm256_mul_epi32(f1, f2);
      const __m256i h01_odd = _mm256_mul_epi32(_mm256_srli_epi64(f1, 32),
                                               _mm256_srli_epi64(f2, 32));
      h01 = _mm256_add_epi64(h01, h01_even);
      h01 = _mm256_add_epi64(h01, h01_odd);

      const __m256i h11_even = _mm256_mul_epi32(f2, f2);
      const __m256i h11_odd = _mm256_mul_epi32(_mm256_srli_epi64(f2, 32),
                                               _mm256_srli_epi64(f2, 32));
      h11 = _mm256_add_epi64(h11, h11_even);
      h11 = _mm256_add_epi64(h11, h11_odd);

      const __m256i c0_even = _mm256_mul_epi32(f1, s);
      const __m256i c0_odd =
          _mm256_mul_epi32(_mm256_srli_epi64(f1, 32), _mm256_srli_epi64(s, 32));
      c0 = _mm256_add_epi64(c0, c0_even);
      c0 = _mm256_add_epi64(c0, c0_odd);

      const __m256i c1_even = _mm256_mul_epi32(f2, s);
      const __m256i c1_odd =
          _mm256_mul_epi32(_mm256_srli_epi64(f2, 32), _mm256_srli_epi64(s, 32));
      c1 = _mm256_add_epi64(c1, c1_even);
      c1 = _mm256_add_epi64(c1, c1_odd);
    }
  }

  __m256i c_low = _mm256_unpacklo_epi64(c0, c1);
  const __m256i c_high = _mm256_unpackhi_epi64(c0, c1);
  c_low = _mm256_add_epi64(c_low, c_high);
  const __m128i c_128bit = _mm_add_epi64(_mm256_extracti128_si256(c_low, 1),
                                         _mm256_castsi256_si128(c_low));

  __m256i h0x_low = _mm256_unpacklo_epi64(h00, h01);
  const __m256i h0x_high = _mm256_unpackhi_epi64(h00, h01);
  h0x_low = _mm256_add_epi64(h0x_low, h0x_high);
  const __m128i h0x_128bit = _mm_add_epi64(_mm256_extracti128_si256(h0x_low, 1),
                                           _mm256_castsi256_si128(h0x_low));

  // Using the symmetric properties of H,  calculations of H[1][0] are not
  // needed.
  __m256i h1x_low = _mm256_unpacklo_epi64(zero, h11);
  const __m256i h1x_high = _mm256_unpackhi_epi64(zero, h11);
  h1x_low = _mm256_add_epi64(h1x_low, h1x_high);
  const __m128i h1x_128bit = _mm_add_epi64(_mm256_extracti128_si256(h1x_low, 1),
                                           _mm256_castsi256_si128(h1x_low));

  xx_storeu_128(C, c_128bit);
  xx_storeu_128(H[0], h0x_128bit);
  xx_storeu_128(H[1], h1x_128bit);

  H[0][0] /= size;
  H[0][1] /= size;
  H[1][1] /= size;

  // Since H is a symmetric matrix
  H[1][0] = H[0][1];
  C[0] /= size;
  C[1] /= size;
}

// When only params->r[0] > 0. In this case only H[0][0] and C[0] are
// non-zero and need to be computed.
static inline void calc_proj_params_r0_avx2(const uint8_t *src8, int width,
                                            int height, int src_stride,
                                            const uint8_t *dat8, int dat_stride,
                                            int32_t *flt0, int flt0_stride,
                                            int64_t H[2][2], int64_t C[2]) {
  const int size = width * height;
  const uint8_t *src = src8;
  const uint8_t *dat = dat8;
  __m256i h00, c0;
  const __m256i zero = _mm256_setzero_si256();
  c0 = h00 = zero;

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 8) {
      const __m256i u_load = _mm256_cvtepu8_epi32(
          _mm_loadl_epi64((__m128i *)(dat + i * dat_stride + j)));
      const __m256i s_load = _mm256_cvtepu8_epi32(
          _mm_loadl_epi64((__m128i *)(src + i * src_stride + j)));
      __m256i f1 = _mm256_loadu_si256((__m256i *)(flt0 + i * flt0_stride + j));
      __m256i d = _mm256_slli_epi32(u_load, SGRPROJ_RST_BITS);
      __m256i s = _mm256_slli_epi32(s_load, SGRPROJ_RST_BITS);
      s = _mm256_sub_epi32(s, d);
      f1 = _mm256_sub_epi32(f1, d);

      const __m256i h00_even = _mm256_mul_epi32(f1, f1);
      const __m256i h00_odd = _mm256_mul_epi32(_mm256_srli_epi64(f1, 32),
                                               _mm256_srli_epi64(f1, 32));
      h00 = _mm256_add_epi64(h00, h00_even);
      h00 = _mm256_add_epi64(h00, h00_odd);

      const __m256i c0_even = _mm256_mul_epi32(f1, s);
      const __m256i c0_odd =
          _mm256_mul_epi32(_mm256_srli_epi64(f1, 32), _mm256_srli_epi64(s, 32));
      c0 = _mm256_add_epi64(c0, c0_even);
      c0 = _mm256_add_epi64(c0, c0_odd);
    }
  }
  const __m128i h00_128bit = _mm_add_epi64(_mm256_extracti128_si256(h00, 1),
                                           _mm256_castsi256_si128(h00));
  const __m128i h00_val =
      _mm_add_epi64(h00_128bit, _mm_srli_si128(h00_128bit, 8));

  const __m128i c0_128bit = _mm_add_epi64(_mm256_extracti128_si256(c0, 1),
                                          _mm256_castsi256_si128(c0));
  const __m128i c0_val = _mm_add_epi64(c0_128bit, _mm_srli_si128(c0_128bit, 8));

  const __m128i c = _mm_unpacklo_epi64(c0_val, _mm256_castsi256_si128(zero));
  const __m128i h0x = _mm_unpacklo_epi64(h00_val, _mm256_castsi256_si128(zero));

  xx_storeu_128(C, c);
  xx_storeu_128(H[0], h0x);

  H[0][0] /= size;
  C[0] /= size;
}

// When only params->r[1] > 0. In this case only H[1][1] and C[1] are
// non-zero and need to be computed.
static inline void calc_proj_params_r1_avx2(const uint8_t *src8, int width,
                                            int height, int src_stride,
                                            const uint8_t *dat8, int dat_stride,
                                            int32_t *flt1, int flt1_stride,
                                            int64_t H[2][2], int64_t C[2]) {
  const int size = width * height;
  const uint8_t *src = src8;
  const uint8_t *dat = dat8;
  __m256i h11, c1;
  const __m256i zero = _mm256_setzero_si256();
  c1 = h11 = zero;

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 8) {
      const __m256i u_load = _mm256_cvtepu8_epi32(
          _mm_loadl_epi64((__m128i *)(dat + i * dat_stride + j)));
      const __m256i s_load = _mm256_cvtepu8_epi32(
          _mm_loadl_epi64((__m128i *)(src + i * src_stride + j)));
      __m256i f2 = _mm256_loadu_si256((__m256i *)(flt1 + i * flt1_stride + j));
      __m256i d = _mm256_slli_epi32(u_load, SGRPROJ_RST_BITS);
      __m256i s = _mm256_slli_epi32(s_load, SGRPROJ_RST_BITS);
      s = _mm256_sub_epi32(s, d);
      f2 = _mm256_sub_epi32(f2, d);

      const __m256i h11_even = _mm256_mul_epi32(f2, f2);
      const __m256i h11_odd = _mm256_mul_epi32(_mm256_srli_epi64(f2, 32),
                                               _mm256_srli_epi64(f2, 32));
      h11 = _mm256_add_epi64(h11, h11_even);
      h11 = _mm256_add_epi64(h11, h11_odd);

      const __m256i c1_even = _mm256_mul_epi32(f2, s);
      const __m256i c1_odd =
          _mm256_mul_epi32(_mm256_srli_epi64(f2, 32), _mm256_srli_epi64(s, 32));
      c1 = _mm256_add_epi64(c1, c1_even);
      c1 = _mm256_add_epi64(c1, c1_odd);
    }
  }

  const __m128i h11_128bit = _mm_add_epi64(_mm256_extracti128_si256(h11, 1),
                                           _mm256_castsi256_si128(h11));
  const __m128i h11_val =
      _mm_add_epi64(h11_128bit, _mm_srli_si128(h11_128bit, 8));

  const __m128i c1_128bit = _mm_add_epi64(_mm256_extracti128_si256(c1, 1),
                                          _mm256_castsi256_si128(c1));
  const __m128i c1_val = _mm_add_epi64(c1_128bit, _mm_srli_si128(c1_128bit, 8));

  const __m128i c = _mm_unpacklo_epi64(_mm256_castsi256_si128(zero), c1_val);
  const __m128i h1x = _mm_unpacklo_epi64(_mm256_castsi256_si128(zero), h11_val);

  xx_storeu_128(C, c);
  xx_storeu_128(H[1], h1x);

  H[1][1] /= size;
  C[1] /= size;
}

// AVX2 variant of av1_calc_proj_params_c.
void av1_calc_proj_params_avx2(const uint8_t *src8, int width, int height,
                               int src_stride, const uint8_t *dat8,
                               int dat_stride, int32_t *flt0, int flt0_stride,
                               int32_t *flt1, int flt1_stride, int64_t H[2][2],
                               int64_t C[2], const sgr_params_type *params) {
  if ((params->r[0] > 0) && (params->r[1] > 0)) {
    calc_proj_params_r0_r1_avx2(src8, width, height, src_stride, dat8,
                                dat_stride, flt0, flt0_stride, flt1,
                                flt1_stride, H, C);
  } else if (params->r[0] > 0) {
    calc_proj_params_r0_avx2(src8, width, height, src_stride, dat8, dat_stride,
                             flt0, flt0_stride, H, C);
  } else if (params->r[1] > 0) {
    calc_proj_params_r1_avx2(src8, width, height, src_stride, dat8, dat_stride,
                             flt1, flt1_stride, H, C);
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
static inline void calc_proj_params_r0_r1_high_bd_avx2(
    const uint8_t *src8, int width, int height, int src_stride,
    const uint8_t *dat8, int dat_stride, int32_t *flt0, int flt0_stride,
    int32_t *flt1, int flt1_stride, int64_t H[2][2], int64_t C[2]) {
  const int size = width * height;
  const uint16_t *src = CONVERT_TO_SHORTPTR(src8);
  const uint16_t *dat = CONVERT_TO_SHORTPTR(dat8);
  __m256i h00, h01, h11, c0, c1;
  const __m256i zero = _mm256_setzero_si256();
  h01 = h11 = c0 = c1 = h00 = zero;

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 8) {
      const __m256i u_load = _mm256_cvtepu16_epi32(
          _mm_load_si128((__m128i *)(dat + i * dat_stride + j)));
      const __m256i s_load = _mm256_cvtepu16_epi32(
          _mm_load_si128((__m128i *)(src + i * src_stride + j)));
      __m256i f1 = _mm256_loadu_si256((__m256i *)(flt0 + i * flt0_stride + j));
      __m256i f2 = _mm256_loadu_si256((__m256i *)(flt1 + i * flt1_stride + j));
      __m256i d = _mm256_slli_epi32(u_load, SGRPROJ_RST_BITS);
      __m256i s = _mm256_slli_epi32(s_load, SGRPROJ_RST_BITS);
      s = _mm256_sub_epi32(s, d);
      f1 = _mm256_sub_epi32(f1, d);
      f2 = _mm256_sub_epi32(f2, d);

      const __m256i h00_even = _mm256_mul_epi32(f1, f1);
      const __m256i h00_odd = _mm256_mul_epi32(_mm256_srli_epi64(f1, 32),
                                               _mm256_srli_epi64(f1, 32));
      h00 = _mm256_add_epi64(h00, h00_even);
      h00 = _mm256_add_epi64(h00, h00_odd);

      const __m256i h01_even = _mm256_mul_epi32(f1, f2);
      const __m256i h01_odd = _mm256_mul_epi32(_mm256_srli_epi64(f1, 32),
                                               _mm256_srli_epi64(f2, 32));
      h01 = _mm256_add_epi64(h01, h01_even);
      h01 = _mm256_add_epi64(h01, h01_odd);

      const __m256i h11_even = _mm256_mul_epi32(f2, f2);
      const __m256i h11_odd = _mm256_mul_epi32(_mm256_srli_epi64(f2, 32),
                                               _mm256_srli_epi64(f2, 32));
      h11 = _mm256_add_epi64(h11, h11_even);
      h11 = _mm256_add_epi64(h11, h11_odd);

      const __m256i c0_even = _mm256_mul_epi32(f1, s);
      const __m256i c0_odd =
          _mm256_mul_epi32(_mm256_srli_epi64(f1, 32), _mm256_srli_epi64(s, 32));
      c0 = _mm256_add_epi64(c0, c0_even);
      c0 = _mm256_add_epi64(c0, c0_odd);

      const __m256i c1_even = _mm256_mul_epi32(f2, s);
      const __m256i c1_odd =
          _mm256_mul_epi32(_mm256_srli_epi64(f2, 32), _mm256_srli_epi64(s, 32));
      c1 = _mm256_add_epi64(c1, c1_even);
      c1 = _mm256_add_epi64(c1, c1_odd);
    }
  }

  __m256i c_low = _mm256_unpacklo_epi64(c0, c1);
  const __m256i c_high = _mm256_unpackhi_epi64(c0, c1);
  c_low = _mm256_add_epi64(c_low, c_high);
  const __m128i c_128bit = _mm_add_epi64(_mm256_extracti128_si256(c_low, 1),
                                         _mm256_castsi256_si128(c_low));

  __m256i h0x_low = _mm256_unpacklo_epi64(h00, h01);
  const __m256i h0x_high = _mm256_unpackhi_epi64(h00, h01);
  h0x_low = _mm256_add_epi64(h0x_low, h0x_high);
  const __m128i h0x_128bit = _mm_add_epi64(_mm256_extracti128_si256(h0x_low, 1),
                                           _mm256_castsi256_si128(h0x_low));

  // Using the symmetric properties of H,  calculations of H[1][0] are not
  // needed.
  __m256i h1x_low = _mm256_unpacklo_epi64(zero, h11);
  const __m256i h1x_high = _mm256_unpackhi_epi64(zero, h11);
  h1x_low = _mm256_add_epi64(h1x_low, h1x_high);
  const __m128i h1x_128bit = _mm_add_epi64(_mm256_extracti128_si256(h1x_low, 1),
                                           _mm256_castsi256_si128(h1x_low));

  xx_storeu_128(C, c_128bit);
  xx_storeu_128(H[0], h0x_128bit);
  xx_storeu_128(H[1], h1x_128bit);

  H[0][0] /= size;
  H[0][1] /= size;
  H[1][1] /= size;

  // Since H is a symmetric matrix
  H[1][0] = H[0][1];
  C[0] /= size;
  C[1] /= size;
}

static inline void calc_proj_params_r0_high_bd_avx2(
    const uint8_t *src8, int width, int height, int src_stride,
    const uint8_t *dat8, int dat_stride, int32_t *flt0, int flt0_stride,
    int64_t H[2][2], int64_t C[2]) {
  const int size = width * height;
  const uint16_t *src = CONVERT_TO_SHORTPTR(src8);
  const uint16_t *dat = CONVERT_TO_SHORTPTR(dat8);
  __m256i h00, c0;
  const __m256i zero = _mm256_setzero_si256();
  c0 = h00 = zero;

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 8) {
      const __m256i u_load = _mm256_cvtepu16_epi32(
          _mm_load_si128((__m128i *)(dat + i * dat_stride + j)));
      const __m256i s_load = _mm256_cvtepu16_epi32(
          _mm_load_si128((__m128i *)(src + i * src_stride + j)));
      __m256i f1 = _mm256_loadu_si256((__m256i *)(flt0 + i * flt0_stride + j));
      __m256i d = _mm256_slli_epi32(u_load, SGRPROJ_RST_BITS);
      __m256i s = _mm256_slli_epi32(s_load, SGRPROJ_RST_BITS);
      s = _mm256_sub_epi32(s, d);
      f1 = _mm256_sub_epi32(f1, d);

      const __m256i h00_even = _mm256_mul_epi32(f1, f1);
      const __m256i h00_odd = _mm256_mul_epi32(_mm256_srli_epi64(f1, 32),
                                               _mm256_srli_epi64(f1, 32));
      h00 = _mm256_add_epi64(h00, h00_even);
      h00 = _mm256_add_epi64(h00, h00_odd);

      const __m256i c0_even = _mm256_mul_epi32(f1, s);
      const __m256i c0_odd =
          _mm256_mul_epi32(_mm256_srli_epi64(f1, 32), _mm256_srli_epi64(s, 32));
      c0 = _mm256_add_epi64(c0, c0_even);
      c0 = _mm256_add_epi64(c0, c0_odd);
    }
  }
  const __m128i h00_128bit = _mm_add_epi64(_mm256_extracti128_si256(h00, 1),
                                           _mm256_castsi256_si128(h00));
  const __m128i h00_val =
      _mm_add_epi64(h00_128bit, _mm_srli_si128(h00_128bit, 8));

  const __m128i c0_128bit = _mm_add_epi64(_mm256_extracti128_si256(c0, 1),
                                          _mm256_castsi256_si128(c0));
  const __m128i c0_val = _mm_add_epi64(c0_128bit, _mm_srli_si128(c0_128bit, 8));

  const __m128i c = _mm_unpacklo_epi64(c0_val, _mm256_castsi256_si128(zero));
  const __m128i h0x = _mm_unpacklo_epi64(h00_val, _mm256_castsi256_si128(zero));

  xx_storeu_128(C, c);
  xx_storeu_128(H[0], h0x);

  H[0][0] /= size;
  C[0] /= size;
}

static inline void calc_proj_params_r1_high_bd_avx2(
    const uint8_t *src8, int width, int height, int src_stride,
    const uint8_t *dat8, int dat_stride, int32_t *flt1, int flt1_stride,
    int64_t H[2][2], int64_t C[2]) {
  const int size = width * height;
  const uint16_t *src = CONVERT_TO_SHORTPTR(src8);
  const uint16_t *dat = CONVERT_TO_SHORTPTR(dat8);
  __m256i h11, c1;
  const __m256i zero = _mm256_setzero_si256();
  c1 = h11 = zero;

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 8) {
      const __m256i u_load = _mm256_cvtepu16_epi32(
          _mm_load_si128((__m128i *)(dat + i * dat_stride + j)));
      const __m256i s_load = _mm256_cvtepu16_epi32(
          _mm_load_si128((__m128i *)(src + i * src_stride + j)));
      __m256i f2 = _mm256_loadu_si256((__m256i *)(flt1 + i * flt1_stride + j));
      __m256i d = _mm256_slli_epi32(u_load, SGRPROJ_RST_BITS);
      __m256i s = _mm256_slli_epi32(s_load, SGRPROJ_RST_BITS);
      s = _mm256_sub_epi32(s, d);
      f2 = _mm256_sub_epi32(f2, d);

      const __m256i h11_even = _mm256_mul_epi32(f2, f2);
      const __m256i h11_odd = _mm256_mul_epi32(_mm256_srli_epi64(f2, 32),
                                               _mm256_srli_epi64(f2, 32));
      h11 = _mm256_add_epi64(h11, h11_even);
      h11 = _mm256_add_epi64(h11, h11_odd);

      const __m256i c1_even = _mm256_mul_epi32(f2, s);
      const __m256i c1_odd =
          _mm256_mul_epi32(_mm256_srli_epi64(f2, 32), _mm256_srli_epi64(s, 32));
      c1 = _mm256_add_epi64(c1, c1_even);
      c1 = _mm256_add_epi64(c1, c1_odd);
    }
  }

  const __m128i h11_128bit = _mm_add_epi64(_mm256_extracti128_si256(h11, 1),
                                           _mm256_castsi256_si128(h11));
  const __m128i h11_val =
      _mm_add_epi64(h11_128bit, _mm_srli_si128(h11_128bit, 8));

  const __m128i c1_128bit = _mm_add_epi64(_mm256_extracti128_si256(c1, 1),
                                          _mm256_castsi256_si128(c1));
  const __m128i c1_val = _mm_add_epi64(c1_128bit, _mm_srli_si128(c1_128bit, 8));

  const __m128i c = _mm_unpacklo_epi64(_mm256_castsi256_si128(zero), c1_val);
  const __m128i h1x = _mm_unpacklo_epi64(_mm256_castsi256_si128(zero), h11_val);

  xx_storeu_128(C, c);
  xx_storeu_128(H[1], h1x);

  H[1][1] /= size;
  C[1] /= size;
}

// AVX2 variant of av1_calc_proj_params_high_bd_c.
void av1_calc_proj_params_high_bd_avx2(const uint8_t *src8, int width,
                                       int height, int src_stride,
                                       const uint8_t *dat8, int dat_stride,
                                       int32_t *flt0, int flt0_stride,
                                       int32_t *flt1, int flt1_stride,
                                       int64_t H[2][2], int64_t C[2],
                                       const sgr_params_type *params) {
  if ((params->r[0] > 0) && (params->r[1] > 0)) {
    calc_proj_params_r0_r1_high_bd_avx2(src8, width, height, src_stride, dat8,
                                        dat_stride, flt0, flt0_stride, flt1,
                                        flt1_stride, H, C);
  } else if (params->r[0] > 0) {
    calc_proj_params_r0_high_bd_avx2(src8, width, height, src_stride, dat8,
                                     dat_stride, flt0, flt0_stride, H, C);
  } else if (params->r[1] > 0) {
    calc_proj_params_r1_high_bd_avx2(src8, width, height, src_stride, dat8,
                                     dat_stride, flt1, flt1_stride, H, C);
  }
}

int64_t av1_highbd_pixel_proj_error_avx2(
    const uint8_t *src8, int width, int height, int src_stride,
    const uint8_t *dat8, int dat_stride, int32_t *flt0, int flt0_stride,
    int32_t *flt1, int flt1_stride, int xq[2], const sgr_params_type *params) {
  int i, j, k;
  const int32_t shift = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
  const __m256i rounding = _mm256_set1_epi32(1 << (shift - 1));
  __m256i sum64 = _mm256_setzero_si256();
  const uint16_t *src = CONVERT_TO_SHORTPTR(src8);
  const uint16_t *dat = CONVERT_TO_SHORTPTR(dat8);
  int64_t err = 0;
  if (params->r[0] > 0 && params->r[1] > 0) {  // Both filters are enabled
    const __m256i xq0 = _mm256_set1_epi32(xq[0]);
    const __m256i xq1 = _mm256_set1_epi32(xq[1]);
    for (i = 0; i < height; ++i) {
      __m256i sum32 = _mm256_setzero_si256();
      for (j = 0; j <= width - 16; j += 16) {  // Process 16 pixels at a time
        // Load 16 pixels each from source image and corrupted image
        const __m256i s0 = yy_loadu_256(src + j);
        const __m256i d0 = yy_loadu_256(dat + j);
        // s0 = [15 14 13 12 11 10 9 8] [7 6 5 4 3 2 1 0] as u16 (indices)

        // Shift-up each pixel to match filtered image scaling
        const __m256i u0 = _mm256_slli_epi16(d0, SGRPROJ_RST_BITS);

        // Split u0 into two halves and pad each from u16 to i32
        const __m256i u0l = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u0));
        const __m256i u0h =
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u0, 1));
        // u0h, u0l = [15 14 13 12] [11 10 9 8], [7 6 5 4] [3 2 1 0] as u32

        // Load 16 pixels from each filtered image
        const __m256i flt0l = yy_loadu_256(flt0 + j);
        const __m256i flt0h = yy_loadu_256(flt0 + j + 8);
        const __m256i flt1l = yy_loadu_256(flt1 + j);
        const __m256i flt1h = yy_loadu_256(flt1 + j + 8);
        // flt?l, flt?h = [15 14 13 12] [11 10 9 8], [7 6 5 4] [3 2 1 0] as u32

        // Subtract shifted corrupt image from each filtered image
        const __m256i flt0l_subu = _mm256_sub_epi32(flt0l, u0l);
        const __m256i flt0h_subu = _mm256_sub_epi32(flt0h, u0h);
        const __m256i flt1l_subu = _mm256_sub_epi32(flt1l, u0l);
        const __m256i flt1h_subu = _mm256_sub_epi32(flt1h, u0h);

        // Multiply basis vectors by appropriate coefficients
        const __m256i v0l = _mm256_mullo_epi32(flt0l_subu, xq0);
        const __m256i v0h = _mm256_mullo_epi32(flt0h_subu, xq0);
        const __m256i v1l = _mm256_mullo_epi32(flt1l_subu, xq1);
        const __m256i v1h = _mm256_mullo_epi32(flt1h_subu, xq1);

        // Add together the contributions from the two basis vectors
        const __m256i vl = _mm256_add_epi32(v0l, v1l);
        const __m256i vh = _mm256_add_epi32(v0h, v1h);

        // Right-shift v with appropriate rounding
        const __m256i vrl =
            _mm256_srai_epi32(_mm256_add_epi32(vl, rounding), shift);
        const __m256i vrh =
            _mm256_srai_epi32(_mm256_add_epi32(vh, rounding), shift);
        // vrh, vrl = [15 14 13 12] [11 10 9 8], [7 6 5 4] [3 2 1 0]

        // Saturate each i32 to an i16 then combine both halves
        // The permute (control=[3 1 2 0]) fixes weird ordering from AVX lanes
        const __m256i vr =
            _mm256_permute4x64_epi64(_mm256_packs_epi32(vrl, vrh), 0xd8);
        // intermediate = [15 14 13 12 7 6 5 4] [11 10 9 8 3 2 1 0]
        // vr = [15 14 13 12 11 10 9 8] [7 6 5 4 3 2 1 0]

        // Add twin-subspace-sgr-filter to corrupt image then subtract source
        const __m256i e0 = _mm256_sub_epi16(_mm256_add_epi16(vr, d0), s0);

        // Calculate squared error and add adjacent values
        const __m256i err0 = _mm256_madd_epi16(e0, e0);

        sum32 = _mm256_add_epi32(sum32, err0);
      }

      const __m256i sum32l =
          _mm256_cvtepu32_epi64(_mm256_castsi256_si128(sum32));
      sum64 = _mm256_add_epi64(sum64, sum32l);
      const __m256i sum32h =
          _mm256_cvtepu32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64, sum32h);

      // Process remaining pixels in this row (modulo 16)
      for (k = j; k < width; ++k) {
        const int32_t u = (int32_t)(dat[k] << SGRPROJ_RST_BITS);
        int32_t v = xq[0] * (flt0[k] - u) + xq[1] * (flt1[k] - u);
        const int32_t e = ROUND_POWER_OF_TWO(v, shift) + dat[k] - src[k];
        err += ((int64_t)e * e);
      }
      dat += dat_stride;
      src += src_stride;
      flt0 += flt0_stride;
      flt1 += flt1_stride;
    }
  } else if (params->r[0] > 0 || params->r[1] > 0) {  // Only one filter enabled
    const int32_t xq_on = (params->r[0] > 0) ? xq[0] : xq[1];
    const __m256i xq_active = _mm256_set1_epi32(xq_on);
    const __m256i xq_inactive =
        _mm256_set1_epi32(-xq_on * (1 << SGRPROJ_RST_BITS));
    const int32_t *flt = (params->r[0] > 0) ? flt0 : flt1;
    const int flt_stride = (params->r[0] > 0) ? flt0_stride : flt1_stride;
    for (i = 0; i < height; ++i) {
      __m256i sum32 = _mm256_setzero_si256();
      for (j = 0; j <= width - 16; j += 16) {
        // Load 16 pixels from source image
        const __m256i s0 = yy_loadu_256(src + j);
        // s0 = [15 14 13 12 11 10 9 8] [7 6 5 4 3 2 1 0] as u16

        // Load 16 pixels from corrupted image and pad each u16 to i32
        const __m256i d0 = yy_loadu_256(dat + j);
        const __m256i d0h =
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(d0, 1));
        const __m256i d0l = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(d0));
        // d0 = [15 14 13 12 11 10 9 8] [7 6 5 4 3 2 1 0] as u16
        // d0h, d0l = [15 14 13 12] [11 10 9 8], [7 6 5 4] [3 2 1 0] as i32

        // Load 16 pixels from the filtered image
        const __m256i flth = yy_loadu_256(flt + j + 8);
        const __m256i fltl = yy_loadu_256(flt + j);
        // flth, fltl = [15 14 13 12] [11 10 9 8], [7 6 5 4] [3 2 1 0] as i32

        const __m256i flth_xq = _mm256_mullo_epi32(flth, xq_active);
        const __m256i fltl_xq = _mm256_mullo_epi32(fltl, xq_active);
        const __m256i d0h_xq = _mm256_mullo_epi32(d0h, xq_inactive);
        const __m256i d0l_xq = _mm256_mullo_epi32(d0l, xq_inactive);

        const __m256i vh = _mm256_add_epi32(flth_xq, d0h_xq);
        const __m256i vl = _mm256_add_epi32(fltl_xq, d0l_xq);

        // Shift this down with appropriate rounding
        const __m256i vrh =
            _mm256_srai_epi32(_mm256_add_epi32(vh, rounding), shift);
        const __m256i vrl =
            _mm256_srai_epi32(_mm256_add_epi32(vl, rounding), shift);
        // vrh, vrl = [15 14 13 12] [11 10 9 8], [7 6 5 4] [3 2 1 0] as i32

        // Saturate each i32 to an i16 then combine both halves
        // The permute (control=[3 1 2 0]) fixes weird ordering from AVX lanes
        const __m256i vr =
            _mm256_permute4x64_epi64(_mm256_packs_epi32(vrl, vrh), 0xd8);
        // intermediate = [15 14 13 12 7 6 5 4] [11 10 9 8 3 2 1 0] as u16
        // vr = [15 14 13 12 11 10 9 8] [7 6 5 4 3 2 1 0] as u16

        // Subtract twin-subspace-sgr filtered from source image to get error
        const __m256i e0 = _mm256_sub_epi16(_mm256_add_epi16(vr, d0), s0);

        // Calculate squared error and add adjacent values
        const __m256i err0 = _mm256_madd_epi16(e0, e0);

        sum32 = _mm256_add_epi32(sum32, err0);
      }

      const __m256i sum32l =
          _mm256_cvtepu32_epi64(_mm256_castsi256_si128(sum32));
      sum64 = _mm256_add_epi64(sum64, sum32l);
      const __m256i sum32h =
          _mm256_cvtepu32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64, sum32h);

      // Process remaining pixels in this row (modulo 16)
      for (k = j; k < width; ++k) {
        const int32_t u = (int32_t)(dat[k] << SGRPROJ_RST_BITS);
        int32_t v = xq_on * (flt[k] - u);
        const int32_t e = ROUND_POWER_OF_TWO(v, shift) + dat[k] - src[k];
        err += ((int64_t)e * e);
      }
      dat += dat_stride;
      src += src_stride;
      flt += flt_stride;
    }
  } else {  // Neither filter is enabled
    for (i = 0; i < height; ++i) {
      __m256i sum32 = _mm256_setzero_si256();
      for (j = 0; j <= width - 32; j += 32) {
        // Load 2x16 u16 from source image
        const __m256i s0l = yy_loadu_256(src + j);
        const __m256i s0h = yy_loadu_256(src + j + 16);

        // Load 2x16 u16 from corrupted image
        const __m256i d0l = yy_loadu_256(dat + j);
        const __m256i d0h = yy_loadu_256(dat + j + 16);

        // Subtract corrupted image from source image
        const __m256i diffl = _mm256_sub_epi16(d0l, s0l);
        const __m256i diffh = _mm256_sub_epi16(d0h, s0h);

        // Square error and add adjacent values
        const __m256i err0l = _mm256_madd_epi16(diffl, diffl);
        const __m256i err0h = _mm256_madd_epi16(diffh, diffh);

        sum32 = _mm256_add_epi32(sum32, err0l);
        sum32 = _mm256_add_epi32(sum32, err0h);
      }

      const __m256i sum32l =
          _mm256_cvtepu32_epi64(_mm256_castsi256_si128(sum32));
      sum64 = _mm256_add_epi64(sum64, sum32l);
      const __m256i sum32h =
          _mm256_cvtepu32_epi64(_mm256_extracti128_si256(sum32, 1));
      sum64 = _mm256_add_epi64(sum64, sum32h);

      // Process remaining pixels (modulu 16)
      for (k = j; k < width; ++k) {
        const int32_t e = (int32_t)(dat[k]) - src[k];
        err += ((int64_t)e * e);
      }
      dat += dat_stride;
      src += src_stride;
    }
  }

  // Sum 4 values from sum64l and sum64h into err
  int64_t sum[4];
  yy_storeu_256(sum, sum64);
  err += sum[0] + sum[1] + sum[2] + sum[3];
  return err;
}
#endif  // CONFIG_AV1_HIGHBITDEPTH
