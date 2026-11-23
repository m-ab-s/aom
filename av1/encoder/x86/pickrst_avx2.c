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
#include <stddef.h>
#include <stdint.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/x86/mem_sse2.h"
#include "aom_dsp/x86/synonyms.h"
#include "aom_dsp/x86/synonyms_avx2.h"

#include "av1/common/restoration.h"
#include "av1/encoder/pickrst.h"

#if CONFIG_AV1_HIGHBITDEPTH
// Forward declarations for AVX2 reduction, tail mask, and symmetry helpers.
static inline __m256i convert_and_add_avx2(__m256i src);
static inline __m256i load_mask_16bit_avx2(int count);
static inline void fill_lower_triag_elements_avx2(const int32_t wiener_win2,
                                                  int64_t *const H);

// High-bitdepth Wiener stats use a two-stage mean-subtracted border-delta
// formulation for 5x5 and 7x7 windows:
//  1. Subtract ROI dgd average into int16_t tiles and accumulate all M[c][r]
//     plus the H border blocks Top_acc (tap (0,0) vs (c,r)) and Left_acc
//     (tap (0,r) vs (c,0)).
//  2. Reconstruct all remaining upper-triangular H blocks via 1D boundary
//     shift-invariance deltas (row T/B and column L/R border differences).
#define HBD_WIENER_TILE_H 16
#define HBD_WIENER_TILE_H_12B 4
#define HBD_WIENER_TILE_W 128
#define HBD_WIENER_DGD_H (HBD_WIENER_TILE_H + WIENER_WIN - 1)
#define HBD_WIENER_DGD_W (HBD_WIENER_TILE_W + 32)
#define HBD_WIENER_STRIP 256
#define HBD_WIENER_STRIP_PAD (HBD_WIENER_STRIP + 32)
#define HBD_WIENER_MAX_PAIRS ((WIENER_WIN - 1) * WIENER_WIN / 2)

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

// Multiply-add 16 adjacent int16_t pixels against *w_ptr via madd_epi16,
// accumulating pairwise 32-bit products into m_acc (M) and t_acc (Top H).
#define ACC_HBD_M_TOP_STEP(s_v, d_v, w_ptr, m_acc, t_acc)             \
  do {                                                                \
    const __m256i w = _mm256_loadu_si256((const __m256i *)(w_ptr));   \
    (m_acc) = _mm256_add_epi32((m_acc), _mm256_madd_epi16((s_v), w)); \
    (t_acc) = _mm256_add_epi32((t_acc), _mm256_madd_epi16((d_v), w)); \
  } while (0)

// Accumulate 7x7 M, Top_acc (H[(0,0),(c,r)]), and Left_acc (H[(0,r),(c,0)])
// over one th x tw mean-subtracted tile.
static void acc_area_win7_tile_avx2(
    const int16_t s_tile[HBD_WIENER_TILE_H][HBD_WIENER_TILE_W],
    const int16_t d_tile[HBD_WIENER_DGD_H][HBD_WIENER_DGD_W], int th, int tw,
    __m256i M_acc[WIENER_WIN][WIENER_WIN],
    __m256i Top_acc[WIENER_WIN][WIENER_WIN],
    __m256i Left_acc[WIENER_WIN][WIENER_WIN]) {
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
        ACC_HBD_M_TOP_STEP(s, d, d0p + x, m0, t0);
        ACC_HBD_M_TOP_STEP(s, d, d1p + x, m1, t1);
        ACC_HBD_M_TOP_STEP(s, d, d2p + x, m2, t2);
        ACC_HBD_M_TOP_STEP(s, d, d3p + x, m3, t3);
        ACC_HBD_M_TOP_STEP(s, d, d4p + x, m4, t4);
        ACC_HBD_M_TOP_STEP(s, d, d5p + x, m5, t5);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
        ACC_HBD_M_TOP_STEP(s, d, d0p + x, m0, t0);
        ACC_HBD_M_TOP_STEP(s, d, d1p + x, m1, t1);
        ACC_HBD_M_TOP_STEP(s, d, d2p + x, m2, t2);
        ACC_HBD_M_TOP_STEP(s, d, d3p + x, m3, t3);
        ACC_HBD_M_TOP_STEP(s, d, d4p + x, m4, t4);
        ACC_HBD_M_TOP_STEP(s, d, d5p + x, m5, t5);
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
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 0, m0, t0);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 1, m1, t1);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 2, m2, t2);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 3, m3, t3);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 4, m4, t4);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 5, m5, t5);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 0, m0, t0);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 1, m1, t1);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 2, m2, t2);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 3, m3, t3);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 4, m4, t4);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x + 5, m5, t5);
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
        ACC_HBD_M_TOP_STEP(s, d, d6p + x, m6, t6);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
        ACC_HBD_M_TOP_STEP(s, d, d6p + x, m6, t6);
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
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 1, la1, lb1);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 2, la2, lb2);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 3, la3, lb3);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 4, la4, lb4);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 5, la5, lb5);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 6, la6, lb6);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i dA = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(da + x)), tail_mask);
        const __m256i dB = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(db + x)), tail_mask);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 1, la1, lb1);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 2, la2, lb2);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 3, la3, lb3);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 4, la4, lb4);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 5, la5, lb5);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 6, la6, lb6);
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
// over one th x tw mean-subtracted tile.
static void acc_area_win5_tile_avx2(
    const int16_t s_tile[HBD_WIENER_TILE_H][HBD_WIENER_TILE_W],
    const int16_t d_tile[HBD_WIENER_DGD_H][HBD_WIENER_DGD_W], int th, int tw,
    __m256i M_acc[WIENER_WIN][WIENER_WIN],
    __m256i Top_acc[WIENER_WIN][WIENER_WIN],
    __m256i Left_acc[WIENER_WIN][WIENER_WIN]) {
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
        ACC_HBD_M_TOP_STEP(s, d, d0p + x, m0, t0);
        ACC_HBD_M_TOP_STEP(s, d, d1p + x, m1, t1);
        ACC_HBD_M_TOP_STEP(s, d, d2p + x, m2, t2);
        ACC_HBD_M_TOP_STEP(s, d, d3p + x, m3, t3);
        ACC_HBD_M_TOP_STEP(s, d, d4p + x, m4, t4);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i s = _mm256_load_si256((const __m256i *)(sp + x));
        const __m256i d = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(dp + x)), tail_mask);
        ACC_HBD_M_TOP_STEP(s, d, d0p + x, m0, t0);
        ACC_HBD_M_TOP_STEP(s, d, d1p + x, m1, t1);
        ACC_HBD_M_TOP_STEP(s, d, d2p + x, m2, t2);
        ACC_HBD_M_TOP_STEP(s, d, d3p + x, m3, t3);
        ACC_HBD_M_TOP_STEP(s, d, d4p + x, m4, t4);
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
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 1, la1, lb1);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 2, la2, lb2);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 3, la3, lb3);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 4, la4, lb4);
      }
      if (rem_w) {
        const __m256i tail_mask = load_mask_16bit_avx2(rem_w);
        const int x = tw_full;
        const __m256i dA = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(da + x)), tail_mask);
        const __m256i dB = _mm256_and_si256(
            _mm256_load_si256((const __m256i *)(db + x)), tail_mask);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 1, la1, lb1);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 2, la2, lb2);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 3, la3, lb3);
        ACC_HBD_M_TOP_STEP(dA, dB, dp + x + 4, la4, lb4);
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
#undef ACC_HBD_M_TOP_STEP
}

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

static inline void madd_and_accum_avx2(__m256i src, __m256i dgd, __m256i *sum) {
  *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(src, dgd));
}

static inline __m256i convert_and_add_avx2(__m256i src) {
  const __m256i s0 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(src));
  const __m256i s1 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(src, 1));
  return _mm256_add_epi64(s0, s1);
}

static inline __m256i hadd_four_32_to_64_avx2(__m256i src0, __m256i src1,
                                              __m256i *src2, __m256i *src3) {
  // 00 01 10 11 02 03 12 13
  const __m256i s_0 = _mm256_hadd_epi32(src0, src1);
  // 20 21 30 31 22 23 32 33
  const __m256i s_1 = _mm256_hadd_epi32(*src2, *src3);
  // 00+01 10+11 20+21 30+31 02+03 12+13 22+23 32+33
  const __m256i s_2 = _mm256_hadd_epi32(s_0, s_1);
  return convert_and_add_avx2(s_2);
}

static inline __m128i add_64bit_lvl_avx2(__m256i src0, __m256i src1) {
  // 00 10 02 12
  const __m256i t0 = _mm256_unpacklo_epi64(src0, src1);
  // 01 11 03 13
  const __m256i t1 = _mm256_unpackhi_epi64(src0, src1);
  // 00+01 10+11 02+03 12+13
  const __m256i sum = _mm256_add_epi64(t0, t1);
  // 00+01 10+11
  const __m128i sum0 = _mm256_castsi256_si128(sum);
  // 02+03 12+13
  const __m128i sum1 = _mm256_extracti128_si256(sum, 1);
  // 00+01+02+03 10+11+12+13
  return _mm_add_epi64(sum0, sum1);
}

static inline __m128i convert_32_to_64_add_avx2(__m256i src0, __m256i src1) {
  // 00 01 02 03
  const __m256i s0 = convert_and_add_avx2(src0);
  // 10 11 12 13
  const __m256i s1 = convert_and_add_avx2(src1);
  return add_64bit_lvl_avx2(s0, s1);
}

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

// When we load 16 values of int16_t type and need less than 16 values for
// processing, the below mask is used to make the extra values zero.
static const int16_t mask_16bit[32] = {
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  // 16 bytes
  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   // 16 bytes
};

#if CONFIG_AV1_HIGHBITDEPTH
static inline __m256i load_mask_16bit_avx2(int count) {
  return _mm256_loadu_si256((const __m256i *)(&mask_16bit[16 - count]));
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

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

// Fill (src-avg) or (dgd-avg) buffers. Note that when n = (width % 16) is not
// 0, it writes (16 - n) more data than required.
static inline void sub_avg_block_avx2(const uint8_t *src, int32_t src_stride,
                                      uint8_t avg, int32_t width,
                                      int32_t height, int16_t *dst,
                                      int32_t dst_stride,
                                      int use_downsampled_wiener_stats) {
  const __m256i avg_reg = _mm256_set1_epi16(avg);

  int32_t proc_ht = 0;
  do {
    int ds_factor =
        use_downsampled_wiener_stats ? WIENER_STATS_DOWNSAMPLE_FACTOR : 1;
    if (use_downsampled_wiener_stats &&
        (height - proc_ht < WIENER_STATS_DOWNSAMPLE_FACTOR)) {
      ds_factor = height - proc_ht;
    }

    int32_t proc_wd = 0;
    while (proc_wd < width) {
      const __m128i s = _mm_loadu_si128((__m128i *)(src + proc_wd));
      const __m256i ss = _mm256_cvtepu8_epi16(s);
      const __m256i d = _mm256_sub_epi16(ss, avg_reg);
      _mm256_storeu_si256((__m256i *)(dst + proc_wd), d);
      proc_wd += 16;
    }

    src += ds_factor * src_stride;
    dst += ds_factor * dst_stride;
    proc_ht += ds_factor;
  } while (proc_ht < height);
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

// Fill H buffer based on loop_count.
#define INIT_H_VALUES(d, loop_count)                           \
  for (int g = 0; g < (loop_count); g++) {                     \
    const __m256i dgd0 =                                       \
        _mm256_loadu_si256((__m256i *)((d) + (g * d_stride))); \
    madd_and_accum_avx2(dgd_mul_df, dgd0, &sum_h[g]);          \
  }

// Fill M & H buffer.
#define INIT_MH_VALUES(d)                                      \
  for (int g = 0; g < wiener_win; g++) {                       \
    const __m256i dgds_0 =                                     \
        _mm256_loadu_si256((__m256i *)((d) + (g * d_stride))); \
    madd_and_accum_avx2(src_mul_df, dgds_0, &sum_m[g]);        \
    madd_and_accum_avx2(dgd_mul_df, dgds_0, &sum_h[g]);        \
  }

// Update the dgd pointers appropriately.
#define INITIALIZATION(wiener_window_sz)                                 \
  j = i / (wiener_window_sz);                                            \
  const int16_t *d_window = d + j;                                       \
  const int16_t *d_current_row =                                         \
      d + j + ((i % (wiener_window_sz)) * d_stride);                     \
  int proc_ht = v_start;                                                 \
  downsample_factor =                                                    \
      use_downsampled_wiener_stats ? WIENER_STATS_DOWNSAMPLE_FACTOR : 1; \
  __m256i sum_h[wiener_window_sz];                                       \
  memset(sum_h, 0, sizeof(sum_h));

// Update the downsample factor appropriately.
#define UPDATE_DOWNSAMPLE_FACTOR                              \
  int proc_wd = 0;                                            \
  if (use_downsampled_wiener_stats &&                         \
      ((v_end - proc_ht) < WIENER_STATS_DOWNSAMPLE_FACTOR)) { \
    downsample_factor = v_end - proc_ht;                      \
  }                                                           \
  const __m256i df_reg = _mm256_set1_epi16(downsample_factor);

#define CALCULATE_REMAINING_H_WIN5                                             \
  while (j < wiener_win) {                                                     \
    d_window = d;                                                              \
    d_current_row = d + (i / wiener_win) + ((i % wiener_win) * d_stride);      \
    const __m256i zero = _mm256_setzero_si256();                               \
    sum_h[0] = zero;                                                           \
    sum_h[1] = zero;                                                           \
    sum_h[2] = zero;                                                           \
    sum_h[3] = zero;                                                           \
    sum_h[4] = zero;                                                           \
                                                                               \
    proc_ht = v_start;                                                         \
    downsample_factor =                                                        \
        use_downsampled_wiener_stats ? WIENER_STATS_DOWNSAMPLE_FACTOR : 1;     \
    do {                                                                       \
      UPDATE_DOWNSAMPLE_FACTOR;                                                \
                                                                               \
      /* Process the amount of width multiple of 16.*/                         \
      while (proc_wd < wd_mul16) {                                             \
        const __m256i dgd =                                                    \
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));          \
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);            \
        INIT_H_VALUES(d_window + j + proc_wd, 5)                               \
                                                                               \
        proc_wd += 16;                                                         \
      };                                                                       \
                                                                               \
      /* Process the remaining width here. */                                  \
      if (wd_beyond_mul16) {                                                   \
        const __m256i dgd =                                                    \
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));          \
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);                  \
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);       \
        INIT_H_VALUES(d_window + j + proc_wd, 5)                               \
      }                                                                        \
      proc_ht += downsample_factor;                                            \
      d_window += downsample_factor * d_stride;                                \
      d_current_row += downsample_factor * d_stride;                           \
    } while (proc_ht < v_end);                                                 \
    const __m256i s_h0 =                                                       \
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);     \
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + (wiener_win * j)), \
                        s_h0);                                                 \
    const __m256i s_m_h = convert_and_add_avx2(sum_h[4]);                      \
    const __m128i s_m_h0 = add_64bit_lvl_avx2(s_m_h, s_m_h);                   \
    _mm_storel_epi64(                                                          \
        (__m128i *)(H + (i * wiener_win2) + (wiener_win * j) + 4), s_m_h0);    \
    j++;                                                                       \
  }

#define CALCULATE_REMAINING_H_WIN7                                             \
  while (j < wiener_win) {                                                     \
    d_window = d;                                                              \
    d_current_row = d + (i / wiener_win) + ((i % wiener_win) * d_stride);      \
    const __m256i zero = _mm256_setzero_si256();                               \
    sum_h[0] = zero;                                                           \
    sum_h[1] = zero;                                                           \
    sum_h[2] = zero;                                                           \
    sum_h[3] = zero;                                                           \
    sum_h[4] = zero;                                                           \
    sum_h[5] = zero;                                                           \
    sum_h[6] = zero;                                                           \
                                                                               \
    proc_ht = v_start;                                                         \
    downsample_factor =                                                        \
        use_downsampled_wiener_stats ? WIENER_STATS_DOWNSAMPLE_FACTOR : 1;     \
    do {                                                                       \
      UPDATE_DOWNSAMPLE_FACTOR;                                                \
                                                                               \
      /* Process the amount of width multiple of 16.*/                         \
      while (proc_wd < wd_mul16) {                                             \
        const __m256i dgd =                                                    \
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));          \
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);            \
        INIT_H_VALUES(d_window + j + proc_wd, 7)                               \
                                                                               \
        proc_wd += 16;                                                         \
      };                                                                       \
                                                                               \
      /* Process the remaining width here. */                                  \
      if (wd_beyond_mul16) {                                                   \
        const __m256i dgd =                                                    \
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));          \
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);                  \
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);       \
        INIT_H_VALUES(d_window + j + proc_wd, 7)                               \
      }                                                                        \
      proc_ht += downsample_factor;                                            \
      d_window += downsample_factor * d_stride;                                \
      d_current_row += downsample_factor * d_stride;                           \
    } while (proc_ht < v_end);                                                 \
    const __m256i s_h1 =                                                       \
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);     \
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + (wiener_win * j)), \
                        s_h1);                                                 \
    const __m256i s_h2 =                                                       \
        hadd_four_32_to_64_avx2(sum_h[4], sum_h[5], &sum_h[6], &sum_h[6]);     \
    _mm256_storeu_si256(                                                       \
        (__m256i *)(H + (i * wiener_win2) + (wiener_win * j) + 4), s_h2);      \
    j++;                                                                       \
  }

// The buffers H(auto-covariance) and M(cross-correlation) are used to estimate
// the filter tap values required for wiener filtering. Here, the buffer H is of
// size ((wiener_window_size^2)*(wiener_window_size^2)) and M is of size
// (wiener_window_size*wiener_window_size). H is a symmetric matrix where the
// value above the diagonal (upper triangle) are equal to the values below the
// diagonal (lower triangle). The calculation of elements/stats of H(upper
// triangle) and M is done in steps as described below where each step fills
// specific values of H and M.
// Once the upper triangular elements of H matrix are derived, the same will be
// copied to lower triangular using the function
// fill_lower_triag_elements_avx2().
// Example: Wiener window size =
// WIENER_WIN_CHROMA (5) M buffer = [M0 M1 M2 ---- M23 M24] H buffer = Hxy
// (x-row, y-column) [H00 H01 H02 ---- H023 H024] [H10 H11 H12 ---- H123 H124]
// [H30 H31 H32 ---- H323 H324]
// [H40 H41 H42 ---- H423 H424]
// [H50 H51 H52 ---- H523 H524]
// [H60 H61 H62 ---- H623 H624]
//            ||
//            ||
// [H230 H231 H232 ---- H2323 H2324]
// [H240 H241 H242 ---- H2423 H2424]
// In Step 1, whole M buffers (i.e., M0 to M24) and the first row of H (i.e.,
// H00 to H024) is filled. The remaining rows of H buffer are filled through
// steps 2 to 6.
static void compute_stats_win5_avx2(const int16_t *const d, int32_t d_stride,
                                    const int16_t *const s, int32_t s_stride,
                                    int32_t width, int v_start, int v_end,
                                    int64_t *const M, int64_t *const H,
                                    int use_downsampled_wiener_stats) {
  const int32_t wiener_win = WIENER_WIN_CHROMA;
  const int32_t wiener_win2 = wiener_win * wiener_win;
  // Amount of width which is beyond multiple of 16. This case is handled
  // appropriately to process only the required width towards the end.
  const int32_t wd_mul16 = width & ~15;
  const int32_t wd_beyond_mul16 = width - wd_mul16;
  const __m256i mask =
      _mm256_loadu_si256((__m256i *)(&mask_16bit[16 - wd_beyond_mul16]));
  int downsample_factor;

  // Step 1: Full M (i.e., M0 to M24) and first row H (i.e., H00 to H024)
  // values are filled here. Here, the loop over 'j' is executed for values 0
  // to 4 (wiener_win-1). When the loop executed for a specific 'j', 5 values of
  // M and H are filled as shown below.
  // j=0: M0-M4 and H00-H04, j=1: M5-M9 and H05-H09 are filled etc,.
  int j = 0;
  do {
    const int16_t *s_t = s;
    const int16_t *d_t = d;
    __m256i sum_m[WIENER_WIN_CHROMA] = { _mm256_setzero_si256() };
    __m256i sum_h[WIENER_WIN_CHROMA] = { _mm256_setzero_si256() };
    downsample_factor =
        use_downsampled_wiener_stats ? WIENER_STATS_DOWNSAMPLE_FACTOR : 1;
    int proc_ht = v_start;
    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i src = _mm256_loadu_si256((__m256i *)(s_t + proc_wd));
        const __m256i dgd = _mm256_loadu_si256((__m256i *)(d_t + proc_wd));
        const __m256i src_mul_df = _mm256_mullo_epi16(src, df_reg);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_MH_VALUES(d_t + j + proc_wd)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i src = _mm256_loadu_si256((__m256i *)(s_t + proc_wd));
        const __m256i dgd = _mm256_loadu_si256((__m256i *)(d_t + proc_wd));
        const __m256i src_mask = _mm256_and_si256(src, mask);
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i src_mul_df = _mm256_mullo_epi16(src_mask, df_reg);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_MH_VALUES(d_t + j + proc_wd)
      }
      proc_ht += downsample_factor;
      s_t += downsample_factor * s_stride;
      d_t += downsample_factor * d_stride;
    } while (proc_ht < v_end);

    const __m256i s_m =
        hadd_four_32_to_64_avx2(sum_m[0], sum_m[1], &sum_m[2], &sum_m[3]);
    const __m128i s_m_h = convert_32_to_64_add_avx2(sum_m[4], sum_h[4]);
    _mm256_storeu_si256((__m256i *)(M + wiener_win * j), s_m);
    _mm_storel_epi64((__m128i *)&M[wiener_win * j + 4], s_m_h);

    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    _mm256_storeu_si256((__m256i *)(H + wiener_win * j), s_h);
    _mm_storeh_epi64((__m128i *)&H[wiener_win * j + 4], s_m_h);
  } while (++j < wiener_win);

  // The below steps are designed to fill remaining rows of H buffer. Here, aim
  // is to fill only upper triangle elements correspond to each row and lower
  // triangle elements are copied from upper-triangle elements. Also, as
  // mentioned in Step 1, the core function is designed to fill 5
  // elements/stats/values of H buffer.
  //
  // Step 2: Here, the rows 1, 6, 11, 16 and 21 are filled. As we need to fill
  // only upper-triangle elements, H10 from row1, H60-H64 and H65 from row6,etc,
  // are need not be filled. As the core function process 5 values, in first
  // iteration of 'j' only 4 values to be filled i.e., H11-H14 from row1,H66-H69
  // from row6, etc.
  for (int i = 1; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN_CHROMA)

    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (1 * d_stride), 4)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (1 * d_stride), 4)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + i), s_h);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN5
  }

  // Step 3: Here, the rows 2, 7, 12, 17 and 22 are filled. As we need to fill
  // only upper-triangle elements, H20-H21 from row2, H70-H74 and H75-H76 from
  // row7, etc, are need not be filled. As the core function process 5 values,
  // in first iteration of 'j' only 3 values to be filled i.e., H22-H24 from
  // row2, H77-H79 from row7, etc.
  for (int i = 2; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN_CHROMA)

    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (2 * d_stride), 3)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (2 * d_stride), 3)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + i), s_h);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN5
  }

  // Step 4: Here, the rows 3, 8, 13, 18 and 23 are filled. As we need to fill
  // only upper-triangle elements, H30-H32 from row3, H80-H84 and H85-H87 from
  // row8, etc, are need not be filled. As the core function process 5 values,
  // in first iteration of 'j' only 2 values to be filled i.e., H33-H34 from
  // row3, H88-89 from row8, etc.
  for (int i = 3; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN_CHROMA)

    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (3 * d_stride), 2)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (3 * d_stride), 2)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m128i s_h = convert_32_to_64_add_avx2(sum_h[0], sum_h[1]);
    _mm_storeu_si128((__m128i *)(H + (i * wiener_win2) + i), s_h);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN5
  }

  // Step 5: Here, the rows 4, 9, 14, 19 and 24 are filled. As we need to fill
  // only upper-triangle elements, H40-H43 from row4, H90-H94 and H95-H98 from
  // row9, etc, are need not be filled. As the core function process 5 values,
  // in first iteration of 'j' only 1 values to be filled i.e., H44 from row4,
  // H99 from row9, etc.
  for (int i = 4; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN_CHROMA)
    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (4 * d_stride), 1)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (4 * d_stride), 1)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m128i s_h = convert_32_to_64_add_avx2(sum_h[0], sum_h[1]);
    _mm_storeu_si128((__m128i *)(H + (i * wiener_win2) + i), s_h);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN5
  }

  // Step 6: Here, the rows 5, 10, 15 and 20 are filled. As we need to fill only
  // upper-triangle elements, H50-H54 from row5, H100-H104 and H105-H109 from
  // row10,etc, are need not be filled. The first iteration of 'j' fills H55-H59
  // from row5 and H1010-H1014 from row10, etc.
  for (int i = 5; i < wiener_win2; i += wiener_win) {
    // Derive j'th iteration from where the H buffer filling needs to be
    // started.
    j = i / wiener_win;
    int shift = 0;
    do {
      // Update the dgd pointers appropriately.
      int proc_ht = v_start;
      const int16_t *d_window = d + (i / wiener_win);
      const int16_t *d_current_row =
          d + (i / wiener_win) + ((i % wiener_win) * d_stride);
      downsample_factor =
          use_downsampled_wiener_stats ? WIENER_STATS_DOWNSAMPLE_FACTOR : 1;
      __m256i sum_h[WIENER_WIN_CHROMA] = { _mm256_setzero_si256() };
      do {
        UPDATE_DOWNSAMPLE_FACTOR

        // Process the amount of width multiple of 16.
        while (proc_wd < wd_mul16) {
          const __m256i dgd =
              _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
          const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
          INIT_H_VALUES(d_window + shift + proc_wd, 5)

          proc_wd += 16;
        }

        // Process the remaining width here.
        if (wd_beyond_mul16) {
          const __m256i dgd =
              _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
          const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
          const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
          INIT_H_VALUES(d_window + shift + proc_wd, 5)
        }
        proc_ht += downsample_factor;
        d_window += downsample_factor * d_stride;
        d_current_row += downsample_factor * d_stride;
      } while (proc_ht < v_end);

      const __m256i s_h =
          hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
      _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + (wiener_win * j)),
                          s_h);
      const __m256i s_m_h = convert_and_add_avx2(sum_h[4]);
      const __m128i s_m_h0 = add_64bit_lvl_avx2(s_m_h, s_m_h);
      _mm_storel_epi64(
          (__m128i *)(H + (i * wiener_win2) + (wiener_win * j) + 4), s_m_h0);
      shift++;
    } while (++j < wiener_win);
  }

  fill_lower_triag_elements_avx2(wiener_win2, H);
}

// The buffers H(auto-covariance) and M(cross-correlation) are used to estimate
// the filter tap values required for wiener filtering. Here, the buffer H is of
// size ((wiener_window_size^2)*(wiener_window_size^2)) and M is of size
// (wiener_window_size*wiener_window_size). H is a symmetric matrix where the
// value above the diagonal (upper triangle) are equal to the values below the
// diagonal (lower triangle). The calculation of elements/stats of H(upper
// triangle) and M is done in steps as described below where each step fills
// specific values of H and M.
// Example:
// Wiener window size = WIENER_WIN (7)
// M buffer = [M0 M1 M2 ---- M47 M48]
// H buffer = Hxy (x-row, y-column)
// [H00 H01 H02 ---- H047 H048]
// [H10 H11 H12 ---- H147 H148]
// [H30 H31 H32 ---- H347 H348]
// [H40 H41 H42 ---- H447 H448]
// [H50 H51 H52 ---- H547 H548]
// [H60 H61 H62 ---- H647 H648]
//            ||
//            ||
// [H470 H471 H472 ---- H4747 H4748]
// [H480 H481 H482 ---- H4847 H4848]
// In Step 1, whole M buffers (i.e., M0 to M48) and the first row of H (i.e.,
// H00 to H048) is filled. The remaining rows of H buffer are filled through
// steps 2 to 8.
static void compute_stats_win7_avx2(const int16_t *const d, int32_t d_stride,
                                    const int16_t *const s, int32_t s_stride,
                                    int32_t width, int v_start, int v_end,
                                    int64_t *const M, int64_t *const H,
                                    int use_downsampled_wiener_stats) {
  const int32_t wiener_win = WIENER_WIN;
  const int32_t wiener_win2 = wiener_win * wiener_win;
  // Amount of width which is beyond multiple of 16. This case is handled
  // appropriately to process only the required width towards the end.
  const int32_t wd_mul16 = width & ~15;
  const int32_t wd_beyond_mul16 = width - wd_mul16;
  const __m256i mask =
      _mm256_loadu_si256((__m256i *)(&mask_16bit[16 - wd_beyond_mul16]));
  int downsample_factor;

  // Step 1: Full M (i.e., M0 to M48) and first row H (i.e., H00 to H048)
  // values are filled here. Here, the loop over 'j' is executed for values 0
  // to 6. When the loop executed for a specific 'j', 7 values of M and H are
  // filled as shown below.
  // j=0: M0-M6 and H00-H06, j=1: M7-M13 and H07-H013 are filled etc,.
  int j = 0;
  do {
    const int16_t *s_t = s;
    const int16_t *d_t = d;
    __m256i sum_m[WIENER_WIN] = { _mm256_setzero_si256() };
    __m256i sum_h[WIENER_WIN] = { _mm256_setzero_si256() };
    downsample_factor =
        use_downsampled_wiener_stats ? WIENER_STATS_DOWNSAMPLE_FACTOR : 1;
    int proc_ht = v_start;
    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i src = _mm256_loadu_si256((__m256i *)(s_t + proc_wd));
        const __m256i dgd = _mm256_loadu_si256((__m256i *)(d_t + proc_wd));
        const __m256i src_mul_df = _mm256_mullo_epi16(src, df_reg);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_MH_VALUES(d_t + j + proc_wd)

        proc_wd += 16;
      }

      if (wd_beyond_mul16) {
        const __m256i src = _mm256_loadu_si256((__m256i *)(s_t + proc_wd));
        const __m256i dgd = _mm256_loadu_si256((__m256i *)(d_t + proc_wd));
        const __m256i src_mask = _mm256_and_si256(src, mask);
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i src_mul_df = _mm256_mullo_epi16(src_mask, df_reg);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_MH_VALUES(d_t + j + proc_wd)
      }
      proc_ht += downsample_factor;
      s_t += downsample_factor * s_stride;
      d_t += downsample_factor * d_stride;
    } while (proc_ht < v_end);

    const __m256i s_m0 =
        hadd_four_32_to_64_avx2(sum_m[0], sum_m[1], &sum_m[2], &sum_m[3]);
    const __m256i s_m1 =
        hadd_four_32_to_64_avx2(sum_m[4], sum_m[5], &sum_m[6], &sum_m[6]);
    _mm256_storeu_si256((__m256i *)(M + wiener_win * j + 0), s_m0);
    _mm_storeu_si128((__m128i *)(M + wiener_win * j + 4),
                     _mm256_castsi256_si128(s_m1));
    _mm_storel_epi64((__m128i *)&M[wiener_win * j + 6],
                     _mm256_extracti128_si256(s_m1, 1));

    const __m256i sh_0 =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    const __m256i sh_1 =
        hadd_four_32_to_64_avx2(sum_h[4], sum_h[5], &sum_h[6], &sum_h[6]);
    _mm256_storeu_si256((__m256i *)(H + wiener_win * j + 0), sh_0);
    _mm_storeu_si128((__m128i *)(H + wiener_win * j + 4),
                     _mm256_castsi256_si128(sh_1));
    _mm_storel_epi64((__m128i *)&H[wiener_win * j + 6],
                     _mm256_extracti128_si256(sh_1, 1));
  } while (++j < wiener_win);

  // The below steps are designed to fill remaining rows of H buffer. Here, aim
  // is to fill only upper triangle elements correspond to each row and lower
  // triangle elements are copied from upper-triangle elements. Also, as
  // mentioned in Step 1, the core function is designed to fill 7
  // elements/stats/values of H buffer.
  //
  // Step 2: Here, the rows 1, 8, 15, 22, 29, 36 and 43 are filled. As we need
  // to fill only upper-triangle elements, H10 from row1, H80-H86 and H87 from
  // row8, etc. are need not be filled. As the core function process 7 values,
  // in first iteration of 'j' only 6 values to be filled i.e., H11-H16 from
  // row1 and H88-H813 from row8, etc.
  for (int i = 1; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN)

    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (1 * d_stride), 6)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (1 * d_stride), 6)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + i), s_h);
    const __m128i s_h0 = convert_32_to_64_add_avx2(sum_h[4], sum_h[5]);
    _mm_storeu_si128((__m128i *)(H + (i * wiener_win2) + i + 4), s_h0);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN7
  }

  // Step 3: Here, the rows 2, 9, 16, 23, 30, 37 and 44 are filled. As we need
  // to fill only upper-triangle elements, H20-H21 from row2, H90-H96 and
  // H97-H98 from row9, etc. are need not be filled. As the core function
  // process 7 values, in first iteration of 'j' only 5 values to be filled
  // i.e., H22-H26 from row2 and H99-H913 from row9, etc.
  for (int i = 2; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN)
    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (2 * d_stride), 5)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (2 * d_stride), 5)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + i), s_h);
    const __m256i s_m_h = convert_and_add_avx2(sum_h[4]);
    const __m128i s_m_h0 = add_64bit_lvl_avx2(s_m_h, s_m_h);
    _mm_storel_epi64((__m128i *)(H + (i * wiener_win2) + i + 4), s_m_h0);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN7
  }

  // Step 4: Here, the rows 3, 10, 17, 24, 31, 38 and 45 are filled. As we need
  // to fill only upper-triangle elements, H30-H32 from row3, H100-H106 and
  // H107-H109 from row10, etc. are need not be filled. As the core function
  // process 7 values, in first iteration of 'j' only 4 values to be filled
  // i.e., H33-H36 from row3 and H1010-H1013 from row10, etc.
  for (int i = 3; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN)

    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (3 * d_stride), 4)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (3 * d_stride), 4)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + i), s_h);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN7
  }

  // Step 5: Here, the rows 4, 11, 18, 25, 32, 39 and 46 are filled. As we need
  // to fill only upper-triangle elements, H40-H43 from row4, H110-H116 and
  // H117-H1110 from row10, etc. are need not be filled. As the core function
  // process 7 values, in first iteration of 'j' only 3 values to be filled
  // i.e., H44-H46 from row4 and H1111-H1113 from row11, etc.
  for (int i = 4; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN)

    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (4 * d_stride), 3)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (4 * d_stride), 3)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + i), s_h);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN7
  }

  // Step 6: Here, the rows 5, 12, 19, 26, 33, 40 and 47 are filled. As we need
  // to fill only upper-triangle elements, H50-H54 from row5, H120-H126 and
  // H127-H1211 from row12, etc. are need not be filled. As the core function
  // process 7 values, in first iteration of 'j' only 2 values to be filled
  // i.e., H55-H56 from row5 and H1212-H1213 from row12, etc.
  for (int i = 5; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN)
    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (5 * d_stride), 2)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (5 * d_stride), 2)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + i), s_h);

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN7
  }

  // Step 7: Here, the rows 6, 13, 20, 27, 34, 41 and 48 are filled. As we need
  // to fill only upper-triangle elements, H60-H65 from row6, H130-H136 and
  // H137-H1312 from row13, etc. are need not be filled. As the core function
  // process 7 values, in first iteration of 'j' only 1 value to be filled
  // i.e., H66 from row6 and H1313 from row13, etc.
  for (int i = 6; i < wiener_win2; i += wiener_win) {
    // Update the dgd pointers appropriately and also derive the 'j'th iteration
    // from where the H buffer filling needs to be started.
    INITIALIZATION(WIENER_WIN)
    do {
      UPDATE_DOWNSAMPLE_FACTOR

      // Process the amount of width multiple of 16.
      while (proc_wd < wd_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (6 * d_stride), 1)

        proc_wd += 16;
      }

      // Process the remaining width here.
      if (wd_beyond_mul16) {
        const __m256i dgd =
            _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
        const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
        const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
        INIT_H_VALUES(d_window + proc_wd + (6 * d_stride), 1)
      }
      proc_ht += downsample_factor;
      d_window += downsample_factor * d_stride;
      d_current_row += downsample_factor * d_stride;
    } while (proc_ht < v_end);
    const __m256i s_h =
        hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
    xx_storel_64(&H[(i * wiener_win2) + i], _mm256_castsi256_si128(s_h));

    // process the remaining 'j' iterations.
    j++;
    CALCULATE_REMAINING_H_WIN7
  }

  // Step 8: Here, the rows 7, 14, 21, 28, 35 and 42 are filled. As we need
  // to fill only upper-triangle elements, H70-H75 from row7, H140-H146 and
  // H147-H1413 from row14, etc. are need not be filled. The first iteration of
  // 'j' fills H77-H713 from row7 and H1414-H1420 from row14, etc.
  for (int i = 7; i < wiener_win2; i += wiener_win) {
    // Derive j'th iteration from where the H buffer filling needs to be
    // started.
    j = i / wiener_win;
    int shift = 0;
    do {
      // Update the dgd pointers appropriately.
      int proc_ht = v_start;
      const int16_t *d_window = d + (i / WIENER_WIN);
      const int16_t *d_current_row =
          d + (i / WIENER_WIN) + ((i % WIENER_WIN) * d_stride);
      downsample_factor =
          use_downsampled_wiener_stats ? WIENER_STATS_DOWNSAMPLE_FACTOR : 1;
      __m256i sum_h[WIENER_WIN] = { _mm256_setzero_si256() };
      do {
        UPDATE_DOWNSAMPLE_FACTOR

        // Process the amount of width multiple of 16.
        while (proc_wd < wd_mul16) {
          const __m256i dgd =
              _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
          const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd, df_reg);
          INIT_H_VALUES(d_window + shift + proc_wd, 7)

          proc_wd += 16;
        }

        // Process the remaining width here.
        if (wd_beyond_mul16) {
          const __m256i dgd =
              _mm256_loadu_si256((__m256i *)(d_current_row + proc_wd));
          const __m256i dgd_mask = _mm256_and_si256(dgd, mask);
          const __m256i dgd_mul_df = _mm256_mullo_epi16(dgd_mask, df_reg);
          INIT_H_VALUES(d_window + shift + proc_wd, 7)
        }
        proc_ht += downsample_factor;
        d_window += downsample_factor * d_stride;
        d_current_row += downsample_factor * d_stride;
      } while (proc_ht < v_end);

      const __m256i sh_0 =
          hadd_four_32_to_64_avx2(sum_h[0], sum_h[1], &sum_h[2], &sum_h[3]);
      const __m256i sh_1 =
          hadd_four_32_to_64_avx2(sum_h[4], sum_h[5], &sum_h[6], &sum_h[6]);
      _mm256_storeu_si256((__m256i *)(H + (i * wiener_win2) + (wiener_win * j)),
                          sh_0);
      _mm_storeu_si128(
          (__m128i *)(H + (i * wiener_win2) + (wiener_win * j) + 4),
          _mm256_castsi256_si128(sh_1));
      _mm_storel_epi64((__m128i *)&H[(i * wiener_win2) + (wiener_win * j) + 6],
                       _mm256_extracti128_si256(sh_1, 1));
      shift++;
    } while (++j < wiener_win);
  }

  fill_lower_triag_elements_avx2(wiener_win2, H);
}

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

  const int32_t wiener_halfwin = wiener_win >> 1;
  const uint8_t avg =
      calc_dgd_buf_avg_avx2(dgd, h_start, h_end, v_start, v_end, dgd_stride);
  const int32_t width = h_end - h_start;
  const int32_t height = v_end - v_start;
  const int32_t d_stride = (width + 2 * wiener_halfwin + 15) & ~15;
  const int32_t s_stride = (width + 15) & ~15;

  // Based on the sf 'use_downsampled_wiener_stats', process either once for
  // UPDATE_DOWNSAMPLE_FACTOR or for each row.
  sub_avg_block_avx2(src + v_start * src_stride + h_start, src_stride, avg,
                     width, height, src_avg, s_stride,
                     use_downsampled_wiener_stats);

  // Compute (dgd-avg) buffer here which is used to fill H buffer.
  sub_avg_block_avx2(
      dgd + (v_start - wiener_halfwin) * dgd_stride + h_start - wiener_halfwin,
      dgd_stride, avg, width + 2 * wiener_halfwin, height + 2 * wiener_halfwin,
      dgd_avg, d_stride, 0);
  if (wiener_win == WIENER_WIN) {
    compute_stats_win7_avx2(dgd_avg, d_stride, src_avg, s_stride, width,
                            v_start, v_end, M, H, use_downsampled_wiener_stats);
  } else if (wiener_win == WIENER_WIN_CHROMA) {
    compute_stats_win5_avx2(dgd_avg, d_stride, src_avg, s_stride, width,
                            v_start, v_end, M, H, use_downsampled_wiener_stats);
  }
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
            const __m256i d_A = load_shuffled_u8_to_epi16(dat + j);
            const __m256i s_A = load_shuffled_u8_to_epi16(src + j);
            const __m256i flt0_A = _mm256_packs_epi32(
                yy_loadu_256(flt0 + j), yy_loadu_256(flt0 + j + 8));
            const __m256i flt1_A = _mm256_packs_epi32(
                yy_loadu_256(flt1 + j), yy_loadu_256(flt1 + j + 8));
            const __m256i e_A = calc_proj_err_r0_r1_avx2(
                &d_A, &s_A, &flt0_A, &flt1_A, &xq_coeff, &rounding, shift);
            sum32_A = _mm256_add_epi32(sum32_A, _mm256_madd_epi16(e_A, e_A));

            const __m256i d_B = load_shuffled_u8_to_epi16(dat + j + 16);
            const __m256i s_B = load_shuffled_u8_to_epi16(src + j + 16);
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
