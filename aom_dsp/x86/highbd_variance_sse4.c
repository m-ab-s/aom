/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <assert.h>
#include <smmintrin.h> /* SSE4.1 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"

#include "aom_dsp/aom_filter.h"
#include "aom_ports/mem.h"

static inline void variance4x4_64_sse4_1(const uint8_t *a8, int a_stride,
                                         const uint8_t *b8, int b_stride,
                                         uint64_t *sse, int64_t *sum) {
  __m128i u0, u1, u2, u3;
  __m128i s0, s1, s2, s3;
  __m128i t0, t1, x0, y0;
  __m128i a0, a1, a2, a3;
  __m128i b0, b1, b2, b3;
  __m128i k_one_epi16 = _mm_set1_epi16((int16_t)1);

  uint16_t *a = CONVERT_TO_SHORTPTR(a8);
  uint16_t *b = CONVERT_TO_SHORTPTR(b8);

  a0 = _mm_loadl_epi64((__m128i const *)(a + 0 * a_stride));
  a1 = _mm_loadl_epi64((__m128i const *)(a + 1 * a_stride));
  a2 = _mm_loadl_epi64((__m128i const *)(a + 2 * a_stride));
  a3 = _mm_loadl_epi64((__m128i const *)(a + 3 * a_stride));

  b0 = _mm_loadl_epi64((__m128i const *)(b + 0 * b_stride));
  b1 = _mm_loadl_epi64((__m128i const *)(b + 1 * b_stride));
  b2 = _mm_loadl_epi64((__m128i const *)(b + 2 * b_stride));
  b3 = _mm_loadl_epi64((__m128i const *)(b + 3 * b_stride));

  u0 = _mm_unpacklo_epi16(a0, a1);
  u1 = _mm_unpacklo_epi16(a2, a3);
  u2 = _mm_unpacklo_epi16(b0, b1);
  u3 = _mm_unpacklo_epi16(b2, b3);

  s0 = _mm_sub_epi16(u0, u2);
  s1 = _mm_sub_epi16(u1, u3);

  t0 = _mm_madd_epi16(s0, k_one_epi16);
  t1 = _mm_madd_epi16(s1, k_one_epi16);

  s2 = _mm_hadd_epi32(t0, t1);
  s3 = _mm_hadd_epi32(s2, s2);
  y0 = _mm_hadd_epi32(s3, s3);

  t0 = _mm_madd_epi16(s0, s0);
  t1 = _mm_madd_epi16(s1, s1);

  s2 = _mm_hadd_epi32(t0, t1);
  s3 = _mm_hadd_epi32(s2, s2);
  x0 = _mm_hadd_epi32(s3, s3);

  *sse = (uint64_t)_mm_extract_epi32(x0, 0);
  *sum = (int64_t)_mm_extract_epi32(y0, 0);
}

uint32_t aom_highbd_8_variance4x4_sse4_1(const uint8_t *a, int a_stride,
                                         const uint8_t *b, int b_stride,
                                         uint32_t *sse) {
  int64_t sum, diff;
  uint64_t local_sse;

  variance4x4_64_sse4_1(a, a_stride, b, b_stride, &local_sse, &sum);
  *sse = (uint32_t)local_sse;

  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return (diff >= 0) ? (uint32_t)diff : 0;
}

uint32_t aom_highbd_10_variance4x4_sse4_1(const uint8_t *a, int a_stride,
                                          const uint8_t *b, int b_stride,
                                          uint32_t *sse) {
  int64_t sum, diff;
  uint64_t local_sse;

  variance4x4_64_sse4_1(a, a_stride, b, b_stride, &local_sse, &sum);
  *sse = (uint32_t)ROUND_POWER_OF_TWO(local_sse, 4);
  sum = ROUND_POWER_OF_TWO(sum, 2);

  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return (diff >= 0) ? (uint32_t)diff : 0;
}

uint32_t aom_highbd_12_variance4x4_sse4_1(const uint8_t *a, int a_stride,
                                          const uint8_t *b, int b_stride,
                                          uint32_t *sse) {
  int64_t sum, diff;
  uint64_t local_sse;

  variance4x4_64_sse4_1(a, a_stride, b, b_stride, &local_sse, &sum);
  *sse = (uint32_t)ROUND_POWER_OF_TWO(local_sse, 8);
  sum = ROUND_POWER_OF_TWO(sum, 4);

  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return diff >= 0 ? (uint32_t)diff : 0;
}

// mulhrs(d, x << 12) == (16 * x * d + 64) >> 7 for |d| <= 4095 and
// x in [1, 7], matching bilinear_filters_2t[x] bit-for-bit.
static inline __m128i bil_pair_sse4_1(__m128i prev, __m128i curr,
                                      __m128i weight) {
  return _mm_add_epi16(prev,
                       _mm_mulhrs_epi16(_mm_sub_epi16(curr, prev), weight));
}

static inline __m128i load2_4x4_sse4_1(const uint16_t *p0, const uint16_t *p1) {
  return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)p0),
                            _mm_loadl_epi64((const __m128i *)p1));
}

static inline void subpel_var4x4_64_sse4_1(const uint8_t *src8, int src_stride,
                                           int xoffset, int yoffset,
                                           const uint8_t *dst8, int dst_stride,
                                           const uint8_t *sec8, bool has_sec,
                                           uint64_t *sse, int64_t *sum) {
  assert(src8 != NULL && dst8 != NULL && sse != NULL && sum != NULL);
  assert(!has_sec || sec8 != NULL);
  assert(xoffset >= 0 && xoffset < BIL_SUBPEL_SHIFTS);
  assert(yoffset >= 0 && yoffset < BIL_SUBPEL_SHIFTS);
  const uint16_t *const src = CONVERT_TO_SHORTPTR(src8);
  const uint16_t *const dst = CONVERT_TO_SHORTPTR(dst8);
  const uint16_t *const r0 = src;
  const uint16_t *const r1 = src + src_stride;
  const uint16_t *const r2 = src + (ptrdiff_t)2 * src_stride;
  const uint16_t *const r3 = src + (ptrdiff_t)3 * src_stride;

  __m128i h01 = load2_4x4_sse4_1(r0, r1);
  __m128i h23 = load2_4x4_sse4_1(r2, r3);
  __m128i h4 = _mm_setzero_si128();
  if (xoffset == 0) {
    if (yoffset != 0) {
      h4 = _mm_loadl_epi64((const __m128i *)(r3 + src_stride));
    }
  } else {
    const __m128i w1 =
        _mm_set1_epi16((int16_t)(xoffset << (15 - BIL_SUBPEL_BITS)));
    h01 = bil_pair_sse4_1(h01, load2_4x4_sse4_1(r0 + 1, r1 + 1), w1);
    h23 = bil_pair_sse4_1(h23, load2_4x4_sse4_1(r2 + 1, r3 + 1), w1);
    if (yoffset != 0) {
      const uint16_t *const r4 = r3 + src_stride;
      h4 = bil_pair_sse4_1(_mm_loadl_epi64((const __m128i *)r4),
                           _mm_loadl_epi64((const __m128i *)(r4 + 1)), w1);
    }
  }

  __m128i v0, v1;
  if (yoffset == 0) {
    v0 = h01;
    v1 = h23;
  } else {
    const __m128i w2 =
        _mm_set1_epi16((int16_t)(yoffset << (15 - BIL_SUBPEL_BITS)));
    v0 = bil_pair_sse4_1(h01, _mm_alignr_epi8(h23, h01, 8), w2);
    v1 = bil_pair_sse4_1(h23, _mm_alignr_epi8(h4, h23, 8), w2);
  }

  if (has_sec) {
    const uint16_t *const sec = CONVERT_TO_SHORTPTR(sec8);
    v0 = _mm_avg_epu16(v0, _mm_loadu_si128((const __m128i *)sec));
    v1 = _mm_avg_epu16(v1, _mm_loadu_si128((const __m128i *)(sec + 8)));
  }

  const __m128i d0 = load2_4x4_sse4_1(dst, dst + dst_stride);
  const __m128i d1 = load2_4x4_sse4_1(dst + (ptrdiff_t)2 * dst_stride,
                                      dst + (ptrdiff_t)3 * dst_stride);
  const __m128i s0 = _mm_sub_epi16(v0, d0);
  const __m128i s1 = _mm_sub_epi16(v1, d1);

  // |s0 + s1| <= 2 * 4095 = 8190 <= INT16_MAX.
  __m128i t_sum = _mm_madd_epi16(_mm_add_epi16(s0, s1), _mm_set1_epi16(1));
  t_sum = _mm_add_epi32(t_sum, _mm_srli_si128(t_sum, 8));
  t_sum = _mm_add_epi32(t_sum, _mm_srli_si128(t_sum, 4));
  *sum = (int64_t)_mm_cvtsi128_si32(t_sum);

  __m128i t_sse = _mm_add_epi32(_mm_madd_epi16(s0, s0), _mm_madd_epi16(s1, s1));
  t_sse = _mm_add_epi32(t_sse, _mm_srli_si128(t_sse, 8));
  t_sse = _mm_add_epi32(t_sse, _mm_srli_si128(t_sse, 4));
  *sse = (uint64_t)(uint32_t)_mm_cvtsi128_si32(t_sse);
}

// Sub-pixel
uint32_t aom_highbd_8_sub_pixel_variance4x4_sse4_1(
    const uint8_t *src, int src_stride, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, uint32_t *sse) {
  int64_t sum, diff;
  uint64_t local_sse;

  subpel_var4x4_64_sse4_1(src, src_stride, xoffset, yoffset, dst, dst_stride,
                          NULL, /*has_sec=*/false, &local_sse, &sum);
  *sse = (uint32_t)local_sse;
  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return (diff >= 0) ? (uint32_t)diff : 0;
}

uint32_t aom_highbd_10_sub_pixel_variance4x4_sse4_1(
    const uint8_t *src, int src_stride, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, uint32_t *sse) {
  int64_t sum, diff;
  uint64_t local_sse;

  subpel_var4x4_64_sse4_1(src, src_stride, xoffset, yoffset, dst, dst_stride,
                          NULL, /*has_sec=*/false, &local_sse, &sum);
  *sse = (uint32_t)ROUND_POWER_OF_TWO(local_sse, 4);
  sum = ROUND_POWER_OF_TWO(sum, 2);
  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return (diff >= 0) ? (uint32_t)diff : 0;
}

uint32_t aom_highbd_12_sub_pixel_variance4x4_sse4_1(
    const uint8_t *src, int src_stride, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, uint32_t *sse) {
  int64_t sum, diff;
  uint64_t local_sse;

  subpel_var4x4_64_sse4_1(src, src_stride, xoffset, yoffset, dst, dst_stride,
                          NULL, /*has_sec=*/false, &local_sse, &sum);
  *sse = (uint32_t)ROUND_POWER_OF_TWO(local_sse, 8);
  sum = ROUND_POWER_OF_TWO(sum, 4);
  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return (diff >= 0) ? (uint32_t)diff : 0;
}

// Sub-pixel average

uint32_t aom_highbd_8_sub_pixel_avg_variance4x4_sse4_1(
    const uint8_t *src, int src_stride, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, uint32_t *sse,
    const uint8_t *second_pred) {
  int64_t sum, diff;
  uint64_t local_sse;

  subpel_var4x4_64_sse4_1(src, src_stride, xoffset, yoffset, dst, dst_stride,
                          second_pred, /*has_sec=*/true, &local_sse, &sum);
  *sse = (uint32_t)local_sse;
  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return (diff >= 0) ? (uint32_t)diff : 0;
}

uint32_t aom_highbd_10_sub_pixel_avg_variance4x4_sse4_1(
    const uint8_t *src, int src_stride, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, uint32_t *sse,
    const uint8_t *second_pred) {
  int64_t sum, diff;
  uint64_t local_sse;

  subpel_var4x4_64_sse4_1(src, src_stride, xoffset, yoffset, dst, dst_stride,
                          second_pred, /*has_sec=*/true, &local_sse, &sum);
  *sse = (uint32_t)ROUND_POWER_OF_TWO(local_sse, 4);
  sum = ROUND_POWER_OF_TWO(sum, 2);
  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return (diff >= 0) ? (uint32_t)diff : 0;
}

uint32_t aom_highbd_12_sub_pixel_avg_variance4x4_sse4_1(
    const uint8_t *src, int src_stride, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, uint32_t *sse,
    const uint8_t *second_pred) {
  int64_t sum, diff;
  uint64_t local_sse;

  subpel_var4x4_64_sse4_1(src, src_stride, xoffset, yoffset, dst, dst_stride,
                          second_pred, /*has_sec=*/true, &local_sse, &sum);
  *sse = (uint32_t)ROUND_POWER_OF_TWO(local_sse, 8);
  sum = ROUND_POWER_OF_TWO(sum, 4);
  diff = (int64_t)*sse - ((sum * sum) >> 4);
  return (diff >= 0) ? (uint32_t)diff : 0;
}
