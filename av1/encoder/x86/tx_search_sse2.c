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

#include <assert.h>
#include <emmintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "config/av1_rtcd.h"

#include "aom_dsp/x86/synonyms.h"

static inline __m128i sub_4x2_sse2(const uint8_t *src, ptrdiff_t sstride,
                                   const uint8_t *dst, ptrdiff_t dstride,
                                   int16_t *diff, ptrdiff_t fstride,
                                   __m128i zero) {
  const __m128i s0 = xx_loadl_32(src);
  const __m128i s1 = xx_loadl_32(src + sstride);
  const __m128i d0 = xx_loadl_32(dst);
  const __m128i d1 = xx_loadl_32(dst + dstride);
  const __m128i s01 = _mm_unpacklo_epi8(_mm_unpacklo_epi32(s0, s1), zero);
  const __m128i d01 = _mm_unpacklo_epi8(_mm_unpacklo_epi32(d0, d1), zero);
  const __m128i r01 = _mm_sub_epi16(s01, d01);
  _mm_storel_epi64((__m128i *)diff, r01);
  _mm_storel_epi64((__m128i *)(diff + fstride), _mm_srli_si128(r01, 8));
  return r01;
}

static inline void sub_8x2_sse2(const uint8_t *src, ptrdiff_t sstride,
                                const uint8_t *dst, ptrdiff_t dstride,
                                int16_t *diff, ptrdiff_t fstride, __m128i zero,
                                __m128i *sum16, __m128i *sse) {
  const __m128i s0 = _mm_unpacklo_epi8(xx_loadl_64(src), zero);
  const __m128i d0 = _mm_unpacklo_epi8(xx_loadl_64(dst), zero);
  const __m128i s1 = _mm_unpacklo_epi8(xx_loadl_64(src + sstride), zero);
  const __m128i d1 = _mm_unpacklo_epi8(xx_loadl_64(dst + dstride), zero);
  const __m128i r0 = _mm_sub_epi16(s0, d0);
  const __m128i r1 = _mm_sub_epi16(s1, d1);
  _mm_storeu_si128((__m128i *)diff, r0);
  _mm_storeu_si128((__m128i *)(diff + fstride), r1);
  *sum16 = _mm_add_epi16(r0, r1);
  *sse = _mm_add_epi32(_mm_madd_epi16(r0, r0), _mm_madd_epi16(r1, r1));
}

static inline void sub_16x1_sse2(const uint8_t *src, const uint8_t *dst,
                                 int16_t *diff, __m128i zero, __m128i *sum16,
                                 __m128i *sse) {
  const __m128i s = _mm_loadu_si128((const __m128i *)src);
  const __m128i d = _mm_loadu_si128((const __m128i *)dst);
  const __m128i r0 =
      _mm_sub_epi16(_mm_unpacklo_epi8(s, zero), _mm_unpacklo_epi8(d, zero));
  const __m128i r1 =
      _mm_sub_epi16(_mm_unpackhi_epi8(s, zero), _mm_unpackhi_epi8(d, zero));
  _mm_storeu_si128((__m128i *)diff, r0);
  _mm_storeu_si128((__m128i *)(diff + 8), r1);
  *sum16 = _mm_add_epi16(r0, r1);
  *sse = _mm_add_epi32(_mm_madd_epi16(r0, r0), _mm_madd_epi16(r1, r1));
}

static inline void sub_32x1_sse2(const uint8_t *src, const uint8_t *dst,
                                 int16_t *diff, __m128i zero, __m128i *sum16,
                                 __m128i *sse) {
  __m128i sum0, sse0, sum1, sse1;
  sub_16x1_sse2(src, dst, diff, zero, &sum0, &sse0);
  sub_16x1_sse2(src + 16, dst + 16, diff + 16, zero, &sum1, &sse1);
  *sum16 = _mm_add_epi16(sum0, sum1);
  *sse = _mm_add_epi32(sse0, sse1);
}

uint64_t av1_sub_sum_sse_lbd_sse2(const uint8_t *src, int src_stride,
                                  const uint8_t *dst, int dst_stride,
                                  int16_t *diff, int diff_stride, int width,
                                  int height, int *sum) {
  const ptrdiff_t sstride = src_stride;
  const ptrdiff_t dstride = dst_stride;
  const ptrdiff_t fstride = diff_stride;
  assert(width == 4 || width == 8 || width == 16 || width == 32);
  assert(height == 4 || height == 8 || height == 16 || height == 32);
  assert(diff_stride >= width);
  assert(sum != NULL);

  const __m128i zero = _mm_setzero_si128();
  int h = height;
  __m128i v_sum16;
  __m128i v_sse;
  if (width == 4) {
    // Max 32 pixels per lane * 255 = 8160 <= INT16_MAX (actual 4x32 has 16
    // pixels per lane -> 4080).
    __m128i r01 = sub_4x2_sse2(src, sstride, dst, dstride, diff, fstride, zero);
    v_sum16 = r01;
    v_sse = _mm_madd_epi16(r01, r01);
    h -= 2;
    do {
      src += 2 * sstride;
      dst += 2 * dstride;
      diff += 2 * fstride;
      r01 = sub_4x2_sse2(src, sstride, dst, dstride, diff, fstride, zero);
      v_sum16 = _mm_add_epi16(v_sum16, r01);
      v_sse = _mm_add_epi32(v_sse, _mm_madd_epi16(r01, r01));
      h -= 2;
    } while (h != 0);
  } else if (width == 8) {
    // Max 32 pixels per lane * 255 = 8160 <= INT16_MAX.
    sub_8x2_sse2(src, sstride, dst, dstride, diff, fstride, zero, &v_sum16,
                 &v_sse);
    h -= 2;
    do {
      src += 2 * sstride;
      dst += 2 * dstride;
      diff += 2 * fstride;
      __m128i s01, sq01;
      sub_8x2_sse2(src, sstride, dst, dstride, diff, fstride, zero, &s01,
                   &sq01);
      v_sum16 = _mm_add_epi16(v_sum16, s01);
      v_sse = _mm_add_epi32(v_sse, sq01);
      h -= 2;
    } while (h != 0);
  } else if (width == 16) {
    // Max 64 pixels per lane * 255 = 16320 <= INT16_MAX.
    __m128i s0, sq0, s1, sq1;
    sub_16x1_sse2(src, dst, diff, zero, &s0, &sq0);
    sub_16x1_sse2(src + sstride, dst + dstride, diff + fstride, zero, &s1,
                  &sq1);
    v_sum16 = _mm_add_epi16(s0, s1);
    v_sse = _mm_add_epi32(sq0, sq1);
    h -= 2;
    do {
      src += 2 * sstride;
      dst += 2 * dstride;
      diff += 2 * fstride;
      sub_16x1_sse2(src, dst, diff, zero, &s0, &sq0);
      sub_16x1_sse2(src + sstride, dst + dstride, diff + fstride, zero, &s1,
                    &sq1);
      v_sum16 = _mm_add_epi16(v_sum16, _mm_add_epi16(s0, s1));
      v_sse = _mm_add_epi32(v_sse, _mm_add_epi32(sq0, sq1));
      h -= 2;
    } while (h != 0);
  } else {
    assert(width == 32);
    // Max 128 pixels per lane (32x32) * 255 = 32640 <= INT16_MAX.
    // Max total SSE = 1024 * 255^2 = 66585600 <= INT32_MAX.
    sub_32x1_sse2(src, dst, diff, zero, &v_sum16, &v_sse);
    --h;
    do {
      src += sstride;
      dst += dstride;
      diff += fstride;
      __m128i s01, sq01;
      sub_32x1_sse2(src, dst, diff, zero, &s01, &sq01);
      v_sum16 = _mm_add_epi16(v_sum16, s01);
      v_sse = _mm_add_epi32(v_sse, sq01);
      --h;
    } while (h != 0);
  }

  __m128i v_sum = _mm_madd_epi16(v_sum16, _mm_set1_epi16(1));
  v_sum = _mm_add_epi32(v_sum, _mm_srli_si128(v_sum, 8));
  v_sum = _mm_add_epi32(v_sum, _mm_srli_si128(v_sum, 4));
  *sum = _mm_cvtsi128_si32(v_sum);
  v_sse = _mm_add_epi32(v_sse, _mm_srli_si128(v_sse, 8));
  v_sse = _mm_add_epi32(v_sse, _mm_srli_si128(v_sse, 4));
  return (uint64_t)(uint32_t)_mm_cvtsi128_si32(v_sse);
}
