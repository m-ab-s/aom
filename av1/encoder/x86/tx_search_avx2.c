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
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "config/av1_rtcd.h"

#include "aom_dsp/x86/synonyms.h"

static inline __m128i sub_4x2_avx2(const uint8_t *src, ptrdiff_t sstride,
                                   const uint8_t *dst, ptrdiff_t dstride,
                                   int16_t *diff, ptrdiff_t fstride) {
  const __m128i s0 = xx_loadl_32(src);
  const __m128i s1 = xx_loadl_32(src + sstride);
  const __m128i d0 = xx_loadl_32(dst);
  const __m128i d1 = xx_loadl_32(dst + dstride);
  const __m128i r01 =
      _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_unpacklo_epi32(s0, s1)),
                    _mm_cvtepu8_epi16(_mm_unpacklo_epi32(d0, d1)));
  _mm_storel_epi64((__m128i *)diff, r01);
  _mm_storeh_pi((__m64 *)(diff + fstride), _mm_castsi128_ps(r01));
  return r01;
}

static inline __m256i sub_8x2_avx2(const uint8_t *src, ptrdiff_t sstride,
                                   const uint8_t *dst, ptrdiff_t dstride,
                                   int16_t *diff, ptrdiff_t fstride) {
  const __m128i s01 =
      _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)src),
                         _mm_loadl_epi64((const __m128i *)(src + sstride)));
  const __m128i d01 =
      _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)dst),
                         _mm_loadl_epi64((const __m128i *)(dst + dstride)));
  const __m256i r01 =
      _mm256_sub_epi16(_mm256_cvtepu8_epi16(s01), _mm256_cvtepu8_epi16(d01));
  _mm_storeu_si128((__m128i *)diff, _mm256_castsi256_si128(r01));
  _mm_storeu_si128((__m128i *)(diff + fstride),
                   _mm256_extracti128_si256(r01, 1));
  return r01;
}

static inline void sub_16x2_avx2(const uint8_t *src, ptrdiff_t sstride,
                                 const uint8_t *dst, ptrdiff_t dstride,
                                 int16_t *diff, ptrdiff_t fstride,
                                 __m256i *sum16, __m256i *sse) {
  const __m256i r0 = _mm256_sub_epi16(
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)src)),
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)dst)));
  const __m256i r1 = _mm256_sub_epi16(
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + sstride))),
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(dst + dstride))));
  _mm256_storeu_si256((__m256i *)diff, r0);
  _mm256_storeu_si256((__m256i *)(diff + fstride), r1);
  *sum16 = _mm256_add_epi16(r0, r1);
  *sse = _mm256_add_epi32(_mm256_madd_epi16(r0, r0), _mm256_madd_epi16(r1, r1));
}

static inline void sub_32x1_avx2(const uint8_t *src, const uint8_t *dst,
                                 int16_t *diff, __m256i *sum16, __m256i *sse) {
  const __m256i r0 = _mm256_sub_epi16(
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)src)),
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)dst)));
  const __m256i r1 = _mm256_sub_epi16(
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + 16))),
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(dst + 16))));
  _mm256_storeu_si256((__m256i *)diff, r0);
  _mm256_storeu_si256((__m256i *)(diff + 16), r1);
  *sum16 = _mm256_add_epi16(r0, r1);
  *sse = _mm256_add_epi32(_mm256_madd_epi16(r0, r0), _mm256_madd_epi16(r1, r1));
}

uint64_t av1_sub_sum_sse_lbd_avx2(const uint8_t *src, int src_stride,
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
  int h = height;
  if (width == 4) {
    // Max 16 iterations * 255 = 4080 <= INT16_MAX per lane.
    __m128i r01 = sub_4x2_avx2(src, sstride, dst, dstride, diff, fstride);
    __m128i v_sum16 = r01;
    __m128i v_sse = _mm_madd_epi16(r01, r01);
    h -= 2;
    do {
      src += 2 * sstride;
      dst += 2 * dstride;
      diff += 2 * fstride;
      r01 = sub_4x2_avx2(src, sstride, dst, dstride, diff, fstride);
      v_sum16 = _mm_add_epi16(v_sum16, r01);
      v_sse = _mm_add_epi32(v_sse, _mm_madd_epi16(r01, r01));
      h -= 2;
    } while (h != 0);
    __m128i v_sum = _mm_madd_epi16(v_sum16, _mm_set1_epi16(1));
    v_sum = _mm_add_epi32(v_sum, _mm_srli_si128(v_sum, 8));
    v_sum = _mm_add_epi32(v_sum, _mm_srli_si128(v_sum, 4));
    *sum = _mm_cvtsi128_si32(v_sum);
    v_sse = _mm_add_epi32(v_sse, _mm_srli_si128(v_sse, 8));
    v_sse = _mm_add_epi32(v_sse, _mm_srli_si128(v_sse, 4));
    return (uint64_t)(uint32_t)_mm_cvtsi128_si32(v_sse);
  }

  // Max per-lane sum across 32x32 is 64 * 255 = 16320 <= INT16_MAX.
  __m256i v_sum16;
  __m256i v_sse;
  if (width == 8) {
    __m256i r01 = sub_8x2_avx2(src, sstride, dst, dstride, diff, fstride);
    v_sum16 = r01;
    v_sse = _mm256_madd_epi16(r01, r01);
    h -= 2;
    do {
      src += 2 * sstride;
      dst += 2 * dstride;
      diff += 2 * fstride;
      r01 = sub_8x2_avx2(src, sstride, dst, dstride, diff, fstride);
      v_sum16 = _mm256_add_epi16(v_sum16, r01);
      v_sse = _mm256_add_epi32(v_sse, _mm256_madd_epi16(r01, r01));
      h -= 2;
    } while (h != 0);
  } else if (width == 16) {
    sub_16x2_avx2(src, sstride, dst, dstride, diff, fstride, &v_sum16, &v_sse);
    h -= 2;
    do {
      src += 2 * sstride;
      dst += 2 * dstride;
      diff += 2 * fstride;
      __m256i s01, sq01;
      sub_16x2_avx2(src, sstride, dst, dstride, diff, fstride, &s01, &sq01);
      v_sum16 = _mm256_add_epi16(v_sum16, s01);
      v_sse = _mm256_add_epi32(v_sse, sq01);
      h -= 2;
    } while (h != 0);
  } else {
    assert(width == 32);
    sub_32x1_avx2(src, dst, diff, &v_sum16, &v_sse);
    --h;
    do {
      src += sstride;
      dst += dstride;
      diff += fstride;
      __m256i s01, sq01;
      sub_32x1_avx2(src, dst, diff, &s01, &sq01);
      v_sum16 = _mm256_add_epi16(v_sum16, s01);
      v_sse = _mm256_add_epi32(v_sse, sq01);
      --h;
    } while (h != 0);
  }
  const __m256i v_sum = _mm256_madd_epi16(v_sum16, _mm256_set1_epi16(1));
  __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(v_sum),
                                 _mm256_extracti128_si256(v_sum, 1));
  __m128i sse128 = _mm_add_epi32(_mm256_castsi256_si128(v_sse),
                                 _mm256_extracti128_si256(v_sse, 1));
  sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
  sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
  *sum = _mm_cvtsi128_si32(sum128);
  sse128 = _mm_add_epi32(sse128, _mm_srli_si128(sse128, 8));
  sse128 = _mm_add_epi32(sse128, _mm_srli_si128(sse128, 4));
  return (uint64_t)(uint32_t)_mm_cvtsi128_si32(sse128);
}
