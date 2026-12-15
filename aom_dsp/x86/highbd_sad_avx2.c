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
#include <immintrin.h>
#include <stddef.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_dsp/x86/synonyms.h"
#include "aom_dsp/x86/synonyms_avx2.h"
#include "aom_ports/mem.h"

// SAD
static inline unsigned int get_sad_from_mm256_epi32(const __m256i *v) {
  // input 8 32-bit summation
  __m128i lo128, hi128;
  __m256i u = _mm256_srli_si256(*v, 8);
  u = _mm256_add_epi32(u, *v);

  // 4 32-bit summation
  hi128 = _mm256_extracti128_si256(u, 1);
  lo128 = _mm256_castsi256_si128(u);
  lo128 = _mm_add_epi32(hi128, lo128);

  // 2 32-bit summation
  hi128 = _mm_srli_si128(lo128, 4);
  lo128 = _mm_add_epi32(lo128, hi128);

  return (unsigned int)_mm_cvtsi128_si32(lo128);
}

static inline void highbd_sad16x4_core_avx2(__m256i *s, __m256i *r,
                                            __m256i *sad_acc) {
  const __m256i ones = _mm256_set1_epi16(1);
  for (int i = 0; i < 4; i++) {
    s[i] = _mm256_abs_epi16(_mm256_sub_epi16(s[i], r[i]));
  }

  s[0] = _mm256_add_epi16(s[0], s[1]);
  s[2] = _mm256_add_epi16(s[2], s[3]);
  s[0] = _mm256_add_epi16(s[0], s[2]);

  *sad_acc = _mm256_add_epi32(*sad_acc, _mm256_madd_epi16(s[0], ones));
}

// If sec_ptr = 0, calculate regular SAD. Otherwise, calculate average SAD.
static inline void sad16x4(const uint16_t *src_ptr, int src_stride,
                           const uint16_t *ref_ptr, int ref_stride,
                           const uint16_t *sec_ptr, __m256i *sad_acc) {
  __m256i s[4], r[4];
  s[0] = _mm256_loadu_si256((const __m256i *)src_ptr);
  s[1] = _mm256_loadu_si256((const __m256i *)(src_ptr + src_stride));
  s[2] = _mm256_loadu_si256((const __m256i *)(src_ptr + 2 * src_stride));
  s[3] = _mm256_loadu_si256((const __m256i *)(src_ptr + 3 * src_stride));

  r[0] = _mm256_loadu_si256((const __m256i *)ref_ptr);
  r[1] = _mm256_loadu_si256((const __m256i *)(ref_ptr + ref_stride));
  r[2] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 2 * ref_stride));
  r[3] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 3 * ref_stride));

  if (sec_ptr) {
    r[0] = _mm256_avg_epu16(r[0], _mm256_loadu_si256((const __m256i *)sec_ptr));
    r[1] = _mm256_avg_epu16(
        r[1], _mm256_loadu_si256((const __m256i *)(sec_ptr + 16)));
    r[2] = _mm256_avg_epu16(
        r[2], _mm256_loadu_si256((const __m256i *)(sec_ptr + 32)));
    r[3] = _mm256_avg_epu16(
        r[3], _mm256_loadu_si256((const __m256i *)(sec_ptr + 48)));
  }
  highbd_sad16x4_core_avx2(s, r, sad_acc);
}

static AOM_FORCE_INLINE __m256i
highbd_sad16_abs_diff_avx2(const uint16_t *src_ptr, const uint16_t *ref_ptr) {
  return _mm256_abs_epi16(
      _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)src_ptr),
                       _mm256_loadu_si256((const __m256i *)ref_ptr)));
}

unsigned int aom_highbd_sad8x8_avx2(const uint8_t *src, int src_stride,
                                    const uint8_t *ref, int ref_stride) {
  const uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  const uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  const ptrdiff_t ss = src_stride;
  const ptrdiff_t rs = ref_stride;
  const __m256i ones = _mm256_set1_epi16(1);
  // 8 rows of 8 pixels = 4 pairs; 4 pixels per 16-bit lane <= 16380.
  __m256i acc = _mm256_abs_epi16(_mm256_sub_epi16(
      yy_loadu2_128(srcp + ss, srcp), yy_loadu2_128(refp + rs, refp)));
  for (int i = 2; i < 8; i += 2) {
    srcp += 2 * ss;
    refp += 2 * rs;
    const __m256i d = _mm256_abs_epi16(_mm256_sub_epi16(
        yy_loadu2_128(srcp + ss, srcp), yy_loadu2_128(refp + rs, refp)));
    acc = _mm256_add_epi16(acc, d);
  }
  const __m256i sad = _mm256_madd_epi16(acc, ones);
  return get_sad_from_mm256_epi32(&sad);
}

static AOM_FORCE_INLINE unsigned int aom_highbd_sad16xN_avx2(
    int N, const uint8_t *src, ptrdiff_t src_stride, const uint8_t *ref,
    ptrdiff_t ref_stride) {
  const uint16_t *src_ptr = CONVERT_TO_SHORTPTR(src);
  const uint16_t *ref_ptr = CONVERT_TO_SHORTPTR(ref);
  const __m256i ones = _mm256_set1_epi16(1);
  if (N == 4) {
    __m256i acc = highbd_sad16_abs_diff_avx2(src_ptr, ref_ptr);
    for (int k = 1; k < 4; ++k) {
      src_ptr += src_stride;
      ref_ptr += ref_stride;
      acc = _mm256_add_epi16(acc, highbd_sad16_abs_diff_avx2(src_ptr, ref_ptr));
    }
    const __m256i sad = _mm256_madd_epi16(acc, ones);
    return get_sad_from_mm256_epi32(&sad);
  }
  assert(N % 8 == 0);
  __m256i sad = _mm256_setzero_si256();
  for (int i = 0; i < N; i += 8) {
    if (i > 0) {
      src_ptr += src_stride;
      ref_ptr += ref_stride;
    }
    // Sum 8 rows in 16-bit (<= 8 * 4095 = 32760 <= INT16_MAX) per madd.
    __m256i acc = highbd_sad16_abs_diff_avx2(src_ptr, ref_ptr);
    for (int k = 1; k < 8; ++k) {
      src_ptr += src_stride;
      ref_ptr += ref_stride;
      acc = _mm256_add_epi16(acc, highbd_sad16_abs_diff_avx2(src_ptr, ref_ptr));
    }
    sad = _mm256_add_epi32(sad, _mm256_madd_epi16(acc, ones));
  }
  return get_sad_from_mm256_epi32(&sad);
}

static void sad32x4(const uint16_t *src_ptr, int src_stride,
                    const uint16_t *ref_ptr, int ref_stride,
                    const uint16_t *sec_ptr, __m256i *sad_acc) {
  __m256i s[4], r[4];
  int row_sections = 0;

  while (row_sections < 2) {
    s[0] = _mm256_loadu_si256((const __m256i *)src_ptr);
    s[1] = _mm256_loadu_si256((const __m256i *)(src_ptr + 16));
    s[2] = _mm256_loadu_si256((const __m256i *)(src_ptr + src_stride));
    s[3] = _mm256_loadu_si256((const __m256i *)(src_ptr + src_stride + 16));

    r[0] = _mm256_loadu_si256((const __m256i *)ref_ptr);
    r[1] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 16));
    r[2] = _mm256_loadu_si256((const __m256i *)(ref_ptr + ref_stride));
    r[3] = _mm256_loadu_si256((const __m256i *)(ref_ptr + ref_stride + 16));

    if (sec_ptr) {
      r[0] =
          _mm256_avg_epu16(r[0], _mm256_loadu_si256((const __m256i *)sec_ptr));
      r[1] = _mm256_avg_epu16(
          r[1], _mm256_loadu_si256((const __m256i *)(sec_ptr + 16)));
      r[2] = _mm256_avg_epu16(
          r[2], _mm256_loadu_si256((const __m256i *)(sec_ptr + 32)));
      r[3] = _mm256_avg_epu16(
          r[3], _mm256_loadu_si256((const __m256i *)(sec_ptr + 48)));
      sec_ptr += 32 << 1;
    }
    highbd_sad16x4_core_avx2(s, r, sad_acc);

    row_sections += 1;
    src_ptr += src_stride << 1;
    ref_ptr += ref_stride << 1;
  }
}

static AOM_FORCE_INLINE unsigned int aom_highbd_sad32xN_avx2(
    int N, const uint8_t *src, ptrdiff_t src_stride, const uint8_t *ref,
    ptrdiff_t ref_stride) {
  assert(N % 4 == 0);
  const uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  const uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i sad = _mm256_setzero_si256();
  for (int i = 0; i < N; i += 4) {
    if (i > 0) {
      srcp += src_stride;
      refp += ref_stride;
    }
    // 4 rows * 2 vectors = 8 abs diffs in 16-bit (<= 32760 <= INT16_MAX).
    __m256i acc =
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp, refp),
                         highbd_sad16_abs_diff_avx2(srcp + 16, refp + 16));
    for (int k = 1; k < 4; ++k) {
      srcp += src_stride;
      refp += ref_stride;
      const __m256i row_sum =
          _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp, refp),
                           highbd_sad16_abs_diff_avx2(srcp + 16, refp + 16));
      acc = _mm256_add_epi16(acc, row_sum);
    }
    sad = _mm256_add_epi32(sad, _mm256_madd_epi16(acc, ones));
  }
  return get_sad_from_mm256_epi32(&sad);
}

static void sad64x2(const uint16_t *src_ptr, int src_stride,
                    const uint16_t *ref_ptr, int ref_stride,
                    const uint16_t *sec_ptr, __m256i *sad_acc) {
  __m256i s[4], r[4];
  int i;
  for (i = 0; i < 2; i++) {
    s[0] = _mm256_loadu_si256((const __m256i *)src_ptr);
    s[1] = _mm256_loadu_si256((const __m256i *)(src_ptr + 16));
    s[2] = _mm256_loadu_si256((const __m256i *)(src_ptr + 32));
    s[3] = _mm256_loadu_si256((const __m256i *)(src_ptr + 48));

    r[0] = _mm256_loadu_si256((const __m256i *)ref_ptr);
    r[1] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 16));
    r[2] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 32));
    r[3] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 48));
    if (sec_ptr) {
      r[0] =
          _mm256_avg_epu16(r[0], _mm256_loadu_si256((const __m256i *)sec_ptr));
      r[1] = _mm256_avg_epu16(
          r[1], _mm256_loadu_si256((const __m256i *)(sec_ptr + 16)));
      r[2] = _mm256_avg_epu16(
          r[2], _mm256_loadu_si256((const __m256i *)(sec_ptr + 32)));
      r[3] = _mm256_avg_epu16(
          r[3], _mm256_loadu_si256((const __m256i *)(sec_ptr + 48)));
      sec_ptr += 64;
    }
    highbd_sad16x4_core_avx2(s, r, sad_acc);
    src_ptr += src_stride;
    ref_ptr += ref_stride;
  }
}

static AOM_FORCE_INLINE unsigned int aom_highbd_sad64xN_avx2(
    int N, const uint8_t *src, ptrdiff_t src_stride, const uint8_t *ref,
    ptrdiff_t ref_stride) {
  assert(N % 2 == 0);
  const uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  const uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i sad = _mm256_setzero_si256();
  for (int i = 0; i < N; i += 2) {
    if (i > 0) {
      srcp += src_stride;
      refp += ref_stride;
    }
    // 2 rows * 4 vectors = 8 abs diffs in 16-bit (<= 32760 <= INT16_MAX).
    const __m256i a = _mm256_add_epi16(
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp, refp),
                         highbd_sad16_abs_diff_avx2(srcp + 16, refp + 16)),
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp + 32, refp + 32),
                         highbd_sad16_abs_diff_avx2(srcp + 48, refp + 48)));
    srcp += src_stride;
    refp += ref_stride;
    const __m256i b = _mm256_add_epi16(
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp, refp),
                         highbd_sad16_abs_diff_avx2(srcp + 16, refp + 16)),
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp + 32, refp + 32),
                         highbd_sad16_abs_diff_avx2(srcp + 48, refp + 48)));
    sad =
        _mm256_add_epi32(sad, _mm256_madd_epi16(_mm256_add_epi16(a, b), ones));
  }
  return get_sad_from_mm256_epi32(&sad);
}

static void sad128x1(const uint16_t *src_ptr, const uint16_t *ref_ptr,
                     const uint16_t *sec_ptr, __m256i *sad_acc) {
  __m256i s[4], r[4];
  int i;
  for (i = 0; i < 2; i++) {
    s[0] = _mm256_loadu_si256((const __m256i *)src_ptr);
    s[1] = _mm256_loadu_si256((const __m256i *)(src_ptr + 16));
    s[2] = _mm256_loadu_si256((const __m256i *)(src_ptr + 32));
    s[3] = _mm256_loadu_si256((const __m256i *)(src_ptr + 48));
    r[0] = _mm256_loadu_si256((const __m256i *)ref_ptr);
    r[1] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 16));
    r[2] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 32));
    r[3] = _mm256_loadu_si256((const __m256i *)(ref_ptr + 48));
    if (sec_ptr) {
      r[0] =
          _mm256_avg_epu16(r[0], _mm256_loadu_si256((const __m256i *)sec_ptr));
      r[1] = _mm256_avg_epu16(
          r[1], _mm256_loadu_si256((const __m256i *)(sec_ptr + 16)));
      r[2] = _mm256_avg_epu16(
          r[2], _mm256_loadu_si256((const __m256i *)(sec_ptr + 32)));
      r[3] = _mm256_avg_epu16(
          r[3], _mm256_loadu_si256((const __m256i *)(sec_ptr + 48)));
      sec_ptr += 64;
    }
    highbd_sad16x4_core_avx2(s, r, sad_acc);
    src_ptr += 64;
    ref_ptr += 64;
  }
}

static AOM_FORCE_INLINE unsigned int aom_highbd_sad128xN_avx2(
    int N, const uint8_t *src, ptrdiff_t src_stride, const uint8_t *ref,
    ptrdiff_t ref_stride) {
  const uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  const uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i sad = _mm256_setzero_si256();
  for (int row = 0; row < N; ++row) {
    if (row > 0) {
      srcp += src_stride;
      refp += ref_stride;
    }
    // 1 row * 8 vectors = 8 abs diffs in 16-bit (<= 32760 <= INT16_MAX).
    const __m256i a = _mm256_add_epi16(
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp, refp),
                         highbd_sad16_abs_diff_avx2(srcp + 16, refp + 16)),
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp + 32, refp + 32),
                         highbd_sad16_abs_diff_avx2(srcp + 48, refp + 48)));
    const __m256i b = _mm256_add_epi16(
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp + 64, refp + 64),
                         highbd_sad16_abs_diff_avx2(srcp + 80, refp + 80)),
        _mm256_add_epi16(highbd_sad16_abs_diff_avx2(srcp + 96, refp + 96),
                         highbd_sad16_abs_diff_avx2(srcp + 112, refp + 112)));
    sad =
        _mm256_add_epi32(sad, _mm256_madd_epi16(_mm256_add_epi16(a, b), ones));
  }
  return get_sad_from_mm256_epi32(&sad);
}

#define HIGHBD_SADMXN_AVX2(m, n)                                            \
  unsigned int aom_highbd_sad##m##x##n##_avx2(                              \
      const uint8_t *src, int src_stride, const uint8_t *ref,               \
      int ref_stride) {                                                     \
    return aom_highbd_sad##m##xN_avx2(n, src, src_stride, ref, ref_stride); \
  }

#define HIGHBD_SAD_SKIP_MXN_AVX2(m, n)                                    \
  unsigned int aom_highbd_sad_skip_##m##x##n##_avx2(                      \
      const uint8_t *src, int src_stride, const uint8_t *ref,             \
      int ref_stride) {                                                   \
    return 2 * aom_highbd_sad##m##xN_avx2((n / 2), src,                   \
                                          (ptrdiff_t)src_stride * 2, ref, \
                                          (ptrdiff_t)ref_stride * 2);     \
  }

HIGHBD_SADMXN_AVX2(16, 8)
HIGHBD_SADMXN_AVX2(16, 16)
HIGHBD_SADMXN_AVX2(16, 32)

HIGHBD_SADMXN_AVX2(32, 16)
HIGHBD_SADMXN_AVX2(32, 32)
HIGHBD_SADMXN_AVX2(32, 64)

HIGHBD_SADMXN_AVX2(64, 32)
HIGHBD_SADMXN_AVX2(64, 64)
HIGHBD_SADMXN_AVX2(64, 128)

HIGHBD_SADMXN_AVX2(128, 64)
HIGHBD_SADMXN_AVX2(128, 128)

#if !CONFIG_REALTIME_ONLY
HIGHBD_SADMXN_AVX2(16, 4)
HIGHBD_SADMXN_AVX2(16, 64)
HIGHBD_SADMXN_AVX2(32, 8)
HIGHBD_SADMXN_AVX2(64, 16)
#endif  // !CONFIG_REALTIME_ONLY

HIGHBD_SAD_SKIP_MXN_AVX2(16, 16)
HIGHBD_SAD_SKIP_MXN_AVX2(16, 32)

HIGHBD_SAD_SKIP_MXN_AVX2(32, 16)
HIGHBD_SAD_SKIP_MXN_AVX2(32, 32)
HIGHBD_SAD_SKIP_MXN_AVX2(32, 64)

HIGHBD_SAD_SKIP_MXN_AVX2(64, 32)
HIGHBD_SAD_SKIP_MXN_AVX2(64, 64)
HIGHBD_SAD_SKIP_MXN_AVX2(64, 128)

HIGHBD_SAD_SKIP_MXN_AVX2(128, 64)
HIGHBD_SAD_SKIP_MXN_AVX2(128, 128)

#if !CONFIG_REALTIME_ONLY
HIGHBD_SAD_SKIP_MXN_AVX2(16, 64)
HIGHBD_SAD_SKIP_MXN_AVX2(64, 16)
#endif  // !CONFIG_REALTIME_ONLY

unsigned int aom_highbd_sad16x8_avg_avx2(const uint8_t *src, int src_stride,
                                         const uint8_t *ref, int ref_stride,
                                         const uint8_t *second_pred) {
  __m256i sad = _mm256_setzero_si256();
  uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  uint16_t *secp = CONVERT_TO_SHORTPTR(second_pred);

  sad16x4(srcp, src_stride, refp, ref_stride, secp, &sad);

  // Next 4 rows
  srcp += src_stride << 2;
  refp += ref_stride << 2;
  secp += 64;
  sad16x4(srcp, src_stride, refp, ref_stride, secp, &sad);
  return get_sad_from_mm256_epi32(&sad);
}

unsigned int aom_highbd_sad16x16_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  const int left_shift = 3;
  uint32_t sum = aom_highbd_sad16x8_avg_avx2(src, src_stride, ref, ref_stride,
                                             second_pred);
  src += src_stride << left_shift;
  ref += ref_stride << left_shift;
  second_pred += 16 << left_shift;
  sum += aom_highbd_sad16x8_avg_avx2(src, src_stride, ref, ref_stride,
                                     second_pred);
  return sum;
}

unsigned int aom_highbd_sad16x32_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  const int left_shift = 4;
  uint32_t sum = aom_highbd_sad16x16_avg_avx2(src, src_stride, ref, ref_stride,
                                              second_pred);
  src += src_stride << left_shift;
  ref += ref_stride << left_shift;
  second_pred += 16 << left_shift;
  sum += aom_highbd_sad16x16_avg_avx2(src, src_stride, ref, ref_stride,
                                      second_pred);
  return sum;
}

#if !CONFIG_REALTIME_ONLY
unsigned int aom_highbd_sad16x64_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  const int left_shift = 5;
  uint32_t sum = aom_highbd_sad16x32_avg_avx2(src, src_stride, ref, ref_stride,
                                              second_pred);
  src += src_stride << left_shift;
  ref += ref_stride << left_shift;
  second_pred += 16 << left_shift;
  sum += aom_highbd_sad16x32_avg_avx2(src, src_stride, ref, ref_stride,
                                      second_pred);
  return sum;
}

unsigned int aom_highbd_sad32x8_avg_avx2(const uint8_t *src, int src_stride,
                                         const uint8_t *ref, int ref_stride,
                                         const uint8_t *second_pred) {
  __m256i sad = _mm256_setzero_si256();
  uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  uint16_t *secp = CONVERT_TO_SHORTPTR(second_pred);
  const int left_shift = 2;
  int row_section = 0;

  while (row_section < 2) {
    sad32x4(srcp, src_stride, refp, ref_stride, secp, &sad);
    srcp += src_stride << left_shift;
    refp += ref_stride << left_shift;
    secp += 32 << left_shift;
    row_section += 1;
  }
  return get_sad_from_mm256_epi32(&sad);
}
#endif  // !CONFIG_REALTIME_ONLY

unsigned int aom_highbd_sad32x16_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  __m256i sad = _mm256_setzero_si256();
  uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  uint16_t *secp = CONVERT_TO_SHORTPTR(second_pred);
  const int left_shift = 2;
  int row_section = 0;

  while (row_section < 4) {
    sad32x4(srcp, src_stride, refp, ref_stride, secp, &sad);
    srcp += src_stride << left_shift;
    refp += ref_stride << left_shift;
    secp += 32 << left_shift;
    row_section += 1;
  }
  return get_sad_from_mm256_epi32(&sad);
}

unsigned int aom_highbd_sad32x32_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  const int left_shift = 4;
  uint32_t sum = aom_highbd_sad32x16_avg_avx2(src, src_stride, ref, ref_stride,
                                              second_pred);
  src += src_stride << left_shift;
  ref += ref_stride << left_shift;
  second_pred += 32 << left_shift;
  sum += aom_highbd_sad32x16_avg_avx2(src, src_stride, ref, ref_stride,
                                      second_pred);
  return sum;
}

unsigned int aom_highbd_sad32x64_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  const int left_shift = 5;
  uint32_t sum = aom_highbd_sad32x32_avg_avx2(src, src_stride, ref, ref_stride,
                                              second_pred);
  src += src_stride << left_shift;
  ref += ref_stride << left_shift;
  second_pred += 32 << left_shift;
  sum += aom_highbd_sad32x32_avg_avx2(src, src_stride, ref, ref_stride,
                                      second_pred);
  return sum;
}

#if !CONFIG_REALTIME_ONLY
unsigned int aom_highbd_sad64x16_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  __m256i sad = _mm256_setzero_si256();
  uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  uint16_t *secp = CONVERT_TO_SHORTPTR(second_pred);
  const int left_shift = 1;
  int row_section = 0;

  while (row_section < 8) {
    sad64x2(srcp, src_stride, refp, ref_stride, secp, &sad);
    srcp += src_stride << left_shift;
    refp += ref_stride << left_shift;
    secp += 64 << left_shift;
    row_section += 1;
  }
  return get_sad_from_mm256_epi32(&sad);
}
#endif  // !CONFIG_REALTIME_ONLY

unsigned int aom_highbd_sad64x32_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  __m256i sad = _mm256_setzero_si256();
  uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  uint16_t *secp = CONVERT_TO_SHORTPTR(second_pred);
  const int left_shift = 1;
  int row_section = 0;

  while (row_section < 16) {
    sad64x2(srcp, src_stride, refp, ref_stride, secp, &sad);
    srcp += src_stride << left_shift;
    refp += ref_stride << left_shift;
    secp += 64 << left_shift;
    row_section += 1;
  }
  return get_sad_from_mm256_epi32(&sad);
}

unsigned int aom_highbd_sad64x64_avg_avx2(const uint8_t *src, int src_stride,
                                          const uint8_t *ref, int ref_stride,
                                          const uint8_t *second_pred) {
  const int left_shift = 5;
  uint32_t sum = aom_highbd_sad64x32_avg_avx2(src, src_stride, ref, ref_stride,
                                              second_pred);
  src += src_stride << left_shift;
  ref += ref_stride << left_shift;
  second_pred += 64 << left_shift;
  sum += aom_highbd_sad64x32_avg_avx2(src, src_stride, ref, ref_stride,
                                      second_pred);
  return sum;
}

unsigned int aom_highbd_sad64x128_avg_avx2(const uint8_t *src, int src_stride,
                                           const uint8_t *ref, int ref_stride,
                                           const uint8_t *second_pred) {
  const int left_shift = 6;
  uint32_t sum = aom_highbd_sad64x64_avg_avx2(src, src_stride, ref, ref_stride,
                                              second_pred);
  src += src_stride << left_shift;
  ref += ref_stride << left_shift;
  second_pred += 64 << left_shift;
  sum += aom_highbd_sad64x64_avg_avx2(src, src_stride, ref, ref_stride,
                                      second_pred);
  return sum;
}

unsigned int aom_highbd_sad128x64_avg_avx2(const uint8_t *src, int src_stride,
                                           const uint8_t *ref, int ref_stride,
                                           const uint8_t *second_pred) {
  __m256i sad = _mm256_setzero_si256();
  uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  uint16_t *refp = CONVERT_TO_SHORTPTR(ref);
  uint16_t *secp = CONVERT_TO_SHORTPTR(second_pred);
  int row = 0;
  while (row < 64) {
    sad128x1(srcp, refp, secp, &sad);
    srcp += src_stride;
    refp += ref_stride;
    secp += 16 << 3;
    row += 1;
  }
  return get_sad_from_mm256_epi32(&sad);
}

unsigned int aom_highbd_sad128x128_avg_avx2(const uint8_t *src, int src_stride,
                                            const uint8_t *ref, int ref_stride,
                                            const uint8_t *second_pred) {
  unsigned int sum;
  const int left_shift = 6;

  sum = aom_highbd_sad128x64_avg_avx2(src, src_stride, ref, ref_stride,
                                      second_pred);
  src += src_stride << left_shift;
  ref += ref_stride << left_shift;
  second_pred += 128 << left_shift;
  sum += aom_highbd_sad128x64_avg_avx2(src, src_stride, ref, ref_stride,
                                       second_pred);
  return sum;
}

// SAD 4D
// Combine 4 __m256i lane-wise sums into 4 uint32_t results in an __m128i.
// Unpack+add of 32-bit lanes pairs [v0|v1] and [v2|v3]; unpack+add of 64-bit
// halves aligns [v0, v1, v2, v3] per 128-bit lane before folding the two
// 128-bit lanes together.
static inline __m128i reduce_4d_sad_from_mm256_epi32(const __m256i *v0,
                                                     const __m256i *v1,
                                                     const __m256i *v2,
                                                     const __m256i *v3) {
  const __m256i t0 = _mm256_unpacklo_epi32(*v0, *v1);
  const __m256i t1 = _mm256_unpackhi_epi32(*v0, *v1);
  const __m256i s01 = _mm256_add_epi32(t0, t1);
  const __m256i t2 = _mm256_unpacklo_epi32(*v2, *v3);
  const __m256i t3 = _mm256_unpackhi_epi32(*v2, *v3);
  const __m256i s23 = _mm256_add_epi32(t2, t3);
  const __m256i u0 = _mm256_unpacklo_epi64(s01, s23);
  const __m256i u1 = _mm256_unpackhi_epi64(s01, s23);
  const __m256i u = _mm256_add_epi32(u0, u1);
  return _mm_add_epi32(_mm256_castsi256_si128(u),
                       _mm256_extracti128_si256(u, 1));
}

#define HIGHBD_SAD16_INIT_4D(sp, r0p, r1p, r2p, r3p, off, a0, a1, a2, a3)   \
  do {                                                                      \
    const __m256i sv = _mm256_loadu_si256((const __m256i *)((sp) + (off))); \
    (a0) = _mm256_abs_epi16(_mm256_sub_epi16(                               \
        sv, _mm256_loadu_si256((const __m256i *)((r0p) + (off)))));         \
    (a1) = _mm256_abs_epi16(_mm256_sub_epi16(                               \
        sv, _mm256_loadu_si256((const __m256i *)((r1p) + (off)))));         \
    (a2) = _mm256_abs_epi16(_mm256_sub_epi16(                               \
        sv, _mm256_loadu_si256((const __m256i *)((r2p) + (off)))));         \
    (a3) = _mm256_abs_epi16(_mm256_sub_epi16(                               \
        sv, _mm256_loadu_si256((const __m256i *)((r3p) + (off)))));         \
  } while (0)

#define HIGHBD_SAD16_STEP_4D(sp, r0p, r1p, r2p, r3p, off, a0, a1, a2, a3)      \
  do {                                                                         \
    const __m256i sv = _mm256_loadu_si256((const __m256i *)((sp) + (off)));    \
    (a0) = _mm256_add_epi16(                                                   \
        (a0), _mm256_abs_epi16(_mm256_sub_epi16(                               \
                  sv, _mm256_loadu_si256((const __m256i *)((r0p) + (off)))))); \
    (a1) = _mm256_add_epi16(                                                   \
        (a1), _mm256_abs_epi16(_mm256_sub_epi16(                               \
                  sv, _mm256_loadu_si256((const __m256i *)((r1p) + (off)))))); \
    (a2) = _mm256_add_epi16(                                                   \
        (a2), _mm256_abs_epi16(_mm256_sub_epi16(                               \
                  sv, _mm256_loadu_si256((const __m256i *)((r2p) + (off)))))); \
    (a3) = _mm256_add_epi16(                                                   \
        (a3), _mm256_abs_epi16(_mm256_sub_epi16(                               \
                  sv, _mm256_loadu_si256((const __m256i *)((r3p) + (off)))))); \
  } while (0)

#define HIGHBD_SAD16_INIT_3D(sp, r0p, r1p, r2p, off, a0, a1, a2)             \
  do {                                                                       \
    const __m256i sv = _mm256_loadu_si256((const __m256i *)((sp) + (off)));  \
    const __m256i v0 = _mm256_loadu_si256((const __m256i *)((r0p) + (off))); \
    const __m256i v1 = _mm256_loadu_si256((const __m256i *)((r1p) + (off))); \
    const __m256i v2 = _mm256_loadu_si256((const __m256i *)((r2p) + (off))); \
    (a0) = _mm256_abs_epi16(_mm256_sub_epi16(sv, v0));                       \
    (a1) = _mm256_abs_epi16(_mm256_sub_epi16(sv, v1));                       \
    (a2) = _mm256_abs_epi16(_mm256_sub_epi16(sv, v2));                       \
  } while (0)

#define HIGHBD_SAD16_STEP_3D(sp, r0p, r1p, r2p, off, a0, a1, a2)               \
  do {                                                                         \
    const __m256i sv = _mm256_loadu_si256((const __m256i *)((sp) + (off)));    \
    const __m256i v0 = _mm256_loadu_si256((const __m256i *)((r0p) + (off)));   \
    const __m256i v1 = _mm256_loadu_si256((const __m256i *)((r1p) + (off)));   \
    const __m256i v2 = _mm256_loadu_si256((const __m256i *)((r2p) + (off)));   \
    (a0) = _mm256_add_epi16((a0), _mm256_abs_epi16(_mm256_sub_epi16(sv, v0))); \
    (a1) = _mm256_add_epi16((a1), _mm256_abs_epi16(_mm256_sub_epi16(sv, v1))); \
    (a2) = _mm256_add_epi16((a2), _mm256_abs_epi16(_mm256_sub_epi16(sv, v2))); \
  } while (0)

void aom_highbd_sad4x4x4d_avx2(const uint8_t *src, int src_stride,
                               const uint8_t *const ref_array[4],
                               int ref_stride, uint32_t sad_array[4]) {
  const uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  const ptrdiff_t ss = src_stride;
  const ptrdiff_t rs = ref_stride;
  const ptrdiff_t rs2 = 2 * rs;

  const __m128i s01 = xx_loadu_2x64(srcp + ss, srcp);
  const uint16_t *r = CONVERT_TO_SHORTPTR(ref_array[0]);
  __m128i d0 = _mm_abs_epi16(_mm_sub_epi16(s01, xx_loadu_2x64(r + rs, r)));
  r = CONVERT_TO_SHORTPTR(ref_array[1]);
  __m128i d1 = _mm_abs_epi16(_mm_sub_epi16(s01, xx_loadu_2x64(r + rs, r)));
  r = CONVERT_TO_SHORTPTR(ref_array[2]);
  __m128i d2 = _mm_abs_epi16(_mm_sub_epi16(s01, xx_loadu_2x64(r + rs, r)));
  r = CONVERT_TO_SHORTPTR(ref_array[3]);
  __m128i d3 = _mm_abs_epi16(_mm_sub_epi16(s01, xx_loadu_2x64(r + rs, r)));

  srcp += 2 * ss;
  const __m128i s23 = xx_loadu_2x64(srcp + ss, srcp);
  r = CONVERT_TO_SHORTPTR(ref_array[0]) + rs2;
  d0 = _mm_add_epi16(
      d0, _mm_abs_epi16(_mm_sub_epi16(s23, xx_loadu_2x64(r + rs, r))));
  r = CONVERT_TO_SHORTPTR(ref_array[1]) + rs2;
  d1 = _mm_add_epi16(
      d1, _mm_abs_epi16(_mm_sub_epi16(s23, xx_loadu_2x64(r + rs, r))));
  r = CONVERT_TO_SHORTPTR(ref_array[2]) + rs2;
  d2 = _mm_add_epi16(
      d2, _mm_abs_epi16(_mm_sub_epi16(s23, xx_loadu_2x64(r + rs, r))));
  r = CONVERT_TO_SHORTPTR(ref_array[3]) + rs2;
  d3 = _mm_add_epi16(
      d3, _mm_abs_epi16(_mm_sub_epi16(s23, xx_loadu_2x64(r + rs, r))));

  // Each 16-bit lane in d0..d3 sums 2 pixels (<= 2 * 4095 = 8190). Two 16-bit
  // folds sum 8 pixels per lane (<= 8 * 4095 = 32760 <= INT16_MAX) before a
  // single 128-bit madd_epi16 produces all 4 32-bit SAD results.
  const __m128i a01 =
      _mm_add_epi16(_mm_unpacklo_epi64(d0, d1), _mm_unpackhi_epi64(d0, d1));
  const __m128i a23 =
      _mm_add_epi16(_mm_unpacklo_epi64(d2, d3), _mm_unpackhi_epi64(d2, d3));
  const __m128i even = _mm_castps_si128(_mm_shuffle_ps(
      _mm_castsi128_ps(a01), _mm_castsi128_ps(a23), _MM_SHUFFLE(2, 0, 2, 0)));
  const __m128i odd = _mm_castps_si128(_mm_shuffle_ps(
      _mm_castsi128_ps(a01), _mm_castsi128_ps(a23), _MM_SHUFFLE(3, 1, 3, 1)));
  const __m128i sad =
      _mm_madd_epi16(_mm_add_epi16(even, odd), _mm_set1_epi16(1));
  _mm_storeu_si128((__m128i *)sad_array, sad);
}

static AOM_FORCE_INLINE void highbd_sad8x8_block_4d_avx2(
    const uint16_t *srcp, ptrdiff_t ss, const uint8_t *const ref_array[4],
    ptrdiff_t ro, ptrdiff_t rs, __m256i *sum01, __m256i *sum23) {
  __m256i s = yy_loadu2_128(srcp + ss, srcp);
  const uint16_t *r = CONVERT_TO_SHORTPTR(ref_array[0]) + ro;
  __m256i a0 = _mm256_abs_epi16(_mm256_sub_epi16(s, yy_loadu2_128(r + rs, r)));
  r = CONVERT_TO_SHORTPTR(ref_array[1]) + ro;
  __m256i a1 = _mm256_abs_epi16(_mm256_sub_epi16(s, yy_loadu2_128(r + rs, r)));
  r = CONVERT_TO_SHORTPTR(ref_array[2]) + ro;
  __m256i a2 = _mm256_abs_epi16(_mm256_sub_epi16(s, yy_loadu2_128(r + rs, r)));
  r = CONVERT_TO_SHORTPTR(ref_array[3]) + ro;
  __m256i a3 = _mm256_abs_epi16(_mm256_sub_epi16(s, yy_loadu2_128(r + rs, r)));
  for (int i = 2; i < 8; i += 2) {
    srcp += 2 * ss;
    ro += 2 * rs;
    s = yy_loadu2_128(srcp + ss, srcp);
    r = CONVERT_TO_SHORTPTR(ref_array[0]) + ro;
    a0 = _mm256_add_epi16(
        a0, _mm256_abs_epi16(_mm256_sub_epi16(s, yy_loadu2_128(r + rs, r))));
    r = CONVERT_TO_SHORTPTR(ref_array[1]) + ro;
    a1 = _mm256_add_epi16(
        a1, _mm256_abs_epi16(_mm256_sub_epi16(s, yy_loadu2_128(r + rs, r))));
    r = CONVERT_TO_SHORTPTR(ref_array[2]) + ro;
    a2 = _mm256_add_epi16(
        a2, _mm256_abs_epi16(_mm256_sub_epi16(s, yy_loadu2_128(r + rs, r))));
    r = CONVERT_TO_SHORTPTR(ref_array[3]) + ro;
    a3 = _mm256_add_epi16(
        a3, _mm256_abs_epi16(_mm256_sub_epi16(s, yy_loadu2_128(r + rs, r))));
  }

  // Each 16-bit lane in a0..a3 sums 4 pixels (<= 4 * 4095 = 16380). Folding
  // pairs in 16-bit gives <= 8 * 4095 = 32760 <= INT16_MAX before 2 madds.
  const __m256i t01 = _mm256_add_epi16(_mm256_unpacklo_epi32(a0, a1),
                                       _mm256_unpackhi_epi32(a0, a1));
  const __m256i t23 = _mm256_add_epi16(_mm256_unpacklo_epi32(a2, a3),
                                       _mm256_unpackhi_epi32(a2, a3));
  const __m256i ones = _mm256_set1_epi16(1);
  *sum01 = _mm256_madd_epi16(t01, ones);
  *sum23 = _mm256_madd_epi16(t23, ones);
}

static AOM_FORCE_INLINE void highbd_store_4d_from_pairs_avx2(
    uint32_t sad_array[4], __m256i m01, __m256i m23, int shift) {
  const __m256i u = _mm256_add_epi32(_mm256_unpacklo_epi64(m01, m23),
                                     _mm256_unpackhi_epi64(m01, m23));
  __m128i sad =
      _mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1));
  if (shift) sad = _mm_slli_epi32(sad, 1);
  _mm_storeu_si128((__m128i *)sad_array, sad);
}

void aom_highbd_sad8x8x4d_avx2(const uint8_t *src, int src_stride,
                               const uint8_t *const ref_array[4],
                               int ref_stride, uint32_t sad_array[4]) {
  __m256i m01, m23;
  highbd_sad8x8_block_4d_avx2(CONVERT_TO_SHORTPTR(src), src_stride, ref_array,
                              0, ref_stride, &m01, &m23);
  highbd_store_4d_from_pairs_avx2(sad_array, m01, m23, 0);
}

void aom_highbd_sad_skip_8x16x4d_avx2(const uint8_t *src, int src_stride,
                                      const uint8_t *const ref_array[4],
                                      int ref_stride, uint32_t sad_array[4]) {
  __m256i m01, m23;
  highbd_sad8x8_block_4d_avx2(CONVERT_TO_SHORTPTR(src),
                              (ptrdiff_t)src_stride * 2, ref_array, 0,
                              (ptrdiff_t)ref_stride * 2, &m01, &m23);
  highbd_store_4d_from_pairs_avx2(sad_array, m01, m23, 1);
}

#if !CONFIG_REALTIME_ONLY
void aom_highbd_sad_skip_8x32x4d_avx2(const uint8_t *src, int src_stride,
                                      const uint8_t *const ref_array[4],
                                      int ref_stride, uint32_t sad_array[4]) {
  const uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  const ptrdiff_t ss = src_stride;
  const ptrdiff_t rs = ref_stride;
  __m256i m01_0, m23_0, m01_1, m23_1;
  highbd_sad8x8_block_4d_avx2(srcp, 2 * ss, ref_array, 0, 2 * rs, &m01_0,
                              &m23_0);
  highbd_sad8x8_block_4d_avx2(srcp + 16 * ss, 2 * ss, ref_array, 16 * rs,
                              2 * rs, &m01_1, &m23_1);
  highbd_store_4d_from_pairs_avx2(sad_array, _mm256_add_epi32(m01_0, m01_1),
                                  _mm256_add_epi32(m23_0, m23_1), 1);
}
#endif  // !CONFIG_REALTIME_ONLY

// Shares src loads across candidates and sums 8 vectors per 16-bit madd
// (8 * 4095 = 32760 <= INT16_MAX for 12-bit inputs).
static AOM_FORCE_INLINE void aom_highbd_sadMxNx4d_avx2(
    int M, int N, int shift, const uint8_t *src, ptrdiff_t src_stride,
    const uint8_t *const ref_array[4], ptrdiff_t ref_stride,
    uint32_t sad_array[4]) {
  const uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  const uint16_t *r0 = CONVERT_TO_SHORTPTR(ref_array[0]);
  const uint16_t *r1 = CONVERT_TO_SHORTPTR(ref_array[1]);
  const uint16_t *r2 = CONVERT_TO_SHORTPTR(ref_array[2]);
  const uint16_t *r3 = CONVERT_TO_SHORTPTR(ref_array[3]);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i sum0 = _mm256_setzero_si256();
  __m256i sum1 = _mm256_setzero_si256();
  __m256i sum2 = _mm256_setzero_si256();
  __m256i sum3 = _mm256_setzero_si256();

  if (M == 16) {
    if (N == 4) {
      __m256i a0, a1, a2, a3;
      HIGHBD_SAD16_INIT_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
      for (int k = 1; k < 4; ++k) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
        HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
      }
      sum0 = _mm256_madd_epi16(a0, ones);
      sum1 = _mm256_madd_epi16(a1, ones);
      sum2 = _mm256_madd_epi16(a2, ones);
      sum3 = _mm256_madd_epi16(a3, ones);
    } else {
      assert(N % 8 == 0);
      for (int row = 0; row < N; row += 8) {
        if (row > 0) {
          srcp += src_stride;
          r0 += ref_stride;
          r1 += ref_stride;
          r2 += ref_stride;
          r3 += ref_stride;
        }
        __m256i a0, a1, a2, a3;
        HIGHBD_SAD16_INIT_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
        for (int k = 1; k < 8; ++k) {
          srcp += src_stride;
          r0 += ref_stride;
          r1 += ref_stride;
          r2 += ref_stride;
          r3 += ref_stride;
          HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
        }
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, ones));
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, ones));
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(a2, ones));
        sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(a3, ones));
      }
    }
  } else if (M == 32) {
    assert(N % 4 == 0);
    // Keep 4-candidate accumulators in registers without spilling YMMs.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int row = 0; row < N; row += 4) {
      if (row > 0) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
      }
      __m256i a0, a1, a2, a3;
      HIGHBD_SAD16_INIT_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 16, a0, a1, a2, a3);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (int k = 1; k < 4; ++k) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
        HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
        HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 16, a0, a1, a2, a3);
      }
      sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, ones));
      sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, ones));
      sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(a2, ones));
      sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(a3, ones));
    }
  } else if (M == 64) {
    assert(N % 2 == 0);
    for (int row = 0; row < N; row += 2) {
      if (row > 0) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
      }
      __m256i a0, a1, a2, a3;
      HIGHBD_SAD16_INIT_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 16, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 32, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 48, a0, a1, a2, a3);
      srcp += src_stride;
      r0 += ref_stride;
      r1 += ref_stride;
      r2 += ref_stride;
      r3 += ref_stride;
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 16, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 32, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 48, a0, a1, a2, a3);
      sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, ones));
      sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, ones));
      sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(a2, ones));
      sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(a3, ones));
    }
  } else if (M == 128) {
    for (int row = 0; row < N; ++row) {
      if (row > 0) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
      }
      __m256i a0, a1, a2, a3;
      HIGHBD_SAD16_INIT_4D(srcp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 16, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 32, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 48, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 64, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 80, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 96, a0, a1, a2, a3);
      HIGHBD_SAD16_STEP_4D(srcp, r0, r1, r2, r3, 112, a0, a1, a2, a3);
      sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, ones));
      sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, ones));
      sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(a2, ones));
      sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(a3, ones));
    }
  } else {
    assert(0);
  }

  __m128i sad = reduce_4d_sad_from_mm256_epi32(&sum0, &sum1, &sum2, &sum3);
  if (shift) sad = _mm_slli_epi32(sad, 1);
  _mm_storeu_si128((__m128i *)sad_array, sad);
}

static AOM_FORCE_INLINE void aom_highbd_sadMxNx3d_avx2(
    int M, int N, const uint8_t *src, ptrdiff_t src_stride,
    const uint8_t *const ref_array[4], ptrdiff_t ref_stride,
    uint32_t sad_array[4]) {
  const uint16_t *srcp = CONVERT_TO_SHORTPTR(src);
  const uint16_t *r0 = CONVERT_TO_SHORTPTR(ref_array[0]);
  const uint16_t *r1 = CONVERT_TO_SHORTPTR(ref_array[1]);
  const uint16_t *r2 = CONVERT_TO_SHORTPTR(ref_array[2]);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i sum0 = _mm256_setzero_si256();
  __m256i sum1 = _mm256_setzero_si256();
  __m256i sum2 = _mm256_setzero_si256();

  if (M == 16) {
    if (N == 4) {
      __m256i a0, a1, a2;
      HIGHBD_SAD16_INIT_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
      for (int k = 1; k < 4; ++k) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
      }
      sum0 = _mm256_madd_epi16(a0, ones);
      sum1 = _mm256_madd_epi16(a1, ones);
      sum2 = _mm256_madd_epi16(a2, ones);
    } else {
      assert(N % 8 == 0);
      for (int row = 0; row < N; row += 8) {
        if (row > 0) {
          srcp += src_stride;
          r0 += ref_stride;
          r1 += ref_stride;
          r2 += ref_stride;
        }
        __m256i a0, a1, a2;
        HIGHBD_SAD16_INIT_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
        for (int k = 1; k < 8; ++k) {
          srcp += src_stride;
          r0 += ref_stride;
          r1 += ref_stride;
          r2 += ref_stride;
          HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
        }
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, ones));
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, ones));
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(a2, ones));
      }
    }
  } else if (M == 32) {
    assert(N % 4 == 0);
    for (int row = 0; row < N; row += 4) {
      if (row > 0) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
      }
      __m256i a0, a1, a2;
      HIGHBD_SAD16_INIT_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 16, a0, a1, a2);
      for (int k = 1; k < 4; ++k) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
        HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 16, a0, a1, a2);
      }
      sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, ones));
      sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, ones));
      sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(a2, ones));
    }
  } else if (M == 64) {
    assert(N % 2 == 0);
    for (int row = 0; row < N; row += 2) {
      if (row > 0) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
      }
      __m256i a0, a1, a2;
      HIGHBD_SAD16_INIT_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 16, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 32, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 48, a0, a1, a2);
      srcp += src_stride;
      r0 += ref_stride;
      r1 += ref_stride;
      r2 += ref_stride;
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 16, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 32, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 48, a0, a1, a2);
      sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, ones));
      sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, ones));
      sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(a2, ones));
    }
  } else if (M == 128) {
    for (int row = 0; row < N; ++row) {
      if (row > 0) {
        srcp += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
      }
      __m256i a0, a1, a2;
      HIGHBD_SAD16_INIT_3D(srcp, r0, r1, r2, 0, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 16, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 32, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 48, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 64, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 80, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 96, a0, a1, a2);
      HIGHBD_SAD16_STEP_3D(srcp, r0, r1, r2, 112, a0, a1, a2);
      sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, ones));
      sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, ones));
      sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(a2, ones));
    }
  } else {
    assert(0);
  }

  const __m256i zero = _mm256_setzero_si256();
  const __m128i sad =
      reduce_4d_sad_from_mm256_epi32(&sum0, &sum1, &sum2, &zero);
  _mm_storeu_si128((__m128i *)sad_array, sad);
}

#undef HIGHBD_SAD16_INIT_4D
#undef HIGHBD_SAD16_STEP_4D
#undef HIGHBD_SAD16_INIT_3D
#undef HIGHBD_SAD16_STEP_3D

#define HIGHBD_SAD_MXNX4D_AVX2(m, n)                                           \
  void aom_highbd_sad##m##x##n##x4d_avx2(                                      \
      const uint8_t *src, int src_stride, const uint8_t *const ref_array[4],   \
      int ref_stride, uint32_t sad_array[4]) {                                 \
    aom_highbd_sadMxNx4d_avx2(m, n, 0, src, src_stride, ref_array, ref_stride, \
                              sad_array);                                      \
  }
#define HIGHBD_SAD_SKIP_MXNX4D_AVX2(m, n)                                    \
  void aom_highbd_sad_skip_##m##x##n##x4d_avx2(                              \
      const uint8_t *src, int src_stride, const uint8_t *const ref_array[4], \
      int ref_stride, uint32_t sad_array[4]) {                               \
    aom_highbd_sadMxNx4d_avx2(m, (n / 2), 1, src, (ptrdiff_t)src_stride * 2, \
                              ref_array, (ptrdiff_t)ref_stride * 2,          \
                              sad_array);                                    \
  }
#define HIGHBD_SAD_MXNX3D_AVX2(m, n)                                         \
  void aom_highbd_sad##m##x##n##x3d_avx2(                                    \
      const uint8_t *src, int src_stride, const uint8_t *const ref_array[4], \
      int ref_stride, uint32_t sad_array[4]) {                               \
    aom_highbd_sadMxNx3d_avx2(m, n, src, src_stride, ref_array, ref_stride,  \
                              sad_array);                                    \
  }

HIGHBD_SAD_MXNX4D_AVX2(16, 8)
HIGHBD_SAD_MXNX4D_AVX2(16, 16)
HIGHBD_SAD_MXNX4D_AVX2(16, 32)

HIGHBD_SAD_MXNX4D_AVX2(32, 16)
HIGHBD_SAD_MXNX4D_AVX2(32, 32)
HIGHBD_SAD_MXNX4D_AVX2(32, 64)

HIGHBD_SAD_MXNX4D_AVX2(64, 32)
HIGHBD_SAD_MXNX4D_AVX2(64, 64)
HIGHBD_SAD_MXNX4D_AVX2(64, 128)

HIGHBD_SAD_MXNX4D_AVX2(128, 64)
HIGHBD_SAD_MXNX4D_AVX2(128, 128)

#if !CONFIG_REALTIME_ONLY
HIGHBD_SAD_MXNX4D_AVX2(16, 4)
HIGHBD_SAD_MXNX4D_AVX2(16, 64)
HIGHBD_SAD_MXNX4D_AVX2(32, 8)
HIGHBD_SAD_MXNX4D_AVX2(64, 16)
#endif  // !CONFIG_REALTIME_ONLY

HIGHBD_SAD_SKIP_MXNX4D_AVX2(16, 16)
HIGHBD_SAD_SKIP_MXNX4D_AVX2(16, 32)

HIGHBD_SAD_SKIP_MXNX4D_AVX2(32, 16)
HIGHBD_SAD_SKIP_MXNX4D_AVX2(32, 32)
HIGHBD_SAD_SKIP_MXNX4D_AVX2(32, 64)

HIGHBD_SAD_SKIP_MXNX4D_AVX2(64, 32)
HIGHBD_SAD_SKIP_MXNX4D_AVX2(64, 64)
HIGHBD_SAD_SKIP_MXNX4D_AVX2(64, 128)

HIGHBD_SAD_SKIP_MXNX4D_AVX2(128, 64)
HIGHBD_SAD_SKIP_MXNX4D_AVX2(128, 128)

#if !CONFIG_REALTIME_ONLY
HIGHBD_SAD_SKIP_MXNX4D_AVX2(16, 64)
HIGHBD_SAD_SKIP_MXNX4D_AVX2(64, 16)
#endif  // !CONFIG_REALTIME_ONLY

HIGHBD_SAD_MXNX3D_AVX2(16, 8)
HIGHBD_SAD_MXNX3D_AVX2(16, 16)
HIGHBD_SAD_MXNX3D_AVX2(16, 32)

HIGHBD_SAD_MXNX3D_AVX2(32, 16)
HIGHBD_SAD_MXNX3D_AVX2(32, 32)
HIGHBD_SAD_MXNX3D_AVX2(32, 64)

HIGHBD_SAD_MXNX3D_AVX2(64, 32)
HIGHBD_SAD_MXNX3D_AVX2(64, 64)
HIGHBD_SAD_MXNX3D_AVX2(64, 128)

HIGHBD_SAD_MXNX3D_AVX2(128, 64)
HIGHBD_SAD_MXNX3D_AVX2(128, 128)

#if !CONFIG_REALTIME_ONLY
HIGHBD_SAD_MXNX3D_AVX2(16, 4)
HIGHBD_SAD_MXNX3D_AVX2(16, 64)
HIGHBD_SAD_MXNX3D_AVX2(32, 8)
HIGHBD_SAD_MXNX3D_AVX2(64, 16)
#endif  // !CONFIG_REALTIME_ONLY
