/*
 * Copyright (c) 2020, Alliance for Open Media. All rights reserved.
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

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/aom_filter.h"
#include "aom_dsp/x86/synonyms.h"

typedef void (*high_variance_fn_t)(const uint16_t *src, int src_stride,
                                   const uint16_t *ref, int ref_stride,
                                   uint32_t *sse, int *sum);

static inline __m256i pack_bil_filter_avx2(int offset) {
  assert(offset > 0 && offset < BIL_SUBPEL_SHIFTS);
  return _mm256_set1_epi16((int16_t)((uint32_t)bilinear_filters_2t[offset][1]
                                     << (15 - FILTER_BITS)));
}

// Exact for offset in [1, 7] and unsigned 8/10/12-bit pixels (<= 4095):
// prev + (((curr - prev) * (f << 8) + 16384) >> 15) ==
// (prev * (128 - f) + curr * f + 64) >> 7, with f << 8 <= 28672 <= INT16_MAX.
static inline __m256i highbd_bil_pair_avx2(const __m256i *prev,
                                           const __m256i *curr,
                                           const __m256i *filter) {
  return _mm256_add_epi16(
      *prev, _mm256_mulhrs_epi16(_mm256_sub_epi16(*curr, *prev), *filter));
}

static inline __m256i highbd_subpel_diff_16_avx2(const __m256i *pred,
                                                 const uint16_t *dst,
                                                 const uint16_t *sec,
                                                 bool has_sec) {
  const __m256i v_pred =
      has_sec
          ? _mm256_avg_epu16(*pred, _mm256_loadu_si256((const __m256i *)sec))
          : *pred;
  const __m256i v_dst = _mm256_loadu_si256((const __m256i *)dst);
  return _mm256_sub_epi16(v_pred, v_dst);
}

static inline void highbd_init_subpel_16_avx2(const __m256i *pred,
                                              const uint16_t *dst,
                                              const uint16_t *sec, bool has_sec,
                                              __m256i *sum1, __m256i *sse1) {
  const __m256i diff = highbd_subpel_diff_16_avx2(pred, dst, sec, has_sec);
  *sum1 = diff;
  *sse1 = _mm256_madd_epi16(diff, diff);
}

static inline void highbd_accum_subpel_16_avx2(const __m256i *pred,
                                               const uint16_t *dst,
                                               const uint16_t *sec,
                                               bool has_sec, __m256i *sum1,
                                               __m256i *sse1) {
  const __m256i diff = highbd_subpel_diff_16_avx2(pred, dst, sec, has_sec);
  *sum1 = _mm256_add_epi16(*sum1, diff);
  *sse1 = _mm256_add_epi32(*sse1, _mm256_madd_epi16(diff, diff));
}

static inline void highbd_flush_accum_avx2(const __m256i *sum1,
                                           const __m256i *sse1,
                                           const __m256i *one,
                                           const __m256i *zeros,
                                           __m256i *v_sum32, __m256i *v_sse64) {
  *v_sum32 = _mm256_add_epi32(*v_sum32, _mm256_madd_epi16(*sum1, *one));
  *v_sse64 = _mm256_add_epi64(*v_sse64, _mm256_unpacklo_epi32(*sse1, *zeros));
  *v_sse64 = _mm256_add_epi64(*v_sse64, _mm256_unpackhi_epi32(*sse1, *zeros));
}

static inline __m256i highbd_load_bil_avx2(const uint16_t *sr,
                                           const __m256i *filter) {
  const __m256i s0 = _mm256_loadu_si256((const __m256i *)sr);
  const __m256i s1 = _mm256_loadu_si256((const __m256i *)(sr + 1));
  return highbd_bil_pair_avx2(&s0, &s1, filter);
}

static AOM_FORCE_INLINE uint32_t highbd_sub_pixel_var_core_avx2(
    const uint8_t *src8, int src_stride, int H, int W, int xoffset, int yoffset,
    const uint8_t *dst8, int dst_stride, const uint8_t *sec8, bool has_sec,
    int bd, int rshift, uint32_t *sse) {
  assert(W >= 16 && (W & 15) == 0);
  assert(H == 4 || (H >= 8 && (H & 7) == 0));
  assert(xoffset >= 0 && xoffset < BIL_SUBPEL_SHIFTS);
  assert(yoffset >= 0 && yoffset < BIL_SUBPEL_SHIFTS);
  assert(!has_sec || sec8 != NULL);
  assert(bd == 8 || bd == 10 || bd == 12);
  assert(rshift >= 0 && rshift < 31 && (1 << rshift) == W * H);

  const uint16_t *const src = CONVERT_TO_SHORTPTR(src8);
  const uint16_t *const dst = CONVERT_TO_SHORTPTR(dst8);
  const uint16_t *const sec = has_sec ? CONVERT_TO_SHORTPTR(sec8) : NULL;
  const __m256i one = _mm256_set1_epi16(1);
  const __m256i zeros = _mm256_setzero_si256();
  // Signed diffs fit in int16_t: 16 * 1023 = 16368 (<= 10b), 8 * 4095 = 32760.
  const int step = (H < 8) ? 4 : (bd <= 10 && (H & 15) == 0) ? 16 : 8;
  __m256i v_sum32 = _mm256_setzero_si256();
  __m256i v_sse64 = _mm256_setzero_si256();

#define HIGHBD_SUBPEL_STRIP_Y0(HPRED_EXPR)                                    \
  do {                                                                        \
    int col = 0;                                                              \
    do {                                                                      \
      const uint16_t *const src_col = src + col;                              \
      const uint16_t *const dst_col = dst + col;                              \
      const uint16_t *const sec_col = has_sec ? (sec + col) : NULL;           \
      int row = 0;                                                            \
      do {                                                                    \
        const uint16_t *sr = src_col + (ptrdiff_t)row * src_stride;           \
        const uint16_t *dr = dst_col + (ptrdiff_t)row * dst_stride;           \
        const uint16_t *sp = has_sec ? (sec_col + (ptrdiff_t)row * W) : NULL; \
        __m256i pred = (HPRED_EXPR);                                          \
        __m256i sum1, sse1;                                                   \
        highbd_init_subpel_16_avx2(&pred, dr, sp, has_sec, &sum1, &sse1);     \
        for (int i = 1; i < step; ++i) {                                      \
          const ptrdiff_t r = row + i;                                        \
          sr = src_col + r * src_stride;                                      \
          dr = dst_col + r * dst_stride;                                      \
          sp = has_sec ? (sec_col + r * W) : NULL;                            \
          pred = (HPRED_EXPR);                                                \
          highbd_accum_subpel_16_avx2(&pred, dr, sp, has_sec, &sum1, &sse1);  \
        }                                                                     \
        highbd_flush_accum_avx2(&sum1, &sse1, &one, &zeros, &v_sum32,         \
                                &v_sse64);                                    \
        row += step;                                                          \
      } while (row != H);                                                     \
      col += 16;                                                              \
    } while (col != W);                                                       \
  } while (0)

#define HIGHBD_SUBPEL_STRIP_Y(HPRED_EXPR, VPRED_EXPR)                         \
  do {                                                                        \
    int col = 0;                                                              \
    do {                                                                      \
      const uint16_t *const src_col = src + col;                              \
      const uint16_t *const dst_col = dst + col;                              \
      const uint16_t *const sec_col = has_sec ? (sec + col) : NULL;           \
      const uint16_t *sr = src_col;                                           \
      __m256i prev = (HPRED_EXPR);                                            \
      int row = 0;                                                            \
      do {                                                                    \
        sr = src_col + (ptrdiff_t)(row + 1) * src_stride;                     \
        const uint16_t *dr = dst_col + (ptrdiff_t)row * dst_stride;           \
        const uint16_t *sp = has_sec ? (sec_col + (ptrdiff_t)row * W) : NULL; \
        __m256i curr = (HPRED_EXPR);                                          \
        __m256i pred = (VPRED_EXPR);                                          \
        __m256i sum1, sse1;                                                   \
        highbd_init_subpel_16_avx2(&pred, dr, sp, has_sec, &sum1, &sse1);     \
        prev = curr;                                                          \
        for (int i = 1; i < step; ++i) {                                      \
          const ptrdiff_t r = row + i;                                        \
          sr = src_col + (r + 1) * src_stride;                                \
          dr = dst_col + r * dst_stride;                                      \
          sp = has_sec ? (sec_col + r * W) : NULL;                            \
          curr = (HPRED_EXPR);                                                \
          pred = (VPRED_EXPR);                                                \
          highbd_accum_subpel_16_avx2(&pred, dr, sp, has_sec, &sum1, &sse1);  \
          prev = curr;                                                        \
        }                                                                     \
        highbd_flush_accum_avx2(&sum1, &sse1, &one, &zeros, &v_sum32,         \
                                &v_sse64);                                    \
        row += step;                                                          \
      } while (row != H);                                                     \
      col += 16;                                                              \
    } while (col != W);                                                       \
  } while (0)

#define H_LOAD0 _mm256_loadu_si256((const __m256i *)sr)
#define H_AVG4                                              \
  _mm256_avg_epu16(_mm256_loadu_si256((const __m256i *)sr), \
                   _mm256_loadu_si256((const __m256i *)(sr + 1)))
#define H_BIL highbd_load_bil_avx2(sr, &filter1)

  if (xoffset == 0) {
    if (yoffset == 0) {
      HIGHBD_SUBPEL_STRIP_Y0(H_LOAD0);
    } else if (yoffset == 4) {
      HIGHBD_SUBPEL_STRIP_Y(H_LOAD0, _mm256_avg_epu16(prev, curr));
    } else {
      const __m256i filter2 = pack_bil_filter_avx2(yoffset);
      HIGHBD_SUBPEL_STRIP_Y(H_LOAD0,
                            highbd_bil_pair_avx2(&prev, &curr, &filter2));
    }
  } else if (xoffset == 4) {
    if (yoffset == 0) {
      HIGHBD_SUBPEL_STRIP_Y0(H_AVG4);
    } else if (yoffset == 4) {
      HIGHBD_SUBPEL_STRIP_Y(H_AVG4, _mm256_avg_epu16(prev, curr));
    } else {
      const __m256i filter2 = pack_bil_filter_avx2(yoffset);
      HIGHBD_SUBPEL_STRIP_Y(H_AVG4,
                            highbd_bil_pair_avx2(&prev, &curr, &filter2));
    }
  } else {
    const __m256i filter1 = pack_bil_filter_avx2(xoffset);
    if (yoffset == 0) {
      HIGHBD_SUBPEL_STRIP_Y0(H_BIL);
    } else if (yoffset == 4) {
      HIGHBD_SUBPEL_STRIP_Y(H_BIL, _mm256_avg_epu16(prev, curr));
    } else {
      const __m256i filter2 = pack_bil_filter_avx2(yoffset);
      HIGHBD_SUBPEL_STRIP_Y(H_BIL,
                            highbd_bil_pair_avx2(&prev, &curr, &filter2));
    }
  }

#undef H_BIL
#undef H_AVG4
#undef H_LOAD0
#undef HIGHBD_SUBPEL_STRIP_Y
#undef HIGHBD_SUBPEL_STRIP_Y0

  const __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(v_sum32),
                                       _mm256_extracti128_si256(v_sum32, 1));
  const __m128i sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
  const __m128i sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
  const int64_t sum_long = (int64_t)(int32_t)_mm_cvtsi128_si32(sum32);

  const __m128i sse128 = _mm_add_epi64(_mm256_castsi256_si128(v_sse64),
                                       _mm256_extracti128_si256(v_sse64, 1));
  const __m128i sse64 = _mm_add_epi64(sse128, _mm_srli_si128(sse128, 8));
  uint64_t sse_long;
  xx_storel_64(&sse_long, sse64);

  int sum;
  if (bd == 8) {
    *sse = (uint32_t)sse_long;
    sum = (int)sum_long;
  } else if (bd == 10) {
    *sse = (uint32_t)ROUND_POWER_OF_TWO(sse_long, 4);
    sum = (int)ROUND_POWER_OF_TWO(sum_long, 2);
  } else {
    *sse = (uint32_t)ROUND_POWER_OF_TWO(sse_long, 8);
    sum = (int)ROUND_POWER_OF_TWO(sum_long, 4);
  }
  const int64_t var = (int64_t)(*sse) - (((int64_t)sum * sum) >> rshift);
  return (var > 0) ? (uint32_t)var : 0;
}

static uint32_t highbd_sub_pixel_var_avx2(const uint8_t *src, int src_stride,
                                          int H, int W, int xoffset,
                                          int yoffset, const uint8_t *dst,
                                          int dst_stride, int bd, int rshift,
                                          uint32_t *sse) {
  return highbd_sub_pixel_var_core_avx2(src, src_stride, H, W, xoffset, yoffset,
                                        dst, dst_stride, NULL, false, bd,
                                        rshift, sse);
}

static uint32_t highbd_sub_pixel_avg_var_avx2(
    const uint8_t *src, int src_stride, int H, int W, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, const uint8_t *second_pred, int bd,
    int rshift, uint32_t *sse) {
  return highbd_sub_pixel_var_core_avx2(src, src_stride, H, W, xoffset, yoffset,
                                        dst, dst_stride, second_pred, true, bd,
                                        rshift, sse);
}

static void highbd_calc8x8var_avx2(const uint16_t *src, int src_stride,
                                   const uint16_t *ref, int ref_stride,
                                   uint32_t *sse, int *sum) {
  __m256i v_sum_d = _mm256_setzero_si256();
  __m256i v_sse_d = _mm256_setzero_si256();
  for (int i = 0; i < 8; i += 2) {
    const __m128i v_p_a0 = _mm_loadu_si128((const __m128i *)src);
    const __m128i v_p_a1 = _mm_loadu_si128((const __m128i *)(src + src_stride));
    const __m128i v_p_b0 = _mm_loadu_si128((const __m128i *)ref);
    const __m128i v_p_b1 = _mm_loadu_si128((const __m128i *)(ref + ref_stride));
    __m256i v_p_a = _mm256_castsi128_si256(v_p_a0);
    __m256i v_p_b = _mm256_castsi128_si256(v_p_b0);
    v_p_a = _mm256_inserti128_si256(v_p_a, v_p_a1, 1);
    v_p_b = _mm256_inserti128_si256(v_p_b, v_p_b1, 1);
    const __m256i v_diff = _mm256_sub_epi16(v_p_a, v_p_b);
    const __m256i v_sqrdiff = _mm256_madd_epi16(v_diff, v_diff);
    v_sum_d = _mm256_add_epi16(v_sum_d, v_diff);
    v_sse_d = _mm256_add_epi32(v_sse_d, v_sqrdiff);
    src += src_stride * 2;
    ref += ref_stride * 2;
  }
  __m256i v_sum00 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_sum_d));
  __m256i v_sum01 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_sum_d, 1));
  __m256i v_sum0 = _mm256_add_epi32(v_sum00, v_sum01);
  __m256i v_d_l = _mm256_unpacklo_epi32(v_sum0, v_sse_d);
  __m256i v_d_h = _mm256_unpackhi_epi32(v_sum0, v_sse_d);
  __m256i v_d_lh = _mm256_add_epi32(v_d_l, v_d_h);
  const __m128i v_d0_d = _mm256_castsi256_si128(v_d_lh);
  const __m128i v_d1_d = _mm256_extracti128_si256(v_d_lh, 1);
  __m128i v_d = _mm_add_epi32(v_d0_d, v_d1_d);
  v_d = _mm_add_epi32(v_d, _mm_srli_si128(v_d, 8));
  *sum = _mm_extract_epi32(v_d, 0);
  *sse = _mm_extract_epi32(v_d, 1);
}

static void highbd_calc16x16var_avx2(const uint16_t *src, int src_stride,
                                     const uint16_t *ref, int ref_stride,
                                     uint32_t *sse, int *sum) {
  __m256i v_sum_d = _mm256_setzero_si256();
  __m256i v_sse_d = _mm256_setzero_si256();
  const __m256i one = _mm256_set1_epi16(1);
  for (int i = 0; i < 16; ++i) {
    const __m256i v_p_a = _mm256_loadu_si256((const __m256i *)src);
    const __m256i v_p_b = _mm256_loadu_si256((const __m256i *)ref);
    const __m256i v_diff = _mm256_sub_epi16(v_p_a, v_p_b);
    const __m256i v_sqrdiff = _mm256_madd_epi16(v_diff, v_diff);
    v_sum_d = _mm256_add_epi16(v_sum_d, v_diff);
    v_sse_d = _mm256_add_epi32(v_sse_d, v_sqrdiff);
    src += src_stride;
    ref += ref_stride;
  }
  __m256i v_sum0 = _mm256_madd_epi16(v_sum_d, one);
  __m256i v_d_l = _mm256_unpacklo_epi32(v_sum0, v_sse_d);
  __m256i v_d_h = _mm256_unpackhi_epi32(v_sum0, v_sse_d);
  __m256i v_d_lh = _mm256_add_epi32(v_d_l, v_d_h);
  const __m128i v_d0_d = _mm256_castsi256_si128(v_d_lh);
  const __m128i v_d1_d = _mm256_extracti128_si256(v_d_lh, 1);
  __m128i v_d = _mm_add_epi32(v_d0_d, v_d1_d);
  v_d = _mm_add_epi32(v_d, _mm_srli_si128(v_d, 8));
  *sum = _mm_extract_epi32(v_d, 0);
  *sse = _mm_extract_epi32(v_d, 1);
}

static void highbd_10_variance_avx2(const uint16_t *src, int src_stride,
                                    const uint16_t *ref, int ref_stride, int w,
                                    int h, uint32_t *sse, int *sum,
                                    high_variance_fn_t var_fn, int block_size) {
  int i, j;
  uint64_t sse_long = 0;
  int32_t sum_long = 0;

  for (i = 0; i < h; i += block_size) {
    for (j = 0; j < w; j += block_size) {
      unsigned int sse0;
      int sum0;
      var_fn(src + src_stride * i + j, src_stride, ref + ref_stride * i + j,
             ref_stride, &sse0, &sum0);
      sse_long += sse0;
      sum_long += sum0;
    }
  }
  *sum = ROUND_POWER_OF_TWO(sum_long, 2);
  *sse = (uint32_t)ROUND_POWER_OF_TWO(sse_long, 4);
}

#define VAR_FN(w, h, block_size, shift)                                        \
  uint32_t aom_highbd_10_variance##w##x##h##_avx2(                             \
      const uint8_t *src8, int src_stride, const uint8_t *ref8,                \
      int ref_stride, uint32_t *sse) {                                         \
    int sum;                                                                   \
    int64_t var;                                                               \
    uint16_t *src = CONVERT_TO_SHORTPTR(src8);                                 \
    uint16_t *ref = CONVERT_TO_SHORTPTR(ref8);                                 \
    highbd_10_variance_avx2(src, src_stride, ref, ref_stride, w, h, sse, &sum, \
                            highbd_calc##block_size##x##block_size##var_avx2,  \
                            block_size);                                       \
    var = (int64_t)(*sse) - (((int64_t)sum * sum) >> shift);                   \
    return (var >= 0) ? (uint32_t)var : 0;                                     \
  }

VAR_FN(128, 128, 16, 14)
VAR_FN(128, 64, 16, 13)
VAR_FN(64, 128, 16, 13)
VAR_FN(64, 64, 16, 12)
VAR_FN(64, 32, 16, 11)
VAR_FN(32, 64, 16, 11)
VAR_FN(32, 32, 16, 10)
VAR_FN(32, 16, 16, 9)
VAR_FN(16, 32, 16, 9)
VAR_FN(16, 16, 16, 8)
VAR_FN(16, 8, 8, 7)
VAR_FN(8, 16, 8, 7)
VAR_FN(8, 8, 8, 6)

#if !CONFIG_REALTIME_ONLY
VAR_FN(16, 64, 16, 10)
VAR_FN(32, 8, 8, 8)
VAR_FN(64, 16, 16, 10)
VAR_FN(8, 32, 8, 8)
#endif  // !CONFIG_REALTIME_ONLY

#undef VAR_FN

unsigned int aom_highbd_10_mse16x16_avx2(const uint8_t *src8, int src_stride,
                                         const uint8_t *ref8, int ref_stride,
                                         unsigned int *sse) {
  int sum;
  uint16_t *src = CONVERT_TO_SHORTPTR(src8);
  uint16_t *ref = CONVERT_TO_SHORTPTR(ref8);
  highbd_10_variance_avx2(src, src_stride, ref, ref_stride, 16, 16, sse, &sum,
                          highbd_calc16x16var_avx2, 16);
  return *sse;
}

#define SSE2_HEIGHT(H)                                                 \
  uint32_t aom_highbd_10_sub_pixel_variance8x##H##_sse2(               \
      const uint8_t *src8, int src_stride, int x_offset, int y_offset, \
      const uint8_t *dst8, int dst_stride, uint32_t *sse_ptr);

SSE2_HEIGHT(8)
SSE2_HEIGHT(16)

#undef SSE2_HEIGHT

// The 8-wide SSE2 versions are x86 assembly; use C when that is unavailable.
#if HAVE_X86_ASM
#define HIGHBD_10_SUBPIX_VAR_8XH(H) aom_highbd_10_sub_pixel_variance8x##H##_sse2
#else
#define HIGHBD_10_SUBPIX_VAR_8XH(H) aom_highbd_10_sub_pixel_variance8x##H##_c
#endif

uint32_t aom_highbd_10_sub_pixel_variance8x16_avx2(
    const uint8_t *src, int src_stride, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, uint32_t *sse) {
  return HIGHBD_10_SUBPIX_VAR_8XH(16)(src, src_stride, xoffset, yoffset, dst,
                                      dst_stride, sse);
}

uint32_t aom_highbd_10_sub_pixel_variance8x8_avx2(
    const uint8_t *src, int src_stride, int xoffset, int yoffset,
    const uint8_t *dst, int dst_stride, uint32_t *sse) {
  return HIGHBD_10_SUBPIX_VAR_8XH(8)(src, src_stride, xoffset, yoffset, dst,
                                     dst_stride, sse);
}

#define HIGHBD_SUBPIX_VAR(bd, W, H, rshift)                                   \
  uint32_t aom_highbd_##bd##_sub_pixel_variance##W##x##H##_avx2(              \
      const uint8_t *src, int src_stride, int xoffset, int yoffset,           \
      const uint8_t *dst, int dst_stride, uint32_t *sse) {                    \
    return highbd_sub_pixel_var_avx2(src, src_stride, H, W, xoffset, yoffset, \
                                     dst, dst_stride, bd, rshift, sse);       \
  }

#define HIGHBD_SUBPIX_AVG_VAR(bd, W, H, rshift)                          \
  uint32_t aom_highbd_##bd##_sub_pixel_avg_variance##W##x##H##_avx2(     \
      const uint8_t *src, int src_stride, int xoffset, int yoffset,      \
      const uint8_t *dst, int dst_stride, uint32_t *sse,                 \
      const uint8_t *second_pred) {                                      \
    return highbd_sub_pixel_avg_var_avx2(src, src_stride, H, W, xoffset, \
                                         yoffset, dst, dst_stride,       \
                                         second_pred, bd, rshift, sse);  \
  }

HIGHBD_SUBPIX_VAR(10, 128, 128, 14)
HIGHBD_SUBPIX_VAR(10, 128, 64, 13)
HIGHBD_SUBPIX_VAR(10, 64, 128, 13)
HIGHBD_SUBPIX_VAR(10, 64, 64, 12)
HIGHBD_SUBPIX_VAR(10, 64, 32, 11)
HIGHBD_SUBPIX_VAR(10, 32, 64, 11)
HIGHBD_SUBPIX_VAR(10, 32, 32, 10)
HIGHBD_SUBPIX_VAR(10, 32, 16, 9)
HIGHBD_SUBPIX_VAR(10, 16, 32, 9)
HIGHBD_SUBPIX_VAR(10, 16, 16, 8)
HIGHBD_SUBPIX_VAR(10, 16, 8, 7)

HIGHBD_SUBPIX_AVG_VAR(12, 128, 128, 14)
HIGHBD_SUBPIX_AVG_VAR(12, 128, 64, 13)
HIGHBD_SUBPIX_AVG_VAR(12, 64, 128, 13)

HIGHBD_SUBPIX_AVG_VAR(10, 128, 128, 14)
HIGHBD_SUBPIX_AVG_VAR(10, 128, 64, 13)
HIGHBD_SUBPIX_AVG_VAR(10, 64, 128, 13)
HIGHBD_SUBPIX_AVG_VAR(10, 64, 64, 12)
HIGHBD_SUBPIX_AVG_VAR(10, 64, 32, 11)
HIGHBD_SUBPIX_AVG_VAR(10, 32, 64, 11)
HIGHBD_SUBPIX_AVG_VAR(10, 32, 32, 10)
HIGHBD_SUBPIX_AVG_VAR(10, 32, 16, 9)
HIGHBD_SUBPIX_AVG_VAR(10, 16, 32, 9)
HIGHBD_SUBPIX_AVG_VAR(10, 16, 16, 8)
HIGHBD_SUBPIX_AVG_VAR(10, 16, 8, 7)

HIGHBD_SUBPIX_AVG_VAR(8, 128, 128, 14)
HIGHBD_SUBPIX_AVG_VAR(8, 128, 64, 13)
HIGHBD_SUBPIX_AVG_VAR(8, 64, 128, 13)

#if !CONFIG_REALTIME_ONLY
HIGHBD_SUBPIX_VAR(10, 64, 16, 10)
HIGHBD_SUBPIX_VAR(10, 32, 8, 8)
HIGHBD_SUBPIX_VAR(10, 16, 64, 10)
HIGHBD_SUBPIX_VAR(10, 16, 4, 6)

HIGHBD_SUBPIX_AVG_VAR(10, 64, 16, 10)
HIGHBD_SUBPIX_AVG_VAR(10, 32, 8, 8)
HIGHBD_SUBPIX_AVG_VAR(10, 16, 64, 10)
HIGHBD_SUBPIX_AVG_VAR(10, 16, 4, 6)
#endif  // !CONFIG_REALTIME_ONLY

#undef HIGHBD_SUBPIX_AVG_VAR
#undef HIGHBD_SUBPIX_VAR
#undef HIGHBD_10_SUBPIX_VAR_8XH

static uint64_t mse_4xh_16bit_highbd_avx2(uint16_t *dst, int dstride,
                                          uint16_t *src, int sstride, int h) {
  uint64_t sum = 0;
  __m128i reg0_4x16, reg1_4x16, reg2_4x16, reg3_4x16;
  __m256i src0_8x16, src1_8x16, src_16x16;
  __m256i dst0_8x16, dst1_8x16, dst_16x16;
  __m256i res0_4x64, res1_4x64, res2_4x64, res3_4x64;
  __m256i sub_result;
  const __m256i zeros = _mm256_broadcastsi128_si256(_mm_setzero_si128());
  __m256i square_result = _mm256_broadcastsi128_si256(_mm_setzero_si128());
  for (int i = 0; i < h; i += 4) {
    reg0_4x16 = _mm_loadl_epi64((__m128i const *)(&dst[(i + 0) * dstride]));
    reg1_4x16 = _mm_loadl_epi64((__m128i const *)(&dst[(i + 1) * dstride]));
    reg2_4x16 = _mm_loadl_epi64((__m128i const *)(&dst[(i + 2) * dstride]));
    reg3_4x16 = _mm_loadl_epi64((__m128i const *)(&dst[(i + 3) * dstride]));
    dst0_8x16 =
        _mm256_castsi128_si256(_mm_unpacklo_epi64(reg0_4x16, reg1_4x16));
    dst1_8x16 =
        _mm256_castsi128_si256(_mm_unpacklo_epi64(reg2_4x16, reg3_4x16));
    dst_16x16 = _mm256_permute2x128_si256(dst0_8x16, dst1_8x16, 0x20);

    reg0_4x16 = _mm_loadl_epi64((__m128i const *)(&src[(i + 0) * sstride]));
    reg1_4x16 = _mm_loadl_epi64((__m128i const *)(&src[(i + 1) * sstride]));
    reg2_4x16 = _mm_loadl_epi64((__m128i const *)(&src[(i + 2) * sstride]));
    reg3_4x16 = _mm_loadl_epi64((__m128i const *)(&src[(i + 3) * sstride]));
    src0_8x16 =
        _mm256_castsi128_si256(_mm_unpacklo_epi64(reg0_4x16, reg1_4x16));
    src1_8x16 =
        _mm256_castsi128_si256(_mm_unpacklo_epi64(reg2_4x16, reg3_4x16));
    src_16x16 = _mm256_permute2x128_si256(src0_8x16, src1_8x16, 0x20);

    sub_result = _mm256_abs_epi16(_mm256_sub_epi16(src_16x16, dst_16x16));

    src_16x16 = _mm256_unpacklo_epi16(sub_result, zeros);
    dst_16x16 = _mm256_unpackhi_epi16(sub_result, zeros);

    src_16x16 = _mm256_madd_epi16(src_16x16, src_16x16);
    dst_16x16 = _mm256_madd_epi16(dst_16x16, dst_16x16);

    res0_4x64 = _mm256_unpacklo_epi32(src_16x16, zeros);
    res1_4x64 = _mm256_unpackhi_epi32(src_16x16, zeros);
    res2_4x64 = _mm256_unpacklo_epi32(dst_16x16, zeros);
    res3_4x64 = _mm256_unpackhi_epi32(dst_16x16, zeros);

    square_result = _mm256_add_epi64(
        square_result,
        _mm256_add_epi64(
            _mm256_add_epi64(_mm256_add_epi64(res0_4x64, res1_4x64), res2_4x64),
            res3_4x64));
  }
  const __m128i sum_2x64 =
      _mm_add_epi64(_mm256_castsi256_si128(square_result),
                    _mm256_extracti128_si256(square_result, 1));
  const __m128i sum_1x64 = _mm_add_epi64(sum_2x64, _mm_srli_si128(sum_2x64, 8));
  xx_storel_64(&sum, sum_1x64);
  return sum;
}

static uint64_t mse_8xh_16bit_highbd_avx2(uint16_t *dst, int dstride,
                                          uint16_t *src, int sstride, int h) {
  uint64_t sum = 0;
  __m256i src0_8x16, src1_8x16, src_16x16;
  __m256i dst0_8x16, dst1_8x16, dst_16x16;
  __m256i res0_4x64, res1_4x64, res2_4x64, res3_4x64;
  __m256i sub_result;
  const __m256i zeros = _mm256_broadcastsi128_si256(_mm_setzero_si128());
  __m256i square_result = _mm256_broadcastsi128_si256(_mm_setzero_si128());

  for (int i = 0; i < h; i += 2) {
    dst0_8x16 =
        _mm256_castsi128_si256(_mm_loadu_si128((__m128i *)&dst[i * dstride]));
    dst1_8x16 = _mm256_castsi128_si256(
        _mm_loadu_si128((__m128i *)&dst[(i + 1) * dstride]));
    dst_16x16 = _mm256_permute2x128_si256(dst0_8x16, dst1_8x16, 0x20);

    src0_8x16 =
        _mm256_castsi128_si256(_mm_loadu_si128((__m128i *)&src[i * sstride]));
    src1_8x16 = _mm256_castsi128_si256(
        _mm_loadu_si128((__m128i *)&src[(i + 1) * sstride]));
    src_16x16 = _mm256_permute2x128_si256(src0_8x16, src1_8x16, 0x20);

    sub_result = _mm256_abs_epi16(_mm256_sub_epi16(src_16x16, dst_16x16));

    src_16x16 = _mm256_unpacklo_epi16(sub_result, zeros);
    dst_16x16 = _mm256_unpackhi_epi16(sub_result, zeros);

    src_16x16 = _mm256_madd_epi16(src_16x16, src_16x16);
    dst_16x16 = _mm256_madd_epi16(dst_16x16, dst_16x16);

    res0_4x64 = _mm256_unpacklo_epi32(src_16x16, zeros);
    res1_4x64 = _mm256_unpackhi_epi32(src_16x16, zeros);
    res2_4x64 = _mm256_unpacklo_epi32(dst_16x16, zeros);
    res3_4x64 = _mm256_unpackhi_epi32(dst_16x16, zeros);

    square_result = _mm256_add_epi64(
        square_result,
        _mm256_add_epi64(
            _mm256_add_epi64(_mm256_add_epi64(res0_4x64, res1_4x64), res2_4x64),
            res3_4x64));
  }

  const __m128i sum_2x64 =
      _mm_add_epi64(_mm256_castsi256_si128(square_result),
                    _mm256_extracti128_si256(square_result, 1));
  const __m128i sum_1x64 = _mm_add_epi64(sum_2x64, _mm_srli_si128(sum_2x64, 8));
  xx_storel_64(&sum, sum_1x64);
  return sum;
}

uint64_t aom_mse_wxh_16bit_highbd_avx2(uint16_t *dst, int dstride,
                                       uint16_t *src, int sstride, int w,
                                       int h) {
  assert((w == 8 || w == 4) && (h == 8 || h == 4) &&
         "w=8/4 and h=8/4 must satisfy");
  switch (w) {
    case 4: return mse_4xh_16bit_highbd_avx2(dst, dstride, src, sstride, h);
    case 8: return mse_8xh_16bit_highbd_avx2(dst, dstride, src, sstride, h);
    default: assert(0 && "unsupported width"); return -1;
  }
}
