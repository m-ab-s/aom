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
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/x86/synonyms.h"

static AOM_FORCE_INLINE __m128i min_epi32_sse2(__m128i a, __m128i b) {
  const __m128i gt = _mm_cmpgt_epi32(a, b);
  return _mm_or_si128(_mm_and_si128(gt, b), _mm_andnot_si128(gt, a));
}

static AOM_FORCE_INLINE __m128i max_epi32_sse2(__m128i a, __m128i b) {
  const __m128i gt = _mm_cmpgt_epi32(b, a);
  return _mm_or_si128(_mm_and_si128(gt, b), _mm_andnot_si128(gt, a));
}

void av1_sub_block_4x4_var_lbd_sse2(const uint8_t *src, int src_stride, int bw,
                                    int bh, int *vars, int var_stride,
                                    int *min_var, int *max_var) {
  assert(bw > 0 && bh > 0 && (bw & 3) == 0 && (bh & 3) == 0);
  assert(var_stride >= (bw >> 2));

  const __m128i zero = _mm_setzero_si128();
  __m128i vmin = _mm_set1_epi32(INT_MAX);
  __m128i vmax = zero;
  int tail_min = INT_MAX;
  int tail_max = 0;
  const ptrdiff_t sstride = (ptrdiff_t)src_stride;

  int h = bh;
  do {
    int j = 0;
    for (; j + 8 <= bw; j += 8) {
      const uint8_t *const p = src + j;
      const __m128i q0 = xx_loadl_64(p + 0 * sstride);
      const __m128i q1 = xx_loadl_64(p + 1 * sstride);
      const __m128i q2 = xx_loadl_64(p + 2 * sstride);
      const __m128i q3 = xx_loadl_64(p + 3 * sstride);

      // Lane 0 (bytes 0..7): left 4x4 rows 0..1 / 2..3.
      // Lane 1 (bytes 8..15): right 4x4 rows 0..1 / 2..3.
      const __m128i r01 = _mm_unpacklo_epi32(q0, q1);
      const __m128i r23 = _mm_unpacklo_epi32(q2, q3);

      // Sum of 16 unsigned bytes for each 4x4 block in epi32 lanes 0 and 2.
      const __m128i vsum =
          _mm_add_epi32(_mm_sad_epu8(r01, zero), _mm_sad_epu8(r23, zero));

      const __m128i lo01 = _mm_unpacklo_epi8(r01, zero);
      const __m128i lo23 = _mm_unpacklo_epi8(r23, zero);
      const __m128i hi01 = _mm_unpackhi_epi8(r01, zero);
      const __m128i hi23 = _mm_unpackhi_epi8(r23, zero);

      const __m128i sse_l =
          _mm_add_epi32(_mm_madd_epi16(lo01, lo01), _mm_madd_epi16(lo23, lo23));
      const __m128i sse_r =
          _mm_add_epi32(_mm_madd_epi16(hi01, hi01), _mm_madd_epi16(hi23, hi23));

      // Horizontally reduce each 4-lane SSE vector into epi32 lanes 0 and 2.
      const __m128i s_sum = _mm_add_epi32(_mm_unpacklo_epi64(sse_l, sse_r),
                                          _mm_unpackhi_epi64(sse_l, sse_r));
      const __m128i vsse = _mm_add_epi32(s_sum, _mm_srli_epi64(s_sum, 32));
      const __m128i vsq = _mm_srli_epi64(_mm_mul_epu32(vsum, vsum), 4);
      const __m128i vvar = _mm_sub_epi32(vsse, vsq);
      // Pack epi32 lanes 0 and 2 into [0, 1] for _mm_storel_epi64() and the
      // final 2-lane reduction (lanes [2, 3] duplicate [0, 1] and are unread).
      const __m128i v = _mm_shuffle_epi32(vvar, _MM_SHUFFLE(2, 0, 2, 0));

      _mm_storel_epi64((__m128i *)&vars[j >> 2], v);
      vmin = min_epi32_sse2(vmin, v);
      vmax = max_epi32_sse2(vmax, v);
    }
    if (j < bw) {
      const uint8_t *const p = src + j;
      const __m128i r01 = _mm_unpacklo_epi32(xx_loadl_32(p + 0 * sstride),
                                             xx_loadl_32(p + 1 * sstride));
      const __m128i r23 = _mm_unpacklo_epi32(xx_loadl_32(p + 2 * sstride),
                                             xx_loadl_32(p + 3 * sstride));
      const __m128i r0123 = _mm_unpacklo_epi64(r01, r23);
      const __m128i vsum = _mm_sad_epu8(r0123, zero);
      const __m128i vsum2 = _mm_add_epi32(vsum, _mm_srli_si128(vsum, 8));
      const uint32_t sum = (uint32_t)_mm_cvtsi128_si32(vsum2);
      const __m128i b01 = _mm_unpacklo_epi8(r0123, zero);
      const __m128i b23 = _mm_unpackhi_epi8(r0123, zero);
      const __m128i vsse =
          _mm_add_epi32(_mm_madd_epi16(b01, b01), _mm_madd_epi16(b23, b23));
      const __m128i vsse2 = _mm_add_epi32(vsse, _mm_srli_si128(vsse, 8));
      const __m128i vsse1 = _mm_add_epi32(vsse2, _mm_srli_si128(vsse2, 4));
      const uint32_t sse = (uint32_t)_mm_cvtsi128_si32(vsse1);
      const int var = (int)(sse - ((sum * sum) >> 4));
      vars[j >> 2] = var;
      tail_min = AOMMIN(tail_min, var);
      tail_max = AOMMAX(tail_max, var);
    }
    h -= 4;
    if (h == 0) break;
    src += 4 * sstride;
    vars += var_stride;
  } while (1);

  vmin = min_epi32_sse2(vmin, _mm_srli_si128(vmin, 4));
  vmax = max_epi32_sse2(vmax, _mm_srli_si128(vmax, 4));
  *min_var = AOMMIN(_mm_cvtsi128_si32(vmin), tail_min);
  *max_var = AOMMAX(_mm_cvtsi128_si32(vmax), tail_max);
}
