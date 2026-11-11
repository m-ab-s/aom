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
#include <stdint.h>

#include "aom_dsp/aom_simd.h"
#include "aom_dsp/x86/mem_sse2.h"
#include "aom_dsp/x86/synonyms.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#define SIMD_FUNC(name) name##_avx2
#include "av1/common/cdef_block_simd.h"

/* partial A is a 16-bit vector of the form:
[x8 - - x1 | x16 - - x9] and partial B has the form:
[0  y1 - y7 | 0 y9 - y15].
This function computes (x1^2+y1^2)*C1 + (x2^2+y2^2)*C2 + ...
(x7^2+y2^7)*C7 + (x8^2+0^2)*C8 on each 128-bit lane. Here the C1..C8 constants
are in const1 and const2. */
static inline __m256i fold_mul_and_sum_avx2(__m256i *partiala,
                                            __m256i *partialb,
                                            const __m256i *const1,
                                            const __m256i *const2) {
  // Mask used to shuffle the elements present in 256bit register.
  static const int shuffle_reg_256bit[8] = { 0x0b0a0d0c, 0x07060908, 0x03020504,
                                             0x0f0e0100, 0x0b0a0d0c, 0x07060908,
                                             0x03020504, 0x0f0e0100 };
  __m256i tmp;
  /* Reverse partial B. */
  *partialb = _mm256_shuffle_epi8(
      *partialb, _mm256_loadu_si256((const __m256i *)shuffle_reg_256bit));

  /* Interleave the x and y values of identical indices and pair x8 with 0. */
  tmp = *partiala;
  *partiala = _mm256_unpacklo_epi16(*partiala, *partialb);
  *partialb = _mm256_unpackhi_epi16(tmp, *partialb);

  /* Square and add the corresponding x and y values. */
  *partiala = _mm256_madd_epi16(*partiala, *partiala);
  *partialb = _mm256_madd_epi16(*partialb, *partialb);
  /* Multiply by constant. */
  *partiala = _mm256_mullo_epi32(*partiala, *const1);
  *partialb = _mm256_mullo_epi32(*partialb, *const2);
  /* Sum all results. */
  *partiala = _mm256_add_epi32(*partiala, *partialb);
  return *partiala;
}

static inline __m256i hsum4_avx2(__m256i *x0, __m256i *x1, __m256i *x2,
                                 __m256i *x3) {
  const __m256i t0 = _mm256_unpacklo_epi32(*x0, *x1);
  const __m256i t1 = _mm256_unpacklo_epi32(*x2, *x3);
  const __m256i t2 = _mm256_unpackhi_epi32(*x0, *x1);
  const __m256i t3 = _mm256_unpackhi_epi32(*x2, *x3);

  *x0 = _mm256_unpacklo_epi64(t0, t1);
  *x1 = _mm256_unpackhi_epi64(t0, t1);
  *x2 = _mm256_unpacklo_epi64(t2, t3);
  *x3 = _mm256_unpackhi_epi64(t2, t3);
  return _mm256_add_epi32(_mm256_add_epi32(*x0, *x1),
                          _mm256_add_epi32(*x2, *x3));
}

// Finalizes partial accumulators into 4 packed direction costs per 128-bit
// lane.
static inline __m256i finish_dir_costs_avx2(
    __m256i *partial4a, __m256i *partial4b, __m256i *partial5a,
    __m256i *partial5b, __m256i *partial6, __m256i *partial7a,
    __m256i *partial7b) {
  const __m256i const_reg_1 =
      _mm256_set_epi32(210, 280, 420, 840, 210, 280, 420, 840);
  const __m256i const_reg_2 =
      _mm256_set_epi32(105, 120, 140, 168, 105, 120, 140, 168);
  *partial4a =
      fold_mul_and_sum_avx2(partial4a, partial4b, &const_reg_1, &const_reg_2);
  const __m256i const_reg_3 = _mm256_set_epi32(210, 420, 0, 0, 210, 420, 0, 0);
  const __m256i const_reg_4 =
      _mm256_set_epi32(105, 105, 105, 140, 105, 105, 105, 140);
  *partial7a =
      fold_mul_and_sum_avx2(partial7a, partial7b, &const_reg_3, &const_reg_4);
  *partial5a =
      fold_mul_and_sum_avx2(partial5a, partial5b, &const_reg_3, &const_reg_4);
  *partial6 = _mm256_madd_epi16(*partial6, *partial6);
  *partial6 = _mm256_mullo_epi32(*partial6, _mm256_set1_epi32(105));
  return hsum4_avx2(partial4a, partial5a, partial6, partial7a);
}

static inline __m256i load_dir_line_avx2(const uint16_t *img1,
                                         const uint16_t *img2, int idx,
                                         int stride, int coeff_shift,
                                         __m128i shift_reg, __m256i c128) {
  const ptrdiff_t off = (ptrdiff_t)idx * stride;
  const __m128i s1 = _mm_loadu_si128((const __m128i *)(img1 + off));
  const __m128i s2 = _mm_loadu_si128((const __m128i *)(img2 + off));
  __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(s1), s2, 1);
  if (coeff_shift != 0) {
    v = _mm256_sra_epi16(v, shift_reg);
  }
  return _mm256_sub_epi16(v, c128);
}

static inline void dir_accum_01_avx2(__m256i l0, __m256i l1, __m256i *p4a,
                                     __m256i *p4b, __m256i *p5a, __m256i *p5b,
                                     __m256i *p6, __m256i *p7a, __m256i *p7b) {
  *p4a = _mm256_add_epi16(_mm256_slli_si256(l0, 14), _mm256_slli_si256(l1, 12));
  *p4b = _mm256_add_epi16(_mm256_srli_si256(l0, 2), _mm256_srli_si256(l1, 4));
  const __m256i tmp = _mm256_add_epi16(l0, l1);
  *p5a = _mm256_slli_si256(tmp, 10);
  *p5b = _mm256_srli_si256(tmp, 6);
  *p7a = _mm256_slli_si256(tmp, 4);
  *p7b = _mm256_srli_si256(tmp, 12);
  *p6 = tmp;
}

static inline void dir_accum_23_avx2(__m256i l2, __m256i l3, __m256i *p4a,
                                     __m256i *p4b, __m256i *p5a, __m256i *p5b,
                                     __m256i *p6, __m256i *p7a, __m256i *p7b) {
  *p4a = _mm256_add_epi16(*p4a, _mm256_slli_si256(l2, 10));
  *p4b = _mm256_add_epi16(*p4b, _mm256_srli_si256(l2, 6));
  *p4a = _mm256_add_epi16(*p4a, _mm256_slli_si256(l3, 8));
  *p4b = _mm256_add_epi16(*p4b, _mm256_srli_si256(l3, 8));
  const __m256i tmp = _mm256_add_epi16(l2, l3);
  *p5a = _mm256_add_epi16(*p5a, _mm256_slli_si256(tmp, 8));
  *p5b = _mm256_add_epi16(*p5b, _mm256_srli_si256(tmp, 8));
  *p7a = _mm256_add_epi16(*p7a, _mm256_slli_si256(tmp, 6));
  *p7b = _mm256_add_epi16(*p7b, _mm256_srli_si256(tmp, 10));
  *p6 = _mm256_add_epi16(*p6, tmp);
}

static inline void dir_accum_45_avx2(__m256i l4, __m256i l5, __m256i *p4a,
                                     __m256i *p4b, __m256i *p5a, __m256i *p5b,
                                     __m256i *p6, __m256i *p7a, __m256i *p7b) {
  *p4a = _mm256_add_epi16(*p4a, _mm256_slli_si256(l4, 6));
  *p4b = _mm256_add_epi16(*p4b, _mm256_srli_si256(l4, 10));
  *p4a = _mm256_add_epi16(*p4a, _mm256_slli_si256(l5, 4));
  *p4b = _mm256_add_epi16(*p4b, _mm256_srli_si256(l5, 12));
  const __m256i tmp = _mm256_add_epi16(l4, l5);
  *p5a = _mm256_add_epi16(*p5a, _mm256_slli_si256(tmp, 6));
  *p5b = _mm256_add_epi16(*p5b, _mm256_srli_si256(tmp, 10));
  *p7a = _mm256_add_epi16(*p7a, _mm256_slli_si256(tmp, 8));
  *p7b = _mm256_add_epi16(*p7b, _mm256_srli_si256(tmp, 8));
  *p6 = _mm256_add_epi16(*p6, tmp);
}

static inline void dir_accum_67_avx2(__m256i l6, __m256i l7, __m256i *p4a,
                                     __m256i *p4b, __m256i *p5a, __m256i *p5b,
                                     __m256i *p6, __m256i *p7a, __m256i *p7b) {
  *p4a = _mm256_add_epi16(*p4a, _mm256_slli_si256(l6, 2));
  *p4b = _mm256_add_epi16(*p4b, _mm256_srli_si256(l6, 14));
  *p4a = _mm256_add_epi16(*p4a, l7);
  const __m256i tmp = _mm256_add_epi16(l6, l7);
  *p5a = _mm256_add_epi16(*p5a, _mm256_slli_si256(tmp, 4));
  *p5b = _mm256_add_epi16(*p5b, _mm256_srli_si256(tmp, 12));
  *p7a = _mm256_add_epi16(*p7a, _mm256_slli_si256(tmp, 10));
  *p7b = _mm256_add_epi16(*p7b, _mm256_srli_si256(tmp, 6));
  *p6 = _mm256_add_epi16(*p6, tmp);
}

void cdef_find_dir_dual_avx2(const uint16_t *img1, const uint16_t *img2,
                             int stride, int32_t *var_out_1st,
                             int32_t *var_out_2nd, int coeff_shift,
                             int *out_dir_1st_8x8, int *out_dir_2nd_8x8) {
  const __m256i c128 = _mm256_set1_epi16(128);
  const __m128i sh = _mm_cvtsi32_si128(coeff_shift);
  DECLARE_ALIGNED(32, uint8_t, t0_buf[8 * 32]);
  DECLARE_ALIGNED(32, int32_t, costs[16]);

  /* Pass 1 (mostly vertical): load 8 row pairs once, pre-interleave 16-bit
     transpose stage into t0_buf (reversed 90-degree counter-clockwise order),
     and accumulate dir47 costs sequentially. */
  __m256i p4a, p4b, p5a, p5b, p6, p7a, p7b;
  {
    const __m256i a0 =
        load_dir_line_avx2(img1, img2, 0, stride, coeff_shift, sh, c128);
    const __m256i a1 =
        load_dir_line_avx2(img1, img2, 1, stride, coeff_shift, sh, c128);
    _mm256_store_si256((__m256i *)(t0_buf + 0 * 32),
                       _mm256_unpacklo_epi16(a0, a1));
    _mm256_store_si256((__m256i *)(t0_buf + 2 * 32),
                       _mm256_unpackhi_epi16(a0, a1));
    dir_accum_01_avx2(a0, a1, &p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);

    const __m256i a2 =
        load_dir_line_avx2(img1, img2, 2, stride, coeff_shift, sh, c128);
    const __m256i a3 =
        load_dir_line_avx2(img1, img2, 3, stride, coeff_shift, sh, c128);
    _mm256_store_si256((__m256i *)(t0_buf + 1 * 32),
                       _mm256_unpacklo_epi16(a2, a3));
    _mm256_store_si256((__m256i *)(t0_buf + 3 * 32),
                       _mm256_unpackhi_epi16(a2, a3));
    dir_accum_23_avx2(a2, a3, &p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);

    const __m256i a4 =
        load_dir_line_avx2(img1, img2, 4, stride, coeff_shift, sh, c128);
    const __m256i a5 =
        load_dir_line_avx2(img1, img2, 5, stride, coeff_shift, sh, c128);
    _mm256_store_si256((__m256i *)(t0_buf + 4 * 32),
                       _mm256_unpacklo_epi16(a4, a5));
    _mm256_store_si256((__m256i *)(t0_buf + 6 * 32),
                       _mm256_unpackhi_epi16(a4, a5));
    dir_accum_45_avx2(a4, a5, &p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);

    const __m256i a6 =
        load_dir_line_avx2(img1, img2, 6, stride, coeff_shift, sh, c128);
    const __m256i a7 =
        load_dir_line_avx2(img1, img2, 7, stride, coeff_shift, sh, c128);
    _mm256_store_si256((__m256i *)(t0_buf + 5 * 32),
                       _mm256_unpacklo_epi16(a6, a7));
    _mm256_store_si256((__m256i *)(t0_buf + 7 * 32),
                       _mm256_unpackhi_epi16(a6, a7));
    dir_accum_67_avx2(a6, a7, &p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);
  }
  const __m256i v_dir47 =
      finish_dir_costs_avx2(&p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);
  _mm256_store_si256((__m256i *)(costs + 8), v_dir47);

  /* Pass 2 (mostly horizontal): finish 32-bit/64-bit transpose in two 4-row
     halves into dir03. */
  {
    const __m256i u2 = _mm256_load_si256((const __m256i *)(t0_buf + 2 * 32));
    const __m256i u3 = _mm256_load_si256((const __m256i *)(t0_buf + 3 * 32));
    const __m256i u6 = _mm256_load_si256((const __m256i *)(t0_buf + 6 * 32));
    const __m256i u7 = _mm256_load_si256((const __m256i *)(t0_buf + 7 * 32));
    const __m256i tr1_4 = _mm256_unpacklo_epi32(u2, u3);
    const __m256i tr1_6 = _mm256_unpackhi_epi32(u2, u3);
    const __m256i tr1_5 = _mm256_unpacklo_epi32(u6, u7);
    const __m256i tr1_7 = _mm256_unpackhi_epi32(u6, u7);
    const __m256i r0 = _mm256_unpackhi_epi64(tr1_6, tr1_7);
    const __m256i r1 = _mm256_unpacklo_epi64(tr1_6, tr1_7);
    const __m256i r2 = _mm256_unpackhi_epi64(tr1_4, tr1_5);
    const __m256i r3 = _mm256_unpacklo_epi64(tr1_4, tr1_5);
    dir_accum_01_avx2(r0, r1, &p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);
    dir_accum_23_avx2(r2, r3, &p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);
  }
  {
    const __m256i u0 = _mm256_load_si256((const __m256i *)(t0_buf + 0 * 32));
    const __m256i u1 = _mm256_load_si256((const __m256i *)(t0_buf + 1 * 32));
    const __m256i u4 = _mm256_load_si256((const __m256i *)(t0_buf + 4 * 32));
    const __m256i u5 = _mm256_load_si256((const __m256i *)(t0_buf + 5 * 32));
    const __m256i tr1_0 = _mm256_unpacklo_epi32(u0, u1);
    const __m256i tr1_2 = _mm256_unpackhi_epi32(u0, u1);
    const __m256i tr1_1 = _mm256_unpacklo_epi32(u4, u5);
    const __m256i tr1_3 = _mm256_unpackhi_epi32(u4, u5);
    const __m256i r4 = _mm256_unpackhi_epi64(tr1_2, tr1_3);
    const __m256i r5 = _mm256_unpacklo_epi64(tr1_2, tr1_3);
    const __m256i r6 = _mm256_unpackhi_epi64(tr1_0, tr1_1);
    const __m256i r7 = _mm256_unpacklo_epi64(tr1_0, tr1_1);
    dir_accum_45_avx2(r4, r5, &p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);
    dir_accum_67_avx2(r6, r7, &p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);
  }
  const __m256i dir03 =
      finish_dir_costs_avx2(&p4a, &p4b, &p5a, &p5b, &p6, &p7a, &p7b);
  _mm256_store_si256((__m256i *)costs, dir03);

  __m256i max = _mm256_max_epi32(dir03, v_dir47);
  max =
      _mm256_max_epi32(max, _mm256_shuffle_epi32(max, _MM_SHUFFLE(1, 0, 3, 2)));
  max =
      _mm256_max_epi32(max, _mm256_shuffle_epi32(max, _MM_SHUFFLE(2, 3, 0, 1)));

  const __m256i eq03 = _mm256_cmpeq_epi32(max, dir03);
  const __m256i eq47 = _mm256_cmpeq_epi32(max, v_dir47);
  const __m256i packed16 = _mm256_packs_epi32(eq03, eq47);
  const uint32_t eq_mask =
      (uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(packed16, packed16));

  // Count trailing zeros via get_msb(m ^ (m - 1)) to keep lowest tie-break dir.
  const uint32_t m0 = eq_mask & 0xffU;
  const uint32_t m1 = (eq_mask >> 16) & 0xffU;
  assert(m0 != 0 && m1 != 0);
  const int dir0 = get_msb(m0 ^ (m0 - 1));
  const int dir1 = get_msb(m1 ^ (m1 - 1));

  const int32_t best0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(max));
  const int32_t best1 = _mm_cvtsi128_si32(_mm256_extracti128_si256(max, 1));
  const int32_t *orth_costs0 = (dir0 & 4) ? costs : costs + 8;
  const int32_t *orth_costs1 = (dir1 & 4) ? costs + 4 : costs + 12;

  /* Difference between the optimal variance and the variance along the
     orthogonal direction (>> 10 approximates / 840; sum(x^2) cancels out). */
  *var_out_1st = (best0 - orth_costs0[dir0 & 3]) >> 10;
  *var_out_2nd = (best1 - orth_costs1[dir1 & 3]) >> 10;
  *out_dir_1st_8x8 = dir0;
  *out_dir_2nd_8x8 = dir1;
}

void cdef_copy_rect8_8bit_to_16bit_avx2(uint16_t *dst, int dstride,
                                        const uint8_t *src, int sstride,
                                        int width, int height) {
  assert(height % 2 == 0);
  assert(height > 0);
  assert(width > 0);

  const ptrdiff_t ss = sstride;
  const ptrdiff_t ds = dstride;
  const ptrdiff_t ss2 = 2 * ss;
  const ptrdiff_t ds2 = 2 * ds;
  int j = 0;

  if (width >= 64) {
    do {
      const uint8_t *s = src + j;
      uint16_t *d = dst + j;
      int h = height;
      for (;;) {
        const __m128i r00 = _mm_loadu_si128((const __m128i *)(s + 0));
        const __m128i r01 = _mm_loadu_si128((const __m128i *)(s + 16));
        const __m128i r02 = _mm_loadu_si128((const __m128i *)(s + 32));
        const __m128i r03 = _mm_loadu_si128((const __m128i *)(s + 48));
        const __m128i r10 = _mm_loadu_si128((const __m128i *)(s + ss + 0));
        const __m128i r11 = _mm_loadu_si128((const __m128i *)(s + ss + 16));
        const __m128i r12 = _mm_loadu_si128((const __m128i *)(s + ss + 32));
        const __m128i r13 = _mm_loadu_si128((const __m128i *)(s + ss + 48));
        _mm256_storeu_si256((__m256i *)(d + 0), _mm256_cvtepu8_epi16(r00));
        _mm256_storeu_si256((__m256i *)(d + 16), _mm256_cvtepu8_epi16(r01));
        _mm256_storeu_si256((__m256i *)(d + 32), _mm256_cvtepu8_epi16(r02));
        _mm256_storeu_si256((__m256i *)(d + 48), _mm256_cvtepu8_epi16(r03));
        _mm256_storeu_si256((__m256i *)(d + ds + 0), _mm256_cvtepu8_epi16(r10));
        _mm256_storeu_si256((__m256i *)(d + ds + 16),
                            _mm256_cvtepu8_epi16(r11));
        _mm256_storeu_si256((__m256i *)(d + ds + 32),
                            _mm256_cvtepu8_epi16(r12));
        _mm256_storeu_si256((__m256i *)(d + ds + 48),
                            _mm256_cvtepu8_epi16(r13));
        if ((h -= 2) <= 0) break;
        s += ss2;
        d += ds2;
      }
      j += 64;
    } while (j <= width - 64);
  }

  if (width & 32) {
    const uint8_t *s = src + j;
    uint16_t *d = dst + j;
    int h = height;
    for (;;) {
      const __m128i r00 = _mm_loadu_si128((const __m128i *)(s + 0));
      const __m128i r01 = _mm_loadu_si128((const __m128i *)(s + 16));
      const __m128i r10 = _mm_loadu_si128((const __m128i *)(s + ss + 0));
      const __m128i r11 = _mm_loadu_si128((const __m128i *)(s + ss + 16));
      _mm256_storeu_si256((__m256i *)(d + 0), _mm256_cvtepu8_epi16(r00));
      _mm256_storeu_si256((__m256i *)(d + 16), _mm256_cvtepu8_epi16(r01));
      _mm256_storeu_si256((__m256i *)(d + ds + 0), _mm256_cvtepu8_epi16(r10));
      _mm256_storeu_si256((__m256i *)(d + ds + 16), _mm256_cvtepu8_epi16(r11));
      if ((h -= 2) <= 0) break;
      s += ss2;
      d += ds2;
    }
    j += 32;
  }

  if (width & 16) {
    const uint8_t *s = src + j;
    uint16_t *d = dst + j;
    int h = height;
    for (;;) {
      const __m128i r0 = _mm_loadu_si128((const __m128i *)s);
      const __m128i r1 = _mm_loadu_si128((const __m128i *)(s + ss));
      _mm256_storeu_si256((__m256i *)d, _mm256_cvtepu8_epi16(r0));
      _mm256_storeu_si256((__m256i *)(d + ds), _mm256_cvtepu8_epi16(r1));
      if ((h -= 2) <= 0) break;
      s += ss2;
      d += ds2;
    }
    j += 16;
  }

  if (width & 8) {
    const uint8_t *s = src + j;
    uint16_t *d = dst + j;
    int h = height;
    for (;;) {
      const __m128i r0 = _mm_loadl_epi64((const __m128i *)s);
      const __m128i r1 = _mm_loadl_epi64((const __m128i *)(s + ss));
      _mm_storeu_si128((__m128i *)d, _mm_cvtepu8_epi16(r0));
      _mm_storeu_si128((__m128i *)(d + ds), _mm_cvtepu8_epi16(r1));
      if ((h -= 2) <= 0) break;
      s += ss2;
      d += ds2;
    }
    j += 8;
  }

  if (width & 4) {
    const uint8_t *s = src + j;
    uint16_t *d = dst + j;
    int h = height;
    for (;;) {
      _mm_storel_epi64((__m128i *)d, _mm_cvtepu8_epi16(xx_loadl_32(s)));
      _mm_storel_epi64((__m128i *)(d + ds),
                       _mm_cvtepu8_epi16(xx_loadl_32(s + ss)));
      if ((h -= 2) <= 0) break;
      s += ss2;
      d += ds2;
    }
    j += 4;
  }

  if (width & 2) {
    const uint8_t *s = src + j;
    uint16_t *d = dst + j;
    int h = height;
    for (;;) {
      const int32_t v0 = (int32_t)(uint16_t)loadu_int16(s);
      const int32_t v1 = (int32_t)(uint16_t)loadu_int16(s + ss);
      xx_storel_32(d, _mm_cvtepu8_epi16(_mm_cvtsi32_si128(v0)));
      xx_storel_32(d + ds, _mm_cvtepu8_epi16(_mm_cvtsi32_si128(v1)));
      if ((h -= 2) <= 0) break;
      s += ss2;
      d += ds2;
    }
    j += 2;
  }

  if (width & 1) {
    const uint8_t *s = src + j;
    uint16_t *d = dst + j;
    int h = height;
    for (;;) {
      d[0] = s[0];
      d[ds] = s[ss];
      if ((h -= 2) <= 0) break;
      s += ss2;
      d += ds2;
    }
  }
}
