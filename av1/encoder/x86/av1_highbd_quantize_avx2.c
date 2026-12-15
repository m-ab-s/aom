/*
 * Copyright (c) 2017, Alliance for Open Media. All rights reserved.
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
#include <stdint.h>

#include "config/av1_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_dsp/aom_dsp_common.h"

static inline void init_one_qp(const __m128i *p, __m256i *qp) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i dc = _mm_unpacklo_epi16(*p, zero);
  const __m128i ac = _mm_unpackhi_epi16(*p, zero);
  *qp = _mm256_insertf128_si256(_mm256_castsi128_si256(dc), ac, 1);
}

static inline void update_qp(__m256i *qp) {
  qp[0] = _mm256_permute2x128_si256(qp[0], qp[0], 0x11);
  qp[1] = _mm256_permute2x128_si256(qp[1], qp[1], 0x11);
  qp[2] = _mm256_permute2x128_si256(qp[2], qp[2], 0x11);
  qp[3] = _mm256_permute2x128_si256(qp[3], qp[3], 0x11);
}

static AOM_FORCE_INLINE void init_qp(const int16_t *round_ptr,
                                     const int16_t *quant_ptr,
                                     const int16_t *dequant_ptr, int log_scale,
                                     __m256i *qp) {
  __m128i round = _mm_loadu_si128((const __m128i *)round_ptr);
  if (log_scale) {
    const __m128i round_scale = _mm_set1_epi16(1 << (15 - log_scale));
    round = _mm_mulhrs_epi16(round, round_scale);
  }
  const __m128i quant = _mm_loadu_si128((const __m128i *)quant_ptr);
  const __m128i dequant = _mm_loadu_si128((const __m128i *)dequant_ptr);

  init_one_qp(&round, &qp[0]);
  init_one_qp(&quant, &qp[1]);
  init_one_qp(&dequant, &qp[2]);
  qp[3] = _mm256_srai_epi32(_mm256_sub_epi32(qp[2], _mm256_set1_epi32(1)),
                            1 + log_scale);
}

static AOM_FORCE_INLINE __m256i
quantize_8_core(const __m256i *qp, __m256i qp1_hi, __m256i coeff,
                __m256i abs_coeff, const __m256i *nz_mask, int log_scale,
                tran_low_t *qcoeff, tran_low_t *dqcoeff) {
  __m256i q = _mm256_add_epi32(abs_coeff, qp[0]);

  __m256i q_lo = _mm256_mul_epi32(q, qp[1]);
  __m256i q_hi = _mm256_srli_epi64(q, 32);
  q_hi = _mm256_mul_epi32(q_hi, qp1_hi);
  q_lo = _mm256_srli_epi64(q_lo, 16 - log_scale);
  q_hi = _mm256_slli_epi64(q_hi, 16 + log_scale);
  q = _mm256_blend_epi32(q_lo, q_hi, 0xAA);
  q = _mm256_and_si256(q, *nz_mask);

  __m256i dq = _mm256_mullo_epi32(q, qp[2]);
  if (log_scale) {
    dq = _mm256_srai_epi32(dq, log_scale);
  }
  const __m256i q_nz = _mm256_cmpgt_epi32(q, _mm256_setzero_si256());
  q = _mm256_sign_epi32(q, coeff);
  dq = _mm256_sign_epi32(dq, coeff);

  _mm256_storeu_si256((__m256i *)qcoeff, q);
  _mm256_storeu_si256((__m256i *)dqcoeff, dq);
  return q_nz;
}

static AOM_FORCE_INLINE void quantize_first_16(
    __m256i *qp, const tran_low_t *coeff_ptr, const int16_t *iscan_ptr,
    int log_scale, tran_low_t *qcoeff, tran_low_t *dqcoeff, __m256i *eob) {
  const __m256i qp1_hi = _mm256_srli_epi64(qp[1], 32);
  const __m256i c0 = _mm256_loadu_si256((const __m256i *)coeff_ptr);
  const __m256i c1 = _mm256_loadu_si256((const __m256i *)(coeff_ptr + 8));
  const __m256i abs0 = _mm256_abs_epi32(c0);
  const __m256i abs1 = _mm256_abs_epi32(c1);
  const __m256i nz_mask0 = _mm256_cmpgt_epi32(abs0, qp[3]);

  __m256i qp_dc = qp[0];
  __m256i qp1_dc = qp[1];
  __m256i qp2_dc = qp[2];
  // Advance qp to AC lanes for elements 8..15 and subsequent 16-coeff chunks.
  update_qp(qp);
  const __m256i nz_mask1 = _mm256_cmpgt_epi32(abs1, qp[3]);
  const __m256i nz_any = _mm256_or_si256(nz_mask0, nz_mask1);

  if (_mm256_testz_si256(nz_any, nz_any)) {
    const __m256i zero = _mm256_setzero_si256();
    _mm256_storeu_si256((__m256i *)qcoeff, zero);
    _mm256_storeu_si256((__m256i *)(qcoeff + 8), zero);
    _mm256_storeu_si256((__m256i *)dqcoeff, zero);
    _mm256_storeu_si256((__m256i *)(dqcoeff + 8), zero);
    return;
  }

  const __m256i qp_dc_arr[3] = { qp_dc, qp1_dc, qp2_dc };
  const __m256i q_nz0 = quantize_8_core(qp_dc_arr, qp1_hi, c0, abs0, &nz_mask0,
                                        log_scale, qcoeff, dqcoeff);
  // Every AC lane in qp[1] holds the same quant multiplier, matching hi32(qp1).
  const __m256i q_nz1 = quantize_8_core(qp, qp[1], c1, abs1, &nz_mask1,
                                        log_scale, qcoeff + 8, dqcoeff + 8);
  const __m256i nz16 = _mm256_packs_epi32(q_nz0, q_nz1);
  const __m256i isc = _mm256_loadu_si256((const __m256i *)iscan_ptr);
  const __m256i isc_perm = _mm256_permute4x64_epi64(isc, 0xD8);
  const __m256i cur = _mm256_and_si256(_mm256_sub_epi16(isc_perm, nz16), nz16);
  *eob = _mm256_max_epi16(*eob, cur);
}

static AOM_FORCE_INLINE void quantize_16(const __m256i *qp,
                                         const tran_low_t *coeff_ptr,
                                         const int16_t *iscan_ptr,
                                         int log_scale, tran_low_t *qcoeff,
                                         tran_low_t *dqcoeff, __m256i *eob) {
  const __m256i c0 = _mm256_loadu_si256((const __m256i *)coeff_ptr);
  const __m256i c1 = _mm256_loadu_si256((const __m256i *)(coeff_ptr + 8));
  const __m256i abs0 = _mm256_abs_epi32(c0);
  const __m256i abs1 = _mm256_abs_epi32(c1);
  const __m256i nz_mask0 = _mm256_cmpgt_epi32(abs0, qp[3]);
  const __m256i nz_mask1 = _mm256_cmpgt_epi32(abs1, qp[3]);
  const __m256i nz_any = _mm256_or_si256(nz_mask0, nz_mask1);

  if (_mm256_testz_si256(nz_any, nz_any)) {
    const __m256i zero = _mm256_setzero_si256();
    _mm256_storeu_si256((__m256i *)qcoeff, zero);
    _mm256_storeu_si256((__m256i *)(qcoeff + 8), zero);
    _mm256_storeu_si256((__m256i *)dqcoeff, zero);
    _mm256_storeu_si256((__m256i *)(dqcoeff + 8), zero);
    return;
  }

  const __m256i q_nz0 = quantize_8_core(qp, qp[1], c0, abs0, &nz_mask0,
                                        log_scale, qcoeff, dqcoeff);
  const __m256i q_nz1 = quantize_8_core(qp, qp[1], c1, abs1, &nz_mask1,
                                        log_scale, qcoeff + 8, dqcoeff + 8);
  const __m256i nz16 = _mm256_packs_epi32(q_nz0, q_nz1);
  const __m256i isc = _mm256_loadu_si256((const __m256i *)iscan_ptr);
  const __m256i isc_perm = _mm256_permute4x64_epi64(isc, 0xD8);
  const __m256i cur = _mm256_and_si256(_mm256_sub_epi16(isc_perm, nz16), nz16);
  *eob = _mm256_max_epi16(*eob, cur);
}

static AOM_FORCE_INLINE void highbd_quantize_fp_avx2_impl(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *round_ptr,
    const int16_t *quant_ptr, tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
    const int16_t *dequant_ptr, uint16_t *eob_ptr, const int16_t *iscan,
    int log_scale) {
  __m256i qp[4];
  init_qp(round_ptr, quant_ptr, dequant_ptr, log_scale, qp);

  __m256i eob = _mm256_setzero_si256();
  quantize_first_16(qp, coeff_ptr, iscan, log_scale, qcoeff_ptr, dqcoeff_ptr,
                    &eob);

  coeff_ptr += 16;
  qcoeff_ptr += 16;
  dqcoeff_ptr += 16;
  iscan += 16;
  n_coeffs -= 16;

  while (n_coeffs != 0) {
    quantize_16(qp, coeff_ptr, iscan, log_scale, qcoeff_ptr, dqcoeff_ptr, &eob);

    coeff_ptr += 16;
    qcoeff_ptr += 16;
    dqcoeff_ptr += 16;
    iscan += 16;
    n_coeffs -= 16;
  }

  const __m128i eob_lo = _mm256_castsi256_si128(eob);
  const __m128i eob_hi = _mm256_extracti128_si256(eob, 1);
  __m128i eob_s = _mm_max_epi16(eob_lo, eob_hi);
  eob_s = _mm_subs_epu16(_mm_set1_epi16(INT16_MAX), eob_s);
  eob_s = _mm_minpos_epu16(eob_s);
  *eob_ptr = INT16_MAX - _mm_extract_epi16(eob_s, 0);
}

void av1_highbd_quantize_fp_avx2(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan, int log_scale) {
  (void)scan;
  (void)zbin_ptr;
  (void)quant_shift_ptr;
  assert(n_coeffs >= 16 && (n_coeffs & 15) == 0);
  assert(log_scale >= 0 && log_scale <= 2);
  assert(quant_ptr[4] == quant_ptr[5] && quant_ptr[6] == quant_ptr[7]);

  switch (log_scale) {
    case 0:
      highbd_quantize_fp_avx2_impl(coeff_ptr, n_coeffs, round_ptr, quant_ptr,
                                   qcoeff_ptr, dqcoeff_ptr, dequant_ptr,
                                   eob_ptr, iscan, 0);
      break;
    case 1:
      highbd_quantize_fp_avx2_impl(coeff_ptr, n_coeffs, round_ptr, quant_ptr,
                                   qcoeff_ptr, dqcoeff_ptr, dequant_ptr,
                                   eob_ptr, iscan, 1);
      break;
    default:
      assert(log_scale == 2);
      highbd_quantize_fp_avx2_impl(coeff_ptr, n_coeffs, round_ptr, quant_ptr,
                                   qcoeff_ptr, dqcoeff_ptr, dequant_ptr,
                                   eob_ptr, iscan, 2);
      break;
  }
}
