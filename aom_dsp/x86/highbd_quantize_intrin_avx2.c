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
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "config/aom_dsp_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_dsp/aom_dsp_common.h"

enum {
  kQpThr = 0,
  kQpRound = 1,
  kQpQuant = 2,
  kQpDequant = 3,
  kQpShift = 4,
  kQpCount = 5,
};

enum {
  kLogScaleMask = 3u,
  kStartsAtDcFlag = 4u,
  kFlagsMask = 7u,
};

typedef struct {
  __m128i shift_lo;
  __m128i shift_hi;
  __m128i shift_dq;
} QuantLogScaleShifts;

static inline void write_zero(tran_low_t *qcoeff, tran_low_t *dqcoeff) {
  const __m256i zero = _mm256_setzero_si256();
  _mm256_storeu_si256((__m256i *)qcoeff, zero);
  _mm256_storeu_si256((__m256i *)(qcoeff + 8), zero);
  _mm256_storeu_si256((__m256i *)dqcoeff, zero);
  _mm256_storeu_si256((__m256i *)(dqcoeff + 8), zero);
}

static inline void write_zero_8(tran_low_t *qcoeff, tran_low_t *dqcoeff) {
  const __m256i zero = _mm256_setzero_si256();
  _mm256_storeu_si256((__m256i *)qcoeff, zero);
  _mm256_storeu_si256((__m256i *)dqcoeff, zero);
}

static inline __m128i load_dc_ac_16(const int16_t *ptr) {
  int32_t dc_ac;
  memcpy(&dc_ac, ptr, sizeof(dc_ac));
  __m128i v = _mm_cvtsi32_si128(dc_ac);
  v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(1, 1, 1, 0));
  return _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 1, 1, 0));
}

static inline void init_one_qp_16(const __m128i *p, __m256i *qp) {
  const __m128i ac = _mm_unpackhi_epi64(*p, *p);
  *qp = _mm256_inserti128_si256(_mm256_castsi128_si256(*p), ac, 1);
}

static inline void update_qp(__m256i *qp) {
  for (int i = 0; i < kQpCount; ++i) {
    qp[i] = _mm256_unpackhi_epi64(qp[i], qp[i]);
  }
}

static AOM_FORCE_INLINE void init_qp_16(
    const int16_t *zbin_ptr, const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *dequant_ptr, const int16_t *quant_shift_ptr, __m256i *qp) {
  const __m128i zbin = load_dc_ac_16(zbin_ptr);
  const __m128i round = load_dc_ac_16(round_ptr);
  const __m128i quant = load_dc_ac_16(quant_ptr);
  const __m128i dequant = load_dc_ac_16(dequant_ptr);
  const __m128i quant_shift = load_dc_ac_16(quant_shift_ptr);
  const __m128i thr = _mm_sub_epi16(zbin, _mm_set1_epi16(1));

  init_one_qp_16(&thr, &qp[kQpThr]);
  init_one_qp_16(&round, &qp[kQpRound]);
  init_one_qp_16(&quant, &qp[kQpQuant]);
  init_one_qp_16(&dequant, &qp[kQpDequant]);
  init_one_qp_16(&quant_shift, &qp[kQpShift]);
}

static AOM_FORCE_INLINE void update_eob_8(const int16_t *iscan_ptr,
                                          __m256i nz_mask, __m128i *eob) {
  const __m256i nz16 = _mm256_packs_epi32(nz_mask, nz_mask);
  const __m256i nz_perm =
      _mm256_permute4x64_epi64(nz16, _MM_SHUFFLE(3, 1, 2, 0));
  const __m128i nz_lo = _mm256_castsi256_si128(nz_perm);
  const __m128i isc = _mm_loadu_si128((const __m128i *)iscan_ptr);
  const __m128i cur = _mm_and_si128(_mm_sub_epi16(isc, nz_lo), nz_lo);
  *eob = _mm_max_epi16(*eob, cur);
}

// |nz16| is in the in-lane _mm256_packs_epi32 order [0..3, 8..11
// | 4..7, 12..15] matching store_coefficients_16_to_32; permute |isc| with (3,
// 1, 2, 0) to align scan indices without cross-lane permuting the data path.
static AOM_FORCE_INLINE void update_eob_16(const int16_t *iscan_ptr,
                                           __m256i nz16, __m256i *eob) {
  const __m256i isc = _mm256_loadu_si256((const __m256i *)iscan_ptr);
  const __m256i isc_perm =
      _mm256_permute4x64_epi64(isc, _MM_SHUFFLE(3, 1, 2, 0));
  const __m256i cur = _mm256_and_si256(_mm256_sub_epi16(isc_perm, nz16), nz16);
  *eob = _mm256_max_epi16(*eob, cur);
}

static inline uint16_t quant_gather_eob_128(__m128i eob_s) {
  eob_s = _mm_subs_epu16(_mm_set1_epi16(INT16_MAX), eob_s);
  eob_s = _mm_minpos_epu16(eob_s);
  return (uint16_t)(INT16_MAX - _mm_extract_epi16(eob_s, 0));
}

static inline uint16_t quant_gather_eob(__m256i eob) {
  const __m128i eob_lo = _mm256_castsi256_si128(eob);
  const __m128i eob_hi = _mm256_extracti128_si256(eob, 1);
  return quant_gather_eob_128(_mm_max_epi16(eob_lo, eob_hi));
}

static AOM_FORCE_INLINE __m256i quantize_8_32_core(
    const __m256i *qp, const __m256i *quant_odd, const __m256i *shift_odd,
    const QuantLogScaleShifts *shifts, __m256i coeff, __m256i abs_coeff,
    const __m256i *zbin_mask, tran_low_t *qcoeff, tran_low_t *dqcoeff) {
  const __m256i tmp_rnd =
      _mm256_and_si256(_mm256_add_epi32(abs_coeff, qp[kQpRound]), *zbin_mask);

  __m256i tmp_lo = _mm256_mul_epi32(tmp_rnd, qp[kQpQuant]);
  __m256i tmp_hi = _mm256_srli_epi64(tmp_rnd, 32);
  tmp_hi = _mm256_mul_epi32(tmp_hi, *quant_odd);
  tmp_lo = _mm256_srli_epi64(tmp_lo, 16);
  tmp_hi = _mm256_slli_epi64(tmp_hi, 16);
  const __m256i tmp = _mm256_blend_epi32(tmp_lo, tmp_hi, 0xAA);  // odd dwords
  const __m256i tmp2 = _mm256_add_epi32(tmp, tmp_rnd);

  __m256i q_lo = _mm256_mul_epi32(tmp2, qp[kQpShift]);
  __m256i q_hi = _mm256_srli_epi64(tmp2, 32);
  q_hi = _mm256_mul_epi32(q_hi, *shift_odd);
  q_lo = _mm256_srl_epi64(q_lo, shifts->shift_lo);
  q_hi = _mm256_sll_epi64(q_hi, shifts->shift_hi);
  const __m256i abs_q = _mm256_blend_epi32(q_lo, q_hi, 0xAA);  // odd dwords

  const __m256i abs_dq = _mm256_sra_epi32(
      _mm256_mullo_epi32(abs_q, qp[kQpDequant]), shifts->shift_dq);
  const __m256i nz_mask = _mm256_xor_si256(
      _mm256_cmpeq_epi32(abs_q, _mm256_setzero_si256()), _mm256_set1_epi32(-1));
  const __m256i q = _mm256_sign_epi32(abs_q, coeff);
  const __m256i dq = _mm256_sign_epi32(abs_dq, coeff);

  _mm256_storeu_si256((__m256i *)qcoeff, q);
  _mm256_storeu_si256((__m256i *)dqcoeff, dq);
  return nz_mask;
}

static AOM_FORCE_INLINE void quantize_8_32(
    const __m256i *qp, const __m256i *quant_odd, const __m256i *shift_odd,
    const QuantLogScaleShifts *shifts, const tran_low_t *coeff_ptr,
    const int16_t *iscan_ptr, tran_low_t *qcoeff, tran_low_t *dqcoeff,
    __m128i *eob) {
  const __m256i coeff = _mm256_loadu_si256((const __m256i *)coeff_ptr);
  const __m256i abs_coeff = _mm256_abs_epi32(coeff);
  const __m256i zbin_mask = _mm256_cmpgt_epi32(abs_coeff, qp[kQpThr]);

  if (_mm256_testz_si256(zbin_mask, zbin_mask)) {
    write_zero_8(qcoeff, dqcoeff);
    return;
  }

  const __m256i nz_mask =
      quantize_8_32_core(qp, quant_odd, shift_odd, shifts, coeff, abs_coeff,
                         &zbin_mask, qcoeff, dqcoeff);
  update_eob_8(iscan_ptr, nz_mask, eob);
}

// Keep out of line to share the 32-bit quantizer across log_scale 0/1/2 and
// avoid bloating the 16-bit fast path. Low 3 bits of |n_coeffs_flags| pack
// (starts_at_dc ? kStartsAtDcFlag : 0) | log_scale (valid since n_coeffs is a
// multiple of 16). When !starts_at_dc, *eob_ptr carries the incoming EOB from
// prior 16-bit chunks.
static AOM_NOINLINE void highbd_quantize_b_32(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs_flags,
    const int16_t *zbin_ptr, const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *iscan) {
  const int log_scale = (int)((uintptr_t)n_coeffs_flags & kLogScaleMask);
  const bool starts_at_dc = ((uintptr_t)n_coeffs_flags & kStartsAtDcFlag) != 0;
  intptr_t n_coeffs =
      (intptr_t)((uintptr_t)n_coeffs_flags & ~(uintptr_t)kFlagsMask);
  assert(log_scale >= 0 && log_scale <= 2);
  assert(n_coeffs >= 16 && (n_coeffs & 15) == 0);

  __m128i eob =
      starts_at_dc ? _mm_setzero_si128() : _mm_cvtsi32_si128((int)*eob_ptr);
  const QuantLogScaleShifts shifts = {
    _mm_cvtsi32_si128(16 - log_scale),
    _mm_cvtsi32_si128(16 + log_scale),
    _mm_cvtsi32_si128(log_scale),
  };

  __m128i zbin16 = load_dc_ac_16(zbin_ptr);
  __m128i round16 = load_dc_ac_16(round_ptr);
  if (log_scale > 0) {
    const __m128i scale = _mm_set1_epi16((int16_t)(1 << (15 - log_scale)));
    zbin16 = _mm_mulhrs_epi16(zbin16, scale);
    round16 = _mm_mulhrs_epi16(round16, scale);
  }

  __m256i qp[kQpCount];
  if (starts_at_dc) {
    qp[kQpThr] =
        _mm256_sub_epi32(_mm256_cvtepi16_epi32(zbin16), _mm256_set1_epi32(1));
    qp[kQpRound] = _mm256_cvtepi16_epi32(round16);
    qp[kQpQuant] = _mm256_cvtepi16_epi32(load_dc_ac_16(quant_ptr));
    qp[kQpDequant] = _mm256_cvtepi16_epi32(load_dc_ac_16(dequant_ptr));
    qp[kQpShift] = _mm256_cvtepi16_epi32(load_dc_ac_16(quant_shift_ptr));
    const __m256i quant_dc_odd =
        _mm256_shuffle_epi32(qp[kQpQuant], _MM_SHUFFLE(3, 3, 1, 1));
    const __m256i shift_dc_odd =
        _mm256_shuffle_epi32(qp[kQpShift], _MM_SHUFFLE(3, 3, 1, 1));
    quantize_8_32(qp, &quant_dc_odd, &shift_dc_odd, &shifts, coeff_ptr, iscan,
                  qcoeff_ptr, dqcoeff_ptr, &eob);
    coeff_ptr += 8;
    qcoeff_ptr += 8;
    dqcoeff_ptr += 8;
    iscan += 8;
    n_coeffs -= 8;
  }

  qp[kQpThr] = _mm256_sub_epi32(
      _mm256_cvtepi16_epi32(_mm_unpackhi_epi64(zbin16, zbin16)),
      _mm256_set1_epi32(1));
  qp[kQpRound] = _mm256_cvtepi16_epi32(_mm_unpackhi_epi64(round16, round16));
  qp[kQpQuant] = _mm256_set1_epi32(quant_ptr[1]);
  qp[kQpDequant] = _mm256_set1_epi32(dequant_ptr[1]);
  qp[kQpShift] = _mm256_set1_epi32(quant_shift_ptr[1]);

  while (n_coeffs != 0) {
    // Since n_coeffs > 0 and (n_coeffs & 7) == 0, (n_coeffs & 8) == 0
    // guarantees n_coeffs >= 16 for safe 16-coefficient loads and zero stores.
    if ((n_coeffs & 8) == 0) {
      const __m256i coeff0 = _mm256_loadu_si256((const __m256i *)coeff_ptr);
      const __m256i coeff1 =
          _mm256_loadu_si256((const __m256i *)(coeff_ptr + 8));
      const __m256i abs_coeff0 = _mm256_abs_epi32(coeff0);
      const __m256i abs_coeff1 = _mm256_abs_epi32(coeff1);
      const __m256i any =
          _mm256_or_si256(_mm256_cmpgt_epi32(abs_coeff0, qp[kQpThr]),
                          _mm256_cmpgt_epi32(abs_coeff1, qp[kQpThr]));
      if (_mm256_testz_si256(any, any)) {
        write_zero(qcoeff_ptr, dqcoeff_ptr);
        coeff_ptr += 16;
        qcoeff_ptr += 16;
        dqcoeff_ptr += 16;
        iscan += 16;
        n_coeffs -= 16;
        continue;
      }
    }
    quantize_8_32(qp, &qp[kQpQuant], &qp[kQpShift], &shifts, coeff_ptr, iscan,
                  qcoeff_ptr, dqcoeff_ptr, &eob);
    coeff_ptr += 8;
    qcoeff_ptr += 8;
    dqcoeff_ptr += 8;
    iscan += 8;
    n_coeffs -= 8;
  }

  *eob_ptr = quant_gather_eob_128(eob);
}

static AOM_FORCE_INLINE void store_coefficients_16_to_32(__m256i vals,
                                                         tran_low_t *dst) {
  const __m256i sign = _mm256_srai_epi16(vals, 15);
  const __m256i lo = _mm256_unpacklo_epi16(vals, sign);
  const __m256i hi = _mm256_unpackhi_epi16(vals, sign);
  _mm256_storeu_si256((__m256i *)dst, lo);
  _mm256_storeu_si256((__m256i *)(dst + 8), hi);
}

static AOM_FORCE_INLINE void quantize_b_chunk_16(
    const __m256i *qp16, __m256i coeff16, __m256i abs16, __m256i mask16,
    const int16_t *iscan_ptr, tran_low_t *qcoeff, tran_low_t *dqcoeff,
    __m256i *eob) {
  const __m256i tmp1 = _mm256_add_epi16(abs16, qp16[kQpRound]);
  const __m256i tmp = _mm256_mulhi_epi16(tmp1, qp16[kQpQuant]);
  const __m256i tmp2 = _mm256_add_epi16(tmp, tmp1);
  const __m256i abs_q =
      _mm256_and_si256(_mm256_mulhi_epi16(tmp2, qp16[kQpShift]), mask16);
  const __m256i q16 = _mm256_sign_epi16(abs_q, coeff16);
  const __m256i dq16 = _mm256_mullo_epi16(q16, qp16[kQpDequant]);
  const __m256i nz16 = _mm256_cmpgt_epi16(abs_q, _mm256_setzero_si256());

  store_coefficients_16_to_32(q16, qcoeff);
  store_coefficients_16_to_32(dq16, dqcoeff);
  update_eob_16(iscan_ptr, nz16, eob);
}

static inline bool dq_fits_int16(int quant, int shift, int dequant) {
  // invert_quant() yields quant in (-32767, 1]. Requiring quant <= 1 ensures
  // 0 <= tmp2 = ((tmp1 * quant) >> 16) + tmp1 <= tmp1 <= INT16_MAX without
  // int16_t overflow, so tmp2 and abs_q reach their maxima at tmp1 = INT16_MAX.
  const int max_tmp2 = INT16_MAX + (((int32_t)INT16_MAX * quant) >> 16);
  const int max_q = (int)(((int32_t)max_tmp2 * shift) >> 16);
  return (int32_t)max_q * dequant <= INT16_MAX;
}

void aom_highbd_quantize_b_avx2(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                                const int16_t *zbin_ptr,
                                const int16_t *round_ptr,
                                const int16_t *quant_ptr,
                                const int16_t *quant_shift_ptr,
                                tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
                                const int16_t *dequant_ptr, uint16_t *eob_ptr,
                                const int16_t *scan, const int16_t *iscan) {
  (void)scan;
  assert(n_coeffs >= 16 && (n_coeffs & 15) == 0);

  uintptr_t fallback_flag = kStartsAtDcFlag;
  const int zbin0 = zbin_ptr[0];
  const int zbin1 = zbin_ptr[1];
  const int round0 = round_ptr[0];
  const int round1 = round_ptr[1];
  const int quant0 = quant_ptr[0];
  const int quant1 = quant_ptr[1];
  const int shift0 = quant_shift_ptr[0];
  const int shift1 = quant_shift_ptr[1];
  const int dequant0 = dequant_ptr[0];
  const int dequant1 = dequant_ptr[1];
  // zbin > 0 ensures coeff == 0 is masked out before _mm256_sign_epi16 (which
  // zeroes zero-sign lanes, whereas C would emit +abs_q if zbin <= 0).
  // quant <= 1 keeps tmp2 <= tmp1 <= INT16_MAX without int16_t wrap.
  const bool can_use_16 =
      zbin0 > 0 && zbin1 > 0 && round0 >= 0 && round1 >= 0 && quant0 <= 1 &&
      quant1 <= 1 && shift0 >= 0 && shift1 >= 0 && dequant0 >= 0 &&
      dequant1 >= 0 && dq_fits_int16(quant0, shift0, dequant0) &&
      dq_fits_int16(quant1, shift1, dequant1);

  if (can_use_16) {
    __m256i eob = _mm256_setzero_si256();
    __m256i qp16[kQpCount];
    init_qp_16(zbin_ptr, round_ptr, quant_ptr, dequant_ptr, quant_shift_ptr,
               qp16);

    const int max_round0 = AOMMAX(round0, round1);
    const __m256i limit0 = _mm256_set1_epi32(INT16_MAX - max_round0);
    const __m256i coeff0 = _mm256_loadu_si256((const __m256i *)coeff_ptr);
    const __m256i coeff1 = _mm256_loadu_si256((const __m256i *)(coeff_ptr + 8));
    const __m256i abs_coeff0 = _mm256_abs_epi32(coeff0);
    const __m256i abs_coeff1 = _mm256_abs_epi32(coeff1);
    // Unsigned max catches INT32_MIN (abs_epi32 = 0x80000000u) and any
    // |coeff| + round > INT16_MAX (including INT16_MIN = -32768).
    const __m256i abs_max0 = _mm256_max_epu32(abs_coeff0, abs_coeff1);
    const __m256i over_lim0 =
        _mm256_xor_si256(_mm256_max_epu32(abs_max0, limit0), limit0);
    if (!_mm256_testz_si256(over_lim0, over_lim0)) {
      goto fallback_32;
    }

    const __m256i coeff16_0 = _mm256_packs_epi32(coeff0, coeff1);
    const __m256i abs16_0 = _mm256_abs_epi16(coeff16_0);
    const __m256i mask16_0 = _mm256_cmpgt_epi16(abs16_0, qp16[kQpThr]);
    if (_mm256_testz_si256(mask16_0, mask16_0)) {
      write_zero(qcoeff_ptr, dqcoeff_ptr);
      if (n_coeffs == 16) {
        *eob_ptr = 0;
        return;
      }
    } else {
      quantize_b_chunk_16(qp16, coeff16_0, abs16_0, mask16_0, iscan, qcoeff_ptr,
                          dqcoeff_ptr, &eob);
    }

    if (n_coeffs > 16) {
      update_qp(qp16);
      const __m256i thr32 = _mm256_set1_epi32(zbin1 - 1);
      const __m256i limit_ac = _mm256_set1_epi32(INT16_MAX - round1);
      do {
        coeff_ptr += 16;
        qcoeff_ptr += 16;
        dqcoeff_ptr += 16;
        iscan += 16;
        n_coeffs -= 16;

        const __m256i ac0 = _mm256_loadu_si256((const __m256i *)coeff_ptr);
        const __m256i ac1 =
            _mm256_loadu_si256((const __m256i *)(coeff_ptr + 8));
        const __m256i abs_ac0 = _mm256_abs_epi32(ac0);
        const __m256i abs_ac1 = _mm256_abs_epi32(ac1);
        // Unsigned max ensures INT32_MIN (0x80000000u) is not skipped as zero
        // and routes to fallback_32 via over_lim.
        const __m256i abs_max = _mm256_max_epu32(abs_ac0, abs_ac1);
        const __m256i over_thr =
            _mm256_xor_si256(_mm256_max_epu32(abs_max, thr32), thr32);
        if (_mm256_testz_si256(over_thr, over_thr)) {
          write_zero(qcoeff_ptr, dqcoeff_ptr);
          continue;
        }
        const __m256i over_lim =
            _mm256_xor_si256(_mm256_max_epu32(abs_max, limit_ac), limit_ac);
        if (!_mm256_testz_si256(over_lim, over_lim)) {
          *eob_ptr = quant_gather_eob(eob);
          fallback_flag = 0u;
          goto fallback_32;
        }
        const __m256i coeff16 = _mm256_packs_epi32(ac0, ac1);
        const __m256i abs16 = _mm256_abs_epi16(coeff16);
        const __m256i mask16 = _mm256_cmpgt_epi16(abs16, qp16[kQpThr]);
        quantize_b_chunk_16(qp16, coeff16, abs16, mask16, iscan, qcoeff_ptr,
                            dqcoeff_ptr, &eob);
      } while (n_coeffs > 16);
    }

    *eob_ptr = quant_gather_eob(eob);
    return;
  }

fallback_32:
  highbd_quantize_b_32(coeff_ptr,
                       (intptr_t)((uintptr_t)n_coeffs | fallback_flag),
                       zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr,
                       qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, iscan);
}

void aom_highbd_quantize_b_32x32_avx2(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan) {
  (void)scan;
  assert(n_coeffs >= 16 && (n_coeffs & 15) == 0);
  highbd_quantize_b_32(coeff_ptr,
                       (intptr_t)((uintptr_t)n_coeffs | kStartsAtDcFlag | 1u),
                       zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr,
                       qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, iscan);
}

void aom_highbd_quantize_b_64x64_avx2(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan) {
  (void)scan;
  assert(n_coeffs >= 16 && (n_coeffs & 15) == 0);
  highbd_quantize_b_32(coeff_ptr,
                       (intptr_t)((uintptr_t)n_coeffs | kStartsAtDcFlag | 2u),
                       zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr,
                       qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, iscan);
}
