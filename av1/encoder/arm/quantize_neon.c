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

#include <arm_neon.h>

#include <assert.h>
#include <math.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/sum_neon.h"
#include "aom_mem/aom_mem.h"

#include "av1/common/quant_common.h"
#include "av1/common/seg_common.h"

#include "av1/encoder/av1_quantize.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/rd.h"

static AOM_FORCE_INLINE uint64_t mask_nonzero_u16(uint16x8_t v_mask) {
  return vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(v_mask)), 0);
}

// Requires each 16-bit lane of v_m0 and v_m1 to be 0x0000 or 0xFFFF.
static AOM_FORCE_INLINE void mask_nonzero_pair_u16(uint16x8_t v_m0,
                                                   uint16x8_t v_m1,
                                                   uint64_t *m0, uint64_t *m1) {
#if AOM_ARCH_AARCH64
  const uint8x16_t packed =
      vuzp1q_u8(vreinterpretq_u8_u16(v_m0), vreinterpretq_u8_u16(v_m1));
  *m0 = vgetq_lane_u64(vreinterpretq_u64_u8(packed), 0);
  *m1 = vgetq_lane_u64(vreinterpretq_u64_u8(packed), 1);
#else
  *m0 = mask_nonzero_u16(v_m0);
  *m1 = mask_nonzero_u16(v_m1);
#endif
}

static AOM_FORCE_INLINE void store_zero_8_tran_low(tran_low_t *ptr) {
  const int32x4_t zero = vdupq_n_s32(0);
  vst1q_s32(ptr, zero);
  vst1q_s32(ptr + 4, zero);
}

static inline uint16_t get_max_eob(int16x8_t v_eobmax) {
#if AOM_ARCH_AARCH64
  int16_t max_val = vmaxvq_s16(v_eobmax);
  return (uint16_t)max_val + 1;
#else
  const int16x4_t v_eobmax_3210 =
      vmax_s16(vget_low_s16(v_eobmax), vget_high_s16(v_eobmax));
  const int64x1_t v_eobmax_xx32 =
      vshr_n_s64(vreinterpret_s64_s16(v_eobmax_3210), 32);
  const int16x4_t v_eobmax_tmp =
      vmax_s16(v_eobmax_3210, vreinterpret_s16_s64(v_eobmax_xx32));
  const int64x1_t v_eobmax_xxx3 =
      vshr_n_s64(vreinterpret_s64_s16(v_eobmax_tmp), 16);
  const int16x4_t v_eobmax_final =
      vmax_s16(v_eobmax_tmp, vreinterpret_s16_s64(v_eobmax_xxx3));
  return (uint16_t)vget_lane_s16(v_eobmax_final, 0) + 1;
#endif
}

static inline int16x8_t get_max_lane_eob_zmask(const int16_t *iscan,
                                               int16x8_t v_eobmax,
                                               uint16x8_t v_zero_mask) {
  const int16x8_t v_iscan = vld1q_s16(iscan);
  const int16x8_t v_nz_iscan =
      vorrq_s16(v_iscan, vreinterpretq_s16_u16(v_zero_mask));
  return vmaxq_s16(v_eobmax, v_nz_iscan);
}

static inline int16x8_t get_max_lane_eob(const int16_t *iscan,
                                         int16x8_t v_eobmax,
                                         uint16x8_t v_mask) {
  const int16x8_t v_iscan = vld1q_s16(iscan);
  const int16x8_t v_nz_iscan = vbslq_s16(v_mask, v_iscan, vdupq_n_s16(-1));
  return vmaxq_s16(v_eobmax, v_nz_iscan);
}

// Returns a zero-mask (0xFFFF for quantized zero lanes, 0x0000 otherwise).
static AOM_FORCE_INLINE uint16x8_t
quantize_fp_nz_8(int16x8_t v_coeff, int16x8_t v_abs, tran_low_t *qcoeff_ptr,
                 tran_low_t *dqcoeff_ptr, int16x8_t v_quant,
                 int16x8_t v_dequant, int16x8_t v_round) {
  const int16x8_t v_coeff_sign = vshrq_n_s16(v_coeff, 15);
  const int16x8_t v_tmp = vqaddq_s16(v_abs, v_round);
  const int16x8_t v_tmp2 = vshrq_n_s16(vqdmulhq_s16(v_tmp, v_quant), 1);
  const int16x8_t v_qcoeff_a = veorq_s16(v_tmp2, v_coeff_sign);
  const int16x8_t v_qcoeff = vsubq_s16(v_qcoeff_a, v_coeff_sign);
  const int16x8_t v_dqcoeff = vmulq_s16(v_qcoeff, v_dequant);
  store_s16q_to_tran_low(&qcoeff_ptr[0], v_qcoeff);
  store_s16q_to_tran_low(&dqcoeff_ptr[0], v_dqcoeff);
  return vcleq_s16(v_tmp2, vdupq_n_s16(0));
}

void av1_quantize_fp_neon(const tran_low_t *coeff_ptr, intptr_t count,
                          const int16_t *zbin_ptr, const int16_t *round_ptr,
                          const int16_t *quant_ptr,
                          const int16_t *quant_shift_ptr,
                          tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
                          const int16_t *dequant_ptr, uint16_t *eob_ptr,
                          const int16_t *scan, const int16_t *iscan) {
  // TODO(jingning) Decide the need of these arguments after the
  // quantization process is completed.
  (void)zbin_ptr;
  (void)quant_shift_ptr;
  (void)scan;
  assert(count >= 16 && (count & 15) == 0);

  const int16x8_t v_dequant0 = vld1q_s16(dequant_ptr);
  const uint16x8_t v_thresh0 =
      vreinterpretq_u16_s16(vshrq_n_s16(v_dequant0, 1));
  const uint16x8_t v_thresh = vdupq_lane_u16(vget_low_u16(v_thresh0), 1);

  const int16x8_t v_coeff0 = load_tran_low_to_s16q(coeff_ptr);
  const int16x8_t v_coeff1 = load_tran_low_to_s16q(coeff_ptr + 8);
  const int16x8_t v_abs0 = vabsq_s16(v_coeff0);
  const int16x8_t v_abs1 = vabsq_s16(v_coeff1);
  const uint16x8_t v_mask0 =
      vcgeq_u16(vreinterpretq_u16_s16(v_abs0), v_thresh0);
  const uint16x8_t v_mask1 = vcgeq_u16(vreinterpretq_u16_s16(v_abs1), v_thresh);

  uint64_t m0, m1;
  mask_nonzero_pair_u16(v_mask0, v_mask1, &m0, &m1);

  if ((m0 | m1) == 0 && count == 16) {
    store_zero_8_tran_low(qcoeff_ptr);
    store_zero_8_tran_low(qcoeff_ptr + 8);
    store_zero_8_tran_low(dqcoeff_ptr);
    store_zero_8_tran_low(dqcoeff_ptr + 8);
    *eob_ptr = 0;
    return;
  }

  const int16x8_t v_quant0 = vld1q_s16(quant_ptr);
  const int16x8_t v_round0 = vld1q_s16(round_ptr);
  const int16x8_t v_quant = vdupq_lane_s16(vget_low_s16(v_quant0), 1);
  const int16x8_t v_dequant = vdupq_lane_s16(vget_low_s16(v_dequant0), 1);
  const int16x8_t v_round = vdupq_lane_s16(vget_low_s16(v_round0), 1);

  int16x8_t v_eobmax_76543210;
  const tran_low_t *const coeff_end = coeff_ptr + count;

  if ((m0 | m1) != 0) {
    if (m0 != 0) {
      const uint16x8_t v_zero_mask0 =
          quantize_fp_nz_8(v_coeff0, v_abs0, qcoeff_ptr, dqcoeff_ptr, v_quant0,
                           v_dequant0, v_round0);
      if (m1 != 0) {
        const uint16x8_t v_zero_mask1 =
            quantize_fp_nz_8(v_coeff1, v_abs1, qcoeff_ptr + 8, dqcoeff_ptr + 8,
                             v_quant, v_dequant, v_round);
        const int16x8_t v_nz_iscan0 =
            vorrq_s16(vld1q_s16(iscan), vreinterpretq_s16_u16(v_zero_mask0));
        const int16x8_t v_nz_iscan1 = vorrq_s16(
            vld1q_s16(iscan + 8), vreinterpretq_s16_u16(v_zero_mask1));
        v_eobmax_76543210 = vmaxq_s16(v_nz_iscan0, v_nz_iscan1);
      } else {
        v_eobmax_76543210 =
            vorrq_s16(vld1q_s16(iscan), vreinterpretq_s16_u16(v_zero_mask0));
        store_zero_8_tran_low(qcoeff_ptr + 8);
        store_zero_8_tran_low(dqcoeff_ptr + 8);
      }
    } else {
      store_zero_8_tran_low(qcoeff_ptr);
      store_zero_8_tran_low(dqcoeff_ptr);
      const uint16x8_t v_zero_mask1 =
          quantize_fp_nz_8(v_coeff1, v_abs1, qcoeff_ptr + 8, dqcoeff_ptr + 8,
                           v_quant, v_dequant, v_round);
      v_eobmax_76543210 =
          vorrq_s16(vld1q_s16(iscan + 8), vreinterpretq_s16_u16(v_zero_mask1));
    }
    if (count == 16) {
      *eob_ptr = get_max_eob(v_eobmax_76543210);
      return;
    }
  } else {
    store_zero_8_tran_low(qcoeff_ptr);
    store_zero_8_tran_low(qcoeff_ptr + 8);
    store_zero_8_tran_low(dqcoeff_ptr);
    store_zero_8_tran_low(dqcoeff_ptr + 8);
    v_eobmax_76543210 = vdupq_n_s16(-1);
  }

  coeff_ptr += 16;
  qcoeff_ptr += 16;
  dqcoeff_ptr += 16;
  iscan += 16;

  do {
    const int16x8_t v_c0 = load_tran_low_to_s16q(coeff_ptr);
    const int16x8_t v_c1 = load_tran_low_to_s16q(coeff_ptr + 8);
    const int16x8_t v_a0 = vabsq_s16(v_c0);
    const int16x8_t v_a1 = vabsq_s16(v_c1);
    const uint16x8_t v_m0 = vcgeq_u16(vreinterpretq_u16_s16(v_a0), v_thresh);
    const uint16x8_t v_m1 = vcgeq_u16(vreinterpretq_u16_s16(v_a1), v_thresh);
    uint64_t l_m0, l_m1;
    mask_nonzero_pair_u16(v_m0, v_m1, &l_m0, &l_m1);

    if ((l_m0 | l_m1) != 0) {
      if (l_m0 != 0) {
        const uint16x8_t v_zero_mask0 = quantize_fp_nz_8(
            v_c0, v_a0, qcoeff_ptr, dqcoeff_ptr, v_quant, v_dequant, v_round);
        if (l_m1 != 0) {
          const uint16x8_t v_zero_mask1 =
              quantize_fp_nz_8(v_c1, v_a1, qcoeff_ptr + 8, dqcoeff_ptr + 8,
                               v_quant, v_dequant, v_round);
          const int16x8_t v_nz_iscan0 =
              vorrq_s16(vld1q_s16(iscan), vreinterpretq_s16_u16(v_zero_mask0));
          const int16x8_t v_nz_iscan1 = vorrq_s16(
              vld1q_s16(iscan + 8), vreinterpretq_s16_u16(v_zero_mask1));
          v_eobmax_76543210 =
              vmaxq_s16(v_eobmax_76543210, vmaxq_s16(v_nz_iscan0, v_nz_iscan1));
        } else {
          v_eobmax_76543210 =
              get_max_lane_eob_zmask(iscan, v_eobmax_76543210, v_zero_mask0);
          store_zero_8_tran_low(qcoeff_ptr + 8);
          store_zero_8_tran_low(dqcoeff_ptr + 8);
        }
      } else {
        store_zero_8_tran_low(qcoeff_ptr);
        store_zero_8_tran_low(dqcoeff_ptr);
        const uint16x8_t v_zero_mask1 =
            quantize_fp_nz_8(v_c1, v_a1, qcoeff_ptr + 8, dqcoeff_ptr + 8,
                             v_quant, v_dequant, v_round);
        v_eobmax_76543210 =
            get_max_lane_eob_zmask(iscan + 8, v_eobmax_76543210, v_zero_mask1);
      }
    } else {
      store_zero_8_tran_low(qcoeff_ptr);
      store_zero_8_tran_low(qcoeff_ptr + 8);
      store_zero_8_tran_low(dqcoeff_ptr);
      store_zero_8_tran_low(dqcoeff_ptr + 8);
    }

    coeff_ptr += 16;
    qcoeff_ptr += 16;
    dqcoeff_ptr += 16;
    iscan += 16;
  } while (coeff_ptr != coeff_end);

  *eob_ptr = get_max_eob(v_eobmax_76543210);
}

static inline uint16x8_t quantize_lp_8(const int16_t *coeff_ptr,
                                       int16_t *qcoeff_ptr,
                                       int16_t *dqcoeff_ptr, int16x8_t v_quant,
                                       int16x8_t v_dequant, int16x8_t v_round,
                                       int16x8_t v_zero) {
  const int16x8_t v_coeff = vld1q_s16(&coeff_ptr[0]);
  const int16x8_t v_coeff_sign = vshrq_n_s16(v_coeff, 15);
  const int16x8_t v_abs = vabsq_s16(v_coeff);
  const int16x8_t v_tmp = vqaddq_s16(v_abs, v_round);
  const int16x8_t v_tmp2 = vshrq_n_s16(vqdmulhq_s16(v_tmp, v_quant), 1);
  const uint16x8_t v_nz_mask = vcgtq_s16(v_tmp2, v_zero);
  const int16x8_t v_qcoeff_a = veorq_s16(v_tmp2, v_coeff_sign);
  const int16x8_t v_qcoeff = vsubq_s16(v_qcoeff_a, v_coeff_sign);
  const int16x8_t v_dqcoeff = vmulq_s16(v_qcoeff, v_dequant);
  vst1q_s16(qcoeff_ptr, v_qcoeff);
  vst1q_s16(dqcoeff_ptr, v_dqcoeff);
  return v_nz_mask;
}

void av1_quantize_lp_neon(const int16_t *coeff_ptr, intptr_t n_coeffs,
                          const int16_t *round_ptr, const int16_t *quant_ptr,
                          int16_t *qcoeff_ptr, int16_t *dqcoeff_ptr,
                          const int16_t *dequant_ptr, uint16_t *eob_ptr,
                          const int16_t *scan, const int16_t *iscan) {
  (void)scan;
  // Quantization pass: All coefficients with index >= zero_flag are
  // skippable. Note: zero_flag can be zero.
  const int16x8_t v_zero = vdupq_n_s16(0);
  int16x8_t v_quant = vld1q_s16(quant_ptr);
  int16x8_t v_dequant = vld1q_s16(dequant_ptr);
  int16x8_t v_round = vld1q_s16(round_ptr);
  int16x8_t v_eobmax_76543210 = vdupq_n_s16(-1);
  uint16x8_t v_nz_mask;
  intptr_t count = n_coeffs;

  // process dc and the first seven ac coeffs
  v_nz_mask = quantize_lp_8(coeff_ptr, qcoeff_ptr, dqcoeff_ptr, v_quant,
                            v_dequant, v_round, v_zero);
  v_eobmax_76543210 = get_max_lane_eob(iscan, v_eobmax_76543210, v_nz_mask);
  // overwrite the dc constants with ac constants
  v_quant = vdupq_lane_s16(vget_low_s16(v_quant), 1);
  v_dequant = vdupq_lane_s16(vget_low_s16(v_dequant), 1);
  v_round = vdupq_lane_s16(vget_low_s16(v_round), 1);

  count -= 8;
  // now process the rest of the ac coeffs
  do {
    coeff_ptr += 8;
    qcoeff_ptr += 8;
    dqcoeff_ptr += 8;
    iscan += 8;
    v_nz_mask = quantize_lp_8(coeff_ptr, qcoeff_ptr, dqcoeff_ptr, v_quant,
                              v_dequant, v_round, v_zero);
    v_eobmax_76543210 = get_max_lane_eob(iscan, v_eobmax_76543210, v_nz_mask);
    count -= 8;
  } while (count != 0);
  *eob_ptr = get_max_eob(v_eobmax_76543210);
}

static AOM_FORCE_INLINE int16x8_t quantize_fp_logscale_8(
    const tran_low_t *coeff_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *iscan, int16x8_t v_quant,
    int16x8_t v_dequant, int16x8_t v_round, uint16x8_t v_thresh,
    int16x8_t v_eobmax, int log_scale) {
  const int16x8_t v_coeff = load_tran_low_to_s16q(coeff_ptr);
  const int16x8_t v_abs_coeff = vabsq_s16(v_coeff);
  const uint16x8_t v_mask =
      vcgeq_u16(vreinterpretq_u16_s16(v_abs_coeff), v_thresh);
  if (mask_nonzero_u16(v_mask)) {
    const int16x8_t v_coeff_sign = vshrq_n_s16(v_coeff, 15);
    // const int64_t tmp = vmask ? (int64_t)abs_coeff + log_scaled_round : 0
    const int16x8_t v_tmp = vandq_s16(vqaddq_s16(v_abs_coeff, v_round),
                                      vreinterpretq_s16_u16(v_mask));
    const int16x8_t v_tmp2 =
        vqdmulhq_s16(vshlq_s16(v_tmp, vdupq_n_s16(log_scale - 1)), v_quant);
    const uint16x8_t v_nz_mask = vcgtq_s16(v_tmp2, vdupq_n_s16(0));
    const int16x8_t v_qcoeff =
        vsubq_s16(veorq_s16(v_tmp2, v_coeff_sign), v_coeff_sign);
    // Multiplying by dequant here will use all 16 bits. Cast to unsigned
    // before shifting right.
    const uint16x8_t v_abs_dqcoeff =
        vshlq_u16(vreinterpretq_u16_s16(vmulq_s16(v_tmp2, v_dequant)),
                  vdupq_n_s16(-log_scale));
    const int16x8_t v_dqcoeff =
        vsubq_s16(veorq_s16(vreinterpretq_s16_u16(v_abs_dqcoeff), v_coeff_sign),
                  v_coeff_sign);
    store_s16q_to_tran_low(qcoeff_ptr, v_qcoeff);
    store_s16q_to_tran_low(dqcoeff_ptr, v_dqcoeff);
    return get_max_lane_eob(iscan, v_eobmax, v_nz_mask);
  }
  store_zero_8_tran_low(qcoeff_ptr);
  store_zero_8_tran_low(dqcoeff_ptr);
  return v_eobmax;
}

static AOM_FORCE_INLINE int16x8_t quantize_fp_logscale2_8(
    const tran_low_t *coeff_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *iscan, int16x8_t v_quant,
    int16x8_t v_dequant, int16x8_t v_round, uint16x8_t v_thresh,
    int16x8_t v_eobmax) {
  const int16x8_t v_coeff = load_tran_low_to_s16q(coeff_ptr);
  const int16x8_t v_abs_coeff = vabsq_s16(v_coeff);
  const uint16x8_t v_mask =
      vcgeq_u16(vreinterpretq_u16_s16(v_abs_coeff), v_thresh);
  if (mask_nonzero_u16(v_mask)) {
    const int16x8_t v_coeff_sign = vshrq_n_s16(v_coeff, 15);
    // abs_coeff = vmask ? (int64_t)abs_coeff + log_scaled_round : 0
    const int16x8_t v_tmp = vandq_s16(vqaddq_s16(v_abs_coeff, v_round),
                                      vreinterpretq_s16_u16(v_mask));
    // tmp32 = (int)((abs_coeff * quant_ptr[rc != 0]) >> (16 - log_scale));
    const int16x8_t v_tmp2 =
        vorrq_s16(vshlq_n_s16(vqdmulhq_s16(v_tmp, v_quant), 1),
                  vreinterpretq_s16_u16(vshrq_n_u16(
                      vreinterpretq_u16_s16(vmulq_s16(v_tmp, v_quant)), 14)));
    const uint16x8_t v_nz_mask = vcgtq_s16(v_tmp2, vdupq_n_s16(0));
    const int16x8_t v_qcoeff =
        vsubq_s16(veorq_s16(v_tmp2, v_coeff_sign), v_coeff_sign);
    // abs_dqcoeff = (tmp32 * dequant_ptr[rc != 0]) >> log_scale;
    const int16x8_t v_abs_dqcoeff =
        vorrq_s16(vshlq_n_s16(vqdmulhq_s16(v_tmp2, v_dequant), 13),
                  vreinterpretq_s16_u16(vshrq_n_u16(
                      vreinterpretq_u16_s16(vmulq_s16(v_tmp2, v_dequant)), 2)));
    const int16x8_t v_dqcoeff =
        vsubq_s16(veorq_s16(v_abs_dqcoeff, v_coeff_sign), v_coeff_sign);
    store_s16q_to_tran_low(qcoeff_ptr, v_qcoeff);
    store_s16q_to_tran_low(dqcoeff_ptr, v_dqcoeff);
    return get_max_lane_eob(iscan, v_eobmax, v_nz_mask);
  }
  store_zero_8_tran_low(qcoeff_ptr);
  store_zero_8_tran_low(dqcoeff_ptr);
  return v_eobmax;
}

static AOM_FORCE_INLINE void quantize_fp_no_qmatrix_neon(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *round_ptr,
    const int16_t *quant_ptr, tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
    const int16_t *dequant_ptr, uint16_t *eob_ptr, const int16_t *iscan,
    int log_scale) {
  assert(n_coeffs > 16 && (n_coeffs & 15) == 0);
  int16x8_t v_quant = vld1q_s16(quant_ptr);
  int16x8_t v_dequant = vld1q_s16(dequant_ptr);
  const int16x8_t v_round_no_scale = vld1q_s16(round_ptr);
  int16x8_t v_round =
      vqrdmulhq_n_s16(v_round_no_scale, (int16_t)(1 << (15 - log_scale)));
  int16x8_t v_eobmax_76543210 = vdupq_n_s16(-1);
  intptr_t non_zero_count = n_coeffs;

  // Pre-scan pass: compute exact ceil(dequant / 2^(1 + log_scale)) threshold.
  const uint16x8_t v_bias = vdupq_n_u16((uint16_t)((1 << (1 + log_scale)) - 1));
  uint16x8_t v_thresh =
      vshlq_u16(vaddq_u16(vreinterpretq_u16_s16(v_dequant), v_bias),
                vdupq_n_s16(-(1 + log_scale)));
  const uint16x8_t v_zbin_u16 = vdupq_lane_u16(vget_low_u16(v_thresh), 1);
  do {
    const int16x8_t v_coeff_a =
        load_tran_low_to_s16q(coeff_ptr + non_zero_count - 8);
    const int16x8_t v_coeff_b =
        load_tran_low_to_s16q(coeff_ptr + non_zero_count - 16);
    const uint16x8_t v_abs_a = vreinterpretq_u16_s16(vabsq_s16(v_coeff_a));
    const uint16x8_t v_abs_b = vreinterpretq_u16_s16(vabsq_s16(v_coeff_b));
    const uint16x8_t v_mask_a = vcgeq_u16(v_abs_a, v_zbin_u16);
    const uint16x8_t v_mask_b = vcgeq_u16(v_abs_b, v_zbin_u16);
    if (mask_nonzero_u16(vorrq_u16(v_mask_a, v_mask_b))) {
      break;
    }
    non_zero_count -= 16;
    store_zero_8_tran_low(qcoeff_ptr + non_zero_count);
    store_zero_8_tran_low(qcoeff_ptr + non_zero_count + 8);
    store_zero_8_tran_low(dqcoeff_ptr + non_zero_count);
    store_zero_8_tran_low(dqcoeff_ptr + non_zero_count + 8);
  } while (non_zero_count != 16);

  // process dc and the first seven ac coeffs
  if (log_scale == 2) {
    v_eobmax_76543210 = quantize_fp_logscale2_8(
        coeff_ptr, qcoeff_ptr, dqcoeff_ptr, iscan, v_quant, v_dequant, v_round,
        v_thresh, v_eobmax_76543210);
  } else {
    v_eobmax_76543210 = quantize_fp_logscale_8(
        coeff_ptr, qcoeff_ptr, dqcoeff_ptr, iscan, v_quant, v_dequant, v_round,
        v_thresh, v_eobmax_76543210, log_scale);
  }
  // overwrite the dc constants with ac constants
  v_quant = vdupq_lane_s16(vget_low_s16(v_quant), 1);
  v_dequant = vdupq_lane_s16(vget_low_s16(v_dequant), 1);
  v_round = vdupq_lane_s16(vget_low_s16(v_round), 1);
  v_thresh = v_zbin_u16;

  intptr_t count = non_zero_count - 8;
  do {
    coeff_ptr += 8;
    qcoeff_ptr += 8;
    dqcoeff_ptr += 8;
    iscan += 8;
    if (log_scale == 2) {
      v_eobmax_76543210 = quantize_fp_logscale2_8(
          coeff_ptr, qcoeff_ptr, dqcoeff_ptr, iscan, v_quant, v_dequant,
          v_round, v_thresh, v_eobmax_76543210);
    } else {
      v_eobmax_76543210 = quantize_fp_logscale_8(
          coeff_ptr, qcoeff_ptr, dqcoeff_ptr, iscan, v_quant, v_dequant,
          v_round, v_thresh, v_eobmax_76543210, log_scale);
    }
    count -= 8;
  } while (count != 0);
  *eob_ptr = get_max_eob(v_eobmax_76543210);
}

void av1_quantize_fp_32x32_neon(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                                const int16_t *zbin_ptr,
                                const int16_t *round_ptr,
                                const int16_t *quant_ptr,
                                const int16_t *quant_shift_ptr,
                                tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
                                const int16_t *dequant_ptr, uint16_t *eob_ptr,
                                const int16_t *scan, const int16_t *iscan) {
  (void)zbin_ptr;
  (void)quant_shift_ptr;
  (void)scan;
  quantize_fp_no_qmatrix_neon(coeff_ptr, n_coeffs, round_ptr, quant_ptr,
                              qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr,
                              iscan, 1);
}

void av1_quantize_fp_64x64_neon(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                                const int16_t *zbin_ptr,
                                const int16_t *round_ptr,
                                const int16_t *quant_ptr,
                                const int16_t *quant_shift_ptr,
                                tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
                                const int16_t *dequant_ptr, uint16_t *eob_ptr,
                                const int16_t *scan, const int16_t *iscan) {
  (void)zbin_ptr;
  (void)quant_shift_ptr;
  (void)scan;
  quantize_fp_no_qmatrix_neon(coeff_ptr, n_coeffs, round_ptr, quant_ptr,
                              qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr,
                              iscan, 2);
}

// Returns a zero-mask (0xFFFF for quantized zero lanes, 0x0000 otherwise).
static inline uint16x8_t quantize_b_logscale0_8(
    int16x8_t coeff, int16x8_t abs, uint16x8_t cond, int16x8_t round,
    int16x8_t dequant, int16x8_t quant, int16x8_t quant_shift,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr) {
  const int16x8_t zero = vdupq_n_s16(0);

  int16x8_t coeff_sign = vreinterpretq_s16_u16(vcltq_s16(coeff, zero));

  int16x8_t tmp = vqaddq_s16(abs, round);
  tmp = vsraq_n_s16(tmp, vqdmulhq_s16(tmp, quant), 1);
  tmp = vqdmulhq_s16(tmp, quant_shift);
  tmp = vandq_s16(tmp, vreinterpretq_s16_u16(cond));

  const int16x8_t qcoeff = vsubq_s16(veorq_s16(tmp, coeff_sign), coeff_sign);
  store_s16q_to_tran_low(qcoeff_ptr, qcoeff);

  const int16x8_t dqcoeff = vmulq_s16(qcoeff, dequant);
  store_s16q_to_tran_low(dqcoeff_ptr, dqcoeff);

  return vcleq_s16(tmp, zero);
}

void aom_quantize_b_neon(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                         const int16_t *zbin_ptr, const int16_t *round_ptr,
                         const int16_t *quant_ptr,
                         const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
                         tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr,
                         uint16_t *eob_ptr, const int16_t *scan,
                         const int16_t *iscan) {
  (void)scan;
  assert(n_coeffs >= 16 && (n_coeffs & 15) == 0);

  const int16x8_t v_zbins0 = vld1q_s16(zbin_ptr);
  const int16x8_t v_zbins = vdupq_lane_s16(vget_low_s16(v_zbins0), 1);

  const int16x8_t v_coeff0 = load_tran_low_to_s16q(coeff_ptr);
  const int16x8_t v_coeff1 = load_tran_low_to_s16q(coeff_ptr + 8);
  const int16x8_t v_abs0 = vabsq_s16(v_coeff0);
  const int16x8_t v_abs1 = vabsq_s16(v_coeff1);
  const uint16x8_t v_cond0 = vcgeq_s16(v_abs0, v_zbins0);
  const uint16x8_t v_cond1 = vcgeq_s16(v_abs1, v_zbins);

  uint64_t m0, m1;
  mask_nonzero_pair_u16(v_cond0, v_cond1, &m0, &m1);

  if ((m0 | m1) == 0 && n_coeffs == 16) {
    store_zero_8_tran_low(qcoeff_ptr);
    store_zero_8_tran_low(qcoeff_ptr + 8);
    store_zero_8_tran_low(dqcoeff_ptr);
    store_zero_8_tran_low(dqcoeff_ptr + 8);
    *eob_ptr = 0;
    return;
  }

  const int16x8_t v_round0 = vld1q_s16(round_ptr);
  const int16x8_t v_dequant0 = vld1q_s16(dequant_ptr);
  const int16x8_t v_quant0 = vld1q_s16(quant_ptr);
  const int16x8_t v_quant_shift0 = vshrq_n_s16(vld1q_s16(quant_shift_ptr), 1);
  const int16x8_t v_round = vdupq_lane_s16(vget_low_s16(v_round0), 1);
  const int16x8_t v_dequant = vdupq_lane_s16(vget_low_s16(v_dequant0), 1);
  const int16x8_t v_quant = vdupq_lane_s16(vget_low_s16(v_quant0), 1);
  // Shift by 1 in order to save one shift in the kernel function.
  const int16x8_t v_quant_shift =
      vdupq_lane_s16(vget_low_s16(v_quant_shift0), 1);

  int16x8_t v_eobmax_76543210;
  const tran_low_t *const coeff_end = coeff_ptr + n_coeffs;

  if ((m0 | m1) != 0) {
    if (m0 != 0) {
      const uint16x8_t v_zero_mask0 = quantize_b_logscale0_8(
          v_coeff0, v_abs0, v_cond0, v_round0, v_dequant0, v_quant0,
          v_quant_shift0, qcoeff_ptr, dqcoeff_ptr);
      v_eobmax_76543210 =
          vorrq_s16(vld1q_s16(iscan), vreinterpretq_s16_u16(v_zero_mask0));

      if (m1 != 0) {
        const uint16x8_t v_zero_mask1 = quantize_b_logscale0_8(
            v_coeff1, v_abs1, v_cond1, v_round, v_dequant, v_quant,
            v_quant_shift, qcoeff_ptr + 8, dqcoeff_ptr + 8);
        v_eobmax_76543210 =
            get_max_lane_eob_zmask(iscan + 8, v_eobmax_76543210, v_zero_mask1);
      } else {
        store_zero_8_tran_low(qcoeff_ptr + 8);
        store_zero_8_tran_low(dqcoeff_ptr + 8);
      }
    } else {
      store_zero_8_tran_low(qcoeff_ptr);
      store_zero_8_tran_low(dqcoeff_ptr);
      const uint16x8_t v_zero_mask1 = quantize_b_logscale0_8(
          v_coeff1, v_abs1, v_cond1, v_round, v_dequant, v_quant, v_quant_shift,
          qcoeff_ptr + 8, dqcoeff_ptr + 8);
      v_eobmax_76543210 =
          vorrq_s16(vld1q_s16(iscan + 8), vreinterpretq_s16_u16(v_zero_mask1));
    }

    coeff_ptr += 16;
    if (coeff_ptr == coeff_end) {
      *eob_ptr = get_max_eob(v_eobmax_76543210);
      return;
    }
  } else {
    store_zero_8_tran_low(qcoeff_ptr);
    store_zero_8_tran_low(qcoeff_ptr + 8);
    store_zero_8_tran_low(dqcoeff_ptr);
    store_zero_8_tran_low(dqcoeff_ptr + 8);
    v_eobmax_76543210 = vdupq_n_s16(-1);
    coeff_ptr += 16;
  }

  qcoeff_ptr += 16;
  dqcoeff_ptr += 16;
  iscan += 16;
  do {
    const int16x8_t v_c0 = load_tran_low_to_s16q(coeff_ptr);
    const int16x8_t v_c1 = load_tran_low_to_s16q(coeff_ptr + 8);
    const int16x8_t v_a0 = vabsq_s16(v_c0);
    const int16x8_t v_a1 = vabsq_s16(v_c1);
    const uint16x8_t v_m0 = vcgeq_s16(v_a0, v_zbins);
    const uint16x8_t v_m1 = vcgeq_s16(v_a1, v_zbins);
    uint64_t l_m0, l_m1;
    mask_nonzero_pair_u16(v_m0, v_m1, &l_m0, &l_m1);

    if ((l_m0 | l_m1) != 0) {
      if (l_m0 != 0) {
        const uint16x8_t v_zero_mask0 = quantize_b_logscale0_8(
            v_c0, v_a0, v_m0, v_round, v_dequant, v_quant, v_quant_shift,
            qcoeff_ptr, dqcoeff_ptr);
        if (l_m1 != 0) {
          const uint16x8_t v_zero_mask1 = quantize_b_logscale0_8(
              v_c1, v_a1, v_m1, v_round, v_dequant, v_quant, v_quant_shift,
              qcoeff_ptr + 8, dqcoeff_ptr + 8);
          const int16x8_t v_nz_iscan0 =
              vorrq_s16(vld1q_s16(iscan), vreinterpretq_s16_u16(v_zero_mask0));
          const int16x8_t v_nz_iscan1 = vorrq_s16(
              vld1q_s16(iscan + 8), vreinterpretq_s16_u16(v_zero_mask1));
          v_eobmax_76543210 =
              vmaxq_s16(v_eobmax_76543210, vmaxq_s16(v_nz_iscan0, v_nz_iscan1));
        } else {
          v_eobmax_76543210 =
              get_max_lane_eob_zmask(iscan, v_eobmax_76543210, v_zero_mask0);
          store_zero_8_tran_low(qcoeff_ptr + 8);
          store_zero_8_tran_low(dqcoeff_ptr + 8);
        }
      } else {
        store_zero_8_tran_low(qcoeff_ptr);
        store_zero_8_tran_low(dqcoeff_ptr);
        const uint16x8_t v_zero_mask1 = quantize_b_logscale0_8(
            v_c1, v_a1, v_m1, v_round, v_dequant, v_quant, v_quant_shift,
            qcoeff_ptr + 8, dqcoeff_ptr + 8);
        v_eobmax_76543210 =
            get_max_lane_eob_zmask(iscan + 8, v_eobmax_76543210, v_zero_mask1);
      }
    } else {
      store_zero_8_tran_low(qcoeff_ptr);
      store_zero_8_tran_low(qcoeff_ptr + 8);
      store_zero_8_tran_low(dqcoeff_ptr);
      store_zero_8_tran_low(dqcoeff_ptr + 8);
    }
    coeff_ptr += 16;
    qcoeff_ptr += 16;
    dqcoeff_ptr += 16;
    iscan += 16;
  } while (coeff_ptr != coeff_end);
  *eob_ptr = get_max_eob(v_eobmax_76543210);
}

#define QM_MULL_SHIFT(x0, x1)                                              \
  vreinterpretq_s16_u16(vorrq_u16(                                         \
      vreinterpretq_u16_s16(vshlq_n_s16(                                   \
          vqdmulhq_s16(x0, vreinterpretq_s16_u16(x1)), 15 - AOM_QM_BITS)), \
      vshrq_n_u16(vmulq_u16(vreinterpretq_u16_s16(x0), x1), AOM_QM_BITS)))

static void aom_quantize_b_helper_16x16_neon(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan, const qm_val_t *qm_ptr,
    const qm_val_t *iqm_ptr) {
  (void)scan;

  uint16x8_t vwt, viwt;
  const int zbins[2] = { zbin_ptr[0], zbin_ptr[1] };

  memset(qcoeff_ptr, 0, n_coeffs * sizeof(*qcoeff_ptr));
  memset(dqcoeff_ptr, 0, n_coeffs * sizeof(*dqcoeff_ptr));

  const int16x8_t zero = vdupq_n_s16(0);
  int16x8_t v_eobmax_76543210 = vreinterpretq_s16_u16(vceqq_s16(zero, zero));

  int16x8_t vzbins = vdupq_n_s16(zbins[1]), vround = vdupq_n_s16(round_ptr[1]);
  int16x8_t vdequant = vdupq_n_s16(dequant_ptr[1]);
  int16x8_t vquant = vdupq_n_s16(quant_ptr[1]);
  int16x8_t vquant_shift = vdupq_n_s16(quant_shift_ptr[1]);

  int16x8_t v_coeff = load_tran_low_to_s16q(&coeff_ptr[0]);
  int16x8_t v_coeff_sign = vshrq_n_s16(v_coeff, 15);
  int16x8_t v_abs = vabsq_s16(v_coeff);
  vzbins = vsetq_lane_s16(zbins[0], vzbins, 0);
  uint16x8_t vcond;
  if (qm_ptr == NULL) {
    vcond = vcgeq_s16(v_abs, vzbins);
  } else {
    vwt = vmovl_u8(vld1_u8(&qm_ptr[0]));
    vcond = vcgeq_s16(QM_MULL_SHIFT(v_abs, vwt), vzbins);
  }
  uint64_t nz_check = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcond)), 0);
  if (nz_check) {
    vround = vsetq_lane_s16(round_ptr[0], vround, 0);
    vquant = vsetq_lane_s16(quant_ptr[0], vquant, 0);
    vdequant = vsetq_lane_s16(dequant_ptr[0], vdequant, 0);
    vquant_shift = vsetq_lane_s16(quant_shift_ptr[0], vquant_shift, 0);

    int16x8_t vtmp = vqaddq_s16(v_abs, vround);

    int16x8_t vtmp2;
    if (qm_ptr == NULL) {
      vtmp2 = vsraq_n_s16(vtmp, vqdmulhq_s16(vtmp, vquant), 1);
    } else {
      vtmp2 = QM_MULL_SHIFT(vtmp, vwt);
      vtmp2 = vaddq_s16(vtmp2, vtmp);
    }

    vtmp2 = vshrq_n_s16(vqdmulhq_s16(vtmp2, vquant_shift), 1);
    int16x8_t vdest = vsubq_s16(veorq_s16(vtmp2, v_coeff_sign), v_coeff_sign);
    int16x8_t coeff_nz_mask =
        vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&qcoeff_ptr[0]));
    store_s16q_to_tran_low(&qcoeff_ptr[0], coeff_nz_mask);

    if (iqm_ptr != NULL) {
      viwt = vmovl_u8(vld1_u8(&iqm_ptr[0]));
      vdequant = QM_MULL_SHIFT(vdequant, viwt);
    }
    int16x8_t v_deq_abs = vmulq_s16(vtmp2, vdequant);
    vdest = vsubq_s16(veorq_s16(v_deq_abs, v_coeff_sign), v_coeff_sign);
    coeff_nz_mask =
        vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&dqcoeff_ptr[0]));
    store_s16q_to_tran_low(&dqcoeff_ptr[0], coeff_nz_mask);

    vround = vsetq_lane_s16(round_ptr[1], vround, 0);
    vquant = vsetq_lane_s16(quant_ptr[1], vquant, 0);
    vdequant = vsetq_lane_s16(dequant_ptr[1], vdequant, 0);
    vquant_shift = vsetq_lane_s16(quant_shift_ptr[1], vquant_shift, 0);

    uint16x8_t vtmp_mask = vcgtq_s16(vtmp2, zero);
    const uint16x8_t v_nz_mask = vandq_u16(vtmp_mask, vcond);
    int16x8_t v_iscan = vld1q_s16(&iscan[0]);
    vcond = vandq_u16(v_nz_mask, vcgtq_s16(v_iscan, v_eobmax_76543210));
    v_eobmax_76543210 = vbslq_s16(vcond, v_iscan, v_eobmax_76543210);
  }
  vzbins = vsetq_lane_s16(zbins[1], vzbins, 0);

  for (int i = 8; i < n_coeffs; i += 8) {
    v_coeff = load_tran_low_to_s16q(&coeff_ptr[i]);
    v_coeff_sign = vshrq_n_s16(v_coeff, 15);
    v_abs = vabsq_s16(v_coeff);

    if (qm_ptr == NULL) {
      vcond = vcgeq_s16(v_abs, vzbins);
    } else {
      vwt = vmovl_u8(vld1_u8(&qm_ptr[i]));
      vcond = vcgeq_s16(QM_MULL_SHIFT(v_abs, vwt), vzbins);
    }
    nz_check = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcond)), 0);
    if (nz_check) {
      int16x8_t vtmp = vqaddq_s16(v_abs, vround);

      int16x8_t vtmp2;
      if (qm_ptr == NULL) {
        vtmp2 = vsraq_n_s16(vtmp, vqdmulhq_s16(vtmp, vquant), 1);
      } else {
        vtmp2 = QM_MULL_SHIFT(vtmp, vwt);
        vtmp2 = vaddq_s16(vtmp2, vtmp);
      }

      vtmp2 = vshrq_n_s16(vqdmulhq_s16(vtmp2, vquant_shift), 1);
      int16x8_t vdest = vsubq_s16(veorq_s16(vtmp2, v_coeff_sign), v_coeff_sign);
      int16x8_t coeff_nz_mask =
          vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&qcoeff_ptr[i]));
      store_s16q_to_tran_low(&qcoeff_ptr[i], coeff_nz_mask);

      if (iqm_ptr != NULL) {
        viwt = vmovl_u8(vld1_u8(&iqm_ptr[i]));
        vdequant = QM_MULL_SHIFT(vdequant, viwt);
      }
      int16x8_t v_deq_abs = vmulq_s16(vtmp2, vdequant);
      vdest = vsubq_s16(veorq_s16(v_deq_abs, v_coeff_sign), v_coeff_sign);
      coeff_nz_mask =
          vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&dqcoeff_ptr[i]));
      store_s16q_to_tran_low(&dqcoeff_ptr[i], coeff_nz_mask);

      uint16x8_t vtmp_mask = vcgtq_s16(vtmp2, zero);
      const uint16x8_t v_nz_mask = vandq_u16(vtmp_mask, vcond);
      int16x8_t v_iscan = vld1q_s16(&iscan[i]);
      vcond = vandq_u16(v_nz_mask, vcgtq_s16(v_iscan, v_eobmax_76543210));
      v_eobmax_76543210 = vbslq_s16(vcond, v_iscan, v_eobmax_76543210);
    }
  }
  *eob_ptr = get_max_eob(v_eobmax_76543210);
}

static void aom_quantize_b_helper_32x32_neon(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan, const qm_val_t *qm_ptr,
    const qm_val_t *iqm_ptr) {
  (void)scan;

  uint16x8_t vwt, viwt;
  const int log_scale = 1;
  const int zbins[2] = { ROUND_POWER_OF_TWO(zbin_ptr[0], log_scale),
                         ROUND_POWER_OF_TWO(zbin_ptr[1], log_scale) };

  memset(qcoeff_ptr, 0, n_coeffs * sizeof(*qcoeff_ptr));
  memset(dqcoeff_ptr, 0, n_coeffs * sizeof(*dqcoeff_ptr));

  const int16x8_t zero = vdupq_n_s16(0);
  int16x8_t v_eobmax_76543210 = vreinterpretq_s16_u16(vceqq_s16(zero, zero));
  const int16x8_t v_log_scale = v_eobmax_76543210;

  int16x8_t vzbins = vdupq_n_s16(zbins[1]),
            vround = vdupq_n_s16(ROUND_POWER_OF_TWO(round_ptr[1], log_scale));
  int16x8_t vdequant = vdupq_n_s16(dequant_ptr[1]);
  int16x8_t vquant = vdupq_n_s16(quant_ptr[1]);
  int16x8_t vquant_shift = vdupq_n_s16(quant_shift_ptr[1]);

  int16x8_t v_coeff = load_tran_low_to_s16q(&coeff_ptr[0]);
  int16x8_t v_coeff_sign = vshrq_n_s16(v_coeff, 15);
  int16x8_t v_abs = vabsq_s16(v_coeff);
  vzbins = vsetq_lane_s16(zbins[0], vzbins, 0);
  uint16x8_t vcond;
  if (qm_ptr == NULL) {
    vcond = vcgeq_s16(v_abs, vzbins);
  } else {
    vwt = vmovl_u8(vld1_u8(&qm_ptr[0]));
    vcond = vcgeq_s16(QM_MULL_SHIFT(v_abs, vwt), vzbins);
  }
  uint64_t nz_check = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcond)), 0);
  if (nz_check) {
    vround =
        vsetq_lane_s16(ROUND_POWER_OF_TWO(round_ptr[0], log_scale), vround, 0);
    vquant = vsetq_lane_s16(quant_ptr[0], vquant, 0);
    vdequant = vsetq_lane_s16(dequant_ptr[0], vdequant, 0);
    vquant_shift = vsetq_lane_s16(quant_shift_ptr[0], vquant_shift, 0);

    int16x8_t vtmp = vqaddq_s16(v_abs, vround);

    int16x8_t vtmp2;
    if (qm_ptr == NULL) {
      vtmp2 = vsraq_n_s16(vtmp, vqdmulhq_s16(vtmp, vquant), 1);
    } else {
      vtmp2 = QM_MULL_SHIFT(vtmp, vwt);
      vtmp2 = vaddq_s16(vtmp2, vtmp);
    }

    vtmp2 = vqdmulhq_s16(vtmp2, vquant_shift);
    int16x8_t vdest = vsubq_s16(veorq_s16(vtmp2, v_coeff_sign), v_coeff_sign);
    int16x8_t coeff_nz_mask =
        vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&qcoeff_ptr[0]));
    store_s16q_to_tran_low(&qcoeff_ptr[0], coeff_nz_mask);

    if (iqm_ptr != NULL) {
      viwt = vmovl_u8(vld1_u8(&iqm_ptr[0]));
      vdequant = QM_MULL_SHIFT(vdequant, viwt);
    }
    int16x8_t v_deq_abs = vreinterpretq_s16_u16(vshlq_u16(
        vreinterpretq_u16_s16(vmulq_s16(vtmp2, vdequant)), v_log_scale));
    vdest = vsubq_s16(veorq_s16(v_deq_abs, v_coeff_sign), v_coeff_sign);
    coeff_nz_mask =
        vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&dqcoeff_ptr[0]));
    store_s16q_to_tran_low(&dqcoeff_ptr[0], coeff_nz_mask);

    vzbins = vsetq_lane_s16(zbins[1], vzbins, 0);
    vround =
        vsetq_lane_s16(ROUND_POWER_OF_TWO(round_ptr[1], log_scale), vround, 0);
    vquant = vsetq_lane_s16(quant_ptr[1], vquant, 0);
    vdequant = vsetq_lane_s16(dequant_ptr[1], vdequant, 0);
    vquant_shift = vsetq_lane_s16(quant_shift_ptr[1], vquant_shift, 0);

    uint16x8_t vtmp_mask = vcgtq_s16(vtmp2, zero);
    const uint16x8_t v_nz_mask = vandq_u16(vtmp_mask, vcond);
    int16x8_t v_iscan = vld1q_s16(&iscan[0]);
    vcond = vandq_u16(v_nz_mask, vcgtq_s16(v_iscan, v_eobmax_76543210));
    v_eobmax_76543210 = vbslq_s16(vcond, v_iscan, v_eobmax_76543210);
  }
  vzbins = vsetq_lane_s16(zbins[1], vzbins, 0);

  for (int i = 8; i < n_coeffs; i += 8) {
    v_coeff = load_tran_low_to_s16q(&coeff_ptr[i]);
    v_coeff_sign = vshrq_n_s16(v_coeff, 15);
    v_abs = vabsq_s16(v_coeff);

    if (qm_ptr == NULL) {
      vcond = vcgeq_s16(v_abs, vzbins);
    } else {
      vwt = vmovl_u8(vld1_u8(&qm_ptr[i]));
      vcond = vcgeq_s16(QM_MULL_SHIFT(v_abs, vwt), vzbins);
    }
    nz_check = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcond)), 0);
    if (nz_check) {
      int16x8_t vtmp = vqaddq_s16(v_abs, vround);

      int16x8_t vtmp2;
      if (qm_ptr == NULL) {
        vtmp2 = vsraq_n_s16(vtmp, vqdmulhq_s16(vtmp, vquant), 1);
      } else {
        vtmp2 = QM_MULL_SHIFT(vtmp, vwt);
        vtmp2 = vaddq_s16(vtmp2, vtmp);
      }
      vtmp2 = vqdmulhq_s16(vtmp2, vquant_shift);

      int16x8_t vdest = vsubq_s16(veorq_s16(vtmp2, v_coeff_sign), v_coeff_sign);
      int16x8_t coeff_nz_mask =
          vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&qcoeff_ptr[i]));
      store_s16q_to_tran_low(&qcoeff_ptr[i], coeff_nz_mask);

      if (iqm_ptr != NULL) {
        viwt = vmovl_u8(vld1_u8(&iqm_ptr[i]));
        vdequant = QM_MULL_SHIFT(vdequant, viwt);
      }
      int16x8_t v_deq_abs = vreinterpretq_s16_u16(vshlq_u16(
          vreinterpretq_u16_s16(vmulq_s16(vtmp2, vdequant)), v_log_scale));
      vdest = vsubq_s16(veorq_s16(v_deq_abs, v_coeff_sign), v_coeff_sign);
      coeff_nz_mask =
          vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&dqcoeff_ptr[i]));
      store_s16q_to_tran_low(&dqcoeff_ptr[i], coeff_nz_mask);

      uint16x8_t vtmp_mask = vcgtq_s16(vtmp2, zero);
      const uint16x8_t v_nz_mask = vandq_u16(vtmp_mask, vcond);
      int16x8_t v_iscan = vld1q_s16(&iscan[i]);
      vcond = vandq_u16(v_nz_mask, vcgtq_s16(v_iscan, v_eobmax_76543210));
      v_eobmax_76543210 = vbslq_s16(vcond, v_iscan, v_eobmax_76543210);
    }
  }
  *eob_ptr = get_max_eob(v_eobmax_76543210);
}

static void aom_quantize_b_helper_64x64_neon(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan, const qm_val_t *qm_ptr,
    const qm_val_t *iqm_ptr) {
  (void)scan;

  uint16x8_t vwt, viwt;
  const int log_scale = 2;
  const int16x8_t v_log_scale =
      vreinterpretq_s16_s64(vdupq_n_s64(0xFFFEFFFEFFFEFFFE));

  const int zbins[2] = { ROUND_POWER_OF_TWO(zbin_ptr[0], log_scale),
                         ROUND_POWER_OF_TWO(zbin_ptr[1], log_scale) };

  memset(qcoeff_ptr, 0, n_coeffs * sizeof(*qcoeff_ptr));
  memset(dqcoeff_ptr, 0, n_coeffs * sizeof(*dqcoeff_ptr));

  const int16x8_t zero = vdupq_n_s16(0);
  int16x8_t v_eobmax_76543210 = vreinterpretq_s16_u16(vceqq_s16(zero, zero));
  int16x8_t v_ones = vnegq_s16(v_eobmax_76543210);

  int16x8_t vzbins = vdupq_n_s16(zbins[1]),
            vround = vdupq_n_s16(ROUND_POWER_OF_TWO(round_ptr[1], log_scale));
  int16x8_t vdequant = vdupq_n_s16(dequant_ptr[1]);
  int16x8_t vquant = vdupq_n_s16(quant_ptr[1]);
  int16x8_t vquant_shift = vdupq_n_s16(quant_shift_ptr[1]);

  int16x8_t v_coeff = load_tran_low_to_s16q(&coeff_ptr[0]);
  int16x8_t v_coeff_sign = vshrq_n_s16(v_coeff, 15);
  int16x8_t v_abs = vabsq_s16(v_coeff);
  vzbins = vsetq_lane_s16(zbins[0], vzbins, 0);
  uint16x8_t vcond;
  if (qm_ptr == NULL) {
    vcond = vcgeq_s16(v_abs, vzbins);
  } else {
    vwt = vmovl_u8(vld1_u8(&qm_ptr[0]));
    vcond = vcgeq_s16(QM_MULL_SHIFT(v_abs, vwt), vzbins);
  }
  uint64_t nz_check = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcond)), 0);
  if (nz_check) {
    vround =
        vsetq_lane_s16(ROUND_POWER_OF_TWO(round_ptr[0], log_scale), vround, 0);
    vquant = vsetq_lane_s16(quant_ptr[0], vquant, 0);
    vdequant = vsetq_lane_s16(dequant_ptr[0], vdequant, 0);
    vquant_shift = vsetq_lane_s16(quant_shift_ptr[0], vquant_shift, 0);
    int16x8_t vtmp = vqaddq_s16(v_abs, vround);

    int16x8_t vtmp2;
    if (qm_ptr == NULL) {
      vtmp2 = vsraq_n_s16(vtmp, vqdmulhq_s16(vtmp, vquant), 1);
    } else {
      vtmp2 = QM_MULL_SHIFT(vtmp, vwt);
      vtmp2 = vaddq_s16(vtmp2, vtmp);
    }

    int16x8_t ones =
        vandq_s16(vshrq_n_s16(vmulq_s16(vtmp2, vquant_shift), 14), v_ones);
    vtmp2 =
        vaddq_s16(vshlq_s16(vqdmulhq_s16(vtmp2, vquant_shift), v_ones), ones);
    int16x8_t vdest = vsubq_s16(veorq_s16(vtmp2, v_coeff_sign), v_coeff_sign);
    int16x8_t coeff_nz_mask =
        vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&qcoeff_ptr[0]));
    store_s16q_to_tran_low(&qcoeff_ptr[0], coeff_nz_mask);

    if (iqm_ptr != NULL) {
      viwt = vmovl_u8(vld1_u8(&iqm_ptr[0]));
      vdequant = QM_MULL_SHIFT(vdequant, viwt);
    }
    int16x8_t v_deq_abs = vreinterpretq_s16_u16(vshlq_u16(
        vreinterpretq_u16_s16(vmulq_s16(vtmp2, vdequant)), v_log_scale));
    v_deq_abs =
        vorrq_s16(vshlq_n_s16(vqdmulhq_s16(vtmp2, vdequant), 13), v_deq_abs);
    vdest = vsubq_s16(veorq_s16(v_deq_abs, v_coeff_sign), v_coeff_sign);
    coeff_nz_mask =
        vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&dqcoeff_ptr[0]));
    store_s16q_to_tran_low(&dqcoeff_ptr[0], coeff_nz_mask);

    vround =
        vsetq_lane_s16(ROUND_POWER_OF_TWO(round_ptr[1], log_scale), vround, 0);
    vquant = vsetq_lane_s16(quant_ptr[1], vquant, 0);
    vdequant = vsetq_lane_s16(dequant_ptr[1], vdequant, 0);
    vquant_shift = vsetq_lane_s16(quant_shift_ptr[1], vquant_shift, 0);

    uint16x8_t vtmp_mask = vcgtq_s16(vtmp2, zero);
    const uint16x8_t v_nz_mask = vandq_u16(vtmp_mask, vcond);
    int16x8_t v_iscan = vld1q_s16(&iscan[0]);
    vcond = vandq_u16(v_nz_mask, vcgtq_s16(v_iscan, v_eobmax_76543210));
    v_eobmax_76543210 = vbslq_s16(vcond, v_iscan, v_eobmax_76543210);
  }
  vzbins = vsetq_lane_s16(zbins[1], vzbins, 0);

  for (int i = 8; i < n_coeffs; i += 8) {
    v_coeff = load_tran_low_to_s16q(&coeff_ptr[i]);
    v_coeff_sign = vshrq_n_s16(v_coeff, 15);
    v_abs = vabsq_s16(v_coeff);

    if (qm_ptr == NULL) {
      vcond = vcgeq_s16(v_abs, vzbins);
    } else {
      vwt = vmovl_u8(vld1_u8(&qm_ptr[i]));
      vcond = vcgeq_s16(QM_MULL_SHIFT(v_abs, vwt), vzbins);
    }
    nz_check = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcond)), 0);
    if (nz_check) {
      int16x8_t vtmp = vqaddq_s16(v_abs, vround);

      int16x8_t vtmp2;
      if (qm_ptr == NULL) {
        vtmp2 = vsraq_n_s16(vtmp, vqdmulhq_s16(vtmp, vquant), 1);
      } else {
        vtmp2 = QM_MULL_SHIFT(vtmp, vwt);
        vtmp2 = vaddq_s16(vtmp2, vtmp);
      }

      int16x8_t ones =
          vandq_s16(vshrq_n_s16(vmulq_s16(vtmp2, vquant_shift), 14), v_ones);
      vtmp2 =
          vaddq_s16(vshlq_s16(vqdmulhq_s16(vtmp2, vquant_shift), v_ones), ones);
      int16x8_t vdest = vsubq_s16(veorq_s16(vtmp2, v_coeff_sign), v_coeff_sign);
      int16x8_t coeff_nz_mask =
          vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&qcoeff_ptr[i]));
      store_s16q_to_tran_low(&qcoeff_ptr[i], coeff_nz_mask);

      if (iqm_ptr != NULL) {
        viwt = vmovl_u8(vld1_u8(&iqm_ptr[i]));
        vdequant = QM_MULL_SHIFT(vdequant, viwt);
      }
      int16x8_t v_deq_abs = vreinterpretq_s16_u16(vshlq_u16(
          vreinterpretq_u16_s16(vmulq_s16(vtmp2, vdequant)), v_log_scale));
      v_deq_abs =
          vorrq_s16(vshlq_n_s16(vqdmulhq_s16(vtmp2, vdequant), 13), v_deq_abs);
      vdest = vsubq_s16(veorq_s16(v_deq_abs, v_coeff_sign), v_coeff_sign);
      coeff_nz_mask =
          vbslq_s16(vcond, vdest, load_tran_low_to_s16q(&dqcoeff_ptr[i]));
      store_s16q_to_tran_low(&dqcoeff_ptr[i], coeff_nz_mask);

      uint16x8_t vtmp_mask = vcgtq_s16(vtmp2, zero);
      const uint16x8_t v_nz_mask = vandq_u16(vtmp_mask, vcond);
      int16x8_t v_iscan = vld1q_s16(&iscan[i]);
      vcond = vandq_u16(v_nz_mask, vcgtq_s16(v_iscan, v_eobmax_76543210));
      v_eobmax_76543210 = vbslq_s16(vcond, v_iscan, v_eobmax_76543210);
    }
  }
  *eob_ptr = get_max_eob(v_eobmax_76543210);
}

void aom_quantize_b_helper_neon(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *scan, const int16_t *iscan, const qm_val_t *qm_ptr,
    const qm_val_t *iqm_ptr, const int log_scale) {
  switch (log_scale) {  // log_scale for AV1 encoder can be only 0, 1, 2
    case 0:
      aom_quantize_b_helper_16x16_neon(coeff_ptr, n_coeffs, zbin_ptr, round_ptr,
                                       quant_ptr, quant_shift_ptr, qcoeff_ptr,
                                       dqcoeff_ptr, dequant_ptr, eob_ptr, scan,
                                       iscan, qm_ptr, iqm_ptr);
      break;
    case 1:
      aom_quantize_b_helper_32x32_neon(coeff_ptr, n_coeffs, zbin_ptr, round_ptr,
                                       quant_ptr, quant_shift_ptr, qcoeff_ptr,
                                       dqcoeff_ptr, dequant_ptr, eob_ptr, scan,
                                       iscan, qm_ptr, iqm_ptr);
      break;
    case 2:
      aom_quantize_b_helper_64x64_neon(coeff_ptr, n_coeffs, zbin_ptr, round_ptr,
                                       quant_ptr, quant_shift_ptr, qcoeff_ptr,
                                       dqcoeff_ptr, dequant_ptr, eob_ptr, scan,
                                       iscan, qm_ptr, iqm_ptr);
      break;
  }
}

// Returns a zero-mask (0xFFFF for quantized zero lanes, 0x0000 otherwise).
static inline uint16x8_t quantize_b_logscale1_8(
    int16x8_t coeff, int16x8_t abs, uint16x8_t cond, int16x8_t round,
    int16x8_t dequant, int16x8_t quant, int16x8_t quant_shift,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr) {
  const int16x8_t zero = vdupq_n_s16(0);

  int16x8_t coeff_sign = vreinterpretq_s16_u16(vcltq_s16(coeff, zero));

  int16x8_t tmp = vqaddq_s16(abs, round);
  tmp = vsraq_n_s16(tmp, vqdmulhq_s16(tmp, quant), 1);
  tmp = vqdmulhq_s16(tmp, quant_shift);
  tmp = vandq_s16(tmp, vreinterpretq_s16_u16(cond));

  const int16x8_t qcoeff = vsubq_s16(veorq_s16(tmp, coeff_sign), coeff_sign);
  store_s16q_to_tran_low(qcoeff_ptr, qcoeff);

  // Shift by log_scale = 1.
  const int16x8_t abs_dqcoeff = vreinterpretq_s16_u16(vhaddq_u16(
      vreinterpretq_u16_s16(vmulq_s16(tmp, dequant)), vdupq_n_u16(0)));
  const int16x8_t dqcoeff =
      vsubq_s16(veorq_s16(abs_dqcoeff, coeff_sign), coeff_sign);
  store_s16q_to_tran_low(dqcoeff_ptr, dqcoeff);

  return vcleq_s16(tmp, zero);
}

// Returns a zero-mask (0xFFFF for quantized zero lanes, 0x0000 otherwise).
static inline uint16x8_t quantize_b_logscale2_8(
    int16x8_t coeff, int16x8_t abs, uint16x8_t cond, int16x8_t round,
    int16x8_t dequant, int16x8_t quant, int16x8_t quant_shift,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr) {
  const int16x8_t zero = vdupq_n_s16(0);
  const int16x8_t one = vdupq_n_s16(1);

  int16x8_t coeff_sign = vreinterpretq_s16_u16(vcltq_s16(coeff, zero));

  int16x8_t tmp = vqaddq_s16(abs, round);
  tmp = vsraq_n_s16(tmp, vqdmulhq_s16(tmp, quant), 1);
  int16x8_t ones = vandq_s16(vshrq_n_s16(vmulq_s16(tmp, quant_shift), 14), one);
  tmp = vqdmulhq_s16(tmp, quant_shift);
  tmp = vaddq_s16(vshlq_s16(tmp, one), ones);
  tmp = vandq_s16(tmp, vreinterpretq_s16_u16(cond));

  const int16x8_t qcoeff = vsubq_s16(veorq_s16(tmp, coeff_sign), coeff_sign);
  store_s16q_to_tran_low(qcoeff_ptr, qcoeff);

  // Shift right by log_scale = 2.
  const int16x8_t dqcoeff_low = vreinterpretq_s16_u16(
      vshrq_n_u16(vreinterpretq_u16_s16(vmulq_s16(tmp, dequant)), 2));
  const int16x8_t abs_dqcoeff =
      vorrq_s16(vshlq_n_s16(vqdmulhq_s16(tmp, dequant), 13), dqcoeff_low);
  const int16x8_t dqcoeff =
      vsubq_s16(veorq_s16(abs_dqcoeff, coeff_sign), coeff_sign);
  store_s16q_to_tran_low(dqcoeff_ptr, dqcoeff);

  return vcleq_s16(tmp, zero);
}

static AOM_FORCE_INLINE uint16x8_t quantize_b_logscale_8(
    int16x8_t coeff, int16x8_t abs, uint16x8_t cond, int16x8_t round,
    int16x8_t dequant, int16x8_t quant, int16x8_t quant_shift,
    tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr, int log_scale) {
  if (log_scale == 1) {
    return quantize_b_logscale1_8(coeff, abs, cond, round, dequant, quant,
                                  quant_shift, qcoeff_ptr, dqcoeff_ptr);
  }
  assert(log_scale == 2);
  return quantize_b_logscale2_8(coeff, abs, cond, round, dequant, quant,
                                quant_shift, qcoeff_ptr, dqcoeff_ptr);
}

static AOM_FORCE_INLINE void quantize_b_no_qmatrix_neon(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *iscan, int log_scale) {
  assert(n_coeffs > 16 && (n_coeffs & 15) == 0);
  assert(log_scale == 1 || log_scale == 2);

  const int16x8_t v_zbins_raw = vld1q_s16(zbin_ptr);
  const int16x8_t v_zbins0 = (log_scale == 1) ? vrshrq_n_s16(v_zbins_raw, 1)
                                              : vrshrq_n_s16(v_zbins_raw, 2);
  const int16x8_t v_zbins = vdupq_lane_s16(vget_low_s16(v_zbins0), 1);

  intptr_t non_zero_count = n_coeffs;
  do {
    const int16x8_t v_coeff_a =
        load_tran_low_to_s16q(coeff_ptr + non_zero_count - 8);
    const int16x8_t v_coeff_b =
        load_tran_low_to_s16q(coeff_ptr + non_zero_count - 16);
    const uint16x8_t v_mask_a = vcgeq_s16(vabsq_s16(v_coeff_a), v_zbins);
    const uint16x8_t v_mask_b = vcgeq_s16(vabsq_s16(v_coeff_b), v_zbins);
    if (mask_nonzero_u16(vorrq_u16(v_mask_a, v_mask_b))) {
      break;
    }
    non_zero_count -= 16;
    store_zero_8_tran_low(qcoeff_ptr + non_zero_count);
    store_zero_8_tran_low(qcoeff_ptr + non_zero_count + 8);
    store_zero_8_tran_low(dqcoeff_ptr + non_zero_count);
    store_zero_8_tran_low(dqcoeff_ptr + non_zero_count + 8);
  } while (non_zero_count != 16);

  const int16x8_t v_coeff0 = load_tran_low_to_s16q(coeff_ptr);
  const int16x8_t v_coeff1 = load_tran_low_to_s16q(coeff_ptr + 8);
  const int16x8_t v_abs0 = vabsq_s16(v_coeff0);
  const int16x8_t v_abs1 = vabsq_s16(v_coeff1);
  const uint16x8_t v_cond0 = vcgeq_s16(v_abs0, v_zbins0);
  const uint16x8_t v_cond1 = vcgeq_s16(v_abs1, v_zbins);

  uint64_t m0, m1;
  mask_nonzero_pair_u16(v_cond0, v_cond1, &m0, &m1);
  if ((m0 | m1) == 0 && non_zero_count == 16) {
    store_zero_8_tran_low(qcoeff_ptr);
    store_zero_8_tran_low(qcoeff_ptr + 8);
    store_zero_8_tran_low(dqcoeff_ptr);
    store_zero_8_tran_low(dqcoeff_ptr + 8);
    *eob_ptr = 0;
    return;
  }

  const int16x8_t v_quant0 = vld1q_s16(quant_ptr);
  const int16x8_t v_dequant0 = vld1q_s16(dequant_ptr);
  const int16x8_t v_quant_shift0 = vld1q_s16(quant_shift_ptr);
  const int16x8_t v_round_raw = vld1q_s16(round_ptr);
  const int16x8_t v_round0 = (log_scale == 1) ? vrshrq_n_s16(v_round_raw, 1)
                                              : vrshrq_n_s16(v_round_raw, 2);
  const int16x8_t v_quant = vdupq_lane_s16(vget_low_s16(v_quant0), 1);
  const int16x8_t v_dequant = vdupq_lane_s16(vget_low_s16(v_dequant0), 1);
  const int16x8_t v_quant_shift =
      vdupq_lane_s16(vget_low_s16(v_quant_shift0), 1);
  const int16x8_t v_round = vdupq_lane_s16(vget_low_s16(v_round0), 1);

  int16x8_t v_eobmax_76543210;
  if ((m0 | m1) != 0) {
    if (m0 != 0) {
      const uint16x8_t v_zero_mask0 = quantize_b_logscale_8(
          v_coeff0, v_abs0, v_cond0, v_round0, v_dequant0, v_quant0,
          v_quant_shift0, qcoeff_ptr, dqcoeff_ptr, log_scale);
      v_eobmax_76543210 =
          vorrq_s16(vld1q_s16(iscan), vreinterpretq_s16_u16(v_zero_mask0));
      if (m1 != 0) {
        const uint16x8_t v_zero_mask1 = quantize_b_logscale_8(
            v_coeff1, v_abs1, v_cond1, v_round, v_dequant, v_quant,
            v_quant_shift, qcoeff_ptr + 8, dqcoeff_ptr + 8, log_scale);
        v_eobmax_76543210 =
            get_max_lane_eob_zmask(iscan + 8, v_eobmax_76543210, v_zero_mask1);
      } else {
        store_zero_8_tran_low(qcoeff_ptr + 8);
        store_zero_8_tran_low(dqcoeff_ptr + 8);
      }
    } else {
      store_zero_8_tran_low(qcoeff_ptr);
      store_zero_8_tran_low(dqcoeff_ptr);
      const uint16x8_t v_zero_mask1 = quantize_b_logscale_8(
          v_coeff1, v_abs1, v_cond1, v_round, v_dequant, v_quant, v_quant_shift,
          qcoeff_ptr + 8, dqcoeff_ptr + 8, log_scale);
      v_eobmax_76543210 =
          vorrq_s16(vld1q_s16(iscan + 8), vreinterpretq_s16_u16(v_zero_mask1));
    }
    if (non_zero_count == 16) {
      *eob_ptr = get_max_eob(v_eobmax_76543210);
      return;
    }
  } else {
    store_zero_8_tran_low(qcoeff_ptr);
    store_zero_8_tran_low(qcoeff_ptr + 8);
    store_zero_8_tran_low(dqcoeff_ptr);
    store_zero_8_tran_low(dqcoeff_ptr + 8);
    v_eobmax_76543210 = vdupq_n_s16(-1);
  }

  const tran_low_t *const coeff_end = coeff_ptr + non_zero_count;
  coeff_ptr += 16;
  qcoeff_ptr += 16;
  dqcoeff_ptr += 16;
  iscan += 16;
  do {
    const int16x8_t v_c0 = load_tran_low_to_s16q(coeff_ptr);
    const int16x8_t v_c1 = load_tran_low_to_s16q(coeff_ptr + 8);
    const int16x8_t v_a0 = vabsq_s16(v_c0);
    const int16x8_t v_a1 = vabsq_s16(v_c1);
    const uint16x8_t v_m0 = vcgeq_s16(v_a0, v_zbins);
    const uint16x8_t v_m1 = vcgeq_s16(v_a1, v_zbins);
    uint64_t l_m0, l_m1;
    mask_nonzero_pair_u16(v_m0, v_m1, &l_m0, &l_m1);

    if ((l_m0 | l_m1) != 0) {
      if (l_m0 != 0) {
        const uint16x8_t v_zero_mask0 = quantize_b_logscale_8(
            v_c0, v_a0, v_m0, v_round, v_dequant, v_quant, v_quant_shift,
            qcoeff_ptr, dqcoeff_ptr, log_scale);
        if (l_m1 != 0) {
          const uint16x8_t v_zero_mask1 = quantize_b_logscale_8(
              v_c1, v_a1, v_m1, v_round, v_dequant, v_quant, v_quant_shift,
              qcoeff_ptr + 8, dqcoeff_ptr + 8, log_scale);
          const int16x8_t v_nz_iscan0 =
              vorrq_s16(vld1q_s16(iscan), vreinterpretq_s16_u16(v_zero_mask0));
          const int16x8_t v_nz_iscan1 = vorrq_s16(
              vld1q_s16(iscan + 8), vreinterpretq_s16_u16(v_zero_mask1));
          v_eobmax_76543210 =
              vmaxq_s16(v_eobmax_76543210, vmaxq_s16(v_nz_iscan0, v_nz_iscan1));
        } else {
          v_eobmax_76543210 =
              get_max_lane_eob_zmask(iscan, v_eobmax_76543210, v_zero_mask0);
          store_zero_8_tran_low(qcoeff_ptr + 8);
          store_zero_8_tran_low(dqcoeff_ptr + 8);
        }
      } else {
        store_zero_8_tran_low(qcoeff_ptr);
        store_zero_8_tran_low(dqcoeff_ptr);
        const uint16x8_t v_zero_mask1 = quantize_b_logscale_8(
            v_c1, v_a1, v_m1, v_round, v_dequant, v_quant, v_quant_shift,
            qcoeff_ptr + 8, dqcoeff_ptr + 8, log_scale);
        v_eobmax_76543210 =
            get_max_lane_eob_zmask(iscan + 8, v_eobmax_76543210, v_zero_mask1);
      }
    } else {
      store_zero_8_tran_low(qcoeff_ptr);
      store_zero_8_tran_low(qcoeff_ptr + 8);
      store_zero_8_tran_low(dqcoeff_ptr);
      store_zero_8_tran_low(dqcoeff_ptr + 8);
    }
    coeff_ptr += 16;
    qcoeff_ptr += 16;
    dqcoeff_ptr += 16;
    iscan += 16;
  } while (coeff_ptr != coeff_end);
  *eob_ptr = get_max_eob(v_eobmax_76543210);
}

void aom_quantize_b_32x32_neon(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                               const int16_t *zbin_ptr,
                               const int16_t *round_ptr,
                               const int16_t *quant_ptr,
                               const int16_t *quant_shift_ptr,
                               tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
                               const int16_t *dequant_ptr, uint16_t *eob_ptr,
                               const int16_t *scan, const int16_t *iscan) {
  (void)scan;
  quantize_b_no_qmatrix_neon(coeff_ptr, n_coeffs, zbin_ptr, round_ptr,
                             quant_ptr, quant_shift_ptr, qcoeff_ptr,
                             dqcoeff_ptr, dequant_ptr, eob_ptr, iscan, 1);
}

void aom_quantize_b_64x64_neon(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                               const int16_t *zbin_ptr,
                               const int16_t *round_ptr,
                               const int16_t *quant_ptr,
                               const int16_t *quant_shift_ptr,
                               tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
                               const int16_t *dequant_ptr, uint16_t *eob_ptr,
                               const int16_t *scan, const int16_t *iscan) {
  (void)scan;
  quantize_b_no_qmatrix_neon(coeff_ptr, n_coeffs, zbin_ptr, round_ptr,
                             quant_ptr, quant_shift_ptr, qcoeff_ptr,
                             dqcoeff_ptr, dequant_ptr, eob_ptr, iscan, 2);
}

static AOM_FORCE_INLINE int mask_any_nonzero_u32(uint32x4_t m0, uint32x4_t m1) {
  const uint32x4_t any = vorrq_u32(m0, m1);
#if AOM_ARCH_AARCH64
  return vmaxvq_u32(any) != 0;
#else
  const uint64x2_t u64 = vreinterpretq_u64_u32(any);
  return (vgetq_lane_u64(u64, 0) | vgetq_lane_u64(u64, 1)) != 0;
#endif
}

static AOM_FORCE_INLINE int16x8_t update_qm_eob(const int16_t *iscan_ptr,
                                                int16x8_t v_eobmax,
                                                uint32x4_t nz_mask0,
                                                uint32x4_t nz_mask1) {
#if AOM_ARCH_AARCH64
  const uint16x8_t v_nz_mask = vuzp1q_u16(vreinterpretq_u16_u32(nz_mask0),
                                          vreinterpretq_u16_u32(nz_mask1));
#else
  const uint16x8_t v_nz_mask =
      vcombine_u16(vmovn_u32(nz_mask0), vmovn_u32(nz_mask1));
#endif
  return get_max_lane_eob(iscan_ptr, v_eobmax, v_nz_mask);
}

static AOM_FORCE_INLINE int16x8_t quantize_fp_qm_8_neon(
    const tran_low_t *coeff_ptr, const int16_t *iscan_ptr,
    const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, int32x4_t v_thr0, int32x4_t v_thr1,
    int32x4_t v_round0, int32x4_t v_round1, int32x4_t v_quant0,
    int32x4_t v_quant1, int32x4_t v_dequant0, int32x4_t v_dequant1,
    int32x4_t v_log_scale, int32x4_t v_neg_log_scale, int16x8_t v_eobmax) {
  const int32x4_t v_coeff0 = vld1q_s32(coeff_ptr);
  const int32x4_t v_coeff1 = vld1q_s32(coeff_ptr + 4);
  const int32x4_t v_abs0 = vabsq_s32(v_coeff0);
  const int32x4_t v_abs1 = vabsq_s32(v_coeff1);
  const uint16x8_t v_wt_u16 = vmovl_u8(vld1_u8(qm_ptr));
  const int32x4_t v_wt0 =
      vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v_wt_u16)));
  const int32x4_t v_wt1 =
      vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v_wt_u16)));
  const uint32x4_t v_mask0 = vcgeq_s32(vmulq_s32(v_abs0, v_wt0), v_thr0);
  const uint32x4_t v_mask1 = vcgeq_s32(vmulq_s32(v_abs1, v_wt1), v_thr1);

  if (mask_any_nonzero_u32(v_mask0, v_mask1)) {
    const int32x4_t v_zero = vdupq_n_s32(0);
    const int32x4_t v_max_s16 = vdupq_n_s32(INT16_MAX);
    const int32x4_t v_sign0 = vshrq_n_s32(v_coeff0, 31);
    const int32x4_t v_sign1 = vshrq_n_s32(v_coeff1, 31);
    const int32x4_t v_tmp0 =
        vandq_s32(vminq_s32(vaddq_s32(v_abs0, v_round0), v_max_s16),
                  vreinterpretq_s32_u32(v_mask0));
    const int32x4_t v_tmp1 =
        vandq_s32(vminq_s32(vaddq_s32(v_abs1, v_round1), v_max_s16),
                  vreinterpretq_s32_u32(v_mask1));
    const int32x4_t v_tmp_wt0 = vmulq_s32(v_tmp0, v_wt0);
    const int32x4_t v_tmp_wt1 = vmulq_s32(v_tmp1, v_wt1);
    const int32x4_t v_abs_q0 = vshrq_n_s32(
        vqdmulhq_s32(vshlq_s32(v_tmp_wt0, v_log_scale), v_quant0), AOM_QM_BITS);
    const int32x4_t v_abs_q1 = vshrq_n_s32(
        vqdmulhq_s32(vshlq_s32(v_tmp_wt1, v_log_scale), v_quant1), AOM_QM_BITS);

    const uint16x8_t v_iwt_u16 = vmovl_u8(vld1_u8(iqm_ptr));
    const int32x4_t v_iwt0 =
        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v_iwt_u16)));
    const int32x4_t v_iwt1 =
        vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v_iwt_u16)));
    const int32x4_t v_dq_rnd = vdupq_n_s32(1 << (AOM_QM_BITS - 1));
    const int32x4_t v_dq0 =
        vshrq_n_s32(vmlaq_s32(v_dq_rnd, v_dequant0, v_iwt0), AOM_QM_BITS);
    const int32x4_t v_dq1 =
        vshrq_n_s32(vmlaq_s32(v_dq_rnd, v_dequant1, v_iwt1), AOM_QM_BITS);
    const int32x4_t v_abs_dq0 =
        vshlq_s32(vmulq_s32(v_abs_q0, v_dq0), v_neg_log_scale);
    const int32x4_t v_abs_dq1 =
        vshlq_s32(vmulq_s32(v_abs_q1, v_dq1), v_neg_log_scale);

    const int32x4_t v_q0 = vsubq_s32(veorq_s32(v_abs_q0, v_sign0), v_sign0);
    const int32x4_t v_q1 = vsubq_s32(veorq_s32(v_abs_q1, v_sign1), v_sign1);
    const int32x4_t v_dq_out0 =
        vsubq_s32(veorq_s32(v_abs_dq0, v_sign0), v_sign0);
    const int32x4_t v_dq_out1 =
        vsubq_s32(veorq_s32(v_abs_dq1, v_sign1), v_sign1);
    vst1q_s32(qcoeff_ptr, v_q0);
    vst1q_s32(qcoeff_ptr + 4, v_q1);
    vst1q_s32(dqcoeff_ptr, v_dq_out0);
    vst1q_s32(dqcoeff_ptr + 4, v_dq_out1);

    const uint32x4_t v_nz0 = vcgtq_s32(v_abs_q0, v_zero);
    const uint32x4_t v_nz1 = vcgtq_s32(v_abs_q1, v_zero);
    return update_qm_eob(iscan_ptr, v_eobmax, v_nz0, v_nz1);
  }
  const int32x4_t v_zero = vdupq_n_s32(0);
  vst1q_s32(qcoeff_ptr, v_zero);
  vst1q_s32(qcoeff_ptr + 4, v_zero);
  vst1q_s32(dqcoeff_ptr, v_zero);
  vst1q_s32(dqcoeff_ptr + 4, v_zero);
  return v_eobmax;
}

static AOM_FORCE_INLINE int16x8_t quantize_fp_qm_0_8_neon(
    const tran_low_t *coeff_ptr, const int16_t *iscan_ptr,
    const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, int32x4_t v_thr0, int32x4_t v_thr1,
    int16x8_t v_round, int32x4_t v_quant0, int32x4_t v_quant1,
    int16x4_t v_dequant0, int16x8_t v_eobmax, int is_dc) {
  const int32x4_t v_c0 = vld1q_s32(coeff_ptr);
  const int32x4_t v_c1 = vld1q_s32(coeff_ptr + 4);
  const int16x4_t v_abs0 = vqmovn_s32(vqabsq_s32(v_c0));
  const int16x4_t v_abs1 = vqmovn_s32(vqabsq_s32(v_c1));
  const int16x8_t v_wt = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(qm_ptr)));
  const int32x4_t v_prod0 = vmull_s16(v_abs0, vget_low_s16(v_wt));
  const int32x4_t v_prod1 = vmull_s16(v_abs1, vget_high_s16(v_wt));
  const uint32x4_t v_mask0 = vcgeq_s32(v_prod0, v_thr0);
  const uint32x4_t v_mask1 = vcgeq_s32(v_prod1, v_thr1);

  if (mask_any_nonzero_u32(v_mask0, v_mask1)) {
    const int32x4_t v_zero = vdupq_n_s32(0);
    const int16x8_t v_abs = vcombine_s16(v_abs0, v_abs1);
#if AOM_ARCH_AARCH64
    const uint16x8_t v_mask16 = vuzp1q_u16(vreinterpretq_u16_u32(v_mask0),
                                           vreinterpretq_u16_u32(v_mask1));
#else
    const uint16x8_t v_mask16 =
        vcombine_u16(vmovn_u32(v_mask0), vmovn_u32(v_mask1));
#endif
    const int32x4_t v_sign0 = vshrq_n_s32(v_c0, 31);
    const int32x4_t v_sign1 = vshrq_n_s32(v_c1, 31);
    const int16x8_t v_tmp =
        vandq_s16(vqaddq_s16(v_abs, v_round), vreinterpretq_s16_u16(v_mask16));
    const int32x4_t v_tmp_wt0 =
        vmull_s16(vget_low_s16(v_tmp), vget_low_s16(v_wt));
#if AOM_ARCH_AARCH64
    const int32x4_t v_tmp_wt1 = vmull_high_s16(v_tmp, v_wt);
#else
    const int32x4_t v_tmp_wt1 =
        vmull_s16(vget_high_s16(v_tmp), vget_high_s16(v_wt));
#endif
    const int32x4_t v_abs_q0 =
        vshrq_n_s32(vqdmulhq_s32(v_tmp_wt0, v_quant0), AOM_QM_BITS);
    const int32x4_t v_abs_q1 =
        vshrq_n_s32(vqdmulhq_s32(v_tmp_wt1, v_quant1), AOM_QM_BITS);

    const int16x8_t v_iwt = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(iqm_ptr)));
    const int32x4_t v_dq0 =
        vrshrq_n_s32(is_dc ? vmull_s16(v_dequant0, vget_low_s16(v_iwt))
                           : vmull_lane_s16(vget_low_s16(v_iwt), v_dequant0, 1),
                     AOM_QM_BITS);
#if AOM_ARCH_AARCH64
    const int32x4_t v_dq1 =
        vrshrq_n_s32(vmull_high_lane_s16(v_iwt, v_dequant0, 1), AOM_QM_BITS);
#else
    const int32x4_t v_dq1 = vrshrq_n_s32(
        vmull_lane_s16(vget_high_s16(v_iwt), v_dequant0, 1), AOM_QM_BITS);
#endif
    const int32x4_t v_q0 = vsubq_s32(veorq_s32(v_abs_q0, v_sign0), v_sign0);
    const int32x4_t v_q1 = vsubq_s32(veorq_s32(v_abs_q1, v_sign1), v_sign1);
    const int32x4_t v_dq_out0 = vmulq_s32(v_q0, v_dq0);
    const int32x4_t v_dq_out1 = vmulq_s32(v_q1, v_dq1);
    vst1q_s32(qcoeff_ptr, v_q0);
    vst1q_s32(qcoeff_ptr + 4, v_q1);
    vst1q_s32(dqcoeff_ptr, v_dq_out0);
    vst1q_s32(dqcoeff_ptr + 4, v_dq_out1);

    const uint32x4_t v_z0 = vcleq_s32(v_abs_q0, v_zero);
    const uint32x4_t v_z1 = vcleq_s32(v_abs_q1, v_zero);
#if AOM_ARCH_AARCH64
    const uint16x8_t v_zmask =
        vuzp1q_u16(vreinterpretq_u16_u32(v_z0), vreinterpretq_u16_u32(v_z1));
#else
    const uint16x8_t v_zmask = vcombine_u16(vmovn_u32(v_z0), vmovn_u32(v_z1));
#endif
    const int16x8_t v_nz_iscan =
        vorrq_s16(vld1q_s16(iscan_ptr), vreinterpretq_s16_u16(v_zmask));
    return is_dc ? v_nz_iscan : vmaxq_s16(v_eobmax, v_nz_iscan);
  }
  store_zero_8_tran_low(qcoeff_ptr);
  store_zero_8_tran_low(dqcoeff_ptr);
  return is_dc ? vdupq_n_s16(-1) : v_eobmax;
}

// Keep the log_scale > 0 32-bit path out of line to avoid inflating the
// log_scale == 0 path.
static AOM_NOINLINE void quantize_fp_qm_scaled_neon(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *round_ptr,
    const int16_t *quant_ptr, tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
    const int16_t *dequant_ptr, uint16_t *eob_ptr, const int16_t *iscan,
    const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr, int log_scale) {
  assert(log_scale == 1 || log_scale == 2);
  const int thr_shift = AOM_QM_BITS - (1 + log_scale);
  const int32x4_t v_thr_ac = vdupq_n_s32((int32_t)dequant_ptr[1] << thr_shift);
  const int32x4_t v_thr0 =
      vsetq_lane_s32((int32_t)dequant_ptr[0] << thr_shift, v_thr_ac, 0);
  const int32x4_t v_round_ac =
      vdupq_n_s32(ROUND_POWER_OF_TWO(round_ptr[1], log_scale));
  const int32x4_t v_round0 = vsetq_lane_s32(
      ROUND_POWER_OF_TWO(round_ptr[0], log_scale), v_round_ac, 0);
  const int32x4_t v_quant_ac = vdupq_n_s32((int32_t)quant_ptr[1] * (1 << 15));
  const int32x4_t v_quant0 =
      vsetq_lane_s32((int32_t)quant_ptr[0] * (1 << 15), v_quant_ac, 0);
  const int32x4_t v_dequant_ac = vdupq_n_s32(dequant_ptr[1]);
  const int32x4_t v_dequant0 = vsetq_lane_s32(dequant_ptr[0], v_dequant_ac, 0);
  const int32x4_t v_log_scale = vdupq_n_s32(log_scale);
  const int32x4_t v_neg_log_scale = vdupq_n_s32(-log_scale);
  int16x8_t v_eobmax = vdupq_n_s16(-1);

  v_eobmax = quantize_fp_qm_8_neon(
      coeff_ptr, iscan, qm_ptr, iqm_ptr, qcoeff_ptr, dqcoeff_ptr, v_thr0,
      v_thr_ac, v_round0, v_round_ac, v_quant0, v_quant_ac, v_dequant0,
      v_dequant_ac, v_log_scale, v_neg_log_scale, v_eobmax);

  intptr_t i = 8;
  do {
    v_eobmax = quantize_fp_qm_8_neon(
        coeff_ptr + i, iscan + i, qm_ptr + i, iqm_ptr + i, qcoeff_ptr + i,
        dqcoeff_ptr + i, v_thr_ac, v_thr_ac, v_round_ac, v_round_ac, v_quant_ac,
        v_quant_ac, v_dequant_ac, v_dequant_ac, v_log_scale, v_neg_log_scale,
        v_eobmax);
    i += 8;
  } while (i != n_coeffs);
  *eob_ptr = get_max_eob(v_eobmax);
}

void av1_quantize_fp_qm_neon(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                             const int16_t *round_ptr, const int16_t *quant_ptr,
                             tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
                             const int16_t *dequant_ptr, uint16_t *eob_ptr,
                             const int16_t *scan, const int16_t *iscan,
                             const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr,
                             int log_scale) {
  (void)scan;
  assert(qm_ptr != NULL && iqm_ptr != NULL);
  assert(n_coeffs >= 16 && (n_coeffs & 7) == 0);
  assert(log_scale >= 0 && log_scale <= 2);
  if (log_scale != 0) {
    quantize_fp_qm_scaled_neon(coeff_ptr, n_coeffs, round_ptr, quant_ptr,
                               qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr,
                               iscan, qm_ptr, iqm_ptr, log_scale);
    return;
  }
  const int32x4_t v_thr_ac =
      vdupq_n_s32((int32_t)dequant_ptr[1] << (AOM_QM_BITS - 1));
  const int32x4_t v_thr0 =
      vsetq_lane_s32((int32_t)dequant_ptr[0] << (AOM_QM_BITS - 1), v_thr_ac, 0);
  const int16x8_t v_round_ac = vdupq_n_s16(round_ptr[1]);
  const int16x8_t v_round0 = vsetq_lane_s16(round_ptr[0], v_round_ac, 0);
  const int32x4_t v_quant_ac = vdupq_n_s32((int32_t)quant_ptr[1] * (1 << 15));
  const int32x4_t v_quant0 =
      vsetq_lane_s32((int32_t)quant_ptr[0] * (1 << 15), v_quant_ac, 0);
  const int16x4_t v_dequant0 =
      vset_lane_s16(dequant_ptr[0], vdup_n_s16(dequant_ptr[1]), 0);

  int16x8_t v_eobmax = quantize_fp_qm_0_8_neon(
      coeff_ptr, iscan, qm_ptr, iqm_ptr, qcoeff_ptr, dqcoeff_ptr, v_thr0,
      v_thr_ac, v_round0, v_quant0, v_quant_ac, v_dequant0, vdupq_n_s16(-1),
      /*is_dc=*/1);

  intptr_t i = 8;
  do {
    v_eobmax = quantize_fp_qm_0_8_neon(
        coeff_ptr + i, iscan + i, qm_ptr + i, iqm_ptr + i, qcoeff_ptr + i,
        dqcoeff_ptr + i, v_thr_ac, v_thr_ac, v_round_ac, v_quant_ac, v_quant_ac,
        v_dequant0, v_eobmax, /*is_dc=*/0);
    i += 8;
  } while (i != n_coeffs);
  *eob_ptr = get_max_eob(v_eobmax);
}

static AOM_FORCE_INLINE int16x8_t quantize_b_qm_8_neon(
    const tran_low_t *coeff_ptr, const int16_t *iscan_ptr,
    const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, int32x4_t v_zbin0, int32x4_t v_zbin1,
    int32x4_t v_round0, int32x4_t v_round1, int32x4_t v_quant0,
    int32x4_t v_quant1, int32x4_t v_qshift0, int32x4_t v_qshift1,
    int32x4_t v_dequant0, int32x4_t v_dequant1, int32x4_t v_log_scale,
    int32x4_t v_neg_log_scale, int16x8_t v_eobmax) {
  const int32x4_t v_coeff0 = vld1q_s32(coeff_ptr);
  const int32x4_t v_coeff1 = vld1q_s32(coeff_ptr + 4);
  const int32x4_t v_abs0 = vabsq_s32(v_coeff0);
  const int32x4_t v_abs1 = vabsq_s32(v_coeff1);
  const uint16x8_t v_wt_u16 = vmovl_u8(vld1_u8(qm_ptr));
  const int32x4_t v_wt0 =
      vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v_wt_u16)));
  const int32x4_t v_wt1 =
      vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v_wt_u16)));
  const uint32x4_t v_mask0 = vcgeq_s32(vmulq_s32(v_abs0, v_wt0), v_zbin0);
  const uint32x4_t v_mask1 = vcgeq_s32(vmulq_s32(v_abs1, v_wt1), v_zbin1);

  if (mask_any_nonzero_u32(v_mask0, v_mask1)) {
    const int32x4_t v_zero = vdupq_n_s32(0);
    const int32x4_t v_max_s16 = vdupq_n_s32(INT16_MAX);
    const int32x4_t v_sign0 = vshrq_n_s32(v_coeff0, 31);
    const int32x4_t v_sign1 = vshrq_n_s32(v_coeff1, 31);
    const int32x4_t v_tmp0 =
        vandq_s32(vminq_s32(vaddq_s32(v_abs0, v_round0), v_max_s16),
                  vreinterpretq_s32_u32(v_mask0));
    const int32x4_t v_tmp1 =
        vandq_s32(vminq_s32(vaddq_s32(v_abs1, v_round1), v_max_s16),
                  vreinterpretq_s32_u32(v_mask1));
    const int32x4_t v_tmp_wt0 = vmulq_s32(v_tmp0, v_wt0);
    const int32x4_t v_tmp_wt1 = vmulq_s32(v_tmp1, v_wt1);
    const int32x4_t v_tmp2_0 =
        vaddq_s32(vqdmulhq_s32(v_tmp_wt0, v_quant0), v_tmp_wt0);
    const int32x4_t v_tmp2_1 =
        vaddq_s32(vqdmulhq_s32(v_tmp_wt1, v_quant1), v_tmp_wt1);
    const int32x4_t v_abs_q0 = vshrq_n_s32(
        vqdmulhq_s32(vshlq_s32(v_tmp2_0, v_log_scale), v_qshift0), AOM_QM_BITS);
    const int32x4_t v_abs_q1 = vshrq_n_s32(
        vqdmulhq_s32(vshlq_s32(v_tmp2_1, v_log_scale), v_qshift1), AOM_QM_BITS);

    const uint16x8_t v_iwt_u16 = vmovl_u8(vld1_u8(iqm_ptr));
    const int32x4_t v_iwt0 =
        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v_iwt_u16)));
    const int32x4_t v_iwt1 =
        vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v_iwt_u16)));
    const int32x4_t v_dq_rnd = vdupq_n_s32(1 << (AOM_QM_BITS - 1));
    const int32x4_t v_dq0 =
        vshrq_n_s32(vmlaq_s32(v_dq_rnd, v_dequant0, v_iwt0), AOM_QM_BITS);
    const int32x4_t v_dq1 =
        vshrq_n_s32(vmlaq_s32(v_dq_rnd, v_dequant1, v_iwt1), AOM_QM_BITS);
    const int32x4_t v_abs_dq0 =
        vshlq_s32(vmulq_s32(v_abs_q0, v_dq0), v_neg_log_scale);
    const int32x4_t v_abs_dq1 =
        vshlq_s32(vmulq_s32(v_abs_q1, v_dq1), v_neg_log_scale);

    const int32x4_t v_q0 = vsubq_s32(veorq_s32(v_abs_q0, v_sign0), v_sign0);
    const int32x4_t v_q1 = vsubq_s32(veorq_s32(v_abs_q1, v_sign1), v_sign1);
    const int32x4_t v_dq_out0 =
        vsubq_s32(veorq_s32(v_abs_dq0, v_sign0), v_sign0);
    const int32x4_t v_dq_out1 =
        vsubq_s32(veorq_s32(v_abs_dq1, v_sign1), v_sign1);
    vst1q_s32(qcoeff_ptr, v_q0);
    vst1q_s32(qcoeff_ptr + 4, v_q1);
    vst1q_s32(dqcoeff_ptr, v_dq_out0);
    vst1q_s32(dqcoeff_ptr + 4, v_dq_out1);

    const uint32x4_t v_nz0 = vcgtq_s32(v_abs_q0, v_zero);
    const uint32x4_t v_nz1 = vcgtq_s32(v_abs_q1, v_zero);
    return update_qm_eob(iscan_ptr, v_eobmax, v_nz0, v_nz1);
  }
  const int32x4_t v_zero = vdupq_n_s32(0);
  vst1q_s32(qcoeff_ptr, v_zero);
  vst1q_s32(qcoeff_ptr + 4, v_zero);
  vst1q_s32(dqcoeff_ptr, v_zero);
  vst1q_s32(dqcoeff_ptr + 4, v_zero);
  return v_eobmax;
}

static AOM_FORCE_INLINE int16x8_t quantize_b_qm_0_8_neon(
    const tran_low_t *coeff_ptr, const int16_t *iscan_ptr,
    const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, int32x4_t v_zbin0, int32x4_t v_zbin1,
    int16x8_t v_round, int32x4_t v_quant0, int32x4_t v_quant1,
    int32x4_t v_qshift0, int32x4_t v_qshift1, int16x4_t v_dequant0,
    int16x8_t v_eobmax, int is_dc) {
  const int32x4_t v_c0 = vld1q_s32(coeff_ptr);
  const int32x4_t v_c1 = vld1q_s32(coeff_ptr + 4);
  const int16x4_t v_abs0 = vqmovn_s32(vqabsq_s32(v_c0));
  const int16x4_t v_abs1 = vqmovn_s32(vqabsq_s32(v_c1));
  const int16x8_t v_wt = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(qm_ptr)));
  const int32x4_t v_prod0 = vmull_s16(v_abs0, vget_low_s16(v_wt));
  const int32x4_t v_prod1 = vmull_s16(v_abs1, vget_high_s16(v_wt));
  const uint32x4_t v_mask0 = vcgeq_s32(v_prod0, v_zbin0);
  const uint32x4_t v_mask1 = vcgeq_s32(v_prod1, v_zbin1);

  if (mask_any_nonzero_u32(v_mask0, v_mask1)) {
    const int32x4_t v_zero = vdupq_n_s32(0);
    const int16x8_t v_abs = vcombine_s16(v_abs0, v_abs1);
#if AOM_ARCH_AARCH64
    const uint16x8_t v_mask16 = vuzp1q_u16(vreinterpretq_u16_u32(v_mask0),
                                           vreinterpretq_u16_u32(v_mask1));
#else
    const uint16x8_t v_mask16 =
        vcombine_u16(vmovn_u32(v_mask0), vmovn_u32(v_mask1));
#endif
    const int32x4_t v_sign0 = vshrq_n_s32(v_c0, 31);
    const int32x4_t v_sign1 = vshrq_n_s32(v_c1, 31);
    const int16x8_t v_tmp =
        vandq_s16(vqaddq_s16(v_abs, v_round), vreinterpretq_s16_u16(v_mask16));
    const int32x4_t v_tmp_wt0 =
        vmull_s16(vget_low_s16(v_tmp), vget_low_s16(v_wt));
#if AOM_ARCH_AARCH64
    const int32x4_t v_tmp_wt1 = vmull_high_s16(v_tmp, v_wt);
#else
    const int32x4_t v_tmp_wt1 =
        vmull_s16(vget_high_s16(v_tmp), vget_high_s16(v_wt));
#endif
    const int32x4_t v_tmp2_0 =
        vaddq_s32(vqdmulhq_s32(v_tmp_wt0, v_quant0), v_tmp_wt0);
    const int32x4_t v_tmp2_1 =
        vaddq_s32(vqdmulhq_s32(v_tmp_wt1, v_quant1), v_tmp_wt1);
    const int32x4_t v_abs_q0 =
        vshrq_n_s32(vqdmulhq_s32(v_tmp2_0, v_qshift0), AOM_QM_BITS);
    const int32x4_t v_abs_q1 =
        vshrq_n_s32(vqdmulhq_s32(v_tmp2_1, v_qshift1), AOM_QM_BITS);

    const int16x8_t v_iwt = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(iqm_ptr)));
    const int32x4_t v_dq0 =
        vrshrq_n_s32(is_dc ? vmull_s16(v_dequant0, vget_low_s16(v_iwt))
                           : vmull_lane_s16(vget_low_s16(v_iwt), v_dequant0, 1),
                     AOM_QM_BITS);
#if AOM_ARCH_AARCH64
    const int32x4_t v_dq1 =
        vrshrq_n_s32(vmull_high_lane_s16(v_iwt, v_dequant0, 1), AOM_QM_BITS);
#else
    const int32x4_t v_dq1 = vrshrq_n_s32(
        vmull_lane_s16(vget_high_s16(v_iwt), v_dequant0, 1), AOM_QM_BITS);
#endif
    const int32x4_t v_q0 = vsubq_s32(veorq_s32(v_abs_q0, v_sign0), v_sign0);
    const int32x4_t v_q1 = vsubq_s32(veorq_s32(v_abs_q1, v_sign1), v_sign1);
    const int32x4_t v_dq_out0 = vmulq_s32(v_q0, v_dq0);
    const int32x4_t v_dq_out1 = vmulq_s32(v_q1, v_dq1);
    vst1q_s32(qcoeff_ptr, v_q0);
    vst1q_s32(qcoeff_ptr + 4, v_q1);
    vst1q_s32(dqcoeff_ptr, v_dq_out0);
    vst1q_s32(dqcoeff_ptr + 4, v_dq_out1);

    const uint32x4_t v_z0 = vcleq_s32(v_abs_q0, v_zero);
    const uint32x4_t v_z1 = vcleq_s32(v_abs_q1, v_zero);
#if AOM_ARCH_AARCH64
    const uint16x8_t v_zmask =
        vuzp1q_u16(vreinterpretq_u16_u32(v_z0), vreinterpretq_u16_u32(v_z1));
#else
    const uint16x8_t v_zmask = vcombine_u16(vmovn_u32(v_z0), vmovn_u32(v_z1));
#endif
    const int16x8_t v_nz_iscan =
        vorrq_s16(vld1q_s16(iscan_ptr), vreinterpretq_s16_u16(v_zmask));
    return is_dc ? v_nz_iscan : vmaxq_s16(v_eobmax, v_nz_iscan);
  }
  store_zero_8_tran_low(qcoeff_ptr);
  store_zero_8_tran_low(dqcoeff_ptr);
  return is_dc ? vdupq_n_s16(-1) : v_eobmax;
}

// Keep the log_scale > 0 32-bit path out of line to avoid inflating the
// log_scale == 0 path.
static AOM_NOINLINE void quantize_b_qm_scaled_neon(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
    const int16_t *round_ptr, const int16_t *quant_ptr,
    const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,
    tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr,
    const int16_t *iscan, const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr,
    int log_scale) {
  assert(log_scale == 1 || log_scale == 2);
  const int32x4_t v_zbin_ac =
      vdupq_n_s32(ROUND_POWER_OF_TWO(zbin_ptr[1], log_scale) << AOM_QM_BITS);
  const int32x4_t v_zbin0 = vsetq_lane_s32(
      ROUND_POWER_OF_TWO(zbin_ptr[0], log_scale) << AOM_QM_BITS, v_zbin_ac, 0);
  const int32x4_t v_round_ac =
      vdupq_n_s32(ROUND_POWER_OF_TWO(round_ptr[1], log_scale));
  const int32x4_t v_round0 = vsetq_lane_s32(
      ROUND_POWER_OF_TWO(round_ptr[0], log_scale), v_round_ac, 0);
  const int32x4_t v_quant_ac = vdupq_n_s32((int32_t)quant_ptr[1] * (1 << 15));
  const int32x4_t v_quant0 =
      vsetq_lane_s32((int32_t)quant_ptr[0] * (1 << 15), v_quant_ac, 0);
  const int32x4_t v_qshift_ac =
      vdupq_n_s32((int32_t)quant_shift_ptr[1] * (1 << 15));
  const int32x4_t v_qshift0 =
      vsetq_lane_s32((int32_t)quant_shift_ptr[0] * (1 << 15), v_qshift_ac, 0);
  const int32x4_t v_dequant_ac = vdupq_n_s32(dequant_ptr[1]);
  const int32x4_t v_dequant0 = vsetq_lane_s32(dequant_ptr[0], v_dequant_ac, 0);
  const int32x4_t v_log_scale = vdupq_n_s32(log_scale);
  const int32x4_t v_neg_log_scale = vdupq_n_s32(-log_scale);
  int16x8_t v_eobmax = vdupq_n_s16(-1);

  v_eobmax = quantize_b_qm_8_neon(coeff_ptr, iscan, qm_ptr, iqm_ptr, qcoeff_ptr,
                                  dqcoeff_ptr, v_zbin0, v_zbin_ac, v_round0,
                                  v_round_ac, v_quant0, v_quant_ac, v_qshift0,
                                  v_qshift_ac, v_dequant0, v_dequant_ac,
                                  v_log_scale, v_neg_log_scale, v_eobmax);

  intptr_t i = 8;
  do {
    v_eobmax = quantize_b_qm_8_neon(
        coeff_ptr + i, iscan + i, qm_ptr + i, iqm_ptr + i, qcoeff_ptr + i,
        dqcoeff_ptr + i, v_zbin_ac, v_zbin_ac, v_round_ac, v_round_ac,
        v_quant_ac, v_quant_ac, v_qshift_ac, v_qshift_ac, v_dequant_ac,
        v_dequant_ac, v_log_scale, v_neg_log_scale, v_eobmax);
    i += 8;
  } while (i != n_coeffs);
  *eob_ptr = get_max_eob(v_eobmax);
}

void av1_quantize_b_qm_neon(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                            const int16_t *zbin_ptr, const int16_t *round_ptr,
                            const int16_t *quant_ptr,
                            const int16_t *quant_shift_ptr,
                            tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
                            const int16_t *dequant_ptr, uint16_t *eob_ptr,
                            const int16_t *scan, const int16_t *iscan,
                            const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr,
                            int log_scale) {
  (void)scan;
  assert(qm_ptr != NULL && iqm_ptr != NULL);
  assert(n_coeffs >= 16 && (n_coeffs & 7) == 0);
  assert(log_scale >= 0 && log_scale <= 2);
  if (log_scale != 0) {
    quantize_b_qm_scaled_neon(coeff_ptr, n_coeffs, zbin_ptr, round_ptr,
                              quant_ptr, quant_shift_ptr, qcoeff_ptr,
                              dqcoeff_ptr, dequant_ptr, eob_ptr, iscan, qm_ptr,
                              iqm_ptr, log_scale);
    return;
  }
  const int32x4_t v_zbin_ac = vdupq_n_s32((int32_t)zbin_ptr[1] << AOM_QM_BITS);
  const int32x4_t v_zbin0 =
      vsetq_lane_s32((int32_t)zbin_ptr[0] << AOM_QM_BITS, v_zbin_ac, 0);
  const int16x8_t v_round_ac = vdupq_n_s16(round_ptr[1]);
  const int16x8_t v_round0 = vsetq_lane_s16(round_ptr[0], v_round_ac, 0);
  const int32x4_t v_quant_ac = vdupq_n_s32((int32_t)quant_ptr[1] * (1 << 15));
  const int32x4_t v_quant0 =
      vsetq_lane_s32((int32_t)quant_ptr[0] * (1 << 15), v_quant_ac, 0);
  const int32x4_t v_qshift_ac =
      vdupq_n_s32((int32_t)quant_shift_ptr[1] * (1 << 15));
  const int32x4_t v_qshift0 =
      vsetq_lane_s32((int32_t)quant_shift_ptr[0] * (1 << 15), v_qshift_ac, 0);
  const int16x4_t v_dequant0 =
      vset_lane_s16(dequant_ptr[0], vdup_n_s16(dequant_ptr[1]), 0);

  int16x8_t v_eobmax = quantize_b_qm_0_8_neon(
      coeff_ptr, iscan, qm_ptr, iqm_ptr, qcoeff_ptr, dqcoeff_ptr, v_zbin0,
      v_zbin_ac, v_round0, v_quant0, v_quant_ac, v_qshift0, v_qshift_ac,
      v_dequant0, vdupq_n_s16(-1), /*is_dc=*/1);

  intptr_t i = 8;
  do {
    v_eobmax = quantize_b_qm_0_8_neon(
        coeff_ptr + i, iscan + i, qm_ptr + i, iqm_ptr + i, qcoeff_ptr + i,
        dqcoeff_ptr + i, v_zbin_ac, v_zbin_ac, v_round_ac, v_quant_ac,
        v_quant_ac, v_qshift_ac, v_qshift_ac, v_dequant0, v_eobmax,
        /*is_dc=*/0);
    i += 8;
  } while (i != n_coeffs);
  *eob_ptr = get_max_eob(v_eobmax);
}
