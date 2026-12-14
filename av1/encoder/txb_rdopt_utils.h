/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#ifndef AOM_AV1_ENCODER_TXB_RDOPT_UTILS_H_
#define AOM_AV1_ENCODER_TXB_RDOPT_UTILS_H_

#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "config/aom_config.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_ports/bitops.h"
#include "av1/common/txb_common.h"
#include "av1/encoder/encodetxb.h"

static const int golomb_bits_cost[32] = {
  0,       512,     512 * 3, 512 * 3, 512 * 5, 512 * 5, 512 * 5, 512 * 5,
  512 * 7, 512 * 7, 512 * 7, 512 * 7, 512 * 7, 512 * 7, 512 * 7, 512 * 7,
  512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9,
  512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9
};

// Look up table of individual cost of coefficient by its quantization level.
// determined based on Laplacian distribution conditioned on estimated context
static const int costLUT[15] = { -1143, 53,   545,  825,  1031,
                                 1209,  1393, 1577, 1763, 1947,
                                 2132,  2317, 2501, 2686, 2871 };

static const int const_term = (1 << AV1_PROB_COST_SHIFT);

static const int loge_par = ((14427 << AV1_PROB_COST_SHIFT) + 5000) / 10000;

static inline int get_dqv(const int16_t *dequant, int coeff_idx,
                          const qm_val_t *iqmatrix) {
  int dqv = dequant[!!coeff_idx];
  if (iqmatrix != NULL)
    dqv =
        ((iqmatrix[coeff_idx] * dqv) + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
  return dqv;
}

static inline int64_t get_coeff_dist_qm(tran_low_t tcoeff, tran_low_t dqcoeff,
                                        int shift, int64_t qm_val) {
  const int64_t diff =
      (int64_t)(tcoeff - dqcoeff) * ((int64_t)1 << shift) * qm_val;
  return (diff * diff + (1 << (2 * AOM_QM_BITS - 1))) >> (2 * AOM_QM_BITS);
}

static inline int64_t get_coeff_dist_scaled_qm(tran_low_t tcoeff,
                                               tran_low_t dqcoeff,
                                               int64_t scaled_qm) {
  const int64_t diff = (int64_t)(tcoeff - dqcoeff) * scaled_qm;
  return (diff * diff + (1 << (2 * AOM_QM_BITS - 1))) >> (2 * AOM_QM_BITS);
}

static inline int64_t get_coeff_dist(tran_low_t tcoeff, tran_low_t dqcoeff,
                                     int shift, const qm_val_t *qmatrix,
                                     int coeff_idx) {
  const int64_t diff = (int64_t)(tcoeff - dqcoeff) * ((int64_t)1 << shift);
  if (qmatrix == NULL) {
    return diff * diff;
  }
  const int64_t wdiff = diff * qmatrix[coeff_idx];
  return (wdiff * wdiff + (1 << (2 * AOM_QM_BITS - 1))) >> (2 * AOM_QM_BITS);
}

static inline int get_eob_cost(int eob, const LV_MAP_EOB_COST *txb_eob_costs,
                               const LV_MAP_COEFF_COST *txb_costs,
                               TX_CLASS tx_class) {
  const int eob_multi_ctx = (tx_class == TX_CLASS_2D) ? 0 : 1;
  if (eob < 3) {
    return txb_eob_costs->eob_cost[eob_multi_ctx][eob - 1];
  }
  // For eob >= 3, eob_pt = k + 2 where k = get_msb(eob - 1), and offset_bits =
  // k. The top offset bit uses context-coded eob_extra_cost[k - 1][bit], and
  // the remaining (k - 1) offset bits are coded as literals.
  const int d = eob - 1;
  const int k = get_msb(d);
  const int bit = (d >> (k - 1)) & 1;
  return txb_eob_costs->eob_cost[eob_multi_ctx][k + 1] +
         txb_costs->eob_extra_cost[k - 1][bit] + av1_cost_literal(k - 1);
}

static inline int get_golomb_cost(int abs_qc) {
  if (abs_qc >= 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
    const int r = abs_qc - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
    if (r < 32) return golomb_bits_cost[r];
    const int length = get_msb(r) + 1;
    return av1_cost_literal(2 * length - 1);
  }
  return 0;
}

static inline int get_br_cost(tran_low_t level, const int *coeff_lps) {
  if (level < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
    return coeff_lps[level - 1 - NUM_BASE_LEVELS];
  }
  const int r = level - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
  return coeff_lps[COEFF_BASE_RANGE] + av1_cost_literal((get_msb(r) << 1) + 1);
}

static inline int get_coeff_cost_eob(int ci, tran_low_t abs_qc, int sign,
                                     int coeff_ctx, int dc_sign_ctx,
                                     const LV_MAP_COEFF_COST *txb_costs,
                                     int bhl, TX_CLASS tx_class) {
  int cost = 0;
  cost += txb_costs->base_eob_cost[coeff_ctx][AOMMIN(abs_qc, 3) - 1];
  if (abs_qc != 0) {
    if (ci == 0) {
      cost += txb_costs->dc_sign_cost[dc_sign_ctx][sign];
    } else {
      cost += av1_cost_literal(1);
    }
    if (abs_qc > NUM_BASE_LEVELS) {
      int br_ctx;
      br_ctx = get_br_ctx_eob(ci, bhl, tx_class);
      cost += get_br_cost(abs_qc, txb_costs->lps_cost[br_ctx]);
    }
  }
  return cost;
}

static inline int get_coeff_cost_general(int is_last, int ci, tran_low_t abs_qc,
                                         int sign, int coeff_ctx,
                                         int dc_sign_ctx,
                                         const LV_MAP_COEFF_COST *txb_costs,
                                         int bhl, TX_CLASS tx_class,
                                         const uint8_t *levels) {
  int cost = 0;
  if (is_last) {
    cost += txb_costs->base_eob_cost[coeff_ctx][AOMMIN(abs_qc, 3) - 1];
  } else {
    cost += txb_costs->base_cost[coeff_ctx][AOMMIN(abs_qc, 3)];
  }
  if (abs_qc != 0) {
    if (ci == 0) {
      cost += txb_costs->dc_sign_cost[dc_sign_ctx][sign];
    } else {
      cost += av1_cost_literal(1);
    }
    if (abs_qc > NUM_BASE_LEVELS) {
      int br_ctx;
      if (is_last)
        br_ctx = get_br_ctx_eob(ci, bhl, tx_class);
      else
        br_ctx = get_br_ctx(levels, ci, bhl, tx_class);
      cost += get_br_cost(abs_qc, txb_costs->lps_cost[br_ctx]);
    }
  }
  return cost;
}

static inline void get_qc_dqc_low(tran_low_t abs_qc, int sign, int dqv,
                                  int shift, tran_low_t *qc_low,
                                  tran_low_t *dqc_low) {
  tran_low_t abs_qc_low = abs_qc - 1;
  *qc_low = (-sign ^ abs_qc_low) + sign;
  assert((sign ? -abs_qc_low : abs_qc_low) == *qc_low);
  tran_low_t abs_dqc_low = (abs_qc_low * dqv) >> shift;
  *dqc_low = (-sign ^ abs_dqc_low) + sign;
  assert((sign ? -abs_dqc_low : abs_dqc_low) == *dqc_low);
}

static inline void update_coeff_eob_fast(int *eob, int shift,
                                         const int16_t *dequant_ptr,
                                         const int16_t *scan,
                                         const tran_low_t *coeff_ptr,
                                         tran_low_t *qcoeff_ptr,
                                         tran_low_t *dqcoeff_ptr) {
  // TODO(sarahparker) make this work for aomqm
  int eob_out = *eob;
  int zbin[2] = { dequant_ptr[0] + ROUND_POWER_OF_TWO(dequant_ptr[0] * 70, 7),
                  dequant_ptr[1] + ROUND_POWER_OF_TWO(dequant_ptr[1] * 70, 7) };

  for (int i = *eob - 1; i >= 0; i--) {
    const int rc = scan[i];
    const int qcoeff = qcoeff_ptr[rc];
    const int coeff = coeff_ptr[rc];
    const int coeff_sign = AOMSIGN(coeff);
    int64_t abs_coeff = (coeff ^ coeff_sign) - coeff_sign;

    if (((abs_coeff << (1 + shift)) < zbin[rc != 0]) || (qcoeff == 0)) {
      eob_out--;
      qcoeff_ptr[rc] = 0;
      dqcoeff_ptr[rc] = 0;
    } else {
      break;
    }
  }

  *eob = eob_out;
}

typedef struct OptimizeTxb2dParams {
  const int16_t *dequant;
  const SCAN_ORDER *scan_order;
  const int *eob_cost_2d;
  const LV_MAP_COEFF_COST *txb_costs;
  const tran_low_t *tcoeff;
  // Output: accumulated rate cost (excluding skip / tx_type cost).
  int rate_cost;
  uint8_t dc_sign_ctx;
  uint8_t txb_skip_ctx;
  uint8_t sharpness;
  uint8_t is_noise_pattern;
  // Output: final transform-block entropy context.
  uint8_t txb_entropy_ctx;
} OptimizeTxb2dParams;

static inline int get_two_coeff_cost_simple_br_ctx(
    tran_low_t abs_qc, int coeff_ctx, int br_ctx,
    const int (*const base_cost)[8], const int (*const lps_cost)[16],
    int *const cost_low) {
  assert(abs_qc > 0);
  const int *const bc = base_cost[coeff_ctx];
  if (abs_qc == 1) {
    *cost_low = bc[0];
    return bc[5];
  }
  if (abs_qc == 2) {
    *cost_low = bc[5];
    return bc[6];
  }
  const int base_rate = bc[7];
  const int *const lps_row = lps_cost[br_ctx];
  if (abs_qc < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
    const int idx = abs_qc - (1 + NUM_BASE_LEVELS);
    *cost_low = (abs_qc == 1 + NUM_BASE_LEVELS)
                    ? bc[6]
                    : (base_rate + lps_row[idx - 1]);
    return base_rate + lps_row[idx];
  }
  *cost_low = base_rate + get_br_cost(abs_qc - 1, lps_row);
  return base_rate + get_br_cost(abs_qc, lps_row);
}

static inline int popcnt_small_u64(uint64_t x) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__POPCNT__) || defined(__AVX2__) || AOM_ARCH_AARCH64)
  return __builtin_popcountll(x);
#else
  int n = 0;
  while (x) {
    ++n;
    x &= x - 1U;
  }
  return n;
#endif
}

static inline int get_eob_cost_2d(int eob, const int *const eob_cost_2d,
                                  const LV_MAP_COEFF_COST *const txb_costs) {
  assert(eob >= 1 && eob <= 1024);
  if (eob <= 2) return eob_cost_2d[eob - 1];
  const int k = get_msb(eob - 1);
  const int bit = ((eob - 1) >> (k - 1)) & 1;
  return eob_cost_2d[k + 1] + txb_costs->eob_extra_cost[k - 1][bit] +
         av1_cost_literal(k - 1);
}

// Build a 64-bit predecessor neighbor mask for a 2D nonzero at (ci, si):
// bit (si - nsi - 1) is set for each valid 2D predecessor neighbor at nsi.
// Across all 19 AV1 TX_SIZEs with TX_CLASS_2D default scan, 1 <= si - nsi <= 64
// always holds (max 64 on 32x32), so every neighbor fits in bits [0..63].
static inline uint64_t build_nb_mask_2d(int ci, int si, int height,
                                        int row_mask, int bhl,
                                        const int16_t *const iscan) {
  const int r = ci & row_mask;
  const int c = ci >> bhl;
  uint64_t mask = 0;
  if (r >= 1) {
    const int d1 = si - iscan[ci - 1] - 1;
    assert(d1 >= 0 && d1 < 64);
    mask |= (uint64_t)1 << d1;
    if (r >= 2) {
      const int d2 = si - iscan[ci - 2] - 1;
      assert(d2 >= 0 && d2 < 64);
      mask |= (uint64_t)1 << d2;
    }
    if (c >= 1) {
      const int d3 = si - iscan[ci - height - 1] - 1;
      assert(d3 >= 0 && d3 < 64);
      mask |= (uint64_t)1 << d3;
    }
  }
  if (c >= 1) {
    const int d4 = si - iscan[ci - height] - 1;
    assert(d4 >= 0 && d4 < 64);
    mask |= (uint64_t)1 << d4;
    if (c >= 2) {
      const int d5 = si - iscan[ci - 2 * height] - 1;
      assert(d5 >= 0 && d5 < 64);
      mask |= (uint64_t)1 << d5;
    }
  }
  return mask;
}

// First default-2D scan index for each TX_SIZE at and above which
// av1_nz_map_ctx_offset[tx_size][scan[si]] == 21 for every position.
static inline int get_off21_min_si_2d(TX_SIZE tx_size) {
  assert(tx_size < TX_SIZES_ALL);
  static const int16_t kOff21MinSi[TX_SIZES_ALL] = {
    10,   // TX_4X4
    10,   // TX_8X8
    10,   // TX_16X16
    10,   // TX_32X32
    10,   // TX_64X64
    11,   // TX_4X8
    11,   // TX_8X4
    37,   // TX_8X16
    37,   // TX_16X8
    137,  // TX_16X32
    137,  // TX_32X16
    559,  // TX_32X64
    529,  // TX_64X32
    11,   // TX_4X16
    11,   // TX_16X4
    37,   // TX_8X32
    37,   // TX_32X8
    137,  // TX_16X64
    137,  // TX_64X16
  };
  return kOff21MinSi[tx_size];
}

// Returns 1 if qcoeff[scan[0..si]] (si <= 3, eob <= 5) are in [-2, 2] and no
// remaining coeff can be lowered under sharpness != 0 (qc_dc == 0 whenever
// nz_num exceeds max_nz_num == 2, plus |qc1| <= 1 if si == 3).
static AOM_FORCE_INLINE int can_optimize_txb_2d_fast_core(
    const int16_t *scan, const tran_low_t *qcoeff, int si) {
  assert(si >= 0 && si <= 3);
  assert(scan[0] == 0);
  const tran_low_t qc_dc = qcoeff[0];
  if ((unsigned int)(qc_dc + 2) > 4) return 0;
  if (si == 0) return 1;
  const tran_low_t qc1 = qcoeff[scan[1]];
  if ((unsigned int)(qc1 + 2) > 4) return 0;
  if (si == 1) return 1;
  const tran_low_t qc2 = qcoeff[scan[2]];
  if ((unsigned int)(qc2 + 2) > 4) return 0;
  if (si == 2) return !(qc_dc != 0 && qc1 != 0 && qc2 != 0);
  const tran_low_t qc3 = qcoeff[scan[3]];
  return (unsigned int)(qc3 + 2) <= 4 &&
         ((qc3 == 0 || qc2 == 0)
              ? (qc_dc == 0 || (qc3 == 0 && qc2 == 0) || qc1 == 0)
              : (qc_dc == 0 && (unsigned int)(qc1 + 1) <= 2));
}

// Core fast path for 2D blocks with si <= 3 (eob <= 5, sharpness != 0) when
// qcoeff[scan[0..si]] are in [-2, 2] and no remaining coeff can be lowered
// (qc_dc == 0 whenever nz_num exceeds max_nz_num == 2, plus |qc1| <= 1 if
// si == 3). Relies on 2D scan geometry: nz_off[scan[1]] == nz_off[scan[2]],
// and scan[3] is either 2 * scan[2] or 2 * scan[1].
static AOM_FORCE_INLINE int optimize_txb_2d_fast_core(
    TX_SIZE tx_size, const LV_MAP_COEFF_COST *txb_costs, const int16_t *scan,
    const tran_low_t *qcoeff, int si, int ci, tran_low_t last_abs_qc,
    int dc_sign_ctx, int *accu_rate_io, uint8_t *txb_entropy_ctx) {
  assert(si >= 0 && si <= 3);
  assert(scan[0] == 0 && last_abs_qc >= 1);
  const tran_low_t qc_dc = qcoeff[0];
  if ((unsigned int)(qc_dc + 2) > 4) return 0;
  int accu_rate = *accu_rate_io;
  unsigned int ac_cul = (unsigned int)last_abs_qc;
  if (si != 0) {
    const int ci1 = scan[1];
    const tran_low_t qc1 = qcoeff[ci1];
    if ((unsigned int)(qc1 + 2) > 4) return 0;
    const unsigned int abs_qc1 = (unsigned int)abs(qc1);
    const int8_t *const nz_off = av1_nz_map_ctx_offset[tx_size];
    const int off1 = (uint8_t)nz_off[ci1];
    if (si == 1) {
      accu_rate += txb_costs->base_cost[off1][4 + abs_qc1];
      ac_cul += abs_qc1;
    } else {
      const int ci2 = scan[2];
      const tran_low_t qc2 = qcoeff[ci2];
      if ((unsigned int)(qc2 + 2) > 4) return 0;
      const unsigned int abs_qc2 = (unsigned int)abs(qc2);
      assert(off1 == (uint8_t)nz_off[ci2]);
      if (si == 2) {
        if (qc_dc != 0 && qc1 != 0 && qc2 != 0) return 0;
        const int ctx3 = 1 + (last_abs_qc >= 3);
        const int is_sq3 = (ci == 2 * ci2);
        assert(ci == 2 * ci2 || ci == 2 * ci1);
        accu_rate +=
            txb_costs->base_cost[off1 + (is_sq3 ? ctx3 : 0)][4 + abs_qc2] +
            txb_costs->base_cost[off1 + (is_sq3 ? 0 : ctx3)][4 + abs_qc1];
        ac_cul += abs_qc2 + abs_qc1;
      } else {
        const int ci3 = scan[3];
        const tran_low_t qc3 = qcoeff[ci3];
        if ((unsigned int)(qc3 + 2) > 4 ||
            !((qc3 == 0 || qc2 == 0)
                  ? (qc_dc == 0 || (qc3 == 0 && qc2 == 0) || qc1 == 0)
                  : (qc_dc == 0 && (unsigned int)(qc1 + 1) <= 2))) {
          return 0;
        }
        const int last_mag = (int)AOMMIN(last_abs_qc, 3);
        const unsigned int abs_qc3 = (unsigned int)abs(qc3);
        const int is_sq3 = (ci3 == 2 * ci2);
        assert(ci3 == 2 * ci2 || ci3 == 2 * ci1);
        assert(ci == ci1 + ci2);
        const int mag2 = last_mag + (is_sq3 ? (int)abs_qc3 : 0);
        const int mag1 = last_mag + (is_sq3 ? 0 : (int)abs_qc3);
        accu_rate +=
            txb_costs->base_cost[(uint8_t)nz_off[ci3]][4 + abs_qc3] +
            txb_costs->base_cost[off1 + ((mag2 + 1) >> 1)][4 + abs_qc2] +
            txb_costs->base_cost[off1 + ((mag1 + 1) >> 1)][4 + abs_qc1];
        ac_cul += abs_qc3 + abs_qc2 + abs_qc1;
      }
    }
  }
  const unsigned int abs_dc = (unsigned int)abs(qc_dc);
  if (qc_dc == 0) {
    accu_rate += txb_costs->base_cost[0][0];
  } else {
    accu_rate += txb_costs->base_cost[0][abs_dc] +
                 txb_costs->dc_sign_cost[dc_sign_ctx][qc_dc < 0];
  }
  int cul = (int)AOMMIN(abs_dc + ac_cul, (unsigned int)COEFF_CONTEXT_MASK);
  set_dc_sign(&cul, qc_dc);
  *accu_rate_io = accu_rate;
  *txb_entropy_ctx = (uint8_t)cul;
  return 1;
}

static AOM_FORCE_INLINE int get_lower_levels_ctx_dc(const uint8_t *levels,
                                                    intptr_t stride,
                                                    TX_CLASS tx_class) {
  static_assert(TX_PAD_HOR == 4 && TX_PAD_BOTTOM == 4, "");
  assert(levels != NULL);
  assert(stride >= (1 << MIN_TX_SIZE_LOG2) + TX_PAD_HOR);
  if (tx_class == TX_CLASS_2D) return 0;
  const uint8_t *const lvs = levels + stride;
  if (tx_class == TX_CLASS_VERT) {
    if ((lvs[0] | levels[1] | levels[2] | levels[3] | levels[4]) == 0)
      return nz_map_ctx_offset_1d[0];
    const int mag = clip_max3[lvs[0]] + clip_max3[levels[1]] +
                    clip_max3[levels[2]] + clip_max3[levels[3]] +
                    clip_max3[levels[4]];
    return nz_map_ctx_offset_1d[0] + AOMMIN((mag + 1) >> 1, 4);
  }
  assert(tx_class == TX_CLASS_HORIZ);
  const uint8_t *const lvs2 = lvs + stride;
  if ((lvs[0] | levels[1] | lvs2[0] | lvs2[stride] | lvs2[stride * 2]) == 0)
    return nz_map_ctx_offset_1d[0];
  const int mag = clip_max3[lvs[0]] + clip_max3[levels[1]] +
                  clip_max3[lvs2[0]] + clip_max3[lvs2[stride]] +
                  clip_max3[lvs2[stride * 2]];
  return nz_map_ctx_offset_1d[0] + AOMMIN((mag + 1) >> 1, 4);
}

// Minimum eob where AArch64 NEON high-eob vqtbl costing beats scalar C.
static inline int av1_cost_coeffs_neon_min_eob(const TX_SIZE tx_size,
                                               const TX_CLASS tx_class) {
  const int bhl = get_txb_bhl(tx_size);
  if (tx_class == TX_CLASS_2D) {
    if (bhl <= 2) return 16;
    if (bhl == 3) return (tx_size == TX_8X8) ? 35 : 28;
    if (bhl == 4) return 36;
    return 24;
  }
  // 1D transform types are valid only up to 16x16; 32-pt sizes never enter.
  const int width = get_txb_wide(tx_size);
  if (bhl > 4 || width > 16) return INT_MAX;
  if (tx_class == TX_CLASS_HORIZ) return (tx_size == TX_8X8) ? 20 : 16;
  if (tx_size == TX_16X16) return 49;
  if (bhl == 4) return 48;
  return (tx_size == TX_16X8) ? 25 : 24;
}

#endif  // AOM_AV1_ENCODER_TXB_RDOPT_UTILS_H_
