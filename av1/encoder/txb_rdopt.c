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

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "av1/encoder/txb_rdopt.h"
#include "av1/encoder/txb_rdopt_utils.h"
#include "av1/encoder/rdopt_utils.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#include "av1/common/idct.h"

// Specialized trellis update for the last non-zero coefficient (si == eob - 1)
// when its magnitude is >= 2.
static AOM_FORCE_INLINE tran_low_t update_coeff_last(
    int *accu_rate, int64_t *accu_dist, int si, int ci, tran_low_t abs_qc,
    int sign, TX_CLASS tx_class, int bhl, int width, int64_t rdmult, int shift,
    const int16_t *dequant, const LV_MAP_COEFF_COST *txb_costs,
    const tran_low_t *tcoeff, tran_low_t *qcoeff, tran_low_t *dqcoeff,
    const qm_val_t *iqmatrix, const qm_val_t *qmatrix, int need_accu_dist) {
  assert(si > 0 && ci > 0);
  assert(abs_qc >= 2);
  const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, si);
  const tran_low_t tqc = tcoeff[ci];
  const tran_low_t dqc = dqcoeff[ci];
  const int *const base_eob = txb_costs->base_eob_cost[coeff_ctx];
  const tran_low_t abs_qc_low = abs_qc - 1;
  int rate, rate_low;
  if (abs_qc == 2) {
    rate = base_eob[1] + av1_cost_literal(1);
    rate_low = base_eob[0] + av1_cost_literal(1);
  } else {
    const int br_ctx = get_br_ctx_eob(ci, bhl, tx_class);
    const int *const lps_cost = txb_costs->lps_cost[br_ctx];
    const int base_rate = base_eob[2] + av1_cost_literal(1);
    if (abs_qc < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
      rate = base_rate + lps_cost[abs_qc - (1 + NUM_BASE_LEVELS)];
      rate_low = (abs_qc == 3)
                     ? (base_eob[1] + av1_cost_literal(1))
                     : (base_rate + lps_cost[abs_qc - (2 + NUM_BASE_LEVELS)]);
    } else {
      rate = base_rate + get_br_cost(abs_qc, lps_cost);
      rate_low = base_rate + get_br_cost(abs_qc_low, lps_cost);
    }
  }

  int dqv = dequant[1];
  if (iqmatrix != NULL) {
    dqv = ((iqmatrix[ci] * dqv) + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
  }
  tran_low_t qc_low, dqc_low;
  get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);

  int64_t dist_diff_0, dist_diff_low_0;
  int64_t scaled_qm = 0;
  if (qmatrix == NULL) {
    const int64_t tqc2 = (int64_t)tqc * 2;
    dist_diff_0 = ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
    dist_diff_low_0 =
        ((int64_t)dqc_low * (dqc_low - tqc2)) * (1LL << (2 * shift));
  } else {
    scaled_qm = (int64_t)qmatrix[ci] << shift;
    dist_diff_0 = get_coeff_dist_scaled_qm(tqc, dqc, scaled_qm);
    dist_diff_low_0 = get_coeff_dist_scaled_qm(tqc, dqc_low, scaled_qm);
  }

  const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
  const int64_t rd_low = RDCOST(rdmult, rate_low, dist_diff_low_0);

  int64_t chosen_dist;
  tran_low_t final_abs = abs_qc;
  if (rd_low < rd) {
    qcoeff[ci] = qc_low;
    dqcoeff[ci] = dqc_low;
    *accu_rate += rate_low;
    chosen_dist = dist_diff_low_0;
    final_abs = abs_qc_low;
  } else {
    *accu_rate += rate;
    chosen_dist = dist_diff_0;
  }
  if (need_accu_dist) {
    if (qmatrix != NULL) {
      chosen_dist -= get_coeff_dist_scaled_qm(tqc, 0, scaled_qm);
    }
    *accu_dist += chosen_dist;
  }
  return final_abs;
}

// Cold [0, 1 << RDDIV_BITS] tie-breaker helper kept out of line to keep
// update_coeff_dc() compact.
static AOM_NOINLINE int eval_better_qm_exact(tran_low_t tqc, tran_low_t dqc,
                                             tran_low_t dqc_low,
                                             int64_t scaled_qm, int rate,
                                             int rate_low, int64_t rdmult) {
  const int64_t dist_diff = get_coeff_dist_scaled_qm(tqc, dqc, scaled_qm) -
                            get_coeff_dist_scaled_qm(tqc, dqc_low, scaled_qm);
  const int64_t rd_thresh =
      RDCOST(rdmult, rate_low, 0) - RDCOST(rdmult, rate, 0);
  return dist_diff * (1 << RDDIV_BITS) > rd_thresh;
}

// Specialized trellis update for the DC coefficient (si == 0) when it is not
// the last coefficient in the block.
static AOM_FORCE_INLINE void update_coeff_dc(
    int *accu_rate, TX_SIZE tx_size, TX_CLASS tx_class, int bhl,
    intptr_t stride, int64_t rdmult, int shift, int dc_sign_ctx,
    const int16_t *dequant, const LV_MAP_COEFF_COST *txb_costs,
    const tran_low_t *tcoeff, tran_low_t *qcoeff, tran_low_t *dqcoeff,
    uint8_t *levels, const qm_val_t *iqmatrix, const qm_val_t *qmatrix) {
  const tran_low_t qc = qcoeff[0];
  const int coeff_ctx =
      (tx_class == TX_CLASS_2D)
          ? 0
          : get_lower_levels_ctx(levels, 0, bhl, tx_size, tx_class);
  if (qc == 0) {
    *accu_rate += txb_costs->base_cost[coeff_ctx][0];
  } else {
    const int sign = (qc < 0) ? 1 : 0;
    const tran_low_t abs_qc = abs(qc);
    const tran_low_t tqc = tcoeff[0];
    const tran_low_t dqc = dqcoeff[0];
    const int dc_sign_cost = txb_costs->dc_sign_cost[dc_sign_ctx][sign];
    const int *const base_cost = txb_costs->base_cost[coeff_ctx];
    int rate = base_cost[AOMMIN(abs_qc, 3)] + dc_sign_cost;
    const int *lps_cost = txb_costs->lps_cost[0];
    if (abs_qc > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx_stride(levels, 0, bhl, stride, tx_class);
      lps_cost = txb_costs->lps_cost[br_ctx];
      rate += get_br_cost(abs_qc, lps_cost);
    }

    tran_low_t qc_low = 0, dqc_low = 0;
    tran_low_t abs_qc_low = 0;
    int rate_low;
    if (abs_qc == 1) {
      rate_low = base_cost[0];
    } else {
      const int dqv = get_dqv(dequant, 0, iqmatrix);
      get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);
      abs_qc_low = abs_qc - 1;
      rate_low = base_cost[AOMMIN(abs_qc_low, 3)] + dc_sign_cost;
      if (abs_qc_low > NUM_BASE_LEVELS) {
        rate_low += get_br_cost(abs_qc_low, lps_cost);
      }
    }

    const int64_t approx_rd =
        ((int64_t)(rate - rate_low) * rdmult) >> AV1_PROB_COST_SHIFT;
    const int64_t sum_term = (int64_t)tqc * 2 - (int64_t)dqc - (int64_t)dqc_low;
    const int64_t dist_term = ((int64_t)dqc - (int64_t)dqc_low) * sum_term;
    int better;
    if (qmatrix == NULL) {
      const int64_t dd_pos = dist_term * (1LL << (2 * shift + RDDIV_BITS));
      if (approx_rd >= dd_pos) {
        if (approx_rd > dd_pos) {
          better = 1;
        } else {
          better =
              RDCOST(rdmult, rate, 0) - RDCOST(rdmult, rate_low, 0) > dd_pos;
        }
      } else {
        better = 0;
      }
    } else {
      const int scaled_qm = qmatrix[0] << shift;
      const int sq_qm = scaled_qm * scaled_qm;
      const int64_t approx_dd = (dist_term * sq_qm) >> (2 * AOM_QM_BITS);
      // Floor-shifted diffs underestimate rounded values by 0 or 1: both
      // R1 - R0 - approx_rd and D0 - D1 - approx_dd lie in {0, 1}. For exact
      // rd - rd_low = margin + e_R - e_D * (1 << RDDIV_BITS), margin < 0
      // guarantees exact <= 0 and margin > (1 << RDDIV_BITS) guarantees > 0.
      const int64_t margin = approx_rd - (approx_dd * (1 << RDDIV_BITS));
      if (margin >= 0) {
        if (margin > (1 << RDDIV_BITS)) {
          better = 1;
        } else {
          better = eval_better_qm_exact(tqc, dqc, dqc_low, scaled_qm, rate,
                                        rate_low, rdmult);
        }
      } else {
        better = 0;
      }
    }

    if (better) {
      qcoeff[0] = qc_low;
      dqcoeff[0] = dqc_low;
      levels[0] = AOMMIN(abs_qc_low, INT8_MAX);
      *accu_rate += rate_low;
    } else {
      *accu_rate += rate;
    }
  }
}

/*!\cond */
typedef struct {
  int64_t rdmult;
  int64_t accu_dist;
  const LV_MAP_EOB_COST *txb_eob_costs;
  const LV_MAP_COEFF_COST *txb_costs;
  const int16_t *dequant;
  const tran_low_t *tcoeff;
  tran_low_t *qcoeff;
  tran_low_t *dqcoeff;
  uint8_t *levels;
  const qm_val_t *iqmatrix;
  const qm_val_t *qmatrix;
  int *nz_ci;
  intptr_t stride;
  int eob;
  int nz_num;
  int accu_rate;
  int bhl;
  int width;
  int dc_sign_ctx;
  int shift;
  int dequant_ac;
  int16_t sharpness;
  TX_CLASS tx_class;
  int min_eob_cutoff;
} TxbOptCtx;
/*!\endcond */

enum { kMaxNzNum = 2 };
static_assert(kMaxNzNum == 2,
              "optimize_txb_2d_fast_core() assumes kMaxNzNum == 2");

// Keep trellis reduction helpers out-of-line to limit register pressure in
// the hot interior scan loops.
static AOM_NOINLINE int update_coeff_simple_gt1_try_lower(
    intptr_t ci, tran_low_t abs_qc, intptr_t coeff_ctx, tran_low_t abs_dqc,
    const TxbOptCtx *restrict ctx, tran_low_t abs_tqc) {
  assert(ci > 0);
  assert(abs_qc >= 2);
  const LV_MAP_COEFF_COST *restrict txb_costs = ctx->txb_costs;
  const int *const base_cost = txb_costs->base_cost[coeff_ctx];
  // update_coeff_simple_gt1_try_lower is only invoked for AC coefficients
  // (si > 0), so dequant_ac (dequant[1]) applies without a (ci > 0) branch.
  if (abs_qc == 2) {
    int dqv = ctx->dequant_ac;
    if (ctx->iqmatrix != NULL) {
      dqv =
          ((ctx->iqmatrix[ci] * dqv) + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
    }
    const int shift = ctx->shift;
    const tran_low_t abs_dqc_low = dqv >> shift;
    const qm_val_t *restrict qmatrix = ctx->qmatrix;
    int64_t dist_diff_0, dist_diff_low_0;
    if (qmatrix == NULL) {
      const int64_t abs_tqc2 = (int64_t)abs_tqc << 1;
      dist_diff_0 =
          ((int64_t)abs_dqc * (abs_dqc - abs_tqc2)) * (1LL << (2 * shift));
      dist_diff_low_0 = ((int64_t)abs_dqc_low * (abs_dqc_low - abs_tqc2)) *
                        (1LL << (2 * shift));
    } else {
      const int64_t scaled_qm = (int64_t)qmatrix[ci] << shift;
      dist_diff_0 = get_coeff_dist_scaled_qm(abs_tqc, abs_dqc, scaled_qm);
      dist_diff_low_0 =
          get_coeff_dist_scaled_qm(abs_tqc, abs_dqc_low, scaled_qm);
    }
    const int rate = base_cost[6];
    const int rate_low = base_cost[5];
    const int64_t rdmult = ctx->rdmult;
    const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
    const int64_t rd_low = RDCOST(rdmult, rate_low, dist_diff_low_0);
    if (rd_low < rd) {
      tran_low_t *const qcoeff = ctx->qcoeff;
      const int sign = (qcoeff[ci] < 0) ? 1 : 0;
      qcoeff[ci] = (-sign ^ 1) + sign;
      ctx->dqcoeff[ci] = (-sign ^ abs_dqc_low) + sign;
      ctx->levels[get_padded_idx((int)ci, ctx->bhl)] = 1;
      return rate_low;
    }
    return rate;
  }

  const int br_ctx = get_br_ctx_simple_stride(ctx->levels, (int)ci, ctx->bhl,
                                              ctx->stride, ctx->tx_class);
  const int *const lps_cost = txb_costs->lps_cost[br_ctx];
  const int base_rate = base_cost[7];
  int rate, rate_low;
  if (abs_qc < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
    rate = base_rate + lps_cost[abs_qc - (1 + NUM_BASE_LEVELS)];
    rate_low = (abs_qc == 3)
                   ? base_cost[6]
                   : (base_rate + lps_cost[abs_qc - (2 + NUM_BASE_LEVELS)]);
  } else {
    rate = base_rate + get_br_cost(abs_qc, lps_cost);
    rate_low = base_rate + get_br_cost(abs_qc - 1, lps_cost);
  }

  int dqv = ctx->dequant_ac;
  if (ctx->iqmatrix != NULL) {
    dqv = ((ctx->iqmatrix[ci] * dqv) + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
  }
  const int shift = ctx->shift;
  const tran_low_t abs_qc_low = abs_qc - 1;
  const tran_low_t abs_dqc_low = (abs_qc_low * dqv) >> shift;
  const qm_val_t *restrict qmatrix = ctx->qmatrix;
  int64_t dist_diff_0, dist_diff_low_0;
  if (qmatrix == NULL) {
    const int64_t abs_tqc2 = (int64_t)abs_tqc << 1;
    dist_diff_0 =
        ((int64_t)abs_dqc * (abs_dqc - abs_tqc2)) * (1LL << (2 * shift));
    dist_diff_low_0 = ((int64_t)abs_dqc_low * (abs_dqc_low - abs_tqc2)) *
                      (1LL << (2 * shift));
  } else {
    const int64_t scaled_qm = (int64_t)qmatrix[ci] << shift;
    dist_diff_0 = get_coeff_dist_scaled_qm(abs_tqc, abs_dqc, scaled_qm);
    dist_diff_low_0 = get_coeff_dist_scaled_qm(abs_tqc, abs_dqc_low, scaled_qm);
  }
  const int64_t rdmult = ctx->rdmult;
  const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
  const int64_t rd_low = RDCOST(rdmult, rate_low, dist_diff_low_0);
  if (rd_low < rd) {
    tran_low_t *const qcoeff = ctx->qcoeff;
    const int sign = (qcoeff[ci] < 0) ? 1 : 0;
    qcoeff[ci] = (-sign ^ abs_qc_low) + sign;
    ctx->dqcoeff[ci] = (-sign ^ abs_dqc_low) + sign;
    ctx->levels[get_padded_idx((int)ci, ctx->bhl)] =
        AOMMIN(abs_qc_low, INT8_MAX);
    return rate_low;
  }
  return rate;
}

static AOM_NOINLINE int update_coeff_simple_gt1(intptr_t ci, tran_low_t qc,
                                                intptr_t coeff_ctx,
                                                TX_CLASS tx_class,
                                                const TxbOptCtx *restrict ctx) {
  assert(ci > 0);
  const tran_low_t abs_tqc = abs(ctx->tcoeff[ci]);
  const tran_low_t abs_dqc = abs(ctx->dqcoeff[ci]);
  const tran_low_t abs_qc = abs(qc);
  if (abs_dqc >= abs_tqc) {
    return update_coeff_simple_gt1_try_lower(ci, abs_qc, coeff_ctx, abs_dqc,
                                             ctx, abs_tqc);
  }
  const LV_MAP_COEFF_COST *restrict txb_costs = ctx->txb_costs;
  const int *const base_cost = txb_costs->base_cost[coeff_ctx];
  if (abs_qc == 2) return base_cost[6];
  const int br_ctx = get_br_ctx_simple_stride(ctx->levels, (int)ci, ctx->bhl,
                                              ctx->stride, tx_class);
  const int *const lps_cost = txb_costs->lps_cost[br_ctx];
  const int base_rate = base_cost[7];
  if (abs_qc < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
    return base_rate + lps_cost[abs_qc - (1 + NUM_BASE_LEVELS)];
  }
  return base_rate + get_br_cost(abs_qc, lps_cost);
}

static AOM_NOINLINE int update_coeff_simple_nz(intptr_t ci, tran_low_t qc,
                                               intptr_t coeff_ctx,
                                               TX_CLASS tx_class,
                                               const TxbOptCtx *restrict ctx) {
  assert(ci > 0);
  if ((unsigned int)(qc + 1) > 2) {
    return update_coeff_simple_gt1(ci, qc, coeff_ctx, tx_class, ctx);
  }
  const LV_MAP_COEFF_COST *restrict txb_costs = ctx->txb_costs;
  const int *const base_cost = txb_costs->base_cost[coeff_ctx];
  const int rate = base_cost[5];
  const tran_low_t abs_tqc = abs(ctx->tcoeff[ci]);
  const tran_low_t abs_dqc = abs(ctx->dqcoeff[ci]);
  if (abs_dqc < abs_tqc) {
    return rate;
  }

  const qm_val_t *restrict qmatrix = ctx->qmatrix;
  const int shift = ctx->shift;
  int64_t dist_diff_0;
  if (qmatrix == NULL) {
    dist_diff_0 = ((int64_t)abs_dqc * (abs_dqc - ((int64_t)abs_tqc * 2))) *
                  (1LL << (2 * shift));
  } else {
    const int64_t scaled_qm = (int64_t)qmatrix[ci] << shift;
    const int64_t dist0 = get_coeff_dist_scaled_qm(abs_tqc, 0, scaled_qm);
    dist_diff_0 = get_coeff_dist_scaled_qm(abs_tqc, abs_dqc, scaled_qm) - dist0;
  }
  const int rate_low = base_cost[0];
  const int64_t rdmult = ctx->rdmult;
  const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
  const int64_t rd_low = RDCOST(rdmult, rate_low, 0);
  if (rd_low < rd) {
    ctx->qcoeff[ci] = 0;
    ctx->dqcoeff[ci] = 0;
    ctx->levels[get_padded_idx((int)ci, ctx->bhl)] = 0;
    return rate_low;
  }
  return rate;
}

static AOM_FORCE_INLINE int64_t
calc_coeff_dist(tran_low_t tqc, tran_low_t dqc, int shift,
                const qm_val_t *restrict qmatrix, int ci) {
  if (qmatrix == NULL) {
    const int64_t tqc2 = (int64_t)tqc * 2;
    return ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
  }
  const int64_t scaled_qm = (int64_t)qmatrix[ci] << shift;
  const int64_t dist0 = get_coeff_dist_scaled_qm(tqc, 0, scaled_qm);
  return get_coeff_dist_scaled_qm(tqc, dqc, scaled_qm) - dist0;
}

static AOM_NOINLINE int update_coeff_eob_gt1(int si, int ci, tran_low_t qc,
                                             int coeff_ctx, TX_CLASS tx_class,
                                             TxbOptCtx *restrict ctx) {
  const LV_MAP_COEFF_COST *restrict txb_costs = ctx->txb_costs;
  const tran_low_t abs_qc = abs(qc);
  assert(abs_qc >= 2);
  const tran_low_t abs_qc_low = abs_qc - 1;
  const int bhl = ctx->bhl;
  const intptr_t stride = ctx->stride;
  uint8_t *restrict levels = ctx->levels;
  const int sign = (qc < 0) ? 1 : 0;
  const int sign_cost = (ci == 0)
                            ? txb_costs->dc_sign_cost[ctx->dc_sign_ctx][sign]
                            : av1_cost_literal(1);
  const int *const base_cost = txb_costs->base_cost[coeff_ctx];
  int rate, rate_low;
  if (abs_qc == 2) {
    rate = base_cost[2] + sign_cost;
    rate_low = base_cost[1] + sign_cost;
  } else {
    const int br_ctx = get_br_ctx_stride(levels, ci, bhl, stride, tx_class);
    const int *const lps_cost = txb_costs->lps_cost[br_ctx];
    const int base_rate = base_cost[3] + sign_cost;
    if (abs_qc < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
      rate = base_rate + lps_cost[abs_qc - (1 + NUM_BASE_LEVELS)];
      rate_low = (abs_qc == 3)
                     ? (base_cost[2] + sign_cost)
                     : (base_rate + lps_cost[abs_qc - (2 + NUM_BASE_LEVELS)]);
    } else {
      rate = base_rate + get_br_cost(abs_qc, lps_cost);
      rate_low = base_rate + get_br_cost(abs_qc_low, lps_cost);
    }
  }

  const tran_low_t tqc = ctx->tcoeff[ci];
  const tran_low_t dqc = ctx->dqcoeff[ci];
  const int shift = ctx->shift;
  const qm_val_t *restrict qmatrix = ctx->qmatrix;
  int dqv = ctx->dequant_ac;
  if (ci == 0) dqv = ctx->dequant[0];
  if (ctx->iqmatrix != NULL) {
    dqv = ((ctx->iqmatrix[ci] * dqv) + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
  }
  tran_low_t qc_low, dqc_low;
  get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);

  int64_t dist, dist_low;
  if (qmatrix == NULL) {
    const int64_t tqc2 = (int64_t)tqc * 2;
    dist = ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
    dist_low = ((int64_t)dqc_low * (dqc_low - tqc2)) * (1LL << (2 * shift));
  } else {
    const int64_t scaled_qm = (int64_t)qmatrix[ci] << shift;
    const int64_t dist0 = get_coeff_dist_scaled_qm(tqc, 0, scaled_qm);
    dist = get_coeff_dist_scaled_qm(tqc, dqc, scaled_qm) - dist0;
    dist_low = get_coeff_dist_scaled_qm(tqc, dqc_low, scaled_qm) - dist0;
  }

  const int64_t dist_orig = dist;
  const int64_t rdmult = ctx->rdmult;
  int accu_rate = ctx->accu_rate;
  const int64_t accu_dist = ctx->accu_dist;
  int64_t rd = RDCOST(rdmult, accu_rate + rate, accu_dist + dist);
  int lower_level = 0;

  const int min_eob_cutoff = ctx->min_eob_cutoff;
  const int sharpness = ctx->sharpness;
  const int qc_threshold = (si <= min_eob_cutoff) ? 2 : 1;
  const int allow_lower_qc = sharpness ? (abs_qc > qc_threshold) : 1;
  if (allow_lower_qc) {
    const int64_t rd_low =
        RDCOST(rdmult, accu_rate + rate_low, accu_dist + dist_low);
    if (rd_low < rd) {
      lower_level = 1;
      rd = rd_low;
      rate = rate_low;
      dist = dist_low;
    }
  }

  const int new_eob = si + 1;
  if (sharpness == 0 || new_eob >= min_eob_cutoff) {
    const int coeff_ctx_new_eob = get_lower_levels_ctx_eob(bhl, ctx->width, si);
    const int new_eob_cost =
        get_eob_cost(new_eob, ctx->txb_eob_costs, txb_costs, tx_class);
    const int *const base_eob_cost =
        txb_costs->base_eob_cost[coeff_ctx_new_eob];
    int rate_coeff_eob, rate_coeff_eob_low;
    if (abs_qc == 2) {
      rate_coeff_eob = new_eob_cost + base_eob_cost[1] + sign_cost;
      rate_coeff_eob_low = new_eob_cost + base_eob_cost[0] + sign_cost;
    } else {
      const int br_ctx_eob = get_br_ctx_eob(ci, bhl, tx_class);
      const int *const lps_cost_eob = txb_costs->lps_cost[br_ctx_eob];
      const int base_eob_rate = new_eob_cost + base_eob_cost[2] + sign_cost;
      if (abs_qc < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
        rate_coeff_eob =
            base_eob_rate + lps_cost_eob[abs_qc - (1 + NUM_BASE_LEVELS)];
        rate_coeff_eob_low =
            (abs_qc == 3) ? (new_eob_cost + base_eob_cost[1] + sign_cost)
                          : (base_eob_rate +
                             lps_cost_eob[abs_qc - (2 + NUM_BASE_LEVELS)]);
      } else {
        rate_coeff_eob = base_eob_rate + get_br_cost(abs_qc, lps_cost_eob);
        rate_coeff_eob_low =
            base_eob_rate + get_br_cost(abs_qc_low, lps_cost_eob);
      }
    }
    int lower_level_new_eob = 0;
    int64_t dist_new_eob = dist_orig;
    int64_t rd_new_eob = RDCOST(rdmult, rate_coeff_eob, dist_new_eob);
    const int64_t rd_new_eob_low = RDCOST(rdmult, rate_coeff_eob_low, dist_low);
    if (rd_new_eob_low < rd_new_eob) {
      lower_level_new_eob = 1;
      rd_new_eob = rd_new_eob_low;
      rate_coeff_eob = rate_coeff_eob_low;
      dist_new_eob = dist_low;
    }

    if (rd_new_eob < rd) {
      tran_low_t *restrict qcoeff = ctx->qcoeff;
      tran_low_t *restrict dqcoeff = ctx->dqcoeff;
      const int *restrict nz_ci = ctx->nz_ci;
      const int nz_num = ctx->nz_num;
      for (int ni = 0; ni < nz_num; ++ni) {
        int last_ci = nz_ci[ni];
        levels[get_padded_idx(last_ci, bhl)] = 0;
        qcoeff[last_ci] = 0;
        dqcoeff[last_ci] = 0;
      }
      ctx->eob = new_eob;
      ctx->nz_num = 0;
      accu_rate = rate_coeff_eob;
      ctx->accu_dist = dist_new_eob;
      lower_level = lower_level_new_eob;
    } else {
      accu_rate += rate;
      ctx->accu_dist = accu_dist + dist;
    }
  } else {
    accu_rate += rate;
    ctx->accu_dist = accu_dist + dist;
  }

  ctx->nz_ci[ctx->nz_num] = ci;
  ++ctx->nz_num;
  if (lower_level) {
    ctx->qcoeff[ci] = qc_low;
    ctx->dqcoeff[ci] = dqc_low;
    levels[get_padded_idx(ci, bhl)] = AOMMIN(abs_qc_low, INT8_MAX);
  }
  return accu_rate;
}

static AOM_NOINLINE int update_coeff_eob_eq1(int si, int ci, tran_low_t qc,
                                             int coeff_ctx, TX_CLASS tx_class,
                                             TxbOptCtx *restrict ctx) {
  assert(abs(qc) == 1);
  const LV_MAP_COEFF_COST *restrict txb_costs = ctx->txb_costs;
  const int sign_cost = (ci == 0)
                            ? txb_costs->dc_sign_cost[ctx->dc_sign_ctx][qc < 0]
                            : av1_cost_literal(1);
  const int *const base_cost = txb_costs->base_cost[coeff_ctx];
  int rate = base_cost[1] + sign_cost;
  const int bhl = ctx->bhl;
  const int new_eob = si + 1;
  const int coeff_ctx_new_eob = get_lower_levels_ctx_eob(bhl, ctx->width, si);
  const int new_eob_cost =
      get_eob_cost(new_eob, ctx->txb_eob_costs, txb_costs, tx_class);
  const int rate_coeff_eob =
      new_eob_cost + txb_costs->base_eob_cost[coeff_ctx_new_eob][0] + sign_cost;

  const int64_t rdmult = ctx->rdmult;
  int accu_rate = ctx->accu_rate;
  const int64_t accu_dist = ctx->accu_dist;
  int new_eob_wins = 0;
  if (ctx->sharpness != 0) {
    // RDCOST() is linear in distortion, so dist cancels between rd_new_eob
    // and rd; compare directly without computing dist first.
    if (RDCOST(rdmult, rate_coeff_eob, 0) >=
        RDCOST(rdmult, accu_rate + rate, accu_dist)) {
      const int nz_num = ctx->nz_num;
      // Once nz_num exceeds kMaxNzNum, update_coeff_eob_facade() exits to
      // update_coeff_simple_facade() / update_coeff_dc(), which never read
      // accu_dist.
      if (nz_num < kMaxNzNum) {
        ctx->accu_dist =
            accu_dist + calc_coeff_dist(ctx->tcoeff[ci], ctx->dqcoeff[ci],
                                        ctx->shift, ctx->qmatrix, ci);
      }
      ctx->nz_ci[nz_num] = ci;
      ctx->nz_num = nz_num + 1;
      return accu_rate + rate;
    }
    new_eob_wins = 1;
  }

  const int64_t dist_orig = calc_coeff_dist(ctx->tcoeff[ci], ctx->dqcoeff[ci],
                                            ctx->shift, ctx->qmatrix, ci);
  int64_t dist = dist_orig;
  int lower_level = 0;
  if (!new_eob_wins) {
    assert(ctx->sharpness == 0);
    int64_t rd = RDCOST(rdmult, accu_rate + rate, accu_dist + dist);
    const int rate_low = base_cost[0];
    const int64_t rd_low = RDCOST(rdmult, accu_rate + rate_low, accu_dist);
    if (rd_low < rd) {
      lower_level = 1;
      rd = rd_low;
      rate = rate_low;
      dist = 0;
    }
    new_eob_wins = RDCOST(rdmult, rate_coeff_eob, dist_orig) < rd;
  }

  uint8_t *restrict levels = ctx->levels;
  if (new_eob_wins) {
    tran_low_t *restrict qcoeff = ctx->qcoeff;
    tran_low_t *restrict dqcoeff = ctx->dqcoeff;
    int *restrict nz_ci = ctx->nz_ci;
    const int nz_num = ctx->nz_num;
    for (int ni = 0; ni < nz_num; ++ni) {
      int last_ci = nz_ci[ni];
      levels[get_padded_idx(last_ci, bhl)] = 0;
      qcoeff[last_ci] = 0;
      dqcoeff[last_ci] = 0;
    }
    ctx->eob = new_eob;
    ctx->nz_num = 1;
    nz_ci[0] = ci;
    ctx->accu_dist = dist_orig;
    return rate_coeff_eob;
  }

  accu_rate += rate;
  ctx->accu_dist = accu_dist + dist;
  if (lower_level) {
    ctx->qcoeff[ci] = 0;
    ctx->dqcoeff[ci] = 0;
    levels[get_padded_idx(ci, bhl)] = 0;
    return accu_rate;
  }
  ctx->nz_ci[ctx->nz_num] = ci;
  ++ctx->nz_num;
  return accu_rate;
}

static AOM_NOINLINE int update_coeff_eob_nz(int si, int ci, tran_low_t qc,
                                            int coeff_ctx, TX_CLASS tx_class,
                                            TxbOptCtx *restrict ctx) {
  const tran_low_t abs_qc = abs(qc);
  assert(abs_qc >= 1);
  // Skip trellis lowering once si + 1 < min_eob_cutoff with abs_qc <= 2 when
  // sharpness > 0 (since allow_lower_qc == 0 and no future new_eob can fire).
  if (ctx->sharpness != 0 && si + 1 < ctx->min_eob_cutoff && abs_qc <= 2) {
    const LV_MAP_COEFF_COST *restrict txb_costs = ctx->txb_costs;
    const int rate = (ci == 0)
                         ? (txb_costs->base_cost[coeff_ctx][abs_qc] +
                            txb_costs->dc_sign_cost[ctx->dc_sign_ctx][qc < 0])
                         : txb_costs->base_cost[coeff_ctx][4 + abs_qc];
    ctx->nz_ci[ctx->nz_num] = ci;
    ++ctx->nz_num;
    return ctx->accu_rate + rate;
  }
  if (abs_qc > 1) {
    return update_coeff_eob_gt1(si, ci, qc, coeff_ctx, tx_class, ctx);
  }
  return update_coeff_eob_eq1(si, ci, qc, coeff_ctx, tx_class, ctx);
}

static inline void update_skip(int *accu_rate, int64_t accu_dist, int *eob,
                               int nz_num, int *nz_ci, int64_t rdmult,
                               int skip_cost, int non_skip_cost,
                               tran_low_t *qcoeff, tran_low_t *dqcoeff) {
  const int64_t rd = RDCOST(rdmult, *accu_rate + non_skip_cost, accu_dist);
  const int64_t rd_new_eob = RDCOST(rdmult, skip_cost, 0);
  if (rd_new_eob < rd) {
    for (int i = 0; i < nz_num; ++i) {
      const int ci = nz_ci[i];
      qcoeff[ci] = 0;
      dqcoeff[ci] = 0;
      // no need to set up levels because this is the last step
      // levels[get_padded_idx(ci, bhl)] = 0;
    }
    *accu_rate = 0;
    *eob = 0;
  }
}

// TODO(angiebird): use this function whenever it's possible
static inline int get_tx_type_cost(const MACROBLOCK *x, const MACROBLOCKD *xd,
                                   int plane, TX_SIZE tx_size, TX_TYPE tx_type,
                                   int reduced_tx_set_used) {
  if (plane > 0) return 0;

  const MB_MODE_INFO *mbmi = xd->mi[0];
  const int is_inter = is_inter_block(mbmi);
  const int ext_tx_set = get_ext_tx_set(tx_size, is_inter, reduced_tx_set_used);
  if (ext_tx_set > 0 && !xd->lossless[mbmi->segment_id]) {
    const TX_SIZE square_tx_size = txsize_sqr_map[tx_size];
    if (is_inter) {
      return x->mode_costs
          .inter_tx_type_costs[ext_tx_set][square_tx_size][tx_type];
    } else {
      PREDICTION_MODE intra_dir;
      if (mbmi->filter_intra_mode_info.use_filter_intra)
        intra_dir =
            fimode_to_intradir[mbmi->filter_intra_mode_info.filter_intra_mode];
      else
        intra_dir = mbmi->mode;
      return x->mode_costs
          .intra_tx_type_costs[ext_tx_set][square_tx_size][intra_dir][tx_type];
    }
  }
  return 0;
}

static AOM_FORCE_INLINE void update_coeff_eob_facade(
    int *si, TX_SIZE tx_size, TX_CLASS tx_class, int bhl, intptr_t stride,
    const int16_t *restrict scan, const LV_MAP_COEFF_COST *restrict txb_costs,
    const tran_low_t *qcoeff, const uint8_t *levels, int max_nz_num,
    TxbOptCtx *ctx) {
  int s = *si;
  int local_rate = ctx->accu_rate;
  const int8_t *const nz_map_ctx =
      (tx_class == TX_CLASS_2D) ? av1_nz_map_ctx_offset[tx_size] : NULL;
  const int (*base_cost)[8] = txb_costs->base_cost;
  while (s >= 1 && ctx->nz_num <= max_nz_num) {
    int ci;
    tran_low_t qc;
    int coeff_ctx;
    do {
      ci = scan[s];
      coeff_ctx = get_lower_levels_ctx_simple_fast(levels, ci, bhl, stride,
                                                   nz_map_ctx, tx_class);
      qc = qcoeff[ci];
      if (qc != 0) break;
      local_rate += base_cost[coeff_ctx][0];
    } while (--s >= 1);
    if (s < 1) break;
    ctx->accu_rate = local_rate;
    local_rate = update_coeff_eob_nz(s, ci, qc, coeff_ctx, tx_class, ctx);
    --s;
  }
  ctx->accu_rate = local_rate;
  *si = s;
}

static AOM_FORCE_INLINE void update_coeff_simple_facade(
    int si, TX_SIZE tx_size, TX_CLASS tx_class, int bhl, intptr_t stride,
    const int16_t *restrict scan, const LV_MAP_COEFF_COST *restrict txb_costs,
    const tran_low_t *qcoeff, const uint8_t *levels, int sharpness,
    TxbOptCtx *ctx) {
  assert(si >= 1);
  const int16_t *scan_p = scan + si;
  const int16_t *const scan_end = scan + 1;
  int local_rate = ctx->accu_rate;
  const int8_t *const nz_map_ctx =
      (tx_class == TX_CLASS_2D) ? av1_nz_map_ctx_offset[tx_size] : NULL;
  const int (*const local_base_cost)[8] = txb_costs->base_cost;
  if (sharpness != 0) {
    for (;;) {
      intptr_t ci;
      tran_low_t qc;
      int coeff_ctx;
      for (;;) {
        ci = *scan_p;
        assert(ci > 0);
        coeff_ctx = get_lower_levels_ctx_simple_fast(
            levels, (int)ci, bhl, stride, nz_map_ctx, tx_class);
        qc = qcoeff[ci];
        if ((unsigned int)(qc + 1) > 2) break;
        local_rate += local_base_cost[coeff_ctx][4 + (qc & 1)];
        if (--scan_p < scan_end) goto simple_done;
      }
      local_rate += update_coeff_simple_gt1(ci, qc, coeff_ctx, tx_class, ctx);
      if (--scan_p < scan_end) break;
    }
  } else {
    for (;;) {
      intptr_t ci;
      tran_low_t qc;
      int coeff_ctx;
      for (;;) {
        ci = *scan_p;
        assert(ci > 0);
        coeff_ctx = get_lower_levels_ctx_simple_fast(
            levels, (int)ci, bhl, stride, nz_map_ctx, tx_class);
        qc = qcoeff[ci];
        if (qc != 0) break;
        local_rate += local_base_cost[coeff_ctx][0];
        if (--scan_p < scan_end) goto simple_done;
      }
      local_rate += update_coeff_simple_nz(ci, qc, coeff_ctx, tx_class, ctx);
      if (--scan_p < scan_end) break;
    }
  }
simple_done:
  ctx->accu_rate = local_rate;
}

static inline int64_t get_txb_rdmult(const struct AV1_COMP *cpi,
                                     const MACROBLOCK *x, const MACROBLOCKD *xd,
                                     int plane, PLANE_TYPE plane_type,
                                     int sharpness, int *is_noise_pattern_out) {
  const MB_MODE_INFO *mbmi = xd->mi[0];
  const int is_inter = is_inter_block(mbmi);
  int is_noise_pattern = 0;
#if CONFIG_AV1_HIGHBITDEPTH
  if (xd->bd > 8 && sharpness == 3 && plane == AOM_PLANE_Y) {
    int64_t src_var, rec_var;
    av1_get_variance_stats(x, &src_var, &rec_var);
    if (src_var > rec_var) {
      const int num_pixels =
          block_size_wide[mbmi->bsize] * block_size_high[mbmi->bsize];
      const int64_t src_var_per_px = src_var / num_pixels;
      if (src_var_per_px < 64) {
        is_noise_pattern = 1;
      }
    }
  }
#else
  (void)plane;
#endif
  if (is_noise_pattern_out != NULL) *is_noise_pattern_out = is_noise_pattern;
  const int rshift = (cpi->oxcf.tune_cfg.tuning == AOM_TUNE_IQ ||
                      cpi->oxcf.tune_cfg.tuning == AOM_TUNE_SSIMULACRA2)
                         ? 7
                         : (is_noise_pattern ? 6 : 5);
  const int (*trellis_rd_mult)[2] = cpi->sf.tx_sf.use_chroma_trellis_rd_mult
                                        ? plane_rd_mult_chroma
                                        : plane_rd_mult;
  return ROUND_POWER_OF_TWO(
      (int64_t)x->rdmult * (8 - sharpness) *
          (trellis_rd_mult[is_inter][plane_type] << (2 * (xd->bd - 8))),
      rshift);
}

// 2D scans are diagonal: the first 10 (36) positions stay in columns 0..3
// (0..7 when height >= 8). Neighbor reads reach col + 2, which falls inside
// the TX_PAD_BOTTOM (4) zero-padded trailing columns past the initialized
// width.
static AOM_FORCE_INLINE int get_init_levels_width_2d(int width, int bhl,
                                                     int eob) {
  static_assert(TX_PAD_BOTTOM == 4, "");
  assert(width >= 4 && (width & 3) == 0);
  assert(bhl >= MIN_TX_SIZE_LOG2 && bhl <= MAX_TX_SIZE_LOG2 - 1);
  assert(eob > 1);
  if (eob <= 10) return 4;
  if (eob <= 36 && bhl >= 3) return AOMMIN(width, 8);
  return width;
}

// Used by av1_optimize_txb_multi() for non-QM 2D blocks with si <= 3
// (eob <= 5, sharpness != 0) before RTCD dispatch.
static AOM_FORCE_INLINE int optimize_txb_2d_fast(
    const MACROBLOCK *x, const MACROBLOCKD *xd, const AV1_COMMON *cm,
    const struct macroblock_plane *p, int plane, int block, TX_SIZE tx_size,
    TX_TYPE tx_type, const TXB_CTX *txb_ctx, const LV_MAP_COEFF_COST *txb_costs,
    const int16_t *scan, const tran_low_t *qcoeff, int si, int ci,
    tran_low_t last_abs_qc, int accu_rate, int *rate_cost) {
  assert(tx_type_to_class[tx_type] == TX_CLASS_2D);
  uint8_t entropy_ctx = 0;
  if (!optimize_txb_2d_fast_core(tx_size, txb_costs, scan, qcoeff, si, ci,
                                 last_abs_qc, txb_ctx->dc_sign_ctx, &accu_rate,
                                 &entropy_ctx)) {
    return 0;
  }
  p->txb_entropy_ctx[block] = entropy_ctx;
  const int tx_type_cost = get_tx_type_cost(x, xd, plane, tx_size, tx_type,
                                            cm->features.reduced_tx_set_used);
  *rate_cost = accu_rate + txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][0] +
               tx_type_cost;
  return 1;
}

// Precondition: each packed byte of |w| is <= 128 (SSE4.1/AVX2
// av1_txb_init_levels maps -32768 to 0x80) so adding 0x7c never carries across
// byte lanes.
static AOM_FORCE_INLINE int sum_clamp3_u32(uint32_t w) {
#ifndef NDEBUG
  for (int b = 0; b < 4; ++b) {
    assert(((w >> (b * 8)) & 0xffU) <= 128U);
  }
#endif
  const uint32_t gt3 = (w + 0x7c7c7c7cU) & 0x80808080U;
  const uint32_t m = gt3 >> 7;
  const uint32_t clamped = (w | ((m << 1) + m)) & 0x03030303U;
  uint32_t s = clamped + (clamped >> 16);
  s += s >> 8;
  return (int)(s & 0x0fU);
}

static AOM_FORCE_INLINE int get_lower_levels_ctx_opt_2d(
    const uint8_t *levels, int coeff_idx, int bhl,
    const int8_t *nz_map_ctx_offset, const int16_t *padded_idx_tbl) {
  assert(bhl >= MIN_TX_SIZE_LOG2 && bhl <= MAX_TX_SIZE_LOG2 - 1);
  assert(coeff_idx > 0);
  const int stride = (1 << bhl) + TX_PAD_HOR;
  const uint8_t *const nb = levels + padded_idx_tbl[coeff_idx];
  uint16_t nb_col0, nb_col1;
  memcpy(&nb_col0, nb + 1, sizeof(nb_col0));
  memcpy(&nb_col1, nb + stride, sizeof(nb_col1));
  const uint32_t w = (uint32_t)nb_col0 | ((uint32_t)nb_col1 << 16);
  const int nb_col2 = nb[2 * stride];
  const int mag = sum_clamp3_u32(w) + AOMMIN(nb_col2, 3);
  const int ctx = AOMMIN((mag + 1) >> 1, 4);
  return ctx + nz_map_ctx_offset[coeff_idx];
}

/*!\cond */
typedef struct {
  int accu_rate;
  int64_t accu_dist;
  int eob;
  int nz_num;
  int si;
  int nz_ci[kMaxNzNum + 1];
} Txb2dSparseState;
/*!\endcond */

// Sparse 2D EOB pass (without qmatrix/iqmatrix): while local_nz_num <= 2, track
// the <= 5 scan-ordered 2D predecessor neighbors of each active nonzero in a
// 64-bit sliding mask aligned to local_si (bit 0 == local_si). Eliminates
// per-coeff (row, col) coordinate math, neighbor-band checks, and out-of-line
// helpers on both zeros and nonzeros.
// Kept out-of-line so the si <= 3 direct-qcoeff fast path in
// av1_optimize_txb_2d_c() stays small and spill-free.
static AOM_NOINLINE void update_coeff_eob_facade_2d(
    Txb2dSparseState *restrict state, TX_SIZE tx_size, int64_t rdmult,
    tran_low_t *restrict qcoeff, tran_low_t *restrict dqcoeff,
    const OptimizeTxb2dParams *restrict params) {
  assert(state->nz_num == 1);
  int local_rate = state->accu_rate;
  int64_t local_dist = state->accu_dist;
  int local_eob = state->eob;
  int local_nz_num = state->nz_num;
  int local_si = state->si;
  int *const nz_ci = state->nz_ci;

  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = 1 << bhl;
  const int row_mask = height - 1;
  const int shift = av1_get_tx_scale(tx_size);
  const int16_t *const dequant = params->dequant;
  const int16_t *const scan = params->scan_order->scan;
  const int16_t *const iscan = params->scan_order->iscan;
  const int *const eob_cost_2d = params->eob_cost_2d;
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const tran_low_t *const tcoeff = params->tcoeff;
  const int dc_sign_ctx = params->dc_sign_ctx;
  const int sharpness = params->sharpness;
  const int min_eob_cutoff = params->is_noise_pattern ? 8 : 5;

  const int off21_min_si = get_off21_min_si_2d(tx_size);
  const int8_t *const nz_map_ctx_offset = av1_nz_map_ctx_offset[tx_size];
  const int (*const base_cost)[8] = txb_costs->base_cost;
  const int (*const base_eob_cost)[4] = txb_costs->base_eob_cost;
  const int (*const lps_cost)[16] = txb_costs->lps_cost;
  const int base_cost_21_0 = base_cost[21][0];
  const int dqv_ac = dequant[1];
  const int lit = av1_cost_literal(1);

  const int ci0 = nz_ci[0];
  int mag0 = AOMMIN(abs(qcoeff[ci0]), 3);
  int mag1 = 0;
  assert(local_si == local_eob - 2);
  uint64_t nb0 =
      build_nb_mask_2d(ci0, local_eob - 1, height, row_mask, bhl, iscan);
  uint64_t nb1 = 0;

  while (local_si >= 1 && local_nz_num <= kMaxNzNum) {
    assert(local_nz_num == 1 || local_nz_num == 2);
    const int ci = scan[local_si];
    const tran_low_t qc = qcoeff[ci];
    if (qc == 0) {
      if (local_si >= off21_min_si) {
        const int si_hi = local_si;
        assert(nz_map_ctx_offset[ci] == 21);
        --local_si;
        while (local_si >= off21_min_si && qcoeff[scan[local_si]] == 0) {
          assert(nz_map_ctx_offset[scan[local_si]] == 21);
          --local_si;
        }
        const unsigned run_len = (unsigned)(si_hi - local_si);
        local_rate += (int)run_len * base_cost_21_0;
        if ((nb0 | nb1) != 0) {
          uint64_t m0 = nb0;
          uint64_t m1 = nb1;
          if (run_len < 64u) {
            const uint64_t rmask = ((uint64_t)1 << run_len) - 1u;
            m0 &= rmask;
            m1 &= rmask;
            nb0 >>= run_len;
            nb1 >>= run_len;
          } else {
            nb0 = 0;
            nb1 = 0;
          }
          if ((m0 | m1) != 0) {
            if (m1 == 0) {
              const int ctx_delta0 = (mag0 + 1) >> 1;
              local_rate += popcnt_small_u64(m0) *
                            (base_cost[21 + ctx_delta0][0] - base_cost_21_0);
            } else {
              const int count0 = popcnt_small_u64(m0 & ~m1);
              const int count1 = popcnt_small_u64(m1 & ~m0);
              const int count_both = popcnt_small_u64(m0 & m1);
              const int ctx_delta0 = (mag0 + 1) >> 1;
              const int ctx_delta1 = (mag1 + 1) >> 1;
              const int ctx_delta_both = (mag0 + mag1 + 1) >> 1;
              local_rate +=
                  count0 * (base_cost[21 + ctx_delta0][0] - base_cost_21_0) +
                  count1 * (base_cost[21 + ctx_delta1][0] - base_cost_21_0) +
                  count_both *
                      (base_cost[21 + ctx_delta_both][0] - base_cost_21_0);
            }
          }
        }
      } else if ((nb0 | nb1) == 0) {
        local_rate += base_cost[nz_map_ctx_offset[ci]][0];
        --local_si;
        while (local_si >= 1) {
          const int zci = scan[local_si];
          if (qcoeff[zci] != 0) break;
          local_rate += base_cost[nz_map_ctx_offset[zci]][0];
          --local_si;
        }
      } else {
        int zci = ci;
        for (;;) {
          const int stats = ((nb0 & 1u) ? mag0 : 0) + ((nb1 & 1u) ? mag1 : 0);
          local_rate +=
              base_cost[nz_map_ctx_offset[zci] + ((stats + 1) >> 1)][0];
          nb0 >>= 1;
          nb1 >>= 1;
          --local_si;
          if (local_si < 1) break;
          zci = scan[local_si];
          if (qcoeff[zci] != 0) break;
        }
      }
      continue;
    }

    assert(local_si != local_eob - 1);
    assert(ci > 0);
    const int stats = ((nb0 & 1u) ? mag0 : 0) + ((nb1 & 1u) ? mag1 : 0);
    assert(stats <= 6);
    const int coeff_ctx = ((stats + 1) >> 1) + nz_map_ctx_offset[ci];
    const tran_low_t abs_qc = abs(qc);
    const int new_eob = local_si + 1;
    const int allow_new_eob = (sharpness == 0 || new_eob >= min_eob_cutoff);
    int reset_eob = 0;
    tran_low_t final_abs_qc = abs_qc;

    if (abs_qc == 1) {
      const int rate = base_cost[coeff_ctx][1] + lit;
      if (sharpness != 0) {
        if (!allow_new_eob) {
          local_rate += rate;
          goto update_nz_state;
        }
        const int coeff_ctx_new_eob =
            get_lower_levels_ctx_eob(bhl, width, local_si);
        const int new_eob_cost =
            get_eob_cost_2d(new_eob, eob_cost_2d, txb_costs);
        const int rate_coeff_eob =
            new_eob_cost + base_eob_cost[coeff_ctx_new_eob][0] + lit;
        // RDCOST() is linear in distortion, so dist cancels between rd_new_eob
        // and rd.
        if (RDCOST(rdmult, rate_coeff_eob, 0) <
            RDCOST(rdmult, local_rate + rate, local_dist)) {
          const tran_low_t tqc = tcoeff[ci];
          const tran_low_t dqc = dqcoeff[ci];
          const int64_t dist =
              ((int64_t)dqc * (dqc - (int64_t)tqc * 2)) * (1LL << (2 * shift));
          const int last_ci0 = nz_ci[0];
          qcoeff[last_ci0] = 0;
          dqcoeff[last_ci0] = 0;
          if (local_nz_num == 2) {
            const int last_ci1 = nz_ci[1];
            qcoeff[last_ci1] = 0;
            dqcoeff[last_ci1] = 0;
          }
          local_eob = new_eob;
          local_rate = rate_coeff_eob;
          local_dist = dist;
          reset_eob = 1;
          goto update_nz_state;
        }
        local_rate += rate;
        if (local_nz_num < kMaxNzNum) {
          const tran_low_t tqc = tcoeff[ci];
          const tran_low_t dqc = dqcoeff[ci];
          local_dist +=
              ((int64_t)dqc * (dqc - (int64_t)tqc * 2)) * (1LL << (2 * shift));
        }
        goto update_nz_state;
      }

      const tran_low_t tqc = tcoeff[ci];
      const tran_low_t dqc = dqcoeff[ci];
      const int64_t dist_orig =
          ((int64_t)dqc * (dqc - (int64_t)tqc * 2)) * (1LL << (2 * shift));
      int64_t dist = dist_orig;
      const int rate_low = base_cost[coeff_ctx][0];
      int rate_keep = rate;
      int64_t rd = RDCOST(rdmult, local_rate + rate_keep, local_dist + dist);
      const int64_t rd_low = RDCOST(rdmult, local_rate + rate_low, local_dist);
      int lower_level = 0;
      if (rd_low < rd) {
        lower_level = 1;
        rd = rd_low;
        rate_keep = rate_low;
        dist = 0;
      }
      const int coeff_ctx_new_eob =
          get_lower_levels_ctx_eob(bhl, width, local_si);
      const int new_eob_cost = get_eob_cost_2d(new_eob, eob_cost_2d, txb_costs);
      const int rate_coeff_eob =
          new_eob_cost + base_eob_cost[coeff_ctx_new_eob][0] + lit;
      const int64_t rd_new_eob = RDCOST(rdmult, rate_coeff_eob, dist_orig);
      if (rd_new_eob < rd) {
        const int last_ci0 = nz_ci[0];
        qcoeff[last_ci0] = 0;
        dqcoeff[last_ci0] = 0;
        if (local_nz_num == 2) {
          const int last_ci1 = nz_ci[1];
          qcoeff[last_ci1] = 0;
          dqcoeff[last_ci1] = 0;
        }
        local_eob = new_eob;
        local_rate = rate_coeff_eob;
        local_dist = dist_orig;
        reset_eob = 1;
        goto update_nz_state;
      }
      if (lower_level) {
        qcoeff[ci] = 0;
        dqcoeff[ci] = 0;
        local_rate += rate_keep;
        nb0 >>= 1;
        nb1 >>= 1;
        --local_si;
        continue;
      }
      local_rate += rate_keep;
      local_dist += dist;
      goto update_nz_state;
    }

    const int qc_threshold = (local_si <= min_eob_cutoff) ? 2 : 1;
    const int allow_lower_qc = sharpness ? abs_qc > qc_threshold : 1;
    if (!allow_lower_qc && !allow_new_eob) {
      assert(abs_qc == 2);
      local_rate += base_cost[coeff_ctx][2] + lit;
      goto update_nz_state;
    }

    {
      const tran_low_t tqc = tcoeff[ci];
      const tran_low_t dqc = dqcoeff[ci];
      const int sign = (qc < 0) ? 1 : 0;
      const int64_t tqc2 = (int64_t)tqc * 2;
      int64_t dist = ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
      tran_low_t qc_low, dqc_low;
      get_qc_dqc_low(abs_qc, sign, dqv_ac, shift, &qc_low, &dqc_low);
      const tran_low_t abs_qc_low = abs_qc - 1;
      const int64_t dist_low =
          ((int64_t)dqc_low * (dqc_low - tqc2)) * (1LL << (2 * shift));

      int br_ctx = 0;
      int br_base = 0;
      if (abs_qc > NUM_BASE_LEVELS) {
        const int row = ci & row_mask;
        const int col = ci >> bhl;
        int br_mag = 0;
        const int nz_ci0 = nz_ci[0];
        const unsigned dr0 = (unsigned)((nz_ci0 & row_mask) - row);
        const unsigned dc0 = (unsigned)((nz_ci0 >> bhl) - col);
        if ((dr0 | dc0) <= 1u) {
          br_mag = AOMMIN(abs(qcoeff[nz_ci0]), INT8_MAX);
        }
        if (local_nz_num == 2) {
          const int nz_ci1 = nz_ci[1];
          const unsigned dr1 = (unsigned)((nz_ci1 & row_mask) - row);
          const unsigned dc1 = (unsigned)((nz_ci1 >> bhl) - col);
          if ((dr1 | dc1) <= 1u) {
            br_mag += AOMMIN(abs(qcoeff[nz_ci1]), INT8_MAX);
          }
        }
        br_base = ((row | col) < 2) ? 7 : 14;
        br_ctx = AOMMIN((br_mag + 1) >> 1, 6) + br_base;
      }
      int rate_low = 0;
      int rate = get_two_coeff_cost_simple_br_ctx(
          abs_qc, coeff_ctx, br_ctx, base_cost, lps_cost, &rate_low);
      int64_t rd = RDCOST(rdmult, local_rate + rate, local_dist + dist);
      int lower_level = 0;
      const int64_t dist_orig = dist;
      if (allow_lower_qc) {
        const int64_t rd_low =
            RDCOST(rdmult, local_rate + rate_low, local_dist + dist_low);
        if (rd_low < rd) {
          lower_level = 1;
          rd = rd_low;
          rate = rate_low;
          dist = dist_low;
        }
      }

      if (allow_new_eob) {
        const int coeff_ctx_new_eob =
            get_lower_levels_ctx_eob(bhl, width, local_si);
        const int new_eob_cost =
            get_eob_cost_2d(new_eob, eob_cost_2d, txb_costs);
        int br_cost_eob = 0;
        int br_cost_eob_low = 0;
        if (abs_qc > NUM_BASE_LEVELS) {
          br_cost_eob = get_br_cost(abs_qc, lps_cost[br_base]);
          if (abs_qc_low > NUM_BASE_LEVELS) {
            br_cost_eob_low = get_br_cost(abs_qc_low, lps_cost[br_base]);
          }
        }
        int rate_coeff_eob =
            new_eob_cost +
            base_eob_cost[coeff_ctx_new_eob][AOMMIN(abs_qc, 3) - 1] + lit +
            br_cost_eob;
        int64_t dist_new_eob = dist_orig;
        int64_t rd_new_eob = RDCOST(rdmult, rate_coeff_eob, dist_new_eob);
        int lower_level_new_eob = 0;
        const int rate_coeff_eob_low =
            new_eob_cost +
            base_eob_cost[coeff_ctx_new_eob][AOMMIN(abs_qc_low, 3) - 1] + lit +
            br_cost_eob_low;
        const int64_t rd_new_eob_low =
            RDCOST(rdmult, rate_coeff_eob_low, dist_low);
        if (rd_new_eob_low < rd_new_eob) {
          lower_level_new_eob = 1;
          rd_new_eob = rd_new_eob_low;
          rate_coeff_eob = rate_coeff_eob_low;
          dist_new_eob = dist_low;
        }
        if (rd_new_eob < rd) {
          const int last_ci0 = nz_ci[0];
          qcoeff[last_ci0] = 0;
          dqcoeff[last_ci0] = 0;
          if (local_nz_num == 2) {
            const int last_ci1 = nz_ci[1];
            qcoeff[last_ci1] = 0;
            dqcoeff[last_ci1] = 0;
          }
          local_eob = new_eob;
          reset_eob = 1;
          local_rate = rate_coeff_eob;
          local_dist = dist_new_eob;
          lower_level = lower_level_new_eob;
        }
      }
      if (!reset_eob) {
        local_rate += rate;
        local_dist += dist;
      }

      if (lower_level) {
        qcoeff[ci] = qc_low;
        dqcoeff[ci] = dqc_low;
        final_abs_qc = abs_qc_low;
      }
    }

  update_nz_state:
    if (reset_eob) local_nz_num = 0;
    nz_ci[local_nz_num] = ci;
    if (local_nz_num <= 1) {
      const uint64_t new_nb =
          build_nb_mask_2d(ci, local_si, height, row_mask, bhl, iscan);
      const int new_mag = AOMMIN(final_abs_qc, 3);
      if (local_nz_num == 0) {
        mag0 = new_mag;
        nb0 = new_nb;
        nb1 = 0;
        mag1 = 0;
      } else {
        mag1 = new_mag;
        nb0 >>= 1;
        nb1 = new_nb;
      }
    }
    ++local_nz_num;
    --local_si;
  }

  if (local_si == 0 && local_nz_num <= kMaxNzNum) {
    assert(scan[0] == 0);
    const tran_low_t qc = qcoeff[0];
    if (qc == 0) {
      local_rate += base_cost[0][0];
    } else {
      const tran_low_t abs_qc = abs(qc);
      const int sign = (qc < 0) ? 1 : 0;
      const int sign_cost = txb_costs->dc_sign_cost[dc_sign_ctx][sign];
      if (sharpness != 0 && abs_qc <= 2) {
        local_rate += base_cost[0][abs_qc] + sign_cost;
        nz_ci[local_nz_num] = 0;
        ++local_nz_num;
      } else {
        int lower_level = 0;
        const tran_low_t tqc = tcoeff[0];
        const tran_low_t dqc = dqcoeff[0];
        const int64_t tqc2 = (int64_t)tqc * 2;
        int64_t dist = ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
        const int64_t dist_orig = dist;
        tran_low_t qc_low = 0, dqc_low = 0;
        tran_low_t abs_qc_low = 0;
        int64_t dist_low = 0;
        int rate_low, rate;

        if (abs_qc == 1) {
          assert(sharpness == 0);
          rate_low = base_cost[0][0];
          rate = base_cost[0][1] + sign_cost;
        } else {
          get_qc_dqc_low(abs_qc, sign, dequant[0], shift, &qc_low, &dqc_low);
          abs_qc_low = abs_qc - 1;
          dist_low =
              ((int64_t)dqc_low * (dqc_low - tqc2)) * (1LL << (2 * shift));
          int br_cost = 0, br_cost_low = 0;
          if (abs_qc > NUM_BASE_LEVELS) {
            int br_mag = 0;
            const int nci0 = nz_ci[0];
            if ((unsigned)((nci0 & row_mask) | (nci0 >> bhl)) <= 1u) {
              br_mag = AOMMIN(abs(qcoeff[nci0]), INT8_MAX);
            }
            if (local_nz_num == 2) {
              const int nci1 = nz_ci[1];
              if ((unsigned)((nci1 & row_mask) | (nci1 >> bhl)) <= 1u) {
                br_mag += AOMMIN(abs(qcoeff[nci1]), INT8_MAX);
              }
            }
            const int br_ctx = AOMMIN((br_mag + 1) >> 1, 6);
            br_cost = get_br_cost(abs_qc, lps_cost[br_ctx]);
            if (abs_qc_low > NUM_BASE_LEVELS) {
              br_cost_low = get_br_cost(abs_qc_low, lps_cost[br_ctx]);
            }
          }
          rate = base_cost[0][AOMMIN(abs_qc, 3)] + sign_cost + br_cost;
          rate_low =
              base_cost[0][AOMMIN(abs_qc_low, 3)] + sign_cost + br_cost_low;
        }

        int64_t rd = RDCOST(rdmult, local_rate + rate, local_dist + dist);
        const int64_t rd_low =
            RDCOST(rdmult, local_rate + rate_low, local_dist + dist_low);
        if (rd_low < rd) {
          lower_level = 1;
          rd = rd_low;
          rate = rate_low;
          dist = dist_low;
        }

        int reset_eob = 0;
        if (sharpness == 0) {
          const int new_eob_cost = eob_cost_2d[0];
          int lower_level_new_eob = 0;
          int rate_coeff_eob;
          int64_t dist_new_eob = dist_orig;
          int64_t rd_new_eob;
          if (abs_qc == 1) {
            rate_coeff_eob = new_eob_cost + base_eob_cost[0][0] + sign_cost;
            rd_new_eob = RDCOST(rdmult, rate_coeff_eob, dist_new_eob);
          } else {
            int br_cost_eob = 0, br_cost_eob_low = 0;
            if (abs_qc > NUM_BASE_LEVELS) {
              br_cost_eob = get_br_cost(abs_qc, lps_cost[0]);
              if (abs_qc_low > NUM_BASE_LEVELS) {
                br_cost_eob_low = get_br_cost(abs_qc_low, lps_cost[0]);
              }
            }
            rate_coeff_eob = new_eob_cost +
                             base_eob_cost[0][AOMMIN(abs_qc, 3) - 1] +
                             sign_cost + br_cost_eob;
            rd_new_eob = RDCOST(rdmult, rate_coeff_eob, dist_new_eob);
            const int rate_coeff_eob_low =
                new_eob_cost + base_eob_cost[0][AOMMIN(abs_qc_low, 3) - 1] +
                sign_cost + br_cost_eob_low;
            const int64_t rd_new_eob_low =
                RDCOST(rdmult, rate_coeff_eob_low, dist_low);
            if (rd_new_eob_low < rd_new_eob) {
              lower_level_new_eob = 1;
              rd_new_eob = rd_new_eob_low;
              rate_coeff_eob = rate_coeff_eob_low;
              dist_new_eob = dist_low;
            }
          }
          if (rd_new_eob < rd) {
            assert(local_nz_num == 1 || local_nz_num == 2);
            const int last_ci0 = nz_ci[0];
            qcoeff[last_ci0] = 0;
            dqcoeff[last_ci0] = 0;
            if (local_nz_num == 2) {
              const int last_ci1 = nz_ci[1];
              qcoeff[last_ci1] = 0;
              dqcoeff[last_ci1] = 0;
            }
            local_eob = 1;
            local_nz_num = 0;
            local_rate = rate_coeff_eob;
            local_dist = dist_new_eob;
            lower_level = lower_level_new_eob;
            reset_eob = 1;
          }
        }
        if (!reset_eob) {
          local_rate += rate;
          local_dist += dist;
        }
        if (lower_level) {
          qcoeff[0] = qc_low;
          dqcoeff[0] = dqc_low;
        }
        if (qcoeff[0]) {
          nz_ci[local_nz_num] = 0;
          ++local_nz_num;
        }
      }
    }
    --local_si;
  }

  state->accu_rate = local_rate;
  state->accu_dist = local_dist;
  state->eob = local_eob;
  state->nz_num = local_nz_num;
  state->si = local_si;
}

// Portable C reference for fused 2D simple AC trellis pass (si..1) without
// qmatrix/iqmatrix. Initializes padded levels[] over the active column prefix
// and evaluates update_coeff_simple in reverse scan order.
// Kept out-of-line so the 1312-byte levels_buf[TX_PAD_2D] stack frame stays
// out of av1_optimize_txb_2d_c()'s sparse nz_num <= 2 fast path.
static AOM_NOINLINE int optimize_txb_simple_2d(
    int si, int eob, TX_SIZE tx_size, int64_t rdmult, int dqv_ac, int sharpness,
    const int16_t *const scan, const LV_MAP_COEFF_COST *const txb_costs,
    const tran_low_t *const tcoeff, tran_low_t *const qcoeff,
    tran_low_t *const dqcoeff, int *const cul_ac_out) {
  assert(si >= 1 && si < eob - 1);
  const TX_SIZE adj_tx = av1_get_adjusted_tx_size(tx_size);
  const int width = tx_size_wide[adj_tx];
  const int height = tx_size_high[adj_tx];
  const int bhl = tx_size_high_log2[adj_tx];
  const int shift = av1_get_tx_scale(tx_size);
  const int si_pos = scan[si];
  const int eob_pos = scan[eob - 1];
  const int d_si = (si_pos & (height - 1)) + (si_pos >> bhl);
  const int d_max = (eob_pos & (height - 1)) + (eob_pos >> bhl);
  const int max_col = AOMMIN(d_si + 2, d_max);
  // Align to 64-coeff blocks (height == 4 uses 4 columns = 16 coeffs, matching
  // Highway TxbInitLevels width alignment preconditions).
  const int col_align = (height == 4) ? 4 : (64 >> bhl);
  const int init_cols = AOMMIN((max_col + col_align) & ~(col_align - 1), width);
  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);
  av1_txb_init_levels(qcoeff, init_cols, height, levels);

  const int8_t *const nz_map_ctx_offset = av1_nz_map_ctx_offset[tx_size];
  const int16_t *const padded_idx_tbl =
      av1_txb_padded_idx[bhl - MIN_TX_SIZE_LOG2];
  const int (*const base_cost_tbl)[8] = txb_costs->base_cost;
  const int (*const lps_cost_tbl)[16] = txb_costs->lps_cost;

  int local_rate = 0;
  int cul_ac = 0;
  for (int local_si = si; local_si >= 1; --local_si) {
    const int ci = scan[local_si];
    const tran_low_t qc = qcoeff[ci];
    const int coeff_ctx = get_lower_levels_ctx_opt_2d(
        levels, ci, bhl, nz_map_ctx_offset, padded_idx_tbl);
    if (qc == 0) {
      local_rate += base_cost_tbl[coeff_ctx][0];
      continue;
    }
    const tran_low_t abs_qc = abs(qc);
    const tran_low_t abs_tqc = abs(tcoeff[ci]);
    const tran_low_t abs_dqc = abs(dqcoeff[ci]);
    if (abs_qc == 1) {
      const int *const bc = base_cost_tbl[coeff_ctx];
      const int rate = bc[1] + av1_cost_literal(1);
      if (abs_dqc < abs_tqc || sharpness != 0) {
        local_rate += rate;
        if (cul_ac < COEFF_CONTEXT_MASK) ++cul_ac;
        continue;
      }
      const int64_t dist_diff_0 =
          ((int64_t)abs_dqc * (abs_dqc - ((int64_t)abs_tqc * 2))) *
          (1LL << (2 * shift));
      const int rate_low = bc[0];
      const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
      const int64_t rd_low = RDCOST(rdmult, rate_low, 0);
      if (rd_low < rd) {
        qcoeff[ci] = 0;
        dqcoeff[ci] = 0;
        levels[padded_idx_tbl[ci]] = 0;
        local_rate += rate_low;
      } else {
        local_rate += rate;
        if (cul_ac < COEFF_CONTEXT_MASK) ++cul_ac;
      }
    } else {
      if (abs_dqc < abs_tqc) {
        int rate =
            base_cost_tbl[coeff_ctx][AOMMIN(abs_qc, 3)] + av1_cost_literal(1);
        if (abs_qc > NUM_BASE_LEVELS) {
          const int br_ctx = get_br_ctx(levels, ci, bhl, TX_CLASS_2D);
          rate += get_br_cost(abs_qc, lps_cost_tbl[br_ctx]);
        }
        local_rate += rate;
        cul_ac = AOMMIN(cul_ac + abs_qc, COEFF_CONTEXT_MASK);
        continue;
      }
      int rate_low = 0;
      const int br_ctx = (abs_qc > NUM_BASE_LEVELS)
                             ? get_br_ctx(levels, ci, bhl, TX_CLASS_2D)
                             : 0;
      const int rate = get_two_coeff_cost_simple_br_ctx(
          abs_qc, coeff_ctx, br_ctx, base_cost_tbl, lps_cost_tbl, &rate_low);
      const tran_low_t abs_qc_low = abs_qc - 1;
      const tran_low_t abs_dqc_low = (abs_qc_low * dqv_ac) >> shift;
      const int64_t abs_tqc2 = (int64_t)abs_tqc << 1;
      const int64_t dist_diff_0 =
          ((int64_t)abs_dqc * (abs_dqc - abs_tqc2)) * (1LL << (2 * shift));
      const int64_t dist_diff_low_0 =
          ((int64_t)abs_dqc_low * (abs_dqc_low - abs_tqc2)) *
          (1LL << (2 * shift));
      const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
      const int64_t rd_low = RDCOST(rdmult, rate_low, dist_diff_low_0);
      if (rd_low < rd) {
        const int sign = (qc < 0) ? 1 : 0;
        qcoeff[ci] = (-sign ^ abs_qc_low) + sign;
        dqcoeff[ci] = (-sign ^ abs_dqc_low) + sign;
        levels[padded_idx_tbl[ci]] = (uint8_t)AOMMIN(abs_qc_low, INT8_MAX);
        local_rate += rate_low;
        cul_ac = AOMMIN(cul_ac + abs_qc_low, COEFF_CONTEXT_MASK);
      } else {
        local_rate += rate;
        cul_ac = AOMMIN(cul_ac + abs_qc, COEFF_CONTEXT_MASK);
      }
    }
  }
  *cul_ac_out = cul_ac;
  return local_rate;
}

// Portable C reference for full 2D trellis optimization (eob >= 2, no qmatrix
// or iqmatrix): initial EOB coeff, si <= 3 direct-qcoeff fast path, sparse
// 2D EOB pass, simple 2D AC pass, DC si == 0, and update_skip.
int av1_optimize_txb_2d_c(int eob, int64_t rdmult, tran_low_t *const qcoeff,
                          tran_low_t *const dqcoeff,
                          OptimizeTxb2dParams *const params, TX_SIZE tx_size) {
  assert(eob >= 2 && tx_size < TX_SIZES_ALL && qcoeff != NULL &&
         dqcoeff != NULL && qcoeff != dqcoeff && params != NULL);
  assert(params->dc_sign_ctx < DC_SIGN_CONTEXTS);
  assert(params->txb_skip_ctx < TXB_SKIP_CONTEXTS);
  assert(params->sharpness <= 7);
  const int16_t *const dequant = params->dequant;
  const int16_t *const scan = params->scan_order->scan;
  const int *const eob_cost_2d = params->eob_cost_2d;
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const tran_low_t *const tcoeff = params->tcoeff;
  const int dc_sign_ctx = params->dc_sign_ctx;
  const int txb_skip_ctx = params->txb_skip_ctx;
  const int sharpness = params->sharpness;
  const int is_noise_pattern = params->is_noise_pattern;
  const int non_skip_cost = txb_costs->txb_skip_cost[txb_skip_ctx][0];
  const int skip_cost = txb_costs->txb_skip_cost[txb_skip_ctx][1];
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  const int shift = av1_get_tx_scale(tx_size);
  int accu_rate = get_eob_cost_2d(eob, eob_cost_2d, txb_costs);
  int64_t accu_dist = 0;
  int si = eob - 1;
  const int ci = scan[si];
  const tran_low_t qc = qcoeff[ci];
  const tran_low_t abs_qc = abs(qc);
  const int sign = qc < 0;
  const int min_eob_cutoff = is_noise_pattern ? 8 : 5;
  const int need_accu_dist = sharpness == 0 || eob > min_eob_cutoff;

  tran_low_t last_abs_qc = abs_qc;
  if (abs_qc >= 2) {
    last_abs_qc = update_coeff_last(&accu_rate, &accu_dist, si, ci, abs_qc,
                                    sign, TX_CLASS_2D, bhl, width, rdmult,
                                    shift, dequant, txb_costs, tcoeff, qcoeff,
                                    dqcoeff, NULL, NULL, need_accu_dist);
  } else {
    assert(abs_qc == 1);
    const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, si);
    accu_rate += get_coeff_cost_eob(ci, abs_qc, sign, coeff_ctx, dc_sign_ctx,
                                    txb_costs, bhl, TX_CLASS_2D);
    if (need_accu_dist) {
      const tran_low_t tqc = tcoeff[ci];
      const tran_low_t dqc = dqcoeff[ci];
      accu_dist +=
          ((int64_t)dqc * (dqc - (int64_t)tqc * 2)) * (1LL << (2 * shift));
    }
  }
  --si;

  if (sharpness != 0 && si <= 3) {
    if (optimize_txb_2d_fast_core(tx_size, txb_costs, scan, qcoeff, si, ci,
                                  last_abs_qc, dc_sign_ctx, &accu_rate,
                                  &params->txb_entropy_ctx)) {
      params->rate_cost = accu_rate;
      return eob;
    }
  }

  Txb2dSparseState state = {
    .accu_rate = accu_rate,
    .accu_dist = accu_dist,
    .eob = eob,
    .nz_num = 1,
    .si = si,
    .nz_ci = { ci, 0, 0 },
  };
  update_coeff_eob_facade_2d(&state, tx_size, rdmult, qcoeff, dqcoeff, params);
  accu_rate = state.accu_rate;
  eob = state.eob;

  if (state.si == -1) {
    if (state.nz_num <= kMaxNzNum && sharpness == 0) {
      update_skip(&accu_rate, state.accu_dist, &eob, state.nz_num, state.nz_ci,
                  rdmult, skip_cost, non_skip_cost, qcoeff, dqcoeff);
    }
    if (eob == 0) {
      params->txb_entropy_ctx = 0;
    } else {
      int cul = 0;
      for (int i = 0; i < state.nz_num; ++i) {
        cul += AOMMIN(abs(qcoeff[state.nz_ci[i]]), COEFF_CONTEXT_MASK);
      }
      cul = AOMMIN(COEFF_CONTEXT_MASK, cul);
      set_dc_sign(&cul, qcoeff[0]);
      params->txb_entropy_ctx = (uint8_t)cul;
    }
    params->rate_cost = accu_rate;
    return eob;
  }

  assert(state.nz_num == 3 && state.si >= 0);
  int cul_ac = 0;
  if (state.si >= 1) {
    accu_rate += optimize_txb_simple_2d(state.si, eob, tx_size, rdmult,
                                        dequant[1], sharpness, scan, txb_costs,
                                        tcoeff, qcoeff, dqcoeff, &cul_ac);
  }

  const int stride = height + TX_PAD_HOR;
  // update_coeff_dc() reads only levels[1], levels[stride], and
  // levels[stride + 1] for TX_CLASS_2D (max adjusted height 32 + TX_PAD_HOR,
  // +1 for [stride + 1], rounded up).
  uint8_t dc_levels[32 + TX_PAD_HOR + 4];
  dc_levels[1] = (uint8_t)AOMMIN(abs(qcoeff[1]), INT8_MAX);
  dc_levels[stride] = (uint8_t)AOMMIN(abs(qcoeff[height]), INT8_MAX);
  dc_levels[stride + 1] = (uint8_t)AOMMIN(abs(qcoeff[height + 1]), INT8_MAX);
  update_coeff_dc(&accu_rate, tx_size, TX_CLASS_2D, bhl, stride, rdmult, shift,
                  dc_sign_ctx, dequant, txb_costs, tcoeff, qcoeff, dqcoeff,
                  dc_levels, NULL, NULL);

  int cul = cul_ac + AOMMIN(abs(qcoeff[state.nz_ci[0]]), COEFF_CONTEXT_MASK) +
            AOMMIN(abs(qcoeff[state.nz_ci[1]]), COEFF_CONTEXT_MASK) +
            AOMMIN(abs(qcoeff[state.nz_ci[2]]), COEFF_CONTEXT_MASK) +
            AOMMIN(abs(qcoeff[0]), COEFF_CONTEXT_MASK);
  cul = AOMMIN(COEFF_CONTEXT_MASK, cul);
  set_dc_sign(&cul, qcoeff[0]);
  params->rate_cost = accu_rate;
  params->txb_entropy_ctx = (uint8_t)cul;
  return eob;
}

// Keep av1_optimize_txb_multi() out-of-line so the eob == 1 fast path in
// av1_optimize_txb() stays small and spill-free.
AOM_NOINLINE
int av1_optimize_txb_multi(const struct AV1_COMP *cpi, MACROBLOCK *x, int plane,
                           int block, TX_SIZE tx_size, TX_TYPE tx_type,
                           const TXB_CTX *const txb_ctx, int *rate_cost,
                           int sharpness) {
  MACROBLOCKD *xd = &x->e_mbd;
  const struct macroblock_plane *p = &x->plane[plane];
  int eob = p->eobs[block];
  assert(eob > 1);
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const int seg_id = xd->mi[0]->segment_id;
  // Resolve qmatrix pointers before get_txb_rdmult() so xd->mi[0] is loaded
  // once alongside use_intrabc before av1_get_variance_stats().
  const qm_val_t *const iqmatrix =
      tx_type < IDTX ? xd->plane[plane].seg_iqmatrix[seg_id][tx_size] : NULL;
  const qm_val_t *const qmatrix =
      (cpi->oxcf.tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR &&
       tx_type < IDTX)
          ? xd->plane[plane].seg_qmatrix[seg_id][tx_size]
          : NULL;
  int is_noise_pattern = 0;
  const int64_t rdmult = get_txb_rdmult(cpi, x, xd, plane, plane_type,
                                        sharpness, &is_noise_pattern);
  const SCAN_ORDER *scan_order = get_scan(tx_size, tx_type);
  const int16_t *scan = scan_order->scan;
  const int shift = av1_get_tx_scale(tx_size);
  const int16_t *dequant = p->dequant_QTX;
  const int block_offset = BLOCK_OFFSET(block);
  tran_low_t *qcoeff = p->qcoeff + block_offset;
  tran_low_t *dqcoeff = p->dqcoeff + block_offset;
  const tran_low_t *tcoeff = p->coeff + block_offset;
  const CoeffCosts *coeff_costs = &x->coeff_costs;

  const AV1_COMMON *cm = &cpi->common;
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  assert(height == (1 << bhl));
  const LV_MAP_COEFF_COST *txb_costs =
      &coeff_costs->coeff_costs[txs_ctx][plane_type];
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *txb_eob_costs =
      &coeff_costs->eob_costs[eob_multi_size][plane_type];

  // Specialize non-QM 2D blocks; TX_CLASS_HORIZ/VERT and QM-enabled 2D
  // blocks keep the generic pass below (also serving as legacy test oracle).
  if (tx_class == TX_CLASS_2D && iqmatrix == NULL && qmatrix == NULL) {
    assert(sharpness >= 0 && sharpness <= 7);
    if (sharpness != 0 && eob <= 5) {
      const int si_last = eob - 1;
      const int ci_last = scan[si_last];
      const tran_low_t qc_last = qcoeff[ci_last];
      assert(qc_last != 0);
      const tran_low_t abs_qc_last = abs(qc_last);
      if (can_optimize_txb_2d_fast_core(scan, qcoeff, si_last - 1)) {
        int accu_rate =
            get_eob_cost_2d(eob, txb_eob_costs->eob_cost[0], txb_costs);
        tran_low_t last_abs_qc = abs_qc_last;
        if (abs_qc_last >= 2) {
          int64_t dummy_dist = 0;
          last_abs_qc = update_coeff_last(
              &accu_rate, &dummy_dist, si_last, ci_last, abs_qc_last,
              qc_last < 0, TX_CLASS_2D, bhl, width, rdmult, shift, dequant,
              txb_costs, tcoeff, qcoeff, dqcoeff, NULL, NULL,
              /*need_accu_dist=*/0);
        } else {
          assert(abs_qc_last == 1);
          const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, si_last);
          accu_rate +=
              txb_costs->base_eob_cost[coeff_ctx][0] + av1_cost_literal(1);
        }
        const int ok =
            optimize_txb_2d_fast(x, xd, cm, p, plane, block, tx_size, tx_type,
                                 txb_ctx, txb_costs, scan, qcoeff, si_last - 1,
                                 ci_last, last_abs_qc, accu_rate, rate_cost);
        assert(ok);
        (void)ok;
        return eob;
      }
    }
    const int non_skip_cost =
        txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][0];
    const int skip_cost = txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][1];
    OptimizeTxb2dParams params = {
      .dequant = dequant,
      .scan_order = scan_order,
      .eob_cost_2d = txb_eob_costs->eob_cost[0],
      .txb_costs = txb_costs,
      .tcoeff = tcoeff,
      .dc_sign_ctx = (uint8_t)txb_ctx->dc_sign_ctx,
      .txb_skip_ctx = (uint8_t)txb_ctx->txb_skip_ctx,
      .sharpness = (uint8_t)sharpness,
      .is_noise_pattern = (uint8_t)is_noise_pattern,
    };
    eob = av1_optimize_txb_2d(eob, rdmult, qcoeff, dqcoeff, &params, tx_size);
    int accu_rate = params.rate_cost;
    p->eobs[block] = eob;
    if (eob == 0) {
      accu_rate += skip_cost;
      p->txb_entropy_ctx[block] = 0;
    } else {
      const int tx_type_cost = get_tx_type_cost(
          x, xd, plane, tx_size, tx_type, cm->features.reduced_tx_set_used);
      accu_rate += non_skip_cost + tx_type_cost;
      p->txb_entropy_ctx[block] = params.txb_entropy_ctx;
    }
    *rate_cost = accu_rate;
    return eob;
  }
  const int eob_cost = get_eob_cost(eob, txb_eob_costs, txb_costs, tx_class);
  int accu_rate = eob_cost;
  int64_t accu_dist = 0;
  int si = eob - 1;
  const int ci = scan[si];
  const tran_low_t qc = qcoeff[ci];
  const tran_low_t last_abs_qc = abs(qc);
  const int sign = qc < 0;
  const int min_eob_cutoff = is_noise_pattern ? 8 : 5;
  // accu_dist is only read by new_eob truncation (>= min_eob_cutoff when
  // sharpness != 0) and update_skip() (sharpness == 0), so it can be skipped
  // when sharpness != 0 && eob <= min_eob_cutoff (dist cancels in rd_low < rd).
  const int need_accu_dist = sharpness == 0 || eob > min_eob_cutoff;
  const int max_nz_num = kMaxNzNum;
  int nz_ci[kMaxNzNum + 1] = { ci, 0, 0 };
  if (last_abs_qc >= 2) {
    update_coeff_last(&accu_rate, &accu_dist, si, ci, last_abs_qc, sign,
                      tx_class, bhl, width, rdmult, shift, dequant, txb_costs,
                      tcoeff, qcoeff, dqcoeff, iqmatrix, qmatrix,
                      need_accu_dist);
  } else {
    assert(last_abs_qc == 1);
    const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, si);
    accu_rate += txb_costs->base_eob_cost[coeff_ctx][0] + av1_cost_literal(1);
    if (need_accu_dist) {
      const tran_low_t tqc = tcoeff[ci];
      const tran_low_t dqc = dqcoeff[ci];
      if (qmatrix == NULL) {
        accu_dist +=
            ((int64_t)dqc * (dqc - (int64_t)tqc * 2)) * (1LL << (2 * shift));
      } else {
        const int64_t scaled_qm = (int64_t)qmatrix[ci] << shift;
        accu_dist += get_coeff_dist_scaled_qm(tqc, dqc, scaled_qm) -
                     get_coeff_dist_scaled_qm(tqc, 0, scaled_qm);
      }
    }
  }
  --si;

  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);
  if (si >= 1 || tx_class != TX_CLASS_2D || (unsigned int)(qcoeff[0] + 2) > 4) {
    const int init_w = (tx_class == TX_CLASS_2D)
                           ? get_init_levels_width_2d(width, bhl, eob)
                           : width;
    av1_txb_init_levels(qcoeff, init_w, height, levels);
  }

  const intptr_t stride = (1 << bhl) + TX_PAD_HOR;
  TxbOptCtx ctx = { rdmult,
                    accu_dist,
                    txb_eob_costs,
                    txb_costs,
                    dequant,
                    tcoeff,
                    qcoeff,
                    dqcoeff,
                    levels,
                    iqmatrix,
                    qmatrix,
                    nz_ci,
                    stride,
                    eob,
                    1,
                    accu_rate,
                    bhl,
                    width,
                    txb_ctx->dc_sign_ctx,
                    shift,
                    dequant[1],
                    (int16_t)sharpness,
                    tx_class,
                    min_eob_cutoff };
  TxbOptCtx *ctx_ptr = &ctx;

  if (si >= 1) {
#define UPDATE_COEFF_PASSES_CASE(tx_class_literal)                             \
  case tx_class_literal:                                                       \
    update_coeff_eob_facade(&si, tx_size, tx_class_literal, bhl, stride, scan, \
                            txb_costs, qcoeff, levels, max_nz_num, ctx_ptr);   \
    if (si >= 1) {                                                             \
      update_coeff_simple_facade(si, tx_size, tx_class_literal, bhl, stride,   \
                                 scan, txb_costs, qcoeff, levels, sharpness,   \
                                 ctx_ptr);                                     \
      si = 0;                                                                  \
    }                                                                          \
    break
    switch (tx_class) {
      UPDATE_COEFF_PASSES_CASE(TX_CLASS_2D);
      UPDATE_COEFF_PASSES_CASE(TX_CLASS_HORIZ);
      UPDATE_COEFF_PASSES_CASE(TX_CLASS_VERT);
#undef UPDATE_COEFF_PASSES_CASE
      default: assert(false);
    }
  }

  if (ctx_ptr->nz_num <= max_nz_num) {
    const int coeff_ctx =
        (tx_class == TX_CLASS_2D)
            ? 0
            : get_lower_levels_ctx(levels, 0, bhl, tx_size, tx_class);
    const tran_low_t qc_dc = qcoeff[0];
    if (qc_dc == 0) {
      ctx_ptr->accu_rate += txb_costs->base_cost[coeff_ctx][0];
    } else {
      ctx_ptr->accu_rate =
          update_coeff_eob_nz(0, 0, qc_dc, coeff_ctx, tx_class, ctx_ptr);
    }
    if (ctx_ptr->nz_num <= max_nz_num && sharpness == 0) {
      const int *const txb_skip_cost =
          txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx];
      const int non_skip_cost = txb_skip_cost[0];
      const int skip_cost = txb_skip_cost[1];
      update_skip(&ctx_ptr->accu_rate, ctx_ptr->accu_dist, &ctx_ptr->eob,
                  ctx_ptr->nz_num, nz_ci, rdmult, skip_cost, non_skip_cost,
                  qcoeff, dqcoeff);
      if (ctx_ptr->eob == 0) {
        p->eobs[block] = 0;
        p->txb_entropy_ctx[block] = 0;
        *rate_cost = ctx_ptr->accu_rate + skip_cost;
        return 0;
      }
    }
  } else {
    assert(si == 0);
    // DC position (si == 0)
    // no need to update accu_dist because it's not used after this point
    update_coeff_dc(&ctx_ptr->accu_rate, tx_size, tx_class, bhl, stride, rdmult,
                    shift, txb_ctx->dc_sign_ctx, dequant, txb_costs, tcoeff,
                    qcoeff, dqcoeff, levels, iqmatrix, qmatrix);
  }
  accu_rate = ctx_ptr->accu_rate;
  eob = ctx_ptr->eob;

  p->eobs[block] = eob;
  const int tx_type_cost = get_tx_type_cost(x, xd, plane, tx_size, tx_type,
                                            cm->features.reduced_tx_set_used);
  accu_rate +=
      txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][0] + tx_type_cost;
  p->txb_entropy_ctx[block] =
      av1_get_txb_entropy_context(qcoeff, scan_order, eob);

  *rate_cost = accu_rate;
  return eob;
}

#if CONFIG_QUANT_MATRIX
// Pack 32-bit rate and COEFF_CONTEXT_MASK-clamped level contribution for
// cul_level accumulation into a single 64-bit return value.
static inline uint64_t pack_rate_cul_qm(int rate, unsigned int abs_val) {
  const unsigned int capped = AOMMIN(abs_val, (unsigned int)COEFF_CONTEXT_MASK);
  return (uint64_t)(uint32_t)rate | ((uint64_t)capped << 32);
}

static inline int64_t calc_coeff_dist0_qm(intptr_t ci, const tran_low_t *tcoeff,
                                          const tran_low_t *dqcoeff,
                                          const qm_val_t *qmatrix, int shift) {
  const tran_low_t tqc = tcoeff[ci];
  const tran_low_t dqc = dqcoeff[ci];
  const int64_t scaled_qm = (int64_t)qmatrix[ci] << shift;
  const int64_t dist0 = get_coeff_dist_scaled_qm(tqc, 0, scaled_qm);
  return get_coeff_dist_scaled_qm(tqc, dqc, scaled_qm) - dist0;
}

static AOM_FORCE_INLINE void update_coeff_last_qm(
    int *accu_rate, int si, int ci, tran_low_t abs_qc, int sign, int bhl,
    int width, int64_t rdmult, int shift, const int16_t *dequant,
    const LV_MAP_COEFF_COST *txb_costs, const tran_low_t *tcoeff,
    tran_low_t *qcoeff, tran_low_t *dqcoeff, const qm_val_t *iqmatrix,
    const qm_val_t *qmatrix) {
  assert(si > 0 && ci > 0 && abs_qc >= 2);
  const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, si);
  const tran_low_t tqc = tcoeff[ci];
  const tran_low_t dqc = dqcoeff[ci];
  const int *const base_eob = txb_costs->base_eob_cost[coeff_ctx];
  const tran_low_t abs_qc_low = abs_qc - 1;
  int rate, rate_low;
  if (abs_qc == 2) {
    rate = base_eob[1] + av1_cost_literal(1);
    rate_low = base_eob[0] + av1_cost_literal(1);
  } else {
    const int br_ctx = get_br_ctx_eob(ci, bhl, TX_CLASS_2D);
    const int *const lps_cost = txb_costs->lps_cost[br_ctx];
    const int base_rate = base_eob[2] + av1_cost_literal(1);
    if (abs_qc < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
      rate = base_rate + lps_cost[abs_qc - (1 + NUM_BASE_LEVELS)];
      rate_low =
          (abs_qc == 3)
              ? (base_eob[1] + av1_cost_literal(1))
              : (base_rate + lps_cost[abs_qc_low - (1 + NUM_BASE_LEVELS)]);
    } else {
      rate = base_rate + get_br_cost(abs_qc, lps_cost);
      rate_low = base_rate + get_br_cost(abs_qc_low, lps_cost);
    }
  }

  const int dqv =
      ((iqmatrix[ci] * dequant[1]) + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
  tran_low_t qc_low, dqc_low;
  get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);

  const int64_t rd_rate = RDCOST(rdmult, rate, 0);
  const int64_t rd_low_rate = RDCOST(rdmult, rate_low, 0);
  const int64_t scaled_qm = (int64_t)qmatrix[ci] << shift;
  // dist(tqc, 0) cancels between rd and rd_low, and phase 1 recalculates
  // ci_last's dist0 lazily if needed (phase 2/DC never lower EOB).
  const int64_t dist_diff_0 = get_coeff_dist_scaled_qm(tqc, dqc, scaled_qm);
  const int64_t dist_diff_low_0 =
      get_coeff_dist_scaled_qm(tqc, dqc_low, scaled_qm);

  const int64_t rd = rd_rate + dist_diff_0 * (1LL << RDDIV_BITS);
  const int64_t rd_low = rd_low_rate + dist_diff_low_0 * (1LL << RDDIV_BITS);

  if (rd_low < rd) {
    qcoeff[ci] = qc_low;
    dqcoeff[ci] = dqc_low;
    *accu_rate += rate_low;
  } else {
    *accu_rate += rate;
  }
}

// Cold borderline tie-check and |qcoeff| == 2 -> 1 update; kept out of line
// to avoid spilling registers in the fast simple scan loop.
static AOM_NOINLINE uint64_t
finish_try_lower_qm(intptr_t ci, int rate, int rate_low, tran_low_t dqc_low,
                    int64_t margin, const TxbOptCtx *restrict ctx) {
  assert(ci > 0 && ctx->qmatrix != NULL && abs(ctx->qcoeff[ci]) == 2 &&
         margin >= 0);
  const tran_low_t tqc = ctx->tcoeff[ci];
  const tran_low_t dqc = ctx->dqcoeff[ci];
  assert(tqc != 0 && (tqc < 0) == (ctx->qcoeff[ci] < 0));
  const int sign_mask = AOMSIGN(tqc);
  assert((dqc ^ sign_mask) >= (tqc ^ sign_mask));
  const int64_t scaled_qm = (int64_t)ctx->qmatrix[ci] << ctx->shift;
  // approx_rd and approx_dd are floor shifts that under-count the exact
  // rounded terms by at most 1, so the exact margin lies in
  // [margin - (1 << RDDIV_BITS), margin + 1]. Only [0, 1 << RDDIV_BITS]
  // needs the exact check.
  const int better = (margin > (1LL << RDDIV_BITS)) ||
                     eval_better_qm_exact(tqc, dqc, dqc_low, scaled_qm, rate,
                                          rate_low, ctx->rdmult);
  if (better) {
    ctx->qcoeff[ci] = ((tran_low_t)1 ^ sign_mask) - sign_mask;
    ctx->dqcoeff[ci] = dqc_low;
    ctx->levels[get_padded_idx((int)ci, ctx->bhl)] = 1;
    return (uint64_t)(uint32_t)rate_low | (1ULL << 32);
  }
  return (uint64_t)(uint32_t)rate | (2ULL << 32);
}

// Cold handler for |qcoeff| >= 3 in the QM 2D simple pass; kept out of line
// so the |qcoeff| <= 2 loop stays compact without register spills.
// bc4 points to &base_cost[coeff_ctx][4], where bc4[0..3] store level 0..3+
// non-zero base costs including sign bit (rd.c:av1_fill_coeff_costs).
static AOM_NOINLINE uint64_t
update_coeff_simple_gt1_qm(intptr_t ci, unsigned int abs_qc, const int *bc4,
                           const TxbOptCtx *restrict ctx) {
  assert(ci > 0 && abs_qc >= 3 && ctx->iqmatrix != NULL &&
         ctx->qmatrix != NULL);
  const tran_low_t tqc = ctx->tcoeff[ci];
  const tran_low_t dqc = ctx->dqcoeff[ci];
  assert(tqc != 0 && (tqc < 0) == (ctx->qcoeff[ci] < 0));
  const int sign_mask = AOMSIGN(tqc);
  const int br_ctx = get_br_ctx_simple_stride(ctx->levels, (int)ci, ctx->bhl,
                                              ctx->stride, TX_CLASS_2D);
  const int *const lps_flat = ctx->txb_costs->lps_cost[br_ctx];
  const int base_rate = bc4[3];
  int rate, rate_low;
  if (LIKELY(abs_qc < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE)) {
    rate = base_rate + lps_flat[abs_qc - (1 + NUM_BASE_LEVELS)];
    if ((dqc ^ sign_mask) < (tqc ^ sign_mask)) {
      return pack_rate_cul_qm(rate, abs_qc);
    }
    rate_low = (abs_qc == 3)
                   ? bc4[2]
                   : (base_rate + lps_flat[abs_qc - (2 + NUM_BASE_LEVELS)]);
  } else {
    rate = base_rate + get_br_cost((tran_low_t)abs_qc, lps_flat);
    if ((dqc ^ sign_mask) < (tqc ^ sign_mask)) {
      return pack_rate_cul_qm(rate, abs_qc);
    }
    rate_low = base_rate + get_br_cost((tran_low_t)(abs_qc - 1), lps_flat);
  }

  const int dqv =
      ((ctx->iqmatrix[ci] * ctx->dequant_ac) + (1 << (AOM_QM_BITS - 1))) >>
      AOM_QM_BITS;
  const int shift = ctx->shift;
  const unsigned int abs_qc_low = abs_qc - 1;
  const tran_low_t abs_dqc_low =
      (tran_low_t)(((tran_low_t)abs_qc_low * dqv) >> shift);
  const tran_low_t dqc_low = (abs_dqc_low ^ sign_mask) - sign_mask;
  const int64_t sum_term = (int64_t)tqc * 2 - (int64_t)dqc - (int64_t)dqc_low;
  const int64_t rdmult = ctx->rdmult;
  const int64_t approx_rd =
      ((int64_t)(rate - rate_low) * rdmult) >> AV1_PROB_COST_SHIFT;
  const int64_t scaled_qm = (int64_t)ctx->qmatrix[ci] << shift;
  const int64_t sq_qm = scaled_qm * scaled_qm;
  const int64_t approx_dd =
      ((((int64_t)dqc - dqc_low) * sum_term) * sq_qm) >> (2 * AOM_QM_BITS);
  const int64_t margin = approx_rd - approx_dd * (1LL << RDDIV_BITS);
  const int better =
      (margin >= 0) && (margin > (1LL << RDDIV_BITS) ||
                        eval_better_qm_exact(tqc, dqc, dqc_low, scaled_qm, rate,
                                             rate_low, rdmult));
  if (better) {
    ctx->qcoeff[ci] = ((tran_low_t)abs_qc_low ^ sign_mask) - sign_mask;
    ctx->dqcoeff[ci] = dqc_low;
    ctx->levels[get_padded_idx((int)ci, ctx->bhl)] =
        (uint8_t)AOMMIN(abs_qc_low, (unsigned int)INT8_MAX);
    return pack_rate_cul_qm(rate_low, abs_qc_low);
  }
  return pack_rate_cul_qm(rate, abs_qc);
}

static inline uint64_t update_coeff_simple_eq2_qm(
    intptr_t ci, const int *bc4, const TxbOptCtx *restrict ctx) {
  assert(ci > 0 && ctx->iqmatrix != NULL && ctx->qmatrix != NULL);
  const tran_low_t tqc = ctx->tcoeff[ci];
  const tran_low_t dqc = ctx->dqcoeff[ci];
  assert(tqc != 0 && (tqc < 0) == (ctx->qcoeff[ci] < 0));
  const int sign_mask = AOMSIGN(tqc);
  const int rate = bc4[2];
  if ((dqc ^ sign_mask) < (tqc ^ sign_mask)) {
    return (uint64_t)(uint32_t)rate | (2ULL << 32);
  }
  const int raw_dqv =
      (ctx->iqmatrix[ci] * ctx->dequant_ac) + (1 << (AOM_QM_BITS - 1));
  const int shift = ctx->shift;
  const int64_t scaled_qm = (int64_t)ctx->qmatrix[ci] << shift;
  const int64_t sq_qm = scaled_qm * scaled_qm;
  const tran_low_t dqc_low =
      ((raw_dqv >> (AOM_QM_BITS + shift)) ^ sign_mask) - sign_mask;
  const int64_t sum_term = (int64_t)tqc * 2 - (int64_t)dqc - (int64_t)dqc_low;
  const int64_t approx_dd =
      ((((int64_t)dqc - dqc_low) * sum_term) * sq_qm) >> (2 * AOM_QM_BITS);
  const int rate_low = bc4[1];
  const int64_t approx_rd =
      ((int64_t)(rate - rate_low) * ctx->rdmult) >> AV1_PROB_COST_SHIFT;
  const int64_t margin = approx_rd - approx_dd * (1LL << RDDIV_BITS);
  if (margin >= 0) {
    return finish_try_lower_qm(ci, rate, rate_low, dqc_low, margin, ctx);
  }
  return (uint64_t)(uint32_t)rate | (2ULL << 32);
}

// Keep the specialized QM-PSNR 2D optimizer out of line from av1_optimize_txb
// and av1_optimize_b so non-QM builds retain untouched av1_optimize_txb_multi
// codegen while keeping hot scan-loop scalars in registers.
AOM_NOINLINE
int av1_optimize_txb_multi_qm(const struct AV1_COMP *cpi, MACROBLOCK *x,
                              int plane, int block, TX_SIZE tx_size,
                              TX_TYPE tx_type, const TXB_CTX *const txb_ctx,
                              int *rate_cost, int sharpness) {
  const MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *p = &x->plane[plane];
  int eob = p->eobs[block];
  assert(eob > 1 && sharpness != 0 && tx_type < IDTX);
  assert(cpi->oxcf.tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR);
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const int seg_id = xd->mi[0]->segment_id;
  const qm_val_t *const iqmatrix =
      xd->plane[plane].seg_iqmatrix[seg_id][tx_size];
  const qm_val_t *const qmatrix = xd->plane[plane].seg_qmatrix[seg_id][tx_size];
  assert(iqmatrix != NULL && qmatrix != NULL);
  int is_noise_pattern = 0;
  const int64_t rdmult = get_txb_rdmult(cpi, x, xd, plane, plane_type,
                                        sharpness, &is_noise_pattern);
  const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
  const int16_t *const scan = scan_order->scan;
  const int shift = av1_get_tx_scale(tx_size);
  const int16_t *dequant = p->dequant_QTX;
  const int block_offset = BLOCK_OFFSET(block);
  tran_low_t *qcoeff = p->qcoeff + block_offset;
  tran_low_t *dqcoeff = p->dqcoeff + block_offset;
  const tran_low_t *tcoeff = p->coeff + block_offset;
  const CoeffCosts *coeff_costs = &x->coeff_costs;

  const AV1_COMMON *cm = &cpi->common;
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  assert(tx_type_to_class[tx_type] == TX_CLASS_2D);
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  const LV_MAP_COEFF_COST *txb_costs =
      &coeff_costs->coeff_costs[txs_ctx][plane_type];
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *txb_eob_costs =
      &coeff_costs->eob_costs[eob_multi_size][plane_type];

  const int eob_cost = get_eob_cost(eob, txb_eob_costs, txb_costs, TX_CLASS_2D);
  int accu_rate = eob_cost;
  int si = eob - 1;
  const int ci_last = scan[si];
  const tran_low_t qc_last = qcoeff[ci_last];
  const tran_low_t abs_qc_last = abs(qc_last);
  const int sign_last = qc_last < 0;
  const int max_nz_num = kMaxNzNum;
  int nz_ci[kMaxNzNum + 1] = { ci_last, 0, 0 };
  const int min_eob_cutoff = is_noise_pattern ? 8 : 5;
  if (abs_qc_last >= 2) {
    update_coeff_last_qm(&accu_rate, si, ci_last, abs_qc_last, sign_last, bhl,
                         width, rdmult, shift, dequant, txb_costs, tcoeff,
                         qcoeff, dqcoeff, iqmatrix, qmatrix);
    --si;
  } else {
    assert(abs_qc_last == 1);
    const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, si);
    accu_rate += txb_costs->base_eob_cost[coeff_ctx][0] + av1_cost_literal(1);
    --si;
  }

  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);
  if (si >= 1 || (unsigned int)(qcoeff[0] + 2) > 4) {
    av1_txb_init_levels(qcoeff, width, height, levels);
  }

  const intptr_t stride = (1 << bhl) + TX_PAD_HOR;
  TxbOptCtx ctx = {
    .rdmult = rdmult,
    .accu_dist = 0,
    .txb_eob_costs = txb_eob_costs,
    .txb_costs = txb_costs,
    .dequant = dequant,
    .tcoeff = tcoeff,
    .qcoeff = qcoeff,
    .dqcoeff = dqcoeff,
    .levels = levels,
    .iqmatrix = iqmatrix,
    .qmatrix = qmatrix,
    .nz_ci = nz_ci,
    .stride = stride,
    .eob = eob,
    .nz_num = 1,
    .accu_rate = accu_rate,
    .bhl = bhl,
    .width = width,
    .dc_sign_ctx = txb_ctx->dc_sign_ctx,
    .shift = shift,
    .dequant_ac = dequant[1],
    .sharpness = (int16_t)sharpness,
    .tx_class = TX_CLASS_2D,
    .min_eob_cutoff = min_eob_cutoff,
  };

  int ac_nz_num = 1;
  unsigned int simple_cul = 0;
  if (si >= 1) {
    int local_rate = ctx.accu_rate;
    int nz_num = ctx.nz_num;
    const int8_t *const nz_map_ctx = av1_nz_map_ctx_offset[tx_size];
    const int (*base_cost)[8] = txb_costs->base_cost;

    const int min_s_phase1 = min_eob_cutoff - 1;
    const int16_t *scan_p = scan + si;
    const int16_t *const p1_end = scan + min_s_phase1;
    if (scan_p >= p1_end) {
      const int *const eob_cost_tab = txb_eob_costs->eob_cost[0];
      int64_t local_dist = 0;
      int pending_dist_ci = nz_ci[0];
      do {
        int ci;
        tran_low_t qc;
        int coeff_ctx;
        for (;;) {
          ci = *scan_p;
          coeff_ctx = get_lower_levels_ctx_simple_fast(levels, ci, bhl, stride,
                                                       nz_map_ctx, TX_CLASS_2D);
          qc = qcoeff[ci];
          if (qc != 0) break;
          local_rate += base_cost[coeff_ctx][0];
          if (--scan_p < p1_end) goto phase1_done;
        }
        if (pending_dist_ci >= 0) {
          local_dist += calc_coeff_dist0_qm(pending_dist_ci, tcoeff, dqcoeff,
                                            qmatrix, shift);
          pending_dist_ci = -1;
        }
        const int cur_s = (int)(scan_p - scan);
        if ((unsigned int)(qc + 1) <= 2) {
          const int coeff_ctx_new_eob =
              get_lower_levels_ctx_eob(bhl, width, cur_s);
          assert(cur_s >= 4);
          const int k = get_msb(cur_s);
          const int bit = (cur_s >> (k - 1)) & 1;
          const int rate_coeff_eob =
              eob_cost_tab[k + 1] + txb_costs->eob_extra_cost[k - 1][bit] +
              txb_costs->base_eob_cost[coeff_ctx_new_eob][0] +
              av1_cost_literal(k);
          const int rate_keep = local_rate + base_cost[coeff_ctx][5];
          // Check exact RDCOST when rounding error around d_eob == 0 (or -1
          // under arithmetic/truncating right shift) could flip the choice.
          const int64_t approx_dr =
              ((int64_t)(rate_coeff_eob - rate_keep) * rdmult) >>
              AV1_PROB_COST_SHIFT;
          const int64_t d_eob = approx_dr - local_dist * (1LL << RDDIV_BITS);
          if ((d_eob > 0) ||
              (d_eob >= -1 && RDCOST(rdmult, rate_coeff_eob, 0) >=
                                  RDCOST(rdmult, rate_keep, local_dist))) {
            if (nz_num < max_nz_num) {
              pending_dist_ci = ci;
            }
            nz_ci[nz_num] = ci;
            ++nz_num;
            local_rate = rate_keep;
            --scan_p;
            continue;
          }
        }
        ctx.accu_rate = local_rate;
        ctx.accu_dist = local_dist;
        ctx.nz_num = nz_num;
        local_rate =
            update_coeff_eob_nz(cur_s, ci, qc, coeff_ctx, TX_CLASS_2D, &ctx);
        local_dist = ctx.accu_dist;
        nz_num = ctx.nz_num;
        --scan_p;
      } while (scan_p >= p1_end && nz_num <= max_nz_num);
    }
  phase1_done:;
    const int16_t *const p2_end = scan + 1;
    while (scan_p >= p2_end && nz_num <= max_nz_num) {
      const int ci = *scan_p;
      const tran_low_t qc = qcoeff[ci];
      const unsigned int abs_qc = (unsigned int)abs(qc);
      const int coeff_ctx = get_lower_levels_ctx_simple_fast(
          levels, ci, bhl, stride, nz_map_ctx, TX_CLASS_2D);
      if (abs_qc > 2) {
        ctx.accu_rate = local_rate;
        ctx.nz_num = nz_num;
        local_rate = update_coeff_eob_nz((int)(scan_p - scan), ci, qc,
                                         coeff_ctx, TX_CLASS_2D, &ctx);
        nz_num = ctx.nz_num;
      } else {
        local_rate += base_cost[coeff_ctx][4 + abs_qc];
        assert(nz_num <= max_nz_num);
        nz_ci[nz_num] = ci;
        nz_num += (abs_qc != 0);
      }
      --scan_p;
    }
    si = (int)(scan_p - scan);
    ctx.nz_num = nz_num;
    ac_nz_num = nz_num;

    if (si >= 1) {
      const int16_t *const scan_end = scan + 1;
      for (;;) {
        intptr_t ci;
        tran_low_t qc;
        int coeff_ctx;
        for (;;) {
          ci = *scan_p;
          assert(ci > 0);
          coeff_ctx = get_lower_levels_ctx_simple_fast(
              levels, (int)ci, bhl, stride, nz_map_ctx, TX_CLASS_2D);
          qc = qcoeff[ci];
          if (UNLIKELY((unsigned int)(qc + 1) > 2)) break;
          const unsigned int is_nz = (unsigned int)qc & 1u;
          simple_cul += is_nz;
          local_rate += base_cost[coeff_ctx][4 + is_nz];
          if (--scan_p < scan_end) goto simple_done;
        }
        const int *const bc4 = &base_cost[coeff_ctx][4];
        const unsigned int abs_qc = (unsigned int)abs(qc);
        const uint64_t packed =
            (abs_qc == 2) ? update_coeff_simple_eq2_qm(ci, bc4, &ctx)
                          : update_coeff_simple_gt1_qm(ci, abs_qc, bc4, &ctx);
        local_rate += (int)(uint32_t)packed;
        simple_cul += (unsigned int)(packed >> 32);
        if (--scan_p < scan_end) break;
      }
    simple_done:
      si = 0;
    }
    ctx.accu_rate = local_rate;
  }

  if (ac_nz_num <= max_nz_num) {
    const tran_low_t qc_dc = qcoeff[0];
    if (qc_dc == 0) {
      ctx.accu_rate += txb_costs->base_cost[0][0];
    } else {
      ctx.accu_rate = update_coeff_eob_nz(0, 0, qc_dc, 0, TX_CLASS_2D, &ctx);
    }
  } else {
    assert(si == 0);
    update_coeff_dc(&ctx.accu_rate, tx_size, TX_CLASS_2D, bhl, stride, rdmult,
                    shift, ctx.dc_sign_ctx, dequant, txb_costs, tcoeff, qcoeff,
                    dqcoeff, levels, iqmatrix, qmatrix);
  }
  accu_rate = ctx.accu_rate;
  eob = ctx.eob;

  p->eobs[block] = eob;
  assert(eob > 1);
  assert(ac_nz_num >= 1 && ac_nz_num <= kMaxNzNum + 1);
  const int non_skip_cost = txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][0];
  const int tx_type_cost = get_tx_type_cost(x, xd, plane, tx_size, tx_type,
                                            cm->features.reduced_tx_set_used);
  accu_rate += non_skip_cost + tx_type_cost;
  const tran_low_t dc_val = qcoeff[0];
  const int dc_sign = ((dc_val < 0) + ((dc_val > 0) << 1))
                      << COEFF_CONTEXT_BITS;
  // Every non-zero AC coeff is counted once either in simple_cul (Phase 3)
  // or in nz_ci[0..ac_nz_num) (initial EOB / Phase 1 / Phase 2).
  unsigned int cul_level = (unsigned int)abs(dc_val) + simple_cul;
  if (cul_level < (unsigned int)COEFF_CONTEXT_MASK) {
    for (int i = 0; i < ac_nz_num; ++i) {
      cul_level += (unsigned int)abs(qcoeff[nz_ci[i]]);
    }
  }
  p->txb_entropy_ctx[block] =
      (uint8_t)(AOMMIN(cul_level, (unsigned int)COEFF_CONTEXT_MASK) | dc_sign);
  assert(p->txb_entropy_ctx[block] ==
         av1_get_txb_entropy_context(qcoeff, scan_order, eob));

  *rate_cost = accu_rate;
  return eob;
}
#endif  // CONFIG_QUANT_MATRIX

int av1_optimize_txb(const struct AV1_COMP *cpi, MACROBLOCK *x, int plane,
                     int block, TX_SIZE tx_size, TX_TYPE tx_type,
                     const TXB_CTX *const txb_ctx, int *rate_cost,
                     int sharpness) {
  const struct macroblock_plane *p = &x->plane[plane];
  const int eob = p->eobs[block];
  assert(eob > 0);
  if (eob > 1) {
#if CONFIG_QUANT_MATRIX
    if (av1_use_qm_txb_opt_2d(cpi, &x->e_mbd, plane, tx_size, tx_type,
                              sharpness)) {
      return av1_optimize_txb_multi_qm(cpi, x, plane, block, tx_size, tx_type,
                                       txb_ctx, rate_cost, sharpness);
    }
#endif  // CONFIG_QUANT_MATRIX
    return av1_optimize_txb_multi(cpi, x, plane, block, tx_size, tx_type,
                                  txb_ctx, rate_cost, sharpness);
  }

  // Fast path for DC-only blocks (eob == 1): evaluate DC level reduction
  // without initializing the 2D padded levels buffer.
  MACROBLOCKD *xd = &x->e_mbd;
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const MB_MODE_INFO *mbmi = xd->mi[0];
  const int block_offset = BLOCK_OFFSET(block);
  tran_low_t *qcoeff = p->qcoeff + block_offset;
  tran_low_t *dqcoeff = p->dqcoeff + block_offset;
  const CoeffCosts *coeff_costs = &x->coeff_costs;
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const LV_MAP_COEFF_COST *txb_costs =
      &coeff_costs->coeff_costs[txs_ctx][plane_type];
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *txb_eob_costs =
      &coeff_costs->eob_costs[eob_multi_size][plane_type];

  const int non_skip_cost = txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][0];
  const int skip_cost = txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][1];
  const int eob_cost = txb_eob_costs->eob_cost[tx_class != TX_CLASS_2D][0];
  const tran_low_t qc = qcoeff[0];
  const tran_low_t abs_qc = abs(qc);
  const int sign = qc < 0;
  int accu_rate = eob_cost;

  if (abs_qc == 1) {
    accu_rate += txb_costs->base_eob_cost[0][0] +
                 txb_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][sign];
    if (sharpness == 0) {
      const int64_t rdmult =
          get_txb_rdmult(cpi, x, xd, plane, plane_type, sharpness, NULL);
      const tran_low_t tqc = p->coeff[block_offset];
      const tran_low_t dqc = dqcoeff[0];
      const int shift = av1_get_tx_scale(tx_size);
      const qm_val_t *qmatrix =
          (cpi->oxcf.tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR &&
           tx_type < IDTX)
              ? xd->plane[plane].seg_qmatrix[mbmi->segment_id][tx_size]
              : NULL;
      const int64_t dist = get_coeff_dist(tqc, dqc, shift, qmatrix, 0);
      const int64_t dist0 = get_coeff_dist(tqc, 0, shift, qmatrix, 0);
      const int64_t accu_dist = dist - dist0;
      if (RDCOST(rdmult, skip_cost, 0) <
          RDCOST(rdmult, accu_rate + non_skip_cost, accu_dist)) {
        qcoeff[0] = 0;
        dqcoeff[0] = 0;
        p->eobs[block] = 0;
        p->txb_entropy_ctx[block] = 0;
        *rate_cost = skip_cost;
        return 0;
      }
    }
  } else {
    const int64_t rdmult =
        get_txb_rdmult(cpi, x, xd, plane, plane_type, sharpness, NULL);
    const tran_low_t tqc = p->coeff[block_offset];
    const tran_low_t dqc = dqcoeff[0];
    const int shift = av1_get_tx_scale(tx_size);
    const qm_val_t *iqmatrix =
        tx_type < IDTX
            ? xd->plane[plane].seg_iqmatrix[mbmi->segment_id][tx_size]
            : NULL;
    const qm_val_t *qmatrix =
        (cpi->oxcf.tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR &&
         tx_type < IDTX)
            ? xd->plane[plane].seg_qmatrix[mbmi->segment_id][tx_size]
            : NULL;
    const int dc_sign_cost =
        txb_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][sign];
    int rate =
        txb_costs->base_eob_cost[0][AOMMIN(abs_qc, 3) - 1] + dc_sign_cost;
    if (abs_qc > NUM_BASE_LEVELS) {
      rate += get_br_cost(abs_qc, txb_costs->lps_cost[0]);
    }
    const int dqv = get_dqv(p->dequant_QTX, 0, iqmatrix);
    tran_low_t qc_low, dqc_low;
    get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);
    const tran_low_t abs_qc_low = abs_qc - 1;
    int rate_low =
        txb_costs->base_eob_cost[0][AOMMIN(abs_qc_low, 3) - 1] + dc_sign_cost;
    if (abs_qc_low > NUM_BASE_LEVELS) {
      rate_low += get_br_cost(abs_qc_low, txb_costs->lps_cost[0]);
    }
    int64_t dist_diff_0, dist_diff_low_0;
    if (qmatrix == NULL) {
      const int64_t tqc2 = (int64_t)tqc * 2;
      dist_diff_0 = ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
      dist_diff_low_0 =
          ((int64_t)dqc_low * (dqc_low - tqc2)) * (1LL << (2 * shift));
    } else {
      const int64_t scaled_qm = (int64_t)qmatrix[0] << shift;
      const int64_t dist0 = get_coeff_dist_scaled_qm(tqc, 0, scaled_qm);
      dist_diff_0 = get_coeff_dist_scaled_qm(tqc, dqc, scaled_qm) - dist0;
      dist_diff_low_0 =
          get_coeff_dist_scaled_qm(tqc, dqc_low, scaled_qm) - dist0;
    }
    const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
    const int64_t rd_low = RDCOST(rdmult, rate_low, dist_diff_low_0);
    int64_t accu_dist;
    if (rd_low < rd) {
      qcoeff[0] = qc_low;
      dqcoeff[0] = dqc_low;
      accu_rate += rate_low;
      accu_dist = dist_diff_low_0;
    } else {
      accu_rate += rate;
      accu_dist = dist_diff_0;
    }
    if (sharpness == 0) {
      if (RDCOST(rdmult, skip_cost, 0) <
          RDCOST(rdmult, accu_rate + non_skip_cost, accu_dist)) {
        qcoeff[0] = 0;
        dqcoeff[0] = 0;
        p->eobs[block] = 0;
        p->txb_entropy_ctx[block] = 0;
        *rate_cost = skip_cost;
        return 0;
      }
    }
  }

  const int tx_type_cost = get_tx_type_cost(
      x, xd, plane, tx_size, tx_type, cpi->common.features.reduced_tx_set_used);
  *rate_cost = accu_rate + non_skip_cost + tx_type_cost;
  p->eobs[block] = 1;
  p->txb_entropy_ctx[block] = av1_get_txb_entropy_context(qcoeff, NULL, 1);
  return 1;
}

static AOM_FORCE_INLINE int get_padded_idx_arith(const int pos, const int bhl) {
  static_assert(TX_PAD_HOR == (1 << TX_PAD_HOR_LOG2), "");
  return pos + ((pos >> bhl) << TX_PAD_HOR_LOG2);
}

// Local specialization of get_lower_levels_ctx_simple_fast (txb_common.h)
// using arithmetic index calculation in place of get_padded_idx.
static AOM_FORCE_INLINE int get_lower_levels_ctx_simple_arith(
    const uint8_t *levels, int coeff_idx, int bhl, intptr_t stride,
    TX_SIZE tx_size, TX_CLASS tx_class) {
  static_assert(TX_PAD_HOR == 4 && TX_PAD_BOTTOM == 4, "");
  assert(coeff_idx > 0);
  assert(bhl >= MIN_TX_SIZE_LOG2 && bhl <= MAX_TX_SIZE_LOG2 - 1);
  assert(stride == ((intptr_t)1 << bhl) + TX_PAD_HOR);
  const uint8_t *const nb = levels + get_padded_idx_arith(coeff_idx, bhl);
  const uint8_t *const lvs = nb + stride;
  if (tx_class == TX_CLASS_2D) {
    const int8_t *const nz_map_ctx_offset = av1_nz_map_ctx_offset[tx_size];
    assert(nz_map_ctx_offset != NULL);
    const int offset = nz_map_ctx_offset[coeff_idx];
    if ((nb[1] | nb[2] | lvs[0] | lvs[1] | lvs[stride]) == 0) return offset;
    const int mag = clip_max3[lvs[0]] + clip_max3[nb[1]] + clip_max3[lvs[1]] +
                    clip_max3[lvs[stride]] + clip_max3[nb[2]];
    return offset + AOMMIN((mag + 1) >> 1, 4);
  } else if (tx_class == TX_CLASS_VERT) {
    const int offset = nz_map_ctx_offset_1d[coeff_idx & ((1 << bhl) - 1)];
    if ((lvs[0] | nb[1] | nb[2] | nb[3] | nb[4]) == 0) return offset;
    const int mag = clip_max3[lvs[0]] + clip_max3[nb[1]] + clip_max3[nb[2]] +
                    clip_max3[nb[3]] + clip_max3[nb[4]];
    return offset + AOMMIN((mag + 1) >> 1, 4);
  } else {
    assert(tx_class == TX_CLASS_HORIZ);
    const uint8_t *const lvs2 = lvs + stride;
    const int offset = nz_map_ctx_offset_1d[coeff_idx >> bhl];
    if ((lvs[0] | nb[1] | lvs2[0] | lvs2[stride] | lvs2[stride * 2]) == 0)
      return offset;
    const int mag = clip_max3[lvs[0]] + clip_max3[nb[1]] + clip_max3[lvs2[0]] +
                    clip_max3[lvs2[stride]] + clip_max3[lvs2[stride * 2]];
    return offset + AOMMIN((mag + 1) >> 1, 4);
  }
}

static AOM_FORCE_INLINE int cost_coeffs_txb_high_eob(
    const tran_low_t *const restrict qcoeff, const int16_t *const restrict scan,
    const int eob, const uint8_t *const restrict levels, const int bhl,
    const int dc_sign_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    const TX_CLASS tx_class, const int8_t *const restrict coeff_contexts,
    int cost) {
  assert(eob > 3);
  const int (*lps_cost)[16] = coeff_costs->lps_cost;
  const int (*base_cost)[8] = coeff_costs->base_cost;
  const intptr_t stride = ((intptr_t)1 << bhl) + TX_PAD_HOR;
  int c = eob - 2;
  do {
    const int pos = scan[c];
    const int coeff_ctx = (uint8_t)coeff_contexts[pos];
    const int level = abs(qcoeff[pos]);
    cost += base_cost[coeff_ctx][4 + AOMMIN(level, 3)];
    if (level > NUM_BASE_LEVELS) {
      const int ctx =
          get_br_ctx_simple_stride(levels, pos, bhl, stride, tx_class);
      cost += get_br_cost(level, lps_cost[ctx]);
    }
  } while (--c != 0);
  {
    const tran_low_t v = qcoeff[0];
    const int coeff_ctx =
        (tx_class == TX_CLASS_2D) ? 0 : (uint8_t)coeff_contexts[0];
    const int level = abs(v);
    cost += base_cost[coeff_ctx][AOMMIN(level, 3)];
    cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int ctx = get_br_ctx_stride(levels, 0, bhl, stride, tx_class);
      cost += get_br_cost(level, lps_cost[ctx]);
    }
  }
  return cost;
}

static AOM_FORCE_INLINE int cost_coeffs_eob4_2d_fast(
    const tran_low_t *const restrict qcoeff, const int16_t *const restrict scan,
    const TX_SIZE tx_size, const int bhl, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost, int *out_cost) {
  assert(scan[0] == 0);
  const int pos1 = scan[1];
  const int pos2 = scan[2];
  const tran_low_t v0 = qcoeff[0];
  const tran_low_t v1 = qcoeff[pos1];
  const tran_low_t v2 = qcoeff[pos2];
  if ((unsigned int)(v1 + 2) > 4 || (unsigned int)(v0 + 2) > 4 ||
      (unsigned int)(v2 + 2) > 4) {
    return 0;
  }
  const int off1 = (uint8_t)av1_nz_map_ctx_offset[tx_size][pos1];
  assert(off1 == (uint8_t)av1_nz_map_ctx_offset[tx_size][pos2]);
  const unsigned int abs_v1 = (unsigned int)abs(v1);
  const int pos3 = scan[3];
  const tran_low_t v3 = qcoeff[pos3];
  int ctx_val2 = 0;
  int ctx_val1 = 0;
  const int eob_ctx3 = (tx_size == TX_4X4) ? 2 : 1;
  assert(pos3 == 2 * pos2 || pos3 == 2 * pos1);
  assert(get_lower_levels_ctx_eob(bhl, get_txb_wide(tx_size), 3) == eob_ctx3);
  if (v3 != 0) {
    const unsigned int level3 = (unsigned int)abs(v3);
    if (level3 <= NUM_BASE_LEVELS) {
      cost += coeff_costs->base_eob_cost[eob_ctx3][level3 - 1] +
              av1_cost_literal(1);
    } else {
      const int br3 = get_br_ctx_eob(pos3, bhl, TX_CLASS_2D);
      cost += coeff_costs->base_eob_cost[eob_ctx3][2] + av1_cost_literal(1) +
              get_br_cost((tran_low_t)level3, coeff_costs->lps_cost[br3]);
    }
    const int c3_val = 1 + (level3 >= 3);
    if (pos3 == 2 * pos2) {
      ctx_val2 = c3_val;
    } else {
      ctx_val1 = c3_val;
    }
  }
  cost += coeff_costs->base_cost[off1 + ctx_val2][4 + (unsigned int)abs(v2)] +
          coeff_costs->base_cost[off1 + ctx_val1][4 + abs_v1];
  if (!v0) {
    cost += coeff_costs->base_cost[0][0];
  } else {
    cost += coeff_costs->dc_sign_cost[dc_sign_ctx][v0 < 0] +
            coeff_costs->base_cost[0][(unsigned int)abs(v0)];
  }
  *out_cost = cost;
  return 1;
}

// Kept out-of-line to keep the high-eob context map setup off the low-eob
// hot path.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_dispatch(
    const tran_low_t *const restrict qcoeff, const int16_t *const restrict scan,
    const int eob, const uint8_t *const restrict levels, const TX_SIZE tx_size,
    const TX_CLASS tx_class, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost) {
  const int bhl = get_txb_bhl(tx_size);
  // Coded transform coefficients and scans are capped at 32x32 by
  // get_txb_wide() / get_txb_high() (64-point transforms zero high freqs).
  assert(get_txb_wide(tx_size) * get_txb_high(tx_size) <= 32 * 32);
  DECLARE_ALIGNED(16, int8_t, coeff_contexts[32 * 32]);
  av1_get_nz_map_contexts(levels, scan, eob, tx_size, tx_class, coeff_contexts);
  switch (tx_class) {
    case TX_CLASS_2D:
      return cost_coeffs_txb_high_eob(qcoeff, scan, eob, levels, bhl,
                                      dc_sign_ctx, coeff_costs, TX_CLASS_2D,
                                      coeff_contexts, cost);
    case TX_CLASS_VERT:
      return cost_coeffs_txb_high_eob(qcoeff, scan, eob, levels, bhl,
                                      dc_sign_ctx, coeff_costs, TX_CLASS_VERT,
                                      coeff_contexts, cost);
    case TX_CLASS_HORIZ:
    default:
      assert(tx_class == TX_CLASS_HORIZ);
      return cost_coeffs_txb_high_eob(qcoeff, scan, eob, levels, bhl,
                                      dc_sign_ctx, coeff_costs, TX_CLASS_HORIZ,
                                      coeff_contexts, cost);
  }
}

static AOM_FORCE_INLINE int cost_coeffs_txb_low_eob(
    const tran_low_t *const restrict qcoeff, const int16_t *const restrict scan,
    const int eob, const uint8_t *const restrict levels, const TX_SIZE tx_size,
    const int bhl, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const TX_CLASS tx_class,
    int cost) {
  assert(eob > 3);
  const int (*lps_cost)[16] = coeff_costs->lps_cost;
  const int (*base_cost)[8] = coeff_costs->base_cost;
  const intptr_t stride = ((intptr_t)1 << bhl) + TX_PAD_HOR;
  int c = eob - 2;
  do {
    const int pos = scan[c];
    const int coeff_ctx = get_lower_levels_ctx_simple_arith(
        levels, pos, bhl, stride, tx_size, tx_class);
    const int level = abs(qcoeff[pos]);
    cost += base_cost[coeff_ctx][4 + AOMMIN(level, 3)];
    if (level > NUM_BASE_LEVELS) {
      const int ctx =
          get_br_ctx_simple_stride(levels, pos, bhl, stride, tx_class);
      cost += get_br_cost(level, lps_cost[ctx]);
    }
  } while (--c != 0);
  const tran_low_t v = qcoeff[0];
  const int coeff_ctx = get_lower_levels_ctx_dc(levels, stride, tx_class);
  const int level = abs(v);
  cost += base_cost[coeff_ctx][AOMMIN(level, 3)];
  cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = get_br_ctx_stride(levels, 0, bhl, stride, tx_class);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}

static AOM_FORCE_INLINE int cost_coeffs_eob1(
    const tran_low_t *const restrict qcoeff, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost) {
  const tran_low_t v = qcoeff[0];
  if (v) {
    const int sign = AOMSIGN(v);
    const int level = (v ^ sign) - sign;
    cost += coeff_costs->base_eob_cost[0][AOMMIN(level, 3) - 1];
    if (level > NUM_BASE_LEVELS) {
      cost += get_br_cost(level, coeff_costs->lps_cost[0]);
    }
    const int sign01 = -sign;
    cost += coeff_costs->dc_sign_cost[dc_sign_ctx][sign01];
  }
  return cost;
}

static AOM_FORCE_INLINE int cost_coeffs_eob2(
    const tran_low_t *const restrict qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const TX_CLASS tx_class, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost) {
  assert(tx_size < TX_SIZES_ALL);
  assert(tx_type < TX_TYPES);
  const int (*lps_cost)[16] = coeff_costs->lps_cost;
  const int (*base_cost)[8] = coeff_costs->base_cost;
  const int pos1 = get_scan(tx_size, tx_type)->scan[1];
  assert(pos1 == 1 || pos1 == (1 << get_txb_bhl(tx_size)));
  assert(get_lower_levels_ctx_eob(get_txb_bhl(tx_size), get_txb_wide(tx_size),
                                  1) == 1);
  assert(get_br_ctx_eob(pos1, get_txb_bhl(tx_size), tx_class) == 7);
  const tran_low_t v1 = qcoeff[pos1];
  int level1_clamped = 0;
  if (v1) {
    const int sign1 = AOMSIGN(v1);
    const int level1 = (v1 ^ sign1) - sign1;
    // Mirror av1_txb_init_levels() INT8_MAX clamp used by levels[].
    level1_clamped = AOMMIN(level1, INT8_MAX);
    cost += coeff_costs->base_eob_cost[1][AOMMIN(level1, 3) - 1];
    if (level1 > NUM_BASE_LEVELS) {
      cost += get_br_cost(level1, lps_cost[7]);
    }
    cost += av1_cost_literal(1);
  }
  const tran_low_t v0 = qcoeff[0];
  const int coeff_ctx0 =
      (tx_class == TX_CLASS_2D)
          ? 0
          : SIG_COEF_CONTEXTS_2D + ((AOMMIN(level1_clamped, 3) + 1) >> 1);
  if (!v0) {
    cost += base_cost[coeff_ctx0][0];
  } else {
    const int sign0 = AOMSIGN(v0);
    const int level0 = (v0 ^ sign0) - sign0;
    cost += base_cost[coeff_ctx0][AOMMIN(level0, 3)];
    const int sign01 = -sign0;
    cost += coeff_costs->dc_sign_cost[dc_sign_ctx][sign01];
    if (level0 > NUM_BASE_LEVELS) {
      const int ctx0 = AOMMIN((level1_clamped + 1) >> 1, 6);
      cost += get_br_cost(level0, lps_cost[ctx0]);
    }
  }
  return cost;
}

// Kept out-of-line to isolate eob == 3 state from the eob <= 2 fast paths.
static AOM_NOINLINE int cost_coeffs_eob3(
    const tran_low_t *const restrict qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const TX_CLASS tx_class, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost) {
  assert(tx_size < TX_SIZES_ALL);
  assert(tx_type < TX_TYPES);
  const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
  const int (*lps_cost)[16] = coeff_costs->lps_cost;
  const int (*base_cost)[8] = coeff_costs->base_cost;

  const int pos2 = scan[2];
  assert(tx_class != TX_CLASS_2D || pos2 == 1 ||
         pos2 == (1 << get_txb_bhl(tx_size)));
  assert(tx_class == TX_CLASS_2D || pos2 == 2 * scan[1]);
  assert(pos2 == 1 || pos2 == (1 << get_txb_bhl(tx_size)) || pos2 == 2 ||
         pos2 == (2 << get_txb_bhl(tx_size)));
  assert(get_lower_levels_ctx_eob(get_txb_bhl(tx_size), get_txb_wide(tx_size),
                                  2) == 1);
  assert(get_br_ctx_eob(pos2, get_txb_bhl(tx_size), tx_class) == 7);
  const tran_low_t v2 = qcoeff[pos2];
  int level2_clamped = 0;
  if (v2) {
    const int sign2 = AOMSIGN(v2);
    const int level2 = (v2 ^ sign2) - sign2;
    // Mirror av1_txb_init_levels() INT8_MAX clamp used by levels[].
    level2_clamped = AOMMIN(level2, INT8_MAX);
    cost += coeff_costs->base_eob_cost[1][AOMMIN(level2, 3) - 1];
    if (level2 > NUM_BASE_LEVELS) {
      cost += get_br_cost(level2, lps_cost[7]);
    }
    cost += av1_cost_literal(1);
  }

  // av1_nz_map_ctx_offset[tx_size][scan[1]]: 1 square, 11 w < h, 16 w > h.
  static_assert(TX_SIZES_ALL == 19, "");
  static const uint8_t kEob3Ctx1_2d[TX_SIZES_ALL] = {
    1, 1, 1, 1, 1, 11, 16, 11, 16, 11, 16, 11, 16, 11, 16, 11, 16, 11, 16,
  };
  const int pos1 = scan[1];
  assert(pos1 == 1 || pos1 == (1 << get_txb_bhl(tx_size)));
  assert(tx_class != TX_CLASS_2D ||
         kEob3Ctx1_2d[tx_size] == av1_nz_map_ctx_offset[tx_size][pos1]);
  const int coeff_ctx1 =
      (tx_class == TX_CLASS_2D)
          ? kEob3Ctx1_2d[tx_size]
          : SIG_COEF_CONTEXTS_2D + ((AOMMIN(level2_clamped, 3) + 1) >> 1);

  const tran_low_t v1 = qcoeff[pos1];
  int level1_clamped = 0;
  if (!v1) {
    cost += base_cost[coeff_ctx1][0];
  } else {
    const int sign1 = AOMSIGN(v1);
    const int level1 = (v1 ^ sign1) - sign1;
    // Mirror av1_txb_init_levels() INT8_MAX clamp used by levels[].
    level1_clamped = AOMMIN(level1, INT8_MAX);
    if (level1 <= NUM_BASE_LEVELS) {
      cost += base_cost[coeff_ctx1][4 + level1];
    } else {
      cost += base_cost[coeff_ctx1][7];
      const int ctx1 = (tx_class == TX_CLASS_2D)
                           ? 7
                           : AOMMIN((level2_clamped + 1) >> 1, 6) + 7;
      cost += get_br_cost(level1, lps_cost[ctx1]);
    }
  }

  const int coeff_ctx0 =
      (tx_class == TX_CLASS_2D)
          ? 0
          : SIG_COEF_CONTEXTS_2D + ((AOMMIN(level1_clamped, 3) + 1) >> 1);
  const tran_low_t v0 = qcoeff[0];
  if (!v0) {
    cost += base_cost[coeff_ctx0][0];
  } else {
    const int sign0 = AOMSIGN(v0);
    const int level0 = (v0 ^ sign0) - sign0;
    cost += base_cost[coeff_ctx0][AOMMIN(level0, 3)];
    const int sign01 = -sign0;
    cost += coeff_costs->dc_sign_cost[dc_sign_ctx][sign01];
    if (level0 > NUM_BASE_LEVELS) {
      const int br_mag0 = (tx_class == TX_CLASS_2D)
                              ? (level1_clamped + level2_clamped)
                              : level1_clamped;
      const int ctx0 = AOMMIN((br_mag0 + 1) >> 1, 6);
      cost += get_br_cost(level0, lps_cost[ctx0]);
    }
  }
  return cost;
}

// Scalar fallback for eob > 3; kept out-of-line so av1_cost_coeffs_txb()
// keeps its eob <= 3 fast paths compact without eob <= 3 branching here.
static AOM_NOINLINE int cost_coeffs_txb_coeffs_c_gt3(
    const tran_low_t *const restrict qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const int eob, int cost) {
  assert(qcoeff != NULL && coeff_costs != NULL);
  assert(tx_size < TX_SIZES_ALL);
  assert(tx_type < TX_TYPES);
  assert(dc_sign_ctx >= 0 && dc_sign_ctx < DC_SIGN_CONTEXTS);
  assert(eob > 3);
  const TX_CLASS tx_class = tx_type_to_class[tx_type];

  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  assert(eob <= width * height);
  const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
  const int16_t *const scan = scan_order->scan;
  // TX_CLASS_2D paths are used on non-AVX2 targets.
  if (eob == 4 && tx_class == TX_CLASS_2D) {
    int fast_cost;
    if (cost_coeffs_eob4_2d_fast(qcoeff, scan, tx_size, bhl, dc_sign_ctx,
                                 coeff_costs, cost, &fast_cost)) {
      return fast_cost;
    }
  }
  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);

  const int low_eob_thresh = ((width << bhl) >> 4) + 3;
  // Only narrow init_w when staying on the scalar loop; av1_get_nz_map_contexts
  // scans all width columns up to width + 1.
  const int init_w = (tx_class == TX_CLASS_2D && eob <= low_eob_thresh)
                         ? get_init_levels_width_2d(width, bhl, eob)
                         : width;
  av1_txb_init_levels(qcoeff, init_w, height, levels);

  {
    const int c = eob - 1;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    if (v) {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, c);
      cost += coeff_costs->base_eob_cost[coeff_ctx][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx_eob(pos, bhl, tx_class);
        cost += get_br_cost(level, coeff_costs->lps_cost[ctx]);
      }
      cost += av1_cost_literal(1);
    }
  }

  if (eob <= low_eob_thresh) {
    switch (tx_class) {
      case TX_CLASS_2D:
        return cost_coeffs_txb_low_eob(qcoeff, scan, eob, levels, tx_size, bhl,
                                       dc_sign_ctx, coeff_costs, TX_CLASS_2D,
                                       cost);
      case TX_CLASS_VERT:
        return cost_coeffs_txb_low_eob(qcoeff, scan, eob, levels, tx_size, bhl,
                                       dc_sign_ctx, coeff_costs, TX_CLASS_VERT,
                                       cost);
      case TX_CLASS_HORIZ:
      default:
        assert(tx_class == TX_CLASS_HORIZ);
        return cost_coeffs_txb_low_eob(qcoeff, scan, eob, levels, tx_size, bhl,
                                       dc_sign_ctx, coeff_costs, TX_CLASS_HORIZ,
                                       cost);
    }
  }

  return cost_coeffs_txb_high_eob_dispatch(qcoeff, scan, eob, levels, tx_size,
                                           tx_class, dc_sign_ctx, coeff_costs,
                                           cost);
}

/*!\brief Estimate the entropy cost of transform coefficients using Laplacian
 * distribution.
 *
 * \ingroup coefficient_coding
 *
 * This function assumes each transform coefficient is of its own Laplacian
 * distribution and the coefficient is the only observation of the Laplacian
 * distribution.
 *
 * Based on that, each coefficient's coding cost can be estimated by computing
 * the entropy of the corresponding Laplacian distribution.
 *
 * This function then return the sum of the estimated entropy cost for all
 * coefficients in the transform block.
 *
 * Note that the entropy cost of end of block (eob) and transform type (tx_type)
 * are not included.
 *
 * \param[in]    x              Pointer to structure holding the data for the
                                current encoding macroblock
 * \param[in]    plane          The index of the current plane
 * \param[in]    block          The index of the current transform block in the
 * macroblock. It's defined by number of 4x4 units that have been coded before
 * the currernt transform block
 * \param[in]    tx_size        The transform size
 * \param[in]    tx_type        The transform type
 * \return       int            Estimated entropy cost of coefficients in the
 * transform block.
 */
static int av1_cost_coeffs_txb_estimate(const MACROBLOCK *x, const int plane,
                                        const int block, const TX_SIZE tx_size,
                                        const TX_TYPE tx_type) {
  assert(plane == 0);

  int cost = 0;
  const struct macroblock_plane *p = &x->plane[plane];
  const SCAN_ORDER *scan_order = get_scan(tx_size, tx_type);
  const int16_t *scan = scan_order->scan;
  tran_low_t *qcoeff = p->qcoeff + BLOCK_OFFSET(block);

  int eob = p->eobs[block];

  // coeffs
  int c = eob - 1;
  // eob
  {
    const int pos = scan[c];
    const tran_low_t v = abs(qcoeff[pos]) - 1;
    cost += (v << (AV1_PROB_COST_SHIFT + 2));
  }
  // other coeffs
  for (c = eob - 2; c >= 0; c--) {
    const int pos = scan[c];
    const tran_low_t v = abs(qcoeff[pos]);
    const int idx = AOMMIN(v, 14);

    cost += costLUT[idx];
  }

  // const_term does not contain DC, and log(e) does not contain eob, so both
  // (eob-1)
  cost += (const_term + loge_par) * (eob - 1);

  return cost;
}

static AOM_FORCE_INLINE int warehouse_efficients_txb_laplacian(
    const MACROBLOCK *x, const int plane, const int block,
    const TX_SIZE tx_size, const TXB_CTX *const txb_ctx, const int eob,
    const PLANE_TYPE plane_type, const LV_MAP_COEFF_COST *const coeff_costs,
    const MACROBLOCKD *const xd, const TX_TYPE tx_type, const TX_CLASS tx_class,
    int reduced_tx_set_used) {
  const int txb_skip_ctx = txb_ctx->txb_skip_ctx;

  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *const eob_costs =
      &x->coeff_costs.eob_costs[eob_multi_size][plane_type];
  int cost = coeff_costs->txb_skip_cost[txb_skip_ctx][0];

  cost += get_tx_type_cost(x, xd, plane, tx_size, tx_type, reduced_tx_set_used);

  cost += get_eob_cost(eob, eob_costs, coeff_costs, tx_class);

  cost += av1_cost_coeffs_txb_estimate(x, plane, block, tx_size, tx_type);
  return cost;
}

static_assert(sizeof(((LV_MAP_COEFF_COST *)0)->base_cost[0]) / sizeof(int) == 8,
              "base_cost row stride must be 8");
static_assert(sizeof(((LV_MAP_COEFF_COST *)0)->base_eob_cost[0]) /
                      sizeof(int) ==
                  4,
              "base_eob_cost row stride must be 4");
static_assert(sizeof(((LV_MAP_COEFF_COST *)0)->lps_cost[0]) / sizeof(int) == 16,
              "lps_cost row stride must be 16");
static_assert(sizeof(((LV_MAP_COEFF_COST *)0)->dc_sign_cost[0]) / sizeof(int) ==
                  2,
              "dc_sign_cost row stride must be 2");

// Helper for the av1_cost_coeffs_txb_2d_c() RTCD fallback.
static inline int cost_coeffs_txb_2d_c(const tran_low_t *const restrict qcoeff,
                                       const int16_t *const restrict scan,
                                       const int eob, const TX_SIZE tx_size,
                                       const int base_cost[][8],
                                       const int base_eob_cost[][4],
                                       const int lps_cost[][16],
                                       const int dc_sign_cost_row[2]) {
  assert(qcoeff != NULL && scan != NULL);
  assert(tx_size < TX_SIZES_ALL);
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  assert(eob >= 1 && eob <= width * height);
  assert(scan[0] == 0);
  int cost = 0;

  if (eob == 1) {
    const tran_low_t v = qcoeff[0];
    if (v) {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      cost += base_eob_cost[0][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        cost += get_br_cost(level, lps_cost[0]);
      }
      const int sign01 = -sign;
      cost += dc_sign_cost_row[sign01];
    }
    return cost;
  }

  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);
  // Only narrow init_w when staying on the scalar loop; av1_get_nz_map_contexts
  // scans all width columns up to width + 1.
  const int sparse = eob <= ((width << bhl) >> 4) + 3;
  const int init_w = sparse ? get_init_levels_width_2d(width, bhl, eob) : width;
  av1_txb_init_levels(qcoeff, init_w, height, levels);
  const intptr_t stride = height + TX_PAD_HOR;

  // EOB coefficient (c == eob - 1).
  {
    const int c = eob - 1;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    if (v) {
      const int level = abs(v);
      const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, c);
      cost +=
          base_eob_cost[coeff_ctx][AOMMIN(level, 3) - 1] + av1_cost_literal(1);
      if (UNLIKELY(level > NUM_BASE_LEVELS)) {
        const int br_ctx = get_br_ctx_eob(pos, bhl, TX_CLASS_2D);
        cost += get_br_cost(level, lps_cost[br_ctx]);
      }
    }
  }

  // AC coefficients (c == 1 .. eob - 2).
  if (sparse) {
    const int8_t *const nz_map_ctx = av1_nz_map_ctx_offset[tx_size];
    for (int c = eob - 2; c >= 1; --c) {
      const int pos = scan[c];
      const int coeff_ctx = get_lower_levels_ctx_simple_fast(
          levels, pos, bhl, stride, nz_map_ctx, TX_CLASS_2D);
      const int level = abs(qcoeff[pos]);
      cost += base_cost[coeff_ctx][4 + AOMMIN(level, 3)];
      if (UNLIKELY(level > NUM_BASE_LEVELS)) {
        const int br_ctx =
            get_br_ctx_simple_stride(levels, pos, bhl, stride, TX_CLASS_2D);
        cost += get_br_cost(level, lps_cost[br_ctx]);
      }
    }
  } else {
    assert(width * height <= MAX_TX_SQUARE);
    DECLARE_ALIGNED(16, int8_t, coeff_contexts[MAX_TX_SQUARE]);
    av1_get_nz_map_contexts(levels, scan, eob, tx_size, TX_CLASS_2D,
                            coeff_contexts);
    for (int c = eob - 2; c >= 1; --c) {
      const int pos = scan[c];
      const int coeff_ctx = coeff_contexts[pos];
      const unsigned int level = (unsigned int)abs(qcoeff[pos]);
      const uintptr_t min_lvl = level < 3 ? level : 3;
      cost += base_cost[coeff_ctx][4 + min_lvl];
      if (UNLIKELY(level > NUM_BASE_LEVELS)) {
        const int br_ctx =
            get_br_ctx_simple_stride(levels, pos, bhl, stride, TX_CLASS_2D);
        cost += get_br_cost(level, lps_cost[br_ctx]);
      }
    }
  }

  // DC coefficient (c == 0, pos == 0, coeff_ctx == 0 for TX_CLASS_2D).
  {
    const tran_low_t v = qcoeff[0];
    if (!v) {
      cost += base_cost[0][0];
    } else {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      cost += base_cost[0][AOMMIN(level, 3)];
      const int sign01 = -sign;
      cost += dc_sign_cost_row[sign01];
      if (UNLIKELY(level > NUM_BASE_LEVELS)) {
        const int br_ctx =
            get_br_ctx_stride(levels, 0, bhl, stride, TX_CLASS_2D);
        cost += get_br_cost(level, lps_cost[br_ctx]);
      }
    }
  }

  return cost;
}

int av1_cost_coeffs_txb_2d_c(const tran_low_t *const qcoeff,
                             const int16_t *const scan,
                             const int16_t *const iscan, const int eob,
                             const TX_SIZE tx_size, const int dc_sign_ctx,
                             const int base_cost[][8],
                             const int base_eob_cost[][4],
                             const int lps_cost[][16],
                             const int dc_sign_cost[][2]) {
  (void)iscan;
  assert(iscan != NULL && iscan[0] == 0);
  assert(dc_sign_ctx >= 0 && dc_sign_ctx < DC_SIGN_CONTEXTS);
  return cost_coeffs_txb_2d_c(qcoeff, scan, eob, tx_size, base_cost,
                              base_eob_cost, lps_cost,
                              dc_sign_cost[dc_sign_ctx]);
}

// Reference C implementation of transform coefficient costing for eob >= 1.
int av1_cost_coeffs_txb_coeffs_c(
    const tran_low_t *const qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const int dc_sign_ctx,
    const struct lv_map_coeff_cost *const coeff_costs, const int eob,
    int cost) {
  assert(qcoeff != NULL && coeff_costs != NULL);
  assert(tx_size < TX_SIZES_ALL);
  assert(tx_type < TX_TYPES);
  assert(dc_sign_ctx >= 0 && dc_sign_ctx < DC_SIGN_CONTEXTS);
  assert(eob >= 1 && eob <= get_txb_wide(tx_size) * get_txb_high(tx_size));
  // av1_cost_coeffs_txb() handles eob <= 3 inline; only direct/test callers
  // enter this branch.
  if (UNLIKELY(eob <= 3)) {
    const TX_CLASS tx_class = tx_type_to_class[tx_type];
    if (eob == 1) {
      return cost_coeffs_eob1(qcoeff, dc_sign_ctx, coeff_costs, cost);
    }
    if (eob == 2) {
      return cost_coeffs_eob2(qcoeff, tx_size, tx_type, tx_class, dc_sign_ctx,
                              coeff_costs, cost);
    }
    return cost_coeffs_eob3(qcoeff, tx_size, tx_type, tx_class, dc_sign_ctx,
                            coeff_costs, cost);
  }
  return cost_coeffs_txb_coeffs_c_gt3(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                      coeff_costs, eob, cost);
}

int av1_cost_coeffs_txb(const MACROBLOCK *x, const int plane, const int block,
                        const TX_SIZE tx_size, const TX_TYPE tx_type,
                        const TXB_CTX *const txb_ctx, int reduced_tx_set_used) {
  const struct macroblock_plane *p = &x->plane[plane];
  const int eob = p->eobs[block];
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const LV_MAP_COEFF_COST *const coeff_costs =
      &x->coeff_costs.coeff_costs[txs_ctx][plane_type];
  if (eob == 0) {
    return coeff_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][1];
  }
  assert(eob > 0);
  assert(txb_ctx->dc_sign_ctx >= 0 && txb_ctx->dc_sign_ctx < DC_SIGN_CONTEXTS);

  const MACROBLOCKD *const xd = &x->e_mbd;
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const tran_low_t *const restrict qcoeff = p->qcoeff + BLOCK_OFFSET(block);
  const int txb_skip_ctx = txb_ctx->txb_skip_ctx;
  const int dc_sign_ctx = txb_ctx->dc_sign_ctx;
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *const eob_costs =
      &x->coeff_costs.eob_costs[eob_multi_size][plane_type];
  int cost = coeff_costs->txb_skip_cost[txb_skip_ctx][0];
  cost += get_tx_type_cost(x, xd, plane, tx_size, tx_type, reduced_tx_set_used);
  cost += get_eob_cost(eob, eob_costs, coeff_costs, tx_class);

  if (eob == 1) {
    return cost_coeffs_eob1(qcoeff, dc_sign_ctx, coeff_costs, cost);
  }
  if (eob == 2) {
    return cost_coeffs_eob2(qcoeff, tx_size, tx_type, tx_class, dc_sign_ctx,
                            coeff_costs, cost);
  }
  if (eob == 3) {
    return cost_coeffs_eob3(qcoeff, tx_size, tx_type, tx_class, dc_sign_ctx,
                            coeff_costs, cost);
  }

// Only av1_cost_coeffs_txb_2d() is AVX2-only in av1_rtcd_defs.pl; update this
// guard if another ISA specialization (e.g. NEON or SSE2) is added.
#if HAVE_AVX2
  if (tx_class == TX_CLASS_2D) {
    const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
    if (eob == 4) {
      int fast_cost;
      if (cost_coeffs_eob4_2d_fast(qcoeff, scan_order->scan, tx_size,
                                   get_txb_bhl(tx_size), dc_sign_ctx,
                                   coeff_costs, cost, &fast_cost)) {
        return fast_cost;
      }
    }
    return cost + av1_cost_coeffs_txb_2d(
                      qcoeff, scan_order->scan, scan_order->iscan, eob, tx_size,
                      dc_sign_ctx, coeff_costs->base_cost,
                      coeff_costs->base_eob_cost, coeff_costs->lps_cost,
                      coeff_costs->dc_sign_cost);
  }
#endif
#if HAVE_NEON && AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN
  if (tx_size == TX_4X4 ||
      eob >= av1_cost_coeffs_neon_min_eob(tx_size, tx_class)) {
    if (tx_size == TX_4X4 && eob == 4 && tx_class == TX_CLASS_2D) {
      int fast_cost;
      if (cost_coeffs_eob4_2d_fast(qcoeff, get_scan(tx_size, tx_type)->scan,
                                   tx_size, 2, dc_sign_ctx, coeff_costs, cost,
                                   &fast_cost)) {
        return fast_cost;
      }
    }
    return av1_cost_coeffs_txb_coeffs(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                      coeff_costs, eob, cost);
  }
#endif  // HAVE_NEON && AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN
  return cost_coeffs_txb_coeffs_c_gt3(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                      coeff_costs, eob, cost);
}

int av1_cost_coeffs_txb_laplacian(const MACROBLOCK *x, const int plane,
                                  const int block, const TX_SIZE tx_size,
                                  const TX_TYPE tx_type,
                                  const TXB_CTX *const txb_ctx,
                                  const int reduced_tx_set_used,
                                  const int adjust_eob) {
  const struct macroblock_plane *p = &x->plane[plane];
  int eob = p->eobs[block];

  if (adjust_eob) {
    const SCAN_ORDER *scan_order = get_scan(tx_size, tx_type);
    const int16_t *scan = scan_order->scan;
    tran_low_t *tcoeff = p->coeff + BLOCK_OFFSET(block);
    tran_low_t *qcoeff = p->qcoeff + BLOCK_OFFSET(block);
    tran_low_t *dqcoeff = p->dqcoeff + BLOCK_OFFSET(block);
    update_coeff_eob_fast(&eob, av1_get_tx_scale(tx_size), p->dequant_QTX, scan,
                          tcoeff, qcoeff, dqcoeff);
    p->eobs[block] = eob;
  }

  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const LV_MAP_COEFF_COST *const coeff_costs =
      &x->coeff_costs.coeff_costs[txs_ctx][plane_type];
  if (eob == 0) {
    return coeff_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][1];
  }

  const MACROBLOCKD *const xd = &x->e_mbd;
  const TX_CLASS tx_class = tx_type_to_class[tx_type];

  return warehouse_efficients_txb_laplacian(
      x, plane, block, tx_size, txb_ctx, eob, plane_type, coeff_costs, xd,
      tx_type, tx_class, reduced_tx_set_used);
}
