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

#include <arm_neon.h>
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "av1/common/txb_common.h"

#if AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN
#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/txfm_common.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#include "av1/common/entropy.h"
#include "av1/common/enums.h"
#include "av1/common/scan.h"
#include "av1/encoder/block.h"
#include "av1/encoder/cost.h"
#include "av1/encoder/txb_rdopt_utils.h"

static_assert(TX_PAD_TOP == 0, "levels layout assumes TX_PAD_TOP == 0");
static_assert(TX_PAD_HOR == 4, "vld1q level offsets assume TX_PAD_HOR == 4");
static_assert(TX_PAD_BOTTOM == 4, "neighbor loads assume TX_PAD_BOTTOM == 4");
static_assert(TX_PAD_END >= 16, "neighbor loads assume TX_PAD_END >= 16");
static_assert(NUM_BASE_LEVELS == 2,
              "vqtbl4q 4-level packing assumes NUM_BASE_LEVELS == 2");
static_assert(sizeof(tran_low_t) == sizeof(int32_t),
              "vld1q_s32 loads assume 32-bit tran_low_t");
static_assert(TX_SIZES_ALL <= 256 && TX_CLASSES <= 256,
              "tx_info bitfields assume TX_SIZE and TX_CLASS fit in uint8_t");
static_assert(SIG_COEF_CONTEXTS_2D >= 26 &&
                  SIG_COEF_CONTEXTS >= NZ_MAP_CTX_10 + 5,
              "vqtbl4q context bases assume 2D/1D base_cost bounds");
static_assert(sizeof(((LV_MAP_COEFF_COST *)0)->base_cost[0]) == 8 * sizeof(int),
              "vqtbl4q loader assumes 8 ints per base_cost row");
static_assert(sizeof(((LV_MAP_COEFF_COST *)0)->lps_cost[0]) == 16 * sizeof(int),
              "br_cost loader assumes 16 ints per lps_cost row");

#define TXB_NEON_BR_CTX_MAX_VAL 12

// Base 2D nz_map context offsets from av1_nz_map_ctx_offset[tx_size]
// (get_nz_map_ctx_from_stats) and br_ctx bases (get_br_ctx_stride) in
// av1/common/txb_common.h.
#define TXB_NEON_CTX_2D_NEAR 1
#define TXB_NEON_CTX_2D_MID 6
#define TXB_NEON_CTX_2D_RECT_LT 11
#define TXB_NEON_CTX_2D_RECT_GT 16
#define TXB_NEON_CTX_2D_FAR 21

#define TXB_NEON_BR_CTX_NEAR 7
#define TXB_NEON_BR_CTX_FAR 14

// vqtbl4q lookup tables pack 3 context groups x 5 count bins x 4 clipped
// levels = 60 bytes (stride 20 = 5 * 4 bytes per group); offsets are 0, 20, 40.
#define TXB_NEON_TBL_STRIDE 20
#define TXB_NEON_TBL_OFF1 TXB_NEON_TBL_STRIDE
#define TXB_NEON_TBL_OFF2 (2 * TXB_NEON_TBL_STRIDE)

typedef struct {
  uint8x16x4_t lo;
  uint8x16x4_t hi;
} TxbNeonTbl;

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonDcMask[16]) = {
  0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
  0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
};

// Position-offset (`po` / `po_x4`) tables select the table row offset
// (0, TXB_NEON_TBL_OFF1, or TXB_NEON_TBL_OFF2) per coefficient lane.
static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo4_2d_sq[16]) = {
  0,
  0,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  0,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo4Ver[16]) = {
  0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
  0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
  0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
  0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo4Hor0[16]) = {
  0,
  0,
  0,
  0,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
};
static inline uint8x16_t txb_neon_vshr1_u8x16_4x4(const uint8x16_t v) {
  return vreinterpretq_u8_u32(vshrq_n_u32(vreinterpretq_u32_u8(v), 8));
}

static inline uint64_t txb_neon_lookup16_mask(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const uint8x16_t active_mask, const uint8x16_t v3,
    const TxbNeonTbl *const tbl, uint8x16_t *const lo_out,
    uint8x16_t *const hi_out) {
  const uint8x16_t base_idx = vaddq_u8(min_lvl, po_x4);
  uint8x16_t idx = vaddq_u8(vshlq_n_u8(count, 2), base_idx);
  idx = vornq_u8(idx, active_mask);

  *lo_out = vqtbl4q_u8(tbl->lo, idx);
  *hi_out = vqtbl4q_u8(tbl->hi, idx);

  const uint8x16_t gt2 = vandq_u8(vceqq_u8(min_lvl, v3), active_mask);
  const uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(gt2), 4);
  // Each active lane > 2 yields nibble 0xF (inactive lanes 0x0); callers
  // check != 0 cheaply and mask & 0x8888888888888888ULL once inside add_br16.
  return vget_lane_u64(vreinterpret_u64_u8(nib), 0);
}

static inline uint64_t txb_neon_lookup16_raw(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const int16_t *const restrict iscan, const int16x8_t v_eob_m1,
    const uint8x16_t dc_mask, const uint8x16_t v3, const TxbNeonTbl *const tbl,
    const int pos, uint8x16_t *const lo_out, uint8x16_t *const hi_out) {
  const int16x8_t iscan0 = vld1q_s16(&iscan[pos]);
  const int16x8_t iscan1 = vld1q_s16(&iscan[pos + 8]);
  const uint16x8_t m0 = vcgtq_s16(v_eob_m1, iscan0);
  const uint16x8_t m1 = vcgtq_s16(v_eob_m1, iscan1);
  const uint8x16_t active_mask = vandq_u8(
      vuzp1q_u8(vreinterpretq_u8_u16(m0), vreinterpretq_u8_u16(m1)), dc_mask);
  return txb_neon_lookup16_mask(min_lvl, count, po_x4, active_mask, v3, tbl,
                                lo_out, hi_out);
}

// Pack base_cost[off{0,1,2}][4..7] (levels 0..3 with AC sign literal cost) +
// 5 count bins into 4x16 byte lookup tables for vqtbl4q indexing
// (`min(lvl, 3) + 4 * count + group * 20`, group offsets 0/20/40).
static inline int txb_neon_build_tbl(const int (*const base_cost)[8],
                                     const int off0, const int off1,
                                     const int off2, TxbNeonTbl *const tbl) {
  // av1_fill_coeff_costs() pre-populates base_cost[ctx][4..7] with
  // base_cost[ctx][0..3] + {0, av1_cost_literal(1), ...}.
  const int (*const p0)[8] = &base_cost[off0];
  const int (*const p1)[8] = &base_cost[off1];
  const int (*const p2)[8] = &base_cost[off2];

  const uint32x4_t r0 = vreinterpretq_u32_s32(vld1q_s32(p0[0] + 4));
  const uint32x4_t r1 = vreinterpretq_u32_s32(vld1q_s32(p0[1] + 4));
  const uint32x4_t r2 = vreinterpretq_u32_s32(vld1q_s32(p0[2] + 4));
  const uint32x4_t r3 = vreinterpretq_u32_s32(vld1q_s32(p0[3] + 4));
  const uint32x4_t r4 = vreinterpretq_u32_s32(vld1q_s32(p0[4] + 4));
  const uint32x4_t r5 = vreinterpretq_u32_s32(vld1q_s32(p1[0] + 4));
  const uint32x4_t r6 = vreinterpretq_u32_s32(vld1q_s32(p1[1] + 4));
  const uint32x4_t r7 = vreinterpretq_u32_s32(vld1q_s32(p1[2] + 4));
  const uint32x4_t r8 = vreinterpretq_u32_s32(vld1q_s32(p1[3] + 4));
  const uint32x4_t r9 = vreinterpretq_u32_s32(vld1q_s32(p1[4] + 4));
  const uint32x4_t r10 = vreinterpretq_u32_s32(vld1q_s32(p2[0] + 4));
  const uint32x4_t r11 = vreinterpretq_u32_s32(vld1q_s32(p2[1] + 4));
  const uint32x4_t r12 = vreinterpretq_u32_s32(vld1q_s32(p2[2] + 4));
  const uint32x4_t r13 = vreinterpretq_u32_s32(vld1q_s32(p2[3] + 4));
  const uint32x4_t r14 = vreinterpretq_u32_s32(vld1q_s32(p2[4] + 4));

  const uint32x4_t b0 = vorrq_u32(vorrq_u32(r0, r1), vorrq_u32(r2, r3));
  const uint32x4_t b1 = vorrq_u32(vorrq_u32(r4, r5), vorrq_u32(r6, r7));
  const uint32x4_t b2 = vorrq_u32(vorrq_u32(r8, r9), vorrq_u32(r10, r11));
  const uint32x4_t b3 = vorrq_u32(vorrq_u32(r12, r13), r14);
  const uint32x4_t bor = vorrq_u32(vorrq_u32(b0, b1), vorrq_u32(b2, b3));
  // Returns -1 if any entry is < 0 or > UINT16_MAX so callers fall back to
  // scalar/direct costing.
  if (vmaxvq_u32(bor) > 0xFFFFU) return -1;

  const uint16x8_t q01 =
      vuzp1q_u16(vreinterpretq_u16_u32(r0), vreinterpretq_u16_u32(r1));
  const uint16x8_t q23 =
      vuzp1q_u16(vreinterpretq_u16_u32(r2), vreinterpretq_u16_u32(r3));
  tbl->lo.val[0] =
      vuzp1q_u8(vreinterpretq_u8_u16(q01), vreinterpretq_u8_u16(q23));
  tbl->hi.val[0] =
      vuzp2q_u8(vreinterpretq_u8_u16(q01), vreinterpretq_u8_u16(q23));

  const uint16x8_t q45 =
      vuzp1q_u16(vreinterpretq_u16_u32(r4), vreinterpretq_u16_u32(r5));
  const uint16x8_t q67 =
      vuzp1q_u16(vreinterpretq_u16_u32(r6), vreinterpretq_u16_u32(r7));
  tbl->lo.val[1] =
      vuzp1q_u8(vreinterpretq_u8_u16(q45), vreinterpretq_u8_u16(q67));
  tbl->hi.val[1] =
      vuzp2q_u8(vreinterpretq_u8_u16(q45), vreinterpretq_u8_u16(q67));

  const uint16x8_t q89 =
      vuzp1q_u16(vreinterpretq_u16_u32(r8), vreinterpretq_u16_u32(r9));
  const uint16x8_t qab =
      vuzp1q_u16(vreinterpretq_u16_u32(r10), vreinterpretq_u16_u32(r11));
  tbl->lo.val[2] =
      vuzp1q_u8(vreinterpretq_u8_u16(q89), vreinterpretq_u8_u16(qab));
  tbl->hi.val[2] =
      vuzp2q_u8(vreinterpretq_u8_u16(q89), vreinterpretq_u8_u16(qab));

  const uint16x8_t qcd =
      vuzp1q_u16(vreinterpretq_u16_u32(r12), vreinterpretq_u16_u32(r13));
  const uint16x8_t qef =
      vuzp1q_u16(vreinterpretq_u16_u32(r14), vreinterpretq_u16_u32(r14));
  tbl->lo.val[3] =
      vuzp1q_u8(vreinterpretq_u8_u16(qcd), vreinterpretq_u8_u16(qef));
  tbl->hi.val[3] =
      vuzp2q_u8(vreinterpretq_u8_u16(qcd), vreinterpretq_u8_u16(qef));
  return 0;
}

static inline int txb_neon_eob_cost(
    const tran_low_t *const restrict qcoeff, const int16_t *const scan,
    const int eob, const int bhl, const int width, const TX_CLASS tx_class,
    const LV_MAP_COEFF_COST *const coeff_costs) {
  const int c = eob - 1;
  const int pos = scan[c];
  const tran_low_t v = qcoeff[pos];
  if (!v) return 0;
  const int level = abs(v);
  const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, c);
  int cost = coeff_costs->base_eob_cost[coeff_ctx][AOMMIN(level, 3) - 1];
  if (level > NUM_BASE_LEVELS) {
    const int ctx = get_br_ctx_eob(pos, bhl, tx_class);
    cost += get_br_cost(level, coeff_costs->lps_cost[ctx]);
  }
  return cost + av1_cost_literal(1);
}

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo16_2d_eq[5][16]) = {
  { 0, 0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2 },
  { 0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo16_2d_lt[3][16]) = {
  { 0, TXB_NEON_TBL_OFF1, 0, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, 0, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo16_2d_gt[5][16]) = {
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1 },
  { 0, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2 },
  { 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
};

// Packed tx_info keeps leaf kernels within 8 AAPCS64 argument registers:
//   bits  0.. 7: TX_SIZE (tx_size)
//   bits  8..15: bhl
//   bits 16..23: TX_CLASS (tx_class)
//   bits 24..29: n_cols (1..32, active columns in scan order)
//   bit  30:     top_half_only (1 when rows 0..15 of bhl==5 are active)
#define TXB_INFO_TX_SIZE_MASK 0xFFU
#define TXB_INFO_BHL_SHIFT 8
#define TXB_INFO_BHL_MASK 0xFFU
#define TXB_INFO_TX_CLASS_SHIFT 16
#define TXB_INFO_TX_CLASS_MASK 0xFFU
#define TXB_INFO_N_COLS_SHIFT 24
#define TXB_INFO_N_COLS_MASK 0x3FU
#define TXB_INFO_TOP_HALF_SHIFT 30
#define TXB_INFO_TOP_HALF_MASK 0x1U

#define TXB_INFO_PACK(tx_size, bhl, tx_class, n_cols, top_half_only) \
  ((uint32_t)(tx_size) | ((uint32_t)(bhl) << TXB_INFO_BHL_SHIFT) |   \
   ((uint32_t)(tx_class) << TXB_INFO_TX_CLASS_SHIFT) |               \
   ((uint32_t)(n_cols) << TXB_INFO_N_COLS_SHIFT) |                   \
   ((uint32_t)(top_half_only) << TXB_INFO_TOP_HALF_SHIFT))

static inline TX_SIZE txb_info_tx_size(const uint32_t tx_info) {
  return (TX_SIZE)(tx_info & TXB_INFO_TX_SIZE_MASK);
}

static inline int txb_info_bhl(const uint32_t tx_info) {
  return (int)((tx_info >> TXB_INFO_BHL_SHIFT) & TXB_INFO_BHL_MASK);
}

static inline TX_CLASS txb_info_tx_class(const uint32_t tx_info) {
  return (TX_CLASS)((tx_info >> TXB_INFO_TX_CLASS_SHIFT) &
                    TXB_INFO_TX_CLASS_MASK);
}

static inline int txb_info_n_cols(const uint32_t tx_info) {
  return (int)((tx_info >> TXB_INFO_N_COLS_SHIFT) & TXB_INFO_N_COLS_MASK);
}

static inline bool txb_info_top_half_only(const uint32_t tx_info) {
  return ((tx_info >> TXB_INFO_TOP_HALF_SHIFT) & TXB_INFO_TOP_HALF_MASK) != 0;
}

static inline void txb_neon_2d_ctx_offsets(const TX_SIZE tx_size,
                                           int *const off0, int *const off1,
                                           int *const off2) {
  const int real_w = tx_size_wide[tx_size];
  const int real_h = tx_size_high[tx_size];
  if (real_w == real_h) {
    *off0 = TXB_NEON_CTX_2D_NEAR;
    *off1 = TXB_NEON_CTX_2D_MID;
    *off2 = TXB_NEON_CTX_2D_FAR;
  } else if (real_w < real_h) {
    *off0 = TXB_NEON_CTX_2D_MID;
    *off1 = TXB_NEON_CTX_2D_RECT_LT;
    *off2 = TXB_NEON_CTX_2D_FAR;
  } else {
    *off0 = TXB_NEON_CTX_2D_MID;
    *off1 = TXB_NEON_CTX_2D_RECT_GT;
    *off2 = TXB_NEON_CTX_2D_FAR;
  }
}

static inline uint8x16_t txb_neon_vshr1_u8x16_2d(const uint8x16_t v) {
  return vreinterpretq_u8_u64(vshrq_n_u64(vreinterpretq_u64_u8(v), 8));
}

static inline uint64_t txb_neon_lookup16_ac(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const int16_t *const restrict iscan, const int16x8_t v_eob_m1,
    const uint8x16_t v3, const TxbNeonTbl *const tbl, const int pos,
    uint16x8_t *const acc_lo, uint16x8_t *const acc_hi) {
  const int16x8_t iscan0 = vld1q_s16(&iscan[pos]);
  const int16x8_t iscan1 = vld1q_s16(&iscan[pos + 8]);
  const uint16x8_t m0 = vcgtq_s16(v_eob_m1, iscan0);
  const uint16x8_t m1 = vcgtq_s16(v_eob_m1, iscan1);
  const uint8x16_t active_mask =
      vuzp1q_u8(vreinterpretq_u8_u16(m0), vreinterpretq_u8_u16(m1));
  uint8x16_t lo, hi;
  const uint64_t br_mask = txb_neon_lookup16_mask(
      min_lvl, count, po_x4, active_mask, v3, tbl, &lo, &hi);
  *acc_lo = vpadalq_u8(*acc_lo, lo);
  *acc_hi = vpadalq_u8(*acc_hi, hi);
  return br_mask;
}

// Out-of-line so the cold BR drain sites across high-eob loops share one
// copy without inflating L1I footprint. Fits within 8 AAPCS64 register args.
static AOM_NOINLINE int txb_neon_add_br16(
    uint64_t br_mask, const int pos, const tran_low_t *const restrict qcoeff,
    const uint8_t *const restrict levels, const int bhl,
    const TX_CLASS tx_class, const int (*const lps_cost)[16],
    const bool allow_br7) {
  assert(br_mask != 0);
  br_mask &= 0x8888888888888888ULL;
  const int stride = (1 << bhl) + TX_PAD_HOR;
  const int row_mask = (1 << bhl) - 1;
  int br_cost = 0;
  do {
    const int lane = aom_ctzll(br_mask) >> 2;
    const int coeff_idx = pos + lane;
    const int col = coeff_idx >> bhl;
    const int row = coeff_idx & row_mask;
    const uint8_t *const lv_ptr = levels + col * stride + row;
    const int lv0 = lv_ptr[0];
    int mag, br_base;
    if (tx_class == TX_CLASS_2D) {
      mag = lv_ptr[1] + lv_ptr[stride] + lv_ptr[stride + 1];
      br_base = (allow_br7 && ((row | col) < 2)) ? TXB_NEON_BR_CTX_NEAR
                                                 : TXB_NEON_BR_CTX_FAR;
    } else if (tx_class == TX_CLASS_VERT) {
      mag = lv_ptr[1] + lv_ptr[2] + lv_ptr[stride];
      br_base = (row == 0) ? TXB_NEON_BR_CTX_NEAR : TXB_NEON_BR_CTX_FAR;
    } else {
      assert(tx_class == TX_CLASS_HORIZ);
      mag = lv_ptr[1] + lv_ptr[stride] + lv_ptr[2 * stride];
      br_base = (col == 0) ? TXB_NEON_BR_CTX_NEAR : TXB_NEON_BR_CTX_FAR;
    }
    const int br_ctx = AOMMIN((mag + 1) >> 1, 6) + br_base;
    if (lv0 < MAX_BASE_BR_RANGE) {
      br_cost += lps_cost[br_ctx][lv0 - 1 - NUM_BASE_LEVELS];
    } else {
      const int level = abs(qcoeff[coeff_idx]);
      br_cost += get_br_cost(level, lps_cost[br_ctx]);
    }
    br_mask &= br_mask - 1;
  } while (br_mask != 0);
  return br_cost;
}

static inline int txb_neon_active_cols(const TX_CLASS tx_class, const int bhl,
                                       const int width, const int height,
                                       const int active_eob,
                                       bool *const top_half_only) {
  assert(bhl >= 2 && bhl <= 5);
  assert(active_eob >= 1 && active_eob <= width * height);
  *top_half_only = false;
  if (tx_class == TX_CLASS_HORIZ) {
    assert(bhl <= 4);
    // H_DCT/H_ADST/H_FLIPADST use mcol_scan (column-major).
    const int n_cols = ((active_eob - 1) >> bhl) + 1;
    return AOMMIN(n_cols, width);
  }
  if (tx_class == TX_CLASS_VERT) {
    assert(bhl <= 4);
    // V_DCT/V_ADST/V_FLIPADST use mrow_scan (row-major).
    return width;
  }
  assert(tx_class == TX_CLASS_2D);
  (void)tx_class;
  const int tri_full = (height * (height + 1)) >> 1;
  if (active_eob <= tri_full) {
    static const uint16_t kTri[32] = {
      1,   3,   6,   10,  15,  21,  28,  36,  45,  55,  66,
      78,  91,  105, 120, 136, 153, 171, 190, 210, 231, 253,
      276, 300, 325, 351, 378, 406, 435, 465, 496, 528,
    };
    int d = (active_eob > kTri[15]) ? 16 : 0;
    if (active_eob > kTri[d + 7]) d += 8;
    if (active_eob > kTri[d + 3]) d += 4;
    if (active_eob > kTri[d + 1]) d += 2;
    if (active_eob > kTri[d]) d += 1;
    if (bhl == 5) {
      const int tri_half =
          (width >= 16) ? (int)kTri[15]
                        : (((width * (width + 1)) >> 1) + (16 - width) * width);
      if (active_eob <= tri_half) *top_half_only = true;
    }
    return AOMMIN(d + 1, width);
  }
  if (width > height) {
    const int extra = active_eob - tri_full;
    const int d = height + ((extra - 1) >> bhl);
    return AOMMIN(d + 1, width);
  }
  return width;
}

static inline bool txb_neon_high_eob_meta(const TX_SIZE tx_size, const int bhl,
                                          const TX_CLASS tx_class,
                                          const int width, const int height,
                                          const int eob,
                                          uint32_t *const meta_out) {
  *meta_out = 0;
  if (eob < av1_cost_coeffs_neon_min_eob(tx_size, tx_class)) return false;
  bool top_half_only = false;
  const int n_cols = txb_neon_active_cols(tx_class, bhl, width, height, eob - 1,
                                          &top_half_only);
  *meta_out = TXB_INFO_PACK(tx_size, bhl, tx_class, n_cols, top_half_only);
  return true;
}

static inline uint64_t txb_neon_lookup16_unmasked(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const uint8x16_t v3, const TxbNeonTbl *const tbl, uint16x8_t *const acc_lo,
    uint16x8_t *const acc_hi) {
  const uint8x16_t base_idx = vaddq_u8(min_lvl, po_x4);
  const uint8x16_t idx = vaddq_u8(vshlq_n_u8(count, 2), base_idx);
  const uint8x16_t lo = vqtbl4q_u8(tbl->lo, idx);
  const uint8x16_t hi = vqtbl4q_u8(tbl->hi, idx);
  *acc_lo = vpadalq_u8(*acc_lo, lo);
  *acc_hi = vpadalq_u8(*acc_hi, hi);
  const uint8x16_t gt2 = vceqq_u8(min_lvl, v3);
  const uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(gt2), 4);
  return vget_lane_u64(vreinterpret_u64_u8(nib), 0);
}

// Kept out-of-line to keep register pressure low in
// cost_coeffs_txb_high_eob_neon_work.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon_1d(
    const tran_low_t *const restrict qcoeff,
    const SCAN_ORDER *const restrict scan_order, const int eob,
    const uint8_t *const restrict levels, const uint32_t tx_info,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost,
    const TxbNeonTbl *const tbl) {
  const int bhl = txb_info_bhl(tx_info);
  const TX_CLASS tx_class = txb_info_tx_class(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  // 1D tx types exist only up to 16x16 (av1_ext_tx_set_lookup, blockd.h).
  assert(tx_class != TX_CLASS_2D);
  assert(bhl >= 2 && bhl <= 4);
  assert(n_cols >= 1 && n_cols <= 16);
  const int16_t *const restrict iscan = scan_order->iscan;
  const int (*const lps_cost)[16] = coeff_costs->lps_cost;
  const int stride = (1 << bhl) + TX_PAD_HOR;

  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t zeros = vdupq_n_u8(0);
  const int16x8_t v_eob_m1 = vdupq_n_s16((int16_t)(eob - 1));
  uint16x8_t acc_lo, acc_hi;

  const int total = n_cols << bhl;
  assert(total > 0);
  const uint8_t *lv_ptr = levels;

  if (tx_class == TX_CLASS_VERT) {
    assert(total >= 32 && (total & 15) == 0);
    const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);
    switch (bhl) {
      case 4: {
        static const DECLARE_ALIGNED(16, uint8_t, kPo16Ver[16]) = {
          0,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
        };
        const uint8x16_t po = vld1q_u8(kPo16Ver);
        uint8x16_t v_c0 = vminq_u8(vld1q_u8(lv_ptr), v3);
        int pos = 0;
        do {
          const uint8x16_t v_c1 = vminq_u8(vld1q_u8(lv_ptr + stride), v3);
          const uint8x16_t s12 =
              vaddq_u8(vextq_u8(v_c0, zeros, 1), vextq_u8(v_c0, zeros, 2));
          const uint8x16_t s34 = vextq_u8(s12, zeros, 2);
          const uint8x16_t sum = vaddq_u8(v_c1, vaddq_u8(s12, s34));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint64_t br_mask;
          if (pos == 0) {
            uint8x16_t seed_lo, seed_hi;
            br_mask =
                txb_neon_lookup16_raw(v_c0, cnt, po, iscan, v_eob_m1, dc_mask,
                                      v3, tbl, 0, &seed_lo, &seed_hi);
            acc_lo = vpaddlq_u8(seed_lo);
            acc_hi = vpaddlq_u8(seed_hi);
          } else {
            br_mask = txb_neon_lookup16_ac(v_c0, cnt, po, iscan, v_eob_m1, v3,
                                           tbl, pos, &acc_lo, &acc_hi);
          }
          if (br_mask != 0) {
            cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 4,
                                      TX_CLASS_VERT, lps_cost,
                                      /*allow_br7=*/false);
          }
          v_c0 = v_c1;
          lv_ptr += stride;
          pos += 16;
        } while (pos != total);
        break;
      }
      case 3: {
        static const DECLARE_ALIGNED(16, uint8_t, kPo8Ver[16]) = {
          0,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          0,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
        };
        const uint8x16_t po = vld1q_u8(kPo8Ver);
        uint8x16_t v01 = vminq_u8(load_u8_8x2(lv_ptr, stride), v3);
        int pos = 0;
        do {
          const uint8x16_t v23 =
              vminq_u8(load_u8_8x2(lv_ptr + 2 * stride, stride), v3);
          const uint8x16_t v12 = vextq_u8(v01, v23, 8);
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_2d(v01);
          const uint8x16_t r2 = txb_neon_vshr1_u8x16_2d(r1);
          const uint8x16_t s12 = vaddq_u8(r1, r2);
          const uint8x16_t s34 =
              vreinterpretq_u8_u64(vshrq_n_u64(vreinterpretq_u64_u8(s12), 16));
          const uint8x16_t sum = vaddq_u8(v12, vaddq_u8(s12, s34));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint64_t br_mask;
          if (pos == 0) {
            uint8x16_t seed_lo, seed_hi;
            br_mask =
                txb_neon_lookup16_raw(v01, cnt, po, iscan, v_eob_m1, dc_mask,
                                      v3, tbl, 0, &seed_lo, &seed_hi);
            acc_lo = vpaddlq_u8(seed_lo);
            acc_hi = vpaddlq_u8(seed_hi);
          } else {
            br_mask = txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3,
                                           tbl, pos, &acc_lo, &acc_hi);
          }
          if (br_mask != 0) {
            cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 3,
                                      TX_CLASS_VERT, lps_cost,
                                      /*allow_br7=*/false);
          }
          v01 = v23;
          lv_ptr += 2 * stride;
          pos += 16;
        } while (pos != total);
        break;
      }
      default: {
        assert(bhl == 2);
        const uint8x16_t po = vld1q_u8(kTxbNeonPo4Ver);
        uint8x16_t v01 =
            vminq_u8(vreinterpretq_u8_u32(vuzp1q_u32(
                         vreinterpretq_u32_u8(vld1q_u8(lv_ptr)),
                         vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 2 * stride)))),
                     v3);
        int pos = 0;
        do {
          const uint8x16_t v23 = vminq_u8(
              vreinterpretq_u8_u32(vuzp1q_u32(
                  vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 4 * stride)),
                  vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 6 * stride)))),
              v3);
          const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(
              vreinterpretq_u32_u8(v01), vreinterpretq_u32_u8(v23), 1));
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v01);
          const uint8x16_t r2 = txb_neon_vshr1_u8x16_4x4(r1);
          const uint8x16_t r3 = txb_neon_vshr1_u8x16_4x4(r2);
          const uint8x16_t sum = vaddq_u8(vaddq_u8(r1, r2), vaddq_u8(r3, c1));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint64_t br_mask;
          if (pos == 0) {
            uint8x16_t seed_lo, seed_hi;
            br_mask =
                txb_neon_lookup16_raw(v01, cnt, po, iscan, v_eob_m1, dc_mask,
                                      v3, tbl, 0, &seed_lo, &seed_hi);
            acc_lo = vpaddlq_u8(seed_lo);
            acc_hi = vpaddlq_u8(seed_hi);
          } else {
            br_mask = txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3,
                                           tbl, pos, &acc_lo, &acc_hi);
          }
          if (br_mask != 0) {
            cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 2,
                                      TX_CLASS_VERT, lps_cost,
                                      /*allow_br7=*/false);
          }
          v01 = v23;
          lv_ptr += 4 * stride;
          pos += 16;
        } while (pos != total);
        break;
      }
    }
  } else {
    assert(tx_class == TX_CLASS_HORIZ);
    assert(total >= 16 && (total & ((1 << bhl) - 1)) == 0);
    const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);
    switch (bhl) {
      case 4: {
        uint8x16_t v_c0 = vminq_u8(vld1q_u8(lv_ptr), v3);
        uint8x16_t v_c1 = vminq_u8(vld1q_u8(lv_ptr + stride), v3);
        uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv_ptr + 2 * stride), v3);
        uint8x16_t v_c3 = vminq_u8(vld1q_u8(lv_ptr + 3 * stride), v3);
        uint8x16_t po = zeros;
        const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
        int pos = 0;
        do {
          const uint8x16_t v_c4 = vminq_u8(vld1q_u8(lv_ptr + 4 * stride), v3);
          const uint8x16_t sum =
              vaddq_u8(vextq_u8(v_c0, zeros, 1),
                       vaddq_u8(vaddq_u8(v_c1, v_c2), vaddq_u8(v_c3, v_c4)));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint64_t br_mask;
          if (pos == 0) {
            uint8x16_t seed_lo, seed_hi;
            br_mask =
                txb_neon_lookup16_raw(v_c0, cnt, po, iscan, v_eob_m1, dc_mask,
                                      v3, tbl, 0, &seed_lo, &seed_hi);
            acc_lo = vpaddlq_u8(seed_lo);
            acc_hi = vpaddlq_u8(seed_hi);
            po = vdupq_n_u8(TXB_NEON_TBL_OFF1);
          } else {
            if (pos + 16 <= eob - 1) {
              assert(iscan[pos] == pos);
              br_mask = txb_neon_lookup16_unmasked(v_c0, cnt, po, v3, tbl,
                                                   &acc_lo, &acc_hi);
            } else {
              br_mask = txb_neon_lookup16_ac(v_c0, cnt, po, iscan, v_eob_m1, v3,
                                             tbl, pos, &acc_lo, &acc_hi);
            }
            po = po_40;
          }
          if (br_mask != 0) {
            cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 4,
                                      TX_CLASS_HORIZ, lps_cost,
                                      /*allow_br7=*/false);
          }
          v_c0 = v_c1;
          v_c1 = v_c2;
          v_c2 = v_c3;
          v_c3 = v_c4;
          lv_ptr += stride;
          pos += 16;
        } while (pos != total);
        break;
      }
      case 3: {
        static const DECLARE_ALIGNED(16, uint8_t, kPo8Hor0[16]) = {
          0,
          0,
          0,
          0,
          0,
          0,
          0,
          0,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
        };
        uint8x16_t v01 = vminq_u8(load_u8_8x2(lv_ptr, stride), v3);
        uint8x16_t v23 = vminq_u8(load_u8_8x2(lv_ptr + 2 * stride, stride), v3);
        uint8x16_t po = vld1q_u8(kPo8Hor0);
        const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
        int pos = 0;
        do {
          const uint8x16_t v45 =
              vminq_u8(load_u8_8x2(lv_ptr + 4 * stride, stride), v3);
          const uint8x16_t c1 = vextq_u8(v01, v23, 8);
          const uint8x16_t c3 = vextq_u8(v23, v45, 8);
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_2d(v01);
          const uint8x16_t sum =
              vaddq_u8(r1, vaddq_u8(vaddq_u8(c1, v23), vaddq_u8(c3, v45)));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint64_t br_mask;
          if (pos == 0) {
            uint8x16_t seed_lo, seed_hi;
            br_mask =
                txb_neon_lookup16_raw(v01, cnt, po, iscan, v_eob_m1, dc_mask,
                                      v3, tbl, 0, &seed_lo, &seed_hi);
            acc_lo = vpaddlq_u8(seed_lo);
            acc_hi = vpaddlq_u8(seed_hi);
            po = po_40;
          } else if (pos + 16 <= eob - 1) {
            assert(iscan[pos] == pos);
            br_mask = txb_neon_lookup16_unmasked(v01, cnt, po, v3, tbl, &acc_lo,
                                                 &acc_hi);
          } else {
            br_mask = txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3,
                                           tbl, pos, &acc_lo, &acc_hi);
          }
          if (br_mask != 0) {
            cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 3,
                                      TX_CLASS_HORIZ, lps_cost,
                                      /*allow_br7=*/false);
          }
          v01 = v23;
          v23 = v45;
          lv_ptr += 2 * stride;
          pos += 16;
        } while (pos < total);
        break;
      }
      default: {
        assert(bhl == 2);
        uint8x16_t v01 =
            vminq_u8(vreinterpretq_u8_u32(vuzp1q_u32(
                         vreinterpretq_u32_u8(vld1q_u8(lv_ptr)),
                         vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 2 * stride)))),
                     v3);
        uint8x16_t po = vld1q_u8(kTxbNeonPo4Hor0);
        const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
        int pos = 0;
        do {
          const uint8x16_t v23 = vminq_u8(
              vreinterpretq_u8_u32(vuzp1q_u32(
                  vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 4 * stride)),
                  vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 6 * stride)))),
              v3);
          const uint32x4_t u01 = vreinterpretq_u32_u8(v01);
          const uint32x4_t u23 = vreinterpretq_u32_u8(v23);
          const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(u01, u23, 1));
          const uint8x16_t c2 = vreinterpretq_u8_u32(vextq_u32(u01, u23, 2));
          const uint8x16_t c3 = vreinterpretq_u8_u32(vextq_u32(u01, u23, 3));
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v01);
          const uint8x16_t sum =
              vaddq_u8(r1, vaddq_u8(vaddq_u8(c1, c2), vaddq_u8(c3, v23)));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint64_t br_mask;
          if (pos == 0) {
            uint8x16_t seed_lo, seed_hi;
            br_mask =
                txb_neon_lookup16_raw(v01, cnt, po, iscan, v_eob_m1, dc_mask,
                                      v3, tbl, 0, &seed_lo, &seed_hi);
            acc_lo = vpaddlq_u8(seed_lo);
            acc_hi = vpaddlq_u8(seed_hi);
            po = po_40;
          } else if (pos + 16 <= eob - 1) {
            assert(iscan[pos] == pos);
            br_mask = txb_neon_lookup16_unmasked(v01, cnt, po, v3, tbl, &acc_lo,
                                                 &acc_hi);
          } else {
            br_mask = txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3,
                                           tbl, pos, &acc_lo, &acc_hi);
          }
          if (br_mask != 0) {
            cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 2,
                                      TX_CLASS_HORIZ, lps_cost,
                                      /*allow_br7=*/false);
          }
          v01 = v23;
          lv_ptr += 4 * stride;
          pos += 16;
        } while (pos < total);
        break;
      }
    }
  }

  return cost + (int)vaddlvq_u16(acc_lo) + ((int)vaddlvq_u16(acc_hi) << 8);
}

// Kept out-of-line to avoid register spills in
// cost_coeffs_txb_high_eob_neon_work.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon_bhl5(
    const tran_low_t *const restrict qcoeff,
    const SCAN_ORDER *const restrict scan_order, const int eob,
    const uint8_t *const restrict levels, const uint32_t tx_info,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost,
    const TxbNeonTbl *const tbl) {
  const TX_SIZE tx_size = txb_info_tx_size(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  const bool top_half_only = txb_info_top_half_only(tx_info);
  assert(txb_info_tx_class(tx_info) == TX_CLASS_2D);
  assert(txb_info_bhl(tx_info) == 5);
  // min_eob = 24 guarantees >= 7 active columns, so peeling pos = 0 is valid
  // and drops the loop-carried dc_mask register.
  assert(n_cols >= 7 && n_cols <= 32);
  const int16_t *const restrict iscan = scan_order->iscan;
  const int (*const lps_cost)[16] = coeff_costs->lps_cost;
  const int stride = 32 + TX_PAD_HOR;

  const int real_w = tx_size_wide[tx_size];
  const int real_h = tx_size_high[tx_size];
  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t zeros = vdupq_n_u8(0);
  const int16x8_t v_eob_m1 = vdupq_n_s16((int16_t)(eob - 1));
  uint16x8_t acc_lo;
  uint16x8_t acc_hi;

  const uint8_t *lv_ptr = levels;

  const uint8_t (*p_po)[16];
  const uint8_t (*p_po_end)[16];
  if (real_w == real_h) {
    p_po = kTxbNeonPo16_2d_eq;
    p_po_end = &kTxbNeonPo16_2d_eq[4];
  } else if (real_w < real_h) {
    p_po = kTxbNeonPo16_2d_lt;
    p_po_end = &kTxbNeonPo16_2d_lt[2];
  } else {
    p_po = kTxbNeonPo16_2d_gt;
    p_po_end = &kTxbNeonPo16_2d_gt[4];
  }

  int col = 0;
  uint8x16_t v_c0, v_c1, s12_c0, s01_c1, s12_c1;
  bool run_top_tail = false;

  if (top_half_only) {
    // When active_eob <= tri_half, only col == 0 row 16 can be non-zero
    // (eob == 137 on 32x32), so col 0 reads aligned lv + 16 while cols >= 1
    // use single 16B loads + zero-extended shifts (no +73/+74 STF stalls).
    v_c0 = vminq_u8(vld1q_u8(lv_ptr), v3);
    const uint8x16_t v_c0_hi = vminq_u8(vld1q_u8(lv_ptr + 16), v3);
    s12_c0 = vaddq_u8(vextq_u8(v_c0, v_c0_hi, 1), vextq_u8(v_c0, v_c0_hi, 2));

    v_c1 = vminq_u8(vld1q_u8(lv_ptr + stride), v3);
    const uint8x16_t v_c1_r1 = vextq_u8(v_c1, zeros, 1);
    const uint8x16_t v_c1_r2 = vextq_u8(v_c1_r1, zeros, 1);
    s01_c1 = vaddq_u8(v_c1, v_c1_r1);
    s12_c1 = vaddq_u8(v_c1_r1, v_c1_r2);

    const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);
    const uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv_ptr + 2 * stride), v3);
    const uint8x16_t v_c2_r1 = vextq_u8(v_c2, zeros, 1);
    const uint8x16_t v_c2_r2 = vextq_u8(v_c2_r1, zeros, 1);
    const uint8x16_t sum = vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2));
    const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
    uint8x16_t seed_lo, seed_hi;
    const uint64_t br_mask =
        txb_neon_lookup16_raw(v_c0, cnt, vld1q_u8(p_po[0]), iscan, v_eob_m1,
                              dc_mask, v3, tbl, 0, &seed_lo, &seed_hi);
    acc_lo = vpaddlq_u8(seed_lo);
    acc_hi = vpaddlq_u8(seed_hi);
    if (br_mask != 0) {
      cost += txb_neon_add_br16(br_mask, 0, qcoeff, levels, 5, TX_CLASS_2D,
                                lps_cost, /*allow_br7=*/true);
    }
    s12_c0 = s12_c1;
    s01_c1 = vaddq_u8(v_c2, v_c2_r1);
    s12_c1 = vaddq_u8(v_c2_r1, v_c2_r2);
    v_c0 = v_c1;
    v_c1 = v_c2;
    ++p_po;
    lv_ptr += stride;
    col = 1;
    run_top_tail = true;
  } else {
    const int width = get_txb_wide(tx_size);
    const int active_eob = eob - 1;
    int n_cols_bot;
    if (width >= 32) {
      n_cols_bot = (active_eob <= 528) ? (n_cols - 15) : 32;
    } else if (width == 16) {
      n_cols_bot = AOMMIN(((eob - 137) >> 4) + 1, n_cols);
    } else {
      assert(width == 8);
      n_cols_bot = AOMMIN(((eob - 101) >> 3) + 1, n_cols);
    }
    assert(n_cols_bot >= 1 && n_cols_bot <= n_cols);

    uint8x16_t v0_c0 = vminq_u8(vld1q_u8(lv_ptr), v3);
    uint8x16_t v1_c0 = vminq_u8(vld1q_u8(lv_ptr + 16), v3);
    uint8x16_t v0_c1 = vminq_u8(vld1q_u8(lv_ptr + stride), v3);
    uint8x16_t v1_c1 = vminq_u8(vld1q_u8(lv_ptr + stride + 16), v3);
    const uint8x16_t s01_lo_c0 = vaddq_u8(v0_c0, vextq_u8(v0_c0, v1_c0, 1));
    const uint8x16_t s01_hi_c0 = vaddq_u8(v1_c0, vextq_u8(v1_c0, zeros, 1));
    uint8x16_t s12_lo_c0 = vextq_u8(s01_lo_c0, s01_hi_c0, 1);
    uint8x16_t s12_hi_c0 = vextq_u8(s01_hi_c0, zeros, 1);
    uint8x16_t s01_lo_c1 = vaddq_u8(v0_c1, vextq_u8(v0_c1, v1_c1, 1));
    uint8x16_t s01_hi_c1 = vaddq_u8(v1_c1, vextq_u8(v1_c1, zeros, 1));
    uint8x16_t po_hi =
        vdupq_n_u8((real_w > real_h) ? TXB_NEON_TBL_OFF1 : TXB_NEON_TBL_OFF2);
    const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
    const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);

    do {
      const int pos = col << 5;
      const uint8x16_t v0_c2 = vminq_u8(vld1q_u8(lv_ptr + 2 * stride), v3);
      const uint8x16_t v1_c2 = vminq_u8(vld1q_u8(lv_ptr + 2 * stride + 16), v3);
      const uint8x16_t sum_lo = vaddq_u8(s12_lo_c0, vaddq_u8(s01_lo_c1, v0_c2));
      const uint8x16_t sum_hi = vaddq_u8(s12_hi_c0, vaddq_u8(s01_hi_c1, v1_c2));
      const uint8x16_t cnt_lo = vminq_u8(vrshrq_n_u8(sum_lo, 1), v4);
      const uint8x16_t cnt_hi = vminq_u8(vrshrq_n_u8(sum_hi, 1), v4);
      uint64_t m0, m1;
      if (col == 0) {
        uint8x16_t seed_lo, seed_hi;
        m0 = txb_neon_lookup16_raw(v0_c0, cnt_lo, vld1q_u8(p_po[0]), iscan,
                                   v_eob_m1, dc_mask, v3, tbl, 0, &seed_lo,
                                   &seed_hi);
        acc_lo = vpaddlq_u8(seed_lo);
        acc_hi = vpaddlq_u8(seed_hi);
        m1 = txb_neon_lookup16_ac(v1_c0, cnt_hi, po_hi, iscan, v_eob_m1, v3,
                                  tbl, 16, &acc_lo, &acc_hi);
      } else {
        m0 = txb_neon_lookup16_ac(v0_c0, cnt_lo, vld1q_u8(*p_po), iscan,
                                  v_eob_m1, v3, tbl, pos, &acc_lo, &acc_hi);
        m1 = txb_neon_lookup16_ac(v1_c0, cnt_hi, po_hi, iscan, v_eob_m1, v3,
                                  tbl, pos + 16, &acc_lo, &acc_hi);
        po_hi = po_40;
      }
      if ((m0 | m1) != 0) {
        if (m0 != 0) {
          cost += txb_neon_add_br16(m0, pos, qcoeff, levels, 5, TX_CLASS_2D,
                                    lps_cost, col <= 1);
        }
        if (m1 != 0) {
          cost += txb_neon_add_br16(m1, pos + 16, qcoeff, levels, 5,
                                    TX_CLASS_2D, lps_cost, /*allow_br7=*/false);
        }
      }
      s12_lo_c0 = vextq_u8(s01_lo_c1, s01_hi_c1, 1);
      s12_hi_c0 = vextq_u8(s01_hi_c1, zeros, 1);
      s01_lo_c1 = vaddq_u8(v0_c2, vextq_u8(v0_c2, v1_c2, 1));
      s01_hi_c1 = vaddq_u8(v1_c2, vextq_u8(v1_c2, zeros, 1));
      v0_c0 = v0_c1;
      v0_c1 = v0_c2;
      v1_c0 = v1_c1;
      v1_c1 = v1_c2;
      p_po += (p_po < p_po_end);
      lv_ptr += stride;
      ++col;
    } while (col < n_cols_bot);

    if (col < n_cols) {
      v_c0 = v0_c0;
      v_c1 = v0_c1;
      s12_c0 = s12_lo_c0;
      s01_c1 = s01_lo_c1;
      s12_c1 = vextq_u8(s01_lo_c1, zeros, 1);
      run_top_tail = true;
    }
  }

  if (run_top_tail) {
    do {
      const int pos = col << 5;
      const uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv_ptr + 2 * stride), v3);
      const uint8x16_t v_c2_r1 = vextq_u8(v_c2, zeros, 1);
      const uint8x16_t v_c2_r2 = vextq_u8(v_c2_r1, zeros, 1);
      const uint8x16_t sum = vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2));
      const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
      const uint64_t br_mask =
          txb_neon_lookup16_ac(v_c0, cnt, vld1q_u8(*p_po), iscan, v_eob_m1, v3,
                               tbl, pos, &acc_lo, &acc_hi);
      if (br_mask != 0) {
        cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 5, TX_CLASS_2D,
                                  lps_cost, col == 1);
      }
      s12_c0 = s12_c1;
      s01_c1 = vaddq_u8(v_c2, v_c2_r1);
      s12_c1 = vaddq_u8(v_c2_r1, v_c2_r2);
      v_c0 = v_c1;
      v_c1 = v_c2;
      p_po += (p_po < p_po_end);
      lv_ptr += stride;
      ++col;
    } while (col < n_cols);
  }

  return cost + (int)vaddlvq_u16(acc_lo) + ((int)vaddlvq_u16(acc_hi) << 8);
}

// Kept out-of-line to keep stack frame and I-cache footprint small in callers.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon_2d(
    const tran_low_t *const restrict qcoeff,
    const SCAN_ORDER *const restrict scan_order, const int eob,
    const uint8_t *const restrict levels, const uint32_t tx_info,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost,
    const TxbNeonTbl *const tbl) {
  const TX_SIZE tx_size = txb_info_tx_size(tx_info);
  const int bhl = txb_info_bhl(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  assert(txb_info_tx_class(tx_info) == TX_CLASS_2D);
  assert(bhl >= 2 && bhl <= 4);
  assert(n_cols >= 1 && n_cols <= 32);
  const int16_t *const restrict iscan = scan_order->iscan;
  const int (*const lps_cost)[16] = coeff_costs->lps_cost;
  const int stride = (1 << bhl) + TX_PAD_HOR;

  const int real_w = tx_size_wide[tx_size];
  const int real_h = tx_size_high[tx_size];
  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t zeros = vdupq_n_u8(0);
  const int16x8_t v_eob_m1 = vdupq_n_s16((int16_t)(eob - 1));
  const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);

  uint16x8_t acc_lo;
  uint16x8_t acc_hi;

  const int total = n_cols << bhl;
  assert(total > 16);
  const uint8_t *lv_ptr = levels;

  switch (bhl) {
    case 4: {
      assert(total >= 64 && (total & 15) == 0);
      const uint8_t (*p_po)[16];
      const uint8_t (*p_po_end)[16];
      if (real_w == real_h) {
        p_po = kTxbNeonPo16_2d_eq;
        p_po_end = &kTxbNeonPo16_2d_eq[4];
      } else if (real_w < real_h) {
        p_po = kTxbNeonPo16_2d_lt;
        p_po_end = &kTxbNeonPo16_2d_lt[2];
      } else {
        p_po = kTxbNeonPo16_2d_gt;
        p_po_end = &kTxbNeonPo16_2d_gt[4];
      }
      uint8x16_t v_c0 = vminq_u8(vld1q_u8(lv_ptr), v3);
      uint8x16_t v_c1 = vminq_u8(vld1q_u8(lv_ptr + stride), v3);
      const uint8x16_t s01_c0 = vaddq_u8(v_c0, vextq_u8(v_c0, zeros, 1));
      uint8x16_t s12_c0 = vextq_u8(s01_c0, zeros, 1);
      uint8x16_t s01_c1 = vaddq_u8(v_c1, vextq_u8(v_c1, zeros, 1));
      int pos = 0;
      do {
        const uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv_ptr + 2 * stride), v3);
        const uint8x16_t sum = vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        uint64_t br_mask;
        if (pos == 0) {
          uint8x16_t seed_lo, seed_hi;
          br_mask = txb_neon_lookup16_raw(v_c0, cnt, vld1q_u8(p_po[0]), iscan,
                                          v_eob_m1, dc_mask, v3, tbl, 0,
                                          &seed_lo, &seed_hi);
          acc_lo = vpaddlq_u8(seed_lo);
          acc_hi = vpaddlq_u8(seed_hi);
          ++p_po;
        } else {
          br_mask =
              txb_neon_lookup16_ac(v_c0, cnt, vld1q_u8(*p_po), iscan, v_eob_m1,
                                   v3, tbl, pos, &acc_lo, &acc_hi);
          p_po += (p_po < p_po_end);
        }
        if (br_mask != 0) {
          cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 4,
                                    TX_CLASS_2D, lps_cost, pos < 32);
        }
        s12_c0 = vextq_u8(s01_c1, zeros, 1);
        s01_c1 = vaddq_u8(v_c2, vextq_u8(v_c2, zeros, 1));
        v_c0 = v_c1;
        v_c1 = v_c2;
        lv_ptr += stride;
        pos += 16;
      } while (pos != total);
      break;
    }
    case 3: {
      static const DECLARE_ALIGNED(16, uint8_t, kPo8_2d_eq[2][16]) = {
        { 0, 0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, 0,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2 },
        { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2 },
      };
      static const DECLARE_ALIGNED(16, uint8_t, kPo8_2d_lt[2][16]) = {
        { 0, TXB_NEON_TBL_OFF1, 0, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2 },
        { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2 },
      };
      static const DECLARE_ALIGNED(16, uint8_t, kPo8_2d_gt[2][16]) = {
        { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1 },
        { 0, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, 0,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2 },
      };
      const uint8_t (*p_po)[16];
      if (real_w == real_h) {
        p_po = kPo8_2d_eq;
      } else if (real_w < real_h) {
        p_po = kPo8_2d_lt;
      } else {
        p_po = kPo8_2d_gt;
      }
      uint8x16_t v01 = vminq_u8(load_u8_8x2(lv_ptr, stride), v3);
      const uint8x16_t s01_01 = vaddq_u8(v01, txb_neon_vshr1_u8x16_2d(v01));
      uint8x16_t s12_01 = txb_neon_vshr1_u8x16_2d(s01_01);
      uint8x16_t prev_s01 = s01_01;
      uint8x16_t po = vld1q_u8(p_po[0]);
      const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
      int pos = 0;
      do {
        const uint8x16_t v23 =
            vminq_u8(load_u8_8x2(lv_ptr + 2 * stride, stride), v3);
        const uint8x16_t s01_23 = vaddq_u8(v23, txb_neon_vshr1_u8x16_2d(v23));
        const uint8x16_t s01_12 = vextq_u8(prev_s01, s01_23, 8);
        const uint8x16_t sum = vaddq_u8(s12_01, vaddq_u8(s01_12, v23));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        uint64_t br_mask;
        if (pos == 0) {
          uint8x16_t seed_lo, seed_hi;
          br_mask =
              txb_neon_lookup16_raw(v01, cnt, po, iscan, v_eob_m1, dc_mask, v3,
                                    tbl, 0, &seed_lo, &seed_hi);
          acc_lo = vpaddlq_u8(seed_lo);
          acc_hi = vpaddlq_u8(seed_hi);
          po = vld1q_u8(p_po[1]);
        } else {
          br_mask = txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3, tbl,
                                         pos, &acc_lo, &acc_hi);
          po = po_40;
        }
        if (br_mask != 0) {
          cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 3,
                                    TX_CLASS_2D, lps_cost, pos == 0);
        }
        s12_01 = txb_neon_vshr1_u8x16_2d(s01_23);
        prev_s01 = s01_23;
        v01 = v23;
        lv_ptr += 2 * stride;
        pos += 16;
      } while (pos < total);
      break;
    }
    default: {
      assert(bhl == 2);
      // TX_4X4 dispatches to cost_coeffs_txb_4x4_*_neon.
      assert(real_w > real_h);
      assert(total >= 24);
      static const DECLARE_ALIGNED(16, uint8_t, kPo4_2d_gt[16]) = {
        0,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        0,
        0,
        TXB_NEON_TBL_OFF2,
        TXB_NEON_TBL_OFF2,
        0,
        TXB_NEON_TBL_OFF2,
        TXB_NEON_TBL_OFF2,
        TXB_NEON_TBL_OFF2,
      };
      uint8x16_t v01 =
          vminq_u8(vreinterpretq_u8_u32(vuzp1q_u32(
                       vreinterpretq_u32_u8(vld1q_u8(lv_ptr)),
                       vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 2 * stride)))),
                   v3);
      uint8x16_t s01_01 = vaddq_u8(v01, txb_neon_vshr1_u8x16_4x4(v01));
      uint8x16_t po = vld1q_u8(kPo4_2d_gt);
      const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
      int pos = 0;
      do {
        const uint8x16_t v23 =
            vminq_u8(vreinterpretq_u8_u32(vuzp1q_u32(
                         vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 4 * stride)),
                         vreinterpretq_u32_u8(vld1q_u8(lv_ptr + 6 * stride)))),
                     v3);
        const uint8x16_t s01_23 = vaddq_u8(v23, txb_neon_vshr1_u8x16_4x4(v23));
        const uint8x16_t s12_01 = txb_neon_vshr1_u8x16_4x4(s01_01);
        const uint8x16_t s01_12 = vreinterpretq_u8_u32(vextq_u32(
            vreinterpretq_u32_u8(s01_01), vreinterpretq_u32_u8(s01_23), 1));
        const uint8x16_t c2 = vreinterpretq_u8_u32(
            vextq_u32(vreinterpretq_u32_u8(v01), vreinterpretq_u32_u8(v23), 2));
        const uint8x16_t sum = vaddq_u8(s12_01, vaddq_u8(s01_12, c2));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        uint64_t br_mask;
        if (pos == 0) {
          uint8x16_t seed_lo, seed_hi;
          br_mask =
              txb_neon_lookup16_raw(v01, cnt, po, iscan, v_eob_m1, dc_mask, v3,
                                    tbl, 0, &seed_lo, &seed_hi);
          acc_lo = vpaddlq_u8(seed_lo);
          acc_hi = vpaddlq_u8(seed_hi);
          po = po_40;
        } else {
          br_mask = txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3, tbl,
                                         pos, &acc_lo, &acc_hi);
        }
        if (br_mask != 0) {
          cost += txb_neon_add_br16(br_mask, pos, qcoeff, levels, 2,
                                    TX_CLASS_2D, lps_cost, pos == 0);
        }
        v01 = v23;
        s01_01 = s01_23;
        lv_ptr += 4 * stride;
        pos += 16;
      } while (pos < total);
      break;
    }
  }

  return cost + (int)vaddlvq_u16(acc_lo) + ((int)vaddlvq_u16(acc_hi) << 8);
}
static inline uint8x16_t txb_load_4x4_levels_neon(
    const tran_low_t *const restrict qcoeff) {
  const int32x4_t q0 = vld1q_s32(qcoeff);
  const int32x4_t q1 = vld1q_s32(qcoeff + 4);
  const int32x4_t q2 = vld1q_s32(qcoeff + 8);
  const int32x4_t q3 = vld1q_s32(qcoeff + 12);
  const uint16x8_t u01 =
      vcombine_u16(vqmovun_s32(vqabsq_s32(q0)), vqmovun_s32(vqabsq_s32(q1)));
  const uint16x8_t u23 =
      vcombine_u16(vqmovun_s32(vqabsq_s32(q2)), vqmovun_s32(vqabsq_s32(q3)));
  return vcombine_u8(vqmovn_u16(u01), vqmovn_u16(u23));
}

static inline uint8x16_t txb_4x4_stencil_sum(const uint8x16_t v0,
                                             const TX_CLASS tx_class) {
  const uint32x4_t zeros32 = vdupq_n_u32(0);
  if (tx_class == TX_CLASS_2D) {
    const uint8x16_t s01 = vaddq_u8(v0, txb_neon_vshr1_u8x16_4x4(v0));
    const uint8x16_t s12 = txb_neon_vshr1_u8x16_4x4(s01);
    const uint8x16_t s01_c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(s01), zeros32, 1));
    const uint8x16_t c2 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(v0), zeros32, 2));
    return vaddq_u8(s12, vaddq_u8(s01_c1, c2));
  }
  if (tx_class == TX_CLASS_VERT) {
    const uint8x16_t c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(v0), zeros32, 1));
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v0);
    const uint8x16_t r2 = txb_neon_vshr1_u8x16_4x4(r1);
    const uint8x16_t r3 = txb_neon_vshr1_u8x16_4x4(r2);
    return vaddq_u8(vaddq_u8(r1, r2), vaddq_u8(r3, c1));
  }
  assert(tx_class == TX_CLASS_HORIZ);
  const uint32x4_t u0 = vreinterpretq_u32_u8(v0);
  const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 1));
  const uint8x16_t c2 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 2));
  const uint8x16_t c3 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 3));
  const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v0);
  return vaddq_u8(r1, vaddq_u8(vaddq_u8(c1, c2), c3));
}

static inline uint8x16_t txb_4x4_1d_br_ctx_vec(const uint8x16_t lv12,
                                               const TX_CLASS tx_class) {
  assert(tx_class != TX_CLASS_2D);
  const uint32x4_t zeros32 = vdupq_n_u32(0);
  uint8x16_t mag, br_base;
  if (tx_class == TX_CLASS_VERT) {
    static const DECLARE_ALIGNED(16, uint8_t, kBr4_Ver[16]) = {
      0,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
    };
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(lv12);
    const uint8x16_t r2 = txb_neon_vshr1_u8x16_4x4(r1);
    const uint8x16_t c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(lv12), zeros32, 1));
    mag = vaddq_u8(vaddq_u8(r1, r2), c1);
    br_base = vld1q_u8(kBr4_Ver);
  } else {
    assert(tx_class == TX_CLASS_HORIZ);
    static const DECLARE_ALIGNED(16, uint8_t, kBr4_Hor[16]) = {
      0,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
    };
    const uint32x4_t u12 = vreinterpretq_u32_u8(lv12);
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(lv12);
    const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(u12, zeros32, 1));
    const uint8x16_t c2 = vreinterpretq_u8_u32(vextq_u32(u12, zeros32, 2));
    mag = vaddq_u8(r1, vaddq_u8(c1, c2));
    br_base = vld1q_u8(kBr4_Hor);
  }
  return vaddq_u8(vminq_u8(vrshrq_n_u8(mag, 1), vdupq_n_u8(6)), br_base);
}

static inline uint8x16_t txb_4x4_br_ctx_vec(const uint8x16_t lv12,
                                            const TX_CLASS tx_class) {
  if (tx_class == TX_CLASS_2D) {
    static const DECLARE_ALIGNED(16, uint8_t, kBr4_2d[16]) = {
      0,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
    };
    const uint32x4_t zeros32 = vdupq_n_u32(0);
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(lv12);
    const uint8x16_t s01 = vaddq_u8(lv12, r1);
    const uint8x16_t s01_c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(s01), zeros32, 1));
    const uint8x16_t mag = vaddq_u8(r1, s01_c1);
    return vaddq_u8(vminq_u8(vrshrq_n_u8(mag, 1), vdupq_n_u8(6)),
                    vld1q_u8(kBr4_2d));
  }
  return txb_4x4_1d_br_ctx_vec(lv12, tx_class);
}

static inline int txb_4x4_dc_br_ctx(const uint8x16_t lv_raw,
                                    const TX_CLASS tx_class) {
  const uint8x16_t lv12 = vminq_u8(lv_raw, vdupq_n_u8(TXB_NEON_BR_CTX_MAX_VAL));
  const uint64_t lv_lo = vgetq_lane_u64(vreinterpretq_u64_u8(lv12), 0);
  int d2;
  if (tx_class == TX_CLASS_2D) {
    d2 = (int)((lv_lo >> 40) & 0xFFU);
  } else if (tx_class == TX_CLASS_HORIZ) {
    const uint64_t lv_hi = vgetq_lane_u64(vreinterpretq_u64_u8(lv12), 1);
    d2 = (int)(lv_hi & 0xFFU);
  } else {
    assert(tx_class == TX_CLASS_VERT);
    d2 = (int)((lv_lo >> 16) & 0xFFU);
  }
  const int mag =
      (int)((lv_lo >> 8) & 0xFFU) + (int)((lv_lo >> 32) & 0xFFU) + d2;
  return AOMMIN((mag + 1) >> 1, 6);
}

static inline int txb_4x4_dc_cost(const tran_low_t *const restrict qcoeff,
                                  const uint8x16_t lv_raw, const int dc_nz_ctx,
                                  const TX_CLASS tx_class,
                                  const int dc_sign_ctx,
                                  const LV_MAP_COEFF_COST *const coeff_costs) {
  const tran_low_t v = qcoeff[0];
  const int level = abs(v);
  int cost = coeff_costs->base_cost[dc_nz_ctx][AOMMIN(level, 3)];
  cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = txb_4x4_dc_br_ctx(lv_raw, tx_class);
    cost += get_br_cost(level, coeff_costs->lps_cost[ctx]);
  }
  return cost;
}

// Handles 4x4 blocks with eob in 4..9 (or uint16 vqtbl overflow fallback);
// kept out-of-line to keep vqtbl paths free of register spills.
static AOM_NOINLINE int cost_coeffs_txb_4x4_direct_neon(
    const tran_low_t *const restrict qcoeff, const TX_TYPE tx_type,
    const TX_CLASS tx_class, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const int eob, int cost) {
  assert(eob > 3 && eob <= 16);
  const int16_t *const restrict scan = get_scan(TX_4X4, tx_type)->scan;
  const int (*const lps_cost)[16] = coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t lv_raw = txb_load_4x4_levels_neon(qcoeff);
  const uint8x16_t v0 = vminq_u8(lv_raw, v3);

  uint8x16_t po;
  if (tx_class == TX_CLASS_2D) {
    static const DECLARE_ALIGNED(16, uint8_t, kOff4_2d[16]) = {
      0,
      TXB_NEON_CTX_2D_NEAR,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_NEAR,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_FAR,
    };
    po = vld1q_u8(kOff4_2d);
  } else if (tx_class == TX_CLASS_VERT) {
    static const DECLARE_ALIGNED(16, uint8_t, kOff4_Ver[16]) = {
      NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
      NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
      NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
      NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
    };
    po = vld1q_u8(kOff4_Ver);
  } else {
    assert(tx_class == TX_CLASS_HORIZ);
    static const DECLARE_ALIGNED(16, uint8_t, kOff4_Hor[16]) = {
      NZ_MAP_CTX_0,  NZ_MAP_CTX_0,  NZ_MAP_CTX_0,  NZ_MAP_CTX_0,
      NZ_MAP_CTX_5,  NZ_MAP_CTX_5,  NZ_MAP_CTX_5,  NZ_MAP_CTX_5,
      NZ_MAP_CTX_10, NZ_MAP_CTX_10, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
      NZ_MAP_CTX_10, NZ_MAP_CTX_10, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
    };
    po = vld1q_u8(kOff4_Hor);
  }

  const uint8x16_t sum = txb_4x4_stencil_sum(v0, tx_class);
  const uint8x16_t ctx_vec = vaddq_u8(vminq_u8(vrshrq_n_u8(sum, 1), v4), po);
  const uint64_t ctx_lo = vgetq_lane_u64(vreinterpretq_u64_u8(ctx_vec), 0);
  const uint64_t ctx_hi = vgetq_lane_u64(vreinterpretq_u64_u8(ctx_vec), 1);

  cost += txb_neon_eob_cost(qcoeff, scan, eob, 2, 4, tx_class, coeff_costs);

  // Compute br_ctx once before the loop only if any coeff has
  // level > NUM_BASE_LEVELS, avoiding LLVM LICM hoisting all three tx_class
  // tables onto the fast path.
  uint64_t br_lo = 0;
  uint64_t br_hi = 0;
  if (vmaxvq_u8(lv_raw) > NUM_BASE_LEVELS) {
    const uint8x16_t lv12 =
        vminq_u8(lv_raw, vdupq_n_u8(TXB_NEON_BR_CTX_MAX_VAL));
    const uint8x16_t br_vec = txb_4x4_br_ctx_vec(lv12, tx_class);
    br_lo = vgetq_lane_u64(vreinterpretq_u64_u8(br_vec), 0);
    br_hi = vgetq_lane_u64(vreinterpretq_u64_u8(br_vec), 1);
  }
  int c = eob - 2;
  do {
    const int pos = scan[c];
    const int shift = (pos & 7) << 3;
    const uint64_t word = (pos & 8) ? ctx_hi : ctx_lo;
    const int coeff_ctx = (int)((word >> shift) & 0xFFU);
    const int level = abs(qcoeff[pos]);
    const int min_lvl = AOMMIN(level, 3);
    cost += base_cost[coeff_ctx][4 + min_lvl];
    if (level > NUM_BASE_LEVELS) {
      const uint64_t br_word = (pos & 8) ? br_hi : br_lo;
      const int ctx = (int)((br_word >> shift) & 0xFFU);
      cost += get_br_cost(level, lps_cost[ctx]);
    }
  } while (--c != 0);

  const tran_low_t v = qcoeff[0];
  const int dc_ctx = (tx_class == TX_CLASS_2D) ? 0 : (int)(ctx_lo & 0xFFU);
  const int level = abs(v);
  cost += base_cost[dc_ctx][AOMMIN(level, 3)];
  cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = (int)(br_lo & 0xFFU);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}

static inline int txb_neon_add_br16_4x4(uint64_t br_mask,
                                        const tran_low_t *const restrict qcoeff,
                                        const uint8x16_t lv_raw,
                                        const uint8x16_t br_ctx_vec,
                                        const int (*const lps_cost)[16]) {
  assert(br_mask != 0);
  br_mask &= 0x8888888888888888ULL;
  const uint64_t br_lo = vgetq_lane_u64(vreinterpretq_u64_u8(br_ctx_vec), 0);
  const uint64_t br_hi = vgetq_lane_u64(vreinterpretq_u64_u8(br_ctx_vec), 1);
  const uint64_t lv_lo = vgetq_lane_u64(vreinterpretq_u64_u8(lv_raw), 0);
  const uint64_t lv_hi = vgetq_lane_u64(vreinterpretq_u64_u8(lv_raw), 1);
  int br_cost = 0;
  do {
    const int lane = aom_ctzll(br_mask) >> 2;
    const int shift = (lane & 7) << 3;
    const uint64_t lv_word = (lane & 8) ? lv_hi : lv_lo;
    const int lv8 = (int)((lv_word >> shift) & 0xFFU);
    const uint64_t br_word = (lane & 8) ? br_hi : br_lo;
    const int br_ctx = (int)((br_word >> shift) & 0xFFU);
    if (lv8 < MAX_BASE_BR_RANGE) {
      br_cost += lps_cost[br_ctx][lv8 - 1 - NUM_BASE_LEVELS];
    } else {
      const int level = abs(qcoeff[lane]);
      br_cost += get_br_cost(level, lps_cost[br_ctx]);
    }
    br_mask &= br_mask - 1;
  } while (br_mask != 0);
  return br_cost;
}

// Kept out-of-line so the common 2D 4x4 vqtbl path keeps minimal register
// pressure.
static AOM_NOINLINE int cost_coeffs_txb_4x4_vqtbl_1d_neon(
    const tran_low_t *const restrict qcoeff, const TX_TYPE tx_type,
    const TX_CLASS tx_class, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const int eob, int cost) {
  assert(tx_class != TX_CLASS_2D);
  assert(eob >= 10 && eob <= 16);
  const int (*const lps_cost)[16] = coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  TxbNeonTbl tbl;
  if (txb_neon_build_tbl(base_cost, NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10,
                         &tbl) < 0) {
    return cost_coeffs_txb_4x4_direct_neon(qcoeff, tx_type, tx_class,
                                           dc_sign_ctx, coeff_costs, eob, cost);
  }

  const SCAN_ORDER *const scan_order = get_scan(TX_4X4, tx_type);
  const int16_t *const restrict scan = scan_order->scan;
  const int16_t *const restrict iscan = scan_order->iscan;

  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t lv_raw = txb_load_4x4_levels_neon(qcoeff);
  const uint8x16_t v0 = vminq_u8(lv_raw, v3);

  const uint8x16_t po_x4 =
      vld1q_u8((tx_class == TX_CLASS_VERT) ? kTxbNeonPo4Ver : kTxbNeonPo4Hor0);
  const uint8x16_t sum = txb_4x4_stencil_sum(v0, tx_class);
  const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
  uint8x16_t lo, hi;
  const uint64_t br_mask = txb_neon_lookup16_raw(
      v0, cnt, po_x4, iscan, vdupq_n_s16((int16_t)(eob - 1)),
      vld1q_u8(kTxbNeonDcMask), v3, &tbl, 0, &lo, &hi);
  cost += (int)vaddlvq_u8(lo) + ((int)vaddlvq_u8(hi) << 8);
  if (br_mask != 0) {
    const uint8x16_t lv12 =
        vminq_u8(lv_raw, vdupq_n_u8(TXB_NEON_BR_CTX_MAX_VAL));
    cost +=
        txb_neon_add_br16_4x4(br_mask, qcoeff, lv_raw,
                              txb_4x4_1d_br_ctx_vec(lv12, tx_class), lps_cost);
  }

  assert(get_lower_levels_ctx_eob(2, 4, eob - 1) == 3);
  cost += txb_neon_eob_cost(qcoeff, scan, eob, 2, 4, tx_class, coeff_costs);
  const int dc_ctx = NZ_MAP_CTX_0 + (int)vgetq_lane_u8(cnt, 0);
  cost += txb_4x4_dc_cost(qcoeff, lv_raw, dc_ctx, tx_class, dc_sign_ctx,
                          coeff_costs);
  return cost;
}

// Kept out-of-line to keep 4x4 table setup and vqtbl costing out of callers.
static AOM_NOINLINE int cost_coeffs_txb_4x4_vqtbl_neon(
    const tran_low_t *const restrict qcoeff, const TX_TYPE tx_type,
    const int dc_sign_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    const int eob, int cost) {
  assert(tx_type_to_class[tx_type] == TX_CLASS_2D);
  assert(eob >= 10 && eob <= 16);
  const int (*const lps_cost)[16] = coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  TxbNeonTbl tbl;
  if (txb_neon_build_tbl(base_cost, TXB_NEON_CTX_2D_NEAR, TXB_NEON_CTX_2D_MID,
                         TXB_NEON_CTX_2D_FAR, &tbl) < 0) {
    return cost_coeffs_txb_4x4_direct_neon(qcoeff, tx_type, TX_CLASS_2D,
                                           dc_sign_ctx, coeff_costs, eob, cost);
  }

  const SCAN_ORDER *const scan_order = get_scan(TX_4X4, tx_type);
  const int16_t *const restrict scan = scan_order->scan;
  const int16_t *const restrict iscan = scan_order->iscan;

  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t lv_raw = txb_load_4x4_levels_neon(qcoeff);
  const uint8x16_t v0 = vminq_u8(lv_raw, v3);

  const uint8x16_t sum = txb_4x4_stencil_sum(v0, TX_CLASS_2D);
  const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
  uint8x16_t lo, hi;
  const uint64_t br_mask =
      txb_neon_lookup16_raw(v0, cnt, vld1q_u8(kTxbNeonPo4_2d_sq), iscan,
                            vdupq_n_s16((int16_t)(eob - 1)),
                            vld1q_u8(kTxbNeonDcMask), v3, &tbl, 0, &lo, &hi);
  cost += (int)vaddlvq_u8(lo) + ((int)vaddlvq_u8(hi) << 8);
  if (br_mask != 0) {
    const uint8x16_t lv12 =
        vminq_u8(lv_raw, vdupq_n_u8(TXB_NEON_BR_CTX_MAX_VAL));
    cost +=
        txb_neon_add_br16_4x4(br_mask, qcoeff, lv_raw,
                              txb_4x4_br_ctx_vec(lv12, TX_CLASS_2D), lps_cost);
  }

  assert(get_lower_levels_ctx_eob(2, 4, eob - 1) == 3);
  cost += txb_neon_eob_cost(qcoeff, scan, eob, 2, 4, TX_CLASS_2D, coeff_costs);
  cost +=
      txb_4x4_dc_cost(qcoeff, lv_raw, 0, TX_CLASS_2D, dc_sign_ctx, coeff_costs);
  return cost;
}

// Kept out-of-line to isolate levels_buf[TX_PAD_2D] from the table-check
// frame.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon_work(
    const tran_low_t *const restrict qcoeff, const TX_TYPE tx_type,
    const uint32_t tx_info, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const int eob, int cost,
    const TxbNeonTbl *const tbl) {
  const TX_SIZE tx_size = txb_info_tx_size(tx_info);
  const TX_CLASS tx_class = txb_info_tx_class(tx_info);
  const int bhl = txb_info_bhl(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  const int width = get_txb_wide(tx_size);
  const int height = 1 << bhl;
  const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
  const int16_t *const scan = scan_order->scan;
  assert(tx_size != TX_4X4);
  DECLARE_ALIGNED(16, uint8_t, levels_buf[TX_PAD_2D]);
  uint8_t *const levels = set_levels(levels_buf, height);

  const int active_w = AOMMAX(n_cols, (scan[eob - 1] >> bhl) + 1);
  const int align = (bhl == 2) ? 3 : ((bhl == 3) ? 1 : 0);
  const int init_w = AOMMIN((active_w + align) & ~align, width);
  av1_txb_init_levels_neon(qcoeff, init_w, height, levels);

  cost +=
      txb_neon_eob_cost(qcoeff, scan, eob, bhl, width, tx_class, coeff_costs);

  // Compute DC cost alongside EOB cost so worker loops need no dc_sign_ctx or
  // duplicate DC epilogues.
  {
    const tran_low_t v = qcoeff[0];
    const int level = abs(v);
    const int dc_ctx =
        (tx_class == TX_CLASS_2D)
            ? 0
            : get_lower_levels_ctx_dc(levels, (intptr_t)height + TX_PAD_HOR,
                                      tx_class);
    cost += coeff_costs->base_cost[dc_ctx][AOMMIN(level, 3)];
    cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx(levels, 0, bhl, tx_class);
      cost += get_br_cost(level, coeff_costs->lps_cost[br_ctx]);
    }
  }

  if (tx_class != TX_CLASS_2D) {
    return cost_coeffs_txb_high_eob_neon_1d(qcoeff, scan_order, eob, levels,
                                            tx_info, coeff_costs, cost, tbl);
  }
  if (bhl == 5) {
    return cost_coeffs_txb_high_eob_neon_bhl5(qcoeff, scan_order, eob, levels,
                                              tx_info, coeff_costs, cost, tbl);
  }
  return cost_coeffs_txb_high_eob_neon_2d(qcoeff, scan_order, eob, levels,
                                          tx_info, coeff_costs, cost, tbl);
}

// Builds and bounds-checks the vqtbl4q table BEFORE allocating
// levels_buf[TX_PAD_2D], so table overflow tail-calls
// av1_cost_coeffs_txb_coeffs_c() with zero stack allocation or duplicate level
// conversion.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon(
    const tran_low_t *const restrict qcoeff, const TX_TYPE tx_type,
    const uint32_t tx_info, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const int eob, int cost) {
  const TX_SIZE tx_size = txb_info_tx_size(tx_info);
  const TX_CLASS tx_class = txb_info_tx_class(tx_info);
  int off0, off1, off2;
  if (tx_class == TX_CLASS_2D) {
    txb_neon_2d_ctx_offsets(tx_size, &off0, &off1, &off2);
  } else {
    off0 = NZ_MAP_CTX_0;
    off1 = NZ_MAP_CTX_5;
    off2 = NZ_MAP_CTX_10;
  }
  TxbNeonTbl tbl;
  if (txb_neon_build_tbl(coeff_costs->base_cost, off0, off1, off2, &tbl) < 0) {
    return av1_cost_coeffs_txb_coeffs_c(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                        coeff_costs, eob, cost);
  }
  return cost_coeffs_txb_high_eob_neon_work(
      qcoeff, tx_type, tx_info, dc_sign_ctx, coeff_costs, eob, cost, &tbl);
}
#endif  // AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN

int av1_cost_coeffs_txb_coeffs_neon(
    const tran_low_t *const qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const int dc_sign_ctx,
    const struct lv_map_coeff_cost *const coeff_costs, const int eob,
    int cost) {
  assert(qcoeff != NULL && coeff_costs != NULL);
  assert(tx_size < TX_SIZES_ALL);
  assert(tx_type < TX_TYPES);
  assert(dc_sign_ctx >= 0 && dc_sign_ctx < DC_SIGN_CONTEXTS);
  assert(eob >= 1 && eob <= get_txb_wide(tx_size) * get_txb_high(tx_size));
#if AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN
  if (eob <= 3) {
    return av1_cost_coeffs_txb_coeffs_c(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                        coeff_costs, eob, cost);
  }
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  if (tx_size == TX_4X4) {
    if (eob >= 10) {
      if (tx_class != TX_CLASS_2D) {
        return cost_coeffs_txb_4x4_vqtbl_1d_neon(
            qcoeff, tx_type, tx_class, dc_sign_ctx, coeff_costs, eob, cost);
      }
      return cost_coeffs_txb_4x4_vqtbl_neon(qcoeff, tx_type, dc_sign_ctx,
                                            coeff_costs, eob, cost);
    }
    return cost_coeffs_txb_4x4_direct_neon(qcoeff, tx_type, tx_class,
                                           dc_sign_ctx, coeff_costs, eob, cost);
  }
  if (eob > 15) {
    const int bhl = get_txb_bhl(tx_size);
    const int width = get_txb_wide(tx_size);
    const int height = 1 << bhl;
    uint32_t meta;
    if (txb_neon_high_eob_meta(tx_size, bhl, tx_class, width, height, eob,
                               &meta)) {
      return cost_coeffs_txb_high_eob_neon(qcoeff, tx_type, meta, dc_sign_ctx,
                                           coeff_costs, eob, cost);
    }
  }
#endif  // AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN
  return av1_cost_coeffs_txb_coeffs_c(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                      coeff_costs, eob, cost);
}
