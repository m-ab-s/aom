/*
 * Copyright (c) 2018, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <assert.h>
#include <emmintrin.h>  // SSE2
#include <smmintrin.h>  /* SSE4.1 */
#include <immintrin.h>  /* AVX2 */
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "config/av1_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/x86/mem_sse2.h"
#include "aom_dsp/x86/synonyms.h"
#include "aom_dsp/x86/synonyms_avx2.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/txb_common.h"
#include "av1/encoder/block.h"
#include "av1/encoder/cost.h"
#include "av1/encoder/rd.h"
#include "av1/encoder/txb_rdopt_utils.h"

void av1_txb_init_levels_avx2(const tran_low_t *const coeff, const int width,
                              const int height, uint8_t *const levels) {
  assert(TX_PAD_HOR == 4 && TX_PAD_BOTTOM == 4);
  const __m256i y_zeros = _mm256_setzero_si256();
  const __m128i zero = _mm256_castsi256_si128(y_zeros);

  uint8_t *ls = levels;
  const tran_low_t *cf = coeff;

  // Specialize each transform height with its constant padded stride
  // (height + TX_PAD_HOR) and zero the TX_PAD_BOTTOM (4) trailing rows directly
  // after the loop.
  if (height == 4) {
    assert(width > 0 && width % 4 == 0);
    // Padded stride = 4 + 4 = 8; 4 rows of 4 coeffs + 4 zero-pad bytes per
    // iter.
    uint8_t *const ls_end = levels + width * 8;
    do {
      const __m256i c0 = yy_loadu_256(cf);
      const __m256i c1 = yy_loadu_256(cf + 8);
      const __m256i abs01 = _mm256_abs_epi16(_mm256_packs_epi32(c0, c1));
      const __m256i abs01_8 = _mm256_packs_epi16(abs01, y_zeros);
      const __m256i res_ = _mm256_shuffle_epi32(abs01_8, 0xd8);
      const __m256i res = _mm256_permute4x64_epi64(res_, 0xd8);
      yy_storeu_256(ls, res);
      ls += 32;
      cf += 16;
    } while (ls < ls_end);
    // Zero 4 bottom padding rows (4 * 8 = 32 bytes).
    yy_storeu_256(ls, y_zeros);
  } else if (height == 8) {
    assert(width > 0 && width % 4 == 0);
    // Padded stride = 8 + 4 = 12; 4 rows per iteration (4 * 12 = 48 bytes).
    uint8_t *const ls_end = levels + width * 12;
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      const __m128i res0 = _mm256_castsi256_si128(res);
      const __m128i res1 = _mm256_extracti128_si256(res, 1);

      xx_storel_64(ls, res0);
      xx_storel_32(ls + 8, zero);
      xx_storel_64(ls + 12, _mm_srli_si128(res0, 8));
      xx_storel_32(ls + 20, zero);
      xx_storel_64(ls + 24, res1);
      xx_storel_32(ls + 32, zero);
      xx_storel_64(ls + 36, _mm_srli_si128(res1, 8));
      xx_storel_32(ls + 44, zero);
      cf += 32;
      ls += 48;
    } while (ls < ls_end);
    // Zero 4 bottom padding rows (4 * 12 = 48 bytes).
    yy_storeu_256(ls, y_zeros);
    xx_storeu_128(ls + 32, zero);
  } else if (height == 16) {
    assert(width > 0 && width % 2 == 0);
    // Padded stride = 16 + 4 = 20; 2 rows per iteration (2 * 20 = 40 bytes).
    uint8_t *const ls_end = levels + width * 20;
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);

      xx_storeu_128(ls, _mm256_castsi256_si128(res));
      xx_storeu_128(ls + 20, _mm256_extracti128_si256(res, 1));
      cf += 32;
      xx_storel_32(ls + 16, zero);
      xx_storel_32(ls + 36, zero);
      ls += 40;
    } while (ls < ls_end);
    // Zero 4 bottom padding rows (4 * 20 = 80 bytes).
    yy_storeu_256(ls, y_zeros);
    yy_storeu_256(ls + 32, y_zeros);
    xx_storeu_128(ls + 64, zero);
  } else {
    assert(height == 32 && width > 0);
    // Padded stride = 32 + 4 = 36; 1 row per iteration (36 bytes).
    uint8_t *const ls_end = levels + width * 36;
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);

      yy_storeu_256(ls, res);
      cf += 32;
      xx_storel_32(ls + 32, zero);
      ls += 36;
    } while (ls < ls_end);
    // Zero 4 bottom padding rows (4 * 36 = 144 bytes).
    yy_storeu_256(ls, y_zeros);
    yy_storeu_256(ls + 32, y_zeros);
    yy_storeu_256(ls + 64, y_zeros);
    yy_storeu_256(ls + 96, y_zeros);
    xx_storeu_128(ls + 128, zero);
  }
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

// Horizontally sum four 64-bit SAD lanes. Both base-cost and BR SADs can
// accumulate up to 64 SADs per lane (<= 64 * 8 * 255 = 130560), so
// v_sum_lo + (v_sum_hi << 8) <= 33,553,920 per lane and s64 <= 134,215,680.
static inline int hsum_sad_avx2(const __m256i v_sum_lo,
                                const __m256i v_sum_hi) {
  const __m256i v_total =
      _mm256_add_epi32(v_sum_lo, _mm256_slli_epi32(v_sum_hi, 8));
  const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(v_total),
                                     _mm256_extracti128_si256(v_total, 1));
  const __m128i s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
  return _mm_cvtsi128_si32(s64);
}

static AOM_FORCE_INLINE int txb_ctz_u32(unsigned int n) {
  assert(n != 0);
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(n);
#else
  return get_msb(n & (~n + 1U));
#endif
}

static AOM_FORCE_INLINE int cost_golomb_ge15_avx2(int abs_qc) {
  assert(abs_qc >= 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE);
  const int r = abs_qc - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
  return av1_cost_literal(2 * get_msb((unsigned int)r) + 1);
}

static AOM_FORCE_INLINE int cost_golomb_avx2(int abs_qc) {
  if (abs_qc >= 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
    return cost_golomb_ge15_avx2(abs_qc);
  }
  return 0;
}

static AOM_FORCE_INLINE int cost_br_avx2(int level, const int *const lps_row) {
  assert(level > NUM_BASE_LEVELS);
  const int base_range = AOMMIN(level - 1 - NUM_BASE_LEVELS, COEFF_BASE_RANGE);
  return lps_row[base_range] + cost_golomb_avx2(level);
}

// Convert 32 tran_low_t coefficients directly into 32 uint8_t levels clamped to
// [0, INT8_MAX] without touching a levels[] stack buffer.
static AOM_FORCE_INLINE __m256i
load_32_levels_avx2(const tran_low_t *const cf) {
  const __m256i abs_coeff0 = _mm256_abs_epi32(yy_loadu_256(cf));
  const __m256i abs_coeff1 = _mm256_abs_epi32(yy_loadu_256(cf + 8));
  const __m256i abs_coeff2 = _mm256_abs_epi32(yy_loadu_256(cf + 16));
  const __m256i abs_coeff3 = _mm256_abs_epi32(yy_loadu_256(cf + 24));
  const __m256i p01 = _mm256_packs_epi32(abs_coeff0, abs_coeff1);
  const __m256i p23 = _mm256_packs_epi32(abs_coeff2, abs_coeff3);
  const __m256i p0123 = _mm256_packs_epi16(p01, p23);
  const __m256i perm = _mm256_permute4x64_epi64(p0123, 0xd8);
  return _mm256_shuffle_epi32(perm, 0xd8);
}

static AOM_FORCE_INLINE __m128i
load_16_levels_128_avx2(const tran_low_t *const cf) {
  const __m256i abs_coeff0 = _mm256_abs_epi32(yy_loadu_256(cf));
  const __m256i abs_coeff1 = _mm256_abs_epi32(yy_loadu_256(cf + 8));
  const __m256i p01 = _mm256_packs_epi32(abs_coeff0, abs_coeff1);
  const __m128i lo = _mm256_castsi256_si128(p01);
  const __m128i hi = _mm256_extracti128_si256(p01, 1);
  return _mm_shuffle_epi32(_mm_packs_epi16(lo, hi), 0xd8);
}

static AOM_FORCE_INLINE __m128i
load_8_levels_128_avx2(const tran_low_t *const cf) {
  const __m256i abs_coeff0 = _mm256_abs_epi32(yy_loadu_256(cf));
  const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(abs_coeff0),
                                      _mm256_extracti128_si256(abs_coeff0, 1));
  return _mm_packs_epi16(p16, _mm_setzero_si128());
}

// 16-entry 16-bit cost LUT packed into low/high byte planes for single-vpshufb
// lookups across 4 levels (base 0..3 or BR 3..6).
// Every TX_SIZE uses at most 15 AC 2D contexts (3 groups of 5 contexts):
//   square (w == h): {1..5,  6..10, 21..25} -> remapped {0..4, 5..9, 10..14}
//   tall   (w <  h): {6..10, 11..15, 21..25} -> remapped {0..4, 5..9, 10..14}
//   wide   (w >  h): {6..10, 16..20, 21..25} -> remapped {0..4, 5..9, 10..14}
// Bounds: base_cost[c][k] <= 7680 (+ 512 AC sign), lps_cost[c][k] <= 15360,
// both well within UINT16_MAX.
typedef struct {
  __m128i lo[4];
  __m128i hi[4];
} CostLut16;

static AOM_FORCE_INLINE void pack_8ctx_costs_avx2(
    const __m256i rows[4], const __m256i *const shuf_bytes,
    __m256i *const out01, __m256i *const out23) {
  const __m256i p01 = _mm256_packus_epi32(rows[0], rows[1]);
  const __m256i p23 = _mm256_packus_epi32(rows[2], rows[3]);
  const __m256i transpose0 = _mm256_unpacklo_epi16(p01, p23);
  const __m256i transpose1 = _mm256_unpackhi_epi16(p01, p23);
  const __m256i packed01 = _mm256_unpacklo_epi16(transpose0, transpose1);
  const __m256i packed23 = _mm256_unpackhi_epi16(transpose0, transpose1);
  *out01 = _mm256_shuffle_epi8(packed01, *shuf_bytes);
  *out23 = _mm256_shuffle_epi8(packed23, *shuf_bytes);
}

static AOM_FORCE_INLINE void merge_lut_pair_avx2(
    const __m256i a, const __m256i b, __m128i *const lo_a, __m128i *const hi_a,
    __m128i *const lo_b, __m128i *const hi_b) {
  const __m256i u0 = _mm256_unpacklo_epi32(a, b);
  const __m256i u1 = _mm256_unpackhi_epi32(a, b);
  const __m128i u0_0 = _mm256_castsi256_si128(u0);
  const __m128i u0_1 = _mm256_extracti128_si256(u0, 1);
  const __m128i u1_0 = _mm256_castsi256_si128(u1);
  const __m128i u1_1 = _mm256_extracti128_si256(u1, 1);
  *lo_a = _mm_unpacklo_epi32(u0_0, u0_1);
  *hi_a = _mm_unpackhi_epi32(u0_0, u0_1);
  *lo_b = _mm_unpacklo_epi32(u1_0, u1_1);
  *hi_b = _mm_unpackhi_epi32(u1_0, u1_1);
}

static inline void load_15_base_costs_128(const int base_cost[][8],
                                          const int ctx_group0_offset,
                                          const int ctx_group1_offset,
                                          CostLut16 *const lut) {
  const int (*const ctx_group0)[8] = base_cost + ctx_group0_offset;
  const int (*const ctx_group1)[8] = base_cost + ctx_group1_offset;
  const int (*const ctx_group2)[8] = base_cost + 21;
#ifndef NDEBUG
  for (int i = 0; i < 5; ++i) {
    for (int k = 4; k < 8; ++k) {
      assert(ctx_group0[i][k] >= 0 && ctx_group0[i][k] <= UINT16_MAX);
      assert(ctx_group1[i][k] >= 0 && ctx_group1[i][k] <= UINT16_MAX);
      assert(ctx_group2[i][k] >= 0 && ctx_group2[i][k] <= UINT16_MAX);
    }
  }
#endif
  const __m256i shuf_bytes =
      _mm256_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15, 0,
                       2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15);

  __m256i a01, a23, b01, b23;
  // Batch A: remapped contexts 0..7 = ctx_group0[0..4], ctx_group1[0..2].
  {
    const __m256i rows_a[4] = {
      yy_loadu2_128(ctx_group0[4] + 4, ctx_group0[0] + 4),
      yy_loadu2_128(ctx_group1[0] + 4, ctx_group0[1] + 4),
      yy_loadu2_128(ctx_group1[1] + 4, ctx_group0[2] + 4),
      yy_loadu2_128(ctx_group1[2] + 4, ctx_group0[3] + 4),
    };
    pack_8ctx_costs_avx2(rows_a, &shuf_bytes, &a01, &a23);
  }
  // Batch B: remapped contexts 8..14 = ctx_group1[3..4], ctx_group2[0..4],
  // slot 15 = 0.
  {
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i rows_b[4] = {
      yy_loadu2_128(ctx_group2[2] + 4, ctx_group1[3] + 4),
      yy_loadu2_128(ctx_group2[3] + 4, ctx_group1[4] + 4),
      yy_loadu2_128(ctx_group2[4] + 4, ctx_group2[0] + 4),
      _mm256_inserti128_si256(v_zero, xx_loadu_128(ctx_group2[1] + 4), 0),
    };
    pack_8ctx_costs_avx2(rows_b, &shuf_bytes, &b01, &b23);
  }

  merge_lut_pair_avx2(a01, b01, &lut->lo[0], &lut->hi[0], &lut->lo[1],
                      &lut->hi[1]);
  merge_lut_pair_avx2(a23, b23, &lut->lo[2], &lut->hi[2], &lut->lo[3],
                      &lut->hi[3]);
}

// Pack lps_cost[7..20][0..3] (all 14 AC 2D br_ctx values, for levels 3..6)
// into single-vpshufb 16-bit LUTs. Lazily invoked on dense chunks (>= 2 AC
// coefficients with level >= 3). Bounds: lps_cost[c][0..3] <= 15360 << 65535.
static void load_14_lps_costs_128(const int lps_ac[][16],
                                  CostLut16 *const lut) {
#ifndef NDEBUG
  for (int i = 0; i < 14; ++i) {
    for (int k = 0; k < 4; ++k) {
      assert(lps_ac[i][k] >= 0 && lps_ac[i][k] <= UINT16_MAX);
    }
  }
#endif
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i shuf_bytes =
      _mm256_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15, 0,
                       2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15);
  __m256i a01, a23, b01, b23;
  // Batch A: remapped br_ctx 0..7 = original br_ctx 7..14.
  {
    const __m256i rows_a[4] = {
      yy_loadu2_128(lps_ac[4], lps_ac[0]),
      yy_loadu2_128(lps_ac[5], lps_ac[1]),
      yy_loadu2_128(lps_ac[6], lps_ac[2]),
      yy_loadu2_128(lps_ac[7], lps_ac[3]),
    };
    pack_8ctx_costs_avx2(rows_a, &shuf_bytes, &a01, &a23);
  }
  // Batch B: remapped br_ctx 8..13 = original br_ctx 15..20, slots 14..15 = 0.
  {
    const __m256i rows_b[4] = {
      yy_loadu2_128(lps_ac[12], lps_ac[8]),
      yy_loadu2_128(lps_ac[13], lps_ac[9]),
      _mm256_inserti128_si256(v_zero, xx_loadu_128(lps_ac[10]), 0),
      _mm256_inserti128_si256(v_zero, xx_loadu_128(lps_ac[11]), 0),
    };
    pack_8ctx_costs_avx2(rows_b, &shuf_bytes, &b01, &b23);
  }

  merge_lut_pair_avx2(a01, b01, &lut->lo[0], &lut->hi[0], &lut->lo[1],
                      &lut->hi[1]);
  merge_lut_pair_avx2(a23, b23, &lut->lo[2], &lut->hi[2], &lut->lo[3],
                      &lut->hi[3]);
}

static AOM_FORCE_INLINE __m256i
compute_ctx_2d_avx2(const __m256i n[5], const __m256i *const pos_to_offset) {
  const __m256i v_zero = _mm256_setzero_si256();
  __m256i cnt = _mm256_add_epi8(n[0], n[1]);
  cnt = _mm256_add_epi8(cnt, n[2]);
  cnt = _mm256_add_epi8(cnt, n[3]);
  cnt = _mm256_add_epi8(cnt, n[4]);
  cnt = _mm256_min_epu8(_mm256_avg_epu8(cnt, v_zero), _mm256_set1_epi8(4));
  return _mm256_add_epi8(cnt, *pos_to_offset);
}

typedef struct {
  __m256i v_lvl;
  __m256i m_gt2_in;
  __m256i u_r1;
  __m256i u_c1;
  __m256i u_c1r1;
  __m256i br_off_r;
} Br32Avx2Args;

static int accum_br_32_avx2(uint32_t gt2_mask, const Br32Avx2Args *const args,
                            const tran_low_t *const qcoeff_ptr,
                            const int lps_ac[][16], CostLut16 *const lps_lut,
                            bool *const lps_lut_ready, __m256i *const v_sum_lo,
                            __m256i *const v_sum_hi) {
  const __m256i v_lvl = args->v_lvl;
  const __m256i m_gt2_in = args->m_gt2_in;
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i br_sum =
      _mm256_adds_epu8(_mm256_adds_epu8(args->u_r1, args->u_c1), args->u_c1r1);
  const __m256i br_mag =
      _mm256_min_epu8(_mm256_avg_epu8(br_sum, v_zero), _mm256_set1_epi8(6));
  const __m256i v_br_ctx_r = _mm256_add_epi8(br_mag, args->br_off_r);

  // Single-element fast path when lps_lut has not yet been packed.
  if (!*lps_lut_ready && (gt2_mask & (gt2_mask - 1)) == 0) {
    DECLARE_ALIGNED(32, uint8_t, ctx_buf[32]);
    yy_storeu_256(ctx_buf, v_br_ctx_r);
    const int idx = txb_ctz_u32(gt2_mask);
    return cost_br_avx2(abs(qcoeff_ptr[idx]), lps_ac[ctx_buf[idx]]);
  }

  if (!*lps_lut_ready) {
    load_14_lps_costs_128(lps_ac, lps_lut);
    *lps_lut_ready = true;
  }

  const __m256i m_gt6 = _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(6));
  const __m256i m_3to6 = _mm256_andnot_si256(m_gt6, m_gt2_in);
  const __m256i m_gt3 = _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(3));
  const __m256i m_gt4 = _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(4));
  const __m256i m_gt5 = _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(5));

  const __m256i l0_lo = _mm256_broadcastsi128_si256(lps_lut->lo[0]);
  const __m256i l1_lo = _mm256_broadcastsi128_si256(lps_lut->lo[1]);
  const __m256i l2_lo = _mm256_broadcastsi128_si256(lps_lut->lo[2]);
  const __m256i l3_lo = _mm256_broadcastsi128_si256(lps_lut->lo[3]);
  const __m256i blo34 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_lo, v_br_ctx_r),
                         _mm256_shuffle_epi8(l1_lo, v_br_ctx_r), m_gt3);
  const __m256i blo56 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(l2_lo, v_br_ctx_r),
                         _mm256_shuffle_epi8(l3_lo, v_br_ctx_r), m_gt5);
  const __m256i blo = _mm256_blendv_epi8(blo34, blo56, m_gt4);

  const __m256i l0_hi = _mm256_broadcastsi128_si256(lps_lut->hi[0]);
  const __m256i l1_hi = _mm256_broadcastsi128_si256(lps_lut->hi[1]);
  const __m256i l2_hi = _mm256_broadcastsi128_si256(lps_lut->hi[2]);
  const __m256i l3_hi = _mm256_broadcastsi128_si256(lps_lut->hi[3]);
  const __m256i bhi34 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_hi, v_br_ctx_r),
                         _mm256_shuffle_epi8(l1_hi, v_br_ctx_r), m_gt3);
  const __m256i bhi56 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(l2_hi, v_br_ctx_r),
                         _mm256_shuffle_epi8(l3_hi, v_br_ctx_r), m_gt5);
  const __m256i bhi = _mm256_blendv_epi8(bhi34, bhi56, m_gt4);

  *v_sum_lo = _mm256_add_epi64(
      *v_sum_lo, _mm256_sad_epu8(_mm256_and_si256(blo, m_3to6), v_zero));
  *v_sum_hi = _mm256_add_epi64(
      *v_sum_hi, _mm256_sad_epu8(_mm256_and_si256(bhi, m_3to6), v_zero));

  uint32_t gt6_mask =
      (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(m_gt2_in, m_gt6));
  if (!gt6_mask) return 0;

  const __m256i v_br_rng =
      _mm256_min_epu8(_mm256_sub_epi8(v_lvl, _mm256_set1_epi8(3)),
                      _mm256_set1_epi8((int8_t)COEFF_BASE_RANGE));
  const __m256i v_16_1 = _mm256_set1_epi16((1 << 8) | 16);
  const __m256i p_lo = _mm256_unpacklo_epi8(v_br_ctx_r, v_br_rng);
  const __m256i p_hi = _mm256_unpackhi_epi8(v_br_ctx_r, v_br_rng);
  const __m256i idx_lo = _mm256_maddubs_epi16(p_lo, v_16_1);
  const __m256i idx_hi = _mm256_maddubs_epi16(p_hi, v_16_1);
  DECLARE_ALIGNED(32, uint16_t, br_idx[32]);
  yy_storeu_256(br_idx, _mm256_permute2x128_si256(idx_lo, idx_hi, 0x20));
  yy_storeu_256(br_idx + 16, _mm256_permute2x128_si256(idx_lo, idx_hi, 0x31));

  int br_cost = 0;
  do {
    const int idx = txb_ctz_u32(gt6_mask);
    const uint16_t b = br_idx[idx];
    br_cost += lps_ac[b >> 4][b & 15];
    gt6_mask &= gt6_mask - 1;
  } while (gt6_mask);

  uint32_t gt14_mask = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(
      m_gt2_in, _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(14))));
  while (gt14_mask) {
    const int idx = txb_ctz_u32(gt14_mask);
    br_cost += cost_golomb_ge15_avx2(abs(qcoeff_ptr[idx]));
    gt14_mask &= gt14_mask - 1;
  }
  return br_cost;
}

// Cold-path BR costing for 4x4 blocks when at least one AC coefficient > 2.
// Kept out-of-line so the common 4x4 (gt2_mask == 0) path stays compact.
static AOM_NOINLINE int accum_br_16_avx2(const __m128i v_lvl,
                                         const __m128i m_gt2_in,
                                         uint32_t gt2_mask,
                                         const tran_low_t *const qcoeff,
                                         const int lps_ac[][16]) {
  const __m128i zero128 = _mm_setzero_si128();
  const __m128i u_r1 = _mm_srli_epi32(v_lvl, 8);
  const __m128i u_c1 = _mm_srli_si128(v_lvl, 4);
  const __m128i u_c1r1 = _mm_srli_si128(u_r1, 4);
  const __m128i br_sum = _mm_adds_epu8(_mm_adds_epu8(u_r1, u_c1), u_c1r1);
  const __m128i br_mag =
      _mm_min_epu8(_mm_avg_epu8(br_sum, zero128), _mm_set1_epi8(6));
  const __m128i br_off =
      _mm_setr_epi8(7, 0, 7, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7);
  const __m128i v_br_ctx_r = _mm_add_epi8(br_mag, br_off);
  if ((gt2_mask & (gt2_mask - 1)) == 0) {
    DECLARE_ALIGNED(16, uint8_t, ctx_buf[16]);
    xx_storeu_128(ctx_buf, v_br_ctx_r);
    const int idx = txb_ctz_u32(gt2_mask);
    return cost_br_avx2(abs(qcoeff[idx]), lps_ac[ctx_buf[idx]]);
  }

  CostLut16 lps_lut;
  load_14_lps_costs_128(lps_ac, &lps_lut);
  const __m128i m_gt6 = _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(6));
  const __m128i m_3to6 = _mm_andnot_si128(m_gt6, m_gt2_in);
  const __m128i m_gt3 = _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(3));
  const __m128i m_gt4 = _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(4));
  const __m128i m_gt5 = _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(5));
  const __m128i llo34 =
      _mm_blendv_epi8(_mm_shuffle_epi8(lps_lut.lo[0], v_br_ctx_r),
                      _mm_shuffle_epi8(lps_lut.lo[1], v_br_ctx_r), m_gt3);
  const __m128i llo56 =
      _mm_blendv_epi8(_mm_shuffle_epi8(lps_lut.lo[2], v_br_ctx_r),
                      _mm_shuffle_epi8(lps_lut.lo[3], v_br_ctx_r), m_gt5);
  const __m128i llo = _mm_blendv_epi8(llo34, llo56, m_gt4);
  const __m128i lhi34 =
      _mm_blendv_epi8(_mm_shuffle_epi8(lps_lut.hi[0], v_br_ctx_r),
                      _mm_shuffle_epi8(lps_lut.hi[1], v_br_ctx_r), m_gt3);
  const __m128i lhi56 =
      _mm_blendv_epi8(_mm_shuffle_epi8(lps_lut.hi[2], v_br_ctx_r),
                      _mm_shuffle_epi8(lps_lut.hi[3], v_br_ctx_r), m_gt5);
  const __m128i lhi = _mm_blendv_epi8(lhi34, lhi56, m_gt4);
  const __m128i lsum_lo = _mm_sad_epu8(_mm_and_si128(llo, m_3to6), zero128);
  const __m128i lsum_hi = _mm_sad_epu8(_mm_and_si128(lhi, m_3to6), zero128);
  const __m128i ltot = _mm_add_epi32(lsum_lo, _mm_slli_epi32(lsum_hi, 8));
  int cost = _mm_cvtsi128_si32(_mm_add_epi32(ltot, _mm_srli_si128(ltot, 8)));

  uint32_t gt6_mask =
      (uint32_t)_mm_movemask_epi8(_mm_and_si128(m_gt2_in, m_gt6));
  if (gt6_mask) {
    const __m128i v_br_rng =
        _mm_min_epu8(_mm_sub_epi8(v_lvl, _mm_set1_epi8(3)),
                     _mm_set1_epi8((int8_t)COEFF_BASE_RANGE));
    const __m128i v_16_1 = _mm_set1_epi16((1 << 8) | 16);
    DECLARE_ALIGNED(16, uint16_t, br_idx[16]);
    xx_storeu_128(br_idx, _mm_maddubs_epi16(
                              _mm_unpacklo_epi8(v_br_ctx_r, v_br_rng), v_16_1));
    xx_storeu_128(
        br_idx + 8,
        _mm_maddubs_epi16(_mm_unpackhi_epi8(v_br_ctx_r, v_br_rng), v_16_1));
    do {
      const int idx = txb_ctz_u32(gt6_mask);
      const uint16_t b = br_idx[idx];
      cost += lps_ac[b >> 4][b & 15];
      gt6_mask &= gt6_mask - 1;
    } while (gt6_mask);
    uint32_t gt14_mask = (uint32_t)_mm_movemask_epi8(
        _mm_and_si128(m_gt2_in, _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(14))));
    while (gt14_mask) {
      const int idx = txb_ctz_u32(gt14_mask);
      cost += cost_golomb_ge15_avx2(abs(qcoeff[idx]));
      gt14_mask &= gt14_mask - 1;
    }
  }
  return cost;
}

static AOM_FORCE_INLINE uint32_t accum_cost_chunk_32_avx2(
    const __m256i *const v_lvl_ptr, const __m256i *const v_ctx_ptr,
    const int16_t *const iscan_ptr, const __m256i *const v_limit_ptr,
    const CostLut16 *const lut, __m256i *const v_sum_lo,
    __m256i *const v_sum_hi, __m256i *const m_gt2_in_out) {
  const __m256i v_lvl = *v_lvl_ptr;
  const __m256i v_ctx = *v_ctx_ptr;
  const __m256i v_limit = *v_limit_ptr;
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_iscan_lo = yy_loadu_256(iscan_ptr);
  const __m256i v_iscan_hi = yy_loadu_256(iscan_ptr + 16);
  const __m256i gt_lo =
      _mm256_and_si256(_mm256_cmpgt_epi16(v_limit, v_iscan_lo),
                       _mm256_cmpgt_epi16(v_iscan_lo, v_zero));
  const __m256i gt_hi = _mm256_cmpgt_epi16(v_limit, v_iscan_hi);
  const __m256i m_range =
      _mm256_permute4x64_epi64(_mm256_packs_epi16(gt_lo, gt_hi), 0xd8);

  const __m256i m_nz = _mm256_cmpgt_epi8(v_lvl, v_zero);
  const __m256i m_gt1 = _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(1));
  const __m256i m_gt2 = _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(2));

  const __m256i t0_lo = _mm256_broadcastsi128_si256(lut->lo[0]);
  const __m256i t1_lo = _mm256_broadcastsi128_si256(lut->lo[1]);
  const __m256i t2_lo = _mm256_broadcastsi128_si256(lut->lo[2]);
  const __m256i t3_lo = _mm256_broadcastsi128_si256(lut->lo[3]);
  const __m256i blo01 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(t0_lo, v_ctx),
                         _mm256_shuffle_epi8(t1_lo, v_ctx), m_nz);
  const __m256i blo23 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(t2_lo, v_ctx),
                         _mm256_shuffle_epi8(t3_lo, v_ctx), m_gt2);
  const __m256i blo = _mm256_blendv_epi8(blo01, blo23, m_gt1);

  const __m256i t0_hi = _mm256_broadcastsi128_si256(lut->hi[0]);
  const __m256i t1_hi = _mm256_broadcastsi128_si256(lut->hi[1]);
  const __m256i t2_hi = _mm256_broadcastsi128_si256(lut->hi[2]);
  const __m256i t3_hi = _mm256_broadcastsi128_si256(lut->hi[3]);
  const __m256i bhi01 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(t0_hi, v_ctx),
                         _mm256_shuffle_epi8(t1_hi, v_ctx), m_nz);
  const __m256i bhi23 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(t2_hi, v_ctx),
                         _mm256_shuffle_epi8(t3_hi, v_ctx), m_gt2);
  const __m256i bhi = _mm256_blendv_epi8(bhi01, bhi23, m_gt1);

  *v_sum_lo = _mm256_add_epi64(
      *v_sum_lo, _mm256_sad_epu8(_mm256_and_si256(blo, m_range), v_zero));
  *v_sum_hi = _mm256_add_epi64(
      *v_sum_hi, _mm256_sad_epu8(_mm256_and_si256(bhi, m_range), v_zero));

  const __m256i m_gt2_in = _mm256_and_si256(m_range, m_gt2);
  *m_gt2_in_out = m_gt2_in;
  return (uint32_t)_mm256_movemask_epi8(m_gt2_in);
}

int av1_cost_coeffs_txb_2d_avx2(const tran_low_t *const qcoeff,
                                const int16_t *const scan,
                                const int16_t *const iscan, const int eob,
                                const TX_SIZE tx_size, const int dc_sign_ctx,
                                const int base_cost[][8],
                                const int base_eob_cost[][4],
                                const int lps_cost[][16],
                                const int dc_sign_cost[][2]) {
  assert(qcoeff != NULL && scan != NULL && iscan != NULL);
  assert(tx_size < TX_SIZES_ALL);
  assert(dc_sign_ctx >= 0 && dc_sign_ctx < DC_SIGN_CONTEXTS);
  const int real_width = tx_size_wide[tx_size];
  const int real_height = tx_size_high[tx_size];
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  const int bhl = get_txb_bhl(tx_size);
  assert(eob >= 1 && eob <= width * height);
  assert(scan[0] == 0 && iscan[0] == 0);
  int cost = 0;

  if (eob == 1) {
    const tran_low_t v = qcoeff[0];
    if (v) {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      cost += base_eob_cost[0][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        cost += cost_br_avx2(level, lps_cost[0]);
      }
      const int sign01 = -sign;
      cost += dc_sign_cost[dc_sign_ctx][sign01];
    }
    return cost;
  }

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
        cost += cost_br_avx2(level, lps_cost[br_ctx]);
      }
    }
  }

  // DC coefficient (c == 0, pos == 0, coeff_ctx == 0 for TX_CLASS_2D).
  // Neighbors (0,1), (1,0), (1,1) are in-bounds since width, height >= 4.
  {
    const tran_low_t v = qcoeff[0];
    if (!v) {
      cost += base_cost[0][0];
    } else {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      cost += base_cost[0][AOMMIN(level, 3)];
      const int sign01 = -sign;
      cost += dc_sign_cost[dc_sign_ctx][sign01];
      if (UNLIKELY(level > NUM_BASE_LEVELS)) {
        const int mag = AOMMIN(abs(qcoeff[1]), INT8_MAX) +
                        AOMMIN(abs(qcoeff[height]), INT8_MAX) +
                        AOMMIN(abs(qcoeff[height + 1]), INT8_MAX);
        const int br_ctx = AOMMIN((mag + 1) >> 1, 6);
        cost += cost_br_avx2(level, lps_cost[br_ctx]);
      }
    }
  }

  if (eob == 2) return cost;

  // Fast path for eob == 3 or 4 (only 1 or 2 AC coeffs at (1,0) and (0,1)).
  // All 5 neighbors of (1,0) and (0,1) satisfy row + 2 <= 3 < height and
  // col + 2 <= 3 < width across all 19 TX_SIZEs, and row < 2 && col < 2 holds.
  if (eob <= 4) {
    assert((scan[1] == 1 && scan[2] == height) ||
           (scan[1] == height && scan[2] == 1));
    const int8_t *const nz_map_ctx_offset = av1_nz_map_ctx_offset[tx_size];
    for (int c = eob - 2; c >= 1; --c) {
      const int pos = scan[c];
      assert(pos == 1 || pos == height);
      const int n0 = abs(qcoeff[pos + 1]);
      const int n1 = abs(qcoeff[pos + height]);
      const int n2 = abs(qcoeff[pos + height + 1]);
      const int n3 = abs(qcoeff[pos + 2]);
      const int n4 = abs(qcoeff[pos + 2 * height]);
      const int mag = AOMMIN(n0, 3) + AOMMIN(n1, 3) + AOMMIN(n2, 3) +
                      AOMMIN(n3, 3) + AOMMIN(n4, 3);
      const int coeff_ctx = AOMMIN((mag + 1) >> 1, 4) + nz_map_ctx_offset[pos];
      const int level = abs(qcoeff[pos]);
      cost += base_cost[coeff_ctx][4 + AOMMIN(level, 3)];
      if (UNLIKELY(level > NUM_BASE_LEVELS)) {
        const int br_mag =
            AOMMIN(n0, INT8_MAX) + AOMMIN(n1, INT8_MAX) + AOMMIN(n2, INT8_MAX);
        const int br_ctx = AOMMIN((br_mag + 1) >> 1, 6) + 7;
        cost += cost_br_avx2(level, lps_cost[br_ctx]);
      }
    }
    return cost;
  }

  int ctx_group0_offset, ctx_group1_offset;
  if (real_width == real_height) {
    ctx_group0_offset = 1;
    ctx_group1_offset = 6;
  } else if (real_width < real_height) {
    ctx_group0_offset = 6;
    ctx_group1_offset = 11;
  } else {
    ctx_group0_offset = 6;
    ctx_group1_offset = 16;
  }

  CostLut16 lut;
  load_15_base_costs_128(base_cost, ctx_group0_offset, ctx_group1_offset, &lut);

  const int last_ac_scan_idx = eob - 2;
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_limit = _mm256_set1_epi16((int16_t)(last_ac_scan_idx + 1));

  if (height == 4 && width == 4) {
    const __m128i zero128 = _mm256_castsi256_si128(v_zero);
    const __m128i v_lvl = load_16_levels_128_avx2(qcoeff);
    const __m128i v3 = _mm_min_epu8(v_lvl, _mm_set1_epi8(3));
    const __m128i n_r1 = _mm_srli_epi32(v3, 8);
    const __m128i n_r2 = _mm_srli_epi32(v3, 16);
    const __m128i n_c1 = _mm_srli_si128(v3, 4);
    const __m128i n_c2 = _mm_srli_si128(v3, 8);
    const __m128i n_c1r1 = _mm_srli_si128(n_r1, 4);
    __m128i cnt = _mm_add_epi8(n_r1, n_r2);
    cnt = _mm_add_epi8(cnt, n_c1);
    cnt = _mm_add_epi8(cnt, n_c2);
    cnt = _mm_add_epi8(cnt, n_c1r1);
    cnt = _mm_min_epu8(_mm_avg_epu8(cnt, zero128), _mm_set1_epi8(4));
    // Remapped av1_nz_map_ctx_offset[TX_4X4] (offsets 0/5/10 into CostLut16).
    const __m128i pos_to_offset =
        _mm_setr_epi8(0, 0, 5, 5, 0, 5, 5, 10, 5, 5, 10, 10, 5, 10, 10, 10);
    const __m128i v_ctx = _mm_add_epi8(cnt, pos_to_offset);

    const __m256i v_iscan = yy_loadu_256(iscan);
    const __m256i gt = _mm256_and_si256(_mm256_cmpgt_epi16(v_limit, v_iscan),
                                        _mm256_cmpgt_epi16(v_iscan, v_zero));
    const __m128i m_range = _mm_packs_epi16(_mm256_castsi256_si128(gt),
                                            _mm256_extracti128_si256(gt, 1));
    const __m128i m_nz = _mm_cmpgt_epi8(v_lvl, zero128);
    const __m128i m_gt1 = _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(1));
    const __m128i m_gt2 = _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(2));

    const __m128i blo01 =
        _mm_blendv_epi8(_mm_shuffle_epi8(lut.lo[0], v_ctx),
                        _mm_shuffle_epi8(lut.lo[1], v_ctx), m_nz);
    const __m128i blo23 =
        _mm_blendv_epi8(_mm_shuffle_epi8(lut.lo[2], v_ctx),
                        _mm_shuffle_epi8(lut.lo[3], v_ctx), m_gt2);
    const __m128i blo = _mm_blendv_epi8(blo01, blo23, m_gt1);

    const __m128i bhi01 =
        _mm_blendv_epi8(_mm_shuffle_epi8(lut.hi[0], v_ctx),
                        _mm_shuffle_epi8(lut.hi[1], v_ctx), m_nz);
    const __m128i bhi23 =
        _mm_blendv_epi8(_mm_shuffle_epi8(lut.hi[2], v_ctx),
                        _mm_shuffle_epi8(lut.hi[3], v_ctx), m_gt2);
    const __m128i bhi = _mm_blendv_epi8(bhi01, bhi23, m_gt1);

    const __m128i sum_lo = _mm_sad_epu8(_mm_and_si128(blo, m_range), zero128);
    const __m128i sum_hi = _mm_sad_epu8(_mm_and_si128(bhi, m_range), zero128);
    const __m128i total = _mm_add_epi32(sum_lo, _mm_slli_epi32(sum_hi, 8));
    cost += _mm_cvtsi128_si32(_mm_add_epi32(total, _mm_srli_si128(total, 8)));

    const __m128i m_gt2_in = _mm_and_si128(m_range, m_gt2);
    const uint32_t gt2_mask = (uint32_t)_mm_movemask_epi8(m_gt2_in);
    if (gt2_mask) {
      cost += accum_br_16_avx2(v_lvl, m_gt2_in, gt2_mask, qcoeff, lps_cost + 7);
    }
    return cost;
  }

  // All 2D default scans are monotonic in (row + col), so every AC coeff with
  // scan index <= last_ac_scan_idx has col <= row + col <= d_max.
  const int last_pos = scan[last_ac_scan_idx];
  assert(last_pos >= 0 && last_pos < width * height);
  const int d_max = (last_pos & (height - 1)) + (last_pos >> bhl);

  __m256i v_sum_lo = v_zero;
  __m256i v_sum_hi = v_zero;
  const __m256i v_c3 = _mm256_set1_epi8(3);
  const __m256i br_off_large = _mm256_set1_epi8(7);
  const int (*const lps_ac)[16] = lps_cost + 7;
  CostLut16 lps_lut;
  bool lps_lut_ready = false;
  const tran_low_t *qcoeff_ptr = qcoeff;
  const int16_t *iscan_ptr = iscan;

  // Per-chunk remapped av1_nz_map_ctx_offset (0/5/10 -> groups 0..2) and BR
  // context base offset (0 for row < 2 && col < 2 else 7, shifted by -7 for
  // lps_ac = lps_cost + 7).
  if (height == 4) {
    assert(width >= 8 && width % 8 == 0);
    const int num_cols = AOMMIN((d_max + 8) & ~7, width);
    const __m256i pos_to_offset_large = _mm256_set1_epi8(10);
    __m256i pos_to_offset = _mm256_setr_epi8(
        0, 5, 5, 5, 5, 5, 5, 5, 0, 0, 10, 10, 0, 10, 10, 10, 10, 10, 10, 10, 10,
        10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
    __m256i br_off =
        _mm256_setr_epi8(7, 0, 7, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                         7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7);
    __m256i v_cur = load_32_levels_avx2(qcoeff_ptr);
    __m256i v3_cur = _mm256_min_epu8(v_cur, v_c3);
    int col_idx = 0;
    do {
      __m256i v_nxt;
      if (col_idx + 8 < num_cols) {
        v_nxt = load_32_levels_avx2(qcoeff_ptr + 32);
      } else if (col_idx + 8 < width) {
        v_nxt = _mm256_inserti128_si256(
            v_zero, load_8_levels_128_avx2(qcoeff_ptr + 32), 0);
      } else {
        v_nxt = v_zero;
      }
      const __m256i v3_nxt = _mm256_min_epu8(v_nxt, v_c3);
      const __m256i hi = _mm256_permute2x128_si256(v3_cur, v3_nxt, 0x21);
      const __m256i n_r1 = _mm256_srli_epi32(v3_cur, 8);
      const __m256i n_r2 = _mm256_srli_epi32(v3_cur, 16);
      const __m256i n_c1 = _mm256_alignr_epi8(hi, v3_cur, 4);
      const __m256i n_c2 = _mm256_alignr_epi8(hi, v3_cur, 8);
      const __m256i n_c1r1 = _mm256_srli_epi32(n_c1, 8);
      const __m256i n_nb[5] = { n_r1, n_r2, n_c1, n_c2, n_c1r1 };
      const __m256i v_ctx = compute_ctx_2d_avx2(n_nb, &pos_to_offset);
      __m256i m_gt2_in;
      const uint32_t gt2_mask =
          accum_cost_chunk_32_avx2(&v_cur, &v_ctx, iscan_ptr, &v_limit, &lut,
                                   &v_sum_lo, &v_sum_hi, &m_gt2_in);
      if (gt2_mask) {
        const __m256i u_hi = _mm256_permute2x128_si256(v_cur, v_nxt, 0x21);
        const __m256i u_r1 = _mm256_srli_epi32(v_cur, 8);
        const __m256i u_c1 = _mm256_alignr_epi8(u_hi, v_cur, 4);
        const __m256i u_c1r1 = _mm256_srli_epi32(u_c1, 8);
        const Br32Avx2Args br_args = {
          .v_lvl = v_cur,
          .m_gt2_in = m_gt2_in,
          .u_r1 = u_r1,
          .u_c1 = u_c1,
          .u_c1r1 = u_c1r1,
          .br_off_r = br_off,
        };
        cost +=
            accum_br_32_avx2(gt2_mask, &br_args, qcoeff_ptr, lps_ac, &lps_lut,
                             &lps_lut_ready, &v_sum_lo, &v_sum_hi);
      }
      v_cur = v_nxt;
      v3_cur = v3_nxt;
      pos_to_offset = pos_to_offset_large;
      br_off = br_off_large;
      qcoeff_ptr += 32;
      iscan_ptr += 32;
      col_idx += 8;
    } while (col_idx < num_cols);
  } else if (height == 8) {
    assert(width >= 4 && width % 4 == 0);
    const int num_cols = AOMMIN((d_max + 4) & ~3, width);
    const __m256i pos_to_offset_large = _mm256_set1_epi8(10);
    __m256i pos_to_offset;
    if (width == 8) {
      pos_to_offset = _mm256_setr_epi8(0, 0, 5, 5, 10, 10, 10, 10, 0, 5, 5, 10,
                                       10, 10, 10, 10, 5, 5, 10, 10, 10, 10, 10,
                                       10, 5, 10, 10, 10, 10, 10, 10, 10);
    } else if (width < 8) {
      pos_to_offset = _mm256_setr_epi8(0, 5, 0, 0, 10, 10, 10, 10, 5, 5, 0, 10,
                                       10, 10, 10, 10, 5, 5, 10, 10, 10, 10, 10,
                                       10, 5, 5, 10, 10, 10, 10, 10, 10);
    } else {
      pos_to_offset = _mm256_setr_epi8(0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
                                       5, 5, 0, 0, 10, 10, 10, 10, 10, 10, 0,
                                       10, 10, 10, 10, 10, 10, 10);
    }
    __m256i br_off =
        _mm256_setr_epi8(7, 0, 7, 7, 7, 7, 7, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7,
                         7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7);
    __m256i v_cur = load_32_levels_avx2(qcoeff_ptr);
    __m256i v3_cur = _mm256_min_epu8(v_cur, v_c3);
    int col_idx = 0;
    do {
      __m256i v_nxt;
      if (col_idx + 4 < num_cols) {
        v_nxt = load_32_levels_avx2(qcoeff_ptr + 32);
      } else if (col_idx + 4 < width) {
        v_nxt = _mm256_inserti128_si256(
            v_zero, load_16_levels_128_avx2(qcoeff_ptr + 32), 0);
      } else {
        v_nxt = v_zero;
      }
      const __m256i v3_nxt = _mm256_min_epu8(v_nxt, v_c3);
      const __m256i n_c2 = _mm256_permute2x128_si256(v3_cur, v3_nxt, 0x21);
      const __m256i n_c1 = _mm256_alignr_epi8(n_c2, v3_cur, 8);
      const __m256i n_r1 = _mm256_srli_epi64(v3_cur, 8);
      const __m256i n_r2 = _mm256_srli_epi64(v3_cur, 16);
      const __m256i n_c1r1 = _mm256_srli_epi64(n_c1, 8);
      const __m256i n_nb[5] = { n_r1, n_r2, n_c1, n_c2, n_c1r1 };
      const __m256i v_ctx = compute_ctx_2d_avx2(n_nb, &pos_to_offset);
      __m256i m_gt2_in;
      const uint32_t gt2_mask =
          accum_cost_chunk_32_avx2(&v_cur, &v_ctx, iscan_ptr, &v_limit, &lut,
                                   &v_sum_lo, &v_sum_hi, &m_gt2_in);
      if (gt2_mask) {
        const __m256i u_c2 = _mm256_permute2x128_si256(v_cur, v_nxt, 0x21);
        const __m256i u_c1 = _mm256_alignr_epi8(u_c2, v_cur, 8);
        const __m256i u_r1 = _mm256_srli_epi64(v_cur, 8);
        const __m256i u_c1r1 = _mm256_srli_epi64(u_c1, 8);
        const Br32Avx2Args br_args = {
          .v_lvl = v_cur,
          .m_gt2_in = m_gt2_in,
          .u_r1 = u_r1,
          .u_c1 = u_c1,
          .u_c1r1 = u_c1r1,
          .br_off_r = br_off,
        };
        cost +=
            accum_br_32_avx2(gt2_mask, &br_args, qcoeff_ptr, lps_ac, &lps_lut,
                             &lps_lut_ready, &v_sum_lo, &v_sum_hi);
      }
      v_cur = v_nxt;
      v3_cur = v3_nxt;
      pos_to_offset = pos_to_offset_large;
      br_off = br_off_large;
      qcoeff_ptr += 32;
      iscan_ptr += 32;
      col_idx += 4;
    } while (col_idx < num_cols);
  } else if (height == 16) {
    assert(width >= 4 && width % 2 == 0);
    const int num_cols = AOMMIN((d_max + 2) & ~1, width);
    __m256i pos_to_offset[3];
    pos_to_offset[2] = _mm256_set1_epi8(10);
    if (real_width == real_height) {
      pos_to_offset[0] = _mm256_setr_epi8(
          0, 0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 0, 5, 5,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
      pos_to_offset[1] = _mm256_setr_epi8(
          5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 5, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
    } else if (real_width < real_height) {
      pos_to_offset[0] = _mm256_setr_epi8(
          0, 5, 0, 0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 5, 5, 0,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
      pos_to_offset[1] = pos_to_offset[2] = _mm256_setr_epi8(
          5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 5, 5,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
    } else {
      pos_to_offset[0] = _mm256_set1_epi8(5);
      pos_to_offset[1] = _mm256_setr_epi8(
          0, 0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 0, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
    }
    __m256i br_off =
        _mm256_setr_epi8(7, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 0, 0,
                         7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7);
    __m256i v_cur = load_32_levels_avx2(qcoeff_ptr);
    __m256i v3_cur = _mm256_min_epu8(v_cur, v_c3);
    int col_idx = 0;
    do {
      const __m256i v_nxt =
          (col_idx + 2 < width) ? load_32_levels_avx2(qcoeff_ptr + 32) : v_zero;
      const __m256i v3_nxt = _mm256_min_epu8(v_nxt, v_c3);
      const __m256i n_c1 = _mm256_permute2x128_si256(v3_cur, v3_nxt, 0x21);
      const __m256i n_r1 = _mm256_srli_si256(v3_cur, 1);
      const __m256i n_r2 = _mm256_srli_si256(v3_cur, 2);
      const __m256i n_c1r1 = _mm256_srli_si256(n_c1, 1);
      const __m256i n_nb[5] = { n_r1, n_r2, n_c1, v3_nxt, n_c1r1 };
      const __m256i v_ctx = compute_ctx_2d_avx2(n_nb, &pos_to_offset[0]);
      __m256i m_gt2_in;
      const uint32_t gt2_mask =
          accum_cost_chunk_32_avx2(&v_cur, &v_ctx, iscan_ptr, &v_limit, &lut,
                                   &v_sum_lo, &v_sum_hi, &m_gt2_in);
      if (gt2_mask) {
        const __m256i u_c1 = _mm256_permute2x128_si256(v_cur, v_nxt, 0x21);
        const __m256i u_r1 = _mm256_srli_si256(v_cur, 1);
        const __m256i u_c1r1 = _mm256_srli_si256(u_c1, 1);
        const Br32Avx2Args br_args = {
          .v_lvl = v_cur,
          .m_gt2_in = m_gt2_in,
          .u_r1 = u_r1,
          .u_c1 = u_c1,
          .u_c1r1 = u_c1r1,
          .br_off_r = br_off,
        };
        cost +=
            accum_br_32_avx2(gt2_mask, &br_args, qcoeff_ptr, lps_ac, &lps_lut,
                             &lps_lut_ready, &v_sum_lo, &v_sum_hi);
      }
      v_cur = v_nxt;
      v3_cur = v3_nxt;
      pos_to_offset[0] = pos_to_offset[1];
      pos_to_offset[1] = pos_to_offset[2];
      br_off = br_off_large;
      qcoeff_ptr += 32;
      iscan_ptr += 32;
      col_idx += 2;
    } while (col_idx < num_cols);
  } else {
    assert(height == 32 && width >= 2);
    const int num_cols = AOMMIN(d_max + 1, width);
    __m256i pos_to_offset[5];
    pos_to_offset[4] = _mm256_set1_epi8(10);
    if (real_width == real_height) {
      pos_to_offset[0] = _mm256_setr_epi8(
          0, 0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
      pos_to_offset[1] = _mm256_setr_epi8(
          0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
      pos_to_offset[2] = _mm256_setr_epi8(
          5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
      pos_to_offset[3] = _mm256_setr_epi8(
          5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
    } else if (real_width < real_height) {
      pos_to_offset[0] = _mm256_setr_epi8(
          0, 5, 0, 0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
      pos_to_offset[1] = _mm256_setr_epi8(
          5, 5, 0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
      pos_to_offset[2] = pos_to_offset[3] = pos_to_offset[4] = _mm256_setr_epi8(
          5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
    } else {
      pos_to_offset[0] = pos_to_offset[1] = _mm256_set1_epi8(5);
      pos_to_offset[2] = _mm256_setr_epi8(
          0, 0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
      pos_to_offset[3] = _mm256_setr_epi8(
          0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10);
    }
    __m256i br_off0 =
        _mm256_setr_epi8(7, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                         7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7);
    __m256i br_off1 =
        _mm256_setr_epi8(0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                         7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7);
    __m256i v_col0 = load_32_levels_avx2(qcoeff_ptr);
    __m256i v_col1 = load_32_levels_avx2(qcoeff_ptr + 32);
    __m256i v3_col0 = _mm256_min_epu8(v_col0, v_c3);
    __m256i v3_col1 = _mm256_min_epu8(v_col1, v_c3);
    __m256i v3_col0_hi0 = _mm256_permute2x128_si256(v3_col0, v_zero, 0x21);
    __m256i v3_col0_r1 = _mm256_alignr_epi8(v3_col0_hi0, v3_col0, 1);
    int col_idx = 0;
    do {
      const __m256i v_col2 =
          (col_idx + 2 < width) ? load_32_levels_avx2(qcoeff_ptr + 64) : v_zero;
      const __m256i v3_col2 = _mm256_min_epu8(v_col2, v_c3);
      const __m256i v3_col1_hi0 =
          _mm256_permute2x128_si256(v3_col1, v_zero, 0x21);
      const __m256i v3_col1_r1 = _mm256_alignr_epi8(v3_col1_hi0, v3_col1, 1);
      const __m256i n_r2 = _mm256_alignr_epi8(v3_col0_hi0, v3_col0, 2);
      const __m256i n_nb[5] = { v3_col0_r1, n_r2, v3_col1, v3_col2,
                                v3_col1_r1 };
      const __m256i v_ctx = compute_ctx_2d_avx2(n_nb, &pos_to_offset[0]);
      __m256i m_gt2_in;
      const uint32_t gt2_mask =
          accum_cost_chunk_32_avx2(&v_col0, &v_ctx, iscan_ptr, &v_limit, &lut,
                                   &v_sum_lo, &v_sum_hi, &m_gt2_in);
      if (gt2_mask) {
        const __m256i u_col0_hi0 =
            _mm256_permute2x128_si256(v_col0, v_zero, 0x21);
        const __m256i u_r1 = _mm256_alignr_epi8(u_col0_hi0, v_col0, 1);
        const __m256i u_col1_hi0 =
            _mm256_permute2x128_si256(v_col1, v_zero, 0x21);
        const __m256i u_c1r1 = _mm256_alignr_epi8(u_col1_hi0, v_col1, 1);
        const Br32Avx2Args br_args = {
          .v_lvl = v_col0,
          .m_gt2_in = m_gt2_in,
          .u_r1 = u_r1,
          .u_c1 = v_col1,
          .u_c1r1 = u_c1r1,
          .br_off_r = br_off0,
        };
        cost +=
            accum_br_32_avx2(gt2_mask, &br_args, qcoeff_ptr, lps_ac, &lps_lut,
                             &lps_lut_ready, &v_sum_lo, &v_sum_hi);
      }
      v_col0 = v_col1;
      v_col1 = v_col2;
      v3_col0 = v3_col1;
      v3_col1 = v3_col2;
      v3_col0_hi0 = v3_col1_hi0;
      v3_col0_r1 = v3_col1_r1;
      pos_to_offset[0] = pos_to_offset[1];
      pos_to_offset[1] = pos_to_offset[2];
      pos_to_offset[2] = pos_to_offset[3];
      pos_to_offset[3] = pos_to_offset[4];
      br_off0 = br_off1;
      br_off1 = br_off_large;
      qcoeff_ptr += 32;
      iscan_ptr += 32;
      col_idx += 1;
    } while (col_idx < num_cols);
  }

  return cost + hsum_sad_avx2(v_sum_lo, v_sum_hi);
}

static AOM_FORCE_INLINE __m256i
compute_m_range_32_avx2(const int16_t *const iscan_ptr, const __m256i v_limit,
                        const __m256i v_zero) {
  const __m256i v_iscan_lo = yy_loadu_256(iscan_ptr);
  const __m256i v_iscan_hi = yy_loadu_256(iscan_ptr + 16);
  const __m256i gt_lo =
      _mm256_and_si256(_mm256_cmpgt_epi16(v_limit, v_iscan_lo),
                       _mm256_cmpgt_epi16(v_iscan_lo, v_zero));
  const __m256i gt_hi = _mm256_cmpgt_epi16(v_limit, v_iscan_hi);
  return _mm256_permute4x64_epi64(_mm256_packs_epi16(gt_lo, gt_hi), 0xd8);
}

static AOM_FORCE_INLINE uint32_t accum_cost_chunk_32_range_avx2(
    const __m256i *const v_lvl_ptr, const __m256i *const v_ctx_ptr,
    const __m256i *const m_range_ptr, const CostLut16 *const lut,
    __m256i *const v_sum_lo, __m256i *const v_sum_hi) {
  const __m256i v_lvl = *v_lvl_ptr;
  const __m256i v_ctx = *v_ctx_ptr;
  const __m256i m_range = *m_range_ptr;
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i m_nz = _mm256_cmpgt_epi8(v_lvl, v_zero);
  const __m256i m_gt1 = _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(1));
  const __m256i m_gt2 = _mm256_cmpgt_epi8(v_lvl, _mm256_set1_epi8(2));

  const __m256i t0_lo = _mm256_broadcastsi128_si256(lut->lo[0]);
  const __m256i t1_lo = _mm256_broadcastsi128_si256(lut->lo[1]);
  const __m256i t2_lo = _mm256_broadcastsi128_si256(lut->lo[2]);
  const __m256i t3_lo = _mm256_broadcastsi128_si256(lut->lo[3]);
  const __m256i blo01 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(t0_lo, v_ctx),
                         _mm256_shuffle_epi8(t1_lo, v_ctx), m_nz);
  const __m256i blo23 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(t2_lo, v_ctx),
                         _mm256_shuffle_epi8(t3_lo, v_ctx), m_gt2);
  const __m256i blo = _mm256_blendv_epi8(blo01, blo23, m_gt1);

  const __m256i t0_hi = _mm256_broadcastsi128_si256(lut->hi[0]);
  const __m256i t1_hi = _mm256_broadcastsi128_si256(lut->hi[1]);
  const __m256i t2_hi = _mm256_broadcastsi128_si256(lut->hi[2]);
  const __m256i t3_hi = _mm256_broadcastsi128_si256(lut->hi[3]);
  const __m256i bhi01 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(t0_hi, v_ctx),
                         _mm256_shuffle_epi8(t1_hi, v_ctx), m_nz);
  const __m256i bhi23 =
      _mm256_blendv_epi8(_mm256_shuffle_epi8(t2_hi, v_ctx),
                         _mm256_shuffle_epi8(t3_hi, v_ctx), m_gt2);
  const __m256i bhi = _mm256_blendv_epi8(bhi01, bhi23, m_gt1);

  *v_sum_lo = _mm256_add_epi64(
      *v_sum_lo, _mm256_sad_epu8(_mm256_and_si256(blo, m_range), v_zero));
  *v_sum_hi = _mm256_add_epi64(
      *v_sum_hi, _mm256_sad_epu8(_mm256_and_si256(bhi, m_range), v_zero));

  return (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(m_range, m_gt2));
}

static AOM_FORCE_INLINE void accum_zero_only_32_avx2(
    const __m256i *const v_ctx_ptr, const __m256i *const m_range_ptr,
    const CostLut16 *const lut, __m256i *const v_sum_lo,
    __m256i *const v_sum_hi) {
  const __m256i v_ctx = *v_ctx_ptr;
  const __m256i m_range = *m_range_ptr;
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i blo =
      _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut->lo[0]), v_ctx);
  const __m256i bhi =
      _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut->hi[0]), v_ctx);
  *v_sum_lo = _mm256_add_epi64(
      *v_sum_lo, _mm256_sad_epu8(_mm256_and_si256(blo, m_range), v_zero));
  *v_sum_hi = _mm256_add_epi64(
      *v_sum_hi, _mm256_sad_epu8(_mm256_and_si256(bhi, m_range), v_zero));
}

static AOM_FORCE_INLINE uint32_t compute_cand_mask_32_plain_avx2(
    uint32_t active_mask, const tran_low_t *const tcoeff_ptr,
    const tran_low_t *const dqcoeff_ptr) {
  const __m256i gt0 =
      _mm256_cmpgt_epi32(_mm256_abs_epi32(yy_loadu_256(tcoeff_ptr)),
                         _mm256_abs_epi32(yy_loadu_256(dqcoeff_ptr)));
  const __m256i gt1 =
      _mm256_cmpgt_epi32(_mm256_abs_epi32(yy_loadu_256(tcoeff_ptr + 8)),
                         _mm256_abs_epi32(yy_loadu_256(dqcoeff_ptr + 8)));
  const __m256i gt2 =
      _mm256_cmpgt_epi32(_mm256_abs_epi32(yy_loadu_256(tcoeff_ptr + 16)),
                         _mm256_abs_epi32(yy_loadu_256(dqcoeff_ptr + 16)));
  const __m256i gt3 =
      _mm256_cmpgt_epi32(_mm256_abs_epi32(yy_loadu_256(tcoeff_ptr + 24)),
                         _mm256_abs_epi32(yy_loadu_256(dqcoeff_ptr + 24)));
  const __m256i p01 = _mm256_packs_epi32(gt0, gt1);
  const __m256i p23 = _mm256_packs_epi32(gt2, gt3);
  const __m256i m_skip = _mm256_shuffle_epi32(
      _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xd8), 0xd8);
  return active_mask & ~(uint32_t)_mm256_movemask_epi8(m_skip);
}

static AOM_FORCE_INLINE __m128i compute_4x4_ctx_r_sse2(const __m128i v_lvl) {
  const __m128i zero128 = _mm_setzero_si128();
  const __m128i v3 = _mm_min_epu8(v_lvl, _mm_set1_epi8(3));
  const __m128i n_r1 = _mm_srli_epi32(v3, 8);
  const __m128i n_r2 = _mm_srli_epi32(v3, 16);
  const __m128i n_c1 = _mm_srli_si128(v3, 4);
  const __m128i n_c2 = _mm_srli_si128(v3, 8);
  const __m128i n_c1r1 = _mm_srli_si128(n_r1, 4);
  __m128i cnt = _mm_add_epi8(n_r1, n_r2);
  cnt = _mm_add_epi8(cnt, n_c1);
  cnt = _mm_add_epi8(cnt, n_c2);
  cnt = _mm_add_epi8(cnt, n_c1r1);
  cnt = _mm_min_epu8(_mm_avg_epu8(cnt, zero128), _mm_set1_epi8(4));
  const __m128i pos_to_offset =
      _mm_setr_epi8(0, 0, 5, 5, 0, 5, 5, 10, 5, 5, 10, 10, 5, 10, 10, 10);
  return _mm_add_epi8(cnt, pos_to_offset);
}

static AOM_FORCE_INLINE __m256i
compute_4x8_ctx_r_avx2(const __m256i *const v_cur, const __m256i *const v_nxt,
                       const __m256i *const pos_to_offset) {
  const __m256i v_c3 = _mm256_set1_epi8(3);
  const __m256i v3_cur = _mm256_min_epu8(*v_cur, v_c3);
  const __m256i v3_nxt = _mm256_min_epu8(*v_nxt, v_c3);
  const __m256i hi = _mm256_permute2x128_si256(v3_cur, v3_nxt, 0x21);
  const __m256i n_r1 = _mm256_srli_epi32(v3_cur, 8);
  const __m256i n_r2 = _mm256_srli_epi32(v3_cur, 16);
  const __m256i n_c1 = _mm256_alignr_epi8(hi, v3_cur, 4);
  const __m256i n_c2 = _mm256_alignr_epi8(hi, v3_cur, 8);
  const __m256i n_c1r1 = _mm256_srli_epi32(n_c1, 8);
  const __m256i n_nb[5] = { n_r1, n_r2, n_c1, n_c2, n_c1r1 };
  return compute_ctx_2d_avx2(n_nb, pos_to_offset);
}

static AOM_FORCE_INLINE __m256i
compute_8x4_ctx_r_avx2(const __m256i *const v_cur, const __m256i *const v_nxt,
                       const __m256i *const pos_to_offset) {
  const __m256i v_c3 = _mm256_set1_epi8(3);
  const __m256i v3_cur = _mm256_min_epu8(*v_cur, v_c3);
  const __m256i v3_nxt = _mm256_min_epu8(*v_nxt, v_c3);
  const __m256i n_c2 = _mm256_permute2x128_si256(v3_cur, v3_nxt, 0x21);
  const __m256i n_c1 = _mm256_alignr_epi8(n_c2, v3_cur, 8);
  const __m256i n_r1 = _mm256_srli_epi64(v3_cur, 8);
  const __m256i n_r2 = _mm256_srli_epi64(v3_cur, 16);
  const __m256i n_c1r1 = _mm256_srli_epi64(n_c1, 8);
  const __m256i n_nb[5] = { n_r1, n_r2, n_c1, n_c2, n_c1r1 };
  return compute_ctx_2d_avx2(n_nb, pos_to_offset);
}

static AOM_FORCE_INLINE __m256i
compute_16x2_ctx_r_avx2(const __m256i *const v_cur, const __m256i *const v_nxt,
                        const __m256i *const pos_to_offset) {
  const __m256i v_c3 = _mm256_set1_epi8(3);
  const __m256i v3_cur = _mm256_min_epu8(*v_cur, v_c3);
  const __m256i v3_nxt = _mm256_min_epu8(*v_nxt, v_c3);
  const __m256i n_c1 = _mm256_permute2x128_si256(v3_cur, v3_nxt, 0x21);
  const __m256i n_r1 = _mm256_srli_si256(v3_cur, 1);
  const __m256i n_r2 = _mm256_srli_si256(v3_cur, 2);
  const __m256i n_c1r1 = _mm256_srli_si256(n_c1, 1);
  const __m256i n_nb[5] = { n_r1, n_r2, n_c1, v3_nxt, n_c1r1 };
  return compute_ctx_2d_avx2(n_nb, pos_to_offset);
}

static AOM_FORCE_INLINE __m256i compute_32x1_ctx_r_avx2(
    const __m256i *const v_c0, const __m256i *const v_c1,
    const __m256i *const v_c2, const __m256i *const pos_to_offset) {
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_c3 = _mm256_set1_epi8(3);
  const __m256i v3_c0 = _mm256_min_epu8(*v_c0, v_c3);
  const __m256i v3_c1 = _mm256_min_epu8(*v_c1, v_c3);
  const __m256i v3_c2 = _mm256_min_epu8(*v_c2, v_c3);
  const __m256i c0_hi0 = _mm256_permute2x128_si256(v3_c0, v_zero, 0x21);
  const __m256i c1_hi0 = _mm256_permute2x128_si256(v3_c1, v_zero, 0x21);
  const __m256i n_r1 = _mm256_alignr_epi8(c0_hi0, v3_c0, 1);
  const __m256i n_r2 = _mm256_alignr_epi8(c0_hi0, v3_c0, 2);
  const __m256i n_c1r1 = _mm256_alignr_epi8(c1_hi0, v3_c1, 1);
  const __m256i n_nb[5] = { n_r1, n_r2, v3_c1, v3_c2, n_c1r1 };
  return compute_ctx_2d_avx2(n_nb, pos_to_offset);
}

static AOM_FORCE_INLINE __m256i compute_chunk_ctx_r_avx2(
    int mode, const __m256i *const v_c0, const __m256i *const v_c1,
    const __m256i *const v_c2, const __m256i *const v_pos) {
  if (mode == 2) return compute_8x4_ctx_r_avx2(v_c0, v_c1, v_pos);
  if (mode == 3) return compute_16x2_ctx_r_avx2(v_c0, v_c1, v_pos);
  if (mode == 1) return compute_4x8_ctx_r_avx2(v_c0, v_c1, v_pos);
  return compute_32x1_ctx_r_avx2(v_c0, v_c1, v_c2, v_pos);
}

// Intra-chunk 2D predecessor bitmasks indexed by [bhl - 2][idx] for
// height = 4, 8, 16, 32 (bhl = 2..5). Bit p is set iff idx is one of p's
// <= 5 2D neighbors: {idx-1, idx-2, idx-h, idx-h-1, idx-2*h} respecting
// row >= 1,2 and col >= 1,2. For 4x4 (mode 0), indices 0..15 match bhl=2.
static const uint32_t kPredMask2D[4][32] = {
  // height = 4 (4x4 and 4x8)
  { 0x00000000U, 0x00000001U, 0x00000003U, 0x00000006U, 0x00000001U,
    0x00000013U, 0x00000036U, 0x0000006cU, 0x00000011U, 0x00000132U,
    0x00000364U, 0x000006c8U, 0x00000110U, 0x00001320U, 0x00003640U,
    0x00006c80U, 0x00001100U, 0x00013200U, 0x00036400U, 0x0006c800U,
    0x00011000U, 0x00132000U, 0x00364000U, 0x006c8000U, 0x00110000U,
    0x01320000U, 0x03640000U, 0x06c80000U, 0x01100000U, 0x13200000U,
    0x36400000U, 0x6c800000U },
  // height = 8 (8x4)
  { 0x00000000U, 0x00000001U, 0x00000003U, 0x00000006U, 0x0000000cU,
    0x00000018U, 0x00000030U, 0x00000060U, 0x00000001U, 0x00000103U,
    0x00000306U, 0x0000060cU, 0x00000c18U, 0x00001830U, 0x00003060U,
    0x000060c0U, 0x00000101U, 0x00010302U, 0x00030604U, 0x00060c08U,
    0x000c1810U, 0x00183020U, 0x00306040U, 0x0060c080U, 0x00010100U,
    0x01030200U, 0x03060400U, 0x060c0800U, 0x0c181000U, 0x18302000U,
    0x30604000U, 0x60c08000U },
  // height = 16 (16x2)
  { 0x00000000U, 0x00000001U, 0x00000003U, 0x00000006U, 0x0000000cU,
    0x00000018U, 0x00000030U, 0x00000060U, 0x000000c0U, 0x00000180U,
    0x00000300U, 0x00000600U, 0x00000c00U, 0x00001800U, 0x00003000U,
    0x00006000U, 0x00000001U, 0x00010003U, 0x00030006U, 0x0006000cU,
    0x000c0018U, 0x00180030U, 0x00300060U, 0x006000c0U, 0x00c00180U,
    0x01800300U, 0x03000600U, 0x06000c00U, 0x0c001800U, 0x18003000U,
    0x30006000U, 0x6000c000U },
  // height = 32 (32x1)
  { 0x00000000U, 0x00000001U, 0x00000003U, 0x00000006U, 0x0000000cU,
    0x00000018U, 0x00000030U, 0x00000060U, 0x000000c0U, 0x00000180U,
    0x00000300U, 0x00000600U, 0x00000c00U, 0x00001800U, 0x00003000U,
    0x00006000U, 0x0000c000U, 0x00018000U, 0x00030000U, 0x00060000U,
    0x000c0000U, 0x00180000U, 0x00300000U, 0x00600000U, 0x00c00000U,
    0x01800000U, 0x03000000U, 0x06000000U, 0x0c000000U, 0x18000000U,
    0x30000000U, 0x60000000U },
};

static AOM_FORCE_INLINE int recompute_ctx_r_single(const uint8_t *const lvl_p,
                                                   const int8_t *const pos_ptr,
                                                   int idx, int height,
                                                   int row_mask) {
  const int row = idx & row_mask;
  int mag = clip_max3[lvl_p[idx + height]] + clip_max3[lvl_p[idx + 2 * height]];
  if (row < row_mask) {
    mag += clip_max3[lvl_p[idx + 1]] + clip_max3[lvl_p[idx + height + 1]];
    if (row < row_mask - 1) {
      mag += clip_max3[lvl_p[idx + 2]];
    }
  }
  return AOMMIN((mag + 1) >> 1, 4) + pos_ptr[idx];
}

static AOM_FORCE_INLINE int64_t rdcost_scaled_avx2(int64_t rdmult, int rate,
                                                   int64_t dist_rd) {
  return ROUND_POWER_OF_TWO((int64_t)rate * rdmult, AV1_PROB_COST_SHIFT) +
         dist_rd;
}

static AOM_FORCE_INLINE int extract_u8_lane128(const __m128i v, int idx) {
  return _mm_cvtsi128_si32(_mm_shuffle_epi8(v, _mm_cvtsi32_si128(idx))) & 0xFF;
}

// Scalar candidate loop for one 16- or 32-coeff chunk in strictly decreasing
// column-major index order (valid topological order of the 2D neighbor DAG).
// Uses gt1_mask to avoid reading lvl_p[idx] on the hot lvl == 1 path. For 4x4
// (16 coeffs), extracts coeff_ctx directly from v_ctx_4x4 via vpshufb; for
// 32-coeff chunks, reads from 32B-aligned ctx_p to avoid extra XMM register
// pressure and half-selection branches.
// Returns bit 0 = any lvl changed, bit 1 = any lvl <= 3 lowered (ctx dirty).
static AOM_FORCE_INLINE int eval_cand_chunk_2d_inline(
    uint32_t cand_mask, uint32_t gt1_mask, int ch_base, int is_4x4, int height,
    int bhl, int shift, int dqv_ac, int64_t rdmult, const uint8_t *const unmap,
    const int8_t *const pos_ptr, const int *const base_cost,
    const int *const lps_cost, const tran_low_t *const tcoeff_ptr,
    tran_low_t *const qcoeff_ptr, tran_low_t *const dqcoeff_ptr,
    const __m128i v_ctx_4x4, const uint8_t *const ctx_p, uint8_t *const lvl_p) {
  int flags = 0;
  uint32_t dirty_mask = 0;
  const int row_mask = height - 1;
  const int64_t dist_rd_scale = (int64_t)1 << (2 * shift + RDDIV_BITS);
  const uint32_t *const pred_mask = kPredMask2D[(bhl - 2) & 3];

  do {
    const int idx = get_msb(cand_mask);
    const uint32_t bit = 1U << idx;
    cand_mask ^= bit;

    const tran_low_t abs_tqc = abs(tcoeff_ptr[idx]);
    const tran_low_t abs_dqc = abs(dqcoeff_ptr[idx]);
    int coeff_ctx;
    if (dirty_mask & bit) {
      coeff_ctx =
          unmap[recompute_ctx_r_single(lvl_p, pos_ptr, idx, height, row_mask)];
    } else if (is_4x4) {
      coeff_ctx = extract_u8_lane128(v_ctx_4x4, idx);
    } else {
      coeff_ctx = ctx_p[idx];
    }

    if (!(gt1_mask & bit)) {
      const int *const bc = base_cost + coeff_ctx * 8;
      const int rate = bc[1] + av1_cost_literal(1);
      const int rate_low = bc[0];
      const int64_t dist_rd =
          ((int64_t)abs_dqc * (abs_dqc - ((int64_t)abs_tqc * 2))) *
          dist_rd_scale;
      if (rdcost_scaled_avx2(rdmult, rate_low, 0) <
          rdcost_scaled_avx2(rdmult, rate, dist_rd)) {
        qcoeff_ptr[idx] = 0;
        dqcoeff_ptr[idx] = 0;
        lvl_p[idx] = 0;
        flags |= 3;
        dirty_mask |= pred_mask[idx];
      }
    } else {
      const tran_low_t qc = qcoeff_ptr[idx];
      const tran_low_t abs_qc = abs(qc);
      int br_ctx = 0;
      if (abs_qc > NUM_BASE_LEVELS) {
        const int row = idx & row_mask;
        const int col = (ch_base + idx) >> bhl;
        int mag = lvl_p[idx + height];
        if (row < row_mask) {
          mag += lvl_p[idx + 1] + lvl_p[idx + height + 1];
        }
        br_ctx = AOMMIN((mag + 1) >> 1, 6) + (((row | col) < 2) ? 7 : 14);
      }
      int rate_low = 0;
      const int rate = get_two_coeff_cost_simple_br_ctx(
          abs_qc, coeff_ctx, br_ctx, (const int (*)[8])base_cost,
          (const int (*)[16])lps_cost, &rate_low);
      const tran_low_t abs_qc_low = abs_qc - 1;
      const tran_low_t abs_dqc_low = (abs_qc_low * dqv_ac) >> shift;
      const int64_t abs_tqc2 = (int64_t)abs_tqc << 1;
      const int64_t dist_rd =
          ((int64_t)abs_dqc * (abs_dqc - abs_tqc2)) * dist_rd_scale;
      const int64_t dist_low_rd =
          ((int64_t)abs_dqc_low * (abs_dqc_low - abs_tqc2)) * dist_rd_scale;
      if (rdcost_scaled_avx2(rdmult, rate_low, dist_low_rd) <
          rdcost_scaled_avx2(rdmult, rate, dist_rd)) {
        const int sign = (qc < 0) ? 1 : 0;
        qcoeff_ptr[idx] = (-sign ^ abs_qc_low) + sign;
        dqcoeff_ptr[idx] = (-sign ^ abs_dqc_low) + sign;
        lvl_p[idx] = (uint8_t)AOMMIN(abs_qc_low, INT8_MAX);
        flags |= 1;
        if (abs_qc <= 3) {
          flags |= 2;
          dirty_mask |= pred_mask[idx];
        }
      }
    }
  } while (cand_mask);
  return flags;
}

// Out-of-line simple 2D AC loop so per-block LUTs and YMM spill state stay
// off the fast sparse EOB path in optimize_txb_2d_*_avx2.
static AOM_NOINLINE uint64_t optimize_txb_simple_2d_core_avx2(
    int si, int eob, TX_SIZE tx_size, int64_t rdmult, int dqv_ac, int sharpness,
    const int16_t *const scan, const int16_t *const iscan,
    const int *const base_cost, const int *const lps_cost,
    const tran_low_t *const tcoeff, tran_low_t *const qcoeff,
    tran_low_t *const dqcoeff) {
  static const uint8_t kUnmap2D[3][16] = {
    { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 21, 22, 23, 24, 25, 25 },
    { 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 25 },
    { 6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 25 },
  };
  static const int8_t kPos10[32] = { 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
                                     10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
                                     10, 10, 10, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos5[32] = { 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
                                    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
                                    5, 5, 5, 5, 5, 5, 5, 5, 5, 5 };
  static const int8_t kPos4x8W0[32] = { 0,  5,  5,  5,  5,  5,  5,  5,
                                        0,  0,  10, 10, 0,  10, 10, 10,
                                        10, 10, 10, 10, 10, 10, 10, 10,
                                        10, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos8x4Sq0[32] = { 0, 0,  5,  5,  10, 10, 10, 10,
                                         0, 5,  5,  10, 10, 10, 10, 10,
                                         5, 5,  10, 10, 10, 10, 10, 10,
                                         5, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos8x4T0[32] = { 0, 5, 0,  0,  10, 10, 10, 10,
                                        5, 5, 0,  10, 10, 10, 10, 10,
                                        5, 5, 10, 10, 10, 10, 10, 10,
                                        5, 5, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos8x4W0[32] = { 0, 5,  5,  5,  5,  5,  5,  5,
                                        5, 5,  5,  5,  5,  5,  5,  5,
                                        0, 0,  10, 10, 10, 10, 10, 10,
                                        0, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos16x2Sq0[32] = { 0,  0,  5,  5,  10, 10, 10, 10,
                                          10, 10, 10, 10, 10, 10, 10, 10,
                                          0,  5,  5,  10, 10, 10, 10, 10,
                                          10, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos16x2Sq1[32] = { 5,  5,  10, 10, 10, 10, 10, 10,
                                          10, 10, 10, 10, 10, 10, 10, 10,
                                          5,  10, 10, 10, 10, 10, 10, 10,
                                          10, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos16x2T0[32] = { 0,  5,  0,  0,  10, 10, 10, 10,
                                         10, 10, 10, 10, 10, 10, 10, 10,
                                         5,  5,  0,  10, 10, 10, 10, 10,
                                         10, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos16x2T1[32] = { 5,  5,  10, 10, 10, 10, 10, 10,
                                         10, 10, 10, 10, 10, 10, 10, 10,
                                         5,  5,  10, 10, 10, 10, 10, 10,
                                         10, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos16x2W1[32] = { 0,  0,  10, 10, 10, 10, 10, 10,
                                         10, 10, 10, 10, 10, 10, 10, 10,
                                         0,  10, 10, 10, 10, 10, 10, 10,
                                         10, 10, 10, 10, 10, 10, 10, 10 };
  static const int8_t kPos32[3][4][32] = {
    {
        { 0,  0,  5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
        { 0,  5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
        { 5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
        { 5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
    },
    {
        { 0,  5,  0,  0,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
        { 5,  5,  0,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
        { 5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
        { 5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
    },
    {
        { 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
          5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5 },
        { 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
          5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5 },
        { 0,  0,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
        { 0,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
    },
  };
  static const int8_t *const kPosTbl2D[4][3][5] = {
    {
        { kPos4x8W0, kPos10, kPos10, kPos10, kPos10 },
        { kPos4x8W0, kPos10, kPos10, kPos10, kPos10 },
        { kPos4x8W0, kPos10, kPos10, kPos10, kPos10 },
    },
    {
        { kPos8x4Sq0, kPos10, kPos10, kPos10, kPos10 },
        { kPos8x4T0, kPos10, kPos10, kPos10, kPos10 },
        { kPos8x4W0, kPos10, kPos10, kPos10, kPos10 },
    },
    {
        { kPos16x2Sq0, kPos16x2Sq1, kPos10, kPos10, kPos10 },
        { kPos16x2T0, kPos16x2T1, kPos16x2T1, kPos16x2T1, kPos16x2T1 },
        { kPos5, kPos16x2W1, kPos10, kPos10, kPos10 },
    },
    {
        { kPos32[0][0], kPos32[0][1], kPos32[0][2], kPos32[0][3], kPos10 },
        { kPos32[1][0], kPos32[1][1], kPos32[1][2], kPos32[1][3],
          kPos32[1][3] },
        { kPos32[2][0], kPos32[2][1], kPos32[2][2], kPos32[2][3], kPos10 },
    },
  };
  static const int8_t kBrOff0_2D[4][32] = {
    { 7, 0, 7, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
      7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7 },
    { 7, 0, 7, 7, 7, 7, 7, 7, 0, 0, 7, 7, 7, 7, 7, 7,
      7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7 },
    { 7, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
      0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7 },
    { 7, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
      7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7 },
  };
  static const int8_t kBrOff32_1[32] = { 0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                                         7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                                         7, 7, 7, 7, 7, 7, 7, 7, 7, 7 };

  assert(tx_size < TX_SIZES_ALL && si >= 1 && si < eob - 1);
  const TX_SIZE adj_tx = av1_get_adjusted_tx_size(tx_size);
  const int real_width = tx_size_wide[tx_size];
  const int real_height = tx_size_high[tx_size];
  const int width = tx_size_wide[adj_tx];
  const int height = tx_size_high[adj_tx];
  assert(eob <= width * height && scan[0] == 0);
  const int bhl = tx_size_high_log2[adj_tx];
  const int shift = av1_get_tx_scale(tx_size);
  const int lps_stride = 16;

  // Direct-qcoeff scalar fast path for si <= 2 (only scan[1] and scan[2],
  // which are (1,0) and (0,1) across all 19 TX_SIZEs; all 5 neighbors satisfy
  // row + 2 <= 3 < height and col + 2 <= 3 < width, and br_base == 7).
  // Avoids AVX2 LUT packing and vzeroupper on small-si calls.
  if (si <= 2) {
    const int8_t *const nz_map_ctx_offset = av1_nz_map_ctx_offset[tx_size];
    const int64_t dist_scale = 1LL << (2 * shift);
    int local_rate = 0;
    int cul_ac = 0;
    for (int local_si = si; local_si >= 1; --local_si) {
      const int ci = scan[local_si];
      const int n0 = abs(qcoeff[ci + 1]);
      const int n1 = abs(qcoeff[ci + height]);
      const int n2 = abs(qcoeff[ci + height + 1]);
      const int n3 = abs(qcoeff[ci + 2]);
      const int n4 = abs(qcoeff[ci + 2 * height]);
      const int mag = AOMMIN(n0, 3) + AOMMIN(n1, 3) + AOMMIN(n2, 3) +
                      AOMMIN(n3, 3) + AOMMIN(n4, 3);
      const int coeff_ctx = AOMMIN((mag + 1) >> 1, 4) + nz_map_ctx_offset[ci];
      const tran_low_t qc = qcoeff[ci];
      if (qc == 0) {
        local_rate += base_cost[coeff_ctx * 8];
        continue;
      }
      const tran_low_t abs_qc = abs(qc);
      const tran_low_t abs_tqc = abs(tcoeff[ci]);
      const tran_low_t abs_dqc = abs(dqcoeff[ci]);
      if (abs_qc == 1) {
        const int *const bc = base_cost + coeff_ctx * 8;
        const int rate = bc[1] + av1_cost_literal(1);
        if (abs_dqc < abs_tqc || sharpness != 0) {
          local_rate += rate;
          cul_ac += 1;
          continue;
        }
        const int rate_low = bc[0];
        const int64_t dist_diff_0 =
            ((int64_t)abs_dqc * (abs_dqc - ((int64_t)abs_tqc * 2))) *
            dist_scale;
        if (RDCOST(rdmult, rate_low, 0) < RDCOST(rdmult, rate, dist_diff_0)) {
          qcoeff[ci] = 0;
          dqcoeff[ci] = 0;
          local_rate += rate_low;
        } else {
          local_rate += rate;
          cul_ac += 1;
        }
      } else {
        if (abs_dqc < abs_tqc) {
          int rate = base_cost[coeff_ctx * 8 + AOMMIN(abs_qc, 3)] +
                     av1_cost_literal(1);
          if (abs_qc > NUM_BASE_LEVELS) {
            const int br_mag = AOMMIN(n0, INT8_MAX) + AOMMIN(n1, INT8_MAX) +
                               AOMMIN(n2, INT8_MAX);
            const int br_ctx = AOMMIN((br_mag + 1) >> 1, 6) + 7;
            rate += cost_br_avx2(abs_qc, lps_cost + br_ctx * lps_stride);
          }
          local_rate += rate;
          cul_ac += abs_qc;
          continue;
        }
        int br_ctx = 0;
        if (abs_qc > NUM_BASE_LEVELS) {
          const int br_mag = AOMMIN(n0, INT8_MAX) + AOMMIN(n1, INT8_MAX) +
                             AOMMIN(n2, INT8_MAX);
          br_ctx = AOMMIN((br_mag + 1) >> 1, 6) + 7;
        }
        int rate_low = 0;
        const int rate = get_two_coeff_cost_simple_br_ctx(
            abs_qc, coeff_ctx, br_ctx, (const int (*)[8])base_cost,
            (const int (*)[16])lps_cost, &rate_low);
        const tran_low_t abs_qc_low = abs_qc - 1;
        const tran_low_t abs_dqc_low = (abs_qc_low * dqv_ac) >> shift;
        const int64_t abs_tqc2 = (int64_t)abs_tqc << 1;
        const int64_t dist_diff_0 =
            ((int64_t)abs_dqc * (abs_dqc - abs_tqc2)) * dist_scale;
        const int64_t dist_diff_low_0 =
            ((int64_t)abs_dqc_low * (abs_dqc_low - abs_tqc2)) * dist_scale;
        if (RDCOST(rdmult, rate_low, dist_diff_low_0) <
            RDCOST(rdmult, rate, dist_diff_0)) {
          const int sign = (qc < 0) ? 1 : 0;
          qcoeff[ci] = (-sign ^ abs_qc_low) + sign;
          dqcoeff[ci] = (-sign ^ abs_dqc_low) + sign;
          local_rate += rate_low;
          cul_ac += abs_qc_low;
        } else {
          local_rate += rate;
          cul_ac += abs_qc;
        }
      }
    }
    return ((uint64_t)(uint32_t)AOMMIN(cul_ac, COEFF_CONTEXT_MASK) << 32) |
           (uint32_t)local_rate;
  }

  int shape, off_a, off_b;
  if (real_width == real_height) {
    shape = 0;
    off_a = 1;
    off_b = 6;
  } else if (real_width < real_height) {
    shape = 1;
    off_a = 6;
    off_b = 11;
  } else {
    shape = 2;
    off_a = 6;
    off_b = 16;
  }
  const uint8_t *const unmap = kUnmap2D[shape];

  CostLut16 lut;
  load_15_base_costs_128((const int (*)[8])base_cost, off_a, off_b, &lut);

  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_limit = _mm256_set1_epi16((int16_t)(si + 1));

  DECLARE_ALIGNED(32, uint8_t, lvl_buf[96]);
  DECLARE_ALIGNED(32, uint8_t, ctx_p[32]);
  uint8_t *const lvl_p = lvl_buf;

  static const int8_t kPos4x4[16] = { 0, 0, 5,  5,  0, 5,  5,  10,
                                      5, 5, 10, 10, 5, 10, 10, 10 };

  if (height == 4 && width == 4) {
    const __m128i zero128 = _mm256_castsi256_si128(v_zero);
    __m128i v_lvl = load_16_levels_128_avx2(qcoeff);
    const __m256i v_iscan = yy_loadu_256(iscan);
    const __m256i gt = _mm256_and_si256(_mm256_cmpgt_epi16(v_limit, v_iscan),
                                        _mm256_cmpgt_epi16(v_iscan, v_zero));
    const __m128i m_range = _mm_packs_epi16(_mm256_castsi256_si128(gt),
                                            _mm256_extracti128_si256(gt, 1));
    __m128i v_ctx = compute_4x4_ctx_r_sse2(v_lvl);
    const uint32_t nz_mask = (uint32_t)_mm_movemask_epi8(
        _mm_and_si128(m_range, _mm_cmpgt_epi8(v_lvl, zero128)));
    if (!nz_mask) {
      const __m128i blo = _mm_shuffle_epi8(lut.lo[0], v_ctx);
      const __m128i bhi = _mm_shuffle_epi8(lut.hi[0], v_ctx);
      const __m128i sum_lo = _mm_sad_epu8(_mm_and_si128(blo, m_range), zero128);
      const __m128i sum_hi = _mm_sad_epu8(_mm_and_si128(bhi, m_range), zero128);
      const __m128i total = _mm_add_epi32(sum_lo, _mm_slli_epi32(sum_hi, 8));
      return (uint64_t)(uint32_t)_mm_cvtsi128_si32(
          _mm_add_epi32(total, _mm_srli_si128(total, 8)));
    }
    const uint32_t gt1_mask =
        (uint32_t)_mm_movemask_epi8(_mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(1)));
    const uint32_t active_mask = sharpness ? (nz_mask & gt1_mask) : nz_mask;
    uint32_t cand_mask = 0;
    if (active_mask) {
      const __m256i gt0 =
          _mm256_cmpgt_epi32(_mm256_abs_epi32(yy_loadu_256(tcoeff)),
                             _mm256_abs_epi32(yy_loadu_256(dqcoeff)));
      const __m256i gt1 =
          _mm256_cmpgt_epi32(_mm256_abs_epi32(yy_loadu_256(tcoeff + 8)),
                             _mm256_abs_epi32(yy_loadu_256(dqcoeff + 8)));
      const __m256i p01 = _mm256_packs_epi32(gt0, gt1);
      const __m128i m_skip =
          _mm_shuffle_epi32(_mm_packs_epi16(_mm256_castsi256_si128(p01),
                                            _mm256_extracti128_si256(p01, 1)),
                            0xd8);
      cand_mask = active_mask & ~(uint32_t)_mm_movemask_epi8(m_skip);
    }
    if (cand_mask) {
      xx_storeu_128(lvl_p, v_lvl);
      xx_storeu_128(lvl_p + 16, zero128);
      const __m128i v_ctx_u = _mm_shuffle_epi8(xx_loadu_128(unmap), v_ctx);
      const int fl = eval_cand_chunk_2d_inline(
          cand_mask, gt1_mask, 0, 1, 4, 2, 0, dqv_ac, rdmult, unmap, kPos4x4,
          base_cost, lps_cost, tcoeff, qcoeff, dqcoeff, v_ctx_u, NULL, lvl_p);
      if (fl & 1) {
        v_lvl = xx_loadu_128(lvl_p);
        if (fl & 2) v_ctx = compute_4x4_ctx_r_sse2(v_lvl);
      }
    }

    const __m128i m_nz = _mm_cmpgt_epi8(v_lvl, zero128);
    const __m128i m_gt1 = _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(1));
    const __m128i m_gt2 = _mm_cmpgt_epi8(v_lvl, _mm_set1_epi8(2));
    const __m128i blo01 =
        _mm_blendv_epi8(_mm_shuffle_epi8(lut.lo[0], v_ctx),
                        _mm_shuffle_epi8(lut.lo[1], v_ctx), m_nz);
    const __m128i blo23 =
        _mm_blendv_epi8(_mm_shuffle_epi8(lut.lo[2], v_ctx),
                        _mm_shuffle_epi8(lut.lo[3], v_ctx), m_gt2);
    const __m128i blo = _mm_blendv_epi8(blo01, blo23, m_gt1);
    const __m128i bhi01 =
        _mm_blendv_epi8(_mm_shuffle_epi8(lut.hi[0], v_ctx),
                        _mm_shuffle_epi8(lut.hi[1], v_ctx), m_nz);
    const __m128i bhi23 =
        _mm_blendv_epi8(_mm_shuffle_epi8(lut.hi[2], v_ctx),
                        _mm_shuffle_epi8(lut.hi[3], v_ctx), m_gt2);
    const __m128i bhi = _mm_blendv_epi8(bhi01, bhi23, m_gt1);
    const __m128i sum_lo = _mm_sad_epu8(_mm_and_si128(blo, m_range), zero128);
    const __m128i sum_hi = _mm_sad_epu8(_mm_and_si128(bhi, m_range), zero128);
    const __m128i v_cul = _mm_sad_epu8(_mm_and_si128(v_lvl, m_range), zero128);
    const uint32_t cul_ac = (uint32_t)_mm_cvtsi128_si32(
        _mm_add_epi32(v_cul, _mm_srli_si128(v_cul, 8)));
    const __m128i total = _mm_add_epi32(sum_lo, _mm_slli_epi32(sum_hi, 8));
    int cost =
        _mm_cvtsi128_si32(_mm_add_epi32(total, _mm_srli_si128(total, 8)));

    const __m128i m_gt2_in = _mm_and_si128(m_range, m_gt2);
    uint32_t gt2_mask = (uint32_t)_mm_movemask_epi8(m_gt2_in);
    if (gt2_mask) {
      const int *const lps_ac = lps_cost + 7 * lps_stride;
      const __m128i u_r1 = _mm_srli_epi32(v_lvl, 8);
      const __m128i u_c1 = _mm_srli_si128(v_lvl, 4);
      const __m128i u_c1r1 = _mm_srli_si128(u_r1, 4);
      const __m128i br_sum = _mm_adds_epu8(_mm_adds_epu8(u_r1, u_c1), u_c1r1);
      const __m128i br_mag =
          _mm_min_epu8(_mm_avg_epu8(br_sum, zero128), _mm_set1_epi8(6));
      const __m128i br_off =
          _mm_setr_epi8(7, 0, 7, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7);
      const __m128i v_br_ctx_r = _mm_add_epi8(br_mag, br_off);
      do {
        const int idx = txb_ctz_u32(gt2_mask);
        const int br_ctx_r = extract_u8_lane128(v_br_ctx_r, idx);
        cost += cost_br_avx2(abs(qcoeff[idx]), lps_ac + br_ctx_r * lps_stride);
        gt2_mask &= gt2_mask - 1;
      } while (gt2_mask);
    }
    return ((uint64_t)AOMMIN(cul_ac, (uint32_t)COEFF_CONTEXT_MASK) << 32) |
           (uint32_t)cost;
  }

  const int eob_pos = scan[eob - 1];
  const int d_max = (eob_pos & (height - 1)) + (eob_pos >> bhl);
  const int si_pos = scan[si];
  const int d_si = (si_pos & (height - 1)) + (si_pos >> bhl);
  const int max_col = AOMMIN(d_si + 2, d_max);
  const int col_align = 32 >> bhl;
  const int init_cols = AOMMIN((max_col + col_align) & ~(col_align - 1), width);
  const int num_chunks = (init_cols * height) >> 5;
  assert(num_chunks >= 1 && num_chunks <= 32);

  __m256i v_sum_lo = v_zero;
  __m256i v_sum_hi = v_zero;
  const int *const lps_ac = lps_cost + 7 * lps_stride;
  int cost = 0;
  int cul_ac = 0;

  const int mode_idx = (bhl - 2) & 3;
  const int mode = mode_idx + 1;
  const int8_t *const *const pos_p = kPosTbl2D[mode_idx][shape];

  __m256i v_c1 = v_zero;
  __m256i v_c2 = v_zero;
  for (int ch = num_chunks - 1; ch >= 0; --ch) {
    const int ch_base = ch << 5;
    const int16_t *const iscan_ptr = iscan + ch_base;
    tran_low_t *const q_ptr = qcoeff + ch_base;
    __m256i v_c0 = load_32_levels_avx2(q_ptr);
    const __m256i m_range = compute_m_range_32_avx2(iscan_ptr, v_limit, v_zero);
    if (!_mm256_testz_si256(m_range, m_range)) {
      const int8_t *const pos_ptr = pos_p[ch < 4 ? ch : 4];
      const __m256i v_pos = yy_loadu_256(pos_ptr);
      __m256i v_ctx =
          compute_chunk_ctx_r_avx2(mode, &v_c0, &v_c1, &v_c2, &v_pos);
      const uint32_t nz_mask = (uint32_t)_mm256_movemask_epi8(
          _mm256_and_si256(m_range, _mm256_cmpgt_epi8(v_c0, v_zero)));
      if (!nz_mask) {
        accum_zero_only_32_avx2(&v_ctx, &m_range, &lut, &v_sum_lo, &v_sum_hi);
      } else {
        const tran_low_t *const t_ptr = tcoeff + ch_base;
        tran_low_t *const dq_ptr = dqcoeff + ch_base;
        const uint32_t gt1_mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpgt_epi8(v_c0, _mm256_set1_epi8(1)));
        const uint32_t active_mask = sharpness ? (nz_mask & gt1_mask) : nz_mask;
        const uint32_t cand_mask =
            active_mask
                ? compute_cand_mask_32_plain_avx2(active_mask, t_ptr, dq_ptr)
                : 0;
        if (cand_mask) {
          const __m256i v_unmap =
              _mm256_broadcastsi128_si256(xx_loadu_128(unmap));
          yy_storeu_256(lvl_p, v_c0);
          yy_storeu_256(lvl_p + 32, v_c1);
          if (mode == 4) yy_storeu_256(lvl_p + 64, v_c2);
          yy_storeu_256(ctx_p, _mm256_shuffle_epi8(v_unmap, v_ctx));
          const int fl = eval_cand_chunk_2d_inline(
              cand_mask, gt1_mask, ch_base, 0, height, bhl, shift, dqv_ac,
              rdmult, unmap, pos_ptr, base_cost, lps_cost, t_ptr, q_ptr, dq_ptr,
              _mm256_castsi256_si128(v_zero), ctx_p, lvl_p);
          if (fl & 1) {
            v_c0 = yy_loadu_256(lvl_p);
            if (fl & 2) {
              v_ctx =
                  compute_chunk_ctx_r_avx2(mode, &v_c0, &v_c1, &v_c2, &v_pos);
            }
          }
        }
        if (cul_ac < COEFF_CONTEXT_MASK) {
          const __m256i v_cs =
              _mm256_sad_epu8(_mm256_and_si256(v_c0, m_range), v_zero);
          const __m128i cs128 = _mm_add_epi64(
              _mm256_castsi256_si128(v_cs), _mm256_extracti128_si256(v_cs, 1));
          cul_ac +=
              _mm_cvtsi128_si32(_mm_add_epi32(cs128, _mm_srli_si128(cs128, 8)));
        }
        uint32_t gt2_mask = accum_cost_chunk_32_range_avx2(
            &v_c0, &v_ctx, &m_range, &lut, &v_sum_lo, &v_sum_hi);
        if (gt2_mask) {
          __m256i u_r1, u_c1, u_c1r1;
          if (mode == 2) {
            const __m256i u_c2 = _mm256_permute2x128_si256(v_c0, v_c1, 0x21);
            u_c1 = _mm256_alignr_epi8(u_c2, v_c0, 8);
            u_r1 = _mm256_srli_epi64(v_c0, 8);
            u_c1r1 = _mm256_srli_epi64(u_c1, 8);
          } else if (mode == 3) {
            u_c1 = _mm256_permute2x128_si256(v_c0, v_c1, 0x21);
            u_r1 = _mm256_srli_si256(v_c0, 1);
            u_c1r1 = _mm256_srli_si256(u_c1, 1);
          } else if (mode == 1) {
            const __m256i u_hi = _mm256_permute2x128_si256(v_c0, v_c1, 0x21);
            u_r1 = _mm256_srli_epi32(v_c0, 8);
            u_c1 = _mm256_alignr_epi8(u_hi, v_c0, 4);
            u_c1r1 = _mm256_srli_epi32(u_c1, 8);
          } else {
            const __m256i u_c0_hi0 =
                _mm256_permute2x128_si256(v_c0, v_zero, 0x21);
            const __m256i u_c1_hi0 =
                _mm256_permute2x128_si256(v_c1, v_zero, 0x21);
            u_r1 = _mm256_alignr_epi8(u_c0_hi0, v_c0, 1);
            u_c1 = v_c1;
            u_c1r1 = _mm256_alignr_epi8(u_c1_hi0, v_c1, 1);
          }
          const __m256i br_sum =
              _mm256_adds_epu8(_mm256_adds_epu8(u_r1, u_c1), u_c1r1);
          const __m256i br_mag = _mm256_min_epu8(
              _mm256_avg_epu8(br_sum, v_zero), _mm256_set1_epi8(6));
          const __m256i br_off =
              (ch == 0) ? yy_loadu_256(kBrOff0_2D[mode_idx])
                        : ((ch == 1 && mode == 4) ? yy_loadu_256(kBrOff32_1)
                                                  : _mm256_set1_epi8(7));
          yy_storeu_256(ctx_p, _mm256_add_epi8(br_mag, br_off));
          do {
            const int idx = txb_ctz_u32(gt2_mask);
            cost +=
                cost_br_avx2(abs(q_ptr[idx]), lps_ac + ctx_p[idx] * lps_stride);
            gt2_mask &= gt2_mask - 1;
          } while (gt2_mask);
        }
      }
    }
    v_c2 = v_c1;
    v_c1 = v_c0;
  }

  return ((uint64_t)(uint32_t)AOMMIN(cul_ac, COEFF_CONTEXT_MASK) << 32) |
         (uint32_t)(cost + hsum_sad_avx2(v_sum_lo, v_sum_hi));
}

static AOM_FORCE_INLINE int txb_ctz_u64(uint64_t n) {
  assert(n != 0);
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(n);
#else
  const uint32_t lo = (uint32_t)n;
  return lo ? txb_ctz_u32(lo) : 32 + txb_ctz_u32((uint32_t)(n >> 32));
#endif
}

// Pure 128-bit SSE2/SSSE3 nonzero bitmask in TX_4X4 default 2D scan order:
// {0, 4, 1, 2, 5, 8, 12, 9, 6, 3, 7, 10, 13, 14, 11, 15}. Uses XMM only so
// av1_optimize_txb_2d_avx2 and optimize_txb_2d_4x4_avx2 emit zero vzeroupper.
static AOM_FORCE_INLINE uint32_t
load_scan_nz_mask_4x4_ssse3(const tran_low_t *const qcoeff) {
  const __m128i z = _mm_setzero_si128();
  const __m128i p01 =
      _mm_packs_epi32(_mm_cmpeq_epi32(xx_loadu_128(qcoeff), z),
                      _mm_cmpeq_epi32(xx_loadu_128(qcoeff + 4), z));
  const __m128i p23 =
      _mm_packs_epi32(_mm_cmpeq_epi32(xx_loadu_128(qcoeff + 8), z),
                      _mm_cmpeq_epi32(xx_loadu_128(qcoeff + 12), z));
  const __m128i eq0 = _mm_packs_epi16(p01, p23);
  const __m128i shuf =
      _mm_setr_epi8(0, 4, 1, 2, 5, 8, 12, 9, 6, 3, 7, 10, 13, 14, 11, 15);
  return (~(uint32_t)_mm_movemask_epi8(_mm_shuffle_epi8(eq0, shuf))) & 0xFFFFU;
}

// Shared out-of-line Stage 2 DC (local_si == 0, local_nz_num <= 2) + Stage 5
// skip finisher to avoid 3x code duplication across 4x4/8x8/general kernels.
static AOM_NOINLINE int finish_txb_2d_dc_and_skip_avx2(
    int local_eob, int local_rate, int64_t local_dist_rd, int local_nz_num,
    int nz_ci0, int nz_ci1, int bhl, int shift, int64_t rdmult,
    tran_low_t *const qcoeff, tran_low_t *const dqcoeff,
    OptimizeTxb2dParams *const params) {
  assert(local_nz_num == 1 || local_nz_num == 2);
  const int row_mask = (1 << bhl) - 1;
  const int64_t dist_rd_scale = (int64_t)1 << (2 * shift + RDDIV_BITS);
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const int16_t *const dequant = params->dequant;
  const int *const eob_cost_2d = params->eob_cost_2d;
  const tran_low_t *const tcoeff = params->tcoeff;
  const int dc_sign_ctx = params->dc_sign_ctx;
  const int sharpness = params->sharpness;
  const int *const skip_costs =
      &txb_costs->txb_skip_cost[0][0] + params->txb_skip_ctx * 2;
  const int skip_cost = skip_costs[1];
  const int non_skip_cost = skip_costs[0];
  const int lps_stride = 16;
  const int *const base_cost0 = txb_costs->base_cost[0];
  const int *const base_eob_cost0 = txb_costs->base_eob_cost[0];
  const int *const lps_cost = &txb_costs->lps_cost[0][0];
  const tran_low_t qc = qcoeff[0];
  if (qc == 0) {
    local_rate += base_cost0[0];
  } else {
    const tran_low_t abs_qc = abs(qc);
    const int sign = (qc < 0) ? 1 : 0;
    const int sign_cost = txb_costs->dc_sign_cost[dc_sign_ctx][sign];
    if (sharpness != 0 && abs_qc <= 2) {
      local_rate += base_cost0[abs_qc] + sign_cost;
      if (local_nz_num == 1) nz_ci1 = 0;
      ++local_nz_num;
    } else {
      int lower_level = 0;
      const tran_low_t tqc = tcoeff[0];
      const tran_low_t dqc = dqcoeff[0];
      const int64_t tqc2 = (int64_t)tqc * 2;
      int64_t dist_rd = ((int64_t)dqc * (dqc - tqc2)) * dist_rd_scale;
      const int64_t dist_orig_rd = dist_rd;
      int64_t dist_low_rd = 0;
      tran_low_t qc_low = 0, dqc_low = 0;
      tran_low_t abs_qc_low = 0;
      int rate_low, rate;

      if (abs_qc == 1) {
        assert(sharpness == 0);
        rate_low = base_cost0[0];
        rate = base_cost0[1] + sign_cost;
      } else {
        abs_qc_low = abs_qc - 1;
        qc_low = (-sign ^ abs_qc_low) + sign;
        const tran_low_t abs_dqc_low = (abs_qc_low * dequant[0]) >> shift;
        dqc_low = (-sign ^ abs_dqc_low) + sign;
        dist_low_rd = ((int64_t)dqc_low * (dqc_low - tqc2)) * dist_rd_scale;

        int br_cost = 0, br_cost_low = 0;
        if (abs_qc > NUM_BASE_LEVELS) {
          int br_mag = 0;
          if ((unsigned)((nz_ci0 & row_mask) | (nz_ci0 >> bhl)) <= 1U) {
            br_mag = AOMMIN(abs(qcoeff[nz_ci0]), INT8_MAX);
          }
          if (local_nz_num == 2) {
            if ((unsigned)((nz_ci1 & row_mask) | (nz_ci1 >> bhl)) <= 1U) {
              br_mag += AOMMIN(abs(qcoeff[nz_ci1]), INT8_MAX);
            }
          }
          const int br_ctx = AOMMIN((br_mag + 1) >> 1, 6);
          br_cost = cost_br_avx2(abs_qc, lps_cost + br_ctx * lps_stride);
          if (abs_qc_low > NUM_BASE_LEVELS) {
            br_cost_low =
                cost_br_avx2(abs_qc_low, lps_cost + br_ctx * lps_stride);
          }
        }
        rate = base_cost0[AOMMIN(abs_qc, 3)] + sign_cost + br_cost;
        rate_low = base_cost0[AOMMIN(abs_qc_low, 3)] + sign_cost + br_cost_low;
      }

      int64_t rd = rdcost_scaled_avx2(rdmult, local_rate + rate,
                                      local_dist_rd + dist_rd);
      const int64_t rd_low = rdcost_scaled_avx2(rdmult, local_rate + rate_low,
                                                local_dist_rd + dist_low_rd);
      if (rd_low < rd) {
        lower_level = 1;
        rd = rd_low;
        rate = rate_low;
        dist_rd = dist_low_rd;
      }

      int reset_eob = 0;
      if (sharpness == 0) {
        const int new_eob_cost = eob_cost_2d[0];
        int lower_level_new_eob = 0;
        int rate_coeff_eob;
        int64_t dist_new_eob_rd = dist_orig_rd;
        int64_t rd_new_eob;
        if (abs_qc == 1) {
          rate_coeff_eob = new_eob_cost + base_eob_cost0[0] + sign_cost;
          rd_new_eob =
              rdcost_scaled_avx2(rdmult, rate_coeff_eob, dist_new_eob_rd);
        } else {
          int br_cost_eob = 0, br_cost_eob_low = 0;
          if (abs_qc > NUM_BASE_LEVELS) {
            br_cost_eob = cost_br_avx2(abs_qc, lps_cost);
            if (abs_qc_low > NUM_BASE_LEVELS) {
              br_cost_eob_low = cost_br_avx2(abs_qc_low, lps_cost);
            }
          }
          rate_coeff_eob = new_eob_cost +
                           base_eob_cost0[AOMMIN(abs_qc, 3) - 1] + sign_cost +
                           br_cost_eob;
          rd_new_eob =
              rdcost_scaled_avx2(rdmult, rate_coeff_eob, dist_new_eob_rd);
          const int rate_coeff_eob_low =
              new_eob_cost + base_eob_cost0[AOMMIN(abs_qc_low, 3) - 1] +
              sign_cost + br_cost_eob_low;
          const int64_t rd_new_eob_low =
              rdcost_scaled_avx2(rdmult, rate_coeff_eob_low, dist_low_rd);
          if (rd_new_eob_low < rd_new_eob) {
            lower_level_new_eob = 1;
            rd_new_eob = rd_new_eob_low;
            rate_coeff_eob = rate_coeff_eob_low;
            dist_new_eob_rd = dist_low_rd;
          }
        }
        if (rd_new_eob < rd) {
          assert(local_nz_num == 1 || local_nz_num == 2);
          qcoeff[nz_ci0] = 0;
          dqcoeff[nz_ci0] = 0;
          if (local_nz_num == 2) {
            qcoeff[nz_ci1] = 0;
            dqcoeff[nz_ci1] = 0;
          }
          local_eob = 1;
          local_nz_num = 0;
          local_rate = rate_coeff_eob;
          local_dist_rd = dist_new_eob_rd;
          lower_level = lower_level_new_eob;
          reset_eob = 1;
        }
      }
      if (!reset_eob) {
        local_rate += rate;
        local_dist_rd += dist_rd;
      }

      if (lower_level) {
        qcoeff[0] = qc_low;
        dqcoeff[0] = dqc_low;
      }
      if (qcoeff[0]) {
        if (local_nz_num == 0) {
          nz_ci0 = 0;
        } else if (local_nz_num == 1) {
          nz_ci1 = 0;
        }
        ++local_nz_num;
      }
    }
  }

  if (local_nz_num <= 2 && sharpness == 0) {
    const int64_t rd =
        rdcost_scaled_avx2(rdmult, local_rate + non_skip_cost, local_dist_rd);
    const int64_t rd_skip = rdcost_scaled_avx2(rdmult, skip_cost, 0);
    if (rd_skip < rd) {
      if (local_nz_num >= 1) {
        qcoeff[nz_ci0] = 0;
        dqcoeff[nz_ci0] = 0;
        if (local_nz_num == 2) {
          qcoeff[nz_ci1] = 0;
          dqcoeff[nz_ci1] = 0;
        }
      }
      local_rate = 0;
      local_eob = 0;
    }
  }
  if (local_eob == 0) {
    params->txb_entropy_ctx = 0;
  } else {
    int cul = abs(qcoeff[nz_ci0]);
    if (local_nz_num >= 2) {
      cul += abs(qcoeff[nz_ci1]);
      if (local_nz_num == 3) cul += abs(qcoeff[0]);
    }
    cul = AOMMIN(COEFF_CONTEXT_MASK, cul);
    set_dc_sign(&cul, qcoeff[0]);
    params->txb_entropy_ctx = (uint8_t)cul;
  }
  params->rate_cost = local_rate;
  return local_eob;
}

// Shared out-of-line Stage 4 DC finisher (si == 0) after Stage 2/3 (eob >= 2).
static AOM_NOINLINE void finish_txb_2d_dc_simple_avx2(
    int local_rate, int cul_ac, int height, int shift, int64_t rdmult,
    tran_low_t *const qcoeff, tran_low_t *const dqcoeff,
    OptimizeTxb2dParams *const params) {
  const int lps_stride = 16;
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const int *const base_cost0 = txb_costs->base_cost[0];
  const int *const lps_cost = &txb_costs->lps_cost[0][0];
  const tran_low_t qc = qcoeff[0];
  if (qc == 0) {
    params->txb_entropy_ctx = (uint8_t)AOMMIN(COEFF_CONTEXT_MASK, cul_ac);
    params->rate_cost = local_rate + base_cost0[0];
    return;
  }

  const int64_t dist_rd_scale = (int64_t)1 << (2 * shift + RDDIV_BITS);
  const int sign = (qc < 0) ? 1 : 0;
  const tran_low_t abs_qc = abs(qc);
  const tran_low_t tqc = params->tcoeff[0];
  const tran_low_t dqc = dqcoeff[0];
  const int sign_cost = txb_costs->dc_sign_cost[params->dc_sign_ctx][sign];
  const int64_t tqc2 = (int64_t)tqc * 2;
  const int64_t dist_rd = ((int64_t)dqc * (dqc - tqc2)) * dist_rd_scale;
  int64_t dist_low_rd = 0;
  tran_low_t qc_low = 0, dqc_low = 0;
  int rate, rate_low;
  if (abs_qc == 1) {
    rate = base_cost0[1] + sign_cost;
    rate_low = base_cost0[0];
  } else {
    const tran_low_t abs_qc_low = abs_qc - 1;
    qc_low = (-sign ^ abs_qc_low) + sign;
    const tran_low_t abs_dqc_low = (abs_qc_low * params->dequant[0]) >> shift;
    dqc_low = (-sign ^ abs_dqc_low) + sign;
    dist_low_rd = ((int64_t)dqc_low * (dqc_low - tqc2)) * dist_rd_scale;
    int br_cost = 0, br_cost_low = 0;
    if (abs_qc > NUM_BASE_LEVELS) {
      const int mag = AOMMIN(abs(qcoeff[1]), INT8_MAX) +
                      AOMMIN(abs(qcoeff[height]), INT8_MAX) +
                      AOMMIN(abs(qcoeff[height + 1]), INT8_MAX);
      const int br_ctx = AOMMIN((mag + 1) >> 1, 6);
      br_cost = cost_br_avx2(abs_qc, lps_cost + br_ctx * lps_stride);
      if (abs_qc_low > NUM_BASE_LEVELS) {
        br_cost_low = cost_br_avx2(abs_qc_low, lps_cost + br_ctx * lps_stride);
      }
    }
    rate = base_cost0[AOMMIN(abs_qc, 3)] + sign_cost + br_cost;
    rate_low = base_cost0[AOMMIN(abs_qc_low, 3)] + sign_cost + br_cost_low;
  }
  if (rdcost_scaled_avx2(rdmult, rate_low, dist_low_rd) <
      rdcost_scaled_avx2(rdmult, rate, dist_rd)) {
    qcoeff[0] = qc_low;
    dqcoeff[0] = dqc_low;
    int cul = AOMMIN(COEFF_CONTEXT_MASK, cul_ac + (abs_qc - 1));
    set_dc_sign(&cul, qc_low);
    params->txb_entropy_ctx = (uint8_t)cul;
    params->rate_cost = local_rate + rate_low;
    return;
  }
  int cul = AOMMIN(COEFF_CONTEXT_MASK, cul_ac + abs_qc);
  set_dc_sign(&cul, qc);
  params->txb_entropy_ctx = (uint8_t)cul;
  params->rate_cost = local_rate + rate;
}

// Shared out-of-line Stage 1 |qc| >= 2 EOB coefficient update across 4x4, 8x8,
// and general 2D AVX2 kernels.
static AOM_NOINLINE tran_low_t optimize_txb_2d_stage1_gt1_avx2(
    int ci0, tran_low_t qc0, int coeff_ctx0, int bhl, int shift, int64_t rdmult,
    tran_low_t *const qcoeff, tran_low_t *const dqcoeff,
    const OptimizeTxb2dParams *const params, int *const local_rate,
    int64_t *const local_dist_rd) {
  const int row_mask = (1 << bhl) - 1;
  const int64_t dist_rd_scale = (int64_t)1 << (2 * shift + RDDIV_BITS);
  const int lps_stride = 16;
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const int *const base_eob0 = &txb_costs->base_eob_cost[coeff_ctx0][0];
  const int *const lps_cost = &txb_costs->lps_cost[0][0];
  const int lit = av1_cost_literal(1);

  const tran_low_t tqc0 = params->tcoeff[ci0];
  const tran_low_t dqc0 = dqcoeff[ci0];
  const int64_t tqc0_2 = (int64_t)tqc0 * 2;
  const int64_t dist0_rd = ((int64_t)dqc0 * (dqc0 - tqc0_2)) * dist_rd_scale;

  const tran_low_t abs_qc0 = abs(qc0);
  assert(abs_qc0 >= 2);
  const int sign0 = (qc0 < 0) ? 1 : 0;
  const tran_low_t abs_qc0_low = abs_qc0 - 1;
  const tran_low_t qc0_low = (-sign0 ^ abs_qc0_low) + sign0;
  const tran_low_t abs_dqc0_low = (abs_qc0_low * params->dequant[1]) >> shift;
  const tran_low_t dqc0_low = (-sign0 ^ abs_dqc0_low) + sign0;
  const int64_t dist0_low_rd =
      ((int64_t)dqc0_low * (dqc0_low - tqc0_2)) * dist_rd_scale;

  int rate0 = base_eob0[AOMMIN(abs_qc0, 3) - 1] + lit;
  int rate0_low = base_eob0[AOMMIN(abs_qc0_low, 3) - 1] + lit;
  if (abs_qc0 > NUM_BASE_LEVELS) {
    const int br_ctx0 = (((ci0 & row_mask) | (ci0 >> bhl)) < 2) ? 7 : 14;
    const int *const lps0 = lps_cost + br_ctx0 * lps_stride;
    rate0 += cost_br_avx2(abs_qc0, lps0);
    if (abs_qc0_low > NUM_BASE_LEVELS) {
      rate0_low += cost_br_avx2(abs_qc0_low, lps0);
    }
  }
  if (rdcost_scaled_avx2(rdmult, rate0_low, dist0_low_rd) <
      rdcost_scaled_avx2(rdmult, rate0, dist0_rd)) {
    qcoeff[ci0] = qc0_low;
    dqcoeff[ci0] = dqc0_low;
    *local_rate += rate0_low;
    *local_dist_rd = dist0_low_rd;
    return abs_qc0_low;
  }
  *local_rate += rate0;
  *local_dist_rd = dist0_rd;
  return abs_qc0;
}

typedef struct {
  int local_eob;
  int local_rate;
  int64_t local_dist_rd;
  tran_low_t final_abs_qc;
} Txb2dStage2Gt1State;

// Shared out-of-line Stage 2 |qc| >= 2 update across 4x4, 8x8, and general 2D
// AVX2 kernels. Returns 1 if eob was truncated to local_si + 1, 0 otherwise.
static AOM_NOINLINE int optimize_txb_2d_stage2_gt1_avx2(
    int local_si, int ci, tran_low_t qc, int coeff_ctx, int coeff_ctx_new_eob,
    int bhl, int shift, int min_eob_cutoff, int nz_ci0, int nz_ci1, int mag1,
    int64_t rdmult, tran_low_t *const qcoeff, tran_low_t *const dqcoeff,
    const OptimizeTxb2dParams *const params, Txb2dStage2Gt1State *const st) {
  const int row_mask = (1 << bhl) - 1;
  const int64_t dist_rd_scale = (int64_t)1 << (2 * shift + RDDIV_BITS);
  const int lps_stride = 16;
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const int *const base_eob = &txb_costs->base_eob_cost[coeff_ctx_new_eob][0];
  const int *const lps_cost = &txb_costs->lps_cost[0][0];
  const int sharpness = params->sharpness;
  const int lit = av1_cost_literal(1);
  const int new_eob = local_si + 1;

  const tran_low_t abs_qc = abs(qc);
  assert(abs_qc >= 2);
  const int qc_threshold = (local_si <= min_eob_cutoff) ? 2 : 1;
  const int allow_lower_qc = sharpness ? abs_qc > qc_threshold : 1;
  const int allow_new_eob = (sharpness == 0 || new_eob >= min_eob_cutoff);
  if (!allow_lower_qc && !allow_new_eob) {
    assert(abs_qc == 2);
    // local_dist_rd is never read again once new_eob < min_eob_cutoff.
    st->local_rate += txb_costs->base_cost[coeff_ctx][2] + lit;
    st->final_abs_qc = abs_qc;
    return 0;
  }

  const int sign = (qc < 0) ? 1 : 0;
  const tran_low_t abs_qc_low = abs_qc - 1;
  const tran_low_t qc_low = (-sign ^ abs_qc_low) + sign;
  const tran_low_t abs_dqc_low = (abs_qc_low * params->dequant[1]) >> shift;
  const tran_low_t dqc_low = (-sign ^ abs_dqc_low) + sign;
  const int64_t tqc2 = (int64_t)params->tcoeff[ci] * 2;
  const tran_low_t dqc = dqcoeff[ci];
  const int64_t dist_rd = ((int64_t)dqc * (dqc - tqc2)) * dist_rd_scale;
  const int64_t dist_low_rd =
      ((int64_t)dqc_low * (dqc_low - tqc2)) * dist_rd_scale;

  int br_ctx = 0;
  int br_base = 0;
  if (abs_qc > NUM_BASE_LEVELS) {
    const int row = ci & row_mask;
    const int col = ci >> bhl;
    int br_mag = 0;
    const unsigned dr0 = (unsigned)((nz_ci0 & row_mask) - row);
    const unsigned dc0 = (unsigned)((nz_ci0 >> bhl) - col);
    if ((dr0 | dc0) <= 1U) {
      br_mag = AOMMIN(abs(qcoeff[nz_ci0]), INT8_MAX);
    }
    if (mag1) {
      const unsigned dr1 = (unsigned)((nz_ci1 & row_mask) - row);
      const unsigned dc1 = (unsigned)((nz_ci1 >> bhl) - col);
      if ((dr1 | dc1) <= 1U) {
        br_mag += AOMMIN(abs(qcoeff[nz_ci1]), INT8_MAX);
      }
    }
    br_base = ((row | col) < 2) ? 7 : 14;
    br_ctx = AOMMIN((br_mag + 1) >> 1, 6) + br_base;
  }
  int rate_low = 0;
  int rate = get_two_coeff_cost_simple_br_ctx(abs_qc, coeff_ctx, br_ctx,
                                              txb_costs->base_cost,
                                              txb_costs->lps_cost, &rate_low);
  int64_t rd = rdcost_scaled_avx2(rdmult, st->local_rate + rate,
                                  st->local_dist_rd + dist_rd);
  int lower_level = 0;
  int64_t keep_dist_rd = dist_rd;
  if (allow_lower_qc) {
    const int64_t rd_low = rdcost_scaled_avx2(rdmult, st->local_rate + rate_low,
                                              st->local_dist_rd + dist_low_rd);
    if (rd_low < rd) {
      lower_level = 1;
      rd = rd_low;
      rate = rate_low;
      keep_dist_rd = dist_low_rd;
    }
  }

  int reset_eob = 0;
  if (allow_new_eob) {
    int br_cost_eob = 0;
    int br_cost_eob_low = 0;
    if (abs_qc > NUM_BASE_LEVELS) {
      const int *const lps_eob = lps_cost + br_base * lps_stride;
      br_cost_eob = cost_br_avx2(abs_qc, lps_eob);
      if (abs_qc_low > NUM_BASE_LEVELS) {
        br_cost_eob_low = cost_br_avx2(abs_qc_low, lps_eob);
      }
    }
    const int new_eob_cost =
        get_eob_cost_2d(new_eob, params->eob_cost_2d, txb_costs);
    int rate_coeff_eob =
        new_eob_cost + base_eob[AOMMIN(abs_qc, 3) - 1] + lit + br_cost_eob;
    int64_t dist_new_eob_rd = dist_rd;
    int64_t rd_new_eob =
        rdcost_scaled_avx2(rdmult, rate_coeff_eob, dist_new_eob_rd);
    int lower_level_new_eob = 0;
    const int rate_coeff_eob_low = new_eob_cost +
                                   base_eob[AOMMIN(abs_qc_low, 3) - 1] + lit +
                                   br_cost_eob_low;
    const int64_t rd_new_eob_low =
        rdcost_scaled_avx2(rdmult, rate_coeff_eob_low, dist_low_rd);
    if (rd_new_eob_low < rd_new_eob) {
      lower_level_new_eob = 1;
      rd_new_eob = rd_new_eob_low;
      rate_coeff_eob = rate_coeff_eob_low;
      dist_new_eob_rd = dist_low_rd;
    }
    if (rd_new_eob < rd) {
      qcoeff[nz_ci0] = 0;
      dqcoeff[nz_ci0] = 0;
      if (mag1) {
        qcoeff[nz_ci1] = 0;
        dqcoeff[nz_ci1] = 0;
      }
      st->local_eob = new_eob;
      reset_eob = 1;
      st->local_rate = rate_coeff_eob;
      st->local_dist_rd = dist_new_eob_rd;
      lower_level = lower_level_new_eob;
    }
  }
  if (!reset_eob) {
    st->local_rate += rate;
    st->local_dist_rd += keep_dist_rd;
  }
  tran_low_t final_abs_qc = abs_qc;
  if (lower_level) {
    qcoeff[ci] = qc_low;
    dqcoeff[ci] = dqc_low;
    final_abs_qc = abs_qc_low;
  }
  st->final_abs_qc = final_abs_qc;
  return reset_eob;
}

// Out-of-line per-size 4x4 trellis kernel to keep dispatcher small and avoid
// blending 4x4 static LUTs with larger-block register pressure.
static AOM_NOINLINE int optimize_txb_2d_4x4_avx2(
    int eob, int64_t rdmult, tran_low_t *const qcoeff,
    tran_low_t *const dqcoeff, OptimizeTxb2dParams *const params) {
  assert(params != NULL);
  const int16_t *const scan = params->scan_order->scan;
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const int sharpness = params->sharpness;
  static const uint8_t kNbMask4x4[16] = {
    0x00U, 0x01U, 0x02U, 0x05U, 0x0eU, 0x18U, 0x11U, 0x36U,
    0x78U, 0x60U, 0x63U, 0xecU, 0xf0U, 0x73U, 0x7cU, 0x1fU,
  };
  static const uint8_t kOff4x4Scan[16] = { 0, 1, 1,  6,  6,  6,  6,  6,
                                           6, 6, 21, 21, 21, 21, 21, 21 };
  static const uint8_t kCnt1[16] = { 0, 1, 2, 2, 2, 2, 2, 2,
                                     2, 2, 2, 2, 2, 2, 2, 2 };
  static const uint8_t kCnt6[16] = { 0, 0, 0, 1, 2, 3, 4, 5,
                                     6, 7, 7, 7, 7, 7, 7, 7 };
  static const uint8_t kCnt21[16] = { 0, 0, 0, 0, 0, 0, 0, 0,
                                      0, 0, 1, 2, 3, 4, 5, 6 };

  assert(eob >= 2 && eob <= 16 && scan[1] == 4 && scan[15] == 15);
  const int *const base_cost = &txb_costs->base_cost[0][0];
  const int *const base_eob_cost = &txb_costs->base_eob_cost[0][0];
  const int *const lps_cost = &txb_costs->lps_cost[0][0];
  const tran_low_t *const tcoeff = params->tcoeff;
  const int *const eob_cost_2d = params->eob_cost_2d;
  const int min_eob_cutoff = params->is_noise_pattern ? 8 : 5;
  const int lit = av1_cost_literal(1);
  const int64_t dist_rd_scale = (int64_t)1 << RDDIV_BITS;

  int local_eob = eob;
  int local_rate = get_eob_cost_2d(eob, eob_cost_2d, txb_costs);
  int64_t local_dist_rd = 0;
  int local_si = eob - 1;

  // Stage 1: Initial EOB coefficient (si >= 1, AC, shift == 0).
  const int ci0 = scan[local_si];
  const tran_low_t qc0 = qcoeff[ci0];
  assert(qc0 != 0);
  const int coeff_ctx0 = 1 + (local_si > 2) + (local_si > 4);
  tran_low_t final_abs_qc0 = 1;
  if ((unsigned)(qc0 + 1) <= 2U) {
    local_rate += base_eob_cost[coeff_ctx0 * 4] + lit;
    if (sharpness == 0 || eob > min_eob_cutoff) {
      const tran_low_t tqc0 = tcoeff[ci0];
      const tran_low_t dqc0 = dqcoeff[ci0];
      local_dist_rd =
          ((int64_t)dqc0 * (dqc0 - (int64_t)tqc0 * 2)) * dist_rd_scale;
    }
  } else {
    final_abs_qc0 = optimize_txb_2d_stage1_gt1_avx2(
        ci0, qc0, coeff_ctx0, 2, 0, rdmult, qcoeff, dqcoeff, params,
        &local_rate, &local_dist_rd);
  }
  --local_si;

  int local_nz_num = 1;
  int nz_ci0 = ci0;
  int nz_ci1 = 0;
  int nz_ci2 = 0;

  if (local_si >= 1) {
    uint32_t rem_nz =
        load_scan_nz_mask_4x4_ssse3(qcoeff) & ((1U << (eob - 1)) - 2U);
    int mag0 = AOMMIN(final_abs_qc0, 3);
    int mag1 = 0;
    uint32_t nb0 = kNbMask4x4[(eob - 1) & 15];
    uint32_t nb1 = 0;
    const int bc1 = base_cost[1 * 8];
    const int bc6 = base_cost[6 * 8];
    const int bc21 = base_cost[21 * 8];

    while (local_si >= 1) {
      const int next_nz_si = rem_nz ? get_msb(rem_nz) : 0;
      const int run_len = local_si - next_nz_si;
      if (run_len > 0) {
        const int c1 = kCnt1[local_si & 15] - kCnt1[next_nz_si & 15];
        const int c6 = kCnt6[local_si & 15] - kCnt6[next_nz_si & 15];
        const int c21 = kCnt21[local_si & 15] - kCnt21[next_nz_si & 15];
        local_rate += c1 * bc1 + c6 * bc6 + c21 * bc21;
        uint32_t active = (nb0 | nb1) & ((1U << run_len) - 1U);
        while (active) {
          const int k = txb_ctz_u32(active);
          active &= active - 1U;
          const int off = kOff4x4Scan[(local_si - k) & 15];
          const int stats =
              (((nb0 >> k) & 1U) ? mag0 : 0) + (((nb1 >> k) & 1U) ? mag1 : 0);
          local_rate +=
              base_cost[(off + ((stats + 1) >> 1)) * 8] - base_cost[off * 8];
        }
        nb0 >>= run_len;
        nb1 >>= run_len;
        local_si = next_nz_si;
        if (local_si == 0) break;
      }
      rem_nz ^= 1U << local_si;
      const int ci = scan[local_si];
      const tran_low_t qc = qcoeff[ci];
      assert(qc != 0);
      const int stats = ((nb0 & 1U) ? mag0 : 0) + ((nb1 & 1U) ? mag1 : 0);
      const int coeff_ctx = ((stats + 1) >> 1) + kOff4x4Scan[local_si & 15];
      const int coeff_ctx_new_eob = 1 + (local_si > 2) + (local_si > 4);

      if ((unsigned)(qc + 1) <= 2U ||
          (sharpness != 0 && local_si + 1 < min_eob_cutoff &&
           (unsigned)(qc + 2) <= 4U)) {
        const int new_eob = local_si + 1;
        const int abs_q = ((unsigned)(qc + 1) <= 2U) ? 1 : 2;
        const int *const bc = base_cost + coeff_ctx * 8;
        int rate = bc[4 + abs_q];
        int lowered = 0;
        int64_t dist_rd = 0;
        if (sharpness == 0 || new_eob >= min_eob_cutoff) {
          assert(abs_q == 1);
          const int64_t tqc2 = (int64_t)tcoeff[ci] * 2;
          const tran_low_t dqc = dqcoeff[ci];
          dist_rd = ((int64_t)dqc * (dqc - tqc2)) * dist_rd_scale;
          const int rate_low = bc[0];
          int64_t best_minus_ld =
              rdcost_scaled_avx2(rdmult, local_rate + rate, dist_rd);
          if (sharpness == 0) {
            const int64_t r_low =
                rdcost_scaled_avx2(rdmult, local_rate + rate_low, 0);
            if (r_low < best_minus_ld) {
              best_minus_ld = r_low;
              lowered = 1;
            }
          }
          const int rate_coeff_eob =
              get_eob_cost_2d(new_eob, eob_cost_2d, txb_costs) +
              base_eob_cost[coeff_ctx_new_eob * 4] + lit;
          const int64_t rd_new_eob =
              rdcost_scaled_avx2(rdmult, rate_coeff_eob, dist_rd);
          if (rd_new_eob < best_minus_ld + local_dist_rd) {
            qcoeff[nz_ci0] = 0;
            dqcoeff[nz_ci0] = 0;
            if (mag1) {
              qcoeff[nz_ci1] = 0;
              dqcoeff[nz_ci1] = 0;
            }
            local_eob = new_eob;
            local_rate = rate_coeff_eob;
            local_dist_rd = dist_rd;
            nz_ci0 = ci;
            mag0 = 1;
            mag1 = 0;
            nb0 = kNbMask4x4[local_si & 15];
            nb1 = 0;
            --local_si;
            continue;
          }
          if (lowered) rate = rate_low;
        }
        if (lowered) {
          qcoeff[ci] = 0;
          dqcoeff[ci] = 0;
          local_rate += rate;
          nb0 >>= 1;
          nb1 >>= 1;
        } else {
          local_rate += rate;
          local_dist_rd += dist_rd;
          if (!mag1) {
            nz_ci1 = ci;
            mag1 = abs_q;
            nb0 >>= 1;
            nb1 = kNbMask4x4[local_si & 15];
          } else {
            nz_ci2 = ci;
            local_nz_num = 3;
            --local_si;
            break;
          }
        }
        --local_si;
        continue;
      }

      // mag1 != 0 iff two nonzeros are tracked (local_nz_num == 2).
      Txb2dStage2Gt1State st = {
        .local_eob = local_eob,
        .local_rate = local_rate,
        .local_dist_rd = local_dist_rd,
        .final_abs_qc = 0,
      };
      const int reset_eob = optimize_txb_2d_stage2_gt1_avx2(
          local_si, ci, qc, coeff_ctx, coeff_ctx_new_eob, 2, 0, min_eob_cutoff,
          nz_ci0, nz_ci1, mag1, rdmult, qcoeff, dqcoeff, params, &st);
      local_eob = st.local_eob;
      local_rate = st.local_rate;
      local_dist_rd = st.local_dist_rd;
      const tran_low_t final_abs_qc = st.final_abs_qc;
      if (reset_eob) {
        nz_ci0 = ci;
        mag0 = AOMMIN(final_abs_qc, 3);
        nb0 = kNbMask4x4[local_si & 15];
        nb1 = 0;
        mag1 = 0;
      } else if (!mag1) {
        nz_ci1 = ci;
        mag1 = AOMMIN(final_abs_qc, 3);
        nb0 >>= 1;
        nb1 = kNbMask4x4[local_si & 15];
      } else {
        nz_ci2 = ci;
        local_nz_num = 3;
        --local_si;
        break;
      }
      --local_si;
    }
    if (local_nz_num != 3) local_nz_num = mag1 ? 2 : 1;
  }

  if (local_si == 0 && local_nz_num <= 2) {
    return finish_txb_2d_dc_and_skip_avx2(local_eob, local_rate, local_dist_rd,
                                          local_nz_num, nz_ci0, nz_ci1, 2, 0,
                                          rdmult, qcoeff, dqcoeff, params);
  }
  assert(local_nz_num == 3);
  int cul_ac = abs(qcoeff[nz_ci0]) + abs(qcoeff[nz_ci1]) + abs(qcoeff[nz_ci2]);
  if (local_si >= 1) {
    const uint64_t simple_res = optimize_txb_simple_2d_core_avx2(
        local_si, local_eob, TX_4X4, rdmult, params->dequant[1], sharpness,
        scan, params->scan_order->iscan, base_cost, lps_cost, tcoeff, qcoeff,
        dqcoeff);
    local_rate += (int)(uint32_t)simple_res;
    cul_ac += (int)(uint32_t)(simple_res >> 32);
  }
  finish_txb_2d_dc_simple_avx2(local_rate, cul_ac, 4, 0, rdmult, qcoeff,
                               dqcoeff, params);
  return local_eob;
}

static AOM_FORCE_INLINE __m128i load_quad_ne0_ssse3(const tran_low_t *const p0,
                                                    const tran_low_t *const p1,
                                                    const tran_low_t *const p2,
                                                    const tran_low_t *const p3,
                                                    const __m128i z,
                                                    const __m128i ones) {
  const __m128i e01 = _mm_packs_epi32(_mm_cmpeq_epi32(xx_loadu_128(p0), z),
                                      _mm_cmpeq_epi32(xx_loadu_128(p1), z));
  const __m128i e23 = _mm_packs_epi32(_mm_cmpeq_epi32(xx_loadu_128(p2), z),
                                      _mm_cmpeq_epi32(xx_loadu_128(p3), z));
  return _mm_andnot_si128(_mm_packs_epi16(e01, e23), ones);
}

// Pure 128-bit SSE2/SSSE3 nonzero bitmask in TX_8X8 default 2D scan order
// for scan positions 0..eob-2. Early-outs avoid touching unused quadrants and
// XMM-only ops ensure optimize_txb_2d_8x8_avx2 emits zero vzeroupper.
static AOM_FORCE_INLINE uint64_t
load_scan_nz_mask_8x8_ssse3(const tran_low_t *const q, int eob) {
  const __m128i z = _mm_setzero_si128();
  const __m128i ones = _mm_set1_epi8(-1);
  const __m128i tl = load_quad_ne0_ssse3(q + 0, q + 8, q + 16, q + 24, z, ones);
  const __m128i s0_tl =
      _mm_setr_epi8(0, 4, 1, 2, 5, 8, 12, 9, 6, 3, -1, 7, 10, 13, -1, -1);
  if (eob <= 11) {
    return (uint64_t)(uint32_t)_mm_movemask_epi8(_mm_shuffle_epi8(tl, s0_tl));
  }
  const __m128i bl =
      load_quad_ne0_ssse3(q + 4, q + 12, q + 20, q + 28, z, ones);
  const __m128i tr =
      load_quad_ne0_ssse3(q + 32, q + 40, q + 48, q + 56, z, ones);
  const __m128i s0_bl = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
                                      -1, -1, -1, -1, -1);
  const __m128i s0_tr = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                      -1, -1, -1, -1, 0, 4);
  const uint32_t m0 = (uint32_t)_mm_movemask_epi8(_mm_or_si128(
      _mm_or_si128(_mm_shuffle_epi8(tl, s0_tl), _mm_shuffle_epi8(bl, s0_bl)),
      _mm_shuffle_epi8(tr, s0_tr)));
  if (eob <= 17) return (uint64_t)m0;

  const __m128i s1_tl = _mm_setr_epi8(-1, 14, 11, -1, -1, -1, -1, -1, 15, -1,
                                      -1, -1, -1, -1, -1, -1);
  const __m128i s1_bl =
      _mm_setr_epi8(-1, -1, -1, 4, 1, 2, 5, 8, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m128i s1_tr =
      _mm_setr_epi8(1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 12, 9, 6, 3);
  const uint32_t m1 = (uint32_t)_mm_movemask_epi8(_mm_or_si128(
      _mm_or_si128(_mm_shuffle_epi8(tl, s1_tl), _mm_shuffle_epi8(bl, s1_bl)),
      _mm_shuffle_epi8(tr, s1_tr)));
  const uint32_t lo = m0 | (m1 << 16);
  if (eob <= 33) return (uint64_t)lo;

  const __m128i br =
      load_quad_ne0_ssse3(q + 36, q + 44, q + 52, q + 60, z, ones);
  const __m128i s2_bl =
      _mm_setr_epi8(12, 9, 6, 3, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, 14);
  const __m128i s2_tr = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 7, 10, 13,
                                      14, 11, -1, -1, -1);
  const __m128i s2_br = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1,
                                      -1, -1, 4, 1, -1);
  const uint32_t m2 = (uint32_t)_mm_movemask_epi8(_mm_or_si128(
      _mm_or_si128(_mm_shuffle_epi8(bl, s2_bl), _mm_shuffle_epi8(tr, s2_tr)),
      _mm_shuffle_epi8(br, s2_br)));
  if (eob <= 49) return ((uint64_t)m2 << 32) | (uint64_t)lo;

  const __m128i s3_bl = _mm_setr_epi8(11, 15, -1, -1, -1, -1, -1, -1, -1, -1,
                                      -1, -1, -1, -1, -1, -1);
  const __m128i s3_tr = _mm_setr_epi8(-1, -1, -1, -1, -1, 15, -1, -1, -1, -1,
                                      -1, -1, -1, -1, -1, -1);
  const __m128i s3_br =
      _mm_setr_epi8(-1, -1, 2, 5, 8, -1, 12, 9, 6, 3, 7, 10, 13, 14, 11, 15);
  const uint32_t m3 = (uint32_t)_mm_movemask_epi8(_mm_or_si128(
      _mm_or_si128(_mm_shuffle_epi8(bl, s3_bl), _mm_shuffle_epi8(tr, s3_tr)),
      _mm_shuffle_epi8(br, s3_br)));
  return ((uint64_t)(m2 | (m3 << 16)) << 32) | (uint64_t)lo;
}

// Out-of-line per-size 8x8 trellis kernel to isolate its stack frame and mask
// LUTs from 4x4 and general transform sizes.
static AOM_NOINLINE int optimize_txb_2d_8x8_avx2(
    int eob, int64_t rdmult, tran_low_t *const qcoeff,
    tran_low_t *const dqcoeff, OptimizeTxb2dParams *const params) {
  assert(params != NULL);
  const int16_t *const scan = params->scan_order->scan;
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const int sharpness = params->sharpness;
  static const uint16_t kNbMask8x8[64] = {
    0x0000U, 0x0001U, 0x0002U, 0x0005U, 0x000eU, 0x0018U, 0x0011U, 0x0036U,
    0x0078U, 0x0060U, 0x0041U, 0x00c6U, 0x01d8U, 0x01e0U, 0x0180U, 0x0101U,
    0x0306U, 0x0718U, 0x0760U, 0x0780U, 0x0600U, 0x0401U, 0x0c06U, 0x1c18U,
    0x1c60U, 0x1d80U, 0x1e00U, 0x1800U, 0x1001U, 0x3006U, 0x7018U, 0x7060U,
    0x7180U, 0x7600U, 0x7800U, 0x6000U, 0x6003U, 0xe00cU, 0xe030U, 0xe0c0U,
    0xe300U, 0xec00U, 0xf000U, 0x7003U, 0x700cU, 0x7030U, 0x70c0U, 0x7300U,
    0x7c00U, 0x1c03U, 0x1c0cU, 0x1c30U, 0x1cc0U, 0x1f00U, 0x0703U, 0x070cU,
    0x0730U, 0x07c0U, 0x01c3U, 0x01ccU, 0x01f0U, 0x0073U, 0x007cU, 0x001fU,
  };
  static const uint8_t kCnt1[16] = { 0, 1, 2, 2, 2, 2, 2, 2,
                                     2, 2, 2, 2, 2, 2, 2, 2 };
  static const uint8_t kCnt6[16] = { 0, 0, 0, 1, 2, 3, 4, 5,
                                     6, 7, 7, 7, 7, 7, 7, 7 };

  assert(eob >= 2 && eob <= 64 && scan[1] == 8 && scan[63] == 63);
  const int *const base_cost = &txb_costs->base_cost[0][0];
  const int *const base_eob_cost = &txb_costs->base_eob_cost[0][0];
  const int *const lps_cost = &txb_costs->lps_cost[0][0];
  const tran_low_t *const tcoeff = params->tcoeff;
  const int *const eob_cost_2d = params->eob_cost_2d;
  const int min_eob_cutoff = params->is_noise_pattern ? 8 : 5;
  const int lit = av1_cost_literal(1);
  const int64_t dist_rd_scale = (int64_t)1 << RDDIV_BITS;

  int local_eob = eob;
  int local_rate = get_eob_cost_2d(eob, eob_cost_2d, txb_costs);
  int64_t local_dist_rd = 0;
  int local_si = eob - 1;

  // Stage 1: Initial EOB coefficient (si >= 1, AC, shift == 0).
  const int ci0 = scan[local_si];
  const tran_low_t qc0 = qcoeff[ci0];
  assert(qc0 != 0);
  const int coeff_ctx0 = 1 + (local_si > 8) + (local_si > 16);
  tran_low_t final_abs_qc0 = 1;
  if ((unsigned)(qc0 + 1) <= 2U) {
    local_rate += base_eob_cost[coeff_ctx0 * 4] + lit;
    if (sharpness == 0 || eob > min_eob_cutoff) {
      const tran_low_t tqc0 = tcoeff[ci0];
      const tran_low_t dqc0 = dqcoeff[ci0];
      local_dist_rd =
          ((int64_t)dqc0 * (dqc0 - (int64_t)tqc0 * 2)) * dist_rd_scale;
    }
  } else {
    final_abs_qc0 = optimize_txb_2d_stage1_gt1_avx2(
        ci0, qc0, coeff_ctx0, 3, 0, rdmult, qcoeff, dqcoeff, params,
        &local_rate, &local_dist_rd);
  }
  --local_si;

  int local_nz_num = 1;
  int nz_ci0 = ci0;
  int nz_ci1 = 0;
  int nz_ci2 = 0;

  if (local_si >= 1) {
    uint64_t rem_nz = load_scan_nz_mask_8x8_ssse3(qcoeff, eob) &
                      (((uint64_t)1 << (eob - 1)) - 2ULL);
    int mag0 = AOMMIN(final_abs_qc0, 3);
    int mag1 = 0;
    uint32_t nb0 = kNbMask8x8[(eob - 1) & 63];
    uint32_t nb1 = 0;
    const int bc1 = base_cost[1 * 8];
    const int bc6 = base_cost[6 * 8];
    const int bc21 = base_cost[21 * 8];

    while (local_si >= 1) {
      const int next_nz_si = rem_nz ? (63 ^ aom_clzll(rem_nz)) : 0;
      const int run_len = local_si - next_nz_si;
      if (run_len > 0) {
        if (next_nz_si >= 9) {
          local_rate += run_len * bc21;
          if ((nb0 | nb1) != 0) {
            uint32_t m0 = nb0;
            uint32_t m1 = nb1;
            if (run_len < 16) {
              const uint32_t rmask = (1U << run_len) - 1U;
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
                              (base_cost[(21 + ctx_delta0) * 8] - bc21);
              } else {
                const int count0 = popcnt_small_u64(m0 & ~m1);
                const int count1 = popcnt_small_u64(m1 & ~m0);
                const int count_both = popcnt_small_u64(m0 & m1);
                const int ctx_delta0 = (mag0 + 1) >> 1;
                const int ctx_delta1 = (mag1 + 1) >> 1;
                const int ctx_delta_both = (mag0 + mag1 + 1) >> 1;
                local_rate +=
                    count0 * (base_cost[(21 + ctx_delta0) * 8] - bc21) +
                    count1 * (base_cost[(21 + ctx_delta1) * 8] - bc21) +
                    count_both * (base_cost[(21 + ctx_delta_both) * 8] - bc21);
              }
            }
          }
        } else {
          const int hi_clamp = (local_si < 10) ? local_si : 10;
          const int c1 = kCnt1[hi_clamp & 15] - kCnt1[next_nz_si & 15];
          const int c6 = kCnt6[hi_clamp & 15] - kCnt6[next_nz_si & 15];
          const int c21 = run_len - c1 - c6;
          local_rate += c1 * bc1 + c6 * bc6 + c21 * bc21;
          const uint32_t rmask =
              (run_len < 16) ? ((1U << run_len) - 1U) : 0xFFFFU;
          uint32_t active = (nb0 | nb1) & rmask;
          while (active) {
            const int k = txb_ctz_u32(active);
            active &= active - 1U;
            const int zsi = local_si - k;
            const int off = (zsi >= 10) ? 21 : ((zsi >= 3) ? 6 : 1);
            const int stats =
                (((nb0 >> k) & 1U) ? mag0 : 0) + (((nb1 >> k) & 1U) ? mag1 : 0);
            local_rate +=
                base_cost[(off + ((stats + 1) >> 1)) * 8] - base_cost[off * 8];
          }
          if (run_len < 16) {
            nb0 >>= run_len;
            nb1 >>= run_len;
          } else {
            nb0 = 0;
            nb1 = 0;
          }
        }
        local_si = next_nz_si;
        if (local_si == 0) break;
      }
      rem_nz ^= (uint64_t)1 << local_si;
      const int ci = scan[local_si];
      const tran_low_t qc = qcoeff[ci];
      assert(qc != 0);
      const int stats = ((nb0 & 1U) ? mag0 : 0) + ((nb1 & 1U) ? mag1 : 0);
      const int off = (local_si >= 10) ? 21 : ((local_si >= 3) ? 6 : 1);
      const int coeff_ctx = ((stats + 1) >> 1) + off;
      const int coeff_ctx_new_eob = 1 + (local_si > 8) + (local_si > 16);

      if ((unsigned)(qc + 1) <= 2U ||
          (sharpness != 0 && local_si + 1 < min_eob_cutoff &&
           (unsigned)(qc + 2) <= 4U)) {
        const int new_eob = local_si + 1;
        const int abs_q = ((unsigned)(qc + 1) <= 2U) ? 1 : 2;
        const int *const bc = base_cost + coeff_ctx * 8;
        int rate = bc[4 + abs_q];
        int lowered = 0;
        int64_t dist_rd = 0;
        if (sharpness == 0 || new_eob >= min_eob_cutoff) {
          assert(abs_q == 1);
          const int64_t tqc2 = (int64_t)tcoeff[ci] * 2;
          const tran_low_t dqc = dqcoeff[ci];
          dist_rd = ((int64_t)dqc * (dqc - tqc2)) * dist_rd_scale;
          const int rate_low = bc[0];
          int64_t best_minus_ld =
              rdcost_scaled_avx2(rdmult, local_rate + rate, dist_rd);
          if (sharpness == 0) {
            const int64_t r_low =
                rdcost_scaled_avx2(rdmult, local_rate + rate_low, 0);
            if (r_low < best_minus_ld) {
              best_minus_ld = r_low;
              lowered = 1;
            }
          }
          const int rate_coeff_eob =
              get_eob_cost_2d(new_eob, eob_cost_2d, txb_costs) +
              base_eob_cost[coeff_ctx_new_eob * 4] + lit;
          const int64_t rd_new_eob =
              rdcost_scaled_avx2(rdmult, rate_coeff_eob, dist_rd);
          if (rd_new_eob < best_minus_ld + local_dist_rd) {
            qcoeff[nz_ci0] = 0;
            dqcoeff[nz_ci0] = 0;
            if (mag1) {
              qcoeff[nz_ci1] = 0;
              dqcoeff[nz_ci1] = 0;
            }
            local_eob = new_eob;
            local_rate = rate_coeff_eob;
            local_dist_rd = dist_rd;
            nz_ci0 = ci;
            mag0 = 1;
            mag1 = 0;
            nb0 = kNbMask8x8[local_si & 63];
            nb1 = 0;
            --local_si;
            continue;
          }
          if (lowered) rate = rate_low;
        }
        if (lowered) {
          qcoeff[ci] = 0;
          dqcoeff[ci] = 0;
          local_rate += rate;
          nb0 >>= 1;
          nb1 >>= 1;
        } else {
          local_rate += rate;
          local_dist_rd += dist_rd;
          if (!mag1) {
            nz_ci1 = ci;
            mag1 = abs_q;
            nb0 >>= 1;
            nb1 = kNbMask8x8[local_si & 63];
          } else {
            nz_ci2 = ci;
            local_nz_num = 3;
            --local_si;
            break;
          }
        }
        --local_si;
        continue;
      }

      // mag1 != 0 iff two nonzeros are tracked (local_nz_num == 2).
      Txb2dStage2Gt1State st = {
        .local_eob = local_eob,
        .local_rate = local_rate,
        .local_dist_rd = local_dist_rd,
        .final_abs_qc = 0,
      };
      const int reset_eob = optimize_txb_2d_stage2_gt1_avx2(
          local_si, ci, qc, coeff_ctx, coeff_ctx_new_eob, 3, 0, min_eob_cutoff,
          nz_ci0, nz_ci1, mag1, rdmult, qcoeff, dqcoeff, params, &st);
      local_eob = st.local_eob;
      local_rate = st.local_rate;
      local_dist_rd = st.local_dist_rd;
      const tran_low_t final_abs_qc = st.final_abs_qc;
      if (reset_eob) {
        nz_ci0 = ci;
        mag0 = AOMMIN(final_abs_qc, 3);
        nb0 = kNbMask8x8[local_si & 63];
        nb1 = 0;
        mag1 = 0;
      } else if (!mag1) {
        nz_ci1 = ci;
        mag1 = AOMMIN(final_abs_qc, 3);
        nb0 >>= 1;
        nb1 = kNbMask8x8[local_si & 63];
      } else {
        nz_ci2 = ci;
        local_nz_num = 3;
        --local_si;
        break;
      }
      --local_si;
    }
    if (local_nz_num != 3) local_nz_num = mag1 ? 2 : 1;
  }

  if (local_si == 0 && local_nz_num <= 2) {
    return finish_txb_2d_dc_and_skip_avx2(local_eob, local_rate, local_dist_rd,
                                          local_nz_num, nz_ci0, nz_ci1, 3, 0,
                                          rdmult, qcoeff, dqcoeff, params);
  }
  assert(local_nz_num == 3);
  int cul_ac = abs(qcoeff[nz_ci0]) + abs(qcoeff[nz_ci1]) + abs(qcoeff[nz_ci2]);
  if (local_si >= 1) {
    const uint64_t simple_res = optimize_txb_simple_2d_core_avx2(
        local_si, local_eob, TX_8X8, rdmult, params->dequant[1], sharpness,
        scan, params->scan_order->iscan, base_cost, lps_cost, tcoeff, qcoeff,
        dqcoeff);
    local_rate += (int)(uint32_t)simple_res;
    cul_ac += (int)(uint32_t)(simple_res >> 32);
  }
  finish_txb_2d_dc_simple_avx2(local_rate, cul_ac, 8, 0, rdmult, qcoeff,
                               dqcoeff, params);
  return local_eob;
}

// Precomputed 2D predecessor neighbor masks for <= 16x16 general sizes
// (transpose-symmetric pairs 4x8/8x4, 4x16/16x4, 8x16/16x8 share tables).
static const uint32_t kNbMask4x8[32] = {
  0x00U, 0x01U, 0x02U, 0x06U, 0x0eU, 0x14U, 0x14U, 0x3cU, 0x6cU, 0x48U, 0x6cU,
  0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x88U,
  0xecU, 0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x76U, 0x76U, 0x1fU,
};
static const uint32_t kNbMask4x16[64] = {
  0x00U, 0x01U, 0x02U, 0x06U, 0x0eU, 0x14U, 0x14U, 0x3cU, 0x6cU, 0x48U, 0x6cU,
  0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x88U,
  0xecU, 0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU,
  0x88U, 0xecU, 0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x88U, 0xecU, 0xecU,
  0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x88U, 0xecU,
  0xecU, 0xccU, 0x88U, 0xecU, 0xecU, 0xccU, 0x76U, 0x76U, 0x1fU,
};
static const uint32_t kNbMask8x16[128] = {
  0x0000U, 0x0001U, 0x0002U, 0x0006U, 0x000eU, 0x0014U, 0x0014U, 0x003cU,
  0x006cU, 0x0048U, 0x0048U, 0x00d8U, 0x01d8U, 0x0198U, 0x0110U, 0x0110U,
  0x0330U, 0x0730U, 0x0730U, 0x0630U, 0x0420U, 0x0420U, 0x0c60U, 0x1c60U,
  0x1c60U, 0x1c60U, 0x1860U, 0x1040U, 0x1040U, 0x30c0U, 0x70c0U, 0x70c0U,
  0x70c0U, 0x70c0U, 0x60c0U, 0x4080U, 0x60c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x8080U, 0xe0c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x8080U, 0xe0c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x8080U, 0xe0c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x8080U, 0xe0c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x8080U, 0xe0c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x8080U, 0xe0c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x8080U, 0xe0c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x8080U, 0xe0c0U, 0xe0c0U, 0xe0c0U, 0xe0c0U,
  0xe0c0U, 0xe0c0U, 0xc0c0U, 0x7060U, 0x7060U, 0x7060U, 0x7060U, 0x7060U,
  0x7060U, 0x1c30U, 0x1c30U, 0x1c30U, 0x1c30U, 0x1c30U, 0x0718U, 0x0718U,
  0x0718U, 0x0718U, 0x01ccU, 0x01ccU, 0x01ccU, 0x0076U, 0x0076U, 0x001fU,
};
static const uint32_t kNbMask16x16[256] = {
  0x00000000U, 0x00000001U, 0x00000002U, 0x00000005U, 0x0000000eU, 0x00000018U,
  0x00000011U, 0x00000036U, 0x00000078U, 0x00000060U, 0x00000041U, 0x000000c6U,
  0x000001d8U, 0x000001e0U, 0x00000180U, 0x00000101U, 0x00000306U, 0x00000718U,
  0x00000760U, 0x00000780U, 0x00000600U, 0x00000401U, 0x00000c06U, 0x00001c18U,
  0x00001c60U, 0x00001d80U, 0x00001e00U, 0x00001800U, 0x00001001U, 0x00003006U,
  0x00007018U, 0x00007060U, 0x00007180U, 0x00007600U, 0x00007800U, 0x00006000U,
  0x00004001U, 0x0000c006U, 0x0001c018U, 0x0001c060U, 0x0001c180U, 0x0001c600U,
  0x0001d800U, 0x0001e000U, 0x00018000U, 0x00010001U, 0x00030006U, 0x00070018U,
  0x00070060U, 0x00070180U, 0x00070600U, 0x00071800U, 0x00076000U, 0x00078000U,
  0x00060000U, 0x00040001U, 0x000c0006U, 0x001c0018U, 0x001c0060U, 0x001c0180U,
  0x001c0600U, 0x001c1800U, 0x001c6000U, 0x001d8000U, 0x001e0000U, 0x00180000U,
  0x00100001U, 0x00300006U, 0x00700018U, 0x00700060U, 0x00700180U, 0x00700600U,
  0x00701800U, 0x00706000U, 0x00718000U, 0x00760000U, 0x00780000U, 0x00600000U,
  0x00400001U, 0x00c00006U, 0x01c00018U, 0x01c00060U, 0x01c00180U, 0x01c00600U,
  0x01c01800U, 0x01c06000U, 0x01c18000U, 0x01c60000U, 0x01d80000U, 0x01e00000U,
  0x01800000U, 0x01000001U, 0x03000006U, 0x07000018U, 0x07000060U, 0x07000180U,
  0x07000600U, 0x07001800U, 0x07006000U, 0x07018000U, 0x07060000U, 0x07180000U,
  0x07600000U, 0x07800000U, 0x06000000U, 0x04000001U, 0x0c000006U, 0x1c000018U,
  0x1c000060U, 0x1c000180U, 0x1c000600U, 0x1c001800U, 0x1c006000U, 0x1c018000U,
  0x1c060000U, 0x1c180000U, 0x1c600000U, 0x1d800000U, 0x1e000000U, 0x18000000U,
  0x10000001U, 0x30000006U, 0x70000018U, 0x70000060U, 0x70000180U, 0x70000600U,
  0x70001800U, 0x70006000U, 0x70018000U, 0x70060000U, 0x70180000U, 0x70600000U,
  0x71800000U, 0x76000000U, 0x78000000U, 0x60000000U, 0x60000003U, 0xe000000cU,
  0xe0000030U, 0xe00000c0U, 0xe0000300U, 0xe0000c00U, 0xe0003000U, 0xe000c000U,
  0xe0030000U, 0xe00c0000U, 0xe0300000U, 0xe0c00000U, 0xe3000000U, 0xec000000U,
  0xf0000000U, 0x70000003U, 0x7000000cU, 0x70000030U, 0x700000c0U, 0x70000300U,
  0x70000c00U, 0x70003000U, 0x7000c000U, 0x70030000U, 0x700c0000U, 0x70300000U,
  0x70c00000U, 0x73000000U, 0x7c000000U, 0x1c000003U, 0x1c00000cU, 0x1c000030U,
  0x1c0000c0U, 0x1c000300U, 0x1c000c00U, 0x1c003000U, 0x1c00c000U, 0x1c030000U,
  0x1c0c0000U, 0x1c300000U, 0x1cc00000U, 0x1f000000U, 0x07000003U, 0x0700000cU,
  0x07000030U, 0x070000c0U, 0x07000300U, 0x07000c00U, 0x07003000U, 0x0700c000U,
  0x07030000U, 0x070c0000U, 0x07300000U, 0x07c00000U, 0x01c00003U, 0x01c0000cU,
  0x01c00030U, 0x01c000c0U, 0x01c00300U, 0x01c00c00U, 0x01c03000U, 0x01c0c000U,
  0x01c30000U, 0x01cc0000U, 0x01f00000U, 0x00700003U, 0x0070000cU, 0x00700030U,
  0x007000c0U, 0x00700300U, 0x00700c00U, 0x00703000U, 0x0070c000U, 0x00730000U,
  0x007c0000U, 0x001c0003U, 0x001c000cU, 0x001c0030U, 0x001c00c0U, 0x001c0300U,
  0x001c0c00U, 0x001c3000U, 0x001cc000U, 0x001f0000U, 0x00070003U, 0x0007000cU,
  0x00070030U, 0x000700c0U, 0x00070300U, 0x00070c00U, 0x00073000U, 0x0007c000U,
  0x0001c003U, 0x0001c00cU, 0x0001c030U, 0x0001c0c0U, 0x0001c300U, 0x0001cc00U,
  0x0001f000U, 0x00007003U, 0x0000700cU, 0x00007030U, 0x000070c0U, 0x00007300U,
  0x00007c00U, 0x00001c03U, 0x00001c0cU, 0x00001c30U, 0x00001cc0U, 0x00001f00U,
  0x00000703U, 0x0000070cU, 0x00000730U, 0x000007c0U, 0x000001c3U, 0x000001ccU,
  0x000001f0U, 0x00000073U, 0x0000007cU, 0x0000001fU,
};
static const uint32_t *const kNbLut2D[TX_SIZES_ALL] = {
  NULL,        NULL,        kNbMask16x16, NULL, NULL, kNbMask4x8, kNbMask4x8,
  kNbMask8x16, kNbMask8x16, NULL,         NULL, NULL, NULL,       kNbMask4x16,
  kNbMask4x16, NULL,        NULL,         NULL, NULL,
};

static AOM_FORCE_INLINE uint64_t get_nb_mask_2d_general_avx2(
    const uint32_t *const nb_lut, int ci, int si, int height, int row_mask,
    int bhl, const int16_t *const iscan) {
  if (nb_lut != NULL) return (uint64_t)nb_lut[si];
  return build_nb_mask_2d(ci, si, height, row_mask, bhl, iscan);
}

// Out-of-line general >= 16-coeff 2D trellis kernel so common 4x4/8x8 calls
// stay compact without allocating the larger scan/table state on entry.
static AOM_NOINLINE int optimize_txb_2d_general_avx2(
    int eob, int64_t rdmult, tran_low_t *const qcoeff,
    tran_low_t *const dqcoeff, OptimizeTxb2dParams *const params,
    TX_SIZE tx_size) {
  assert(eob >= 2 && tx_size < TX_SIZES_ALL && tx_size != TX_4X4 &&
         tx_size != TX_8X8 && params != NULL);
  const int16_t *const scan = params->scan_order->scan;
  const int16_t *const iscan = params->scan_order->iscan;
  const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
  const tran_low_t *const tcoeff = params->tcoeff;
  const int *const eob_cost_2d = params->eob_cost_2d;
  const int sharpness = params->sharpness;
  assert(params->dc_sign_ctx < DC_SIGN_CONTEXTS);

  const TX_SIZE adj_tx = av1_get_adjusted_tx_size(tx_size);
  const int width = tx_size_wide[adj_tx];
  const int height = tx_size_high[adj_tx];
  assert(eob <= width * height && scan[0] == 0);
  const int bhl = tx_size_high_log2[adj_tx];
  const int row_mask = height - 1;
  const int eob_th1 = (width * height) >> 3;
  const int eob_th2 = (width * height) >> 2;
  const int shift = av1_get_tx_scale(tx_size);
  const int64_t dist_rd_scale = (int64_t)1 << (2 * shift + RDDIV_BITS);
  const int *const base_cost = &txb_costs->base_cost[0][0];
  const int *const base_eob_cost = &txb_costs->base_eob_cost[0][0];
  const int *const lps_cost = &txb_costs->lps_cost[0][0];
  const int lit = av1_cost_literal(1);

  const int min_eob_cutoff = params->is_noise_pattern ? 8 : 5;
  int local_eob = eob;
  int local_rate = get_eob_cost_2d(eob, eob_cost_2d, txb_costs);
  int64_t local_dist_rd = 0;
  int local_si = eob - 1;

  // Stage 1: Initial EOB coefficient (si = eob - 1 >= 1, guaranteed AC).
  const int ci0 = scan[local_si];
  assert(ci0 > 0);
  const tran_low_t qc0 = qcoeff[ci0];
  assert(qc0 != 0);
  const int coeff_ctx0 = 1 + (local_si > eob_th1) + (local_si > eob_th2);
  tran_low_t final_abs_qc0 = 1;
  if ((unsigned)(qc0 + 1) <= 2U) {
    local_rate += base_eob_cost[coeff_ctx0 * 4] + lit;
    if (sharpness == 0 || eob > min_eob_cutoff) {
      const tran_low_t tqc0 = tcoeff[ci0];
      const tran_low_t dqc0 = dqcoeff[ci0];
      local_dist_rd =
          ((int64_t)dqc0 * (dqc0 - (int64_t)tqc0 * 2)) * dist_rd_scale;
    }
  } else {
    final_abs_qc0 = optimize_txb_2d_stage1_gt1_avx2(
        ci0, qc0, coeff_ctx0, bhl, shift, rdmult, qcoeff, dqcoeff, params,
        &local_rate, &local_dist_rd);
  }
  --local_si;

  // Stage 2: Sparse 2D EOB pass (skipped entirely when eob == 2).
  int local_nz_num = 1;
  int nz_ci0 = ci0;
  int nz_ci1 = 0;
  int nz_ci2 = 0;
  if (local_si >= 1) {
    const int off21_min_si = get_off21_min_si_2d(tx_size);
    const int8_t *const nz_map_ctx_offset = av1_nz_map_ctx_offset[tx_size];
    const uint32_t *const nb_lut = kNbLut2D[adj_tx];
    const int base_cost_21_0 = base_cost[21 * 8];
    int mag0 = AOMMIN(final_abs_qc0, 3);
    int mag1 = 0;
    uint64_t nb0 = get_nb_mask_2d_general_avx2(nb_lut, ci0, eob - 1, height,
                                               row_mask, bhl, iscan);
    uint64_t nb1 = 0;

    while (local_si >= 1) {
      const int ci = scan[local_si];
      const tran_low_t qc = qcoeff[ci];
      if (qc == 0) {
        if (local_si >= off21_min_si) {
          const int si_hi = local_si;
          assert(nz_map_ctx_offset[ci] == 21);
          --local_si;
          if (local_si >= off21_min_si && qcoeff[scan[local_si]] == 0) {
            --local_si;
            const int stop4 = off21_min_si + 3;
            while (local_si >= stop4) {
              const tran_low_t q0 = qcoeff[scan[local_si]];
              const tran_low_t q1 = qcoeff[scan[local_si - 1]];
              const tran_low_t q2 = qcoeff[scan[local_si - 2]];
              const tran_low_t q3 = qcoeff[scan[local_si - 3]];
              if ((q0 | q1 | q2 | q3) != 0) {
                if (q0 == 0) {
                  --local_si;
                  if (q1 == 0) {
                    --local_si;
                    if (q2 == 0) --local_si;
                  }
                }
                goto off21_run_done;
              }
              local_si -= 4;
            }
            while (local_si >= off21_min_si && qcoeff[scan[local_si]] == 0) {
              --local_si;
            }
          off21_run_done:;
          }
          const unsigned run_len = (unsigned)(si_hi - local_si);
          local_rate += (int)run_len * base_cost_21_0;
          if ((nb0 | nb1) != 0) {
            uint64_t m0 = nb0;
            uint64_t m1 = nb1;
            if (run_len < 64U) {
              const uint64_t rmask = ((uint64_t)1 << run_len) - 1U;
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
                local_rate +=
                    popcnt_small_u64(m0) *
                    (base_cost[(21 + ctx_delta0) * 8] - base_cost_21_0);
              } else {
                const int count0 = popcnt_small_u64(m0 & ~m1);
                const int count1 = popcnt_small_u64(m1 & ~m0);
                const int count_both = popcnt_small_u64(m0 & m1);
                const int ctx_delta0 = (mag0 + 1) >> 1;
                const int ctx_delta1 = (mag1 + 1) >> 1;
                const int ctx_delta_both = (mag0 + mag1 + 1) >> 1;
                local_rate +=
                    count0 *
                        (base_cost[(21 + ctx_delta0) * 8] - base_cost_21_0) +
                    count1 *
                        (base_cost[(21 + ctx_delta1) * 8] - base_cost_21_0) +
                    count_both *
                        (base_cost[(21 + ctx_delta_both) * 8] - base_cost_21_0);
              }
            }
          }
        } else {
          int zci = ci;
          for (;;) {
            const uint64_t nb_any = nb0 | nb1;
            if (!nb_any) {
              local_rate += base_cost[nz_map_ctx_offset[zci] * 8];
              --local_si;
              while (local_si >= 1) {
                zci = scan[local_si];
                if (qcoeff[zci] != 0) break;
                local_rate += base_cost[nz_map_ctx_offset[zci] * 8];
                --local_si;
              }
              break;
            }
            if (!(nb_any & 1U)) {
              const int tz = txb_ctz_u64(nb_any);
              const int si_hi_gap = local_si;
              const int stop = AOMMAX(1, local_si - tz + 1);
              local_rate += base_cost[nz_map_ctx_offset[zci] * 8];
              --local_si;
              while (local_si >= stop) {
                zci = scan[local_si];
                if (qcoeff[zci] != 0) goto non_off21_shift_done;
                local_rate += base_cost[nz_map_ctx_offset[zci] * 8];
                --local_si;
              }
              nb0 >>= si_hi_gap - local_si;
              nb1 >>= si_hi_gap - local_si;
              if (local_si < 1) break;
              zci = scan[local_si];
              if (qcoeff[zci] != 0) break;
              goto non_off21_eval_nb;
            non_off21_shift_done:
              nb0 >>= si_hi_gap - local_si;
              nb1 >>= si_hi_gap - local_si;
              break;
            }
          non_off21_eval_nb:;
            const int stats = ((nb0 & 1U) ? mag0 : 0) + ((nb1 & 1U) ? mag1 : 0);
            local_rate +=
                base_cost[(nz_map_ctx_offset[zci] + ((stats + 1) >> 1)) * 8];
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

      assert(local_si != local_eob - 1 && ci > 0);
      const int stats = ((nb0 & 1U) ? mag0 : 0) + ((nb1 & 1U) ? mag1 : 0);
      assert(stats <= 6);
      const int coeff_ctx = ((stats + 1) >> 1) + nz_map_ctx_offset[ci];
      const int coeff_ctx_new_eob =
          1 + (local_si > eob_th1) + (local_si > eob_th2);
      tran_low_t final_abs_qc = 1;
      int reset_eob = 0;

      if ((unsigned)(qc + 1) <= 2U ||
          (sharpness != 0 && local_si + 1 < min_eob_cutoff &&
           (unsigned)(qc + 2) <= 4U)) {
        const int new_eob = local_si + 1;
        const int abs_q = ((unsigned)(qc + 1) <= 2U) ? 1 : 2;
        const int *const bc = base_cost + coeff_ctx * 8;
        const int rate = bc[4 + abs_q];
        if (sharpness != 0 && new_eob < min_eob_cutoff) {
          local_rate += rate;
          final_abs_qc = abs_q;
          goto update_nb_gen;
        }
        assert(abs_q == 1);
        const int64_t tqc2 = (int64_t)tcoeff[ci] * 2;
        const tran_low_t dqc = dqcoeff[ci];
        const int64_t dist_rd = ((int64_t)dqc * (dqc - tqc2)) * dist_rd_scale;
        const int rate_low = bc[0];
        int64_t best_minus_ld =
            rdcost_scaled_avx2(rdmult, local_rate + rate, dist_rd);
        int lowered = 0;
        if (sharpness == 0) {
          const int64_t r_low =
              rdcost_scaled_avx2(rdmult, local_rate + rate_low, 0);
          if (r_low < best_minus_ld) {
            best_minus_ld = r_low;
            lowered = 1;
          }
        }
        const int rate_coeff_eob =
            get_eob_cost_2d(new_eob, eob_cost_2d, txb_costs) +
            base_eob_cost[coeff_ctx_new_eob * 4] + lit;
        const int64_t rd_new_eob =
            rdcost_scaled_avx2(rdmult, rate_coeff_eob, dist_rd);
        if (rd_new_eob < best_minus_ld + local_dist_rd) {
          qcoeff[nz_ci0] = 0;
          dqcoeff[nz_ci0] = 0;
          if (mag1) {
            qcoeff[nz_ci1] = 0;
            dqcoeff[nz_ci1] = 0;
          }
          local_eob = new_eob;
          reset_eob = 1;
          local_rate = rate_coeff_eob;
          local_dist_rd = dist_rd;
          goto update_nb_gen;
        }
        if (lowered) {
          qcoeff[ci] = 0;
          dqcoeff[ci] = 0;
          local_rate += rate_low;
          nb0 >>= 1;
          nb1 >>= 1;
          --local_si;
          continue;
        }
        local_rate += rate;
        local_dist_rd += dist_rd;
        goto update_nb_gen;
      }

      {
        // mag1 != 0 iff two nonzeros are tracked (local_nz_num == 2).
        Txb2dStage2Gt1State st = {
          .local_eob = local_eob,
          .local_rate = local_rate,
          .local_dist_rd = local_dist_rd,
          .final_abs_qc = 0,
        };
        reset_eob = optimize_txb_2d_stage2_gt1_avx2(
            local_si, ci, qc, coeff_ctx, coeff_ctx_new_eob, bhl, shift,
            min_eob_cutoff, nz_ci0, nz_ci1, mag1, rdmult, qcoeff, dqcoeff,
            params, &st);
        local_eob = st.local_eob;
        local_rate = st.local_rate;
        local_dist_rd = st.local_dist_rd;
        final_abs_qc = st.final_abs_qc;
      }

    update_nb_gen:;
      if (reset_eob || !mag1) {
        const uint64_t new_nb = get_nb_mask_2d_general_avx2(
            nb_lut, ci, local_si, height, row_mask, bhl, iscan);
        const int new_mag = AOMMIN(final_abs_qc, 3);
        if (reset_eob) {
          nz_ci0 = ci;
          mag0 = new_mag;
          nb0 = new_nb;
          nb1 = 0;
          mag1 = 0;
        } else {
          nz_ci1 = ci;
          mag1 = new_mag;
          nb0 >>= 1;
          nb1 = new_nb;
        }
        --local_si;
      } else {
        nz_ci2 = ci;
        local_nz_num = 3;
        --local_si;
        break;
      }
    }
    if (local_nz_num != 3) local_nz_num = mag1 ? 2 : 1;
  }

  if (local_si == 0 && local_nz_num <= 2) {
    return finish_txb_2d_dc_and_skip_avx2(
        local_eob, local_rate, local_dist_rd, local_nz_num, nz_ci0, nz_ci1, bhl,
        shift, rdmult, qcoeff, dqcoeff, params);
  }
  assert(local_nz_num == 3);
  int cul_ac = abs(qcoeff[nz_ci0]) + abs(qcoeff[nz_ci1]) + abs(qcoeff[nz_ci2]);
  if (local_si >= 1) {
    const uint64_t simple_res = optimize_txb_simple_2d_core_avx2(
        local_si, local_eob, tx_size, rdmult, params->dequant[1], sharpness,
        scan, iscan, base_cost, lps_cost, tcoeff, qcoeff, dqcoeff);
    local_rate += (int)(uint32_t)simple_res;
    cul_ac += (int)(uint32_t)(simple_res >> 32);
  }
  finish_txb_2d_dc_simple_avx2(local_rate, cul_ac, height, shift, rdmult,
                               qcoeff, dqcoeff, params);
  return local_eob;
}

// Full 2D trellis optimization offload for eob >= 2 without qmatrix/iqmatrix.
// Dispatch directly to per-size out-of-line kernels so 4x4/8x8 fast paths do
// not pay the stack and register overhead of the general path.
int av1_optimize_txb_2d_avx2(int eob, int64_t rdmult, tran_low_t *const qcoeff,
                             tran_low_t *const dqcoeff,
                             OptimizeTxb2dParams *const params,
                             TX_SIZE tx_size) {
  assert(eob >= 2 && tx_size < TX_SIZES_ALL && qcoeff != NULL &&
         dqcoeff != NULL && qcoeff != dqcoeff && params != NULL);
  assert(params->dc_sign_ctx < DC_SIGN_CONTEXTS);
  assert(params->txb_skip_ctx < TXB_SKIP_CONTEXTS);
  assert(params->sharpness <= 7);
  // Direct callers and unit tests may invoke av1_optimize_txb_2d_avx2()
  // directly; av1_optimize_txb_multi() already handles this fast path before
  // RTCD dispatch.
  if (params->sharpness != 0 && eob <= 5) {
    const int16_t *const scan = params->scan_order->scan;
    const int si_last = eob - 1;
    const int ci = scan[si_last];
    const tran_low_t qc = qcoeff[ci];
    assert(qc != 0);
    if (can_optimize_txb_2d_fast_core(scan, qcoeff, si_last - 1)) {
      const tran_low_t abs_qc = abs(qc);
      const LV_MAP_COEFF_COST *const txb_costs = params->txb_costs;
      const int bhl = get_txb_bhl(tx_size);
      const int width = get_txb_wide(tx_size);
      const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, si_last);
      int accu_rate = get_eob_cost_2d(eob, params->eob_cost_2d, txb_costs);
      tran_low_t last_abs_qc = abs_qc;
      if (abs_qc >= 2) {
        const int shift = av1_get_tx_scale(tx_size);
        int64_t dummy_dist_rd = 0;
        last_abs_qc = optimize_txb_2d_stage1_gt1_avx2(
            ci, qc, coeff_ctx, bhl, shift, rdmult, qcoeff, dqcoeff, params,
            &accu_rate, &dummy_dist_rd);
      } else {
        assert(abs_qc == 1);
        accu_rate +=
            txb_costs->base_eob_cost[coeff_ctx][0] + av1_cost_literal(1);
      }
      const int ok = optimize_txb_2d_fast_core(
          tx_size, txb_costs, scan, qcoeff, si_last - 1, ci, last_abs_qc,
          params->dc_sign_ctx, &accu_rate, &params->txb_entropy_ctx);
      assert(ok);
      (void)ok;
      params->rate_cost = accu_rate;
      return eob;
    }
  }
  if (tx_size == TX_8X8) {
    return optimize_txb_2d_8x8_avx2(eob, rdmult, qcoeff, dqcoeff, params);
  }
  if (tx_size == TX_4X4) {
    return optimize_txb_2d_4x4_avx2(eob, rdmult, qcoeff, dqcoeff, params);
  }
  return optimize_txb_2d_general_avx2(eob, rdmult, qcoeff, dqcoeff, params,
                                      tx_size);
}
