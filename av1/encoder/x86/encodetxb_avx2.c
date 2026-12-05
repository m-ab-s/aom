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
