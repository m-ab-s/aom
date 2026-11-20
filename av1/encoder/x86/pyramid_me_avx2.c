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
#include <immintrin.h>
#include <limits.h>
#include <string.h>

#include "config/av1_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_dsp/x86/synonyms.h"
#include "aom_dsp/x86/synonyms_avx2.h"
#include "aom_ports/bitops.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/pyramid_me.h"

// Returns mv moved by offset columns. The fields are set separately, as adding
// to the packed int_mv wraps for a negative mv.
static AOM_FORCE_INLINE int_mv offset_mv_col(int_mv mv, int offset) {
  mv.as_fullmv.col = (int16_t)(mv.as_fullmv.col + offset);
  return mv;
}

// Returns whether a lane of sads outside ignore_mask is capped at 0xFFFF.
static AOM_FORCE_INLINE int has_capped_lane(__m128i sads, __m128i ignore_mask) {
  const __m128i capped = _mm_cmpeq_epi16(sads, _mm_set1_epi16(-1));
  return !_mm_testc_si128(ignore_mask, capped);
}

// Returns a mask with the first n 32-bit lanes set.
static AOM_FORCE_INLINE __m256i first_lanes_avx2(int n) {
  return _mm256_cmpgt_epi32(_mm256_set1_epi32(n),
                            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

// Returns the lane of the lowest value of v, the first one on a tie, and sets
// *min_val to that value.
static AOM_FORCE_INLINE int min_lane_avx2(__m256i v, int *min_val) {
  const __m256i v1 = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
  const __m256i min1 = _mm256_min_epi32(v, v1);
  const __m256i v2 = _mm256_shuffle_epi32(min1, _MM_SHUFFLE(1, 0, 3, 2));
  const __m256i min2 = _mm256_min_epi32(min1, v2);
  const __m128i min3 = _mm_min_epi32(_mm256_castsi256_si128(min2),
                                     _mm256_extracti128_si256(min2, 1));
  *min_val = _mm_cvtsi128_si32(min3);
  const __m256i cmp = _mm256_cmpeq_epi32(v, _mm256_set1_epi32(*min_val));
  const int mask_cmp = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
  return get_msb(mask_cmp & -mask_cmp);
}

// Finds the lowest cost of eight horizontally adjacent positions, the first one
// on a tie, and updates *best_sad and *best_mv if it is lower than *best_sad.
// v_sad holds the cost of position i in lane i: the SAD, plus the MV cost when
// the MV cost is on. Only the first search_index lanes are positions. mv is the
// MV of lane 0.
static AOM_FORCE_INLINE void update_best_sad_avx2(__m256i v_sad,
                                                  int search_index,
                                                  int *best_sad,
                                                  int_mv *best_mv, int_mv mv) {
  if (search_index < 8) {
    v_sad = _mm256_blendv_epi8(_mm256_set1_epi32(INT_MAX), v_sad,
                               first_lanes_avx2(search_index));
  }

  int min_sad;
  const int min_idx = min_lane_avx2(v_sad, &min_sad);
  if (min_sad < *best_sad) {
    *best_sad = min_sad;
    *best_mv = offset_mv_col(mv, min_idx);
  }
}

// Returns the lanes of v_sad below best_sad, as a bit mask.
static AOM_FORCE_INLINE int lanes_below_avx2(__m256i v_sad, int best_sad) {
  return _mm256_movemask_ps(_mm256_castsi256_ps(
      _mm256_cmpgt_epi32(_mm256_set1_epi32(best_sad), v_sad)));
}

// AVX2 version of pme_col_cost() for columns col0 to col0 + 7 of the row of
// pme_row, the cost of column col0 + i in lane i. Lanes not set in valid get 0,
// and their costs are not read.
static AOM_FORCE_INLINE __m256i
pme_row_col_costs_avx2(const PmeMvCost *mv_cost, const PmeRowCost *pme_row,
                       int col0, __m256i valid) {
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256i dcol = _mm256_slli_epi32(
      _mm256_add_epi32(
          _mm256_set1_epi32(col0 - mv_cost->params.full_ref_mv.col), lane),
      3);
  const __m256i col_rate = _mm256_mask_i32gather_epi32(
      _mm256_setzero_si256(), mv_cost->params.mvcost[1], dcol, valid, 4);
  const __m256i joint =
      _mm256_blendv_epi8(_mm256_set1_epi32(pme_row->joint_cnz),
                         _mm256_set1_epi32(pme_row->joint_c0),
                         _mm256_cmpeq_epi32(dcol, _mm256_setzero_si256()));
  const __m256i rate = _mm256_add_epi32(
      _mm256_add_epi32(joint, _mm256_set1_epi32(pme_row->rate_row)), col_rate);
  // The product is rounded as unsigned, as in pme_col_cost().
  const __m256i cost = _mm256_srli_epi32(
      _mm256_add_epi32(
          _mm256_mullo_epi32(rate,
                             _mm256_set1_epi32(mv_cost->params.sad_per_bit)),
          _mm256_set1_epi32((1 << AV1_PROB_COST_SHIFT) >> 1)),
      AV1_PROB_COST_SHIFT);
  return _mm256_and_si256(cost, valid);
}

// Returns the MV costs of the eight horizontally adjacent positions starting at
// mv, the cost of position i in lane i. Lanes at or beyond search_index are not
// positions and get 0.
static AOM_FORCE_INLINE __m256i pme_col_costs_avx2(const PmeMvCost *mv_cost,
                                                   int_mv mv,
                                                   int search_index) {
  const PmeRowCost pme_row = pme_row_cost(mv_cost, mv.as_fullmv.row);
  return pme_row_col_costs_avx2(mv_cost, &pme_row, mv.as_fullmv.col,
                                first_lanes_avx2(search_index));
}

// Computes the SADs of the four 8x8 blocks and of the 16x16 block at
// search_index horizontally adjacent positions, and keeps the best position of
// each block on SAD plus MV cost.
// best_8x8: the four 8x8 blocks, top-left, top-right, bottom-left and
//           bottom-right.
// best_16x16: the 16x16 block.
// cur_src, cur_ref: top-left pixel of the source block, and of the reference
//                   at the first position, whose MV is mv.
// start_pos: row of sad16x16_arr that gets the 16x16 SADs, column i for
//            position i.
// skip_row: if set, only the even rows are summed and the SADs are doubled.
// v_cost: the MV costs of the positions, computed on first use, when
//         *have_cost is 0, and shared by the 16x16 blocks of the call.
// Reads 24 bytes of each reference row.
static inline void sad_calc_8x8_16x16_core_avx2(
    MvStats *best_8x8, MvStats *best_16x16, const uint8_t *cur_src,
    int src_stride, const uint8_t *cur_ref, int ref_stride, int_mv mv,
    int start_pos, int sad16x16_arr[16][8], int search_index, int skip_row,
    const PmeMvCost *mv_cost, __m256i *v_cost, int *have_cost) {
  assert(search_index >= 1 && search_index <= 8);
  const int skip = skip_row ? 1 : 0;
  const int iters = 8 >> skip;
  const int s_adv = src_stride << skip;
  const int r_adv = ref_stride << skip;
  const uint8_t *sp = cur_src;
  const uint8_t *rp = cur_ref;
  __m256i zero_256 = _mm256_setzero_si256();
  // 16-bit SADs of 8 positions: the low half for the top 8x8 block and the high
  // half for the bottom one. accum_02 is the left column of 8x8 blocks and
  // accum_13 the right one.
  __m256i accum_02 = zero_256;
  __m256i accum_13 = zero_256;

  // Each register holds row y of the top 8x8 blocks in the low half and row
  // y + 8 of the bottom 8x8 blocks in the high half.
  for (int i = 0; i < iters; i++) {
    const __m128i s01 = _mm_loadu_si128((const __m128i *)sp);
    const __m128i s23 = _mm_loadu_si128((const __m128i *)(sp + 8 * src_stride));
    const __m128i r0 = _mm_loadu_si128((const __m128i *)rp);
    const __m128i r1 = _mm_loadu_si128((const __m128i *)(rp + 8));
    const __m128i r2 = _mm_loadu_si128((const __m128i *)(rp + 8 * ref_stride));
    const __m128i r3 =
        _mm_loadu_si128((const __m128i *)(rp + 8 * ref_stride + 8));
    const __m256i s0123 = yy_set_m128i(s23, s01);
    const __m256i rv02 = yy_set_m128i(r2, r0);
    const __m256i rv13 = yy_set_m128i(r3, r1);
    // Each call adds the SADs of 4 source pixels at 8 positions. Selectors 0,
    // 45, 18 and 63 compare source pixels 0-3, 4-7, 8-11 and 12-15 with the
    // reference from pixel 0, 4, 8 and 12. The first two give the left 8x8
    // block and the last two the right one.
    accum_02 = _mm256_adds_epu16(accum_02, _mm256_mpsadbw_epu8(rv02, s0123, 0));
    accum_02 =
        _mm256_adds_epu16(accum_02, _mm256_mpsadbw_epu8(rv02, s0123, 45));
    accum_13 =
        _mm256_adds_epu16(accum_13, _mm256_mpsadbw_epu8(rv13, s0123, 18));
    accum_13 =
        _mm256_adds_epu16(accum_13, _mm256_mpsadbw_epu8(rv13, s0123, 63));
    sp += s_adv;
    rp += r_adv;
  }

  // 16-bit SADs of each 8x8 block at the 8 positions, position i in lane i.
  const __m128i sad_tl = _mm256_castsi256_si128(accum_02);
  const __m128i sad_tr = _mm256_castsi256_si128(accum_13);
  const __m128i sad_bl = _mm256_extracti128_si256(accum_02, 1);
  const __m128i sad_br = _mm256_extracti128_si256(accum_13, 1);

  // 16x16 = sum of the four quadrants, accumulated in 16 bits (max 65280).
  const __m128i sad_16x16 = _mm_add_epi16(_mm_add_epi16(sad_tl, sad_tr),
                                          _mm_add_epi16(sad_bl, sad_br));

  _mm256_storeu_si256(
      (__m256i *)sad16x16_arr[start_pos],
      _mm256_slli_epi32(_mm256_cvtepu16_epi32(sad_16x16), skip));

  if (mv_cost->params.mv_cost_type != MV_COST_ENTROPY) {
    // Pure-SAD selection: take the lowest SAD and its lowest-index position.
    // Lanes at or beyond search_index are masked off with a 0xFFFF sentinel.
    __m128i oob = _mm_setzero_si128();
    if (search_index < 8) {
      const __m128i lane_idx = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
      const __m128i in_range =
          _mm_cmpgt_epi16(_mm_set1_epi16((int16_t)search_index), lane_idx);
      oob = _mm_andnot_si128(in_range, _mm_set1_epi16(-1));
    }

    const __m128i mp_tl = _mm_minpos_epu16(_mm_or_si128(sad_tl, oob));
    const __m128i mp_tr = _mm_minpos_epu16(_mm_or_si128(sad_tr, oob));
    const __m128i mp_bl = _mm_minpos_epu16(_mm_or_si128(sad_bl, oob));
    const __m128i mp_br = _mm_minpos_epu16(_mm_or_si128(sad_br, oob));

    // Gather the four (min, pos) pairs, in best_8x8[] order.
    const __m128i mp_t = _mm_unpacklo_epi16(mp_tl, mp_tr);
    const __m128i mp_b = _mm_unpacklo_epi16(mp_bl, mp_br);
    const __m128i mp_all = _mm_unpacklo_epi32(mp_t, mp_b);
    const __m128i cand_sad =
        _mm_slli_epi32(_mm_unpacklo_epi16(mp_all, _mm_setzero_si128()), skip);
    const __m128i cand_pos = _mm_unpackhi_epi16(mp_all, _mm_setzero_si128());

    // int_mv packs lo16 = row, hi16 = col, so the lane position adds into
    // the high half.
    const __m128i mv_vec = _mm_set1_epi32((int)mv.as_int);
    const __m128i cand_mv = _mm_add_epi16(mv_vec, _mm_slli_epi32(cand_pos, 16));

    // Update all four 8x8 bests at once. Each MvStats is an (mv, sad) pair, so
    // a vector holds two of them; the SAD lane comparison selects both lanes.
    const __m128i cand_01 = _mm_unpacklo_epi32(cand_mv, cand_sad);
    const __m128i cand_23 = _mm_unpackhi_epi32(cand_mv, cand_sad);
    const __m128i cur_01 = _mm_loadu_si128((const __m128i *)&best_8x8[0]);
    const __m128i cur_23 = _mm_loadu_si128((const __m128i *)&best_8x8[2]);
    const __m128i improved_01 = _mm_shuffle_epi32(
        _mm_cmplt_epi32(cand_01, cur_01), _MM_SHUFFLE(3, 3, 1, 1));
    const __m128i improved_23 = _mm_shuffle_epi32(
        _mm_cmplt_epi32(cand_23, cur_23), _MM_SHUFFLE(3, 3, 1, 1));
    _mm_storeu_si128((__m128i *)&best_8x8[0],
                     _mm_blendv_epi8(cur_01, cand_01, improved_01));
    _mm_storeu_si128((__m128i *)&best_8x8[2],
                     _mm_blendv_epi8(cur_23, cand_23, improved_23));

    const __m128i mp_16x16 = _mm_minpos_epu16(_mm_or_si128(sad_16x16, oob));
    const int min_16x16 = _mm_extract_epi16(mp_16x16, 0) << skip;
    if (min_16x16 < best_16x16->cost) {
      best_16x16->cost = min_16x16;
      best_16x16->mv = offset_mv_col(mv, _mm_extract_epi16(mp_16x16, 1));
    }
    return;
  }

  // Selection on SAD plus MV cost is done in 32 bits, as it can exceed 16 bits.
  // Lanes are in best_8x8[] order: TL, TR, BL, BR.
  const __m256i v_sad[5] = {
    _mm256_slli_epi32(_mm256_cvtepu16_epi32(sad_tl), skip),
    _mm256_slli_epi32(_mm256_cvtepu16_epi32(sad_tr), skip),
    _mm256_slli_epi32(_mm256_cvtepu16_epi32(sad_bl), skip),
    _mm256_slli_epi32(_mm256_cvtepu16_epi32(sad_br), skip),
    _mm256_slli_epi32(_mm256_cvtepu16_epi32(sad_16x16), skip)
  };
  MvStats *const best[5] = { &best_8x8[0], &best_8x8[1], &best_8x8[2],
                             &best_8x8[3], best_16x16 };
  // The MV cost is never negative, so only a lane whose SAD alone beats the
  // running best can win.
  int below = 0;
  for (int i = 0; i < 5; i++)
    below |= lanes_below_avx2(v_sad[i], best[i]->cost);
  // Lanes at or beyond search_index are not positions.
  below &= (1 << search_index) - 1;
  if (!below) return;
  if (!*have_cost) {
    *v_cost = pme_col_costs_avx2(mv_cost, mv, search_index);
    *have_cost = 1;
  }
  for (int i = 0; i < 5; i++) {
    update_best_sad_avx2(_mm256_add_epi32(v_sad[i], *v_cost), search_index,
                         &best[i]->cost, &best[i]->mv, mv);
  }
}

// Updates the best of block *best with the cost sad plus the MV cost of mv,
// which is computed once, on first use, into *mv_cost_val (-1 before).
static AOM_FORCE_INLINE void update_best_one(MvStats *best, int sad, int_mv mv,
                                             const PmeMvCost *mv_cost,
                                             int *mv_cost_val) {
  // The MV cost is never negative.
  if (sad >= best->cost) return;
  if (*mv_cost_val < 0) *mv_cost_val = cand_mv_cost(mv_cost, mv.as_fullmv);
  if (sad + *mv_cost_val < best->cost) {
    best->cost = sad + *mv_cost_val;
    best->mv = mv;
  }
}

// As sad_calc_8x8_16x16_core_avx2(), for search_index 1, with the MV cost in
// *mv_cost_val as in update_best_one(). Reads 16 bytes of each reference row.
static AOM_FORCE_INLINE void sad_calc_8x8_16x16_one_avx2(
    MvStats *best_8x8, MvStats *best_16x16, const uint8_t *cur_src,
    int src_stride, const uint8_t *cur_ref, int ref_stride, int_mv mv,
    int start_pos, int sad16x16_arr[16][8], int skip_row,
    const PmeMvCost *mv_cost, int *mv_cost_val) {
  const int skip = skip_row ? 1 : 0;
  const int iters = 8 >> skip;
  const int s_adv = src_stride << skip;
  const int r_adv = ref_stride << skip;
  // Row y of the top 8x8 blocks in the low half and row y + 8 of the bottom
  // ones in the high half. The 64-bit lanes get the SADs of the top-left,
  // top-right, bottom-left and bottom-right 8x8 blocks.
  __m256i sad = _mm256_setzero_si256();
  for (int i = 0; i < iters; i++) {
    const __m256i s = yy_loadu2_128(cur_src + 8 * src_stride + i * s_adv,
                                    cur_src + i * s_adv);
    const __m256i r = yy_loadu2_128(cur_ref + 8 * ref_stride + i * r_adv,
                                    cur_ref + i * r_adv);
    sad = _mm256_add_epi64(sad, _mm256_sad_epu8(s, r));
  }
  sad = _mm256_slli_epi64(sad, skip);
  const __m128i sad_t = _mm256_castsi256_si128(sad);
  const __m128i sad_b = _mm256_extracti128_si256(sad, 1);
  const int sad8x8[4] = { _mm_cvtsi128_si32(sad_t), _mm_extract_epi32(sad_t, 2),
                          _mm_cvtsi128_si32(sad_b),
                          _mm_extract_epi32(sad_b, 2) };
  const int sad16x16 = sad8x8[0] + sad8x8[1] + sad8x8[2] + sad8x8[3];
  sad16x16_arr[start_pos][0] = sad16x16;
  for (int b = 0; b < 4; b++) {
    update_best_one(&best_8x8[b], sad8x8[b], mv, mv_cost, mv_cost_val);
  }
  update_best_one(best_16x16, sad16x16, mv, mv_cost, mv_cost_val);
}

// AVX2 version of av1_pme_sad_calc_8x8_16x16_c(): runs
// sad_calc_8x8_16x16_core_avx2() on each 16x16 block of the 64x64 block.
void av1_pme_sad_calc_8x8_16x16_avx2(MvStats *best_b8, MvStats *best_b16,
                                     const uint8_t *src, int src_stride,
                                     const uint8_t *ref, int ref_stride,
                                     int_mv mv, int sad16x16_arr[16][8],
                                     int search_index, int skip_row,
                                     const PmeMvCost *mv_cost) {
  static const char offsets[16] = { 0, 1, 4,  5,  2,  3,  6,  7,
                                    8, 9, 12, 13, 10, 11, 14, 15 };
  assert(mv_cost != NULL);
  if (search_index == 1) {
    int mv_cost_val = -1;
    for (int y = 0; y < 4; y++) {
      for (int x = 0; x < 4; x++) {
        const int start_pos = offsets[4 * y + x];
        sad_calc_8x8_16x16_one_avx2(
            best_b8 + 4 * start_pos, best_b16 + start_pos,
            src + 16 * y * src_stride + 16 * x, src_stride,
            ref + 16 * y * ref_stride + 16 * x, ref_stride, mv, start_pos,
            sad16x16_arr, skip_row, mv_cost, &mv_cost_val);
      }
    }
    return;
  }
  // All the 16x16 blocks share mv and search_index, so the MV costs too.
  __m256i v_cost = _mm256_setzero_si256();
  int have_cost = 0;
  for (int y = 0; y < 4; y++) {
    for (int x = 0; x < 4; x++) {
      const int start_pos = offsets[4 * y + x];
      sad_calc_8x8_16x16_core_avx2(
          best_b8 + 4 * start_pos, best_b16 + start_pos,
          src + 16 * y * src_stride + 16 * x, src_stride,
          ref + 16 * y * ref_stride + 16 * x, ref_stride, mv, start_pos,
          sad16x16_arr, search_index, skip_row, mv_cost, &v_cost, &have_cost);
    }
  }
}

// AVX2 version of av1_pme_sad_calc_32x32_64x64_core_c(). Each register holds
// the SADs of the 8 positions, position i in lane i.
void av1_pme_sad_calc_32x32_64x64_core_avx2(MvStats *best_32x32,
                                            MvStats *best_64x64, int_mv mv,
                                            const int sad16x16_arr[16][8],
                                            int search_index,
                                            const PmeMvCost *mv_cost) {
  assert(mv_cost != NULL);
  assert(search_index >= 1 && search_index <= 8);
  __m256i v_sad0 = _mm256_add_epi32(
      _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)sad16x16_arr[0]),
                       _mm256_loadu_si256((const __m256i *)sad16x16_arr[1])),
      _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)sad16x16_arr[2]),
                       _mm256_loadu_si256((const __m256i *)sad16x16_arr[3])));

  __m256i v_sad1 = _mm256_add_epi32(
      _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)sad16x16_arr[4]),
                       _mm256_loadu_si256((const __m256i *)sad16x16_arr[5])),
      _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)sad16x16_arr[6]),
                       _mm256_loadu_si256((const __m256i *)sad16x16_arr[7])));

  __m256i v_sad2 = _mm256_add_epi32(
      _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)sad16x16_arr[8]),
                       _mm256_loadu_si256((const __m256i *)sad16x16_arr[9])),
      _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)sad16x16_arr[10]),
                       _mm256_loadu_si256((const __m256i *)sad16x16_arr[11])));

  __m256i v_sad3 = _mm256_add_epi32(
      _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)sad16x16_arr[12]),
                       _mm256_loadu_si256((const __m256i *)sad16x16_arr[13])),
      _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)sad16x16_arr[14]),
                       _mm256_loadu_si256((const __m256i *)sad16x16_arr[15])));

  const __m256i v_sad[5] = { v_sad0, v_sad1, v_sad2, v_sad3,
                             _mm256_add_epi32(
                                 _mm256_add_epi32(v_sad0, v_sad1),
                                 _mm256_add_epi32(v_sad2, v_sad3)) };
  MvStats *const best[5] = { &best_32x32[0], &best_32x32[1], &best_32x32[2],
                             &best_32x32[3], best_64x64 };
  // The MV cost is never negative, so only a block with a lane whose SAD alone
  // beats its running best can change. Lanes at or beyond search_index are not
  // positions.
  int below[5];
  int any_below = 0;
  for (int i = 0; i < 5; i++) {
    below[i] =
        lanes_below_avx2(v_sad[i], best[i]->cost) & ((1 << search_index) - 1);
    any_below |= below[i];
  }
  if (!any_below) return;
  const __m256i v_cost = mv_cost->params.mv_cost_type == MV_COST_ENTROPY
                             ? pme_col_costs_avx2(mv_cost, mv, search_index)
                             : _mm256_setzero_si256();
  for (int i = 0; i < 5; i++) {
    if (below[i]) {
      update_best_sad_avx2(_mm256_add_epi32(v_sad[i], v_cost), search_index,
                           &best[i]->cost, &best[i]->mv, mv);
    }
  }
}

// Adds the SADs of 16 source pixels at 8 horizontally adjacent positions, in
// each 128-bit half separately. The 16 pixels of src_reg are split in four
// groups of 4: group k is compared with the reference from pixel 4 * k, so
// ref_reg_0 holds the reference from the first position and ref_reg_1 the
// reference from 8 pixels later. sad_sum_k gets the SADs of group k, position i
// in lane i. The sums saturate at 16 bits.
static AOM_FORCE_INLINE void calc_sad_4_avx2(
    __m256i ref_reg_0, __m256i ref_reg_1, __m256i src_reg, __m256i *sad_sum_0,
    __m256i *sad_sum_1, __m256i *sad_sum_2, __m256i *sad_sum_3) {
  *sad_sum_0 =
      _mm256_adds_epu16(*sad_sum_0, _mm256_mpsadbw_epu8(ref_reg_0, src_reg, 0));
  *sad_sum_1 = _mm256_adds_epu16(*sad_sum_1,
                                 _mm256_mpsadbw_epu8(ref_reg_0, src_reg, 45));
  *sad_sum_2 = _mm256_adds_epu16(*sad_sum_2,
                                 _mm256_mpsadbw_epu8(ref_reg_1, src_reg, 18));
  *sad_sum_3 = _mm256_adds_epu16(*sad_sum_3,
                                 _mm256_mpsadbw_epu8(ref_reg_1, src_reg, 63));
}

// As calc_sad_4_avx2(), for the first three groups of 4 pixels only.
static AOM_FORCE_INLINE void calc_sad_3_avx2(__m256i ref_reg_0,
                                             __m256i ref_reg_1, __m256i src_reg,
                                             __m256i *sad_sum_0,
                                             __m256i *sad_sum_1,
                                             __m256i *sad_sum_2) {
  *sad_sum_0 =
      _mm256_adds_epu16(*sad_sum_0, _mm256_mpsadbw_epu8(ref_reg_0, src_reg, 0));
  *sad_sum_1 = _mm256_adds_epu16(*sad_sum_1,
                                 _mm256_mpsadbw_epu8(ref_reg_0, src_reg, 45));
  *sad_sum_2 = _mm256_adds_epu16(*sad_sum_2,
                                 _mm256_mpsadbw_epu8(ref_reg_1, src_reg, 18));
}

// Rebuilds the exact 32-bit SADs of 8 positions by adding, in 32 bits, both
// 128-bit lanes of the saturating 16-bit accumulators sad_sum_0 and sad_sum_1.
static AOM_FORCE_INLINE void resolve_sad_overflow_8_avx2(__m256i sad_sum_0,
                                                         __m256i sad_sum_1,
                                                         __m128i *sad_128b_lo,
                                                         __m128i *sad_128b_hi) {
  __m128i u0_lo = _mm_unpacklo_epi16(_mm256_castsi256_si128(sad_sum_0),
                                     _mm_setzero_si128());
  __m128i u0_hi = _mm_unpackhi_epi16(_mm256_castsi256_si128(sad_sum_0),
                                     _mm_setzero_si128());
  __m128i u1_lo = _mm_unpacklo_epi16(_mm256_castsi256_si128(sad_sum_1),
                                     _mm_setzero_si128());
  __m128i u1_hi = _mm_unpackhi_epi16(_mm256_castsi256_si128(sad_sum_1),
                                     _mm_setzero_si128());
  __m128i u2_lo = _mm_unpacklo_epi16(_mm256_extracti128_si256(sad_sum_0, 1),
                                     _mm_setzero_si128());
  __m128i u2_hi = _mm_unpackhi_epi16(_mm256_extracti128_si256(sad_sum_0, 1),
                                     _mm_setzero_si128());
  __m128i u3_lo = _mm_unpacklo_epi16(_mm256_extracti128_si256(sad_sum_1, 1),
                                     _mm_setzero_si128());
  __m128i u3_hi = _mm_unpackhi_epi16(_mm256_extracti128_si256(sad_sum_1, 1),
                                     _mm_setzero_si128());

  *sad_128b_lo =
      _mm_add_epi32(_mm_add_epi32(u0_lo, u1_lo), _mm_add_epi32(u2_lo, u3_lo));
  *sad_128b_hi =
      _mm_add_epi32(_mm_add_epi32(u0_hi, u1_hi), _mm_add_epi32(u2_hi, u3_hi));
}

// Rebuilds the exact 32-bit SADs of 8 positions from four saturating 16-bit
// accumulators, adding both 128-bit halves: sum_lo gets positions 0-3 and
// sum_hi positions 4-7. Used when the 16-bit sum of the accumulators saturated
// (block SAD >= 65535). Exact only while each accumulator has not saturated:
// each row adds at most 4 * 255 = 1020 to a lane, so block_height must be at
// most 64 (64 * 1020 = 65280).
static AOM_FORCE_INLINE void resolve_sad_overflow_0_3_avx2(
    __m256i sad_sum_0, __m256i sad_sum_1, __m256i sad_sum_2, __m256i sad_sum_3,
    __m128i *sum_lo, __m128i *sum_hi) {
  __m256i t0 = _mm256_add_epi32(
      _mm256_add_epi32(
          _mm256_unpacklo_epi16(sad_sum_0, _mm256_setzero_si256()),
          _mm256_unpacklo_epi16(sad_sum_1, _mm256_setzero_si256())),
      _mm256_add_epi32(
          _mm256_unpacklo_epi16(sad_sum_2, _mm256_setzero_si256()),
          _mm256_unpacklo_epi16(sad_sum_3, _mm256_setzero_si256())));
  __m256i t1 = _mm256_add_epi32(
      _mm256_add_epi32(
          _mm256_unpackhi_epi16(sad_sum_0, _mm256_setzero_si256()),
          _mm256_unpackhi_epi16(sad_sum_1, _mm256_setzero_si256())),
      _mm256_add_epi32(
          _mm256_unpackhi_epi16(sad_sum_2, _mm256_setzero_si256()),
          _mm256_unpackhi_epi16(sad_sum_3, _mm256_setzero_si256())));
  *sum_lo = _mm_add_epi32(_mm256_castsi256_si128(t0),
                          _mm256_extracti128_si256(t0, 1));
  *sum_hi = _mm_add_epi32(_mm256_castsi256_si128(t1),
                          _mm256_extracti128_si256(t1, 1));
}

// As resolve_sad_overflow_0_3_avx2(), for the four 128-bit accumulators of
// pixels 32 and up of widths 40 and 48.
static AOM_FORCE_INLINE void resolve_sad_overflow_right_avx2(
    __m128i sad_right_0, __m128i sad_right_1, __m128i sad_right_2,
    __m128i sad_right_3, __m128i *sum_lo, __m128i *sum_hi) {
  __m128i u4_lo = _mm_unpacklo_epi16(sad_right_0, _mm_setzero_si128());
  __m128i u4_hi = _mm_unpackhi_epi16(sad_right_0, _mm_setzero_si128());
  __m128i u5_lo = _mm_unpacklo_epi16(sad_right_1, _mm_setzero_si128());
  __m128i u5_hi = _mm_unpackhi_epi16(sad_right_1, _mm_setzero_si128());
  __m128i u6_lo = _mm_unpacklo_epi16(sad_right_2, _mm_setzero_si128());
  __m128i u6_hi = _mm_unpackhi_epi16(sad_right_2, _mm_setzero_si128());
  __m128i u7_lo = _mm_unpacklo_epi16(sad_right_3, _mm_setzero_si128());
  __m128i u7_hi = _mm_unpackhi_epi16(sad_right_3, _mm_setzero_si128());

  *sum_lo =
      _mm_add_epi32(_mm_add_epi32(u4_lo, u5_lo), _mm_add_epi32(u6_lo, u7_lo));
  *sum_hi =
      _mm_add_epi32(_mm_add_epi32(u4_hi, u5_hi), _mm_add_epi32(u6_hi, u7_hi));
}

// State of av1_pme_sad_loop_kernel_avx2().
typedef struct {
  // The running best: the cost is the SAD shifted left by sad_shift, plus the
  // MV cost when it is on, and x and y are the column and row of its position.
  int cost;
  int x;
  int y;
  int sad_shift;
  int cost_on;
  // The last group of a row has search_area_width % 8 positions when that is
  // not 0. last_valid has the 32-bit lanes of its positions set, and
  // last_outside the 16-bit lanes past them.
  __m256i last_valid;
  __m128i last_outside;
} PmeLoopState;

// Picks the first position of the group at column x of row y with the lowest
// cost, and updates *st if that cost is lower. Lane i of sads is the exact
// SAD of the position at column x + i. last is set for the last group of the
// row.
static AOM_FORCE_INLINE void pick_exact_avx2(PmeLoopState *st, __m256i sads,
                                             int last, int x, int y,
                                             const PmeMvCost *mv_cost,
                                             const PmeRowCost *pme_row) {
  const __m256i valid = last ? st->last_valid : _mm256_set1_epi32(-1);
  __m256i cost = _mm256_blendv_epi8(
      _mm256_set1_epi32(INT_MAX),
      _mm256_sll_epi32(sads, _mm_cvtsi32_si128(st->sad_shift)), valid);
  if (st->cost_on) {
    // The MV cost is never negative, so only a lane whose SAD alone beats the
    // best can win.
    if (!lanes_below_avx2(cost, st->cost)) return;
    cost = _mm256_add_epi32(
        cost, pme_row_col_costs_avx2(mv_cost, pme_row, mv_cost->origin.col + x,
                                     valid));
  }
  int min_cost;
  const int lane = min_lane_avx2(cost, &min_cost);
  if (min_cost < st->cost) {
    st->cost = min_cost;
    st->x = x + lane;
    st->y = y;
  }
}

// As pick_exact_avx2(), from the 16-bit SADs of the positions, which saturate
// at 0xFFFF. Returns 1 when a capped SAD may win: the caller then rebuilds the
// exact SADs and calls pick_exact_avx2().
static AOM_FORCE_INLINE int pick_group_avx2(PmeLoopState *st, __m128i sads,
                                            int last, int x, int y,
                                            const PmeMvCost *mv_cost,
                                            const PmeRowCost *pme_row) {
  // Lanes past the end of the row are not positions. Set to 0xFFFF, they never
  // win.
  if (last) sads = _mm_or_si128(sads, st->last_outside);
  const __m128i min_pos = _mm_minpos_epu16(sads);
  const int min_sad = _mm_extract_epi16(min_pos, 0);
  // A capped SAD is a lower bound of the exact one, and the MV cost is never
  // negative, so if the lowest SAD cannot beat the best, no position can.
  if ((min_sad << st->sad_shift) >= st->cost) return 0;
  if (!st->cost_on) {
    // The lowest SAD wins, unless it is capped.
    if (min_sad == 0xFFFF) return 1;
    st->cost = min_sad << st->sad_shift;
    st->x = x + _mm_extract_epi16(min_pos, 1);
    st->y = y;
    return 0;
  }
  // With the MV cost on, any position can win, so none may be capped.
  if (has_capped_lane(sads, last ? st->last_outside : _mm_setzero_si128())) {
    return 1;
  }
  pick_exact_avx2(st, _mm256_cvtepu16_epi32(sads), last, x, y, mv_cost,
                  pme_row);
  return 0;
}

// Loads 16 pixels of row p into the low half and of row p + stride into the
// high half, which is zero when second_row is 0.
static AOM_FORCE_INLINE __m256i load_2_rows(const uint8_t *p, int stride,
                                            int second_row) {
  const __m128i lo = _mm_loadu_si128((const __m128i *)p);
  const __m128i hi = second_row ? _mm_loadu_si128((const __m128i *)(p + stride))
                                : _mm_setzero_si128();
  return yy_set_m128i(hi, lo);
}

// As calc_sad_4_avx2(), for the first two groups of 4 pixels only, both read
// from ref_reg.
static AOM_FORCE_INLINE void calc_sad_2_avx2(__m256i ref_reg, __m256i src_reg,
                                             __m256i *sad_sum_0,
                                             __m256i *sad_sum_1) {
  *sad_sum_0 =
      _mm256_adds_epu16(*sad_sum_0, _mm256_mpsadbw_epu8(ref_reg, src_reg, 0));
  *sad_sum_1 =
      _mm256_adds_epu16(*sad_sum_1, _mm256_mpsadbw_epu8(ref_reg, src_reg, 45));
}

// Adds the SADs of rows y and y + 1 of a block of width 4 * quads, 12 or 16,
// at 8 positions. Row y + 1 is skipped when second_row is 0. The reference at
// the first position is loaded when first_group is set, and is *cached
// otherwise; *cached gets the reference 8 pixels later, for the next group.
static AOM_FORCE_INLINE void sad_2_rows_w16_avx2(
    const uint8_t *ref_ptr, int ref_stride, int second_row, int first_group,
    int quads, __m256i src_reg, __m256i *cached, __m256i *sad_sum_0,
    __m256i *sad_sum_1, __m256i *sad_sum_2, __m256i *sad_sum_3) {
  const __m256i ref_reg_0 =
      first_group ? load_2_rows(ref_ptr, ref_stride, second_row) : *cached;
  const __m256i ref_reg_1 = load_2_rows(ref_ptr + 8, ref_stride, second_row);
  *cached = ref_reg_1;
  if (quads == 4) {
    calc_sad_4_avx2(ref_reg_0, ref_reg_1, src_reg, sad_sum_0, sad_sum_1,
                    sad_sum_2, sad_sum_3);
  } else {
    calc_sad_3_avx2(ref_reg_0, ref_reg_1, src_reg, sad_sum_0, sad_sum_1,
                    sad_sum_2);
  }
}

// AVX2 version of av1_pme_sad_loop_kernel_c(). Block widths 4, 6, 8, 12, 16,
// 24, 32, 40, 48 and 64 are vectorized; other widths use the C version.
// Positions are searched in groups of 8 along a row; the last group of a row
// has search_area_width % 8 positions when that is not 0.
void av1_pme_sad_loop_kernel_avx2(const uint8_t *src, int src_stride,
                                  const uint8_t *ref, int ref_stride,
                                  int block_width, int block_height,
                                  int *best_cost, FULLPEL_MV *best_mv,
                                  int search_ref_stride, int search_area_width,
                                  int search_area_height,
                                  const PmeMvCost *mv_cost) {
  assert(mv_cost != NULL);
  // src_reg_array[] and cached_ref_reg_1[] hold up to 64 rows, and the 16-bit
  // overflow handling is exact only up to 64 rows.
  assert(block_height <= 64);
  assert(search_area_width > 0 && search_area_height > 0);
  PmeLoopState st = {
    *best_cost,
    best_mv->col,
    best_mv->row,
    mv_cost->sad_shift,
    mv_cost->params.mv_cost_type == MV_COST_ENTROPY,
    first_lanes_avx2(search_area_width & 7),
    _mm_cmpgt_epi16(_mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7),
                    _mm_set1_epi16((int16_t)((search_area_width & 7) - 1)))
  };
  const __m256i zero = _mm256_setzero_si256();
  // Source rows, loaded once per call. Width 64 uses two registers per row, so
  // 64 rows need 128 registers.
  __m256i src_reg_array[128];
  // The reference read 8 pixels after the first position of a group is the
  // reference at the first position of the next group, so it is kept per row
  // and reused by the next group. Sized as src_reg_array[].
  __m256i cached_ref_reg_1[128];
  int i;

  if (block_width == 4) {
    // Two rows per register: row y in the low half and row y + 1 in the high
    // half, 4 pixels each. With an odd height, the high half of the last
    // register is zero.
    for (i = 0; i < block_height; i += 2) {
      const __m128i row1 = i + 1 < block_height
                               ? xx_loadl_32(src + (i + 1) * src_stride)
                               : _mm_setzero_si128();
      src_reg_array[i >> 1] =
          yy_set_m128i(row1, xx_loadl_32(src + i * src_stride));
    }
    for (int search_y = 0; search_y < search_area_height; search_y++) {
      const PmeRowCost pme_row =
          pme_row_cost(mv_cost, mv_cost->origin.row + search_y);
      for (int search_x = 0; search_x < search_area_width; search_x += 8) {
        const int last = search_x + 8 > search_area_width;
        const uint8_t *ref_ptr = ref + search_x;
        __m256i sad_sum = zero;
        // One 16-byte load per row holds the reference of all 8 positions.
        for (i = 0; i + 1 < block_height; i += 2) {
          sad_sum = _mm256_adds_epu16(
              sad_sum, _mm256_mpsadbw_epu8(load_2_rows(ref_ptr, ref_stride, 1),
                                           src_reg_array[i >> 1], 0));
          ref_ptr += 2 * ref_stride;
        }
        if (i < block_height) {
          sad_sum = _mm256_adds_epu16(
              sad_sum, _mm256_mpsadbw_epu8(load_2_rows(ref_ptr, ref_stride, 0),
                                           src_reg_array[i >> 1], 0));
        }
        const __m128i sads =
            _mm_adds_epu16(_mm256_castsi256_si128(sad_sum),
                           _mm256_extracti128_si256(sad_sum, 1));
        // A SAD of 4 x 64 pixels is at most 65280, so it is never capped.
        const int capped = pick_group_avx2(&st, sads, last, search_x, search_y,
                                           mv_cost, &pme_row);
        assert(!capped);
        (void)capped;
      }
      ref += search_ref_stride;
    }
  } else if (block_width == 6) {
    // Each 64-bit lane works on one position: the source row is copied to all
    // four lanes, and lane i gets the 8 reference pixels from position i (4 + i
    // for the second load). width6_mask clears the last 2 bytes of each lane,
    // so each lane's sum is the SAD of the 6 pixels at that position.
    const __m256i shuffle_mask =
        _mm256_set_epi8(10, 9, 8, 7, 6, 5, 4, 3, 9, 8, 7, 6, 5, 4, 3, 2, 8, 7,
                        6, 5, 4, 3, 2, 1, 7, 6, 5, 4, 3, 2, 1, 0);
    const __m256i width6_mask = _mm256_set1_epi64x(0x0000FFFFFFFFFFFFULL);
    // Takes the low 32 bits of each 64-bit lane.
    const __m256i low_dwords = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    for (i = 0; i < block_height; i++) {
      // Load the 6 pixels of the row into the low bytes; the top 2 bytes stay
      // zero.
      uint64_t src_val = 0;
      memcpy(&src_val, src + i * src_stride, 6);
      src_reg_array[i] = _mm256_broadcastq_epi64(xx_loadl_64(&src_val));
    }
    for (int search_y = 0; search_y < search_area_height; search_y++) {
      const PmeRowCost pme_row =
          pme_row_cost(mv_cost, mv_cost->origin.row + search_y);
      for (int search_x = 0; search_x < search_area_width; search_x += 8) {
        const int last = search_x + 8 > search_area_width;
        const uint8_t *ref_ptr = ref + search_x;
        // Positions 4-7 are searched only when the group reaches them.
        const int has_4_7 = !last || (search_area_width & 7) > 4;
        __m256i sad_sum_0_3 = zero;
        __m256i sad_sum_4_7 = zero;
        for (i = 0; i < block_height; i++) {
          const __m256i ref_0_3 = _mm256_and_si256(
              _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(
                                      (const __m128i *)ref_ptr)),
                                  shuffle_mask),
              width6_mask);
          sad_sum_0_3 = _mm256_add_epi64(
              sad_sum_0_3, _mm256_sad_epu8(ref_0_3, src_reg_array[i]));
          if (has_4_7) {
            const __m256i ref_4_7 = _mm256_and_si256(
                _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(
                                        (const __m128i *)(ref_ptr + 4))),
                                    shuffle_mask),
                width6_mask);
            sad_sum_4_7 = _mm256_add_epi64(
                sad_sum_4_7, _mm256_sad_epu8(ref_4_7, src_reg_array[i]));
          }
          ref_ptr += ref_stride;
        }
        // The SADs fit in 32 bits: position i in lane i.
        const __m256i sads = _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(sad_sum_0_3, low_dwords),
            _mm256_permutevar8x32_epi32(sad_sum_4_7, low_dwords), 0xF0);
        pick_exact_avx2(&st, sads, last, search_x, search_y, mv_cost, &pme_row);
      }
      ref += search_ref_stride;
    }
  } else if (block_width == 8) {
    // Two rows per register: row y in the low half and row y + 1 in the high
    // half, 8 pixels each. With an odd height, the high half of the last
    // register is zero.
    for (i = 0; i < block_height; i += 2) {
      const __m128i row1 =
          i + 1 < block_height
              ? _mm_loadl_epi64((const __m128i *)(src + (i + 1) * src_stride))
              : _mm_setzero_si128();
      src_reg_array[i >> 1] = yy_set_m128i(
          row1, _mm_loadl_epi64((const __m128i *)(src + i * src_stride)));
    }
    for (int search_y = 0; search_y < search_area_height; search_y++) {
      const PmeRowCost pme_row =
          pme_row_cost(mv_cost, mv_cost->origin.row + search_y);
      for (int search_x = 0; search_x < search_area_width; search_x += 8) {
        const int last = search_x + 8 > search_area_width;
        const uint8_t *ref_ptr = ref + search_x;
        __m256i sad_sum_0 = zero, sad_sum_1 = zero;
        // One 16-byte load per row holds the reference of all 8 positions.
        for (i = 0; i + 1 < block_height; i += 2) {
          calc_sad_2_avx2(load_2_rows(ref_ptr, ref_stride, 1),
                          src_reg_array[i >> 1], &sad_sum_0, &sad_sum_1);
          ref_ptr += 2 * ref_stride;
        }
        if (i < block_height) {
          calc_sad_2_avx2(load_2_rows(ref_ptr, ref_stride, 0),
                          src_reg_array[i >> 1], &sad_sum_0, &sad_sum_1);
        }
        const __m256i t0 = _mm256_adds_epu16(sad_sum_0, sad_sum_1);
        const __m128i sads = _mm_adds_epu16(_mm256_castsi256_si128(t0),
                                            _mm256_extracti128_si256(t0, 1));
        if (pick_group_avx2(&st, sads, last, search_x, search_y, mv_cost,
                            &pme_row)) {
          __m128i lo, hi;
          resolve_sad_overflow_8_avx2(sad_sum_0, sad_sum_1, &lo, &hi);
          pick_exact_avx2(&st, yy_set_m128i(hi, lo), last, search_x, search_y,
                          mv_cost, &pme_row);
        }
      }
      ref += search_ref_stride;
    }
  } else if (block_width == 12 || block_width == 16) {
    // Two rows per register: row y in the low half and row y + 1 in the high
    // half. With an odd height, the high half of the last register is zero.
    // For width 12, pixels 12-15 are not in the block, so only three groups
    // of 4 pixels are summed.
    const int quads = block_width / 4;
    for (i = 0; i < block_height; i += 2) {
      src_reg_array[i >> 1] =
          load_2_rows(src + i * src_stride, src_stride, i + 1 < block_height);
    }
    for (int search_y = 0; search_y < search_area_height; search_y++) {
      const PmeRowCost pme_row =
          pme_row_cost(mv_cost, mv_cost->origin.row + search_y);
      for (int search_x = 0; search_x < search_area_width; search_x += 8) {
        const int last = search_x + 8 > search_area_width;
        const uint8_t *ref_ptr = ref + search_x;
        __m256i sad_sum_0 = zero, sad_sum_1 = zero, sad_sum_2 = zero,
                sad_sum_3 = zero;
        for (i = 0; i + 1 < block_height; i += 2) {
          sad_2_rows_w16_avx2(ref_ptr, ref_stride, 1, search_x == 0, quads,
                              src_reg_array[i >> 1], &cached_ref_reg_1[i >> 1],
                              &sad_sum_0, &sad_sum_1, &sad_sum_2, &sad_sum_3);
          ref_ptr += 2 * ref_stride;
        }
        if (i < block_height) {
          sad_2_rows_w16_avx2(ref_ptr, ref_stride, 0, search_x == 0, quads,
                              src_reg_array[i >> 1], &cached_ref_reg_1[i >> 1],
                              &sad_sum_0, &sad_sum_1, &sad_sum_2, &sad_sum_3);
        }
        const __m256i t0 =
            _mm256_adds_epu16(_mm256_adds_epu16(sad_sum_0, sad_sum_1),
                              _mm256_adds_epu16(sad_sum_2, sad_sum_3));
        const __m128i sads = _mm_adds_epu16(_mm256_castsi256_si128(t0),
                                            _mm256_extracti128_si256(t0, 1));
        if (pick_group_avx2(&st, sads, last, search_x, search_y, mv_cost,
                            &pme_row)) {
          __m128i lo, hi;
          resolve_sad_overflow_0_3_avx2(sad_sum_0, sad_sum_1, sad_sum_2,
                                        sad_sum_3, &lo, &hi);
          pick_exact_avx2(&st, yy_set_m128i(hi, lo), last, search_x, search_y,
                          mv_cost, &pme_row);
        }
      }
      ref += search_ref_stride;
    }
  } else if (block_width == 24 || block_width == 32) {
    // One row per register: pixels 0-15 in the low half and 16-31 in the high
    // half. For width 24, pixels 24-31 are not in the block, so the high half
    // of sad_sum_2 and sad_sum_3 is not used.
    for (i = 0; i < block_height; i++) {
      src_reg_array[i] =
          _mm256_loadu_si256((const __m256i *)(src + i * src_stride));
    }
    for (int search_y = 0; search_y < search_area_height; search_y++) {
      const PmeRowCost pme_row =
          pme_row_cost(mv_cost, mv_cost->origin.row + search_y);
      for (int search_x = 0; search_x < search_area_width; search_x += 8) {
        const int last = search_x + 8 > search_area_width;
        const uint8_t *ref_ptr = ref + search_x;
        __m256i sad_sum_0 = zero, sad_sum_1 = zero, sad_sum_2 = zero,
                sad_sum_3 = zero;
        for (i = 0; i < block_height; i++) {
          const __m256i ref_reg_0 =
              search_x == 0 ? _mm256_loadu_si256((const __m256i *)ref_ptr)
                            : cached_ref_reg_1[i];
          const __m256i ref_reg_1 =
              _mm256_loadu_si256((const __m256i *)(ref_ptr + 8));
          cached_ref_reg_1[i] = ref_reg_1;
          calc_sad_4_avx2(ref_reg_0, ref_reg_1, src_reg_array[i], &sad_sum_0,
                          &sad_sum_1, &sad_sum_2, &sad_sum_3);
          ref_ptr += ref_stride;
        }
        if (block_width == 24) {
          sad_sum_2 =
              _mm256_inserti128_si256(sad_sum_2, _mm_setzero_si128(), 1);
          sad_sum_3 =
              _mm256_inserti128_si256(sad_sum_3, _mm_setzero_si128(), 1);
        }
        const __m256i t0 =
            _mm256_adds_epu16(_mm256_adds_epu16(sad_sum_0, sad_sum_1),
                              _mm256_adds_epu16(sad_sum_2, sad_sum_3));
        const __m128i sads = _mm_adds_epu16(_mm256_castsi256_si128(t0),
                                            _mm256_extracti128_si256(t0, 1));
        if (pick_group_avx2(&st, sads, last, search_x, search_y, mv_cost,
                            &pme_row)) {
          __m128i lo, hi;
          resolve_sad_overflow_0_3_avx2(sad_sum_0, sad_sum_1, sad_sum_2,
                                        sad_sum_3, &lo, &hi);
          pick_exact_avx2(&st, yy_set_m128i(hi, lo), last, search_x, search_y,
                          mv_cost, &pme_row);
        }
      }
      ref += search_ref_stride;
    }
  } else if (block_width == 40 || block_width == 48) {
    // Pixels 0-31 use one register per row, as for width 32. Pixels 32 and up
    // use 128-bit registers, summed in sad_right_0 to sad_right_3; for width
    // 40, only sad_right_0 and sad_right_1 are used.
    for (i = 0; i < block_height; i++) {
      const uint8_t *src_ptr = src + i * src_stride;
      src_reg_array[i * 2] = _mm256_loadu_si256((const __m256i *)src_ptr);
      src_reg_array[i * 2 + 1] = _mm256_castsi128_si256(
          block_width == 48 ? _mm_loadu_si128((const __m128i *)(src_ptr + 32))
                            : _mm_loadl_epi64((const __m128i *)(src_ptr + 32)));
    }
    for (int search_y = 0; search_y < search_area_height; search_y++) {
      const PmeRowCost pme_row =
          pme_row_cost(mv_cost, mv_cost->origin.row + search_y);
      for (int search_x = 0; search_x < search_area_width; search_x += 8) {
        const int last = search_x + 8 > search_area_width;
        const uint8_t *ref_ptr = ref + search_x;
        __m256i sad_sum_0 = zero, sad_sum_1 = zero, sad_sum_2 = zero,
                sad_sum_3 = zero;
        __m128i sad_right_0 = _mm_setzero_si128();
        __m128i sad_right_1 = _mm_setzero_si128();
        __m128i sad_right_2 = _mm_setzero_si128();
        __m128i sad_right_3 = _mm_setzero_si128();
        for (i = 0; i < block_height; i++) {
          const __m256i ref_reg_0 =
              search_x == 0 ? _mm256_loadu_si256((const __m256i *)ref_ptr)
                            : cached_ref_reg_1[i];
          const __m256i ref_reg_1 =
              _mm256_loadu_si256((const __m256i *)(ref_ptr + 8));
          cached_ref_reg_1[i] = ref_reg_1;
          calc_sad_4_avx2(ref_reg_0, ref_reg_1, src_reg_array[i * 2],
                          &sad_sum_0, &sad_sum_1, &sad_sum_2, &sad_sum_3);
          const __m128i src_right =
              _mm256_castsi256_si128(src_reg_array[i * 2 + 1]);
          const __m128i ref_right_0 =
              _mm_loadu_si128((const __m128i *)(ref_ptr + 32));
          sad_right_0 = _mm_adds_epu16(
              sad_right_0, _mm_mpsadbw_epu8(ref_right_0, src_right, 0));
          sad_right_1 = _mm_adds_epu16(
              sad_right_1, _mm_mpsadbw_epu8(ref_right_0, src_right, 5));
          if (block_width == 48) {
            const __m128i ref_right_1 =
                _mm_loadu_si128((const __m128i *)(ref_ptr + 40));
            sad_right_2 = _mm_adds_epu16(
                sad_right_2, _mm_mpsadbw_epu8(ref_right_1, src_right, 2));
            sad_right_3 = _mm_adds_epu16(
                sad_right_3, _mm_mpsadbw_epu8(ref_right_1, src_right, 7));
          }
          ref_ptr += ref_stride;
        }
        const __m256i t0 =
            _mm256_adds_epu16(_mm256_adds_epu16(sad_sum_0, sad_sum_1),
                              _mm256_adds_epu16(sad_sum_2, sad_sum_3));
        const __m128i s_right =
            _mm_adds_epu16(_mm_adds_epu16(sad_right_0, sad_right_1),
                           _mm_adds_epu16(sad_right_2, sad_right_3));
        const __m128i sads =
            _mm_adds_epu16(_mm_adds_epu16(_mm256_castsi256_si128(t0),
                                          _mm256_extracti128_si256(t0, 1)),
                           s_right);
        if (pick_group_avx2(&st, sads, last, search_x, search_y, mv_cost,
                            &pme_row)) {
          __m128i lo, hi, lo_right, hi_right;
          resolve_sad_overflow_0_3_avx2(sad_sum_0, sad_sum_1, sad_sum_2,
                                        sad_sum_3, &lo, &hi);
          resolve_sad_overflow_right_avx2(sad_right_0, sad_right_1, sad_right_2,
                                          sad_right_3, &lo_right, &hi_right);
          pick_exact_avx2(&st,
                          yy_set_m128i(_mm_add_epi32(hi, hi_right),
                                       _mm_add_epi32(lo, lo_right)),
                          last, search_x, search_y, mv_cost, &pme_row);
        }
      }
      ref += search_ref_stride;
    }
  } else if (block_width == 64) {
    // Two registers per row: pixels 0-31 and 32-63, each split in halves of
    // 16 pixels. sad_sum_4 to sad_sum_7 hold the SADs of pixels 32-63.
    for (i = 0; i < block_height; i++) {
      const uint8_t *src_ptr = src + i * src_stride;
      src_reg_array[i * 2] = _mm256_loadu_si256((const __m256i *)src_ptr);
      src_reg_array[i * 2 + 1] =
          _mm256_loadu_si256((const __m256i *)(src_ptr + 32));
    }
    for (int search_y = 0; search_y < search_area_height; search_y++) {
      const PmeRowCost pme_row =
          pme_row_cost(mv_cost, mv_cost->origin.row + search_y);
      for (int search_x = 0; search_x < search_area_width; search_x += 8) {
        const int last = search_x + 8 > search_area_width;
        const uint8_t *ref_ptr = ref + search_x;
        __m256i sad_sum_0 = zero, sad_sum_1 = zero, sad_sum_2 = zero,
                sad_sum_3 = zero, sad_sum_4 = zero, sad_sum_5 = zero,
                sad_sum_6 = zero, sad_sum_7 = zero;
        for (i = 0; i < block_height; i++) {
          __m256i ref_reg_0, ref_reg_2;
          if (search_x == 0) {
            ref_reg_0 = _mm256_loadu_si256((const __m256i *)ref_ptr);
            ref_reg_2 = _mm256_loadu_si256((const __m256i *)(ref_ptr + 32));
          } else {
            ref_reg_0 = cached_ref_reg_1[i * 2];
            ref_reg_2 = cached_ref_reg_1[i * 2 + 1];
          }
          const __m256i ref_reg_1 =
              _mm256_loadu_si256((const __m256i *)(ref_ptr + 8));
          const __m256i ref_reg_3 =
              _mm256_loadu_si256((const __m256i *)(ref_ptr + 40));
          cached_ref_reg_1[i * 2] = ref_reg_1;
          cached_ref_reg_1[i * 2 + 1] = ref_reg_3;
          calc_sad_4_avx2(ref_reg_0, ref_reg_1, src_reg_array[i * 2],
                          &sad_sum_0, &sad_sum_1, &sad_sum_2, &sad_sum_3);
          calc_sad_4_avx2(ref_reg_2, ref_reg_3, src_reg_array[i * 2 + 1],
                          &sad_sum_4, &sad_sum_5, &sad_sum_6, &sad_sum_7);
          ref_ptr += ref_stride;
        }
        const __m256i t0 = _mm256_adds_epu16(
            _mm256_adds_epu16(_mm256_adds_epu16(sad_sum_0, sad_sum_1),
                              _mm256_adds_epu16(sad_sum_2, sad_sum_3)),
            _mm256_adds_epu16(_mm256_adds_epu16(sad_sum_4, sad_sum_5),
                              _mm256_adds_epu16(sad_sum_6, sad_sum_7)));
        const __m128i sads = _mm_adds_epu16(_mm256_castsi256_si128(t0),
                                            _mm256_extracti128_si256(t0, 1));
        if (pick_group_avx2(&st, sads, last, search_x, search_y, mv_cost,
                            &pme_row)) {
          __m128i lo_0_3, hi_0_3, lo_4_7, hi_4_7;
          resolve_sad_overflow_0_3_avx2(sad_sum_0, sad_sum_1, sad_sum_2,
                                        sad_sum_3, &lo_0_3, &hi_0_3);
          resolve_sad_overflow_0_3_avx2(sad_sum_4, sad_sum_5, sad_sum_6,
                                        sad_sum_7, &lo_4_7, &hi_4_7);
          pick_exact_avx2(&st,
                          yy_set_m128i(_mm_add_epi32(hi_0_3, hi_4_7),
                                       _mm_add_epi32(lo_0_3, lo_4_7)),
                          last, search_x, search_y, mv_cost, &pme_row);
        }
      }
      ref += search_ref_stride;
    }
  } else {
    av1_pme_sad_loop_kernel_c(src, src_stride, ref, ref_stride, block_width,
                              block_height, best_cost, best_mv,
                              search_ref_stride, search_area_width,
                              search_area_height, mv_cost);
    return;
  }

  *best_cost = st.cost;
  best_mv->col = (int16_t)st.x;
  best_mv->row = (int16_t)st.y;
}
