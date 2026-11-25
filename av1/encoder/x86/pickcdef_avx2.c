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
#include <stddef.h>
#include <stdint.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/x86/mem_sse2.h"
#include "aom_ports/bitops.h"
#include "av1/common/blockd.h"
#include "av1/common/cdef_block.h"

static inline __m256i constrain16_avx2(__m256i a, __m256i b,
                                       unsigned int threshold,
                                       unsigned int adjdamp) {
  const __m256i raw_diff = _mm256_sub_epi16(a, b);
  const __m256i diff = _mm256_abs_epi16(raw_diff);
  const __m256i s = _mm256_subs_epu16(
      _mm256_set1_epi16((int16_t)threshold),
      _mm256_srl_epi16(diff, _mm_cvtsi32_si128((int)adjdamp)));
  return _mm256_sign_epi16(_mm256_min_epi16(diff, s), raw_diff);
}

static inline __m256i finish_delta_fast(__m256i sum, __m256i c8) {
  sum = _mm256_add_epi16(sum, _mm256_srai_epi16(sum, 15));
  return _mm256_srai_epi16(_mm256_add_epi16(sum, c8), 4);
}

static inline __m256i load_tap_4x4(const uint16_t *p) {
  const __m128i r0 = _mm_loadl_epi64((const __m128i *)&p[0 * CDEF_BSTRIDE]);
  const __m128i r1 = _mm_loadl_epi64((const __m128i *)&p[1 * CDEF_BSTRIDE]);
  const __m128i r2 = _mm_loadl_epi64((const __m128i *)&p[2 * CDEF_BSTRIDE]);
  const __m128i r3 = _mm_loadl_epi64((const __m128i *)&p[3 * CDEF_BSTRIDE]);
  const __m128i lo = _mm_unpacklo_epi64(r0, r1);
  const __m128i hi = _mm_unpacklo_epi64(r2, r3);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline __m256i tap_pair_sum_4x4_avx2(const uint16_t *in_row,
                                            intptr_t offset, __m256i r,
                                            unsigned int threshold,
                                            unsigned int adjdamp) {
  const __m256i tap0 = load_tap_4x4(in_row + offset);
  const __m256i p0 = constrain16_avx2(tap0, r, threshold, adjdamp);
  const __m256i tap1 = load_tap_4x4(in_row - offset);
  const __m256i p1 = constrain16_avx2(tap1, r, threshold, adjdamp);
  return _mm256_add_epi16(p0, p1);
}

static inline __m256i tap_pair_sum_minmax_4x4_avx2(
    const uint16_t *in_row, intptr_t offset, __m256i r, unsigned int threshold,
    unsigned int adjdamp, __m256i *max_u8, __m256i *min_s16) {
  const __m256i tap0 = load_tap_4x4(in_row + offset);
  *max_u8 = _mm256_max_epu8(*max_u8, tap0);
  *min_s16 = _mm256_min_epi16(*min_s16, tap0);
  const __m256i p0 = constrain16_avx2(tap0, r, threshold, adjdamp);
  const __m256i tap1 = load_tap_4x4(in_row - offset);
  *max_u8 = _mm256_max_epu8(*max_u8, tap1);
  *min_s16 = _mm256_min_epi16(*min_s16, tap1);
  const __m256i p1 = constrain16_avx2(tap1, r, threshold, adjdamp);
  return _mm256_add_epi16(p0, p1);
}

static inline uint64_t hsum_u32_avx2(__m256i v) {
  // Each block plane has at most 128x128 8-bit pixels (SSE <= 1.07e9 < 2^31),
  // so signed int32 madd lanes and the uint32 sum cannot overflow.
  __m128i sum128 =
      _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
  sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
  return (uint32_t)_mm_cvtsi128_si32(sum128);
}

// Keep direction search out of line to keep lvl4 code layout compact.
static AOM_NOINLINE void cdef_find_dir_list_avx2(
    const uint16_t *in, const cdef_list *dlist, int cdef_count,
    int dir[CDEF_NBLOCKS][CDEF_NBLOCKS], int var[CDEF_NBLOCKS][CDEF_NBLOCKS]) {
  int bi;
  for (bi = 0; bi < cdef_count - 1; bi += 2) {
    const int by = dlist[bi].by;
    const int bx = dlist[bi].bx;
    const int by2 = dlist[bi + 1].by;
    const int bx2 = dlist[bi + 1].bx;
    assert(by < CDEF_NBLOCKS && bx < CDEF_NBLOCKS);
    assert(by2 < CDEF_NBLOCKS && bx2 < CDEF_NBLOCKS);
    cdef_find_dir_dual(&in[8 * by * CDEF_BSTRIDE + 8 * bx],
                       &in[8 * by2 * CDEF_BSTRIDE + 8 * bx2], CDEF_BSTRIDE,
                       &var[by][bx], &var[by2][bx2], 0, &dir[by][bx],
                       &dir[by2][bx2]);
  }
  if (cdef_count & 1) {
    const int by = dlist[bi].by;
    const int bx = dlist[bi].bx;
    assert(by < CDEF_NBLOCKS && bx < CDEF_NBLOCKS);
    dir[by][bx] = cdef_find_dir(&in[8 * by * CDEF_BSTRIDE + 8 * bx],
                                CDEF_BSTRIDE, &var[by][bx], 0);
  }
}

// Keep chroma 4x4 MSE path out of line to keep the luma 8x8 hot loop compact.
static AOM_NOINLINE void cdef_mse_calc_block_lvl4_chroma_4x4_avx2(
    const uint16_t *in, const uint8_t *ref_buffer, int ref_stride, int row,
    int col, const cdef_list *dlist, int cdef_count,
    int dir[CDEF_NBLOCKS][CDEF_NBLOCKS], int damping, int pli,
    uint64_t mse[4]) {
  assert(pli == 1 || pli == 2);
  __m256i v_sse0 = _mm256_setzero_si256();
  __m256i v_sse1 = _mm256_setzero_si256();
  __m256i v_sse2 = _mm256_setzero_si256();
  __m256i v_sse3 = _mm256_setzero_si256();

  const __m256i c8 = _mm256_set1_epi16(8);
  const __m256i cdef_large_value_mask =
      _mm256_set1_epi16((int16_t)~CDEF_VERY_LARGE);
  const unsigned int pri_damping = AOMMAX(0, damping - 4);
  const unsigned int sec_damping = AOMMAX(0, damping - 2);

  for (int bi = 0; bi < cdef_count; ++bi) {
    const int by = dlist[bi].by;
    const int bx = dlist[bi].bx;
    assert(by < CDEF_NBLOCKS && bx < CDEF_NBLOCKS);
    const int d = dir[by][bx];
    assert(d >= 0 && d < 8);
    const uint16_t *const in_row = &in[(by * CDEF_BSTRIDE << 2) + (bx << 2)];
    const uint8_t *const ref_row =
        &ref_buffer[(ptrdiff_t)(row + (by << 2)) * ref_stride +
                    (col + (bx << 2))];
    const intptr_t po1 = cdef_directions[d][0];
    const intptr_t po2 = cdef_directions[d][1];

    if ((d & 3) == 0) {
      const __m256i r = load_tap_4x4(in_row);
      const __m256i ref16 = _mm256_cvtepu8_epi16(
          load_8bit_4x4_to_1_reg_sse2(ref_row, ref_stride));
      const __m256i diff0 = _mm256_sub_epi16(r, ref16);
      v_sse0 = _mm256_add_epi32(v_sse0, _mm256_madd_epi16(diff0, diff0));

      __m256i max_u8 = r;
      __m256i min_s16 = r;
      const __m256i pn = tap_pair_sum_minmax_4x4_avx2(
          in_row, po1, r, 11, pri_damping, &max_u8, &min_s16);
      const __m256i pf = tap_pair_sum_minmax_4x4_avx2(
          in_row, po2, r, 11, pri_damping, &max_u8, &min_s16);
      const __m256i p_sum = _mm256_add_epi16(pn, pf);
      const __m256i sum_pri =
          _mm256_add_epi16(_mm256_slli_epi16(p_sum, 1), p_sum);

      const __m256i diff2 =
          _mm256_add_epi16(diff0, finish_delta_fast(sum_pri, c8));
      v_sse2 = _mm256_add_epi32(v_sse2, _mm256_madd_epi16(diff2, diff2));

      const __m256i sn1 = tap_pair_sum_minmax_4x4_avx2(
          in_row, 1, r, 2, sec_damping, &max_u8, &min_s16);
      const __m256i sn2 = tap_pair_sum_minmax_4x4_avx2(
          in_row, CDEF_BSTRIDE, r, 2, sec_damping, &max_u8, &min_s16);
      const __m256i sec_near = _mm256_add_epi16(sn1, sn2);
      __m256i sum_sec = _mm256_add_epi16(sec_near, sec_near);
      const __m256i sf1 = tap_pair_sum_minmax_4x4_avx2(
          in_row, 2, r, 2, sec_damping, &max_u8, &min_s16);
      const __m256i sf2 = tap_pair_sum_minmax_4x4_avx2(
          in_row, 2 * CDEF_BSTRIDE, r, 2, sec_damping, &max_u8, &min_s16);
      sum_sec = _mm256_add_epi16(sum_sec, _mm256_add_epi16(sf1, sf2));

      const __m256i diff1 =
          _mm256_add_epi16(diff0, finish_delta_fast(sum_sec, c8));
      v_sse1 = _mm256_add_epi32(v_sse1, _mm256_madd_epi16(diff1, diff1));

      const __m256i sum_tot = _mm256_add_epi16(sum_pri, sum_sec);
      const __m256i max_s16 = _mm256_and_si256(max_u8, cdef_large_value_mask);
      __m256i res3 = _mm256_add_epi16(r, finish_delta_fast(sum_tot, c8));
      res3 = _mm256_min_epi16(_mm256_max_epi16(res3, min_s16), max_s16);
      const __m256i diff3 = _mm256_add_epi16(_mm256_sub_epi16(res3, r), diff0);
      v_sse3 = _mm256_add_epi32(v_sse3, _mm256_madd_epi16(diff3, diff3));
    } else {
      const intptr_t s1o1 = cdef_directions[d + 2][0];
      const intptr_t s1o2 = cdef_directions[d + 2][1];
      const intptr_t s2o1 = cdef_directions[d - 2][0];
      const intptr_t s2o2 = cdef_directions[d - 2][1];

      const __m256i r = load_tap_4x4(in_row);
      const __m256i ref16 = _mm256_cvtepu8_epi16(
          load_8bit_4x4_to_1_reg_sse2(ref_row, ref_stride));
      const __m256i diff0 = _mm256_sub_epi16(r, ref16);
      v_sse0 = _mm256_add_epi32(v_sse0, _mm256_madd_epi16(diff0, diff0));

      const __m256i sn1 = tap_pair_sum_4x4_avx2(in_row, 1, r, 2, sec_damping);
      const __m256i sn2 =
          tap_pair_sum_4x4_avx2(in_row, CDEF_BSTRIDE, r, 2, sec_damping);
      const __m256i sec_near0 = _mm256_add_epi16(sn1, sn2);
      __m256i sum_sec0 = _mm256_add_epi16(sec_near0, sec_near0);
      const __m256i sf1 = tap_pair_sum_4x4_avx2(in_row, 2, r, 2, sec_damping);
      const __m256i sf2 =
          tap_pair_sum_4x4_avx2(in_row, 2 * CDEF_BSTRIDE, r, 2, sec_damping);
      sum_sec0 = _mm256_add_epi16(sum_sec0, _mm256_add_epi16(sf1, sf2));

      const __m256i diff1 =
          _mm256_add_epi16(diff0, finish_delta_fast(sum_sec0, c8));
      v_sse1 = _mm256_add_epi32(v_sse1, _mm256_madd_epi16(diff1, diff1));

      __m256i max_u8 = r;
      __m256i min_s16 = r;
      const __m256i pn = tap_pair_sum_minmax_4x4_avx2(
          in_row, po1, r, 11, pri_damping, &max_u8, &min_s16);
      const __m256i pf = tap_pair_sum_minmax_4x4_avx2(
          in_row, po2, r, 11, pri_damping, &max_u8, &min_s16);
      const __m256i p_sum = _mm256_add_epi16(pn, pf);
      const __m256i sum_pri =
          _mm256_add_epi16(_mm256_slli_epi16(p_sum, 1), p_sum);

      const __m256i diff2 =
          _mm256_add_epi16(diff0, finish_delta_fast(sum_pri, c8));
      v_sse2 = _mm256_add_epi32(v_sse2, _mm256_madd_epi16(diff2, diff2));

      const __m256i snd1 = tap_pair_sum_minmax_4x4_avx2(
          in_row, s1o1, r, 2, sec_damping, &max_u8, &min_s16);
      const __m256i snd2 = tap_pair_sum_minmax_4x4_avx2(
          in_row, s2o1, r, 2, sec_damping, &max_u8, &min_s16);
      const __m256i sec_neard = _mm256_add_epi16(snd1, snd2);
      __m256i sum_secd = _mm256_add_epi16(sec_neard, sec_neard);
      const __m256i sfd1 = tap_pair_sum_minmax_4x4_avx2(
          in_row, s1o2, r, 2, sec_damping, &max_u8, &min_s16);
      const __m256i sfd2 = tap_pair_sum_minmax_4x4_avx2(
          in_row, s2o2, r, 2, sec_damping, &max_u8, &min_s16);
      sum_secd = _mm256_add_epi16(sum_secd, _mm256_add_epi16(sfd1, sfd2));

      const __m256i sum_tot = _mm256_add_epi16(sum_pri, sum_secd);
      const __m256i max_s16 = _mm256_and_si256(max_u8, cdef_large_value_mask);
      __m256i res3 = _mm256_add_epi16(r, finish_delta_fast(sum_tot, c8));
      res3 = _mm256_min_epi16(_mm256_max_epi16(res3, min_s16), max_s16);
      const __m256i diff3 = _mm256_add_epi16(_mm256_sub_epi16(res3, r), diff0);
      v_sse3 = _mm256_add_epi32(v_sse3, _mm256_madd_epi16(diff3, diff3));
    }
  }

  if (pli == 1) {
    mse[0] = hsum_u32_avx2(v_sse0);
    mse[1] = hsum_u32_avx2(v_sse1);
    mse[2] = hsum_u32_avx2(v_sse2);
    mse[3] = hsum_u32_avx2(v_sse3);
  } else {
    mse[0] += hsum_u32_avx2(v_sse0);
    mse[1] += hsum_u32_avx2(v_sse1);
    mse[2] += hsum_u32_avx2(v_sse2);
    mse[3] += hsum_u32_avx2(v_sse3);
  }
}

static inline __m256i load_u16_8x2(const uint16_t *p) {
  const __m128i lo = _mm_loadu_si128((const __m128i *)(p + CDEF_BSTRIDE));
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo),
                                 _mm_loadu_si128((const __m128i *)p), 1);
}

static inline __m256i load_ref16_8x2(const uint8_t *ref_row, int ref_stride) {
  const __m128i r0 = _mm_loadl_epi64((const __m128i *)ref_row);
  const __m128i r1 = _mm_loadl_epi64((const __m128i *)(ref_row + ref_stride));
  return _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(r1, r0));
}

// Vector helpers take `const __m256i *` to avoid Win32/x86 by-value __m256i
// alignment errors (`C2719`).
static inline __m256i tap_pair_sum_fast(const uint16_t *in_row, intptr_t offset,
                                        const __m256i *r,
                                        const __m256i *v_thresh,
                                        const __m128i *v_damp) {
  const __m256i t0 = load_u16_8x2(in_row + offset);
  const __m256i t1 = load_u16_8x2(in_row - offset);
  const __m256i raw0 = _mm256_sub_epi16(t0, *r);
  const __m256i raw1 = _mm256_sub_epi16(t1, *r);
  const __m256i diff0 = _mm256_abs_epi16(raw0);
  const __m256i diff1 = _mm256_abs_epi16(raw1);
  const __m256i s0 =
      _mm256_subs_epu16(*v_thresh, _mm256_srl_epi16(diff0, *v_damp));
  const __m256i s1 =
      _mm256_subs_epu16(*v_thresh, _mm256_srl_epi16(diff1, *v_damp));
  const __m256i c0 = _mm256_sign_epi16(_mm256_min_epi16(diff0, s0), raw0);
  const __m256i c1 = _mm256_sign_epi16(_mm256_min_epi16(diff1, s1), raw1);
  return _mm256_add_epi16(c0, c1);
}

static inline __m256i tap_pair_sum_minmax_fast(
    const uint16_t *in_row, intptr_t offset, const __m256i *r,
    const __m256i *v_thresh, const __m128i *v_damp, __m256i *max_u8,
    __m256i *min_s16) {
  const __m256i t0 = load_u16_8x2(in_row + offset);
  *max_u8 = _mm256_max_epu8(*max_u8, t0);
  *min_s16 = _mm256_min_epi16(*min_s16, t0);
  const __m256i raw0 = _mm256_sub_epi16(t0, *r);
  const __m256i diff0 = _mm256_abs_epi16(raw0);
  const __m256i s0 =
      _mm256_subs_epu16(*v_thresh, _mm256_srl_epi16(diff0, *v_damp));
  const __m256i c0 = _mm256_sign_epi16(_mm256_min_epi16(diff0, s0), raw0);

  const __m256i t1 = load_u16_8x2(in_row - offset);
  *max_u8 = _mm256_max_epu8(*max_u8, t1);
  *min_s16 = _mm256_min_epi16(*min_s16, t1);
  const __m256i raw1 = _mm256_sub_epi16(t1, *r);
  const __m256i diff1 = _mm256_abs_epi16(raw1);
  const __m256i s1 =
      _mm256_subs_epu16(*v_thresh, _mm256_srl_epi16(diff1, *v_damp));
  const __m256i c1 = _mm256_sign_epi16(_mm256_min_epi16(diff1, s1), raw1);
  return _mm256_add_epi16(c0, c1);
}

static inline __m256i compute_sum_pri_avx2(__m256i pn, __m256i pf,
                                           const __m256i *v_pri_thresh) {
  const __m256i v_odd_mask =
      _mm256_srai_epi16(_mm256_slli_epi16(*v_pri_thresh, 15), 15);
  const __m256i p_sum = _mm256_add_epi16(pn, pf);
  const __m256i p_extra =
      _mm256_andnot_si256(v_odd_mask, _mm256_sub_epi16(pn, pf));
  return _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(p_sum, 1), p_sum),
                          p_extra);
}

// Computes total plane MSE across the four lvl4 {pri, sec} strength pairs:
// mse[0]={0,0}, mse[1]={0,2}, mse[2]={11,0}, mse[3]={11,2}. When (d & 3) == 0
// (diagonal directions, d == 0 or d == 4), d +/- 2 yields orthogonal
// horizontal/vertical taps {2, 6} so sec=2 matches sse1; max_u8 &
// ~CDEF_VERY_LARGE masks out padding sentinels.
void av1_cdef_mse_calc_block_lvl4_avx2(
    const uint16_t *in, const uint8_t *ref_buffer, int ref_stride, int row,
    int col, const cdef_list *dlist, int cdef_count,
    int dir[CDEF_NBLOCKS][CDEF_NBLOCKS], int var[CDEF_NBLOCKS][CDEF_NBLOCKS],
    int damping, int pli, int xdec, uint64_t mse[4]) {
  assert(((uintptr_t)in & 15) == 0);
  assert(cdef_count >= 0 && cdef_count <= CDEF_NBLOCKS * CDEF_NBLOCKS);
  assert(pli >= 0 && pli < MAX_MB_PLANE);
  assert(xdec == 0 || xdec == 1);
  assert(pli > 0 || xdec == 0);
  static_assert(CDEF_VERY_LARGE == 0x4000, "");

  if (pli > 0) {
    if (xdec != 0) {
      cdef_mse_calc_block_lvl4_chroma_4x4_avx2(in, ref_buffer, ref_stride, row,
                                               col, dlist, cdef_count, dir,
                                               damping, pli, mse);
      return;
    }
    damping -= 1;
  } else {
    cdef_find_dir_list_avx2(in, dlist, cdef_count, dir, var);
  }

  __m256i v_sse0 = _mm256_setzero_si256();
  __m256i v_sse1 = _mm256_setzero_si256();
  __m256i v_sse2 = _mm256_setzero_si256();
  __m256i v_sse3 = _mm256_setzero_si256();

  const __m256i c8 = _mm256_set1_epi16(8);
  const __m256i cdef_large_value_mask =
      _mm256_set1_epi16((int16_t)~CDEF_VERY_LARGE);
  const __m256i v_sec_thresh = _mm256_set1_epi16(2);
  const unsigned int sec_damping = AOMMAX(0, damping - 1);
  const __m128i v_sec_damp = _mm_cvtsi32_si128((int)sec_damping);

  for (int bi = 0; bi < cdef_count; ++bi) {
    const int by = dlist[bi].by;
    const int bx = dlist[bi].bx;
    assert(by < CDEF_NBLOCKS && bx < CDEF_NBLOCKS);
    const int d = dir[by][bx];
    assert(d >= 0 && d < 8);
    const int t = pli ? 11 : cdef_adjust_strength(11, var[by][bx]);
    const uint16_t *const in_blk = &in[(by * CDEF_BSTRIDE << 3) + (bx << 3)];
    const uint8_t *const ref_blk =
        &ref_buffer[(ptrdiff_t)(row + (by << 3)) * ref_stride +
                    (col + (bx << 3))];

    if (t == 0) {
      if ((d & 3) == 0) {
        __m256i blk_sse0 = _mm256_setzero_si256();
        __m256i blk_sse1 = _mm256_setzero_si256();
        for (int i = 0; i < 8; i += 2) {
          const uint16_t *const in_row = in_blk + i * CDEF_BSTRIDE;
          const uint8_t *const ref_row = ref_blk + (ptrdiff_t)i * ref_stride;
          const __m256i r = load_u16_8x2(in_row);
          const __m256i ref16 = load_ref16_8x2(ref_row, ref_stride);
          const __m256i diff0 = _mm256_sub_epi16(r, ref16);
          blk_sse0 =
              _mm256_add_epi32(blk_sse0, _mm256_madd_epi16(diff0, diff0));

          const __m256i sn1 =
              tap_pair_sum_fast(in_row, 1, &r, &v_sec_thresh, &v_sec_damp);
          const __m256i sn2 = tap_pair_sum_fast(in_row, CDEF_BSTRIDE, &r,
                                                &v_sec_thresh, &v_sec_damp);
          const __m256i sec_near = _mm256_add_epi16(sn1, sn2);
          __m256i sum_sec = _mm256_add_epi16(sec_near, sec_near);

          const __m256i sf1 =
              tap_pair_sum_fast(in_row, 2, &r, &v_sec_thresh, &v_sec_damp);
          sum_sec = _mm256_add_epi16(sum_sec, sf1);

          const __m256i sf2 = tap_pair_sum_fast(in_row, 2 * CDEF_BSTRIDE, &r,
                                                &v_sec_thresh, &v_sec_damp);
          sum_sec = _mm256_add_epi16(sum_sec, sf2);

          const __m256i diff1 =
              _mm256_add_epi16(diff0, finish_delta_fast(sum_sec, c8));
          blk_sse1 =
              _mm256_add_epi32(blk_sse1, _mm256_madd_epi16(diff1, diff1));
        }
        v_sse0 = _mm256_add_epi32(v_sse0, blk_sse0);
        v_sse2 = _mm256_add_epi32(v_sse2, blk_sse0);
        v_sse1 = _mm256_add_epi32(v_sse1, blk_sse1);
        v_sse3 = _mm256_add_epi32(v_sse3, blk_sse1);
      } else {
        const intptr_t s1o1 = cdef_directions[d + 2][0];
        const intptr_t s1o2 = cdef_directions[d + 2][1];
        const intptr_t s2o1 = cdef_directions[d - 2][0];
        const intptr_t s2o2 = cdef_directions[d - 2][1];
        __m256i blk_sse0 = _mm256_setzero_si256();
        __m256i blk_sse1 = _mm256_setzero_si256();
        __m256i blk_sse3 = _mm256_setzero_si256();
        for (int i = 0; i < 8; i += 2) {
          const uint16_t *const in_row = in_blk + i * CDEF_BSTRIDE;
          const uint8_t *const ref_row = ref_blk + (ptrdiff_t)i * ref_stride;
          const __m256i r = load_u16_8x2(in_row);
          const __m256i ref16 = load_ref16_8x2(ref_row, ref_stride);
          const __m256i diff0 = _mm256_sub_epi16(r, ref16);
          blk_sse0 =
              _mm256_add_epi32(blk_sse0, _mm256_madd_epi16(diff0, diff0));

          const __m256i sn1 =
              tap_pair_sum_fast(in_row, 1, &r, &v_sec_thresh, &v_sec_damp);
          const __m256i sn2 = tap_pair_sum_fast(in_row, CDEF_BSTRIDE, &r,
                                                &v_sec_thresh, &v_sec_damp);
          const __m256i sec_near0 = _mm256_add_epi16(sn1, sn2);
          __m256i sum_sec0 = _mm256_add_epi16(sec_near0, sec_near0);

          const __m256i sf1 =
              tap_pair_sum_fast(in_row, 2, &r, &v_sec_thresh, &v_sec_damp);
          sum_sec0 = _mm256_add_epi16(sum_sec0, sf1);

          const __m256i sf2 = tap_pair_sum_fast(in_row, 2 * CDEF_BSTRIDE, &r,
                                                &v_sec_thresh, &v_sec_damp);
          sum_sec0 = _mm256_add_epi16(sum_sec0, sf2);

          const __m256i diff1 =
              _mm256_add_epi16(diff0, finish_delta_fast(sum_sec0, c8));
          blk_sse1 =
              _mm256_add_epi32(blk_sse1, _mm256_madd_epi16(diff1, diff1));

          const __m256i snd1 =
              tap_pair_sum_fast(in_row, s1o1, &r, &v_sec_thresh, &v_sec_damp);
          const __m256i snd2 =
              tap_pair_sum_fast(in_row, s2o1, &r, &v_sec_thresh, &v_sec_damp);
          const __m256i sec_neard = _mm256_add_epi16(snd1, snd2);
          __m256i sum_secd = _mm256_add_epi16(sec_neard, sec_neard);

          const __m256i sfd1 =
              tap_pair_sum_fast(in_row, s1o2, &r, &v_sec_thresh, &v_sec_damp);
          sum_secd = _mm256_add_epi16(sum_secd, sfd1);

          const __m256i sfd2 =
              tap_pair_sum_fast(in_row, s2o2, &r, &v_sec_thresh, &v_sec_damp);
          sum_secd = _mm256_add_epi16(sum_secd, sfd2);

          const __m256i diff3 =
              _mm256_add_epi16(diff0, finish_delta_fast(sum_secd, c8));
          blk_sse3 =
              _mm256_add_epi32(blk_sse3, _mm256_madd_epi16(diff3, diff3));
        }
        v_sse0 = _mm256_add_epi32(v_sse0, blk_sse0);
        v_sse2 = _mm256_add_epi32(v_sse2, blk_sse0);
        v_sse1 = _mm256_add_epi32(v_sse1, blk_sse1);
        v_sse3 = _mm256_add_epi32(v_sse3, blk_sse3);
      }
      continue;
    }

    const unsigned int pri_damping = AOMMAX(0, damping - get_msb(t));
    const __m128i v_pri_damp = _mm_cvtsi32_si128((int)pri_damping);
    const __m256i v_pri_thresh = _mm256_set1_epi16((int16_t)t);
    const intptr_t po1 = cdef_directions[d][0];
    const intptr_t po2 = cdef_directions[d][1];

    if ((d & 3) == 0) {
      for (int i = 0; i < 8; i += 2) {
        const uint16_t *const in_row = in_blk + i * CDEF_BSTRIDE;
        const uint8_t *const ref_row = ref_blk + (ptrdiff_t)i * ref_stride;
        const __m256i r = load_u16_8x2(in_row);
        const __m256i ref16 = load_ref16_8x2(ref_row, ref_stride);
        const __m256i diff0 = _mm256_sub_epi16(r, ref16);
        v_sse0 = _mm256_add_epi32(v_sse0, _mm256_madd_epi16(diff0, diff0));

        // 1. Filter 1: orthogonal secondary.
        __m256i max_u8 = r;
        __m256i min_s16 = r;

        const __m256i sn1 = tap_pair_sum_minmax_fast(
            in_row, 1, &r, &v_sec_thresh, &v_sec_damp, &max_u8, &min_s16);
        const __m256i sn2 =
            tap_pair_sum_minmax_fast(in_row, CDEF_BSTRIDE, &r, &v_sec_thresh,
                                     &v_sec_damp, &max_u8, &min_s16);
        const __m256i sec_near = _mm256_add_epi16(sn1, sn2);
        __m256i sum_sec = _mm256_add_epi16(sec_near, sec_near);

        const __m256i sf1 = tap_pair_sum_minmax_fast(
            in_row, 2, &r, &v_sec_thresh, &v_sec_damp, &max_u8, &min_s16);
        sum_sec = _mm256_add_epi16(sum_sec, sf1);

        const __m256i sf2 = tap_pair_sum_minmax_fast(
            in_row, 2 * CDEF_BSTRIDE, &r, &v_sec_thresh, &v_sec_damp, &max_u8,
            &min_s16);
        sum_sec = _mm256_add_epi16(sum_sec, sf2);

        const __m256i diff1 =
            _mm256_add_epi16(diff0, finish_delta_fast(sum_sec, c8));
        v_sse1 = _mm256_add_epi32(v_sse1, _mm256_madd_epi16(diff1, diff1));

        // 2. Filter 2: primary.
        const __m256i pn = tap_pair_sum_minmax_fast(
            in_row, po1, &r, &v_pri_thresh, &v_pri_damp, &max_u8, &min_s16);
        const __m256i pf = tap_pair_sum_minmax_fast(
            in_row, po2, &r, &v_pri_thresh, &v_pri_damp, &max_u8, &min_s16);
        const __m256i sum_pri = compute_sum_pri_avx2(pn, pf, &v_pri_thresh);

        const __m256i diff2 =
            _mm256_add_epi16(diff0, finish_delta_fast(sum_pri, c8));
        v_sse2 = _mm256_add_epi32(v_sse2, _mm256_madd_epi16(diff2, diff2));

        // 3. Combined.
        const __m256i sum_tot = _mm256_add_epi16(sum_pri, sum_sec);
        const __m256i max_s16 = _mm256_and_si256(max_u8, cdef_large_value_mask);
        __m256i res3 = _mm256_add_epi16(r, finish_delta_fast(sum_tot, c8));
        res3 = _mm256_min_epi16(_mm256_max_epi16(res3, min_s16), max_s16);
        const __m256i diff3 =
            _mm256_add_epi16(_mm256_sub_epi16(res3, r), diff0);
        v_sse3 = _mm256_add_epi32(v_sse3, _mm256_madd_epi16(diff3, diff3));
      }
    } else {
      const intptr_t s1o1 = cdef_directions[d + 2][0];
      const intptr_t s1o2 = cdef_directions[d + 2][1];
      const intptr_t s2o1 = cdef_directions[d - 2][0];
      const intptr_t s2o2 = cdef_directions[d - 2][1];
      for (int i = 0; i < 8; i += 2) {
        const uint16_t *const in_row = in_blk + i * CDEF_BSTRIDE;
        const uint8_t *const ref_row = ref_blk + (ptrdiff_t)i * ref_stride;
        const __m256i r = load_u16_8x2(in_row);
        const __m256i ref16 = load_ref16_8x2(ref_row, ref_stride);
        const __m256i diff0 = _mm256_sub_epi16(r, ref16);
        v_sse0 = _mm256_add_epi32(v_sse0, _mm256_madd_epi16(diff0, diff0));

        // 1. Filter 1: orthogonal secondary.
        const __m256i sn1 =
            tap_pair_sum_fast(in_row, 1, &r, &v_sec_thresh, &v_sec_damp);
        const __m256i sn2 = tap_pair_sum_fast(in_row, CDEF_BSTRIDE, &r,
                                              &v_sec_thresh, &v_sec_damp);
        const __m256i sec_near0 = _mm256_add_epi16(sn1, sn2);
        __m256i sum_sec0 = _mm256_add_epi16(sec_near0, sec_near0);

        const __m256i sf1 =
            tap_pair_sum_fast(in_row, 2, &r, &v_sec_thresh, &v_sec_damp);
        sum_sec0 = _mm256_add_epi16(sum_sec0, sf1);

        const __m256i sf2 = tap_pair_sum_fast(in_row, 2 * CDEF_BSTRIDE, &r,
                                              &v_sec_thresh, &v_sec_damp);
        sum_sec0 = _mm256_add_epi16(sum_sec0, sf2);

        const __m256i diff1 =
            _mm256_add_epi16(diff0, finish_delta_fast(sum_sec0, c8));
        v_sse1 = _mm256_add_epi32(v_sse1, _mm256_madd_epi16(diff1, diff1));

        // 2. Filter 2: primary.
        __m256i max_u8 = r;
        __m256i min_s16 = r;

        const __m256i pn = tap_pair_sum_minmax_fast(
            in_row, po1, &r, &v_pri_thresh, &v_pri_damp, &max_u8, &min_s16);
        const __m256i pf = tap_pair_sum_minmax_fast(
            in_row, po2, &r, &v_pri_thresh, &v_pri_damp, &max_u8, &min_s16);
        const __m256i sum_pri = compute_sum_pri_avx2(pn, pf, &v_pri_thresh);

        const __m256i diff2 =
            _mm256_add_epi16(diff0, finish_delta_fast(sum_pri, c8));
        v_sse2 = _mm256_add_epi32(v_sse2, _mm256_madd_epi16(diff2, diff2));

        // 3. Filter 3: directional secondary + combined.
        const __m256i snd1 = tap_pair_sum_minmax_fast(
            in_row, s1o1, &r, &v_sec_thresh, &v_sec_damp, &max_u8, &min_s16);
        const __m256i snd2 = tap_pair_sum_minmax_fast(
            in_row, s2o1, &r, &v_sec_thresh, &v_sec_damp, &max_u8, &min_s16);
        const __m256i sec_neard = _mm256_add_epi16(snd1, snd2);
        __m256i sum_secd = _mm256_add_epi16(sec_neard, sec_neard);

        const __m256i sfd1 = tap_pair_sum_minmax_fast(
            in_row, s1o2, &r, &v_sec_thresh, &v_sec_damp, &max_u8, &min_s16);
        sum_secd = _mm256_add_epi16(sum_secd, sfd1);

        const __m256i sfd2 = tap_pair_sum_minmax_fast(
            in_row, s2o2, &r, &v_sec_thresh, &v_sec_damp, &max_u8, &min_s16);
        sum_secd = _mm256_add_epi16(sum_secd, sfd2);

        const __m256i sum_tot = _mm256_add_epi16(sum_pri, sum_secd);
        const __m256i max_s16 = _mm256_and_si256(max_u8, cdef_large_value_mask);
        __m256i res3 = _mm256_add_epi16(r, finish_delta_fast(sum_tot, c8));
        res3 = _mm256_min_epi16(_mm256_max_epi16(res3, min_s16), max_s16);
        const __m256i diff3 =
            _mm256_add_epi16(_mm256_sub_epi16(res3, r), diff0);
        v_sse3 = _mm256_add_epi32(v_sse3, _mm256_madd_epi16(diff3, diff3));
      }
    }
  }

  if (pli < 2) {
    mse[0] = hsum_u32_avx2(v_sse0);
    mse[1] = hsum_u32_avx2(v_sse1);
    mse[2] = hsum_u32_avx2(v_sse2);
    mse[3] = hsum_u32_avx2(v_sse3);
  } else {
    mse[0] += hsum_u32_avx2(v_sse0);
    mse[1] += hsum_u32_avx2(v_sse1);
    mse[2] += hsum_u32_avx2(v_sse2);
    mse[3] += hsum_u32_avx2(v_sse3);
  }
}
