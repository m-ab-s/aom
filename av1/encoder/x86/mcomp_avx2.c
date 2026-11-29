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
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/x86/synonyms_avx2.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/mcomp.h"

static AOM_FORCE_INLINE __m128i loadu_2x64_128(const void *lo, const void *hi) {
  return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)lo),
                            _mm_loadl_epi64((const __m128i *)hi));
}

// Parallel 4x32-bit row load tree (3-cycle depth vs 12-cycle vpinsrd chain).
static AOM_FORCE_INLINE __m128i loadu_4x32_128(const uint8_t *p,
                                               ptrdiff_t stride) {
  uint32_t v0, v1, v2, v3;
  memcpy(&v0, p, sizeof(v0));
  memcpy(&v1, p + stride, sizeof(v1));
  memcpy(&v2, p + 2 * stride, sizeof(v2));
  memcpy(&v3, p + 3 * stride, sizeof(v3));
  const __m128i r01 = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)v0),
                                         _mm_cvtsi32_si128((int)v1));
  const __m128i r23 = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)v2),
                                         _mm_cvtsi32_si128((int)v3));
  return _mm_unpacklo_epi64(r01, r23);
}

// Reduces four _mm256_sad_epu8 accumulators into four unshifted 32-bit SAD
// values in an __m128i without vphaddd.
static AOM_FORCE_INLINE __m128i reduce_4d_lbd_raw_avx2(const __m256i sum[4]) {
  const __m256i p01 = _mm256_or_si256(sum[0], _mm256_slli_epi64(sum[1], 32));
  const __m256i p23 = _mm256_or_si256(sum[2], _mm256_slli_epi64(sum[3], 32));
  const __m256i u = _mm256_add_epi32(_mm256_unpacklo_epi64(p01, p23),
                                     _mm256_unpackhi_epi64(p01, p23));
  return _mm_add_epi32(_mm256_castsi256_si128(u),
                       _mm256_extracti128_si256(u, 1));
}

static AOM_FORCE_INLINE __m128i
reduce_4d_lbd_128_raw_avx2(const __m128i sum[4]) {
  const __m128i p01 = _mm_or_si128(sum[0], _mm_slli_epi64(sum[1], 32));
  const __m128i p23 = _mm_or_si128(sum[2], _mm_slli_epi64(sum[3], 32));
  return _mm_add_epi32(_mm_unpacklo_epi64(p01, p23),
                       _mm_unpackhi_epi64(p01, p23));
}

static AOM_FORCE_INLINE unsigned int reduce_1d_lbd_avx2(const __m256i *sum,
                                                        int is_skip) {
  const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(*sum),
                                     _mm256_extracti128_si256(*sum, 1));
  const __m128i s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
  return ((unsigned int)_mm_cvtsi128_si32(s64)) << is_skip;
}

static AOM_FORCE_INLINE unsigned int reduce_1d_lbd_128_avx2(__m128i sum,
                                                            int is_skip) {
  const __m128i s64 = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
  return ((unsigned int)_mm_cvtsi128_si32(s64)) << is_skip;
}

static AOM_FORCE_INLINE __m128i compute_mvcost_4d_avx2(
    const search_site *s, int diff_row, int diff_col,
    const MV_COST_PARAMS *mv_cost_params, bool is_entropy, int l1_lambda) {
  if (is_entropy) {
    const int r0 = av1_diamond_mv_rate(diff_row + s[0].mv.row,
                                       diff_col + s[0].mv.col, mv_cost_params);
    const int r1 = av1_diamond_mv_rate(diff_row + s[1].mv.row,
                                       diff_col + s[1].mv.col, mv_cost_params);
    const int r2 = av1_diamond_mv_rate(diff_row + s[2].mv.row,
                                       diff_col + s[2].mv.col, mv_cost_params);
    const int r3 = av1_diamond_mv_rate(diff_row + s[3].mv.row,
                                       diff_col + s[3].mv.col, mv_cost_params);
    const __m128i prod =
        _mm_mullo_epi32(_mm_setr_epi32(r0, r1, r2, r3),
                        _mm_set1_epi32(mv_cost_params->sad_per_bit));
    return _mm_srli_epi32(
        _mm_add_epi32(prod, _mm_set1_epi32(1 << (AV1_PROB_COST_SHIFT - 1))),
        AV1_PROB_COST_SHIFT);
  }
  if (l1_lambda == 0) return _mm_setzero_si128();
  const int c0 = abs(diff_row + s[0].mv.row) + abs(diff_col + s[0].mv.col);
  const int c1 = abs(diff_row + s[1].mv.row) + abs(diff_col + s[1].mv.col);
  const int c2 = abs(diff_row + s[2].mv.row) + abs(diff_col + s[2].mv.col);
  const int c3 = abs(diff_row + s[3].mv.row) + abs(diff_col + s[3].mv.col);
  return _mm_mullo_epi32(_mm_setr_epi32(c0, c1, c2, c3),
                         _mm_set1_epi32(l1_lambda));
}

// Two-stage branchless 4-way update:
//   Stage 1: Reject immediately if all 4 raw SADs are >= bestsad (since
//            mv_cost >= 0). This skips mvcost loads on non-improving batches
//            and prevents LLVM from hoisting mvcost above SAD4D_CODE.
//   Stage 2: Compute exact 4-wide SAD + MV cost and find the global minimum
//            with strict lowest-lane tie-breaking in 6 SIMD instructions.
#define UPDATE_BEST_4D_FAST_AVX2(v_sads_expr, s_ptr)                           \
  do {                                                                         \
    const __m128i v_s_ = (v_sads_expr);                                        \
    const __m128i v_mr_ = _mm_min_epu32(v_s_, v_bestsad);                      \
    const unsigned int eq_r_ = (unsigned int)_mm_movemask_ps(                  \
        _mm_castsi128_ps(_mm_cmpeq_epi32(v_mr_, v_bestsad)));                  \
    if (eq_r_ != 0xfU) {                                                       \
      const __m128i v_mvcost_ = compute_mvcost_4d_avx2(                        \
          (s_ptr), diff_row, diff_col, mv_cost_params, is_entropy, l1_lambda); \
      const __m128i v_total_ = _mm_add_epi32(v_s_, v_mvcost_);                 \
      const __m128i v_min_ = _mm_min_epu32(v_total_, v_bestsad);               \
      const unsigned int eq_ = (unsigned int)_mm_movemask_ps(                  \
          _mm_castsi128_ps(_mm_cmpeq_epi32(v_min_, v_bestsad)));               \
      if (eq_ != 0xfU) {                                                       \
        const __m128i m1_ = _mm_min_epu32(                                     \
            v_total_, _mm_shuffle_epi32(v_total_, _MM_SHUFFLE(1, 0, 3, 2)));   \
        const __m128i m2_ = _mm_min_epu32(                                     \
            m1_, _mm_shuffle_epi32(m1_, _MM_SHUFFLE(2, 3, 0, 1)));             \
        const unsigned int hit_ = (unsigned int)_mm_movemask_ps(               \
            _mm_castsi128_ps(_mm_cmpeq_epi32(v_total_, m2_)));                 \
        v_bestsad = m2_;                                                       \
        best_site = &(s_ptr)[aom_ctz(hit_)];                                   \
      }                                                                        \
    }                                                                          \
  } while (0)

// Specialized kernels below are marked AOM_NOINLINE so each keeps dedicated
// YMM register allocation, enables tail-call dispatch from
// av1_diamond_search_sad_avx2(), and bounds -O0 stack usage.
#define DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(NAME, PRELOAD_CODE, SAD4D_CODE,      \
                                          SAD1D_EXPR)                          \
  static AOM_NOINLINE int NAME(FULLPEL_MV start_mv, unsigned int start_mv_sad, \
                               const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,  \
                               int tot_steps, int *num00, FULLPEL_MV *best_mv, \
                               FULLPEL_MV *second_best_mv) {                   \
    const int is_skip = (ms_params->sdx4df != ms_params->vfp->sdx4df) ? 1 : 0; \
    const struct buf_2d *const src = ms_params->ms_buffers.src;                \
    const struct buf_2d *const ref = ms_params->ms_buffers.ref;                \
    const uint8_t *const src_buf = src->buf;                                   \
    const ptrdiff_t ss =                                                       \
        is_skip ? (ptrdiff_t)src->stride * 2 : (ptrdiff_t)src->stride;         \
    const ptrdiff_t rs =                                                       \
        is_skip ? (ptrdiff_t)ref->stride * 2 : (ptrdiff_t)ref->stride;         \
    const MV_COST_PARAMS *const mv_cost_params = &ms_params->mv_cost_params;   \
    const MV_COST_TYPE cost_type = mv_cost_params->mv_cost_type;               \
    const bool is_entropy = (cost_type == MV_COST_ENTROPY);                    \
    const int l1_lambda = is_entropy ? 0 : av1_diamond_l1_lambda(cost_type);   \
    const search_site_config *const cfg = ms_params->search_sites;             \
    const FullMvLimits *const mv_limits = &ms_params->mv_limits;               \
                                                                               \
    int is_off_center = 0;                                                     \
    int num_center_steps = 0;                                                  \
    FULLPEL_MV cur_best_mv = start_mv;                                         \
    FULLPEL_MV tmp_second_best_mv =                                            \
        second_best_mv ? *second_best_mv : cur_best_mv;                        \
    const uint8_t *best_addr = get_buf_from_fullmv(ref, &start_mv);            \
    unsigned int bestsad = start_mv_sad;                                       \
                                                                               \
    int diff_row = cur_best_mv.row - mv_cost_params->full_ref_mv.row;          \
    int diff_col = cur_best_mv.col - mv_cost_params->full_ref_mv.col;          \
    int mv_margin = av1_compute_mv_margin(&cur_best_mv, mv_limits);            \
                                                                               \
    PRELOAD_CODE                                                               \
                                                                               \
    for (int step = tot_steps - 1; step >= 0; --step) {                        \
      const search_site *const site = cfg->site[step];                         \
      const search_site *s = site + 1;                                         \
      const int num_searches = cfg->searches_per_step[step];                   \
      const search_site *const s_end = s + num_searches;                       \
      const search_site *best_site = NULL;                                     \
                                                                               \
      const int r = cfg->radius[step];                                         \
      if (r <= mv_margin) {                                                    \
        assert((num_searches & 3) == 0);                                       \
        __m128i v_bestsad = _mm_set1_epi32((int)bestsad);                      \
        for (; s < s_end; s += 4) {                                            \
          __m128i v_raw_sads;                                                  \
          SAD4D_CODE                                                           \
          const __m128i v_sads =                                               \
              is_skip ? _mm_add_epi32(v_raw_sads, v_raw_sads) : v_raw_sads;    \
          UPDATE_BEST_4D_FAST_AVX2(v_sads, s);                                 \
        }                                                                      \
        bestsad = (unsigned int)_mm_cvtsi128_si32(v_bestsad);                  \
      } else {                                                                 \
        for (; s < s_end; ++s) {                                               \
          const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,            \
                                       cur_best_mv.col + s->mv.col };          \
          if (av1_is_fullmv_in_range(mv_limits, this_mv)) {                    \
            const uint8_t *const check_here = best_addr + s->offset;           \
            unsigned int thissad = (SAD1D_EXPR);                               \
            if (thissad < bestsad) {                                           \
              const int cand_diff_row = diff_row + s->mv.row;                  \
              const int cand_diff_col = diff_col + s->mv.col;                  \
              thissad += av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,  \
                                                mv_cost_params, is_entropy,    \
                                                l1_lambda);                    \
              if (thissad < bestsad) {                                         \
                bestsad = thissad;                                             \
                best_site = s;                                                 \
              }                                                                \
            }                                                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
                                                                               \
      if (best_site != NULL) {                                                 \
        tmp_second_best_mv = cur_best_mv;                                      \
        cur_best_mv.row += best_site->mv.row;                                  \
        cur_best_mv.col += best_site->mv.col;                                  \
        diff_row += best_site->mv.row;                                         \
        diff_col += best_site->mv.col;                                         \
        best_addr += best_site->offset;                                        \
        mv_margin = av1_compute_mv_margin(&cur_best_mv, mv_limits);            \
        is_off_center = 1;                                                     \
      }                                                                        \
                                                                               \
      if (is_off_center == 0) num_center_steps++;                              \
                                                                               \
      if (best_site == NULL && step > 2) {                                     \
        int next_step_size = cfg->radius[step - 1];                            \
        while (next_step_size == cfg->radius[step] && step > 2) {              \
          num_center_steps++;                                                  \
          --step;                                                              \
          next_step_size = cfg->radius[step - 1];                              \
        }                                                                      \
      }                                                                        \
    }                                                                          \
                                                                               \
    *best_mv = cur_best_mv;                                                    \
    *num00 = num_center_steps;                                                 \
    if (second_best_mv) {                                                      \
      *second_best_mv = tmp_second_best_mv;                                    \
    }                                                                          \
    return (int)bestsad;                                                       \
  }

// =============================================================================
// LowBD AVX2 SAD helpers
// =============================================================================

#define SAD_LBD_16X2_STEP_4D(sv, r0, r1, r2, r3, rs, sum0, sum1, sum2, sum3) \
  do {                                                                       \
    (sum0) = _mm256_add_epi32(                                               \
        (sum0), _mm256_sad_epu8(yy_loadu2_128((r0) + (rs), (r0)), (sv)));    \
    (sum1) = _mm256_add_epi32(                                               \
        (sum1), _mm256_sad_epu8(yy_loadu2_128((r1) + (rs), (r1)), (sv)));    \
    (sum2) = _mm256_add_epi32(                                               \
        (sum2), _mm256_sad_epu8(yy_loadu2_128((r2) + (rs), (r2)), (sv)));    \
    (sum3) = _mm256_add_epi32(                                               \
        (sum3), _mm256_sad_epu8(yy_loadu2_128((r3) + (rs), (r3)), (sv)));    \
  } while (0)

static AOM_FORCE_INLINE __m128i
sad_lbd_16x8_preloaded_4d_avx2(const uint8_t *best_addr, const search_site *s,
                               ptrdiff_t rs, const __m256i sv[4]) {
  const ptrdiff_t rs2 = 2 * rs;
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  __m256i sum[4] = {
    _mm256_sad_epu8(yy_loadu2_128(r0 + rs, r0), sv[0]),
    _mm256_sad_epu8(yy_loadu2_128(r1 + rs, r1), sv[0]),
    _mm256_sad_epu8(yy_loadu2_128(r2 + rs, r2), sv[0]),
    _mm256_sad_epu8(yy_loadu2_128(r3 + rs, r3), sv[0]),
  };
  for (int i = 1; i < 4; ++i) {
    r0 += rs2;
    r1 += rs2;
    r2 += rs2;
    r3 += rs2;
    SAD_LBD_16X2_STEP_4D(sv[i], r0, r1, r2, r3, rs, sum[0], sum[1], sum[2],
                         sum[3]);
  }
  return reduce_4d_lbd_raw_avx2(sum);
}

static AOM_FORCE_INLINE unsigned int sad_lbd_16x8_preloaded_1d_avx2(
    const uint8_t *rp, ptrdiff_t rs, const __m256i sv[4], int is_skip) {
  const ptrdiff_t rs2 = 2 * rs;
  __m256i sum = _mm256_sad_epu8(yy_loadu2_128(rp + rs, rp), sv[0]);
  for (int i = 1; i < 4; ++i) {
    rp += rs2;
    sum = _mm256_add_epi32(sum,
                           _mm256_sad_epu8(yy_loadu2_128(rp + rs, rp), sv[i]));
  }
  return reduce_1d_lbd_avx2(&sum, is_skip);
}

DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(
    diamond_search_lbd_16x8_avx2, __m256i sv[4];
    sv[0] = yy_loadu2_128(src_buf + ss, src_buf);
    sv[1] = yy_loadu2_128(src_buf + 3 * ss, src_buf + 2 * ss);
    sv[2] = yy_loadu2_128(src_buf + 5 * ss, src_buf + 4 * ss);
    sv[3] = yy_loadu2_128(src_buf + 7 * ss, src_buf + 6 * ss);
    , v_raw_sads = sad_lbd_16x8_preloaded_4d_avx2(best_addr, s, rs, sv);
    , sad_lbd_16x8_preloaded_1d_avx2(check_here, rs, sv, is_skip))

static AOM_FORCE_INLINE __m128i
sad_lbd_16x16_preloaded_4d_avx2(const uint8_t *best_addr, const search_site *s,
                                ptrdiff_t rs, const __m256i sv[8]) {
  const ptrdiff_t rs2 = 2 * rs;
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  __m256i sum[4] = {
    _mm256_sad_epu8(yy_loadu2_128(r0 + rs, r0), sv[0]),
    _mm256_sad_epu8(yy_loadu2_128(r1 + rs, r1), sv[0]),
    _mm256_sad_epu8(yy_loadu2_128(r2 + rs, r2), sv[0]),
    _mm256_sad_epu8(yy_loadu2_128(r3 + rs, r3), sv[0]),
  };
  for (int i = 1; i < 8; ++i) {
    r0 += rs2;
    r1 += rs2;
    r2 += rs2;
    r3 += rs2;
    SAD_LBD_16X2_STEP_4D(sv[i], r0, r1, r2, r3, rs, sum[0], sum[1], sum[2],
                         sum[3]);
  }
  return reduce_4d_lbd_raw_avx2(sum);
}

static AOM_FORCE_INLINE unsigned int sad_lbd_16x16_preloaded_1d_avx2(
    const uint8_t *rp, ptrdiff_t rs, const __m256i sv[8], int is_skip) {
  const ptrdiff_t rs2 = 2 * rs;
  __m256i sum = _mm256_sad_epu8(yy_loadu2_128(rp + rs, rp), sv[0]);
  for (int i = 1; i < 8; ++i) {
    rp += rs2;
    sum = _mm256_add_epi32(sum,
                           _mm256_sad_epu8(yy_loadu2_128(rp + rs, rp), sv[i]));
  }
  return reduce_1d_lbd_avx2(&sum, is_skip);
}

DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(
    diamond_search_lbd_16x16_avx2, __m256i sv[8];
    sv[0] = yy_loadu2_128(src_buf + ss, src_buf);
    sv[1] = yy_loadu2_128(src_buf + 3 * ss, src_buf + 2 * ss);
    sv[2] = yy_loadu2_128(src_buf + 5 * ss, src_buf + 4 * ss);
    sv[3] = yy_loadu2_128(src_buf + 7 * ss, src_buf + 6 * ss);
    sv[4] = yy_loadu2_128(src_buf + 9 * ss, src_buf + 8 * ss);
    sv[5] = yy_loadu2_128(src_buf + 11 * ss, src_buf + 10 * ss);
    sv[6] = yy_loadu2_128(src_buf + 13 * ss, src_buf + 12 * ss);
    sv[7] = yy_loadu2_128(src_buf + 15 * ss, src_buf + 14 * ss);
    , v_raw_sads = sad_lbd_16x16_preloaded_4d_avx2(best_addr, s, rs, sv);
    , sad_lbd_16x16_preloaded_1d_avx2(check_here, rs, sv, is_skip))

#define SAD_LBD_8X2_STEP_4D(sv, r0, r1, r2, r3, rs, sum0, sum1, sum2, sum3) \
  do {                                                                      \
    (sum0) = _mm_add_epi32(                                                 \
        (sum0), _mm_sad_epu8(loadu_2x64_128((r0), (r0) + (rs)), (sv)));     \
    (sum1) = _mm_add_epi32(                                                 \
        (sum1), _mm_sad_epu8(loadu_2x64_128((r1), (r1) + (rs)), (sv)));     \
    (sum2) = _mm_add_epi32(                                                 \
        (sum2), _mm_sad_epu8(loadu_2x64_128((r2), (r2) + (rs)), (sv)));     \
    (sum3) = _mm_add_epi32(                                                 \
        (sum3), _mm_sad_epu8(loadu_2x64_128((r3), (r3) + (rs)), (sv)));     \
  } while (0)

static AOM_FORCE_INLINE __m128i
sad_lbd_8x8_preloaded_4d_avx2(const uint8_t *best_addr, const search_site *s,
                              ptrdiff_t rs, const __m128i sv[4]) {
  const ptrdiff_t rs2 = 2 * rs;
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  __m128i sum[4] = {
    _mm_sad_epu8(loadu_2x64_128(r0, r0 + rs), sv[0]),
    _mm_sad_epu8(loadu_2x64_128(r1, r1 + rs), sv[0]),
    _mm_sad_epu8(loadu_2x64_128(r2, r2 + rs), sv[0]),
    _mm_sad_epu8(loadu_2x64_128(r3, r3 + rs), sv[0]),
  };
  for (int i = 1; i < 4; ++i) {
    r0 += rs2;
    r1 += rs2;
    r2 += rs2;
    r3 += rs2;
    SAD_LBD_8X2_STEP_4D(sv[i], r0, r1, r2, r3, rs, sum[0], sum[1], sum[2],
                        sum[3]);
  }
  return reduce_4d_lbd_128_raw_avx2(sum);
}

static AOM_FORCE_INLINE unsigned int sad_lbd_8x8_preloaded_1d_avx2(
    const uint8_t *rp, ptrdiff_t rs, const __m128i sv[4], int is_skip) {
  const ptrdiff_t rs2 = 2 * rs;
  __m128i sum = _mm_sad_epu8(loadu_2x64_128(rp, rp + rs), sv[0]);
  for (int i = 1; i < 4; ++i) {
    rp += rs2;
    sum = _mm_add_epi32(sum, _mm_sad_epu8(loadu_2x64_128(rp, rp + rs), sv[i]));
  }
  return reduce_1d_lbd_128_avx2(sum, is_skip);
}

DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(
    diamond_search_lbd_8x8_avx2, __m128i sv[4];
    sv[0] = loadu_2x64_128(src_buf, src_buf + ss);
    sv[1] = loadu_2x64_128(src_buf + 2 * ss, src_buf + 3 * ss);
    sv[2] = loadu_2x64_128(src_buf + 4 * ss, src_buf + 5 * ss);
    sv[3] = loadu_2x64_128(src_buf + 6 * ss, src_buf + 7 * ss);
    , v_raw_sads = sad_lbd_8x8_preloaded_4d_avx2(best_addr, s, rs, sv);
    , sad_lbd_8x8_preloaded_1d_avx2(check_here, rs, sv, is_skip))

static AOM_FORCE_INLINE __m128i
sad_lbd_4x4_preloaded_4d_avx2(const uint8_t *best_addr, const search_site *s,
                              ptrdiff_t rs, __m128i s0123) {
  const __m128i d[4] = {
    _mm_sad_epu8(loadu_4x32_128(best_addr + s[0].offset, rs), s0123),
    _mm_sad_epu8(loadu_4x32_128(best_addr + s[1].offset, rs), s0123),
    _mm_sad_epu8(loadu_4x32_128(best_addr + s[2].offset, rs), s0123),
    _mm_sad_epu8(loadu_4x32_128(best_addr + s[3].offset, rs), s0123),
  };
  return reduce_4d_lbd_128_raw_avx2(d);
}

static AOM_FORCE_INLINE unsigned int sad_lbd_4x4_preloaded_1d_avx2(
    const uint8_t *rp, ptrdiff_t rs, __m128i s0123, int is_skip) {
  return reduce_1d_lbd_128_avx2(_mm_sad_epu8(loadu_4x32_128(rp, rs), s0123),
                                is_skip);
}

DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(
    diamond_search_lbd_4x4_avx2,
    const __m128i s0123 = loadu_4x32_128(src_buf, ss);
    , v_raw_sads = sad_lbd_4x4_preloaded_4d_avx2(best_addr, s, rs, s0123);
    , sad_lbd_4x4_preloaded_1d_avx2(check_here, rs, s0123, is_skip))

#define SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, off, sum0, sum1, sum2, sum3) \
  do {                                                                       \
    const __m256i sv = yy_loadu_256((sp) + (off));                           \
    (sum0) = _mm256_add_epi32(                                               \
        (sum0), _mm256_sad_epu8(yy_loadu_256((r0) + (off)), sv));            \
    (sum1) = _mm256_add_epi32(                                               \
        (sum1), _mm256_sad_epu8(yy_loadu_256((r1) + (off)), sv));            \
    (sum2) = _mm256_add_epi32(                                               \
        (sum2), _mm256_sad_epu8(yy_loadu_256((r2) + (off)), sv));            \
    (sum3) = _mm256_add_epi32(                                               \
        (sum3), _mm256_sad_epu8(yy_loadu_256((r3) + (off)), sv));            \
  } while (0)

static AOM_FORCE_INLINE __m128i sad_lbd_16xN_4d_avx2(const uint8_t *sp,
                                                     ptrdiff_t ss,
                                                     const uint8_t *best_addr,
                                                     const search_site *s,
                                                     ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 4 && (eff_h & 1) == 0);
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  __m256i sv = yy_loadu2_128(sp + ss, sp);
  __m256i sum0 = _mm256_sad_epu8(yy_loadu2_128(r0 + rs, r0), sv);
  __m256i sum1 = _mm256_sad_epu8(yy_loadu2_128(r1 + rs, r1), sv);
  __m256i sum2 = _mm256_sad_epu8(yy_loadu2_128(r2 + rs, r2), sv);
  __m256i sum3 = _mm256_sad_epu8(yy_loadu2_128(r3 + rs, r3), sv);
  for (int row = 2; row < eff_h; row += 2) {
    sp += 2 * ss;
    r0 += 2 * rs;
    r1 += 2 * rs;
    r2 += 2 * rs;
    r3 += 2 * rs;
    sv = yy_loadu2_128(sp + ss, sp);
    SAD_LBD_16X2_STEP_4D(sv, r0, r1, r2, r3, rs, sum0, sum1, sum2, sum3);
  }
  const __m256i sums[4] = { sum0, sum1, sum2, sum3 };
  return reduce_4d_lbd_raw_avx2(sums);
}

static AOM_FORCE_INLINE __m128i sad_lbd_32xN_4d_avx2(const uint8_t *sp,
                                                     ptrdiff_t ss,
                                                     const uint8_t *best_addr,
                                                     const search_site *s,
                                                     ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 4 && (eff_h & 1) == 0);
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint8_t *r0 = best_addr + o0;
  const uint8_t *r2 = best_addr + o2;
  // Batch 1 at r == 1 on skip_32xN: r3 == r0 + rs and r1 == r2 + rs (50% fewer
  // ref loads, zero shuffles).
  if (o3 - o0 == rs && o1 - o2 == rs) {
    __m256i sv_prev = yy_loadu_256(sp);
    __m256i sum0 = _mm256_sad_epu8(yy_loadu_256(r0), sv_prev);
    __m256i sum2 = _mm256_sad_epu8(yy_loadu_256(r2), sv_prev);
    sp += ss;
    r0 += rs;
    r2 += rs;
    __m256i sv = yy_loadu_256(sp);
    __m256i rv0 = yy_loadu_256(r0);
    __m256i rv2 = yy_loadu_256(r2);
    sum0 = _mm256_add_epi32(sum0, _mm256_sad_epu8(rv0, sv));
    __m256i sum3 = _mm256_sad_epu8(rv0, sv_prev);
    sum2 = _mm256_add_epi32(sum2, _mm256_sad_epu8(rv2, sv));
    __m256i sum1 = _mm256_sad_epu8(rv2, sv_prev);
    sv_prev = sv;
    for (int row = 2; row < eff_h; ++row) {
      sp += ss;
      r0 += rs;
      r2 += rs;
      sv = yy_loadu_256(sp);
      rv0 = yy_loadu_256(r0);
      rv2 = yy_loadu_256(r2);
      sum0 = _mm256_add_epi32(sum0, _mm256_sad_epu8(rv0, sv));
      sum3 = _mm256_add_epi32(sum3, _mm256_sad_epu8(rv0, sv_prev));
      sum2 = _mm256_add_epi32(sum2, _mm256_sad_epu8(rv2, sv));
      sum1 = _mm256_add_epi32(sum1, _mm256_sad_epu8(rv2, sv_prev));
      sv_prev = sv;
    }
    sum3 =
        _mm256_add_epi32(sum3, _mm256_sad_epu8(yy_loadu_256(r0 + rs), sv_prev));
    sum1 =
        _mm256_add_epi32(sum1, _mm256_sad_epu8(yy_loadu_256(r2 + rs), sv_prev));
    const __m256i sums[4] = { sum0, sum1, sum2, sum3 };
    return reduce_4d_lbd_raw_avx2(sums);
  }
  const uint8_t *r1 = best_addr + o1;
  const uint8_t *r3 = best_addr + o3;
  const __m256i sv0 = yy_loadu_256(sp);
  __m256i sum0 = _mm256_sad_epu8(yy_loadu_256(r0), sv0);
  __m256i sum1 = _mm256_sad_epu8(yy_loadu_256(r1), sv0);
  __m256i sum2 = _mm256_sad_epu8(yy_loadu_256(r2), sv0);
  __m256i sum3 = _mm256_sad_epu8(yy_loadu_256(r3), sv0);
  sp += ss;
  r0 += rs;
  r1 += rs;
  r2 += rs;
  r3 += rs;
  SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 0, sum0, sum1, sum2, sum3);
  for (int row = 2; row < eff_h; row += 2) {
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 0, sum0, sum1, sum2, sum3);
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 0, sum0, sum1, sum2, sum3);
  }
  const __m256i sums[4] = { sum0, sum1, sum2, sum3 };
  return reduce_4d_lbd_raw_avx2(sums);
}

static AOM_FORCE_INLINE __m128i sad_lbd_64xN_4d_avx2(const uint8_t *sp,
                                                     ptrdiff_t ss,
                                                     const uint8_t *best_addr,
                                                     const search_site *s,
                                                     ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 4 && (eff_h & 1) == 0);
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint8_t *r0 = best_addr + o0;
  const uint8_t *r2 = best_addr + o2;
  // Batch 1 at r == 1 on skip_64xN: 50% fewer ref loads, zero shuffles.
  if (o3 - o0 == rs && o1 - o2 == rs) {
    __m256i svp0 = yy_loadu_256(sp);
    __m256i svp1 = yy_loadu_256(sp + 32);
    __m256i sum0 =
        _mm256_add_epi32(_mm256_sad_epu8(yy_loadu_256(r0), svp0),
                         _mm256_sad_epu8(yy_loadu_256(r0 + 32), svp1));
    __m256i sum2 =
        _mm256_add_epi32(_mm256_sad_epu8(yy_loadu_256(r2), svp0),
                         _mm256_sad_epu8(yy_loadu_256(r2 + 32), svp1));
    __m256i sum3 = _mm256_setzero_si256();
    __m256i sum1 = _mm256_setzero_si256();
    for (int row = 1; row < eff_h; ++row) {
      sp += ss;
      r0 += rs;
      r2 += rs;
      const __m256i sv0 = yy_loadu_256(sp);
      const __m256i rv0_0 = yy_loadu_256(r0);
      const __m256i rv2_0 = yy_loadu_256(r2);
      sum0 = _mm256_add_epi32(sum0, _mm256_sad_epu8(rv0_0, sv0));
      sum3 = _mm256_add_epi32(sum3, _mm256_sad_epu8(rv0_0, svp0));
      sum2 = _mm256_add_epi32(sum2, _mm256_sad_epu8(rv2_0, sv0));
      sum1 = _mm256_add_epi32(sum1, _mm256_sad_epu8(rv2_0, svp0));
      svp0 = sv0;
      const __m256i sv1 = yy_loadu_256(sp + 32);
      const __m256i rv0_1 = yy_loadu_256(r0 + 32);
      const __m256i rv2_1 = yy_loadu_256(r2 + 32);
      sum0 = _mm256_add_epi32(sum0, _mm256_sad_epu8(rv0_1, sv1));
      sum3 = _mm256_add_epi32(sum3, _mm256_sad_epu8(rv0_1, svp1));
      sum2 = _mm256_add_epi32(sum2, _mm256_sad_epu8(rv2_1, sv1));
      sum1 = _mm256_add_epi32(sum1, _mm256_sad_epu8(rv2_1, svp1));
      svp1 = sv1;
    }
    r0 += rs;
    r2 += rs;
    sum3 = _mm256_add_epi32(sum3, _mm256_sad_epu8(yy_loadu_256(r0), svp0));
    sum3 = _mm256_add_epi32(sum3, _mm256_sad_epu8(yy_loadu_256(r0 + 32), svp1));
    sum1 = _mm256_add_epi32(sum1, _mm256_sad_epu8(yy_loadu_256(r2), svp0));
    sum1 = _mm256_add_epi32(sum1, _mm256_sad_epu8(yy_loadu_256(r2 + 32), svp1));
    const __m256i sums[4] = { sum0, sum1, sum2, sum3 };
    return reduce_4d_lbd_raw_avx2(sums);
  }
  const uint8_t *r1 = best_addr + o1;
  const uint8_t *r3 = best_addr + o3;
  const __m256i sv0 = yy_loadu_256(sp);
  __m256i sum0 = _mm256_sad_epu8(yy_loadu_256(r0), sv0);
  __m256i sum1 = _mm256_sad_epu8(yy_loadu_256(r1), sv0);
  __m256i sum2 = _mm256_sad_epu8(yy_loadu_256(r2), sv0);
  __m256i sum3 = _mm256_sad_epu8(yy_loadu_256(r3), sv0);
  SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 32, sum0, sum1, sum2, sum3);
  sp += ss;
  r0 += rs;
  r1 += rs;
  r2 += rs;
  r3 += rs;
  SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 0, sum0, sum1, sum2, sum3);
  SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 32, sum0, sum1, sum2, sum3);
  for (int row = 2; row < eff_h; row += 2) {
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 0, sum0, sum1, sum2, sum3);
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 32, sum0, sum1, sum2, sum3);
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 0, sum0, sum1, sum2, sum3);
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 32, sum0, sum1, sum2, sum3);
  }
  const __m256i sums[4] = { sum0, sum1, sum2, sum3 };
  return reduce_4d_lbd_raw_avx2(sums);
}

static AOM_FORCE_INLINE __m128i sad_lbd_128xN_4d_avx2(const uint8_t *sp,
                                                      ptrdiff_t ss,
                                                      const uint8_t *best_addr,
                                                      const search_site *s,
                                                      ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 4);
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  const __m256i sv0 = yy_loadu_256(sp);
  __m256i sum0 = _mm256_sad_epu8(yy_loadu_256(r0), sv0);
  __m256i sum1 = _mm256_sad_epu8(yy_loadu_256(r1), sv0);
  __m256i sum2 = _mm256_sad_epu8(yy_loadu_256(r2), sv0);
  __m256i sum3 = _mm256_sad_epu8(yy_loadu_256(r3), sv0);
  SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 32, sum0, sum1, sum2, sum3);
  SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 64, sum0, sum1, sum2, sum3);
  SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 96, sum0, sum1, sum2, sum3);
  for (int row = 1; row < eff_h; ++row) {
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 0, sum0, sum1, sum2, sum3);
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 32, sum0, sum1, sum2, sum3);
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 64, sum0, sum1, sum2, sum3);
    SAD_LBD_32B_STEP_4D(sp, r0, r1, r2, r3, 96, sum0, sum1, sum2, sum3);
  }
  const __m256i sums[4] = { sum0, sum1, sum2, sum3 };
  return reduce_4d_lbd_raw_avx2(sums);
}

static AOM_NOINLINE int diamond_search_lbd_wide_avx2(
    FULLPEL_MV start_mv, unsigned int start_mv_sad,
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, int tot_steps, int *num00,
    FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv) {
  const BLOCK_SIZE bsize = ms_params->bsize;
  const int is_skip = (ms_params->sdx4df != ms_params->vfp->sdx4df) ? 1 : 0;
  const int w = block_size_wide[bsize];
  const int eff_h =
      is_skip ? (block_size_high[bsize] >> 1) : block_size_high[bsize];
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const uint8_t *const src_buf = src->buf;
  const ptrdiff_t ss =
      is_skip ? (ptrdiff_t)src->stride * 2 : (ptrdiff_t)src->stride;
  const ptrdiff_t rs =
      is_skip ? (ptrdiff_t)ref->stride * 2 : (ptrdiff_t)ref->stride;
  const MV_COST_PARAMS *const mv_cost_params = &ms_params->mv_cost_params;
  const MV_COST_TYPE cost_type = mv_cost_params->mv_cost_type;
  const bool is_entropy = (cost_type == MV_COST_ENTROPY);
  const int l1_lambda = is_entropy ? 0 : av1_diamond_l1_lambda(cost_type);
  const search_site_config *const cfg = ms_params->search_sites;
  const FullMvLimits *const mv_limits = &ms_params->mv_limits;

  int is_off_center = 0;
  int num_center_steps = 0;
  FULLPEL_MV cur_best_mv = start_mv;
  FULLPEL_MV tmp_second_best_mv =
      second_best_mv ? *second_best_mv : cur_best_mv;
  const uint8_t *best_addr = get_buf_from_fullmv(ref, &start_mv);
  unsigned int bestsad = start_mv_sad;

  int diff_row = cur_best_mv.row - mv_cost_params->full_ref_mv.row;
  int diff_col = cur_best_mv.col - mv_cost_params->full_ref_mv.col;
  int mv_margin = av1_compute_mv_margin(&cur_best_mv, mv_limits);

  for (int step = tot_steps - 1; step >= 0; --step) {
    const search_site *const site = cfg->site[step];
    const search_site *s = site + 1;
    const int num_searches = cfg->searches_per_step[step];
    const search_site *const s_end = s + num_searches;
    const search_site *best_site = NULL;

    const int r = cfg->radius[step];
    if (r <= mv_margin) {
      assert((num_searches & 3) == 0);
      __m128i v_bestsad = _mm_set1_epi32((int)bestsad);
      for (; s < s_end; s += 4) {
        __m128i v_raw_sads;
        switch (w) {
          case 32:
            v_raw_sads =
                sad_lbd_32xN_4d_avx2(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          case 64:
            v_raw_sads =
                sad_lbd_64xN_4d_avx2(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          case 128:
            v_raw_sads =
                sad_lbd_128xN_4d_avx2(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          default:
            assert(w == 16);
            v_raw_sads =
                sad_lbd_16xN_4d_avx2(src_buf, ss, best_addr, s, rs, eff_h);
            break;
        }
        const __m128i v_sads =
            is_skip ? _mm_add_epi32(v_raw_sads, v_raw_sads) : v_raw_sads;
        UPDATE_BEST_4D_FAST_AVX2(v_sads, s);
      }
      bestsad = (unsigned int)_mm_cvtsi128_si32(v_bestsad);
    } else {
      for (; s < s_end; ++s) {
        const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,
                                     cur_best_mv.col + s->mv.col };
        if (av1_is_fullmv_in_range(mv_limits, this_mv)) {
          const uint8_t *const check_here = best_addr + s->offset;
          unsigned int thissad =
              ms_params->sdf(src_buf, src->stride, check_here, ref->stride);
          if (thissad < bestsad) {
            const int cand_diff_row = diff_row + s->mv.row;
            const int cand_diff_col = diff_col + s->mv.col;
            thissad +=
                av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,
                                       mv_cost_params, is_entropy, l1_lambda);
            if (thissad < bestsad) {
              bestsad = thissad;
              best_site = s;
            }
          }
        }
      }
    }

    if (best_site != NULL) {
      tmp_second_best_mv = cur_best_mv;
      cur_best_mv.row += best_site->mv.row;
      cur_best_mv.col += best_site->mv.col;
      diff_row += best_site->mv.row;
      diff_col += best_site->mv.col;
      best_addr += best_site->offset;
      mv_margin = av1_compute_mv_margin(&cur_best_mv, mv_limits);
      is_off_center = 1;
    }

    if (is_off_center == 0) num_center_steps++;

    if (best_site == NULL && step > 2) {
      int next_step_size = cfg->radius[step - 1];
      while (next_step_size == cfg->radius[step] && step > 2) {
        num_center_steps++;
        --step;
        next_step_size = cfg->radius[step - 1];
      }
    }
  }

  *best_mv = cur_best_mv;
  *num00 = num_center_steps;
  if (second_best_mv) {
    *second_best_mv = tmp_second_best_mv;
  }
  return (int)bestsad;
}

// =============================================================================
// HighBD AVX2 SAD helpers (8/10/12-bit exact bit-shift semantics)
// =============================================================================

#if CONFIG_AV1_HIGHBITDEPTH

static AOM_FORCE_INLINE __m128i reduce_4d_hbd_epi32_avx2(const __m256i v[4]) {
  const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(v[0], v[1]),
                                       _mm256_unpackhi_epi32(v[0], v[1]));
  const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(v[2], v[3]),
                                       _mm256_unpackhi_epi32(v[2], v[3]));
  const __m256i u = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23),
                                     _mm256_unpackhi_epi64(s01, s23));
  return _mm_add_epi32(_mm256_castsi256_si128(u),
                       _mm256_extracti128_si256(u, 1));
}

static AOM_FORCE_INLINE unsigned int reduce_1d_hbd_epi32_avx2(
    const __m256i *v) {
  const __m256i u = _mm256_add_epi32(*v, _mm256_srli_si256(*v, 8));
  __m128i lo =
      _mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1));
  lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
  return (unsigned int)_mm_cvtsi128_si32(lo);
}

static AOM_FORCE_INLINE unsigned int apply_hbd_shift_1d(unsigned int sad,
                                                        int hbd_rshift) {
  return hbd_rshift < 0 ? (sad << 1) : (sad >> hbd_rshift);
}

static AOM_FORCE_INLINE __m128i apply_hbd_shift_4d(__m128i v_raw,
                                                   int hbd_rshift) {
  return hbd_rshift < 0 ? _mm_add_epi32(v_raw, v_raw)
                        : _mm_srl_epi32(v_raw, _mm_cvtsi32_si128(hbd_rshift));
}

#define DEFINE_DIAMOND_HBD_KERNEL(NAME, PRELOAD_CODE, SAD4D_CODE, SAD1D_EXPR)  \
  static AOM_NOINLINE int NAME(FULLPEL_MV start_mv, unsigned int start_mv_sad, \
                               const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,  \
                               int tot_steps, int *num00, FULLPEL_MV *best_mv, \
                               FULLPEL_MV *second_best_mv) {                   \
    const BLOCK_SIZE bsize = ms_params->bsize;                                 \
    const int is_skip = (ms_params->sdx4df != ms_params->vfp->sdx4df) ? 1 : 0; \
    const int eff_h =                                                          \
        is_skip ? (block_size_high[bsize] >> 1) : block_size_high[bsize];      \
    const int hbd_rshift = ((int)ms_params->bit_depth - 8) - is_skip;          \
    const struct buf_2d *const src = ms_params->ms_buffers.src;                \
    const struct buf_2d *const ref = ms_params->ms_buffers.ref;                \
    const uint16_t *const src_buf = CONVERT_TO_SHORTPTR(src->buf);             \
    const ptrdiff_t ss =                                                       \
        is_skip ? (ptrdiff_t)src->stride * 2 : (ptrdiff_t)src->stride;         \
    const ptrdiff_t rs =                                                       \
        is_skip ? (ptrdiff_t)ref->stride * 2 : (ptrdiff_t)ref->stride;         \
    const MV_COST_PARAMS *const mv_cost_params = &ms_params->mv_cost_params;   \
    const MV_COST_TYPE cost_type = mv_cost_params->mv_cost_type;               \
    const bool is_entropy = (cost_type == MV_COST_ENTROPY);                    \
    const int l1_lambda = is_entropy ? 0 : av1_diamond_l1_lambda(cost_type);   \
    const search_site_config *const cfg = ms_params->search_sites;             \
    const FullMvLimits *const mv_limits = &ms_params->mv_limits;               \
    const __m256i ones = _mm256_set1_epi16(1);                                 \
    (void)eff_h;                                                               \
    (void)ones;                                                                \
                                                                               \
    int is_off_center = 0;                                                     \
    int num_center_steps = 0;                                                  \
    FULLPEL_MV cur_best_mv = start_mv;                                         \
    FULLPEL_MV tmp_second_best_mv =                                            \
        second_best_mv ? *second_best_mv : cur_best_mv;                        \
    const uint16_t *best_addr =                                                \
        CONVERT_TO_SHORTPTR(get_buf_from_fullmv(ref, &start_mv));              \
    unsigned int bestsad = start_mv_sad;                                       \
                                                                               \
    int diff_row = cur_best_mv.row - mv_cost_params->full_ref_mv.row;          \
    int diff_col = cur_best_mv.col - mv_cost_params->full_ref_mv.col;          \
    int mv_margin = av1_compute_mv_margin(&cur_best_mv, mv_limits);            \
                                                                               \
    PRELOAD_CODE                                                               \
                                                                               \
    for (int step = tot_steps - 1; step >= 0; --step) {                        \
      const search_site *const site = cfg->site[step];                         \
      const search_site *s = site + 1;                                         \
      const int num_searches = cfg->searches_per_step[step];                   \
      const search_site *const s_end = s + num_searches;                       \
      const search_site *best_site = NULL;                                     \
                                                                               \
      const int r = cfg->radius[step];                                         \
      if (r <= mv_margin) {                                                    \
        assert((num_searches & 3) == 0);                                       \
        __m128i v_bestsad = _mm_set1_epi32((int)bestsad);                      \
        for (; s < s_end; s += 4) {                                            \
          __m128i v_raw_sads;                                                  \
          SAD4D_CODE                                                           \
          const __m128i v_sads = apply_hbd_shift_4d(v_raw_sads, hbd_rshift);   \
          UPDATE_BEST_4D_FAST_AVX2(v_sads, s);                                 \
        }                                                                      \
        bestsad = (unsigned int)_mm_cvtsi128_si32(v_bestsad);                  \
      } else {                                                                 \
        for (; s < s_end; ++s) {                                               \
          const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,            \
                                       cur_best_mv.col + s->mv.col };          \
          if (av1_is_fullmv_in_range(mv_limits, this_mv)) {                    \
            const uint16_t *const check_here = best_addr + s->offset;          \
            unsigned int thissad =                                             \
                apply_hbd_shift_1d((SAD1D_EXPR), hbd_rshift);                  \
            if (thissad < bestsad) {                                           \
              const int cand_diff_row = diff_row + s->mv.row;                  \
              const int cand_diff_col = diff_col + s->mv.col;                  \
              thissad += av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,  \
                                                mv_cost_params, is_entropy,    \
                                                l1_lambda);                    \
              if (thissad < bestsad) {                                         \
                bestsad = thissad;                                             \
                best_site = s;                                                 \
              }                                                                \
            }                                                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
                                                                               \
      if (best_site != NULL) {                                                 \
        tmp_second_best_mv = cur_best_mv;                                      \
        cur_best_mv.row += best_site->mv.row;                                  \
        cur_best_mv.col += best_site->mv.col;                                  \
        diff_row += best_site->mv.row;                                         \
        diff_col += best_site->mv.col;                                         \
        best_addr += best_site->offset;                                        \
        mv_margin = av1_compute_mv_margin(&cur_best_mv, mv_limits);            \
        is_off_center = 1;                                                     \
      }                                                                        \
                                                                               \
      if (is_off_center == 0) num_center_steps++;                              \
                                                                               \
      if (best_site == NULL && step > 2) {                                     \
        int next_step_size = cfg->radius[step - 1];                            \
        while (next_step_size == cfg->radius[step] && step > 2) {              \
          num_center_steps++;                                                  \
          --step;                                                              \
          next_step_size = cfg->radius[step - 1];                              \
        }                                                                      \
      }                                                                        \
    }                                                                          \
                                                                               \
    *best_mv = cur_best_mv;                                                    \
    *num00 = num_center_steps;                                                 \
    if (second_best_mv) {                                                      \
      *second_best_mv = tmp_second_best_mv;                                    \
    }                                                                          \
    return (int)bestsad;                                                       \
  }

// HighBD 8x8: preload 4 YMMs, interleave all 4 refs, fold pairs in 16-bit
// (<= 8 * 4095 = 32760 <= INT16_MAX) so only 2 vpmaddwd are needed.
#define SAD_HBD_8X2_STEP_4D(sv, r0, r1, r2, r3, rs, a0, a1, a2, a3)           \
  do {                                                                        \
    (a0) =                                                                    \
        _mm256_add_epi16((a0), _mm256_abs_epi16(_mm256_sub_epi16(             \
                                   (sv), yy_loadu2_128((r0) + (rs), (r0))))); \
    (a1) =                                                                    \
        _mm256_add_epi16((a1), _mm256_abs_epi16(_mm256_sub_epi16(             \
                                   (sv), yy_loadu2_128((r1) + (rs), (r1))))); \
    (a2) =                                                                    \
        _mm256_add_epi16((a2), _mm256_abs_epi16(_mm256_sub_epi16(             \
                                   (sv), yy_loadu2_128((r2) + (rs), (r2))))); \
    (a3) =                                                                    \
        _mm256_add_epi16((a3), _mm256_abs_epi16(_mm256_sub_epi16(             \
                                   (sv), yy_loadu2_128((r3) + (rs), (r3))))); \
  } while (0)

static AOM_FORCE_INLINE __m128i sad_hbd_8x8_preloaded_4d_avx2(
    const uint16_t *best_addr, const search_site *s, ptrdiff_t rs,
    const __m256i sv[4], const __m256i *ones) {
  const ptrdiff_t rs2 = 2 * rs;
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  __m256i a0 =
      _mm256_abs_epi16(_mm256_sub_epi16(sv[0], yy_loadu2_128(r0 + rs, r0)));
  __m256i a1 =
      _mm256_abs_epi16(_mm256_sub_epi16(sv[0], yy_loadu2_128(r1 + rs, r1)));
  __m256i a2 =
      _mm256_abs_epi16(_mm256_sub_epi16(sv[0], yy_loadu2_128(r2 + rs, r2)));
  __m256i a3 =
      _mm256_abs_epi16(_mm256_sub_epi16(sv[0], yy_loadu2_128(r3 + rs, r3)));
  for (int i = 1; i < 4; ++i) {
    r0 += rs2;
    r1 += rs2;
    r2 += rs2;
    r3 += rs2;
    SAD_HBD_8X2_STEP_4D(sv[i], r0, r1, r2, r3, rs, a0, a1, a2, a3);
  }
  const __m256i t01 = _mm256_add_epi16(_mm256_unpacklo_epi32(a0, a1),
                                       _mm256_unpackhi_epi32(a0, a1));
  const __m256i t23 = _mm256_add_epi16(_mm256_unpacklo_epi32(a2, a3),
                                       _mm256_unpackhi_epi32(a2, a3));
  const __m256i m01 = _mm256_madd_epi16(t01, *ones);
  const __m256i m23 = _mm256_madd_epi16(t23, *ones);
  const __m256i u = _mm256_add_epi32(_mm256_unpacklo_epi64(m01, m23),
                                     _mm256_unpackhi_epi64(m01, m23));
  return _mm_add_epi32(_mm256_castsi256_si128(u),
                       _mm256_extracti128_si256(u, 1));
}

static AOM_FORCE_INLINE unsigned int sad_hbd_8x8_preloaded_1d_avx2(
    const uint16_t *rp, ptrdiff_t rs, const __m256i sv[4],
    const __m256i *ones) {
  const ptrdiff_t rs2 = 2 * rs;
  __m256i a =
      _mm256_abs_epi16(_mm256_sub_epi16(sv[0], yy_loadu2_128(rp + rs, rp)));
  for (int i = 1; i < 4; ++i) {
    rp += rs2;
    a = _mm256_add_epi16(a, _mm256_abs_epi16(_mm256_sub_epi16(
                                sv[i], yy_loadu2_128(rp + rs, rp))));
  }
  const __m256i m = _mm256_madd_epi16(a, *ones);
  return reduce_1d_hbd_epi32_avx2(&m);
}

DEFINE_DIAMOND_HBD_KERNEL(
    diamond_search_hbd_8x8_avx2, __m256i sv[4];
    sv[0] = yy_loadu2_128(src_buf + ss, src_buf);
    sv[1] = yy_loadu2_128(src_buf + 3 * ss, src_buf + 2 * ss);
    sv[2] = yy_loadu2_128(src_buf + 5 * ss, src_buf + 4 * ss);
    sv[3] = yy_loadu2_128(src_buf + 7 * ss, src_buf + 6 * ss);
    , v_raw_sads = sad_hbd_8x8_preloaded_4d_avx2(best_addr, s, rs, sv, &ones);
    , sad_hbd_8x8_preloaded_1d_avx2(check_here, rs, sv, &ones))

// Pure 128-bit HighBD 4x4 kernel with 16-bit fold (single vpmaddwd).
static AOM_FORCE_INLINE __m128i sad_hbd_4x4_preloaded_4d_avx2(
    const uint16_t *best_addr, const search_site *s, ptrdiff_t rs, __m128i s01,
    __m128i s23, __m128i ones128) {
  const ptrdiff_t rs2 = 2 * rs;
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  __m128i d0 = _mm_abs_epi16(_mm_sub_epi16(s01, loadu_2x64_128(r0, r0 + rs)));
  __m128i d1 = _mm_abs_epi16(_mm_sub_epi16(s01, loadu_2x64_128(r1, r1 + rs)));
  __m128i d2 = _mm_abs_epi16(_mm_sub_epi16(s01, loadu_2x64_128(r2, r2 + rs)));
  __m128i d3 = _mm_abs_epi16(_mm_sub_epi16(s01, loadu_2x64_128(r3, r3 + rs)));
  r0 += rs2;
  r1 += rs2;
  r2 += rs2;
  r3 += rs2;
  d0 = _mm_add_epi16(
      d0, _mm_abs_epi16(_mm_sub_epi16(s23, loadu_2x64_128(r0, r0 + rs))));
  d1 = _mm_add_epi16(
      d1, _mm_abs_epi16(_mm_sub_epi16(s23, loadu_2x64_128(r1, r1 + rs))));
  d2 = _mm_add_epi16(
      d2, _mm_abs_epi16(_mm_sub_epi16(s23, loadu_2x64_128(r2, r2 + rs))));
  d3 = _mm_add_epi16(
      d3, _mm_abs_epi16(_mm_sub_epi16(s23, loadu_2x64_128(r3, r3 + rs))));
  const __m128i a01 =
      _mm_add_epi16(_mm_unpacklo_epi64(d0, d1), _mm_unpackhi_epi64(d0, d1));
  const __m128i a23 =
      _mm_add_epi16(_mm_unpacklo_epi64(d2, d3), _mm_unpackhi_epi64(d2, d3));
  const __m128i even = _mm_castps_si128(_mm_shuffle_ps(
      _mm_castsi128_ps(a01), _mm_castsi128_ps(a23), _MM_SHUFFLE(2, 0, 2, 0)));
  const __m128i odd = _mm_castps_si128(_mm_shuffle_ps(
      _mm_castsi128_ps(a01), _mm_castsi128_ps(a23), _MM_SHUFFLE(3, 1, 3, 1)));
  return _mm_madd_epi16(_mm_add_epi16(even, odd), ones128);
}

static AOM_FORCE_INLINE unsigned int sad_hbd_4x4_preloaded_1d_avx2(
    const uint16_t *rp, ptrdiff_t rs, __m128i s01, __m128i s23,
    __m128i ones128) {
  __m128i a = _mm_abs_epi16(_mm_sub_epi16(s01, loadu_2x64_128(rp, rp + rs)));
  rp += 2 * rs;
  a = _mm_add_epi16(
      a, _mm_abs_epi16(_mm_sub_epi16(s23, loadu_2x64_128(rp, rp + rs))));
  __m128i v = _mm_madd_epi16(a, ones128);
  v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
  v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
  return (unsigned int)_mm_cvtsi128_si32(v);
}

DEFINE_DIAMOND_HBD_KERNEL(
    diamond_search_hbd_4x4_avx2, const __m128i ones128 = _mm_set1_epi16(1);
    const __m128i s01 = loadu_2x64_128(src_buf, src_buf + ss);
    const __m128i s23 = loadu_2x64_128(src_buf + 2 * ss, src_buf + 3 * ss);
    , v_raw_sads = sad_hbd_4x4_preloaded_4d_avx2(best_addr, s, rs, s01, s23,
                                                 ones128);
    , sad_hbd_4x4_preloaded_1d_avx2(check_here, rs, s01, s23, ones128))

#define SAD_HBD_16_INIT_4D(sp, r0, r1, r2, r3, off, a0, a1, a2, a3)            \
  do {                                                                         \
    const __m256i sv = yy_loadu_256((sp) + (off));                             \
    (a0) = _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu_256((r0) + (off)))); \
    (a1) = _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu_256((r1) + (off)))); \
    (a2) = _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu_256((r2) + (off)))); \
    (a3) = _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu_256((r3) + (off)))); \
  } while (0)

#define SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, off, a0, a1, a2, a3)      \
  do {                                                                   \
    const __m256i sv = yy_loadu_256((sp) + (off));                       \
    (a0) = _mm256_add_epi16((a0), _mm256_abs_epi16(_mm256_sub_epi16(     \
                                      sv, yy_loadu_256((r0) + (off))))); \
    (a1) = _mm256_add_epi16((a1), _mm256_abs_epi16(_mm256_sub_epi16(     \
                                      sv, yy_loadu_256((r1) + (off))))); \
    (a2) = _mm256_add_epi16((a2), _mm256_abs_epi16(_mm256_sub_epi16(     \
                                      sv, yy_loadu_256((r2) + (off))))); \
    (a3) = _mm256_add_epi16((a3), _mm256_abs_epi16(_mm256_sub_epi16(     \
                                      sv, yy_loadu_256((r3) + (off))))); \
  } while (0)

// Folds four 16-bit accumulators (each lane <= 4 * 4095 = 16380) in 16-bit
// before widening with only 2 vpmaddwd into pair accumulators sum01, sum23.
static AOM_FORCE_INLINE void fold_hbd_4d_pairs_avx2(const __m256i a[4],
                                                    const __m256i *ones,
                                                    __m256i *sum01,
                                                    __m256i *sum23) {
  const __m256i t01 = _mm256_add_epi16(_mm256_unpacklo_epi32(a[0], a[1]),
                                       _mm256_unpackhi_epi32(a[0], a[1]));
  const __m256i t23 = _mm256_add_epi16(_mm256_unpacklo_epi32(a[2], a[3]),
                                       _mm256_unpackhi_epi32(a[2], a[3]));
  *sum01 = _mm256_add_epi32(*sum01, _mm256_madd_epi16(t01, *ones));
  *sum23 = _mm256_add_epi32(*sum23, _mm256_madd_epi16(t23, *ones));
}

static AOM_FORCE_INLINE __m128i reduce_hbd_4d_pairs_avx2(const __m256i *sum01,
                                                         const __m256i *sum23) {
  const __m256i u = _mm256_add_epi32(_mm256_unpacklo_epi64(*sum01, *sum23),
                                     _mm256_unpackhi_epi64(*sum01, *sum23));
  return _mm_add_epi32(_mm256_castsi256_si128(u),
                       _mm256_extracti128_si256(u, 1));
}

// Dedicated HighBD 16xN kernel (covers hot skip_16x16=16x8 and Pass 1 16x16)
// with compact 4-row 16-bit pair-folding (only 2 32-bit accumulators -> zero
// YMM spills) plus zero-shuffle Batch 1 r == 1 skip overlap.
static AOM_FORCE_INLINE __m128i sad_hbd_16xN_4d_avx2(
    const uint16_t *sp, ptrdiff_t ss, const uint16_t *best_addr,
    const search_site *s, ptrdiff_t rs, int eff_h, const __m256i *ones) {
  assert(eff_h >= 4 && (eff_h & 3) == 0);
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint16_t *r0 = best_addr + o0;
  const uint16_t *r2 = best_addr + o2;
  __m256i sum01 = _mm256_setzero_si256();
  __m256i sum23 = _mm256_setzero_si256();
  if (o3 - o0 == rs && o1 - o2 == rs) {
    __m256i sv_prev = yy_loadu_256(sp);
    __m256i a[4] = {
      _mm256_abs_epi16(_mm256_sub_epi16(sv_prev, yy_loadu_256(r0))),
      _mm256_setzero_si256(),
      _mm256_abs_epi16(_mm256_sub_epi16(sv_prev, yy_loadu_256(r2))),
      _mm256_setzero_si256(),
    };
    for (int row = 1; row < eff_h; ++row) {
      sp += ss;
      r0 += rs;
      r2 += rs;
      const __m256i sv = yy_loadu_256(sp);
      const __m256i rv0 = yy_loadu_256(r0);
      const __m256i rv2 = yy_loadu_256(r2);
      a[0] =
          _mm256_add_epi16(a[0], _mm256_abs_epi16(_mm256_sub_epi16(sv, rv0)));
      a[3] = _mm256_add_epi16(a[3],
                              _mm256_abs_epi16(_mm256_sub_epi16(sv_prev, rv0)));
      a[2] =
          _mm256_add_epi16(a[2], _mm256_abs_epi16(_mm256_sub_epi16(sv, rv2)));
      a[1] = _mm256_add_epi16(a[1],
                              _mm256_abs_epi16(_mm256_sub_epi16(sv_prev, rv2)));
      sv_prev = sv;
      if ((row & 3) == 3) {
        fold_hbd_4d_pairs_avx2(a, ones, &sum01, &sum23);
        a[0] = _mm256_setzero_si256();
        a[1] = _mm256_setzero_si256();
        a[2] = _mm256_setzero_si256();
        a[3] = _mm256_setzero_si256();
      }
    }
    a[3] = _mm256_abs_epi16(_mm256_sub_epi16(sv_prev, yy_loadu_256(r0 + rs)));
    a[1] = _mm256_abs_epi16(_mm256_sub_epi16(sv_prev, yy_loadu_256(r2 + rs)));
    fold_hbd_4d_pairs_avx2(a, ones, &sum01, &sum23);
    return reduce_hbd_4d_pairs_avx2(&sum01, &sum23);
  }
  const uint16_t *r1 = best_addr + o1;
  const uint16_t *r3 = best_addr + o3;
  for (int row = 0; row < eff_h; row += 4) {
    if (row > 0) {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
    }
    __m256i a[4];
    SAD_HBD_16_INIT_4D(sp, r0, r1, r2, r3, 0, a[0], a[1], a[2], a[3]);
    for (int k = 1; k < 4; ++k) {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
      SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 0, a[0], a[1], a[2], a[3]);
    }
    fold_hbd_4d_pairs_avx2(a, ones, &sum01, &sum23);
  }
  return reduce_hbd_4d_pairs_avx2(&sum01, &sum23);
}

static AOM_FORCE_INLINE unsigned int sad_hbd_16xN_1d_avx2(
    const uint16_t *sp, ptrdiff_t ss, const uint16_t *rp, ptrdiff_t rs,
    int eff_h, const __m256i *ones) {
  assert(eff_h >= 4 && (eff_h & 3) == 0);
  __m256i sum = _mm256_setzero_si256();
  for (int row = 0; row < eff_h; row += 4) {
    if (row > 0) {
      sp += ss;
      rp += rs;
    }
    __m256i a =
        _mm256_abs_epi16(_mm256_sub_epi16(yy_loadu_256(sp), yy_loadu_256(rp)));
    for (int k = 1; k < 4; ++k) {
      sp += ss;
      rp += rs;
      a = _mm256_add_epi16(a, _mm256_abs_epi16(_mm256_sub_epi16(
                                  yy_loadu_256(sp), yy_loadu_256(rp))));
    }
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(a, *ones));
  }
  return reduce_1d_hbd_epi32_avx2(&sum);
}

DEFINE_DIAMOND_HBD_KERNEL(diamond_search_hbd_16xN_avx2, ,
                          v_raw_sads = sad_hbd_16xN_4d_avx2(src_buf, ss,
                                                            best_addr, s, rs,
                                                            eff_h, &ones);
                          , sad_hbd_16xN_1d_avx2(src_buf, ss, check_here, rs,
                                                 eff_h, &ones))

// HighBD 32xN: 2 chunks/row * 2 rows = 4 terms <= 16380 -> pair-fold to 2
// 32-bit accumulators.
static AOM_FORCE_INLINE __m128i sad_hbd_32xN_4d_avx2(
    const uint16_t *sp, ptrdiff_t ss, const uint16_t *best_addr,
    const search_site *s, ptrdiff_t rs, int eff_h, const __m256i *ones) {
  assert(eff_h >= 4 && (eff_h & 1) == 0);
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  __m256i sum01 = _mm256_setzero_si256();
  __m256i sum23 = _mm256_setzero_si256();
  for (int row = 0; row < eff_h; row += 2) {
    if (row > 0) {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
    }
    __m256i a[4];
    SAD_HBD_16_INIT_4D(sp, r0, r1, r2, r3, 0, a[0], a[1], a[2], a[3]);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 16, a[0], a[1], a[2], a[3]);
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 0, a[0], a[1], a[2], a[3]);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 16, a[0], a[1], a[2], a[3]);
    fold_hbd_4d_pairs_avx2(a, ones, &sum01, &sum23);
  }
  return reduce_hbd_4d_pairs_avx2(&sum01, &sum23);
}

// HighBD 64xN: 4 chunks/row * 1 row = 4 terms <= 16380 -> pair-fold to 2
// 32-bit accumulators.
static AOM_FORCE_INLINE __m128i sad_hbd_64xN_4d_avx2(
    const uint16_t *sp, ptrdiff_t ss, const uint16_t *best_addr,
    const search_site *s, ptrdiff_t rs, int eff_h, const __m256i *ones) {
  assert(eff_h >= 4);
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  __m256i sum01 = _mm256_setzero_si256();
  __m256i sum23 = _mm256_setzero_si256();
  for (int row = 0; row < eff_h; ++row) {
    if (row > 0) {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
    }
    __m256i a[4];
    SAD_HBD_16_INIT_4D(sp, r0, r1, r2, r3, 0, a[0], a[1], a[2], a[3]);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 16, a[0], a[1], a[2], a[3]);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 32, a[0], a[1], a[2], a[3]);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 48, a[0], a[1], a[2], a[3]);
    fold_hbd_4d_pairs_avx2(a, ones, &sum01, &sum23);
  }
  return reduce_hbd_4d_pairs_avx2(&sum01, &sum23);
}

// HighBD 128xN: 8 chunks/row = 8 terms <= 32760 <= INT16_MAX (widen directly
// without 16-bit pair-folding).
static AOM_FORCE_INLINE __m128i sad_hbd_128xN_4d_avx2(
    const uint16_t *sp, ptrdiff_t ss, const uint16_t *best_addr,
    const search_site *s, ptrdiff_t rs, int eff_h, const __m256i *ones) {
  assert(eff_h >= 4);
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  __m256i sum[4] = {
    _mm256_setzero_si256(),
    _mm256_setzero_si256(),
    _mm256_setzero_si256(),
    _mm256_setzero_si256(),
  };
  for (int row = 0; row < eff_h; ++row) {
    if (row > 0) {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
    }
    __m256i a0, a1, a2, a3;
    SAD_HBD_16_INIT_4D(sp, r0, r1, r2, r3, 0, a0, a1, a2, a3);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 16, a0, a1, a2, a3);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 32, a0, a1, a2, a3);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 48, a0, a1, a2, a3);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 64, a0, a1, a2, a3);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 80, a0, a1, a2, a3);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 96, a0, a1, a2, a3);
    SAD_HBD_16_STEP_4D(sp, r0, r1, r2, r3, 112, a0, a1, a2, a3);
    sum[0] = _mm256_add_epi32(sum[0], _mm256_madd_epi16(a0, *ones));
    sum[1] = _mm256_add_epi32(sum[1], _mm256_madd_epi16(a1, *ones));
    sum[2] = _mm256_add_epi32(sum[2], _mm256_madd_epi16(a2, *ones));
    sum[3] = _mm256_add_epi32(sum[3], _mm256_madd_epi16(a3, *ones));
  }
  return reduce_4d_hbd_epi32_avx2(sum);
}

// Unified streaming HighBD kernel for 32xN, 64xN, 128xN.
static AOM_NOINLINE int diamond_search_hbd_wide_avx2(
    FULLPEL_MV start_mv, unsigned int start_mv_sad,
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, int tot_steps, int *num00,
    FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv) {
  const BLOCK_SIZE bsize = ms_params->bsize;
  const int is_skip = (ms_params->sdx4df != ms_params->vfp->sdx4df) ? 1 : 0;
  const int hbd_rshift = ((int)ms_params->bit_depth - 8) - is_skip;
  const int w = block_size_wide[bsize];
  const int eff_h =
      is_skip ? (block_size_high[bsize] >> 1) : block_size_high[bsize];
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const uint16_t *const src_buf = CONVERT_TO_SHORTPTR(src->buf);
  const ptrdiff_t ss =
      is_skip ? (ptrdiff_t)src->stride * 2 : (ptrdiff_t)src->stride;
  const ptrdiff_t rs =
      is_skip ? (ptrdiff_t)ref->stride * 2 : (ptrdiff_t)ref->stride;
  const MV_COST_PARAMS *const mv_cost_params = &ms_params->mv_cost_params;
  const MV_COST_TYPE cost_type = mv_cost_params->mv_cost_type;
  const bool is_entropy = (cost_type == MV_COST_ENTROPY);
  const int l1_lambda = is_entropy ? 0 : av1_diamond_l1_lambda(cost_type);
  const search_site_config *const cfg = ms_params->search_sites;
  const FullMvLimits *const mv_limits = &ms_params->mv_limits;
  const __m256i ones = _mm256_set1_epi16(1);

  int is_off_center = 0;
  int num_center_steps = 0;
  FULLPEL_MV cur_best_mv = start_mv;
  FULLPEL_MV tmp_second_best_mv =
      second_best_mv ? *second_best_mv : cur_best_mv;
  const uint8_t *best_addr_u8 = get_buf_from_fullmv(ref, &start_mv);
  const uint16_t *best_addr = CONVERT_TO_SHORTPTR(best_addr_u8);
  unsigned int bestsad = start_mv_sad;

  int diff_row = cur_best_mv.row - mv_cost_params->full_ref_mv.row;
  int diff_col = cur_best_mv.col - mv_cost_params->full_ref_mv.col;
  int mv_margin = av1_compute_mv_margin(&cur_best_mv, mv_limits);

  for (int step = tot_steps - 1; step >= 0; --step) {
    const search_site *const site = cfg->site[step];
    const search_site *s = site + 1;
    const int num_searches = cfg->searches_per_step[step];
    const search_site *const s_end = s + num_searches;
    const search_site *best_site = NULL;

    const int r = cfg->radius[step];
    if (r <= mv_margin) {
      assert((num_searches & 3) == 0);
      __m128i v_bestsad = _mm_set1_epi32((int)bestsad);
      for (; s < s_end; s += 4) {
        __m128i v_raw_sads;
        switch (w) {
          case 32:
            v_raw_sads = sad_hbd_32xN_4d_avx2(src_buf, ss, best_addr, s, rs,
                                              eff_h, &ones);
            break;
          case 64:
            v_raw_sads = sad_hbd_64xN_4d_avx2(src_buf, ss, best_addr, s, rs,
                                              eff_h, &ones);
            break;
          default:
            assert(w == 128);
            v_raw_sads = sad_hbd_128xN_4d_avx2(src_buf, ss, best_addr, s, rs,
                                               eff_h, &ones);
            break;
        }
        const __m128i v_sads = apply_hbd_shift_4d(v_raw_sads, hbd_rshift);
        UPDATE_BEST_4D_FAST_AVX2(v_sads, s);
      }
      bestsad = (unsigned int)_mm_cvtsi128_si32(v_bestsad);
    } else {
      for (; s < s_end; ++s) {
        const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,
                                     cur_best_mv.col + s->mv.col };
        if (av1_is_fullmv_in_range(mv_limits, this_mv)) {
          const uint8_t *const check_here = best_addr_u8 + s->offset;
          unsigned int thissad =
              ms_params->sdf(src->buf, src->stride, check_here, ref->stride);
          if (thissad < bestsad) {
            const int cand_diff_row = diff_row + s->mv.row;
            const int cand_diff_col = diff_col + s->mv.col;
            thissad +=
                av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,
                                       mv_cost_params, is_entropy, l1_lambda);
            if (thissad < bestsad) {
              bestsad = thissad;
              best_site = s;
            }
          }
        }
      }
    }

    if (best_site != NULL) {
      tmp_second_best_mv = cur_best_mv;
      cur_best_mv.row += best_site->mv.row;
      cur_best_mv.col += best_site->mv.col;
      diff_row += best_site->mv.row;
      diff_col += best_site->mv.col;
      best_addr_u8 += best_site->offset;
      best_addr += best_site->offset;
      mv_margin = av1_compute_mv_margin(&cur_best_mv, mv_limits);
      is_off_center = 1;
    }

    if (is_off_center == 0) num_center_steps++;

    if (best_site == NULL && step > 2) {
      int next_step_size = cfg->radius[step - 1];
      while (next_step_size == cfg->radius[step] && step > 2) {
        num_center_steps++;
        --step;
        next_step_size = cfg->radius[step - 1];
      }
    }
  }

  *best_mv = cur_best_mv;
  *num00 = num_center_steps;
  if (second_best_mv) {
    *second_best_mv = tmp_second_best_mv;
  }
  return (int)bestsad;
}

#endif  // CONFIG_AV1_HIGHBITDEPTH

typedef int (*diamond_search_kernel_fn)(
    FULLPEL_MV start_mv, unsigned int start_mv_sad,
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, int tot_steps, int *num00,
    FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv);

int av1_diamond_search_sad_avx2(FULLPEL_MV start_mv, unsigned int start_mv_sad,
                                const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                int tot_steps, int *num00, FULLPEL_MV *best_mv,
                                FULLPEL_MV *second_best_mv) {
  assert(ms_params != NULL && num00 != NULL && best_mv != NULL);
  assert(ms_params->ms_buffers.second_pred == NULL);
  assert(ms_params->mv_cost_params.mv_cost_type != MV_COST_ENTROPY ||
         (ms_params->mv_cost_params.mvjcost != NULL &&
          ms_params->mv_cost_params.mvcost[0] != NULL &&
          ms_params->mv_cost_params.mvcost[1] != NULL));
  if (tot_steps <= 0) {
    *best_mv = start_mv;
    *num00 = 0;
    return (int)start_mv_sad;
  }

  diamond_search_kernel_fn fn = av1_diamond_search_sad_c;
  const BLOCK_SIZE bsize = ms_params->bsize;
  assert(bsize < BLOCK_SIZES_ALL);
  const aom_variance_fn_ptr_t *const vfp = ms_params->vfp;
  int is_skip = -1;
  if (vfp != NULL && vfp->sdx4df != NULL && vfp->sdf != NULL &&
      ms_params->sdx4df == vfp->sdx4df && ms_params->sdf == vfp->sdf) {
    is_skip = 0;
  } else if (vfp != NULL && vfp->sdsx4df != NULL && vfp->sdsf != NULL &&
             ms_params->sdx4df == vfp->sdsx4df && ms_params->sdf == vfp->sdsf) {
    is_skip = 1;
  }

  if (is_skip >= 0) {
    const int w = block_size_wide[bsize];
    const int h = block_size_high[bsize];
    if (!is_skip || h >= 16) {
      const int eff_h = is_skip ? (h >> 1) : h;
      if (!ms_params->is_hbd) {
        switch (w) {
          case 16:
            if (eff_h == 8) {
              fn = diamond_search_lbd_16x8_avx2;
            } else if (eff_h == 16) {
              fn = diamond_search_lbd_16x16_avx2;
            } else {
              fn = diamond_search_lbd_wide_avx2;
            }
            break;
          case 32:
          case 64:
          case 128: fn = diamond_search_lbd_wide_avx2; break;
          case 8:
            if (eff_h == 8) fn = diamond_search_lbd_8x8_avx2;
            break;
          case 4:
            if (eff_h == 4) fn = diamond_search_lbd_4x4_avx2;
            break;
          default: assert(0 && "Unsupported block width"); break;
        }
      }
#if CONFIG_AV1_HIGHBITDEPTH
      else {
        const int bd = ms_params->bit_depth;
        if (bd == AOM_BITS_8 || bd == AOM_BITS_10 || bd == AOM_BITS_12) {
          switch (w) {
            case 16: fn = diamond_search_hbd_16xN_avx2; break;
            case 32:
            case 64:
            case 128: fn = diamond_search_hbd_wide_avx2; break;
            case 8:
              if (eff_h == 8) fn = diamond_search_hbd_8x8_avx2;
              break;
            case 4:
              if (eff_h == 4) fn = diamond_search_hbd_4x4_avx2;
              break;
            default: assert(0 && "Unsupported block width"); break;
          }
        }
      }
#endif  // CONFIG_AV1_HIGHBITDEPTH
    }
  }

  return fn(start_mv, start_mv_sad, ms_params, tot_steps, num00, best_mv,
            second_best_mv);
}
