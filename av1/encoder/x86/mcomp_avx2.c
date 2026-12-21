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
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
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

static AOM_FORCE_INLINE __m128i reduce_2d_lbd_raw_avx2(__m256i sum0,
                                                       __m256i sum1) {
  const __m256i p01 = _mm256_or_si256(sum0, _mm256_slli_epi64(sum1, 32));
  const __m256i u = _mm256_add_epi32(_mm256_unpacklo_epi64(p01, p01),
                                     _mm256_unpackhi_epi64(p01, p01));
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

static AOM_FORCE_INLINE __m128i scale_mvrate_4d_avx2(__m128i v_rates,
                                                     int sad_per_bit) {
  const __m128i prod = _mm_mullo_epi32(v_rates, _mm_set1_epi32(sad_per_bit));
  return _mm_srli_epi32(
      _mm_add_epi32(prod, _mm_set1_epi32(1 << (AV1_PROB_COST_SHIFT - 1))),
      AV1_PROB_COST_SHIFT);
}

static AOM_FORCE_INLINE __m128i compute_mvcost_l1_4d_avx2(const search_site *s,
                                                          int diff_row,
                                                          int diff_col,
                                                          int l1_lambda) {
  const int c0 = abs(diff_row + s[0].mv.row) + abs(diff_col + s[0].mv.col);
  const int c1 = abs(diff_row + s[1].mv.row) + abs(diff_col + s[1].mv.col);
  const int c2 = abs(diff_row + s[2].mv.row) + abs(diff_col + s[2].mv.col);
  const int c3 = abs(diff_row + s[3].mv.row) + abs(diff_col + s[3].mv.col);
  return _mm_mullo_epi32(_mm_setr_epi32(c0, c1, c2, c3),
                         _mm_set1_epi32(l1_lambda));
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
    return scale_mvrate_4d_avx2(_mm_setr_epi32(r0, r1, r2, r3),
                                mv_cost_params->sad_per_bit);
  }
  if (l1_lambda == 0) return _mm_setzero_si128();
  return compute_mvcost_l1_4d_avx2(s, diff_row, diff_col, l1_lambda);
}

// Returns non-zero iff every 32-bit unsigned lane of `v` is >= `v_thresh`.
static AOM_FORCE_INLINE int all_lanes_ge_epu32(__m128i v, __m128i v_thresh) {
  const __m128i v_min = _mm_min_epu32(v, v_thresh);
  return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_min, v_thresh))) ==
         0xf;
}

#define APPLY_BEST_4D_TOTAL_AVX2(v_total_expr, s_ptr)                          \
  do {                                                                         \
    const __m128i v_total_ = (v_total_expr);                                   \
    const __m128i v_min_ = _mm_min_epu32(v_total_, v_bestsad);                 \
    const unsigned int eq_ = (unsigned int)_mm_movemask_ps(                    \
        _mm_castsi128_ps(_mm_cmpeq_epi32(v_min_, v_bestsad)));                 \
    if (eq_ != 0xfU) {                                                         \
      const __m128i m1_ = _mm_min_epu32(                                       \
          v_total_, _mm_shuffle_epi32(v_total_, _MM_SHUFFLE(1, 0, 3, 2)));     \
      const __m128i m2_ =                                                      \
          _mm_min_epu32(m1_, _mm_shuffle_epi32(m1_, _MM_SHUFFLE(2, 3, 0, 1))); \
      const unsigned int hit_ = (unsigned int)_mm_movemask_ps(                 \
          _mm_castsi128_ps(_mm_cmpeq_epi32(v_total_, m2_)));                   \
      v_bestsad = m2_;                                                         \
      best_site = &(s_ptr)[aom_ctz(hit_)];                                     \
    }                                                                          \
  } while (0)

// Two-stage branchless 4-way update:
//   Stage 1: Reject immediately if all 4 raw SADs are >= bestsad (since
//            mv_cost >= 0). This skips mvcost loads on non-improving batches
//            and prevents LLVM from hoisting mvcost above SAD4D_CODE.
//   Stage 2: Compute exact 4-wide SAD + MV cost and find the global minimum
//            with strict lowest-lane tie-breaking in 6 SIMD instructions.
#define UPDATE_BEST_4D_FAST_AVX2(v_sads_expr, s_ptr)                           \
  do {                                                                         \
    const __m128i v_s_ = (v_sads_expr);                                        \
    if (!all_lanes_ge_epu32(v_s_, v_bestsad)) {                                \
      const __m128i v_mvcost_ = compute_mvcost_4d_avx2(                        \
          (s_ptr), diff_row, diff_col, mv_cost_params, is_entropy, l1_lambda); \
      APPLY_BEST_4D_TOTAL_AVX2(_mm_add_epi32(v_s_, v_mvcost_), (s_ptr));       \
    }                                                                          \
  } while (0)

// Evaluates MV cost for one candidate only when its SAD is strictly below
// sad_th, updating bestsad and sad_th on improvement.
#define CHECK_LANE_SAD_TH(s_val, site_ptr)                                 \
  do {                                                                     \
    if ((s_val) < sad_th) {                                                \
      const int cand_diff_row_ = diff_row + (site_ptr)->mv.row;            \
      const int cand_diff_col_ = diff_col + (site_ptr)->mv.col;            \
      const unsigned int thissad_ =                                        \
          (s_val) + av1_diamond_mvsad_cost(cand_diff_row_, cand_diff_col_, \
                                           mv_cost_params, is_entropy,     \
                                           l1_lambda);                     \
      if (thissad_ < bestsad) {                                            \
        bestsad = thissad_;                                                \
        sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0U;     \
        best_site = (site_ptr);                                            \
      }                                                                    \
    }                                                                      \
  } while (0)

// Sparse threshold-pruned 4-way update for narrow LBD blocks: prunes all 4
// lanes against v_sad_th in XMM, reads the four SADs directly from the XMM
// register instead of through memory, and evaluates scalar MV cost only for
// lanes strictly below sad_th.
#define UPDATE_BEST_4D_SPARSE_REG_AVX2(v_sads_expr, s_ptr)       \
  do {                                                           \
    const __m128i v_s_ = (v_sads_expr);                          \
    if (!all_lanes_ge_epu32(v_s_, v_sad_th)) {                   \
      const unsigned int prev_sad_th_ = sad_th;                  \
      const uint32_t s0_ = (uint32_t)_mm_cvtsi128_si32(v_s_);    \
      const uint32_t s1_ = (uint32_t)_mm_extract_epi32(v_s_, 1); \
      const uint32_t s2_ = (uint32_t)_mm_extract_epi32(v_s_, 2); \
      const uint32_t s3_ = (uint32_t)_mm_extract_epi32(v_s_, 3); \
      CHECK_LANE_SAD_TH(s0_, &(s_ptr)[0]);                       \
      CHECK_LANE_SAD_TH(s1_, &(s_ptr)[1]);                       \
      CHECK_LANE_SAD_TH(s2_, &(s_ptr)[2]);                       \
      CHECK_LANE_SAD_TH(s3_, &(s_ptr)[3]);                       \
      if (sad_th != prev_sad_th_) {                              \
        v_sad_th = _mm_set1_epi32((int)sad_th);                  \
      }                                                          \
    }                                                            \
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

static AOM_FORCE_INLINE __m128i sad_lbd_8xN_4d_avx2(const uint8_t *sp,
                                                    ptrdiff_t ss,
                                                    const uint8_t *best_addr,
                                                    const search_site *s,
                                                    ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 4 && (eff_h & 1) == 0);
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  __m128i sv = loadu_2x64_128(sp, sp + ss);
  __m128i sum0 = _mm_sad_epu8(loadu_2x64_128(r0, r0 + rs), sv);
  __m128i sum1 = _mm_sad_epu8(loadu_2x64_128(r1, r1 + rs), sv);
  __m128i sum2 = _mm_sad_epu8(loadu_2x64_128(r2, r2 + rs), sv);
  __m128i sum3 = _mm_sad_epu8(loadu_2x64_128(r3, r3 + rs), sv);
  int row = 2;
  do {
    sp += 2 * ss;
    r0 += 2 * rs;
    r1 += 2 * rs;
    r2 += 2 * rs;
    r3 += 2 * rs;
    sv = loadu_2x64_128(sp, sp + ss);
    SAD_LBD_8X2_STEP_4D(sv, r0, r1, r2, r3, rs, sum0, sum1, sum2, sum3);
    row += 2;
  } while (row != eff_h);
  const __m128i sums[4] = { sum0, sum1, sum2, sum3 };
  return reduce_4d_lbd_128_raw_avx2(sums);
}

static AOM_FORCE_INLINE void sad_lbd_4x4_step_4d_avx2(
    const uint8_t *sp, ptrdiff_t ss, const uint8_t *r0, const uint8_t *r1,
    const uint8_t *r2, const uint8_t *r3, ptrdiff_t rs, __m128i sums[4]) {
  const __m128i sv = loadu_4x32_128(sp, ss);
  sums[0] = _mm_add_epi32(sums[0], _mm_sad_epu8(loadu_4x32_128(r0, rs), sv));
  sums[1] = _mm_add_epi32(sums[1], _mm_sad_epu8(loadu_4x32_128(r1, rs), sv));
  sums[2] = _mm_add_epi32(sums[2], _mm_sad_epu8(loadu_4x32_128(r2, rs), sv));
  sums[3] = _mm_add_epi32(sums[3], _mm_sad_epu8(loadu_4x32_128(r3, rs), sv));
}

static AOM_FORCE_INLINE __m128i sad_lbd_4xN_4d_avx2(const uint8_t *sp,
                                                    ptrdiff_t ss,
                                                    const uint8_t *best_addr,
                                                    const search_site *s,
                                                    ptrdiff_t rs, int eff_h) {
  assert(eff_h == 8 || eff_h == 16);
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  const __m128i sv0 = loadu_4x32_128(sp, ss);
  __m128i sums[4] = {
    _mm_sad_epu8(loadu_4x32_128(r0, rs), sv0),
    _mm_sad_epu8(loadu_4x32_128(r1, rs), sv0),
    _mm_sad_epu8(loadu_4x32_128(r2, rs), sv0),
    _mm_sad_epu8(loadu_4x32_128(r3, rs), sv0),
  };
  // BLOCK_4X16 is the tallest 4-wide AV1 block, so eff_h is 8 or 16 here;
  // unrolled so the five row pointers stay in registers instead of being
  // reloaded from the stack each iteration.
  sp += 4 * ss;
  r0 += 4 * rs;
  r1 += 4 * rs;
  r2 += 4 * rs;
  r3 += 4 * rs;
  sad_lbd_4x4_step_4d_avx2(sp, ss, r0, r1, r2, r3, rs, sums);
  if (eff_h == 16) {
    sp += 4 * ss;
    r0 += 4 * rs;
    r1 += 4 * rs;
    r2 += 4 * rs;
    r3 += 4 * rs;
    sad_lbd_4x4_step_4d_avx2(sp, ss, r0, r1, r2, r3, rs, sums);
    sp += 4 * ss;
    r0 += 4 * rs;
    r1 += 4 * rs;
    r2 += 4 * rs;
    r3 += 4 * rs;
    sad_lbd_4x4_step_4d_avx2(sp, ss, r0, r1, r2, r3, rs, sums);
  }
  return reduce_4d_lbd_128_raw_avx2(sums);
}

// Dedicated 128-bit narrow AVX2 kernel for 4xN and 8xN (eff_h != w) blocks.
// Marked AOM_NOINLINE so 128-bit register allocation stays separate from the
// 256-bit wide AVX2 loops, avoiding extra spills.
static AOM_NOINLINE int diamond_search_lbd_narrow_avx2(
    FULLPEL_MV start_mv, unsigned int start_mv_sad,
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, int tot_steps, int *num00,
    FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv) {
  const BLOCK_SIZE bsize = ms_params->bsize;
  const bool is_skip = (ms_params->sdx4df != ms_params->vfp->sdx4df);
  const int w = block_size_wide[bsize];
  const int eff_h =
      is_skip ? (block_size_high[bsize] >> 1) : block_size_high[bsize];
  assert(w == 4 || w == 8);
  assert(eff_h != w);
  assert(eff_h >= 4 && (eff_h & 3) == 0);
  assert(w != 4 || eff_h <= 16);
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
  const unsigned int min_mvcost = av1_min_global_mvsad_cost(mv_cost_params);
  const search_site_config *const cfg = ms_params->search_sites;
  const FullMvLimits *const mv_limits = &ms_params->mv_limits;

  bool is_off_center = false;
  int num_center_steps = 0;
  FULLPEL_MV cur_best_mv = start_mv;
  FULLPEL_MV tmp_second_best_mv =
      second_best_mv ? *second_best_mv : cur_best_mv;
  const uint8_t *best_addr = get_buf_from_fullmv(ref, &start_mv);
  unsigned int bestsad = start_mv_sad;
  unsigned int sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0U;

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
      __m128i v_sad_th = _mm_set1_epi32((int)sad_th);
      if (w == 4) {
        for (; s < s_end; s += 4) {
          const __m128i v_raw_sads =
              sad_lbd_4xN_4d_avx2(src_buf, ss, best_addr, s, rs, eff_h);
          const __m128i v_sads =
              is_skip ? _mm_add_epi32(v_raw_sads, v_raw_sads) : v_raw_sads;
          UPDATE_BEST_4D_SPARSE_REG_AVX2(v_sads, s);
        }
      } else {
        assert(w == 8);
        for (; s < s_end; s += 4) {
          const __m128i v_raw_sads =
              sad_lbd_8xN_4d_avx2(src_buf, ss, best_addr, s, rs, eff_h);
          const __m128i v_sads =
              is_skip ? _mm_add_epi32(v_raw_sads, v_raw_sads) : v_raw_sads;
          UPDATE_BEST_4D_SPARSE_REG_AVX2(v_sads, s);
        }
      }
    } else {
      for (; s < s_end; ++s) {
        const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,
                                     cur_best_mv.col + s->mv.col };
        if (av1_is_fullmv_in_range(mv_limits, this_mv)) {
          const uint8_t *const check_here = best_addr + s->offset;
          const unsigned int thissad =
              ms_params->sdf(src_buf, src->stride, check_here, ref->stride);
          CHECK_LANE_SAD_TH(thissad, s);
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
      is_off_center = true;
    }

    if (!is_off_center) num_center_steps++;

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

// HighBD 8xN: 2 rows per step = 1 term/lane -> 8 steps (16 rows) = 8 terms
// <= 32760 <= INT16_MAX before widening with vpmaddwd.
static AOM_FORCE_INLINE __m128i sad_hbd_8xN_4d_avx2(
    const uint16_t *sp, ptrdiff_t ss, const uint16_t *best_addr,
    const search_site *s, ptrdiff_t rs, int eff_h, const __m256i *ones) {
  assert(eff_h >= 4 && (eff_h & 1) == 0);
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  const int first_chunk_end = AOMMIN(16, eff_h);
  __m256i sv = yy_loadu2_128(sp + ss, sp);
  __m256i a0 =
      _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu2_128(r0 + rs, r0)));
  __m256i a1 =
      _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu2_128(r1 + rs, r1)));
  __m256i a2 =
      _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu2_128(r2 + rs, r2)));
  __m256i a3 =
      _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu2_128(r3 + rs, r3)));
  int row = 2;
  for (; row < first_chunk_end; row += 2) {
    sp += 2 * ss;
    r0 += 2 * rs;
    r1 += 2 * rs;
    r2 += 2 * rs;
    r3 += 2 * rs;
    sv = yy_loadu2_128(sp + ss, sp);
    SAD_HBD_8X2_STEP_4D(sv, r0, r1, r2, r3, rs, a0, a1, a2, a3);
  }
  __m256i sum[4] = {
    _mm256_madd_epi16(a0, *ones),
    _mm256_madd_epi16(a1, *ones),
    _mm256_madd_epi16(a2, *ones),
    _mm256_madd_epi16(a3, *ones),
  };
  while (row < eff_h) {
    const int chunk_end = AOMMIN(row + 16, eff_h);
    sp += 2 * ss;
    r0 += 2 * rs;
    r1 += 2 * rs;
    r2 += 2 * rs;
    r3 += 2 * rs;
    sv = yy_loadu2_128(sp + ss, sp);
    a0 = _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu2_128(r0 + rs, r0)));
    a1 = _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu2_128(r1 + rs, r1)));
    a2 = _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu2_128(r2 + rs, r2)));
    a3 = _mm256_abs_epi16(_mm256_sub_epi16(sv, yy_loadu2_128(r3 + rs, r3)));
    for (row += 2; row < chunk_end; row += 2) {
      sp += 2 * ss;
      r0 += 2 * rs;
      r1 += 2 * rs;
      r2 += 2 * rs;
      r3 += 2 * rs;
      sv = yy_loadu2_128(sp + ss, sp);
      SAD_HBD_8X2_STEP_4D(sv, r0, r1, r2, r3, rs, a0, a1, a2, a3);
    }
    sum[0] = _mm256_add_epi32(sum[0], _mm256_madd_epi16(a0, *ones));
    sum[1] = _mm256_add_epi32(sum[1], _mm256_madd_epi16(a1, *ones));
    sum[2] = _mm256_add_epi32(sum[2], _mm256_madd_epi16(a2, *ones));
    sum[3] = _mm256_add_epi32(sum[3], _mm256_madd_epi16(a3, *ones));
  }
  return reduce_4d_hbd_epi32_avx2(sum);
}

static AOM_FORCE_INLINE __m128i sad_hbd_4x4_1d_128_avx2(__m128i s01,
                                                        __m128i s23,
                                                        const uint16_t *rp,
                                                        ptrdiff_t rs) {
  const __m128i d01 =
      _mm_abs_epi16(_mm_sub_epi16(s01, loadu_2x64_128(rp, rp + rs)));
  const uint16_t *rp2 = rp + 2 * rs;
  const __m128i d23 =
      _mm_abs_epi16(_mm_sub_epi16(s23, loadu_2x64_128(rp2, rp2 + rs)));
  return _mm_add_epi16(d01, d23);
}

static AOM_FORCE_INLINE void sad_hbd_4x4_step_4d_avx2(
    const uint16_t *sp, ptrdiff_t ss, const uint16_t *r0, const uint16_t *r1,
    const uint16_t *r2, const uint16_t *r3, ptrdiff_t rs, __m128i sums[4]) {
  const __m128i s01 = loadu_2x64_128(sp, sp + ss);
  const __m128i s23 = loadu_2x64_128(sp + 2 * ss, sp + 3 * ss);
  sums[0] = _mm_add_epi16(sums[0], sad_hbd_4x4_1d_128_avx2(s01, s23, r0, rs));
  sums[1] = _mm_add_epi16(sums[1], sad_hbd_4x4_1d_128_avx2(s01, s23, r1, rs));
  sums[2] = _mm_add_epi16(sums[2], sad_hbd_4x4_1d_128_avx2(s01, s23, r2, rs));
  sums[3] = _mm_add_epi16(sums[3], sad_hbd_4x4_1d_128_avx2(s01, s23, r3, rs));
}

// HighBD 4xN (eff_h in {8, 16}): 4 rows per step = 2 terms/lane -> up to
// 4 steps (16 rows) = 8 terms <= 32760 <= INT16_MAX before widening once with
// vpmaddwd. Unrolled so the five row pointers stay in registers instead of
// being reloaded from the stack each iteration.
static AOM_FORCE_INLINE __m128i sad_hbd_4xN_4d_avx2(const uint16_t *sp,
                                                    ptrdiff_t ss,
                                                    const uint16_t *best_addr,
                                                    const search_site *s,
                                                    ptrdiff_t rs, int eff_h) {
  assert(eff_h == 8 || eff_h == 16);
  const __m128i ones128 = _mm_set1_epi16(1);
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;

  const __m128i s01 = loadu_2x64_128(sp, sp + ss);
  const __m128i s23 = loadu_2x64_128(sp + 2 * ss, sp + 3 * ss);
  __m128i sums[4] = {
    sad_hbd_4x4_1d_128_avx2(s01, s23, r0, rs),
    sad_hbd_4x4_1d_128_avx2(s01, s23, r1, rs),
    sad_hbd_4x4_1d_128_avx2(s01, s23, r2, rs),
    sad_hbd_4x4_1d_128_avx2(s01, s23, r3, rs),
  };

  sp += 4 * ss;
  r0 += 4 * rs;
  r1 += 4 * rs;
  r2 += 4 * rs;
  r3 += 4 * rs;
  sad_hbd_4x4_step_4d_avx2(sp, ss, r0, r1, r2, r3, rs, sums);
  if (eff_h == 16) {
    sp += 4 * ss;
    r0 += 4 * rs;
    r1 += 4 * rs;
    r2 += 4 * rs;
    r3 += 4 * rs;
    sad_hbd_4x4_step_4d_avx2(sp, ss, r0, r1, r2, r3, rs, sums);
    sp += 4 * ss;
    r0 += 4 * rs;
    r1 += 4 * rs;
    r2 += 4 * rs;
    r3 += 4 * rs;
    sad_hbd_4x4_step_4d_avx2(sp, ss, r0, r1, r2, r3, rs, sums);
  }

  const __m128i final_sum0 = _mm_madd_epi16(sums[0], ones128);
  const __m128i final_sum1 = _mm_madd_epi16(sums[1], ones128);
  const __m128i final_sum2 = _mm_madd_epi16(sums[2], ones128);
  const __m128i final_sum3 = _mm_madd_epi16(sums[3], ones128);

  const __m128i s01_out =
      _mm_add_epi32(_mm_unpacklo_epi32(final_sum0, final_sum1),
                    _mm_unpackhi_epi32(final_sum0, final_sum1));
  const __m128i s23_out =
      _mm_add_epi32(_mm_unpacklo_epi32(final_sum2, final_sum3),
                    _mm_unpackhi_epi32(final_sum2, final_sum3));
  return _mm_add_epi32(_mm_unpacklo_epi64(s01_out, s23_out),
                       _mm_unpackhi_epi64(s01_out, s23_out));
}

// Dedicated HighBD kernel for non-square 4xN and 8xN (eff_h != w) blocks.
// Marked AOM_NOINLINE and separated from diamond_search_hbd_wide_avx2() so the
// wide kernel keeps its YMM `ones` constant pinned in a register and 128-bit
// 4xN loops are not mixed with 256-bit wide loops.
static AOM_NOINLINE int diamond_search_hbd_narrow_avx2(
    FULLPEL_MV start_mv, unsigned int start_mv_sad,
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, int tot_steps, int *num00,
    FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv) {
  const BLOCK_SIZE bsize = ms_params->bsize;
  const bool is_skip = (ms_params->sdx4df != ms_params->vfp->sdx4df);
  const int hbd_rshift = ((int)ms_params->bit_depth - 8) - (is_skip ? 1 : 0);
  const int w = block_size_wide[bsize];
  const int eff_h =
      is_skip ? (block_size_high[bsize] >> 1) : block_size_high[bsize];
  assert(w == 4 || w == 8);
  assert(eff_h != w);
  assert(eff_h >= 4 && (eff_h & 3) == 0);
  assert(w != 4 || eff_h <= 16);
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

  bool is_off_center = false;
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
      if (w == 4) {
        for (; s < s_end; s += 4) {
          const __m128i v_raw_sads =
              sad_hbd_4xN_4d_avx2(src_buf, ss, best_addr, s, rs, eff_h);
          const __m128i v_sads = apply_hbd_shift_4d(v_raw_sads, hbd_rshift);
          UPDATE_BEST_4D_FAST_AVX2(v_sads, s);
        }
      } else {
        assert(w == 8);
        const __m256i ones = _mm256_set1_epi16(1);
        for (; s < s_end; s += 4) {
          const __m128i v_raw_sads =
              sad_hbd_8xN_4d_avx2(src_buf, ss, best_addr, s, rs, eff_h, &ones);
          const __m128i v_sads = apply_hbd_shift_4d(v_raw_sads, hbd_rshift);
          UPDATE_BEST_4D_FAST_AVX2(v_sads, s);
        }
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
      is_off_center = true;
    }

    if (!is_off_center) num_center_steps++;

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

  // Fall back to C for custom sdf/sdx4df callbacks, skip searches with
  // h < 16, and unsupported bit depths (or when !CONFIG_AV1_HIGHBITDEPTH).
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
            fn = (eff_h == 8) ? diamond_search_lbd_8x8_avx2
                              : diamond_search_lbd_narrow_avx2;
            break;
          case 4:
            fn = (eff_h == 4) ? diamond_search_lbd_4x4_avx2
                              : diamond_search_lbd_narrow_avx2;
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
              fn = (eff_h == 8) ? diamond_search_hbd_8x8_avx2
                                : diamond_search_hbd_narrow_avx2;
              break;
            case 4:
              fn = (eff_h == 4) ? diamond_search_hbd_4x4_avx2
                                : diamond_search_hbd_narrow_avx2;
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

// =============================================================================
// Fused AVX2 Full-Pixel Diamond Search (LowBD 16x16 & 16x8-skip)
// =============================================================================

static AOM_FORCE_INLINE uint32_t pack_fullmv_u32(FULLPEL_MV mv) {
  return ((uint32_t)(uint16_t)mv.row << 16) | (uint32_t)(uint16_t)mv.col;
}

static AOM_FORCE_INLINE int has_std_8sites(const search_site_config *cfg,
                                           int step, int r) {
  if (step >= cfg->num_search_steps || cfg->radius[step] != r ||
      cfg->searches_per_step[step] != 8) {
    return 0;
  }
  const search_site *const s = cfg->site[step] + 1;
  const int16_t kR[8] = { (int16_t)-r, (int16_t)r, 0,           0,
                          (int16_t)-r, (int16_t)r, (int16_t)-r, (int16_t)r };
  const int16_t kC[8] = { 0,           0,          (int16_t)-r, (int16_t)r,
                          (int16_t)-r, (int16_t)r, (int16_t)r,  (int16_t)-r };
  for (int i = 0; i < 8; ++i) {
    if (s[i].mv.row != kR[i] || s[i].mv.col != kC[i]) return 0;
  }
  return 1;
}

static AOM_FORCE_INLINE int has_fpf_12sites_t1(const search_site_config *cfg,
                                               int step, int r) {
  if (step >= cfg->num_search_steps || cfg->radius[step] != r ||
      cfg->searches_per_step[step] != 12) {
    return 0;
  }
  const search_site *const s = cfg->site[step] + 1;
  const int16_t kR[12] = { (int16_t)-r, (int16_t)r, 0,  0,
                           (int16_t)-r, (int16_t)r, -1, 1,
                           (int16_t)-r, (int16_t)r, 1,  -1 };
  const int16_t kC[12] = { 0,  0,  (int16_t)-r, (int16_t)r,
                           -1, 1,  (int16_t)r,  (int16_t)-r,
                           1,  -1, (int16_t)r,  (int16_t)-r };
  for (int i = 0; i < 12; ++i) {
    if (s[i].mv.row != kR[i] || s[i].mv.col != kC[i]) return 0;
  }
  return 1;
}

static AOM_FORCE_INLINE int sum_lbd_16x16_preloaded_avx2(const __m256i *s) {
  const __m256i zero = _mm256_setzero_si256();
  __m256i sum = _mm256_sad_epu8(s[0], zero);
  for (int i = 1; i < 8; ++i) {
    sum = _mm256_add_epi32(sum, _mm256_sad_epu8(s[i], zero));
  }
  return (int)reduce_1d_lbd_avx2(&sum, 0);
}

static AOM_FORCE_INLINE unsigned int reduce_variance_16x16_avx2(
    __m256i vsse, __m256i vref_sum, int src_sum, unsigned int *sse_out) {
  const __m128i sse128 = _mm_add_epi32(_mm256_castsi256_si128(vsse),
                                       _mm256_extracti128_si256(vsse, 1));
  const __m128i sse64 = _mm_add_epi32(sse128, _mm_srli_si128(sse128, 8));
  const unsigned int sse = (unsigned int)_mm_cvtsi128_si32(
      _mm_add_epi32(sse64, _mm_srli_si128(sse64, 4)));
  const int ref_sum = (int)reduce_1d_lbd_avx2(&vref_sum, 0);
  const int sum = src_sum - ref_sum;
  *sse_out = sse;
  return sse - (uint32_t)(((int64_t)sum * sum) >> 8);
}

static AOM_FORCE_INLINE int check_and_record_seen_mv_avx2(
    FULLPEL_MV mv, uint32_t seen_mv[16], unsigned int *seen_cnt) {
  const uint32_t mv_key = pack_fullmv_u32(mv);
  const unsigned int cnt = *seen_cnt;
  if (cnt > 0u) {
    const __m256i v_key = _mm256_set1_epi32((int)mv_key);
    unsigned int dup_mask =
        (unsigned int)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
            v_key, _mm256_loadu_si256((const __m256i *)seen_mv))));
    if (cnt > 8u) {
      const unsigned int m1 = (unsigned int)_mm256_movemask_ps(
          _mm256_castsi256_ps(_mm256_cmpeq_epi32(
              v_key, _mm256_loadu_si256((const __m256i *)(seen_mv + 8)))));
      dup_mask |= (m1 << 8);
    }
    if ((dup_mask & ((1u << cnt) - 1u)) != 0) return 1;
  }
  if (cnt < 16u) seen_mv[(*seen_cnt)++] = mv_key;
  return 0;
}

static AOM_FORCE_INLINE unsigned int variance_lbd_16x16_preloaded_avx2(
    const uint8_t *rp, ptrdiff_t rs, int src_sum, const __m256i *s,
    unsigned int *sse_out) {
  // (int16_t)-255 == 0xff01: low byte +1 (src), high byte -1 (ref).
  const __m256i adj_sub = _mm256_set1_epi16((int16_t)-255);
  const __m256i zero = _mm256_setzero_si256();
  const ptrdiff_t rs2 = 2 * rs;
  __m256i vsse = _mm256_setzero_si256();
  __m256i vref_sum = _mm256_setzero_si256();

  for (int i = 0; i < 8; ++i) {
    const __m256i rv = yy_loadu2_128(rp + rs, rp);
    vref_sum = _mm256_add_epi32(vref_sum, _mm256_sad_epu8(rv, zero));
    const __m256i d0 =
        _mm256_maddubs_epi16(_mm256_unpacklo_epi8(s[i], rv), adj_sub);
    vsse = _mm256_add_epi32(vsse, _mm256_madd_epi16(d0, d0));
    const __m256i d1 =
        _mm256_maddubs_epi16(_mm256_unpackhi_epi8(s[i], rv), adj_sub);
    vsse = _mm256_add_epi32(vsse, _mm256_madd_epi16(d1, d1));
    if (i < 7) rp += rs2;
  }

  return reduce_variance_16x16_avx2(vsse, vref_sum, src_sum, sse_out);
}

static AOM_FORCE_INLINE int fullmv_err_cost_entropy_avx2(
    FULLPEL_MV mv, const MV_COST_PARAMS *mv_cost_params) {
  const MV *const ref_mv = mv_cost_params->ref_mv;
  const int diff_r = (int16_t)(GET_MV_SUBPEL(mv.row) - ref_mv->row);
  const int diff_c = (int16_t)(GET_MV_SUBPEL(mv.col) - ref_mv->col);
  assert(abs(diff_r) <= MV_MAX && abs(diff_c) <= MV_MAX);
  const int joint = ((diff_r != 0) << 1) | (diff_c != 0);
  const int rate = mv_cost_params->mvjcost[joint] +
                   mv_cost_params->mvcost[0][diff_r] +
                   mv_cost_params->mvcost[1][diff_c];
  return (int)ROUND_POWER_OF_TWO_64(
      (int64_t)rate * mv_cost_params->error_per_bit,
      RDDIV_BITS + AV1_PROB_COST_SHIFT - RD_EPB_SHIFT +
          PIXEL_TRANSFORM_ERROR_SCALE);
}

static AOM_FORCE_INLINE int fullmv_err_cost_l1_avx2(
    FULLPEL_MV mv, const MV_COST_PARAMS *mv_cost_params) {
  int lam = 0;
  switch (mv_cost_params->mv_cost_type) {
    case MV_COST_L1_LOWRES: lam = SSE_LAMBDA_LOWRES; break;
    case MV_COST_L1_MIDRES: lam = SSE_LAMBDA_MIDRES; break;
    case MV_COST_L1_HDRES: lam = SSE_LAMBDA_HDRES; break;
    case MV_COST_NONE: return 0;
    default: assert(0 && "Invalid mv_cost_type"); return 0;
  }
  if (lam == 0) return 0;
  const MV *const ref_mv = mv_cost_params->ref_mv;
  const int diff_r = (int16_t)(GET_MV_SUBPEL(mv.row) - ref_mv->row);
  const int diff_c = (int16_t)(GET_MV_SUBPEL(mv.col) - ref_mv->col);
  return (lam * (abs(diff_r) + abs(diff_c))) >> 3;
}

// Evaluates all 3 vertical shifts (-1, 0, +1) along a single column offset
// using 18 row loads.
// Returns [mid, up, down, down] when swap_ud == 0, or [mid, down, up, up].
static AOM_FORCE_INLINE __m128i sad_lbd_16x16_col3_r1_avx2(const uint8_t *p,
                                                           ptrdiff_t rs,
                                                           const __m256i *s,
                                                           int swap_ud) {
  __m128i r_ev = _mm_loadu_si128((const __m128i *)p);
  p += rs;
  __m128i r_od = _mm_loadu_si128((const __m128i *)p);
  __m256i prev = _mm256_inserti128_si256(_mm256_castsi128_si256(r_ev), r_od, 1);
  __m256i sum_u = _mm256_sad_epu8(prev, s[0]);
  p += rs;
  r_ev = _mm_loadu_si128((const __m128i *)p);
  __m256i mid = _mm256_inserti128_si256(_mm256_castsi128_si256(r_od), r_ev, 1);
  __m256i sum_m = _mm256_sad_epu8(mid, s[0]);
  p += rs;
  r_od = _mm_loadu_si128((const __m128i *)p);
  prev = _mm256_inserti128_si256(_mm256_castsi128_si256(r_ev), r_od, 1);
  __m256i sum_d = _mm256_sad_epu8(prev, s[0]);

  for (int i = 1; i < 8; ++i) {
    sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(prev, s[i]));
    p += rs;
    r_ev = _mm_loadu_si128((const __m128i *)p);
    mid = _mm256_inserti128_si256(_mm256_castsi128_si256(r_od), r_ev, 1);
    sum_m = _mm256_add_epi32(sum_m, _mm256_sad_epu8(mid, s[i]));
    p += rs;
    r_od = _mm_loadu_si128((const __m128i *)p);
    prev = _mm256_inserti128_si256(_mm256_castsi128_si256(r_ev), r_od, 1);
    sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(prev, s[i]));
  }

  const __m256i sums_0[4] = { sum_m, sum_u, sum_d, sum_d };
  const __m256i sums_1[4] = { sum_m, sum_d, sum_u, sum_u };
  return reduce_4d_lbd_raw_avx2(swap_ud ? sums_1 : sums_0);
}

// 18x18 shared-row overlap for step == 0 (r == 1, mv_margin >= 1):
// Reads strictly [best_addr - rs - 1 .. best_addr + 16*rs + 16] (54 16B loads
// vs 128 in two independent 4D calls).
static AOM_FORCE_INLINE void sad_lbd_16x16_r1_8d_avx2(const uint8_t *best_addr,
                                                      ptrdiff_t rs,
                                                      const __m256i *s,
                                                      __m128i *v_sads0_out,
                                                      __m128i *v_sads1_out) {
  const ptrdiff_t rs2 = 2 * rs;
  const uint8_t *p = best_addr - rs;
  // Column 0: sites (-1,0) and (+1,0) using 9 paired row loads (zero permutes).
  __m256i sum_u = _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[0]);
  p += rs2;
  __m256i cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  __m256i sum_d = _mm256_sad_epu8(cur, s[0]);
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[1]));

  for (int i = 1; i < 7; ++i) {
    cur = yy_loadu2_128(p + rs, p);
    p += rs2;
    sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[i]));
    sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[i + 1]));
  }

  cur = yy_loadu2_128(p + rs, p);
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[7]));
  const __m128i x_ud = reduce_2d_lbd_raw_avx2(sum_u, sum_d);

  // Column -1: [l, ul, dl, dl] and Column +1: [r, dr, ur, ur].
  const __m128i x_l = sad_lbd_16x16_col3_r1_avx2(best_addr - rs - 1, rs, s, 0);
  const __m128i x_r = sad_lbd_16x16_col3_r1_avx2(best_addr - rs + 1, rs, s, 1);

  const __m128i x_lr = _mm_unpacklo_epi32(x_l, x_r);
  const __m128i x_ur_dl = _mm_unpackhi_epi32(x_r, x_l);
  *v_sads0_out = _mm_unpacklo_epi64(x_ud, x_lr);
  *v_sads1_out = _mm_unpackhi_epi64(x_lr, x_ur_dl);
}

// Evaluates (-2, c) and (+2, c) along a single column with 10 paired loads
// (zero permutes).
static AOM_FORCE_INLINE __m128i sad_lbd_16x16_col2_r2_avx2(const uint8_t *p,
                                                           ptrdiff_t rs,
                                                           const __m256i *s) {
  const ptrdiff_t rs2 = 2 * rs;
  __m256i sum_u = _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[0]);
  p += rs2;
  sum_u =
      _mm256_add_epi32(sum_u, _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[1]));
  p += rs2;
  __m256i cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  __m256i sum_d = _mm256_sad_epu8(cur, s[0]);
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[2]));

  for (int i = 1; i < 6; ++i) {
    cur = yy_loadu2_128(p + rs, p);
    p += rs2;
    sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[i]));
    sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[i + 2]));
  }

  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[6]));
  cur = yy_loadu2_128(p + rs, p);
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[7]));
  return reduce_2d_lbd_raw_avx2(sum_u, sum_d);
}

// Evaluates (-4, c) and (+4, c) along a single column with 12 paired loads
// (zero permutes).
static AOM_FORCE_INLINE __m128i sad_lbd_16x16_col2_r4_avx2(const uint8_t *p,
                                                           ptrdiff_t rs,
                                                           const __m256i *s) {
  const ptrdiff_t rs2 = 2 * rs;
  __m256i sum_u = _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[0]);
  for (int i = 1; i < 4; ++i) {
    p += rs2;
    sum_u = _mm256_add_epi32(sum_u,
                             _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[i]));
  }
  p += rs2;
  __m256i cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  __m256i sum_d = _mm256_sad_epu8(cur, s[0]);
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[4]));

  for (int i = 1; i < 4; ++i) {
    cur = yy_loadu2_128(p + rs, p);
    p += rs2;
    sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[i]));
    sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[i + 4]));
  }

  for (int i = 4; i < 8; ++i) {
    sum_d = _mm256_add_epi32(sum_d,
                             _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[i]));
    if (i < 7) p += rs2;
  }
  return reduce_2d_lbd_raw_avx2(sum_u, sum_d);
}

// 12-site FPF shared-column overlap for r in {2, 4}, tan_radius = 1:
// 96 loads (r=2) or 108 loads (r=4) vs 192 loads in 3 independent 4D calls.
static AOM_FORCE_INLINE void sad_lbd_16x16_fpf_12d_avx2(
    const uint8_t *best_addr, ptrdiff_t rs, int r, const __m256i *s,
    __m128i *v_sads0_out, __m128i *v_sads1_out, __m128i *v_sads2_out) {
  const uint8_t *const top = best_addr - (ptrdiff_t)r * rs;
  __m128i x_c0, x_cm1, x_cp1;
  if (r == 2) {
    x_c0 = sad_lbd_16x16_col2_r2_avx2(top, rs, s);
    x_cm1 = sad_lbd_16x16_col2_r2_avx2(top - 1, rs, s);
    x_cp1 = sad_lbd_16x16_col2_r2_avx2(top + 1, rs, s);
  } else {
    x_c0 = sad_lbd_16x16_col2_r4_avx2(top, rs, s);
    x_cm1 = sad_lbd_16x16_col2_r4_avx2(top - 1, rs, s);
    x_cp1 = sad_lbd_16x16_col2_r4_avx2(top + 1, rs, s);
  }
  const __m128i x_l = sad_lbd_16x16_col3_r1_avx2(best_addr - rs - r, rs, s, 0);
  const __m128i x_r = sad_lbd_16x16_col3_r1_avx2(best_addr - rs + r, rs, s, 0);

  // x_l = [ml, ul, dl, dl], x_r = [mr, ur, dr, dr].
  const __m128i x_ml_mr_ul_ur = _mm_unpacklo_epi32(x_l, x_r);
  const __m128i x_dl_dr = _mm_unpackhi_epi32(x_l, x_r);
  const __m128i x_ur_dl =
      _mm_unpacklo_epi32(_mm_srli_si128(x_ml_mr_ul_ur, 12), x_dl_dr);
  const __m128i x_dr_ul = _mm_unpacklo_epi32(_mm_srli_si128(x_dl_dr, 4),
                                             _mm_srli_si128(x_ml_mr_ul_ur, 8));
  const __m128i x_u_d_m1p1 = _mm_unpacklo_epi32(x_cm1, x_cp1);
  const __m128i x_um1_dp1 =
      _mm_shuffle_epi32(x_u_d_m1p1, _MM_SHUFFLE(0, 0, 3, 0));
  const __m128i x_up1_dm1 =
      _mm_shuffle_epi32(x_u_d_m1p1, _MM_SHUFFLE(0, 0, 2, 1));

  *v_sads0_out = _mm_unpacklo_epi64(x_c0, x_ml_mr_ul_ur);
  *v_sads1_out = _mm_unpacklo_epi64(x_um1_dp1, x_ur_dl);
  *v_sads2_out = _mm_unpacklo_epi64(x_up1_dm1, x_dr_ul);
}

// Evaluates (-2, c), (0, c), (+2, c) along a single column with 10 paired loads
// (zero permutes).
static AOM_FORCE_INLINE __m128i sad_lbd_16x16_col3_r2_avx2(const uint8_t *p,
                                                           ptrdiff_t rs,
                                                           const __m256i *s,
                                                           int swap_ud) {
  const ptrdiff_t rs2 = 2 * rs;
  __m256i cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  __m256i sum_u = _mm256_sad_epu8(cur, s[0]);
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[1]));
  __m256i sum_m = _mm256_sad_epu8(cur, s[0]);
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[2]));
  sum_m = _mm256_add_epi32(sum_m, _mm256_sad_epu8(cur, s[1]));
  __m256i sum_d = _mm256_sad_epu8(cur, s[0]);

  for (int i = 1; i < 6; ++i) {
    cur = yy_loadu2_128(p + rs, p);
    p += rs2;
    sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[i]));
    sum_m = _mm256_add_epi32(sum_m, _mm256_sad_epu8(cur, s[i + 1]));
    sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[i + 2]));
  }

  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[6]));
  sum_m = _mm256_add_epi32(sum_m, _mm256_sad_epu8(cur, s[7]));
  cur = yy_loadu2_128(p + rs, p);
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[7]));
  const __m256i sums_0[4] = { sum_m, sum_u, sum_d, sum_d };
  const __m256i sums_1[4] = { sum_m, sum_d, sum_u, sum_u };
  return reduce_4d_lbd_raw_avx2(swap_ud ? sums_1 : sums_0);
}

// 8-site standard r == 2 overlap (60 loads vs 128, zero permutes).
static AOM_FORCE_INLINE void sad_lbd_16x16_std_r2_8d_avx2(
    const uint8_t *best_addr, ptrdiff_t rs, const __m256i *s,
    __m128i *v_sads0_out, __m128i *v_sads1_out) {
  const uint8_t *const top = best_addr - 2 * rs;
  const __m128i x_ud = sad_lbd_16x16_col2_r2_avx2(top, rs, s);
  const __m128i x_l = sad_lbd_16x16_col3_r2_avx2(top - 2, rs, s, 0);
  const __m128i x_r = sad_lbd_16x16_col3_r2_avx2(top + 2, rs, s, 1);
  const __m128i x_lr = _mm_unpacklo_epi32(x_l, x_r);
  const __m128i x_ur_dl = _mm_unpackhi_epi32(x_r, x_l);
  *v_sads0_out = _mm_unpacklo_epi64(x_ud, x_lr);
  *v_sads1_out = _mm_unpackhi_epi64(x_lr, x_ur_dl);
}

static AOM_FORCE_INLINE int sum_lbd_16x16_skip_avx2(const uint8_t *src_odd,
                                                    ptrdiff_t ss,
                                                    const __m256i s[4]) {
  const __m256i zero = _mm256_setzero_si256();
  const ptrdiff_t ss2 = 2 * ss;
  __m256i sum = _mm256_sad_epu8(s[0], zero);
  sum = _mm256_add_epi32(sum, _mm256_sad_epu8(s[1], zero));
  sum = _mm256_add_epi32(sum, _mm256_sad_epu8(s[2], zero));
  sum = _mm256_add_epi32(sum, _mm256_sad_epu8(s[3], zero));
  for (int i = 0; i < 4; ++i) {
    sum = _mm256_add_epi32(
        sum, _mm256_sad_epu8(yy_loadu2_128(src_odd + ss, src_odd), zero));
    if (i < 3) src_odd += ss2;
  }
  return (int)reduce_1d_lbd_avx2(&sum, 0);
}

static AOM_FORCE_INLINE unsigned int variance_lbd_16x16_skip_avx2(
    const uint8_t *src_odd, ptrdiff_t ss, const uint8_t *rp_even,
    ptrdiff_t raw_rs, int src_sum, const __m256i s[4], unsigned int *sse_out) {
  const __m256i adj_sub = _mm256_set1_epi16((int16_t)-255);
  const __m256i zero = _mm256_setzero_si256();
  const ptrdiff_t ss2 = 2 * ss;
  const ptrdiff_t rs = 2 * raw_rs;
  const ptrdiff_t rs2 = 2 * rs;
  const uint8_t *rp_odd = rp_even + raw_rs;
  __m256i vsse = _mm256_setzero_si256();
  __m256i vref_sum = _mm256_setzero_si256();

#define VAR_SKIP_PAIR(sv, rp_ptr)                                       \
  do {                                                                  \
    const __m256i rv_ = yy_loadu2_128((rp_ptr) + rs, (rp_ptr));         \
    vref_sum = _mm256_add_epi32(vref_sum, _mm256_sad_epu8(rv_, zero));  \
    const __m256i d0_ =                                                 \
        _mm256_maddubs_epi16(_mm256_unpacklo_epi8((sv), rv_), adj_sub); \
    vsse = _mm256_add_epi32(vsse, _mm256_madd_epi16(d0_, d0_));         \
    const __m256i d1_ =                                                 \
        _mm256_maddubs_epi16(_mm256_unpackhi_epi8((sv), rv_), adj_sub); \
    vsse = _mm256_add_epi32(vsse, _mm256_madd_epi16(d1_, d1_));         \
  } while (0)

  for (int i = 0; i < 4; ++i) {
    VAR_SKIP_PAIR(s[i], rp_even);
    if (i < 3) rp_even += rs2;
  }

  for (int i = 0; i < 4; ++i) {
    const __m256i sv_ = yy_loadu2_128(src_odd + ss, src_odd);
    VAR_SKIP_PAIR(sv_, rp_odd);
    if (i < 3) {
      src_odd += ss2;
      rp_odd += rs2;
    }
  }
#undef VAR_SKIP_PAIR

  return reduce_variance_16x16_avx2(vsse, vref_sum, src_sum, sse_out);
}

// Evaluates two 16x8 sites shifted vertically by 1 skipped row (rs = 2*raw_rs)
// using 9 16B loads instead of 16.
static AOM_FORCE_INLINE __m128i sad_lbd_16x8_col2_shift1_avx2(
    const uint8_t *p, ptrdiff_t rs, const __m256i s[4]) {
  __m128i r_ev = _mm_loadu_si128((const __m128i *)p);
  p += rs;
  __m128i r_od = _mm_loadu_si128((const __m128i *)p);
  p += rs;
  __m256i sum_u = _mm256_sad_epu8(
      _mm256_inserti128_si256(_mm256_castsi128_si256(r_ev), r_od, 1), s[0]);
  r_ev = _mm_loadu_si128((const __m128i *)p);
  __m256i sum_d = _mm256_sad_epu8(
      _mm256_inserti128_si256(_mm256_castsi128_si256(r_od), r_ev, 1), s[0]);

  for (int i = 1; i < 4; ++i) {
    p += rs;
    r_od = _mm_loadu_si128((const __m128i *)p);
    sum_u = _mm256_add_epi32(
        sum_u, _mm256_sad_epu8(_mm256_inserti128_si256(
                                   _mm256_castsi128_si256(r_ev), r_od, 1),
                               s[i]));
    p += rs;
    r_ev = _mm_loadu_si128((const __m128i *)p);
    sum_d = _mm256_add_epi32(
        sum_d, _mm256_sad_epu8(_mm256_inserti128_si256(
                                   _mm256_castsi128_si256(r_od), r_ev, 1),
                               s[i]));
  }
  return reduce_2d_lbd_raw_avx2(sum_u, sum_d);
}

// 8-site r == 1 overlap for skip 16x16 (43 16B loads vs 64, doubled for skip).
static AOM_FORCE_INLINE void sad_lbd_16x8_skip_r1_8d_avx2(
    const uint8_t *best_addr, ptrdiff_t raw_rs, const __m256i s[4],
    __m128i *v_sads0_out, __m128i *v_sads1_out) {
  const ptrdiff_t rs = 2 * raw_rs;
  const ptrdiff_t rs2 = 2 * rs;
  const uint8_t *const top = best_addr - raw_rs;
  const __m128i x_ud = sad_lbd_16x8_col2_shift1_avx2(top, rs, s);
  const __m128i x_m1 = sad_lbd_16x8_col2_shift1_avx2(top - 1, rs, s);
  const __m128i x_p1 = sad_lbd_16x8_col2_shift1_avx2(top + 1, rs, s);

  const uint8_t *rl = best_addr - 1;
  const uint8_t *rr = best_addr + 1;
  __m256i sl = _mm256_sad_epu8(yy_loadu2_128(rl + rs, rl), s[0]);
  __m256i sr = _mm256_sad_epu8(yy_loadu2_128(rr + rs, rr), s[0]);
  for (int i = 1; i < 4; ++i) {
    rl += rs2;
    rr += rs2;
    sl =
        _mm256_add_epi32(sl, _mm256_sad_epu8(yy_loadu2_128(rl + rs, rl), s[i]));
    sr =
        _mm256_add_epi32(sr, _mm256_sad_epu8(yy_loadu2_128(rr + rs, rr), s[i]));
  }
  const __m128i x_lr = reduce_2d_lbd_raw_avx2(sl, sr);

  const __m128i v0 = _mm_unpacklo_epi64(x_ud, x_lr);
  const __m128i x_m1p1 = _mm_unpacklo_epi32(x_m1, x_p1);
  const __m128i v1 = _mm_shuffle_epi32(x_m1p1, _MM_SHUFFLE(2, 1, 3, 0));
  *v_sads0_out = _mm_add_epi32(v0, v0);
  *v_sads1_out = _mm_add_epi32(v1, v1);
}

// Evaluates (-2, c), (0, c), (+2, c) on skip 16x16 (rs = 2*raw_rs) using
// 10 16B loads instead of 24.
static AOM_FORCE_INLINE __m128i sad_lbd_16x8_col3_shift1_avx2(
    const uint8_t *p, ptrdiff_t rs, const __m256i s[4], int swap_ud) {
  __m128i r_ev = _mm_loadu_si128((const __m128i *)p);
  p += rs;
  __m128i r_od = _mm_loadu_si128((const __m128i *)p);
  p += rs;
  __m256i prev = _mm256_inserti128_si256(_mm256_castsi128_si256(r_ev), r_od, 1);
  __m256i sum_u = _mm256_sad_epu8(prev, s[0]);
  r_ev = _mm_loadu_si128((const __m128i *)p);
  p += rs;
  __m256i mid = _mm256_inserti128_si256(_mm256_castsi128_si256(r_od), r_ev, 1);
  __m256i sum_m = _mm256_sad_epu8(mid, s[0]);
  r_od = _mm_loadu_si128((const __m128i *)p);
  prev = _mm256_inserti128_si256(_mm256_castsi128_si256(r_ev), r_od, 1);
  __m256i sum_d = _mm256_sad_epu8(prev, s[0]);

  for (int i = 1; i < 4; ++i) {
    p += rs;
    sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(prev, s[i]));
    r_ev = _mm_loadu_si128((const __m128i *)p);
    p += rs;
    mid = _mm256_inserti128_si256(_mm256_castsi128_si256(r_od), r_ev, 1);
    sum_m = _mm256_add_epi32(sum_m, _mm256_sad_epu8(mid, s[i]));
    r_od = _mm_loadu_si128((const __m128i *)p);
    prev = _mm256_inserti128_si256(_mm256_castsi128_si256(r_ev), r_od, 1);
    sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(prev, s[i]));
  }
  const __m256i sums_0[4] = { sum_m, sum_u, sum_d, sum_d };
  const __m256i sums_1[4] = { sum_m, sum_d, sum_u, sum_u };
  return reduce_4d_lbd_raw_avx2(swap_ud ? sums_1 : sums_0);
}

// 8-site r == 2 overlap for skip 16x16 (30 16B loads vs 64, doubled for skip).
static AOM_FORCE_INLINE void sad_lbd_16x8_skip_r2_8d_avx2(
    const uint8_t *best_addr, ptrdiff_t raw_rs, const __m256i s[4],
    __m128i *v_sads0_out, __m128i *v_sads1_out) {
  const ptrdiff_t rs = 2 * raw_rs;
  const ptrdiff_t rs2 = 2 * rs;
  const uint8_t *p = best_addr - rs;
  __m256i sum_u = _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[0]);
  p += rs2;
  __m256i cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  __m256i sum_d = _mm256_sad_epu8(cur, s[0]);
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[1]));
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[1]));
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[2]));
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[2]));
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[3]));
  cur = yy_loadu2_128(p + rs, p);
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[3]));
  const __m128i x_ud = reduce_2d_lbd_raw_avx2(sum_u, sum_d);

  const __m128i x_l =
      sad_lbd_16x8_col3_shift1_avx2(best_addr - rs - 2, rs, s, 0);
  const __m128i x_r =
      sad_lbd_16x8_col3_shift1_avx2(best_addr - rs + 2, rs, s, 1);

  const __m128i x_lr = _mm_unpacklo_epi32(x_l, x_r);
  const __m128i x_ur_dl = _mm_unpackhi_epi32(x_r, x_l);
  const __m128i v0 = _mm_unpacklo_epi64(x_ud, x_lr);
  const __m128i v1 = _mm_unpackhi_epi64(x_lr, x_ur_dl);
  *v_sads0_out = _mm_add_epi32(v0, v0);
  *v_sads1_out = _mm_add_epi32(v1, v1);
}

// Evaluates (-4, c), (0, c), (+4, c) on skip 16x16 with 6 paired loads
// (zero permutes).
static AOM_FORCE_INLINE __m128i sad_lbd_16x8_col3_r4_avx2(const uint8_t *p,
                                                          ptrdiff_t rs,
                                                          const __m256i s[4],
                                                          int swap_ud) {
  const ptrdiff_t rs2 = 2 * rs;
  __m256i cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  __m256i sum_u = _mm256_sad_epu8(cur, s[0]);
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[1]));
  __m256i sum_m = _mm256_sad_epu8(cur, s[0]);
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[2]));
  sum_m = _mm256_add_epi32(sum_m, _mm256_sad_epu8(cur, s[1]));
  __m256i sum_d = _mm256_sad_epu8(cur, s[0]);
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[3]));
  sum_m = _mm256_add_epi32(sum_m, _mm256_sad_epu8(cur, s[2]));
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[1]));
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_m = _mm256_add_epi32(sum_m, _mm256_sad_epu8(cur, s[3]));
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[2]));
  cur = yy_loadu2_128(p + rs, p);
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[3]));
  const __m256i sums_0[4] = { sum_m, sum_u, sum_d, sum_d };
  const __m256i sums_1[4] = { sum_m, sum_d, sum_u, sum_u };
  return reduce_4d_lbd_raw_avx2(swap_ud ? sums_1 : sums_0);
}

// 8-site r == 4 overlap for skip 16x16 (36 16B loads vs 64, zero permutes).
static AOM_FORCE_INLINE void sad_lbd_16x8_skip_r4_8d_avx2(
    const uint8_t *best_addr, ptrdiff_t raw_rs, const __m256i s[4],
    __m128i *v_sads0_out, __m128i *v_sads1_out) {
  const ptrdiff_t rs = 2 * raw_rs;
  const ptrdiff_t rs2 = 2 * rs;
  const uint8_t *p = best_addr - rs2;
  __m256i sum_u = _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[0]);
  p += rs2;
  sum_u =
      _mm256_add_epi32(sum_u, _mm256_sad_epu8(yy_loadu2_128(p + rs, p), s[1]));
  p += rs2;
  __m256i cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  __m256i sum_d = _mm256_sad_epu8(cur, s[0]);
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[2]));
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[1]));
  sum_u = _mm256_add_epi32(sum_u, _mm256_sad_epu8(cur, s[3]));
  cur = yy_loadu2_128(p + rs, p);
  p += rs2;
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[2]));
  cur = yy_loadu2_128(p + rs, p);
  sum_d = _mm256_add_epi32(sum_d, _mm256_sad_epu8(cur, s[3]));
  const __m128i x_ud = reduce_2d_lbd_raw_avx2(sum_u, sum_d);

  const __m128i x_l = sad_lbd_16x8_col3_r4_avx2(best_addr - rs2 - 4, rs, s, 0);
  const __m128i x_r = sad_lbd_16x8_col3_r4_avx2(best_addr - rs2 + 4, rs, s, 1);

  const __m128i x_lr = _mm_unpacklo_epi32(x_l, x_r);
  const __m128i x_ur_dl = _mm_unpackhi_epi32(x_r, x_l);
  const __m128i v0 = _mm_unpacklo_epi64(x_ud, x_lr);
  const __m128i v1 = _mm_unpackhi_epi64(x_lr, x_ur_dl);
  *v_sads0_out = _mm_add_epi32(v0, v0);
  *v_sads1_out = _mm_add_epi32(v1, v1);
}

#define APPLY_STD_8D_AVX2(is_ent, l1_lam, r_val, v0, v1, site_base)         \
  do {                                                                      \
    __m128i v_bestsad = _mm_set1_epi32((int)bestsad);                       \
    const int hit0 = !all_lanes_ge_epu32((v0), v_bestsad);                  \
    const int hit1 = !all_lanes_ge_epu32((v1), v_bestsad);                  \
    if (hit0 || hit1) {                                                     \
      if (is_ent) {                                                         \
        const int rm = fmvr[GET_MV_SUBPEL(diff_row - (r_val))];             \
        const int r0 = fmvr[GET_MV_SUBPEL(diff_row)];                       \
        const int rp = fmvr[GET_MV_SUBPEL(diff_row + (r_val))];             \
        const int cm = fmvc[GET_MV_SUBPEL(diff_col - (r_val))];             \
        const int c0 = fmvc[GET_MV_SUBPEL(diff_col)];                       \
        const int cp = fmvc[GET_MV_SUBPEL(diff_col + (r_val))];             \
        const int dr_m_nz = (diff_row != (r_val)) ? 2 : 0;                  \
        const int dr_0_nz = (diff_row != 0) ? 2 : 0;                        \
        const int dr_p_nz = (diff_row != -(r_val)) ? 2 : 0;                 \
        const int dc_m_nz = (diff_col != (r_val)) ? 1 : 0;                  \
        const int dc_0_nz = (diff_col != 0) ? 1 : 0;                        \
        const int dc_p_nz = (diff_col != -(r_val)) ? 1 : 0;                 \
        if (hit0) {                                                         \
          const __m128i v_rates0 =                                          \
              _mm_setr_epi32(mvj[dr_m_nz | dc_0_nz] + rm + c0,              \
                             mvj[dr_p_nz | dc_0_nz] + rp + c0,              \
                             mvj[dr_0_nz | dc_m_nz] + r0 + cm,              \
                             mvj[dr_0_nz | dc_p_nz] + r0 + cp);             \
          const __m128i v_c0 = scale_mvrate_4d_avx2(v_rates0, sad_per_bit); \
          APPLY_BEST_4D_TOTAL_AVX2(_mm_add_epi32((v0), v_c0),               \
                                   (site_base) + 1);                        \
        }                                                                   \
        if (hit1 && !all_lanes_ge_epu32((v1), v_bestsad)) {                 \
          const __m128i v_rates1 =                                          \
              _mm_setr_epi32(mvj[dr_m_nz | dc_m_nz] + rm + cm,              \
                             mvj[dr_p_nz | dc_p_nz] + rp + cp,              \
                             mvj[dr_m_nz | dc_p_nz] + rm + cp,              \
                             mvj[dr_p_nz | dc_m_nz] + rp + cm);             \
          const __m128i v_c1 = scale_mvrate_4d_avx2(v_rates1, sad_per_bit); \
          APPLY_BEST_4D_TOTAL_AVX2(_mm_add_epi32((v1), v_c1),               \
                                   (site_base) + 5);                        \
        }                                                                   \
      } else {                                                              \
        if (hit0) {                                                         \
          const __m128i v_t0 =                                              \
              (l1_lam) ? _mm_add_epi32((v0), compute_mvcost_l1_4d_avx2(     \
                                                 (site_base) + 1, diff_row, \
                                                 diff_col, (l1_lam)))       \
                       : (v0);                                              \
          APPLY_BEST_4D_TOTAL_AVX2(v_t0, (site_base) + 1);                  \
        }                                                                   \
        if (hit1 && !all_lanes_ge_epu32((v1), v_bestsad)) {                 \
          const __m128i v_t1 =                                              \
              (l1_lam) ? _mm_add_epi32((v1), compute_mvcost_l1_4d_avx2(     \
                                                 (site_base) + 5, diff_row, \
                                                 diff_col, (l1_lam)))       \
                       : (v1);                                              \
          APPLY_BEST_4D_TOTAL_AVX2(v_t1, (site_base) + 5);                  \
        }                                                                   \
      }                                                                     \
      bestsad = (unsigned int)_mm_cvtsi128_si32(v_bestsad);                 \
    }                                                                       \
  } while (0)

// Disable GCC's TER pass so s[8] source-row vector live ranges are not
// extended across the variance/MV-cost blocks, cutting stack spills.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-ter")))
#endif
static AOM_NOINLINE int full_pixel_diamond_lbd_16x16_avx2(
    FULLPEL_MV start_mv, const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
    int step_param, FULLPEL_MV *best_mv, FULLPEL_MV_STATS *best_mv_stats,
    FULLPEL_MV *second_best_mv) {
  const MV_COST_PARAMS *const mv_cost_params = &ms_params->mv_cost_params;
  const search_site_config *const cfg = ms_params->search_sites;
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const uint8_t *const src_buf = src->buf;
  const ptrdiff_t ss = (ptrdiff_t)src->stride;
  const ptrdiff_t rs = (ptrdiff_t)ref->stride;
  assert(cfg->stride == ref->stride);
  const FullMvLimits *const mv_limits = &ms_params->mv_limits;
  const int *const mvj = mv_cost_params->mvjcost;
  const int *const fmvr = mv_cost_params->mvcost[0];
  const int *const fmvc = mv_cost_params->mvcost[1];
  const int sad_per_bit = mv_cost_params->sad_per_bit;
  const bool is_entropy = true;
  const int l1_lambda = 0;
  const int num_search_steps = cfg->num_search_steps;
  const int further_steps = num_search_steps - 1 - step_param;

  clamp_fullmv(&start_mv, mv_limits);
  const uint8_t *const start_addr = get_buf_from_fullmv(ref, &start_mv);
  const int start_diff_row = start_mv.row - mv_cost_params->full_ref_mv.row;
  const int start_diff_col = start_mv.col - mv_cost_params->full_ref_mv.col;
  const int start_margin = av1_compute_mv_margin(&start_mv, mv_limits);

  // Preload all 16 source rows ONCE across every n < further_steps restart.
  const __m256i s[8] = {
    yy_loadu2_128(src_buf + ss, src_buf),
    yy_loadu2_128(src_buf + 3 * ss, src_buf + 2 * ss),
    yy_loadu2_128(src_buf + 5 * ss, src_buf + 4 * ss),
    yy_loadu2_128(src_buf + 7 * ss, src_buf + 6 * ss),
    yy_loadu2_128(src_buf + 9 * ss, src_buf + 8 * ss),
    yy_loadu2_128(src_buf + 11 * ss, src_buf + 10 * ss),
    yy_loadu2_128(src_buf + 13 * ss, src_buf + 12 * ss),
    yy_loadu2_128(src_buf + 15 * ss, src_buf + 14 * ss),
  };
  const int src_sum = sum_lbd_16x16_preloaded_avx2(s);

  const unsigned int start_raw =
      sad_lbd_16x16_preloaded_1d_avx2(start_addr, rs, s, /*is_skip=*/0);
  const unsigned int start_mv_sad =
      start_raw + av1_diamond_mvsad_cost(start_diff_row, start_diff_col,
                                         mv_cost_params,
                                         /*is_entropy=*/true, /*l1_lambda=*/0);

  const int64_t row_span =
      (int64_t)mv_limits->row_max - (int64_t)mv_limits->row_min;
  const int64_t col_span =
      (int64_t)mv_limits->col_max - (int64_t)mv_limits->col_min;
  const int64_t max_possible_margin =
      (further_steps > 0) ? (AOMMIN(row_span, col_span) >> 1) : start_margin;
  const int std_r1 = (max_possible_margin >= 1) ? has_std_8sites(cfg, 0, 1) : 0;
  const int std_r2 = (further_steps >= 1 && max_possible_margin >= 2)
                         ? has_std_8sites(cfg, 1, 2)
                         : 0;
  const int fpf_r2 = (further_steps >= 1 && !std_r2 && max_possible_margin >= 2)
                         ? has_fpf_12sites_t1(cfg, 1, 2)
                         : 0;
  const int fpf_r4 = (further_steps >= 2 && max_possible_margin >= 4)
                         ? has_fpf_12sites_t1(cfg, 2, 4)
                         : 0;
  const int *const radius_ptr = cfg->radius;
  const int *const searches_ptr = cfg->searches_per_step;
  const search_site(*const site_ptr)[17] = cfg->site;

  uint32_t seen_mv[16];
  unsigned int seen_cnt = 0;
  if (further_steps > 0) {
    _mm256_storeu_si256((__m256i *)seen_mv, _mm256_setzero_si256());
    _mm256_storeu_si256((__m256i *)(seen_mv + 8), _mm256_setzero_si256());
  }

  FULLPEL_MV global_best_mv = start_mv;
  FULLPEL_MV_STATS global_best_stats = { 0, 0, 0 };
  FULLPEL_MV sec_mv = second_best_mv ? *second_best_mv : start_mv;
  int bestsme = INT_MAX;
  int n = 0;
  int iter = 0;

  for (;;) {
    const int tot_steps = num_search_steps - (step_param + n);
    FULLPEL_MV cur_best_mv = start_mv;
    const uint8_t *best_addr = start_addr;
    unsigned int bestsad = start_mv_sad;
    int diff_row = start_diff_row;
    int diff_col = start_diff_col;
    int mv_margin = start_margin;
    int is_off_center = 0;
    int num_center_steps = 0;

    for (int step = tot_steps - 1; step >= 0; --step) {
      const search_site *const site = site_ptr[step];
      const search_site *best_site = NULL;

      if ((step == 0 && std_r1 && mv_margin >= 1) ||
          (step == 1 && std_r2 && mv_margin >= 2)) {
        const int r = step + 1;
        __m128i v_sads0, v_sads1;
        if (step == 0) {
          sad_lbd_16x16_r1_8d_avx2(best_addr, rs, s, &v_sads0, &v_sads1);
        } else {
          sad_lbd_16x16_std_r2_8d_avx2(best_addr, rs, s, &v_sads0, &v_sads1);
        }
        APPLY_STD_8D_AVX2(true, 0, r, v_sads0, v_sads1, site);
      } else if ((step == 1 && fpf_r2 && mv_margin >= 2) ||
                 (step == 2 && fpf_r4 && mv_margin >= 4)) {
        const int r = (step == 1) ? 2 : 4;
        __m128i v_sads0, v_sads1, v_sads2;
        sad_lbd_16x16_fpf_12d_avx2(best_addr, rs, r, s, &v_sads0, &v_sads1,
                                   &v_sads2);
        __m128i v_bestsad = _mm_set1_epi32((int)bestsad);
        const int hit0 = !all_lanes_ge_epu32(v_sads0, v_bestsad);
        const int hit1 = !all_lanes_ge_epu32(v_sads1, v_bestsad);
        const int hit2 = !all_lanes_ge_epu32(v_sads2, v_bestsad);
        if (hit0 || hit1 || hit2) {
          const int r_mr = fmvr[GET_MV_SUBPEL(diff_row - r)];
          const int r_m1 = fmvr[GET_MV_SUBPEL(diff_row - 1)];
          const int r_0 = fmvr[GET_MV_SUBPEL(diff_row)];
          const int r_p1 = fmvr[GET_MV_SUBPEL(diff_row + 1)];
          const int r_pr = fmvr[GET_MV_SUBPEL(diff_row + r)];
          const int c_mr = fmvc[GET_MV_SUBPEL(diff_col - r)];
          const int c_m1 = fmvc[GET_MV_SUBPEL(diff_col - 1)];
          const int c_0 = fmvc[GET_MV_SUBPEL(diff_col)];
          const int c_p1 = fmvc[GET_MV_SUBPEL(diff_col + 1)];
          const int c_pr = fmvc[GET_MV_SUBPEL(diff_col + r)];
          const int dr_mr = (diff_row != r) ? 2 : 0;
          const int dr_m1 = (diff_row != 1) ? 2 : 0;
          const int dr_0 = (diff_row != 0) ? 2 : 0;
          const int dr_p1 = (diff_row != -1) ? 2 : 0;
          const int dr_pr = (diff_row != -r) ? 2 : 0;
          const int dc_mr = (diff_col != r) ? 1 : 0;
          const int dc_m1 = (diff_col != 1) ? 1 : 0;
          const int dc_0 = (diff_col != 0) ? 1 : 0;
          const int dc_p1 = (diff_col != -1) ? 1 : 0;
          const int dc_pr = (diff_col != -r) ? 1 : 0;
          if (hit0) {
            const __m128i v_r0 = _mm_setr_epi32(
                mvj[dr_mr | dc_0] + r_mr + c_0, mvj[dr_pr | dc_0] + r_pr + c_0,
                mvj[dr_0 | dc_mr] + r_0 + c_mr, mvj[dr_0 | dc_pr] + r_0 + c_pr);
            const __m128i v_c0 = scale_mvrate_4d_avx2(v_r0, sad_per_bit);
            APPLY_BEST_4D_TOTAL_AVX2(_mm_add_epi32(v_sads0, v_c0), site + 1);
          }
          if (hit1 && !all_lanes_ge_epu32(v_sads1, v_bestsad)) {
            const __m128i v_r1 =
                _mm_setr_epi32(mvj[dr_mr | dc_m1] + r_mr + c_m1,
                               mvj[dr_pr | dc_p1] + r_pr + c_p1,
                               mvj[dr_m1 | dc_pr] + r_m1 + c_pr,
                               mvj[dr_p1 | dc_mr] + r_p1 + c_mr);
            const __m128i v_c1 = scale_mvrate_4d_avx2(v_r1, sad_per_bit);
            APPLY_BEST_4D_TOTAL_AVX2(_mm_add_epi32(v_sads1, v_c1), site + 5);
          }
          if (hit2 && !all_lanes_ge_epu32(v_sads2, v_bestsad)) {
            const __m128i v_r2 =
                _mm_setr_epi32(mvj[dr_mr | dc_p1] + r_mr + c_p1,
                               mvj[dr_pr | dc_m1] + r_pr + c_m1,
                               mvj[dr_p1 | dc_pr] + r_p1 + c_pr,
                               mvj[dr_m1 | dc_mr] + r_m1 + c_mr);
            const __m128i v_c2 = scale_mvrate_4d_avx2(v_r2, sad_per_bit);
            APPLY_BEST_4D_TOTAL_AVX2(_mm_add_epi32(v_sads2, v_c2), site + 9);
          }
          bestsad = (unsigned int)_mm_cvtsi128_si32(v_bestsad);
        }
      } else {
        const search_site *cur_site = site + 1;
        const int num_searches = searches_ptr[step];
        const search_site *const s_end = cur_site + num_searches;
        const int r = radius_ptr[step];
        if (r <= mv_margin) {
          assert((num_searches & 3) == 0);
          __m128i v_bestsad = _mm_set1_epi32((int)bestsad);
          for (; cur_site < s_end; cur_site += 4) {
            const __m128i v_sads =
                sad_lbd_16x16_preloaded_4d_avx2(best_addr, cur_site, rs, s);
            UPDATE_BEST_4D_FAST_AVX2(v_sads, cur_site);
          }
          bestsad = (unsigned int)_mm_cvtsi128_si32(v_bestsad);
        } else {
          for (; cur_site < s_end; ++cur_site) {
            const FULLPEL_MV this_mv = { cur_best_mv.row + cur_site->mv.row,
                                         cur_best_mv.col + cur_site->mv.col };
            if (av1_is_fullmv_in_range(mv_limits, this_mv)) {
              const uint8_t *const check_here = best_addr + cur_site->offset;
              unsigned int thissad = sad_lbd_16x16_preloaded_1d_avx2(
                  check_here, rs, s, /*is_skip=*/0);
              if (thissad < bestsad) {
                const int cand_diff_row = diff_row + cur_site->mv.row;
                const int cand_diff_col = diff_col + cur_site->mv.col;
                thissad += av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,
                                                  mv_cost_params,
                                                  /*is_entropy=*/true,
                                                  /*l1_lambda=*/0);
                if (thissad < bestsad) {
                  bestsad = thissad;
                  best_site = cur_site;
                }
              }
            }
          }
        }
      }

      if (best_site != NULL) {
        sec_mv = cur_best_mv;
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
        int next_step_size = radius_ptr[step - 1];
        while (next_step_size == radius_ptr[step] && step > 2) {
          num_center_steps++;
          --step;
          next_step_size = radius_ptr[step - 1];
        }
      }
    }

    const int dup = (further_steps > 0) ? check_and_record_seen_mv_avx2(
                                              cur_best_mv, seen_mv, &seen_cnt)
                                        : 0;
    if (!dup) {
      FULLPEL_MV_STATS mv_stats;
      mv_stats.distortion = variance_lbd_16x16_preloaded_avx2(
          best_addr, rs, src_sum, s, &mv_stats.sse);
      mv_stats.err_cost =
          fullmv_err_cost_entropy_avx2(cur_best_mv, mv_cost_params);
      const int thissme = (int)mv_stats.distortion + mv_stats.err_cost;
      if (iter == 0 || thissme < bestsme) {
        bestsme = thissme;
        global_best_mv = cur_best_mv;
        global_best_stats = mv_stats;
      }
    }

    if (iter == 0) {
      n = num_center_steps;
    } else if (num_center_steps) {
      n += num_center_steps;
    }
    if (n >= further_steps) break;
    ++n;
    ++iter;
  }

  *best_mv = global_best_mv;
  *best_mv_stats = global_best_stats;
  if (second_best_mv != NULL) *second_best_mv = sec_mv;
  return bestsme;
}

// Disable GCC's TER pass so s[4] source-row vector live ranges are not
// extended across the variance/MV-cost blocks, cutting stack spills.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-ter")))
#endif
static AOM_NOINLINE int full_pixel_diamond_lbd_16x8_skip_avx2(
    FULLPEL_MV start_mv, const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
    int step_param, FULLPEL_MV *best_mv, FULLPEL_MV_STATS *best_mv_stats,
    FULLPEL_MV *second_best_mv) {
  const MV_COST_PARAMS *const mv_cost_params = &ms_params->mv_cost_params;
  const search_site_config *const cfg = ms_params->search_sites;
  const struct buf_2d *const src = ms_params->ms_buffers.src;
  const struct buf_2d *const ref = ms_params->ms_buffers.ref;
  const uint8_t *const src_buf = src->buf;
  const ptrdiff_t raw_ss = (ptrdiff_t)src->stride;
  const ptrdiff_t ss = 2 * raw_ss;
  const ptrdiff_t raw_rs = (ptrdiff_t)ref->stride;
  const ptrdiff_t rs = 2 * raw_rs;
  assert(cfg->stride == ref->stride);
  const FullMvLimits *const mv_limits = &ms_params->mv_limits;
  const MV_COST_TYPE cost_type = mv_cost_params->mv_cost_type;
  const bool is_entropy = (cost_type == MV_COST_ENTROPY);
  const int l1_lambda = is_entropy ? 0 : av1_diamond_l1_lambda(cost_type);
  const int *const mvj = mv_cost_params->mvjcost;
  const int *const fmvr = mv_cost_params->mvcost[0];
  const int *const fmvc = mv_cost_params->mvcost[1];
  const int sad_per_bit = mv_cost_params->sad_per_bit;
  const int num_search_steps = cfg->num_search_steps;
  const int further_steps = num_search_steps - 1 - step_param;

  clamp_fullmv(&start_mv, mv_limits);
  const uint8_t *const start_addr = get_buf_from_fullmv(ref, &start_mv);
  const int start_diff_row = start_mv.row - mv_cost_params->full_ref_mv.row;
  const int start_diff_col = start_mv.col - mv_cost_params->full_ref_mv.col;
  const int start_margin = av1_compute_mv_margin(&start_mv, mv_limits);

  // Preload all 8 skipped source rows ONCE in 4 YMMs across all restarts.
  const __m256i s[4] = {
    yy_loadu2_128(src_buf + ss, src_buf),
    yy_loadu2_128(src_buf + 3 * ss, src_buf + 2 * ss),
    yy_loadu2_128(src_buf + 5 * ss, src_buf + 4 * ss),
    yy_loadu2_128(src_buf + 7 * ss, src_buf + 6 * ss),
  };
  const int src_sum = sum_lbd_16x16_skip_avx2(src_buf + raw_ss, ss, s);

  const unsigned int start_raw =
      sad_lbd_16x8_preloaded_1d_avx2(start_addr, rs, s, /*is_skip=*/1);
  const unsigned int start_mv_sad =
      start_raw + av1_diamond_mvsad_cost(start_diff_row, start_diff_col,
                                         mv_cost_params, is_entropy, l1_lambda);

  const int64_t row_span =
      (int64_t)mv_limits->row_max - (int64_t)mv_limits->row_min;
  const int64_t col_span =
      (int64_t)mv_limits->col_max - (int64_t)mv_limits->col_min;
  const int64_t max_possible_margin =
      (further_steps > 0) ? (AOMMIN(row_span, col_span) >> 1) : start_margin;
  const int std_r1 = (max_possible_margin >= 1) ? has_std_8sites(cfg, 0, 1) : 0;
  const int std_r2 = (further_steps >= 1 && max_possible_margin >= 2)
                         ? has_std_8sites(cfg, 1, 2)
                         : 0;
  const int std_r4 = (further_steps >= 2 && max_possible_margin >= 4)
                         ? has_std_8sites(cfg, 2, 4)
                         : 0;
  const int *const radius_ptr = cfg->radius;
  const int *const searches_ptr = cfg->searches_per_step;
  const search_site(*const site_ptr)[17] = cfg->site;

  uint32_t seen_mv[16];
  unsigned int seen_cnt = 0;
  if (further_steps > 0) {
    _mm256_storeu_si256((__m256i *)seen_mv, _mm256_setzero_si256());
    _mm256_storeu_si256((__m256i *)(seen_mv + 8), _mm256_setzero_si256());
  }

  FULLPEL_MV global_best_mv = start_mv;
  FULLPEL_MV_STATS global_best_stats = { 0, 0, 0 };
  FULLPEL_MV sec_mv = second_best_mv ? *second_best_mv : start_mv;
  int bestsme = INT_MAX;
  int n = 0;
  int iter = 0;

  for (;;) {
    const int tot_steps = num_search_steps - (step_param + n);
    FULLPEL_MV cur_best_mv = start_mv;
    const uint8_t *best_addr = start_addr;
    unsigned int bestsad = start_mv_sad;
    int diff_row = start_diff_row;
    int diff_col = start_diff_col;
    int mv_margin = start_margin;
    int is_off_center = 0;
    int num_center_steps = 0;

    for (int step = tot_steps - 1; step >= 0; --step) {
      const search_site *const site = site_ptr[step];
      const search_site *best_site = NULL;

      if ((step == 0 && std_r1 && mv_margin >= 1) ||
          (step == 1 && std_r2 && mv_margin >= 2) ||
          (step == 2 && std_r4 && mv_margin >= 4)) {
        const int r = 1 << step;
        __m128i v_sads0, v_sads1;
        if (step == 0) {
          sad_lbd_16x8_skip_r1_8d_avx2(best_addr, raw_rs, s, &v_sads0,
                                       &v_sads1);
        } else if (step == 1) {
          sad_lbd_16x8_skip_r2_8d_avx2(best_addr, raw_rs, s, &v_sads0,
                                       &v_sads1);
        } else {
          sad_lbd_16x8_skip_r4_8d_avx2(best_addr, raw_rs, s, &v_sads0,
                                       &v_sads1);
        }
        APPLY_STD_8D_AVX2(is_entropy, l1_lambda, r, v_sads0, v_sads1, site);
      } else {
        const search_site *cur_site = site + 1;
        const int num_searches = searches_ptr[step];
        const search_site *const s_end = cur_site + num_searches;
        const int r = radius_ptr[step];
        if (r <= mv_margin) {
          assert((num_searches & 3) == 0);
          __m128i v_bestsad = _mm_set1_epi32((int)bestsad);
          for (; cur_site < s_end; cur_site += 4) {
            const __m128i v_raw =
                sad_lbd_16x8_preloaded_4d_avx2(best_addr, cur_site, rs, s);
            const __m128i v_sads = _mm_add_epi32(v_raw, v_raw);
            UPDATE_BEST_4D_FAST_AVX2(v_sads, cur_site);
          }
          bestsad = (unsigned int)_mm_cvtsi128_si32(v_bestsad);
        } else {
          for (; cur_site < s_end; ++cur_site) {
            const FULLPEL_MV this_mv = { cur_best_mv.row + cur_site->mv.row,
                                         cur_best_mv.col + cur_site->mv.col };
            if (av1_is_fullmv_in_range(mv_limits, this_mv)) {
              const uint8_t *const check_here = best_addr + cur_site->offset;
              unsigned int thissad = sad_lbd_16x8_preloaded_1d_avx2(
                  check_here, rs, s, /*is_skip=*/1);
              if (thissad < bestsad) {
                const int cand_diff_row = diff_row + cur_site->mv.row;
                const int cand_diff_col = diff_col + cur_site->mv.col;
                thissad += av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,
                                                  mv_cost_params, is_entropy,
                                                  l1_lambda);
                if (thissad < bestsad) {
                  bestsad = thissad;
                  best_site = cur_site;
                }
              }
            }
          }
        }
      }

      if (best_site != NULL) {
        sec_mv = cur_best_mv;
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
        int next_step_size = radius_ptr[step - 1];
        while (next_step_size == radius_ptr[step] && step > 2) {
          num_center_steps++;
          --step;
          next_step_size = radius_ptr[step - 1];
        }
      }
    }

    const int dup = (further_steps > 0) ? check_and_record_seen_mv_avx2(
                                              cur_best_mv, seen_mv, &seen_cnt)
                                        : 0;
    if (!dup) {
      FULLPEL_MV_STATS mv_stats;
      mv_stats.distortion = variance_lbd_16x16_skip_avx2(
          src_buf + raw_ss, ss, best_addr, raw_rs, src_sum, s, &mv_stats.sse);
      mv_stats.err_cost =
          is_entropy ? fullmv_err_cost_entropy_avx2(cur_best_mv, mv_cost_params)
                     : fullmv_err_cost_l1_avx2(cur_best_mv, mv_cost_params);
      const int thissme = (int)mv_stats.distortion + mv_stats.err_cost;
      if (iter == 0 || thissme < bestsme) {
        bestsme = thissme;
        global_best_mv = cur_best_mv;
        global_best_stats = mv_stats;
      }
    }

    if (iter == 0) {
      n = num_center_steps;
    } else if (num_center_steps) {
      n += num_center_steps;
    }
    if (n >= further_steps) break;
    ++n;
    ++iter;
  }

  *best_mv = global_best_mv;
  *best_mv_stats = global_best_stats;
  if (second_best_mv != NULL) *second_best_mv = sec_mv;
  return bestsme;
}

int av1_full_pixel_diamond_avx2(FULLPEL_MV start_mv,
                                const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                int step_param, FULLPEL_MV *best_mv,
                                FULLPEL_MV_STATS *best_mv_stats,
                                FULLPEL_MV *second_best_mv) {
  assert(ms_params != NULL && best_mv != NULL && best_mv_stats != NULL);
  const aom_variance_fn_ptr_t *const vfp = ms_params->vfp;
  const MV_COST_PARAMS *const mv_cost_params = &ms_params->mv_cost_params;
  const search_site_config *const cfg = ms_params->search_sites;
  assert(ms_params->ms_buffers.src != NULL &&
         ms_params->ms_buffers.ref != NULL);
  if (ms_params->bsize == BLOCK_16X16 &&
      ms_params->ms_buffers.second_pred == NULL &&
      ms_params->ms_buffers.mask == NULL && vfp != NULL && cfg != NULL &&
      cfg->stride == ms_params->ms_buffers.ref->stride && step_param >= 0 &&
      cfg->num_search_steps > step_param &&
      cfg->num_search_steps <= MAX_MVSEARCH_STEPS * 2 &&
      vfp->vf == aom_variance16x16) {
    const MV_COST_TYPE ct = mv_cost_params->mv_cost_type;
    const bool entropy_ok =
        (ct == MV_COST_ENTROPY && mv_cost_params->ref_mv != NULL &&
         mv_cost_params->mvjcost != NULL && mv_cost_params->mvcost[0] != NULL &&
         mv_cost_params->mvcost[1] != NULL);
    if (ms_params->sdf == vfp->sdf && ms_params->sdx4df == vfp->sdx4df &&
        vfp->sdf == aom_sad16x16 && vfp->sdx4df == aom_sad16x16x4d) {
      if (entropy_ok) {
        return full_pixel_diamond_lbd_16x16_avx2(start_mv, ms_params,
                                                 step_param, best_mv,
                                                 best_mv_stats, second_best_mv);
      }
    } else if (vfp->sdsf != NULL && vfp->sdsx4df != NULL &&
               ms_params->sdf == vfp->sdsf &&
               ms_params->sdx4df == vfp->sdsx4df &&
               vfp->sdsf == aom_sad_skip_16x16 &&
               vfp->sdsx4df == aom_sad_skip_16x16x4d) {
      if (entropy_ok || ct == MV_COST_NONE ||
          ((ct == MV_COST_L1_LOWRES || ct == MV_COST_L1_MIDRES ||
            ct == MV_COST_L1_HDRES) &&
           mv_cost_params->ref_mv != NULL)) {
        return full_pixel_diamond_lbd_16x8_skip_avx2(
            start_mv, ms_params, step_param, best_mv, best_mv_stats,
            second_best_mv);
      }
    }
  }
  return av1_full_pixel_diamond_c(start_mv, ms_params, step_param, best_mv,
                                  best_mv_stats, second_best_mv);
}
