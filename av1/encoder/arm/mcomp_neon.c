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

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/sum_neon.h"
#include "aom_ports/mem.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/mcomp.h"

static AOM_FORCE_INLINE uint32_t hmin_u32x4(uint32x4_t v) {
#if AOM_ARCH_AARCH64
  return vminvq_u32(v);
#else
  uint32x2_t m = vmin_u32(vget_low_u32(v), vget_high_u32(v));
  m = vpmin_u32(m, m);
  return vget_lane_u32(m, 0);
#endif
}

static AOM_FORCE_INLINE uint32x4_t
reduce_4d_u16x8_to_u32x4(const uint16x8_t sum[4]) {
  const uint32x4_t u32[4] = {
    vpaddlq_u16(sum[0]),
    vpaddlq_u16(sum[1]),
    vpaddlq_u16(sum[2]),
    vpaddlq_u16(sum[3]),
  };
  return horizontal_add_4d_u32x4(u32);
}

// Two-stage 4-way update:
//   Stage 1: Reject immediately if min(v_sads) >= sad_th
//            (bestsad - min_mvcost), skipping mvcost evaluation on
//            non-improving batches.
//   Stage 2: Extract lanes and evaluate scalar MV cost only for lanes below
//            sad_th so MV-cost state does not occupy NEON registers across
//            loops.
#define UPDATE_BEST_4D_FAST_NEON(v_sads_expr, s_ptr)                        \
  do {                                                                      \
    const uint32x4_t v_s_ = (v_sads_expr);                                  \
    if (hmin_u32x4(v_s_) < sad_th) {                                        \
      const uint32_t s_arr_[4] = {                                          \
        vgetq_lane_u32(v_s_, 0),                                            \
        vgetq_lane_u32(v_s_, 1),                                            \
        vgetq_lane_u32(v_s_, 2),                                            \
        vgetq_lane_u32(v_s_, 3),                                            \
      };                                                                    \
      for (int k_ = 0; k_ < 4; ++k_) {                                      \
        unsigned int thissad_ = s_arr_[k_];                                 \
        if (thissad_ < sad_th) {                                            \
          thissad_ += av1_diamond_mvsad_cost(                               \
              diff_row + (s_ptr)[k_].mv.row, diff_col + (s_ptr)[k_].mv.col, \
              mv_cost_params, is_entropy, l1_lambda);                       \
          if (thissad_ < bestsad) {                                         \
            bestsad = thissad_;                                             \
            sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u;  \
            best_site = &(s_ptr)[k_];                                       \
          }                                                                 \
        }                                                                   \
      }                                                                     \
    }                                                                       \
  } while (0)

// Specialized kernels below are marked AOM_NOINLINE so each keeps dedicated
// vector register allocation, enables tail-call dispatch from
// av1_diamond_search_sad_neon(), and bounds -O0 stack usage.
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
    const unsigned int min_mvcost = av1_min_global_mvsad_cost(mv_cost_params); \
    const search_site_config *const cfg = ms_params->search_sites;             \
    const FullMvLimits *const mv_limits = &ms_params->mv_limits;               \
                                                                               \
    bool is_off_center = false;                                                \
    int num_center_steps = 0;                                                  \
    FULLPEL_MV cur_best_mv = start_mv;                                         \
    FULLPEL_MV tmp_second_best_mv =                                            \
        second_best_mv ? *second_best_mv : cur_best_mv;                        \
    const uint8_t *best_addr = get_buf_from_fullmv(ref, &start_mv);            \
    unsigned int bestsad = start_mv_sad;                                       \
    unsigned int sad_th =                                                      \
        (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u;                  \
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
        for (; s < s_end; s += 4) {                                            \
          uint32x4_t v_raw_sads;                                               \
          SAD4D_CODE                                                           \
          const uint32x4_t v_sads =                                            \
              is_skip ? vshlq_n_u32(v_raw_sads, 1) : v_raw_sads;               \
          UPDATE_BEST_4D_FAST_NEON(v_sads, s);                                 \
        }                                                                      \
      } else {                                                                 \
        for (; s < s_end; ++s) {                                               \
          const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,            \
                                       cur_best_mv.col + s->mv.col };          \
          if (av1_is_fullmv_in_range(mv_limits, this_mv)) {                    \
            const uint8_t *const check_here = best_addr + s->offset;           \
            unsigned int thissad = (SAD1D_EXPR);                               \
            if (thissad < sad_th) {                                            \
              const int cand_diff_row = diff_row + s->mv.row;                  \
              const int cand_diff_col = diff_col + s->mv.col;                  \
              thissad += av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,  \
                                                mv_cost_params, is_entropy,    \
                                                l1_lambda);                    \
              if (thissad < bestsad) {                                         \
                bestsad = thissad;                                             \
                sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u; \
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
        is_off_center = true;                                                  \
      }                                                                        \
                                                                               \
      if (!is_off_center) num_center_steps++;                                  \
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
// LowBD NEON SAD helpers
// =============================================================================

static AOM_FORCE_INLINE uint32x4_t
sad_lbd_4x4_preloaded_4d_neon(const uint8_t *best_addr, const search_site *s,
                              ptrdiff_t rs, uint8x16_t s0123) {
  const uint8x16_t r0 = load_unaligned_u8q(best_addr + s[0].offset, rs);
  const uint8x16_t r1 = load_unaligned_u8q(best_addr + s[1].offset, rs);
  const uint8x16_t r2 = load_unaligned_u8q(best_addr + s[2].offset, rs);
  const uint8x16_t r3 = load_unaligned_u8q(best_addr + s[3].offset, rs);
  const uint16x8_t sum[4] = {
    vpaddlq_u8(vabdq_u8(s0123, r0)),
    vpaddlq_u8(vabdq_u8(s0123, r1)),
    vpaddlq_u8(vabdq_u8(s0123, r2)),
    vpaddlq_u8(vabdq_u8(s0123, r3)),
  };
  return horizontal_add_4d_u16x8(sum);
}

static AOM_FORCE_INLINE unsigned int sad_lbd_4x4_preloaded_1d_neon(
    const uint8_t *rp, ptrdiff_t rs, uint8x16_t s0123, int is_skip) {
  const uint16x8_t sum =
      vpaddlq_u8(vabdq_u8(s0123, load_unaligned_u8q(rp, rs)));
  return horizontal_add_u16x8(sum) << is_skip;
}

DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(
    diamond_search_lbd_4x4_neon,
    const uint8x16_t s0123 = load_unaligned_u8q(src_buf, ss);
    , v_raw_sads = sad_lbd_4x4_preloaded_4d_neon(best_addr, s, rs, s0123);
    , sad_lbd_4x4_preloaded_1d_neon(check_here, rs, s0123, is_skip))

static AOM_FORCE_INLINE uint32x4_t
sad_lbd_8x8_preloaded_4d_neon(const uint8_t *best_addr, const search_site *s,
                              ptrdiff_t rs, const uint8x8_t sv[8]) {
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  uint16x8_t sum[4] = {
    vabdl_u8(sv[0], vld1_u8(r0)),
    vabdl_u8(sv[0], vld1_u8(r1)),
    vabdl_u8(sv[0], vld1_u8(r2)),
    vabdl_u8(sv[0], vld1_u8(r3)),
  };
  for (int row = 1; row < 8; ++row) {
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    sum[0] = vabal_u8(sum[0], sv[row], vld1_u8(r0));
    sum[1] = vabal_u8(sum[1], sv[row], vld1_u8(r1));
    sum[2] = vabal_u8(sum[2], sv[row], vld1_u8(r2));
    sum[3] = vabal_u8(sum[3], sv[row], vld1_u8(r3));
  }
  return horizontal_add_4d_u16x8(sum);
}

static AOM_FORCE_INLINE unsigned int sad_lbd_8x8_preloaded_1d_neon(
    const uint8_t *rp, ptrdiff_t rs, const uint8x8_t sv[8], int is_skip) {
  uint16x8_t sum = vabdl_u8(sv[0], vld1_u8(rp));
  for (int row = 1; row < 8; ++row) {
    rp += rs;
    sum = vabal_u8(sum, sv[row], vld1_u8(rp));
  }
  return horizontal_add_u16x8(sum) << is_skip;
}

DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(
    diamond_search_lbd_8x8_neon, uint8x8_t sv[8];
    for (int row = 0; row < 8;
         ++row) { sv[row] = vld1_u8(src_buf + row * ss); },
    v_raw_sads = sad_lbd_8x8_preloaded_4d_neon(best_addr, s, rs, sv);
    , sad_lbd_8x8_preloaded_1d_neon(check_here, rs, sv, is_skip))

// Preloading 8-16 128-bit source rows plus 4 accumulators needs >16 Q
// registers, so guard 16x8 and 16x16 preloaded kernels for AArch64 (32-bit
// ARMv7 routes through diamond_search_lbd_wide_neon).
// Note on diagonal skip-overlap (o3 - o0 == rs && o1 - o2 == rs): at r == 1
// with skip-row stride rs = 2 * ref_stride, candidate 3 (row +1, col -1)
// reads candidate 0's (-1, -1) reference rows shifted by one row, and
// candidate 1 (+1, +1) reads candidate 2's (-1, +1) rows shifted by one row,
// allowing two reference loads per row to feed all four candidates via the
// lagged source row.
#if AOM_ARCH_AARCH64
static AOM_FORCE_INLINE uint32x4_t
sad_lbd_16x8_preloaded_4d_neon(const uint8_t *best_addr, const search_site *s,
                               ptrdiff_t rs, const uint8x16_t sv[8]) {
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint8_t *r0 = best_addr + o0;
  const uint8_t *r2 = best_addr + o2;
  // Batch 1 at r == 1 on skip_16x16: r3 == r0 + rs and r1 == r2 + rs.
  if (o3 - o0 == rs && o1 - o2 == rs) {
    uint8x16_t rv0 = vld1q_u8(r0);
    uint8x16_t rv2 = vld1q_u8(r2);
    uint16x8_t sum0 = vpaddlq_u8(vabdq_u8(sv[0], rv0));
    uint16x8_t sum2 = vpaddlq_u8(vabdq_u8(sv[0], rv2));
    r0 += rs;
    r2 += rs;
    rv0 = vld1q_u8(r0);
    rv2 = vld1q_u8(r2);
    sum0 = vpadalq_u8(sum0, vabdq_u8(sv[1], rv0));
    uint16x8_t sum3 = vpaddlq_u8(vabdq_u8(sv[0], rv0));
    sum2 = vpadalq_u8(sum2, vabdq_u8(sv[1], rv2));
    uint16x8_t sum1 = vpaddlq_u8(vabdq_u8(sv[0], rv2));
    for (int row = 2; row < 8; ++row) {
      r0 += rs;
      r2 += rs;
      rv0 = vld1q_u8(r0);
      rv2 = vld1q_u8(r2);
      sum0 = vpadalq_u8(sum0, vabdq_u8(sv[row], rv0));
      sum3 = vpadalq_u8(sum3, vabdq_u8(sv[row - 1], rv0));
      sum2 = vpadalq_u8(sum2, vabdq_u8(sv[row], rv2));
      sum1 = vpadalq_u8(sum1, vabdq_u8(sv[row - 1], rv2));
    }
    sum3 = vpadalq_u8(sum3, vabdq_u8(sv[7], vld1q_u8(r0 + rs)));
    sum1 = vpadalq_u8(sum1, vabdq_u8(sv[7], vld1q_u8(r2 + rs)));
    const uint16x8_t sums[4] = { sum0, sum1, sum2, sum3 };
    return horizontal_add_4d_u16x8(sums);
  }
  const uint8_t *r1 = best_addr + o1;
  const uint8_t *r3 = best_addr + o3;
  uint16x8_t sum[4] = {
    vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(r0))),
    vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(r1))),
    vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(r2))),
    vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(r3))),
  };
  for (int row = 1; row < 8; ++row) {
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    sum[0] = vpadalq_u8(sum[0], vabdq_u8(sv[row], vld1q_u8(r0)));
    sum[1] = vpadalq_u8(sum[1], vabdq_u8(sv[row], vld1q_u8(r1)));
    sum[2] = vpadalq_u8(sum[2], vabdq_u8(sv[row], vld1q_u8(r2)));
    sum[3] = vpadalq_u8(sum[3], vabdq_u8(sv[row], vld1q_u8(r3)));
  }
  return horizontal_add_4d_u16x8(sum);
}

static AOM_FORCE_INLINE unsigned int sad_lbd_16x8_preloaded_1d_neon(
    const uint8_t *rp, ptrdiff_t rs, const uint8x16_t sv[8], int is_skip) {
  uint16x8_t sum = vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(rp)));
  for (int row = 1; row < 8; ++row) {
    rp += rs;
    sum = vpadalq_u8(sum, vabdq_u8(sv[row], vld1q_u8(rp)));
  }
  return horizontal_add_u16x8(sum) << is_skip;
}

DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(
    diamond_search_lbd_16x8_neon, uint8x16_t sv[8];
    for (int row = 0; row < 8;
         ++row) { sv[row] = vld1q_u8(src_buf + row * ss); },
    v_raw_sads = sad_lbd_16x8_preloaded_4d_neon(best_addr, s, rs, sv);
    , sad_lbd_16x8_preloaded_1d_neon(check_here, rs, sv, is_skip))

static AOM_FORCE_INLINE uint32x4_t
sad_lbd_16x16_preloaded_4d_neon(const uint8_t *best_addr, const search_site *s,
                                ptrdiff_t rs, const uint8x16_t sv[16]) {
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint8_t *r0 = best_addr + o0;
  const uint8_t *r2 = best_addr + o2;
  if (o3 - o0 == rs && o1 - o2 == rs) {
    uint8x16_t rv0 = vld1q_u8(r0);
    uint8x16_t rv2 = vld1q_u8(r2);
    uint16x8_t sum0 = vpaddlq_u8(vabdq_u8(sv[0], rv0));
    uint16x8_t sum2 = vpaddlq_u8(vabdq_u8(sv[0], rv2));
    r0 += rs;
    r2 += rs;
    rv0 = vld1q_u8(r0);
    rv2 = vld1q_u8(r2);
    sum0 = vpadalq_u8(sum0, vabdq_u8(sv[1], rv0));
    uint16x8_t sum3 = vpaddlq_u8(vabdq_u8(sv[0], rv0));
    sum2 = vpadalq_u8(sum2, vabdq_u8(sv[1], rv2));
    uint16x8_t sum1 = vpaddlq_u8(vabdq_u8(sv[0], rv2));
    for (int row = 2; row < 16; ++row) {
      r0 += rs;
      r2 += rs;
      rv0 = vld1q_u8(r0);
      rv2 = vld1q_u8(r2);
      sum0 = vpadalq_u8(sum0, vabdq_u8(sv[row], rv0));
      sum3 = vpadalq_u8(sum3, vabdq_u8(sv[row - 1], rv0));
      sum2 = vpadalq_u8(sum2, vabdq_u8(sv[row], rv2));
      sum1 = vpadalq_u8(sum1, vabdq_u8(sv[row - 1], rv2));
    }
    sum3 = vpadalq_u8(sum3, vabdq_u8(sv[15], vld1q_u8(r0 + rs)));
    sum1 = vpadalq_u8(sum1, vabdq_u8(sv[15], vld1q_u8(r2 + rs)));
    const uint16x8_t sums[4] = { sum0, sum1, sum2, sum3 };
    return horizontal_add_4d_u16x8(sums);
  }
  const uint8_t *r1 = best_addr + o1;
  const uint8_t *r3 = best_addr + o3;
  uint16x8_t sum[4] = {
    vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(r0))),
    vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(r1))),
    vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(r2))),
    vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(r3))),
  };
  for (int row = 1; row < 16; ++row) {
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    sum[0] = vpadalq_u8(sum[0], vabdq_u8(sv[row], vld1q_u8(r0)));
    sum[1] = vpadalq_u8(sum[1], vabdq_u8(sv[row], vld1q_u8(r1)));
    sum[2] = vpadalq_u8(sum[2], vabdq_u8(sv[row], vld1q_u8(r2)));
    sum[3] = vpadalq_u8(sum[3], vabdq_u8(sv[row], vld1q_u8(r3)));
  }
  return horizontal_add_4d_u16x8(sum);
}

static AOM_FORCE_INLINE unsigned int sad_lbd_16x16_preloaded_1d_neon(
    const uint8_t *rp, ptrdiff_t rs, const uint8x16_t sv[16], int is_skip) {
  uint16x8_t sum = vpaddlq_u8(vabdq_u8(sv[0], vld1q_u8(rp)));
  for (int row = 1; row < 16; ++row) {
    rp += rs;
    sum = vpadalq_u8(sum, vabdq_u8(sv[row], vld1q_u8(rp)));
  }
  return horizontal_add_u16x8(sum) << is_skip;
}

DEFINE_DIAMOND_LBD_PRELOAD_KERNEL(
    diamond_search_lbd_16x16_neon, uint8x16_t sv[16];
    for (int row = 0; row < 16;
         ++row) { sv[row] = vld1q_u8(src_buf + row * ss); },
    v_raw_sads = sad_lbd_16x16_preloaded_4d_neon(best_addr, s, rs, sv);
    , sad_lbd_16x16_preloaded_1d_neon(check_here, rs, sv, is_skip))
#endif  // AOM_ARCH_AARCH64

static AOM_FORCE_INLINE uint32x4_t
sad_lbd_16xN_4d_neon(const uint8_t *sp, ptrdiff_t ss, const uint8_t *best_addr,
                     const search_site *s, ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 4 && eff_h <= 64 && (eff_h & 3) == 0);
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint8_t *r0 = best_addr + o0;
  const uint8_t *r2 = best_addr + o2;
  if (o3 - o0 == rs && o1 - o2 == rs) {
    uint8x16_t sv_prev = vld1q_u8(sp);
    uint16x8_t sum0 = vpaddlq_u8(vabdq_u8(sv_prev, vld1q_u8(r0)));
    uint16x8_t sum2 = vpaddlq_u8(vabdq_u8(sv_prev, vld1q_u8(r2)));
    sp += ss;
    r0 += rs;
    r2 += rs;
    uint8x16_t sv = vld1q_u8(sp);
    uint8x16_t rv0 = vld1q_u8(r0);
    uint8x16_t rv2 = vld1q_u8(r2);
    sum0 = vpadalq_u8(sum0, vabdq_u8(sv, rv0));
    uint16x8_t sum3 = vpaddlq_u8(vabdq_u8(sv_prev, rv0));
    sum2 = vpadalq_u8(sum2, vabdq_u8(sv, rv2));
    uint16x8_t sum1 = vpaddlq_u8(vabdq_u8(sv_prev, rv2));
    sv_prev = sv;
    for (int row = 2; row < eff_h; ++row) {
      sp += ss;
      r0 += rs;
      r2 += rs;
      sv = vld1q_u8(sp);
      rv0 = vld1q_u8(r0);
      rv2 = vld1q_u8(r2);
      sum0 = vpadalq_u8(sum0, vabdq_u8(sv, rv0));
      sum3 = vpadalq_u8(sum3, vabdq_u8(sv_prev, rv0));
      sum2 = vpadalq_u8(sum2, vabdq_u8(sv, rv2));
      sum1 = vpadalq_u8(sum1, vabdq_u8(sv_prev, rv2));
      sv_prev = sv;
    }
    sum3 = vpadalq_u8(sum3, vabdq_u8(sv_prev, vld1q_u8(r0 + rs)));
    sum1 = vpadalq_u8(sum1, vabdq_u8(sv_prev, vld1q_u8(r2 + rs)));
    const uint16x8_t sums[4] = { sum0, sum1, sum2, sum3 };
    return reduce_4d_u16x8_to_u32x4(sums);
  }
  const uint8_t *r1 = best_addr + o1;
  const uint8_t *r3 = best_addr + o3;
  uint8x16_t sv = vld1q_u8(sp);
  uint16x8_t sum[4] = {
    vpaddlq_u8(vabdq_u8(sv, vld1q_u8(r0))),
    vpaddlq_u8(vabdq_u8(sv, vld1q_u8(r1))),
    vpaddlq_u8(vabdq_u8(sv, vld1q_u8(r2))),
    vpaddlq_u8(vabdq_u8(sv, vld1q_u8(r3))),
  };
  int rem = eff_h - 1;
  do {
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    sv = vld1q_u8(sp);
    sum[0] = vpadalq_u8(sum[0], vabdq_u8(sv, vld1q_u8(r0)));
    sum[1] = vpadalq_u8(sum[1], vabdq_u8(sv, vld1q_u8(r1)));
    sum[2] = vpadalq_u8(sum[2], vabdq_u8(sv, vld1q_u8(r2)));
    sum[3] = vpadalq_u8(sum[3], vabdq_u8(sv, vld1q_u8(r3)));
  } while (--rem != 0);
  return reduce_4d_u16x8_to_u32x4(sum);
}

// Keep wide 32/64/128-wide SAD helpers out-of-line so
// diamond_search_*_wide_neon avoids register spills and instruction-cache bloat
// from inlining all widths.
static AOM_NOINLINE uint32x4_t sad_lbd_32xN_4d_neon(const uint8_t *sp,
                                                    ptrdiff_t ss,
                                                    const uint8_t *best_addr,
                                                    const search_site *s,
                                                    ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 8 && eff_h <= 64 && (eff_h & 7) == 0);
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint8_t *r0 = best_addr + o0;
  const uint8_t *r2 = best_addr + o2;
#if AOM_ARCH_AARCH64
  if (o3 - o0 == rs && o1 - o2 == rs) {
    uint8x16_t svp0 = vld1q_u8(sp);
    uint8x16_t svp1 = vld1q_u8(sp + 16);
    uint16x8_t sum_lo[4];
    uint16x8_t sum_hi[4];
    sum_lo[0] = vpaddlq_u8(vabdq_u8(svp0, vld1q_u8(r0)));
    sum_hi[0] = vpaddlq_u8(vabdq_u8(svp1, vld1q_u8(r0 + 16)));
    sum_lo[2] = vpaddlq_u8(vabdq_u8(svp0, vld1q_u8(r2)));
    sum_hi[2] = vpaddlq_u8(vabdq_u8(svp1, vld1q_u8(r2 + 16)));

    sp += ss;
    r0 += rs;
    r2 += rs;
    uint8x16_t sv0 = vld1q_u8(sp);
    uint8x16_t sv1 = vld1q_u8(sp + 16);
    uint8x16_t rv0_0 = vld1q_u8(r0);
    uint8x16_t rv0_1 = vld1q_u8(r0 + 16);
    uint8x16_t rv2_0 = vld1q_u8(r2);
    uint8x16_t rv2_1 = vld1q_u8(r2 + 16);
    sum_lo[0] = vpadalq_u8(sum_lo[0], vabdq_u8(sv0, rv0_0));
    sum_hi[0] = vpadalq_u8(sum_hi[0], vabdq_u8(sv1, rv0_1));
    sum_lo[3] = vpaddlq_u8(vabdq_u8(svp0, rv0_0));
    sum_hi[3] = vpaddlq_u8(vabdq_u8(svp1, rv0_1));
    sum_lo[2] = vpadalq_u8(sum_lo[2], vabdq_u8(sv0, rv2_0));
    sum_hi[2] = vpadalq_u8(sum_hi[2], vabdq_u8(sv1, rv2_1));
    sum_lo[1] = vpaddlq_u8(vabdq_u8(svp0, rv2_0));
    sum_hi[1] = vpaddlq_u8(vabdq_u8(svp1, rv2_1));
    svp0 = sv0;
    svp1 = sv1;

    int rem = eff_h - 2;
    do {
      sp += ss;
      r0 += rs;
      r2 += rs;
      sv0 = vld1q_u8(sp);
      sv1 = vld1q_u8(sp + 16);
      rv0_0 = vld1q_u8(r0);
      rv0_1 = vld1q_u8(r0 + 16);
      rv2_0 = vld1q_u8(r2);
      rv2_1 = vld1q_u8(r2 + 16);
      sum_lo[0] = vpadalq_u8(sum_lo[0], vabdq_u8(sv0, rv0_0));
      sum_hi[0] = vpadalq_u8(sum_hi[0], vabdq_u8(sv1, rv0_1));
      sum_lo[3] = vpadalq_u8(sum_lo[3], vabdq_u8(svp0, rv0_0));
      sum_hi[3] = vpadalq_u8(sum_hi[3], vabdq_u8(svp1, rv0_1));
      sum_lo[2] = vpadalq_u8(sum_lo[2], vabdq_u8(sv0, rv2_0));
      sum_hi[2] = vpadalq_u8(sum_hi[2], vabdq_u8(sv1, rv2_1));
      sum_lo[1] = vpadalq_u8(sum_lo[1], vabdq_u8(svp0, rv2_0));
      sum_hi[1] = vpadalq_u8(sum_hi[1], vabdq_u8(svp1, rv2_1));
      svp0 = sv0;
      svp1 = sv1;
    } while (--rem != 0);

    r0 += rs;
    r2 += rs;
    sum_lo[3] = vpadalq_u8(sum_lo[3], vabdq_u8(svp0, vld1q_u8(r0)));
    sum_hi[3] = vpadalq_u8(sum_hi[3], vabdq_u8(svp1, vld1q_u8(r0 + 16)));
    sum_lo[1] = vpadalq_u8(sum_lo[1], vabdq_u8(svp0, vld1q_u8(r2)));
    sum_hi[1] = vpadalq_u8(sum_hi[1], vabdq_u8(svp1, vld1q_u8(r2 + 16)));
    return horizontal_long_add_4d_u16x8(sum_lo, sum_hi);
  }
#endif  // AOM_ARCH_AARCH64
  const uint8_t *r1 = best_addr + o1;
  const uint8_t *r3 = best_addr + o3;
  uint8x16_t sv0 = vld1q_u8(sp);
  uint8x16_t sv1 = vld1q_u8(sp + 16);
  uint16x8_t sum_lo[4] = {
    vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r0))),
    vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r1))),
    vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r2))),
    vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r3))),
  };
  uint16x8_t sum_hi[4] = {
    vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r0 + 16))),
    vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r1 + 16))),
    vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r2 + 16))),
    vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r3 + 16))),
  };
  int rem = eff_h - 1;
  do {
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    sv0 = vld1q_u8(sp);
    sv1 = vld1q_u8(sp + 16);
    sum_lo[0] = vpadalq_u8(sum_lo[0], vabdq_u8(sv0, vld1q_u8(r0)));
    sum_lo[1] = vpadalq_u8(sum_lo[1], vabdq_u8(sv0, vld1q_u8(r1)));
    sum_lo[2] = vpadalq_u8(sum_lo[2], vabdq_u8(sv0, vld1q_u8(r2)));
    sum_lo[3] = vpadalq_u8(sum_lo[3], vabdq_u8(sv0, vld1q_u8(r3)));
    sum_hi[0] = vpadalq_u8(sum_hi[0], vabdq_u8(sv1, vld1q_u8(r0 + 16)));
    sum_hi[1] = vpadalq_u8(sum_hi[1], vabdq_u8(sv1, vld1q_u8(r1 + 16)));
    sum_hi[2] = vpadalq_u8(sum_hi[2], vabdq_u8(sv1, vld1q_u8(r2 + 16)));
    sum_hi[3] = vpadalq_u8(sum_hi[3], vabdq_u8(sv1, vld1q_u8(r3 + 16)));
  } while (--rem != 0);
  return horizontal_long_add_4d_u16x8(sum_lo, sum_hi);
}

#define SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, off, s0, s1, s2, s3) \
  do {                                                               \
    const uint8x16_t sv_ = vld1q_u8((sp) + (off));                   \
    (s0) = vpadalq_u8((s0), vabdq_u8(sv_, vld1q_u8((r0) + (off))));  \
    (s1) = vpadalq_u8((s1), vabdq_u8(sv_, vld1q_u8((r1) + (off))));  \
    (s2) = vpadalq_u8((s2), vabdq_u8(sv_, vld1q_u8((r2) + (off))));  \
    (s3) = vpadalq_u8((s3), vabdq_u8(sv_, vld1q_u8((r3) + (off))));  \
  } while (0)

static AOM_NOINLINE uint32x4_t sad_lbd_64xN_4d_neon(const uint8_t *sp,
                                                    ptrdiff_t ss,
                                                    const uint8_t *best_addr,
                                                    const search_site *s,
                                                    ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 8 && (eff_h & (eff_h - 1)) == 0);
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint8_t *r0 = best_addr + o0;
  const uint8_t *r2 = best_addr + o2;
  // Two 16-bit accumulators per candidate hold up to 64 rows (64*2*510 =
  // 65280).
#if AOM_ARCH_AARCH64
  // Needs 12+ live Q registers (svp0..3 + sum_lo/hi[4]); guard for AArch64 so
  // 32-bit ARMv7 stays in the strip loop below without spilling.
  if (eff_h <= 64 && o3 - o0 == rs && o1 - o2 == rs) {
    uint8x16_t svp0 = vld1q_u8(sp);
    uint8x16_t svp1 = vld1q_u8(sp + 16);
    uint8x16_t svp2 = vld1q_u8(sp + 32);
    uint8x16_t svp3 = vld1q_u8(sp + 48);
    uint16x8_t sum_lo[4];
    uint16x8_t sum_hi[4];
    sum_lo[0] = vpaddlq_u8(vabdq_u8(svp0, vld1q_u8(r0)));
    sum_hi[0] = vpaddlq_u8(vabdq_u8(svp1, vld1q_u8(r0 + 16)));
    sum_lo[0] = vpadalq_u8(sum_lo[0], vabdq_u8(svp2, vld1q_u8(r0 + 32)));
    sum_hi[0] = vpadalq_u8(sum_hi[0], vabdq_u8(svp3, vld1q_u8(r0 + 48)));
    sum_lo[2] = vpaddlq_u8(vabdq_u8(svp0, vld1q_u8(r2)));
    sum_hi[2] = vpaddlq_u8(vabdq_u8(svp1, vld1q_u8(r2 + 16)));
    sum_lo[2] = vpadalq_u8(sum_lo[2], vabdq_u8(svp2, vld1q_u8(r2 + 32)));
    sum_hi[2] = vpadalq_u8(sum_hi[2], vabdq_u8(svp3, vld1q_u8(r2 + 48)));
    sp += ss;
    r0 += rs;
    r2 += rs;
    {
      const uint8x16_t sv0 = vld1q_u8(sp);
      const uint8x16_t rv0_0 = vld1q_u8(r0);
      const uint8x16_t rv2_0 = vld1q_u8(r2);
      sum_lo[0] = vpadalq_u8(sum_lo[0], vabdq_u8(sv0, rv0_0));
      sum_lo[3] = vpaddlq_u8(vabdq_u8(svp0, rv0_0));
      sum_lo[2] = vpadalq_u8(sum_lo[2], vabdq_u8(sv0, rv2_0));
      sum_lo[1] = vpaddlq_u8(vabdq_u8(svp0, rv2_0));
      svp0 = sv0;

      const uint8x16_t sv1 = vld1q_u8(sp + 16);
      const uint8x16_t rv0_1 = vld1q_u8(r0 + 16);
      const uint8x16_t rv2_1 = vld1q_u8(r2 + 16);
      sum_hi[0] = vpadalq_u8(sum_hi[0], vabdq_u8(sv1, rv0_1));
      sum_hi[3] = vpaddlq_u8(vabdq_u8(svp1, rv0_1));
      sum_hi[2] = vpadalq_u8(sum_hi[2], vabdq_u8(sv1, rv2_1));
      sum_hi[1] = vpaddlq_u8(vabdq_u8(svp1, rv2_1));
      svp1 = sv1;

      const uint8x16_t sv2 = vld1q_u8(sp + 32);
      const uint8x16_t rv0_2 = vld1q_u8(r0 + 32);
      const uint8x16_t rv2_2 = vld1q_u8(r2 + 32);
      sum_lo[0] = vpadalq_u8(sum_lo[0], vabdq_u8(sv2, rv0_2));
      sum_lo[3] = vpadalq_u8(sum_lo[3], vabdq_u8(svp2, rv0_2));
      sum_lo[2] = vpadalq_u8(sum_lo[2], vabdq_u8(sv2, rv2_2));
      sum_lo[1] = vpadalq_u8(sum_lo[1], vabdq_u8(svp2, rv2_2));
      svp2 = sv2;

      const uint8x16_t sv3 = vld1q_u8(sp + 48);
      const uint8x16_t rv0_3 = vld1q_u8(r0 + 48);
      const uint8x16_t rv2_3 = vld1q_u8(r2 + 48);
      sum_hi[0] = vpadalq_u8(sum_hi[0], vabdq_u8(sv3, rv0_3));
      sum_hi[3] = vpadalq_u8(sum_hi[3], vabdq_u8(svp3, rv0_3));
      sum_hi[2] = vpadalq_u8(sum_hi[2], vabdq_u8(sv3, rv2_3));
      sum_hi[1] = vpadalq_u8(sum_hi[1], vabdq_u8(svp3, rv2_3));
      svp3 = sv3;
    }
    int rem = eff_h - 2;
    do {
      sp += ss;
      r0 += rs;
      r2 += rs;
      const uint8x16_t sv0 = vld1q_u8(sp);
      const uint8x16_t rv0_0 = vld1q_u8(r0);
      const uint8x16_t rv2_0 = vld1q_u8(r2);
      sum_lo[0] = vpadalq_u8(sum_lo[0], vabdq_u8(sv0, rv0_0));
      sum_lo[3] = vpadalq_u8(sum_lo[3], vabdq_u8(svp0, rv0_0));
      sum_lo[2] = vpadalq_u8(sum_lo[2], vabdq_u8(sv0, rv2_0));
      sum_lo[1] = vpadalq_u8(sum_lo[1], vabdq_u8(svp0, rv2_0));
      svp0 = sv0;

      const uint8x16_t sv1 = vld1q_u8(sp + 16);
      const uint8x16_t rv0_1 = vld1q_u8(r0 + 16);
      const uint8x16_t rv2_1 = vld1q_u8(r2 + 16);
      sum_hi[0] = vpadalq_u8(sum_hi[0], vabdq_u8(sv1, rv0_1));
      sum_hi[3] = vpadalq_u8(sum_hi[3], vabdq_u8(svp1, rv0_1));
      sum_hi[2] = vpadalq_u8(sum_hi[2], vabdq_u8(sv1, rv2_1));
      sum_hi[1] = vpadalq_u8(sum_hi[1], vabdq_u8(svp1, rv2_1));
      svp1 = sv1;

      const uint8x16_t sv2 = vld1q_u8(sp + 32);
      const uint8x16_t rv0_2 = vld1q_u8(r0 + 32);
      const uint8x16_t rv2_2 = vld1q_u8(r2 + 32);
      sum_lo[0] = vpadalq_u8(sum_lo[0], vabdq_u8(sv2, rv0_2));
      sum_lo[3] = vpadalq_u8(sum_lo[3], vabdq_u8(svp2, rv0_2));
      sum_lo[2] = vpadalq_u8(sum_lo[2], vabdq_u8(sv2, rv2_2));
      sum_lo[1] = vpadalq_u8(sum_lo[1], vabdq_u8(svp2, rv2_2));
      svp2 = sv2;

      const uint8x16_t sv3 = vld1q_u8(sp + 48);
      const uint8x16_t rv0_3 = vld1q_u8(r0 + 48);
      const uint8x16_t rv2_3 = vld1q_u8(r2 + 48);
      sum_hi[0] = vpadalq_u8(sum_hi[0], vabdq_u8(sv3, rv0_3));
      sum_hi[3] = vpadalq_u8(sum_hi[3], vabdq_u8(svp3, rv0_3));
      sum_hi[2] = vpadalq_u8(sum_hi[2], vabdq_u8(sv3, rv2_3));
      sum_hi[1] = vpadalq_u8(sum_hi[1], vabdq_u8(svp3, rv2_3));
      svp3 = sv3;
    } while (--rem != 0);
    r0 += rs;
    r2 += rs;
    sum_lo[3] = vpadalq_u8(sum_lo[3], vabdq_u8(svp0, vld1q_u8(r0)));
    sum_hi[3] = vpadalq_u8(sum_hi[3], vabdq_u8(svp1, vld1q_u8(r0 + 16)));
    sum_lo[3] = vpadalq_u8(sum_lo[3], vabdq_u8(svp2, vld1q_u8(r0 + 32)));
    sum_hi[3] = vpadalq_u8(sum_hi[3], vabdq_u8(svp3, vld1q_u8(r0 + 48)));
    sum_lo[1] = vpadalq_u8(sum_lo[1], vabdq_u8(svp0, vld1q_u8(r2)));
    sum_hi[1] = vpadalq_u8(sum_hi[1], vabdq_u8(svp1, vld1q_u8(r2 + 16)));
    sum_lo[1] = vpadalq_u8(sum_lo[1], vabdq_u8(svp2, vld1q_u8(r2 + 32)));
    sum_hi[1] = vpadalq_u8(sum_hi[1], vabdq_u8(svp3, vld1q_u8(r2 + 48)));
    return horizontal_long_add_4d_u16x8(sum_lo, sum_hi);
  }
#endif  // AOM_ARCH_AARCH64
  const uint8_t *r1 = best_addr + o1;
  const uint8_t *r3 = best_addr + o3;
  uint32x4_t sum_u32[4] = { vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0),
                            vdupq_n_u32(0) };
  for (;;) {
    int strip_h = eff_h < 64 ? eff_h : 64;
    const uint8x16_t sv0 = vld1q_u8(sp);
    uint16x8_t sum_lo0 = vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r0)));
    uint16x8_t sum_lo1 = vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r1)));
    uint16x8_t sum_lo2 = vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r2)));
    uint16x8_t sum_lo3 = vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r3)));
    const uint8x16_t sv1 = vld1q_u8(sp + 16);
    uint16x8_t sum_hi0 = vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r0 + 16)));
    uint16x8_t sum_hi1 = vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r1 + 16)));
    uint16x8_t sum_hi2 = vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r2 + 16)));
    uint16x8_t sum_hi3 = vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r3 + 16)));
    SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 32, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
    SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 48, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    eff_h -= strip_h;
    int rem = strip_h - 1;
    do {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 0, sum_lo0, sum_lo1, sum_lo2,
                          sum_lo3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 16, sum_hi0, sum_hi1, sum_hi2,
                          sum_hi3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 32, sum_lo0, sum_lo1, sum_lo2,
                          sum_lo3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 48, sum_hi0, sum_hi1, sum_hi2,
                          sum_hi3);
    } while (--rem != 0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_lo0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_hi0);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_lo1);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_hi1);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_lo2);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_hi2);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_lo3);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_hi3);
    if (eff_h == 0) break;
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
  }
  return horizontal_add_4d_u32x4(sum_u32);
}

static AOM_NOINLINE uint32x4_t sad_lbd_128xN_4d_neon(const uint8_t *sp,
                                                     ptrdiff_t ss,
                                                     const uint8_t *best_addr,
                                                     const search_site *s,
                                                     ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 32 && (eff_h & 31) == 0);
  const uint8_t *r0 = best_addr + s[0].offset;
  const uint8_t *r1 = best_addr + s[1].offset;
  const uint8_t *r2 = best_addr + s[2].offset;
  const uint8_t *r3 = best_addr + s[3].offset;
  // Two 16-bit accumulators per candidate hold 32 rows (32 * 4 * 510 = 65280).
  uint32x4_t sum_u32[4] = { vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0),
                            vdupq_n_u32(0) };
  for (;;) {
    const uint8x16_t sv0 = vld1q_u8(sp);
    uint16x8_t sum_lo0 = vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r0)));
    uint16x8_t sum_lo1 = vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r1)));
    uint16x8_t sum_lo2 = vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r2)));
    uint16x8_t sum_lo3 = vpaddlq_u8(vabdq_u8(sv0, vld1q_u8(r3)));
    const uint8x16_t sv1 = vld1q_u8(sp + 16);
    uint16x8_t sum_hi0 = vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r0 + 16)));
    uint16x8_t sum_hi1 = vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r1 + 16)));
    uint16x8_t sum_hi2 = vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r2 + 16)));
    uint16x8_t sum_hi3 = vpaddlq_u8(vabdq_u8(sv1, vld1q_u8(r3 + 16)));
    SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 32, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
    SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 48, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 64, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
    SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 80, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 96, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
    SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 112, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    int strip_h = 31;
    do {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 0, sum_lo0, sum_lo1, sum_lo2,
                          sum_lo3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 16, sum_hi0, sum_hi1, sum_hi2,
                          sum_hi3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 32, sum_lo0, sum_lo1, sum_lo2,
                          sum_lo3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 48, sum_hi0, sum_hi1, sum_hi2,
                          sum_hi3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 64, sum_lo0, sum_lo1, sum_lo2,
                          sum_lo3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 80, sum_hi0, sum_hi1, sum_hi2,
                          sum_hi3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 96, sum_lo0, sum_lo1, sum_lo2,
                          sum_lo3);
      SAD_LBD_16B_STEP_4D(sp, r0, r1, r2, r3, 112, sum_hi0, sum_hi1, sum_hi2,
                          sum_hi3);
    } while (--strip_h != 0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_lo0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_hi0);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_lo1);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_hi1);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_lo2);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_hi2);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_lo3);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_hi3);
    if ((eff_h -= 32) == 0) break;
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
  }
  return horizontal_add_4d_u32x4(sum_u32);
}

static AOM_NOINLINE int diamond_search_lbd_wide_neon(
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
  unsigned int sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u;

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
      for (; s < s_end; s += 4) {
        uint32x4_t v_raw_sads;
        switch (w) {
          case 32:
            v_raw_sads =
                sad_lbd_32xN_4d_neon(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          case 64:
            v_raw_sads =
                sad_lbd_64xN_4d_neon(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          case 128:
            v_raw_sads =
                sad_lbd_128xN_4d_neon(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          default:
            assert(w == 16);
            v_raw_sads =
                sad_lbd_16xN_4d_neon(src_buf, ss, best_addr, s, rs, eff_h);
            break;
        }
        const uint32x4_t v_sads =
            is_skip ? vshlq_n_u32(v_raw_sads, 1) : v_raw_sads;
        UPDATE_BEST_4D_FAST_NEON(v_sads, s);
      }
    } else {
      for (; s < s_end; ++s) {
        const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,
                                     cur_best_mv.col + s->mv.col };
        if (av1_is_fullmv_in_range(mv_limits, this_mv)) {
          const uint8_t *const check_here = best_addr + s->offset;
          unsigned int thissad =
              ms_params->sdf(src_buf, src->stride, check_here, ref->stride);
          if (thissad < sad_th) {
            const int cand_diff_row = diff_row + s->mv.row;
            const int cand_diff_col = diff_col + s->mv.col;
            thissad +=
                av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,
                                       mv_cost_params, is_entropy, l1_lambda);
            if (thissad < bestsad) {
              bestsad = thissad;
              sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u;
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

// =============================================================================
// HighBD NEON SAD helpers (8/10/12-bit exact bit-shift semantics)
// =============================================================================

#if CONFIG_AV1_HIGHBITDEPTH

static AOM_FORCE_INLINE unsigned int apply_hbd_shift_1d(unsigned int sad,
                                                        int hbd_rshift) {
  return hbd_rshift < 0 ? (sad << 1) : (sad >> hbd_rshift);
}

static AOM_FORCE_INLINE uint32x4_t apply_hbd_shift_4d(uint32x4_t v_raw,
                                                      int hbd_rshift) {
  return vshlq_u32(v_raw, vdupq_n_s32(-hbd_rshift));
}

#define DEFINE_DIAMOND_HBD_PRELOAD_KERNEL(NAME, PRELOAD_CODE, SAD4D_CODE,      \
                                          SAD1D_EXPR)                          \
  static AOM_NOINLINE int NAME(FULLPEL_MV start_mv, unsigned int start_mv_sad, \
                               const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,  \
                               int tot_steps, int *num00, FULLPEL_MV *best_mv, \
                               FULLPEL_MV *second_best_mv) {                   \
    const int is_skip = (ms_params->sdx4df != ms_params->vfp->sdx4df) ? 1 : 0; \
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
    const unsigned int min_mvcost = av1_min_global_mvsad_cost(mv_cost_params); \
    const search_site_config *const cfg = ms_params->search_sites;             \
    const FullMvLimits *const mv_limits = &ms_params->mv_limits;               \
                                                                               \
    bool is_off_center = false;                                                \
    int num_center_steps = 0;                                                  \
    FULLPEL_MV cur_best_mv = start_mv;                                         \
    FULLPEL_MV tmp_second_best_mv =                                            \
        second_best_mv ? *second_best_mv : cur_best_mv;                        \
    const uint16_t *best_addr =                                                \
        CONVERT_TO_SHORTPTR(get_buf_from_fullmv(ref, &start_mv));              \
    unsigned int bestsad = start_mv_sad;                                       \
    unsigned int sad_th =                                                      \
        (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u;                  \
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
        for (; s < s_end; s += 4) {                                            \
          uint32x4_t v_raw_sads;                                               \
          SAD4D_CODE                                                           \
          const uint32x4_t v_sads =                                            \
              apply_hbd_shift_4d(v_raw_sads, hbd_rshift);                      \
          UPDATE_BEST_4D_FAST_NEON(v_sads, s);                                 \
        }                                                                      \
      } else {                                                                 \
        for (; s < s_end; ++s) {                                               \
          const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,            \
                                       cur_best_mv.col + s->mv.col };          \
          if (av1_is_fullmv_in_range(mv_limits, this_mv)) {                    \
            const uint16_t *const check_here = best_addr + s->offset;          \
            unsigned int thissad =                                             \
                apply_hbd_shift_1d((SAD1D_EXPR), hbd_rshift);                  \
            if (thissad < sad_th) {                                            \
              const int cand_diff_row = diff_row + s->mv.row;                  \
              const int cand_diff_col = diff_col + s->mv.col;                  \
              thissad += av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,  \
                                                mv_cost_params, is_entropy,    \
                                                l1_lambda);                    \
              if (thissad < bestsad) {                                         \
                bestsad = thissad;                                             \
                sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u; \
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
        is_off_center = true;                                                  \
      }                                                                        \
                                                                               \
      if (!is_off_center) num_center_steps++;                                  \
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

static AOM_FORCE_INLINE uint16x8_t load_u16_4x2_neon(const uint16_t *p,
                                                     ptrdiff_t stride) {
  return vcombine_u16(vld1_u16(p), vld1_u16(p + stride));
}

static AOM_FORCE_INLINE uint32x4_t
sad_hbd_4x4_preloaded_4d_neon(const uint16_t *best_addr, const search_site *s,
                              ptrdiff_t rs, uint16x8_t s01, uint16x8_t s23) {
  const ptrdiff_t rs2 = 2 * rs;
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  uint16x8_t sum[4] = {
    vabdq_u16(s01, load_u16_4x2_neon(r0, rs)),
    vabdq_u16(s01, load_u16_4x2_neon(r1, rs)),
    vabdq_u16(s01, load_u16_4x2_neon(r2, rs)),
    vabdq_u16(s01, load_u16_4x2_neon(r3, rs)),
  };
  sum[0] = vabaq_u16(sum[0], s23, load_u16_4x2_neon(r0 + rs2, rs));
  sum[1] = vabaq_u16(sum[1], s23, load_u16_4x2_neon(r1 + rs2, rs));
  sum[2] = vabaq_u16(sum[2], s23, load_u16_4x2_neon(r2 + rs2, rs));
  sum[3] = vabaq_u16(sum[3], s23, load_u16_4x2_neon(r3 + rs2, rs));
  return horizontal_add_4d_u16x8(sum);
}

static AOM_FORCE_INLINE unsigned int sad_hbd_4x4_preloaded_1d_neon(
    const uint16_t *rp, ptrdiff_t rs, uint16x8_t s01, uint16x8_t s23) {
  uint16x8_t sum = vabdq_u16(s01, load_u16_4x2_neon(rp, rs));
  sum = vabaq_u16(sum, s23, load_u16_4x2_neon(rp + 2 * rs, rs));
  return horizontal_add_u16x8(sum);
}

DEFINE_DIAMOND_HBD_PRELOAD_KERNEL(
    diamond_search_hbd_4x4_neon,
    const uint16x8_t s01 = load_u16_4x2_neon(src_buf, ss);
    const uint16x8_t s23 = load_u16_4x2_neon(src_buf + 2 * ss, ss);
    , v_raw_sads = sad_hbd_4x4_preloaded_4d_neon(best_addr, s, rs, s01, s23);
    , sad_hbd_4x4_preloaded_1d_neon(check_here, rs, s01, s23))

static AOM_FORCE_INLINE uint32x4_t
sad_hbd_8x8_preloaded_4d_neon(const uint16_t *best_addr, const search_site *s,
                              ptrdiff_t rs, const uint16x8_t sv[8]) {
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  // Max lane sum = 8 * 4095 = 32760 <= UINT16_MAX.
  uint16x8_t sum[4] = {
    vabdq_u16(sv[0], vld1q_u16(r0)),
    vabdq_u16(sv[0], vld1q_u16(r1)),
    vabdq_u16(sv[0], vld1q_u16(r2)),
    vabdq_u16(sv[0], vld1q_u16(r3)),
  };
  for (int row = 1; row < 8; ++row) {
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    sum[0] = vabaq_u16(sum[0], sv[row], vld1q_u16(r0));
    sum[1] = vabaq_u16(sum[1], sv[row], vld1q_u16(r1));
    sum[2] = vabaq_u16(sum[2], sv[row], vld1q_u16(r2));
    sum[3] = vabaq_u16(sum[3], sv[row], vld1q_u16(r3));
  }
  return reduce_4d_u16x8_to_u32x4(sum);
}

static AOM_FORCE_INLINE unsigned int sad_hbd_8x8_preloaded_1d_neon(
    const uint16_t *rp, ptrdiff_t rs, const uint16x8_t sv[8]) {
  uint16x8_t sum = vabdq_u16(sv[0], vld1q_u16(rp));
  for (int row = 1; row < 8; ++row) {
    rp += rs;
    sum = vabaq_u16(sum, sv[row], vld1q_u16(rp));
  }
  return horizontal_add_u16x8(sum);
}

DEFINE_DIAMOND_HBD_PRELOAD_KERNEL(
    diamond_search_hbd_8x8_neon, uint16x8_t sv[8];
    for (int row = 0; row < 8;
         ++row) { sv[row] = vld1q_u16(src_buf + row * ss); },
    v_raw_sads = sad_hbd_8x8_preloaded_4d_neon(best_addr, s, rs, sv);
    , sad_hbd_8x8_preloaded_1d_neon(check_here, rs, sv))

// Preloading 16 128-bit HBD source vectors (sv0[8] + sv1[8]) exceeds ARMv7's
// 16 Q registers; ARMv7 routes 16x8 HBD through diamond_search_hbd_wide_neon.
#if AOM_ARCH_AARCH64
static AOM_FORCE_INLINE uint32x4_t sad_hbd_16x8_preloaded_4d_neon(
    const uint16_t *best_addr, const search_site *s, ptrdiff_t rs,
    const uint16x8_t sv0[8], const uint16x8_t sv1[8]) {
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint16_t *r0 = best_addr + o0;
  const uint16_t *r2 = best_addr + o2;
  // Max lane sum = 8 rows * 2 chunks * 4095 = 65520 <= UINT16_MAX.
  if (o3 - o0 == rs && o1 - o2 == rs) {
    uint16x8_t rv0_0 = vld1q_u16(r0);
    uint16x8_t rv0_1 = vld1q_u16(r0 + 8);
    uint16x8_t rv2_0 = vld1q_u16(r2);
    uint16x8_t rv2_1 = vld1q_u16(r2 + 8);
    uint16x8_t sum0 = vabaq_u16(vabdq_u16(sv0[0], rv0_0), sv1[0], rv0_1);
    uint16x8_t sum2 = vabaq_u16(vabdq_u16(sv0[0], rv2_0), sv1[0], rv2_1);

    r0 += rs;
    r2 += rs;
    rv0_0 = vld1q_u16(r0);
    rv0_1 = vld1q_u16(r0 + 8);
    rv2_0 = vld1q_u16(r2);
    rv2_1 = vld1q_u16(r2 + 8);
    sum0 = vabaq_u16(sum0, sv0[1], rv0_0);
    sum0 = vabaq_u16(sum0, sv1[1], rv0_1);
    uint16x8_t sum3 = vabaq_u16(vabdq_u16(sv0[0], rv0_0), sv1[0], rv0_1);
    sum2 = vabaq_u16(sum2, sv0[1], rv2_0);
    sum2 = vabaq_u16(sum2, sv1[1], rv2_1);
    uint16x8_t sum1 = vabaq_u16(vabdq_u16(sv0[0], rv2_0), sv1[0], rv2_1);

    for (int row = 2; row < 8; ++row) {
      r0 += rs;
      r2 += rs;
      rv0_0 = vld1q_u16(r0);
      rv0_1 = vld1q_u16(r0 + 8);
      rv2_0 = vld1q_u16(r2);
      rv2_1 = vld1q_u16(r2 + 8);
      sum0 = vabaq_u16(sum0, sv0[row], rv0_0);
      sum0 = vabaq_u16(sum0, sv1[row], rv0_1);
      sum3 = vabaq_u16(sum3, sv0[row - 1], rv0_0);
      sum3 = vabaq_u16(sum3, sv1[row - 1], rv0_1);
      sum2 = vabaq_u16(sum2, sv0[row], rv2_0);
      sum2 = vabaq_u16(sum2, sv1[row], rv2_1);
      sum1 = vabaq_u16(sum1, sv0[row - 1], rv2_0);
      sum1 = vabaq_u16(sum1, sv1[row - 1], rv2_1);
    }
    r0 += rs;
    r2 += rs;
    sum3 = vabaq_u16(sum3, sv0[7], vld1q_u16(r0));
    sum3 = vabaq_u16(sum3, sv1[7], vld1q_u16(r0 + 8));
    sum1 = vabaq_u16(sum1, sv0[7], vld1q_u16(r2));
    sum1 = vabaq_u16(sum1, sv1[7], vld1q_u16(r2 + 8));
    const uint16x8_t sums[4] = { sum0, sum1, sum2, sum3 };
    return reduce_4d_u16x8_to_u32x4(sums);
  }
  const uint16_t *r1 = best_addr + o1;
  const uint16_t *r3 = best_addr + o3;
  uint16x8_t sum[4] = {
    vabaq_u16(vabdq_u16(sv0[0], vld1q_u16(r0)), sv1[0], vld1q_u16(r0 + 8)),
    vabaq_u16(vabdq_u16(sv0[0], vld1q_u16(r1)), sv1[0], vld1q_u16(r1 + 8)),
    vabaq_u16(vabdq_u16(sv0[0], vld1q_u16(r2)), sv1[0], vld1q_u16(r2 + 8)),
    vabaq_u16(vabdq_u16(sv0[0], vld1q_u16(r3)), sv1[0], vld1q_u16(r3 + 8)),
  };
  for (int row = 1; row < 8; ++row) {
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    sum[0] = vabaq_u16(sum[0], sv0[row], vld1q_u16(r0));
    sum[0] = vabaq_u16(sum[0], sv1[row], vld1q_u16(r0 + 8));
    sum[1] = vabaq_u16(sum[1], sv0[row], vld1q_u16(r1));
    sum[1] = vabaq_u16(sum[1], sv1[row], vld1q_u16(r1 + 8));
    sum[2] = vabaq_u16(sum[2], sv0[row], vld1q_u16(r2));
    sum[2] = vabaq_u16(sum[2], sv1[row], vld1q_u16(r2 + 8));
    sum[3] = vabaq_u16(sum[3], sv0[row], vld1q_u16(r3));
    sum[3] = vabaq_u16(sum[3], sv1[row], vld1q_u16(r3 + 8));
  }
  return reduce_4d_u16x8_to_u32x4(sum);
}

static AOM_FORCE_INLINE unsigned int sad_hbd_16x8_preloaded_1d_neon(
    const uint16_t *rp, ptrdiff_t rs, const uint16x8_t sv0[8],
    const uint16x8_t sv1[8]) {
  uint16x8_t sum =
      vabaq_u16(vabdq_u16(sv0[0], vld1q_u16(rp)), sv1[0], vld1q_u16(rp + 8));
  for (int row = 1; row < 8; ++row) {
    rp += rs;
    sum = vabaq_u16(sum, sv0[row], vld1q_u16(rp));
    sum = vabaq_u16(sum, sv1[row], vld1q_u16(rp + 8));
  }
  return horizontal_add_u16x8(sum);
}

DEFINE_DIAMOND_HBD_PRELOAD_KERNEL(
    diamond_search_hbd_16x8_neon, uint16x8_t sv0[8]; uint16x8_t sv1[8];
    for (int row = 0; row < 8; ++row) {
      sv0[row] = vld1q_u16(src_buf + row * ss);
      sv1[row] = vld1q_u16(src_buf + row * ss + 8);
    },
    v_raw_sads = sad_hbd_16x8_preloaded_4d_neon(best_addr, s, rs, sv0, sv1);
    , sad_hbd_16x8_preloaded_1d_neon(check_here, rs, sv0, sv1))
#endif  // AOM_ARCH_AARCH64

#define SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, off, s0, s1, s2, s3) \
  do {                                                             \
    const uint16x8_t sv_ = vld1q_u16((sp) + (off));                \
    (s0) = vabaq_u16((s0), sv_, vld1q_u16((r0) + (off)));          \
    (s1) = vabaq_u16((s1), sv_, vld1q_u16((r1) + (off)));          \
    (s2) = vabaq_u16((s2), sv_, vld1q_u16((r2) + (off)));          \
    (s3) = vabaq_u16((s3), sv_, vld1q_u16((r3) + (off)));          \
  } while (0)

static AOM_FORCE_INLINE uint32x4_t sad_hbd_16xN_4d_neon(
    const uint16_t *sp, ptrdiff_t ss, const uint16_t *best_addr,
    const search_site *s, ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 4 && eff_h <= 64 && (eff_h & 3) == 0);
  const ptrdiff_t o0 = s[0].offset;
  const ptrdiff_t o1 = s[1].offset;
  const ptrdiff_t o2 = s[2].offset;
  const ptrdiff_t o3 = s[3].offset;
  const uint16_t *r0 = best_addr + o0;
  const uint16_t *r2 = best_addr + o2;
  // Two 16-bit accumulators hold up to 16 rows (16 * 4095 = 65520 <= 65535).
#if AOM_ARCH_AARCH64
  // Diagonal skip-overlap holds 10+ live Q registers; guard for AArch64 to
  // avoid 16-Q spills on 32-bit ARMv7.
  if (o3 - o0 == rs && o1 - o2 == rs) {
    uint16x8_t svp0 = vld1q_u16(sp);
    uint16x8_t svp1 = vld1q_u16(sp + 8);
    uint16x8_t sum_lo[4];
    uint16x8_t sum_hi[4];
    sum_lo[0] = vabdq_u16(svp0, vld1q_u16(r0));
    sum_hi[0] = vabdq_u16(svp1, vld1q_u16(r0 + 8));
    sum_lo[2] = vabdq_u16(svp0, vld1q_u16(r2));
    sum_hi[2] = vabdq_u16(svp1, vld1q_u16(r2 + 8));

    // Peel row 1 so sum_lo/hi[1, 3] initialize via vabdq without zero-init.
    sp += ss;
    r0 += rs;
    r2 += rs;
    uint16x8_t sv0 = vld1q_u16(sp);
    uint16x8_t sv1 = vld1q_u16(sp + 8);
    uint16x8_t rv0_0 = vld1q_u16(r0);
    uint16x8_t rv0_1 = vld1q_u16(r0 + 8);
    uint16x8_t rv2_0 = vld1q_u16(r2);
    uint16x8_t rv2_1 = vld1q_u16(r2 + 8);
    sum_lo[0] = vabaq_u16(sum_lo[0], sv0, rv0_0);
    sum_hi[0] = vabaq_u16(sum_hi[0], sv1, rv0_1);
    sum_lo[3] = vabdq_u16(svp0, rv0_0);
    sum_hi[3] = vabdq_u16(svp1, rv0_1);
    sum_lo[2] = vabaq_u16(sum_lo[2], sv0, rv2_0);
    sum_hi[2] = vabaq_u16(sum_hi[2], sv1, rv2_1);
    sum_lo[1] = vabdq_u16(svp0, rv2_0);
    sum_hi[1] = vabdq_u16(svp1, rv2_1);
    svp0 = sv0;
    svp1 = sv1;

    if (eff_h <= 16) {
      int rem = eff_h - 2;
      do {
        sp += ss;
        r0 += rs;
        r2 += rs;
        sv0 = vld1q_u16(sp);
        sv1 = vld1q_u16(sp + 8);
        rv0_0 = vld1q_u16(r0);
        rv0_1 = vld1q_u16(r0 + 8);
        rv2_0 = vld1q_u16(r2);
        rv2_1 = vld1q_u16(r2 + 8);
        sum_lo[0] = vabaq_u16(sum_lo[0], sv0, rv0_0);
        sum_hi[0] = vabaq_u16(sum_hi[0], sv1, rv0_1);
        sum_lo[3] = vabaq_u16(sum_lo[3], svp0, rv0_0);
        sum_hi[3] = vabaq_u16(sum_hi[3], svp1, rv0_1);
        sum_lo[2] = vabaq_u16(sum_lo[2], sv0, rv2_0);
        sum_hi[2] = vabaq_u16(sum_hi[2], sv1, rv2_1);
        sum_lo[1] = vabaq_u16(sum_lo[1], svp0, rv2_0);
        sum_hi[1] = vabaq_u16(sum_hi[1], svp1, rv2_1);
        svp0 = sv0;
        svp1 = sv1;
      } while (--rem != 0);
      r0 += rs;
      r2 += rs;
      sum_lo[3] = vabaq_u16(sum_lo[3], svp0, vld1q_u16(r0));
      sum_hi[3] = vabaq_u16(sum_hi[3], svp1, vld1q_u16(r0 + 8));
      sum_lo[1] = vabaq_u16(sum_lo[1], svp0, vld1q_u16(r2));
      sum_hi[1] = vabaq_u16(sum_hi[1], svp1, vld1q_u16(r2 + 8));
      return horizontal_long_add_4d_u16x8(sum_lo, sum_hi);
    }

    int rem = 14;
    do {
      sp += ss;
      r0 += rs;
      r2 += rs;
      sv0 = vld1q_u16(sp);
      sv1 = vld1q_u16(sp + 8);
      rv0_0 = vld1q_u16(r0);
      rv0_1 = vld1q_u16(r0 + 8);
      rv2_0 = vld1q_u16(r2);
      rv2_1 = vld1q_u16(r2 + 8);
      sum_lo[0] = vabaq_u16(sum_lo[0], sv0, rv0_0);
      sum_hi[0] = vabaq_u16(sum_hi[0], sv1, rv0_1);
      sum_lo[3] = vabaq_u16(sum_lo[3], svp0, rv0_0);
      sum_hi[3] = vabaq_u16(sum_hi[3], svp1, rv0_1);
      sum_lo[2] = vabaq_u16(sum_lo[2], sv0, rv2_0);
      sum_hi[2] = vabaq_u16(sum_hi[2], sv1, rv2_1);
      sum_lo[1] = vabaq_u16(sum_lo[1], svp0, rv2_0);
      sum_hi[1] = vabaq_u16(sum_hi[1], svp1, rv2_1);
      svp0 = sv0;
      svp1 = sv1;
    } while (--rem != 0);
    uint32x4_t sum_u32[4];
    for (int k = 0; k < 4; ++k) {
      sum_u32[k] = vpadalq_u16(vpaddlq_u16(sum_lo[k]), sum_hi[k]);
    }
    int rows_left = eff_h - 16;
    do {
      int strip_h = rows_left < 16 ? rows_left : 16;
      rows_left -= strip_h;
      sp += ss;
      r0 += rs;
      r2 += rs;
      sv0 = vld1q_u16(sp);
      sv1 = vld1q_u16(sp + 8);
      rv0_0 = vld1q_u16(r0);
      rv0_1 = vld1q_u16(r0 + 8);
      rv2_0 = vld1q_u16(r2);
      rv2_1 = vld1q_u16(r2 + 8);
      sum_lo[0] = vabdq_u16(sv0, rv0_0);
      sum_hi[0] = vabdq_u16(sv1, rv0_1);
      sum_lo[3] = vabdq_u16(svp0, rv0_0);
      sum_hi[3] = vabdq_u16(svp1, rv0_1);
      sum_lo[2] = vabdq_u16(sv0, rv2_0);
      sum_hi[2] = vabdq_u16(sv1, rv2_1);
      sum_lo[1] = vabdq_u16(svp0, rv2_0);
      sum_hi[1] = vabdq_u16(svp1, rv2_1);
      svp0 = sv0;
      svp1 = sv1;
      int strip_rem = strip_h - 1;
      do {
        sp += ss;
        r0 += rs;
        r2 += rs;
        sv0 = vld1q_u16(sp);
        sv1 = vld1q_u16(sp + 8);
        rv0_0 = vld1q_u16(r0);
        rv0_1 = vld1q_u16(r0 + 8);
        rv2_0 = vld1q_u16(r2);
        rv2_1 = vld1q_u16(r2 + 8);
        sum_lo[0] = vabaq_u16(sum_lo[0], sv0, rv0_0);
        sum_hi[0] = vabaq_u16(sum_hi[0], sv1, rv0_1);
        sum_lo[3] = vabaq_u16(sum_lo[3], svp0, rv0_0);
        sum_hi[3] = vabaq_u16(sum_hi[3], svp1, rv0_1);
        sum_lo[2] = vabaq_u16(sum_lo[2], sv0, rv2_0);
        sum_hi[2] = vabaq_u16(sum_hi[2], sv1, rv2_1);
        sum_lo[1] = vabaq_u16(sum_lo[1], svp0, rv2_0);
        sum_hi[1] = vabaq_u16(sum_hi[1], svp1, rv2_1);
        svp0 = sv0;
        svp1 = sv1;
      } while (--strip_rem != 0);
      for (int k = 0; k < 4; ++k) {
        sum_u32[k] = vpadalq_u16(sum_u32[k], sum_lo[k]);
        sum_u32[k] = vpadalq_u16(sum_u32[k], sum_hi[k]);
      }
    } while (rows_left != 0);
    r0 += rs;
    r2 += rs;
    sum_u32[3] = vpadalq_u16(sum_u32[3], vabdq_u16(svp0, vld1q_u16(r0)));
    sum_u32[3] = vpadalq_u16(sum_u32[3], vabdq_u16(svp1, vld1q_u16(r0 + 8)));
    sum_u32[1] = vpadalq_u16(sum_u32[1], vabdq_u16(svp0, vld1q_u16(r2)));
    sum_u32[1] = vpadalq_u16(sum_u32[1], vabdq_u16(svp1, vld1q_u16(r2 + 8)));
    return horizontal_add_4d_u32x4(sum_u32);
  }
#endif  // AOM_ARCH_AARCH64
  const uint16_t *r1 = best_addr + o1;
  const uint16_t *r3 = best_addr + o3;
  uint32x4_t sum_u32[4] = { vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0),
                            vdupq_n_u32(0) };
  for (;;) {
    int strip_h = eff_h < 16 ? eff_h : 16;
    const uint16x8_t sv0 = vld1q_u16(sp);
    uint16x8_t sum_lo0 = vabdq_u16(sv0, vld1q_u16(r0));
    uint16x8_t sum_lo1 = vabdq_u16(sv0, vld1q_u16(r1));
    uint16x8_t sum_lo2 = vabdq_u16(sv0, vld1q_u16(r2));
    uint16x8_t sum_lo3 = vabdq_u16(sv0, vld1q_u16(r3));
    const uint16x8_t sv1 = vld1q_u16(sp + 8);
    uint16x8_t sum_hi0 = vabdq_u16(sv1, vld1q_u16(r0 + 8));
    uint16x8_t sum_hi1 = vabdq_u16(sv1, vld1q_u16(r1 + 8));
    uint16x8_t sum_hi2 = vabdq_u16(sv1, vld1q_u16(r2 + 8));
    uint16x8_t sum_hi3 = vabdq_u16(sv1, vld1q_u16(r3 + 8));
    eff_h -= strip_h;
    int rem = strip_h - 1;
    do {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, 0, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, 8, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    } while (--rem != 0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_lo0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_hi0);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_lo1);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_hi1);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_lo2);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_hi2);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_lo3);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_hi3);
    if (eff_h == 0) break;
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
  }
  return horizontal_add_4d_u32x4(sum_u32);
}

// Keep wide 32/64/128-wide HBD SAD helpers out-of-line so
// diamond_search_hbd_wide_neon avoids register spills and L1I bloat.
static AOM_NOINLINE uint32x4_t sad_hbd_32xN_4d_neon(const uint16_t *sp,
                                                    ptrdiff_t ss,
                                                    const uint16_t *best_addr,
                                                    const search_site *s,
                                                    ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 8 && (eff_h & 7) == 0);
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  // Two 16-bit accumulators hold 8 32-wide rows (8 * 2 * 4095 = 65520).
  uint32x4_t sum_u32[4] = { vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0),
                            vdupq_n_u32(0) };
  for (;;) {
    const uint16x8_t sv0 = vld1q_u16(sp);
    uint16x8_t sum_lo0 = vabdq_u16(sv0, vld1q_u16(r0));
    uint16x8_t sum_lo1 = vabdq_u16(sv0, vld1q_u16(r1));
    uint16x8_t sum_lo2 = vabdq_u16(sv0, vld1q_u16(r2));
    uint16x8_t sum_lo3 = vabdq_u16(sv0, vld1q_u16(r3));
    const uint16x8_t sv1 = vld1q_u16(sp + 8);
    uint16x8_t sum_hi0 = vabdq_u16(sv1, vld1q_u16(r0 + 8));
    uint16x8_t sum_hi1 = vabdq_u16(sv1, vld1q_u16(r1 + 8));
    uint16x8_t sum_hi2 = vabdq_u16(sv1, vld1q_u16(r2 + 8));
    uint16x8_t sum_hi3 = vabdq_u16(sv1, vld1q_u16(r3 + 8));
    SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, 16, sum_lo0, sum_lo1, sum_lo2,
                      sum_lo3);
    SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, 24, sum_hi0, sum_hi1, sum_hi2,
                      sum_hi3);
    int strip_h = 7;
    do {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, 0, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, 8, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, 16, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, 24, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    } while (--strip_h != 0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_lo0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_hi0);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_lo1);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_hi1);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_lo2);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_hi2);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_lo3);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_hi3);
    if ((eff_h -= 8) == 0) break;
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
  }
  return horizontal_add_4d_u32x4(sum_u32);
}

static AOM_NOINLINE uint32x4_t sad_hbd_64xN_4d_neon(const uint16_t *sp,
                                                    ptrdiff_t ss,
                                                    const uint16_t *best_addr,
                                                    const search_site *s,
                                                    ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 8 && (eff_h & 7) == 0);
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  // Two 16-bit accumulators hold 4 64-wide rows (4 * 4 * 4095 = 65520).
  uint32x4_t sum_u32[4] = { vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0),
                            vdupq_n_u32(0) };
  for (;;) {
    const uint16x8_t sv0 = vld1q_u16(sp);
    uint16x8_t sum_lo0 = vabdq_u16(sv0, vld1q_u16(r0));
    uint16x8_t sum_lo1 = vabdq_u16(sv0, vld1q_u16(r1));
    uint16x8_t sum_lo2 = vabdq_u16(sv0, vld1q_u16(r2));
    uint16x8_t sum_lo3 = vabdq_u16(sv0, vld1q_u16(r3));
    const uint16x8_t sv1 = vld1q_u16(sp + 8);
    uint16x8_t sum_hi0 = vabdq_u16(sv1, vld1q_u16(r0 + 8));
    uint16x8_t sum_hi1 = vabdq_u16(sv1, vld1q_u16(r1 + 8));
    uint16x8_t sum_hi2 = vabdq_u16(sv1, vld1q_u16(r2 + 8));
    uint16x8_t sum_hi3 = vabdq_u16(sv1, vld1q_u16(r3 + 8));
    for (int col = 16; col < 64; col += 16) {
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, col, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, col + 8, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    }
    int strip_h = 3;
    do {
      sp += ss;
      r0 += rs;
      r1 += rs;
      r2 += rs;
      r3 += rs;
      for (int col = 0; col < 64; col += 16) {
        SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, col, sum_lo0, sum_lo1, sum_lo2,
                          sum_lo3);
        SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, col + 8, sum_hi0, sum_hi1,
                          sum_hi2, sum_hi3);
      }
    } while (--strip_h != 0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_lo0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_hi0);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_lo1);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_hi1);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_lo2);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_hi2);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_lo3);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_hi3);
    if ((eff_h -= 4) == 0) break;
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
  }
  return horizontal_add_4d_u32x4(sum_u32);
}

static AOM_NOINLINE uint32x4_t sad_hbd_128xN_4d_neon(const uint16_t *sp,
                                                     ptrdiff_t ss,
                                                     const uint16_t *best_addr,
                                                     const search_site *s,
                                                     ptrdiff_t rs, int eff_h) {
  assert(eff_h >= 32 && (eff_h & 31) == 0);
  const uint16_t *r0 = best_addr + s[0].offset;
  const uint16_t *r1 = best_addr + s[1].offset;
  const uint16_t *r2 = best_addr + s[2].offset;
  const uint16_t *r3 = best_addr + s[3].offset;
  // Two 16-bit accumulators hold 2 128-wide rows (2 * 8 * 4095 = 65520).
  uint32x4_t sum_u32[4] = { vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0),
                            vdupq_n_u32(0) };
  for (;;) {
    const uint16x8_t sv0 = vld1q_u16(sp);
    uint16x8_t sum_lo0 = vabdq_u16(sv0, vld1q_u16(r0));
    uint16x8_t sum_lo1 = vabdq_u16(sv0, vld1q_u16(r1));
    uint16x8_t sum_lo2 = vabdq_u16(sv0, vld1q_u16(r2));
    uint16x8_t sum_lo3 = vabdq_u16(sv0, vld1q_u16(r3));
    const uint16x8_t sv1 = vld1q_u16(sp + 8);
    uint16x8_t sum_hi0 = vabdq_u16(sv1, vld1q_u16(r0 + 8));
    uint16x8_t sum_hi1 = vabdq_u16(sv1, vld1q_u16(r1 + 8));
    uint16x8_t sum_hi2 = vabdq_u16(sv1, vld1q_u16(r2 + 8));
    uint16x8_t sum_hi3 = vabdq_u16(sv1, vld1q_u16(r3 + 8));
    for (int col = 16; col < 128; col += 16) {
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, col, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, col + 8, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    }
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
    for (int col = 0; col < 128; col += 16) {
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, col, sum_lo0, sum_lo1, sum_lo2,
                        sum_lo3);
      SAD_HBD_8_STEP_4D(sp, r0, r1, r2, r3, col + 8, sum_hi0, sum_hi1, sum_hi2,
                        sum_hi3);
    }
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_lo0);
    sum_u32[0] = vpadalq_u16(sum_u32[0], sum_hi0);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_lo1);
    sum_u32[1] = vpadalq_u16(sum_u32[1], sum_hi1);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_lo2);
    sum_u32[2] = vpadalq_u16(sum_u32[2], sum_hi2);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_lo3);
    sum_u32[3] = vpadalq_u16(sum_u32[3], sum_hi3);
    if ((eff_h -= 2) == 0) break;
    sp += ss;
    r0 += rs;
    r1 += rs;
    r2 += rs;
    r3 += rs;
  }
  return horizontal_add_4d_u32x4(sum_u32);
}

static AOM_NOINLINE int diamond_search_hbd_wide_neon(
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
  const unsigned int min_mvcost = av1_min_global_mvsad_cost(mv_cost_params);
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
  unsigned int sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u;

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
      for (; s < s_end; s += 4) {
        uint32x4_t v_raw_sads;
        switch (w) {
          case 32:
            v_raw_sads =
                sad_hbd_32xN_4d_neon(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          case 64:
            v_raw_sads =
                sad_hbd_64xN_4d_neon(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          case 128:
            v_raw_sads =
                sad_hbd_128xN_4d_neon(src_buf, ss, best_addr, s, rs, eff_h);
            break;
          default:
            assert(w == 16);
            v_raw_sads =
                sad_hbd_16xN_4d_neon(src_buf, ss, best_addr, s, rs, eff_h);
            break;
        }
        const uint32x4_t v_sads = apply_hbd_shift_4d(v_raw_sads, hbd_rshift);
        UPDATE_BEST_4D_FAST_NEON(v_sads, s);
      }
    } else {
      for (; s < s_end; ++s) {
        const FULLPEL_MV this_mv = { cur_best_mv.row + s->mv.row,
                                     cur_best_mv.col + s->mv.col };
        if (av1_is_fullmv_in_range(mv_limits, this_mv)) {
          const uint8_t *const check_here = best_addr_u8 + s->offset;
          unsigned int thissad =
              ms_params->sdf(src->buf, src->stride, check_here, ref->stride);
          if (thissad < sad_th) {
            const int cand_diff_row = diff_row + s->mv.row;
            const int cand_diff_col = diff_col + s->mv.col;
            thissad +=
                av1_diamond_mvsad_cost(cand_diff_row, cand_diff_col,
                                       mv_cost_params, is_entropy, l1_lambda);
            if (thissad < bestsad) {
              bestsad = thissad;
              sad_th = (bestsad > min_mvcost) ? (bestsad - min_mvcost) : 0u;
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

#endif  // CONFIG_AV1_HIGHBITDEPTH

typedef int (*diamond_search_kernel_fn)(
    FULLPEL_MV start_mv, unsigned int start_mv_sad,
    const FULLPEL_MOTION_SEARCH_PARAMS *ms_params, int tot_steps, int *num00,
    FULLPEL_MV *best_mv, FULLPEL_MV *second_best_mv);

int av1_diamond_search_sad_neon(FULLPEL_MV start_mv, unsigned int start_mv_sad,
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

  // Default to av1_diamond_search_sad_c for cases without a NEON kernel:
  // custom sdx4df/sdf callbacks (is_skip < 0), is_skip with h < 16, highbd
  // with unsupported bit depths (non-8/10/12-bit or !CONFIG_AV1_HIGHBITDEPTH),
  // and narrow rectangular 4xN/8xN blocks (4x8, 4x16, 8x4, non-skip 8x16,
  // 8x32). Narrow rectangular blocks are intentionally left on C for now to
  // avoid .text growth and I-cache pressure from extra per-size NEON kernels.
  // TODO(fgalligan): Evaluate a compact, generalized 4xN/8xN NEON kernel in a
  // follow-up.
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
#if AOM_ARCH_AARCH64
            if (eff_h == 8) {
              fn = diamond_search_lbd_16x8_neon;
            } else if (eff_h == 16) {
              fn = diamond_search_lbd_16x16_neon;
            } else {
              fn = diamond_search_lbd_wide_neon;
            }
#else
            fn = diamond_search_lbd_wide_neon;
#endif
            break;
          case 32:
          case 64:
          case 128: fn = diamond_search_lbd_wide_neon; break;
          case 8:
            if (eff_h == 8) fn = diamond_search_lbd_8x8_neon;
            break;
          case 4:
            if (eff_h == 4) fn = diamond_search_lbd_4x4_neon;
            break;
          default: assert(0 && "Unsupported block width"); break;
        }
      }
#if CONFIG_AV1_HIGHBITDEPTH
      else {
        const int bd = ms_params->bit_depth;
        if (bd == AOM_BITS_8 || bd == AOM_BITS_10 || bd == AOM_BITS_12) {
          switch (w) {
            case 16:
#if AOM_ARCH_AARCH64
              if (eff_h == 8) {
                fn = diamond_search_hbd_16x8_neon;
              } else {
                fn = diamond_search_hbd_wide_neon;
              }
#else
              fn = diamond_search_hbd_wide_neon;
#endif
              break;
            case 32:
            case 64:
            case 128: fn = diamond_search_hbd_wide_neon; break;
            case 8:
              if (eff_h == 8) fn = diamond_search_hbd_8x8_neon;
              break;
            case 4:
              if (eff_h == 4) fn = diamond_search_hbd_4x4_neon;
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
