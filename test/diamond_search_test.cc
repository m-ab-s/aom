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

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom_ports/aom_timer.h"
#include "aom_ports/mem.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/mcomp.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"

#if CONFIG_AV1_ENCODER

namespace {

using libaom_test::ACMRandom;

using DiamondSearchFn = int (*)(FULLPEL_MV start_mv, unsigned int start_mv_sad,
                                const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                                int tot_steps, int *num00, FULLPEL_MV *best_mv,
                                FULLPEL_MV *second_best_mv);

// Context for independent scalar SAD callbacks used as vfp->sdf / sdx4df /
// sdsf / sdsx4df so av1_diamond_search_sad_c evaluates a pixel-exact oracle.
struct OracleSadCfg {
  int w;
  int h;
  int is_hbd;
  int bd;
  int custom_calls;
};

OracleSadCfg g_oracle_cfg = { 16, 16, 0, 8, 0 };

unsigned int OracleSad1d(const uint8_t *src, int src_stride, const uint8_t *ref,
                         int ref_stride, int is_skip) {
  const int w = g_oracle_cfg.w;
  const int h = g_oracle_cfg.h;
  const int step = is_skip ? 2 : 1;
  uint64_t sum = 0;
  if (!g_oracle_cfg.is_hbd) {
    for (int r = 0; r < h; r += step) {
      const uint8_t *sp = src + r * src_stride;
      const uint8_t *rp = ref + r * ref_stride;
      for (int c = 0; c < w; ++c) {
        sum += static_cast<uint64_t>(
            std::abs(static_cast<int>(sp[c]) - static_cast<int>(rp[c])));
      }
    }
    if (is_skip) sum <<= 1;
    return static_cast<unsigned int>(sum);
  }
#if CONFIG_AV1_HIGHBITDEPTH
  const uint16_t *sp16 = CONVERT_TO_SHORTPTR(src);
  const uint16_t *rp16 = CONVERT_TO_SHORTPTR(ref);
  for (int r = 0; r < h; r += step) {
    const uint16_t *sr = sp16 + r * src_stride;
    const uint16_t *rr = rp16 + r * ref_stride;
    for (int c = 0; c < w; ++c) {
      sum += static_cast<uint64_t>(
          std::abs(static_cast<int>(sr[c]) - static_cast<int>(rr[c])));
    }
  }
  if (is_skip) sum <<= 1;
  return static_cast<unsigned int>(sum >> (g_oracle_cfg.bd - 8));
#else
  return 0;
#endif
}

unsigned int OracleSdf(const uint8_t *src, int src_stride, const uint8_t *ref,
                       int ref_stride) {
  return OracleSad1d(src, src_stride, ref, ref_stride, /*is_skip=*/0);
}

void OracleSdx4df(const uint8_t *src, int src_stride,
                  const uint8_t *const ref[4], int ref_stride,
                  uint32_t res[4]) {
  for (int k = 0; k < 4; ++k) {
    res[k] = OracleSad1d(src, src_stride, ref[k], ref_stride, /*is_skip=*/0);
  }
}

unsigned int OracleSdsf(const uint8_t *src, int src_stride, const uint8_t *ref,
                        int ref_stride) {
  return OracleSad1d(src, src_stride, ref, ref_stride, /*is_skip=*/1);
}

void OracleSdsx4df(const uint8_t *src, int src_stride,
                   const uint8_t *const ref[4], int ref_stride,
                   uint32_t res[4]) {
  for (int k = 0; k < 4; ++k) {
    res[k] = OracleSad1d(src, src_stride, ref[k], ref_stride, /*is_skip=*/1);
  }
}

#if HAVE_AVX2 || HAVE_NEON
unsigned int CustomSdf(const uint8_t *src, int src_stride, const uint8_t *ref,
                       int ref_stride) {
  ++g_oracle_cfg.custom_calls;
  return OracleSdf(src, src_stride, ref, ref_stride) + 7U;
}

void CustomSdx4df(const uint8_t *src, int src_stride,
                  const uint8_t *const ref[4], int ref_stride,
                  uint32_t res[4]) {
  ++g_oracle_cfg.custom_calls;
  OracleSdx4df(src, src_stride, ref, ref_stride, res);
  for (int k = 0; k < 4; ++k) res[k] += 7U;
}
#endif  // HAVE_AVX2 || HAVE_NEON

// Fully independent spec-level diamond search oracle (shares no helpers with
// mcomp.h or mcomp_avx2.c).
unsigned int RefMvCost(int dr, int dc, const MV_COST_PARAMS *p) {
  switch (p->mv_cost_type) {
    case MV_COST_ENTROPY: {
      const int joint = ((dr != 0) ? 2 : 0) | ((dc != 0) ? 1 : 0);
      const int rate =
          p->mvjcost[joint] + p->mvcost[0][dr * 8] + p->mvcost[1][dc * 8];
      const uint32_t prod =
          static_cast<uint32_t>(rate) * static_cast<uint32_t>(p->sad_per_bit);
      return (prod + (1U << (AV1_PROB_COST_SHIFT - 1))) >> AV1_PROB_COST_SHIFT;
    }
    case MV_COST_L1_LOWRES:
      return static_cast<unsigned int>(32 * (std::abs(dr) + std::abs(dc)));
    case MV_COST_L1_MIDRES:
      return static_cast<unsigned int>(15 * (std::abs(dr) + std::abs(dc)));
    case MV_COST_L1_HDRES:
      return static_cast<unsigned int>(8 * (std::abs(dr) + std::abs(dc)));
    case MV_COST_NONE: return 0U;
    default: return 0U;
  }
}

int RefDiamondSearchOracle(FULLPEL_MV start_mv, unsigned int start_mv_sad,
                           const FULLPEL_MOTION_SEARCH_PARAMS *ms_params,
                           int tot_steps, int *num00, FULLPEL_MV *best_mv,
                           FULLPEL_MV *second_best_mv) {
  if (tot_steps <= 0) {
    *best_mv = start_mv;
    *num00 = 0;
    return static_cast<int>(start_mv_sad);
  }
  const int is_skip = (ms_params->sdx4df != ms_params->vfp->sdx4df) ? 1 : 0;
  const struct buf_2d *src = ms_params->ms_buffers.src;
  const struct buf_2d *ref = ms_params->ms_buffers.ref;
  const search_site_config *cfg = ms_params->search_sites;
  const FullMvLimits *lim = &ms_params->mv_limits;
  const MV_COST_PARAMS *cp = &ms_params->mv_cost_params;

  FULLPEL_MV cur = start_mv;
  FULLPEL_MV sec = second_best_mv ? *second_best_mv : cur;
  unsigned int best = start_mv_sad;
  int off_center = 0;
  int center_steps = 0;

  for (int step = tot_steps - 1; step >= 0; --step) {
    const search_site *best_site = nullptr;
    const int n = cfg->searches_per_step[step];
    for (int i = 1; i <= n; ++i) {
      const search_site *s = &cfg->site[step][i];
      const FULLPEL_MV cand = { static_cast<int16_t>(cur.row + s->mv.row),
                                static_cast<int16_t>(cur.col + s->mv.col) };
      if (cand.row < lim->row_min || cand.row > lim->row_max ||
          cand.col < lim->col_min || cand.col > lim->col_max) {
        continue;
      }
      const uint8_t *rp = ref->buf + cand.row * ref->stride + cand.col;
      const unsigned int sad =
          OracleSad1d(src->buf, src->stride, rp, ref->stride, is_skip);
      const unsigned int cost = RefMvCost(cand.row - cp->full_ref_mv.row,
                                          cand.col - cp->full_ref_mv.col, cp);
      const unsigned int total = sad + cost;
      if (total < best) {
        best = total;
        best_site = s;
      }
    }
    if (best_site != nullptr) {
      sec = cur;
      cur.row = static_cast<int16_t>(cur.row + best_site->mv.row);
      cur.col = static_cast<int16_t>(cur.col + best_site->mv.col);
      off_center = 1;
    }
    if (off_center == 0) ++center_steps;
    if (best_site == nullptr && step > 2) {
      while (step > 2 && cfg->radius[step - 1] == cfg->radius[step]) {
        ++center_steps;
        --step;
      }
    }
  }
  *best_mv = cur;
  *num00 = center_steps;
  if (second_best_mv) *second_best_mv = sec;
  return static_cast<int>(best);
}

struct MvCostTables {
  int mvjcost[4];
  std::vector<int> mvr_storage;
  std::vector<int> mvc_storage;
  int *mvcost[2];

  void Init(ACMRandom *rnd, bool flat_zero = false) {
    constexpr int kHalf = MV_VALS / 2;
    mvr_storage.resize(MV_VALS);
    mvc_storage.resize(MV_VALS);
    mvcost[0] = mvr_storage.data() + kHalf;
    mvcost[1] = mvc_storage.data() + kHalf;
    for (int i = 0; i < 4; ++i) {
      mvjcost[i] = flat_zero ? 0 : (100 + (rnd->Rand16() & 511));
    }
    for (int i = 0; i < MV_VALS; ++i) {
      mvr_storage[i] = flat_zero ? 0 : (rnd->Rand16() & 2047);
      mvc_storage[i] = flat_zero ? 0 : (rnd->Rand16() & 2047);
    }
  }
};

#if CONFIG_REALTIME_ONLY
constexpr int kNumPatterns = 4;
#else
constexpr int kNumPatterns = 5;
#endif

void RunCase(DiamondSearchFn test_fn, BLOCK_SIZE bsize, int is_hbd, int bd,
             int is_skip, MV_COST_TYPE cost_type, int pattern_kind,
             bool tight_bounds, bool null_second_best, bool tie_test,
             int misalign, int tot_steps_override,
             unsigned int start_sad_override, ACMRandom *rnd) {
  const int w = block_size_wide[bsize];
  const int h = block_size_high[bsize];
  if (is_skip && h < 16) return;

  // Non-power-of-2 strides with extra margin around the reference window.
  const int margin = 72;
  const int src_stride = w + 19 + (misalign & 7);
  const int ref_stride = w + 2 * margin + 23 + ((misalign * 3) & 7);
  const int src_rows = h + 4;
  const int ref_rows = h + 2 * margin + 4;

  std::vector<uint8_t> src8, ref8;
  std::vector<uint16_t> src16, ref16;
  struct buf_2d src_buf = {};
  struct buf_2d ref_buf = {};

  if (!is_hbd) {
    src8.resize(static_cast<size_t>(src_rows) * src_stride + 32);
    ref8.resize(static_cast<size_t>(ref_rows) * ref_stride + 32);
    for (size_t i = 0; i < src8.size(); ++i) {
      src8[i] = tie_test ? 128 : static_cast<uint8_t>(rnd->Rand8());
    }
    for (size_t i = 0; i < ref8.size(); ++i) {
      ref8[i] = tie_test ? 128 : static_cast<uint8_t>(rnd->Rand8());
    }
    // Plant a close match near a random target MV so searches take multiple
    // improving steps (including r == 1 overlapped batches).
    const int tr = tie_test ? 0 : (static_cast<int>(rnd->Rand8() % 11) - 5);
    const int tc = tie_test ? 0 : (static_cast<int>(rnd->Rand8() % 11) - 5);
    uint8_t *s_ptr = src8.data() + (misalign & 15);
    uint8_t *r_origin =
        ref8.data() + (misalign & 15) + margin * ref_stride + margin;
    if (!tie_test) {
      for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
          const int noise = static_cast<int>(rnd->Rand8() % 7) - 3;
          const int val = std::clamp(
              static_cast<int>(s_ptr[r * src_stride + c]) + noise, 0, 255);
          r_origin[(r + tr) * ref_stride + (c + tc)] =
              static_cast<uint8_t>(val);
        }
      }
    }
    src_buf.buf = s_ptr;
    src_buf.stride = src_stride;
    ref_buf.buf = r_origin;
    ref_buf.stride = ref_stride;
  } else {
#if CONFIG_AV1_HIGHBITDEPTH
    const int max_val = (1 << bd) - 1;
    src16.resize(static_cast<size_t>(src_rows) * src_stride + 32);
    ref16.resize(static_cast<size_t>(ref_rows) * ref_stride + 32);
    for (size_t i = 0; i < src16.size(); ++i) {
      src16[i] = tie_test ? static_cast<uint16_t>(max_val / 2)
                          : static_cast<uint16_t>(rnd->Rand16() & max_val);
    }
    for (size_t i = 0; i < ref16.size(); ++i) {
      ref16[i] = tie_test ? static_cast<uint16_t>(max_val / 2)
                          : static_cast<uint16_t>(rnd->Rand16() & max_val);
    }
    const int tr = tie_test ? 0 : (static_cast<int>(rnd->Rand8() % 11) - 5);
    const int tc = tie_test ? 0 : (static_cast<int>(rnd->Rand8() % 11) - 5);
    uint16_t *s_ptr = src16.data() + (misalign & 7);
    uint16_t *r_origin =
        ref16.data() + (misalign & 7) + margin * ref_stride + margin;
    if (!tie_test) {
      for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
          const int noise = static_cast<int>(rnd->Rand8() % 17) - 8;
          const int val = std::clamp(
              static_cast<int>(s_ptr[r * src_stride + c]) + noise, 0, max_val);
          r_origin[(r + tr) * ref_stride + (c + tc)] =
              static_cast<uint16_t>(val);
        }
      }
    }
    src_buf.buf = CONVERT_TO_BYTEPTR(s_ptr);
    src_buf.stride = src_stride;
    ref_buf.buf = CONVERT_TO_BYTEPTR(r_origin);
    ref_buf.stride = ref_stride;
#else
    (void)bd;
    return;
#endif
  }

  search_site_config cfg = {};
  switch (pattern_kind) {
    case 0: av1_init_motion_compensation[DIAMOND](&cfg, ref_stride, 0); break;
    case 1: av1_init_motion_compensation[DIAMOND](&cfg, ref_stride, 1); break;
    case 2: av1_init_motion_compensation[NSTEP](&cfg, ref_stride, 0); break;
    case 3: av1_init_motion_compensation[NSTEP](&cfg, ref_stride, 1); break;
#if !CONFIG_REALTIME_ONLY
    default: av1_init_motion_fpf(&cfg, ref_stride); break;
#else
    default: av1_init_motion_compensation[DIAMOND](&cfg, ref_stride, 0); break;
#endif
  }

  g_oracle_cfg = { w, h, is_hbd, bd, 0 };
  aom_variance_fn_ptr_t vfp = {};
  vfp.sdf = OracleSdf;
  vfp.sdx4df = OracleSdx4df;
  vfp.sdsf = OracleSdsf;
  vfp.sdsx4df = OracleSdsx4df;

  MvCostTables tables;
  tables.Init(rnd, /*flat_zero=*/tie_test);

  FULLPEL_MOTION_SEARCH_PARAMS ms = {};
  ms.bsize = bsize;
  ms.is_hbd = static_cast<uint8_t>(is_hbd);
  ms.bit_depth = static_cast<uint8_t>(bd);
  ms.vfp = &vfp;
  ms.ms_buffers.src = &src_buf;
  ms.ms_buffers.ref = &ref_buf;
  ms.search_sites = &cfg;
  ms.sdf = is_skip ? vfp.sdsf : vfp.sdf;
  ms.sdx4df = is_skip ? vfp.sdsx4df : vfp.sdx4df;

  if (tight_bounds) {
    ms.mv_limits.row_min = -3;
    ms.mv_limits.row_max = 4;
    ms.mv_limits.col_min = -2;
    ms.mv_limits.col_max = 5;
  } else {
    ms.mv_limits.row_min = -(margin - 2);
    ms.mv_limits.row_max = margin - 2;
    ms.mv_limits.col_min = -(margin - 2);
    ms.mv_limits.col_max = margin - 2;
  }

  ms.mv_cost_params.mv_cost_type = cost_type;
  ms.mv_cost_params.mvjcost = tables.mvjcost;
  ms.mv_cost_params.mvcost[0] = tables.mvcost[0];
  ms.mv_cost_params.mvcost[1] = tables.mvcost[1];
  ms.mv_cost_params.sad_per_bit = tie_test ? 0 : (1 + (rnd->Rand16() & 1023));
  ms.mv_cost_params.full_ref_mv = {
    static_cast<int16_t>(static_cast<int>(rnd->Rand8() % 9) - 4),
    static_cast<int16_t>(static_cast<int>(rnd->Rand8() % 9) - 4),
  };

  const int sr = tight_bounds ? 1 : (static_cast<int>(rnd->Rand8() % 7) - 3);
  const int sc = tight_bounds ? -1 : (static_cast<int>(rnd->Rand8() % 7) - 3);
  const FULLPEL_MV start_mv = {
    static_cast<int16_t>(sr),
    static_cast<int16_t>(sc),
  };

  unsigned int start_sad = start_sad_override;
  if (start_sad == 0U) {
    const uint8_t *rp =
        ref_buf.buf + start_mv.row * ref_buf.stride + start_mv.col;
    start_sad =
        OracleSad1d(src_buf.buf, src_buf.stride, rp, ref_buf.stride, is_skip) +
        RefMvCost(start_mv.row - ms.mv_cost_params.full_ref_mv.row,
                  start_mv.col - ms.mv_cost_params.full_ref_mv.col,
                  &ms.mv_cost_params);
    if (tie_test) start_sad += 100U;
  }

  // Clamp tot_steps so search stays within our allocated margin when not
  // testing boundary clamping.
  int tot_steps = tot_steps_override >= 0 ? tot_steps_override
                                          : std::min(cfg.num_search_steps, 5);
  while (tot_steps > 1 && cfg.radius[tot_steps - 1] > margin / 2) {
    --tot_steps;
  }

  FULLPEL_MV best_ref = { 99, 99 };
  FULLPEL_MV sec_ref = { 77, -77 };
  int num00_ref = -1;
  const int sad_ref =
      RefDiamondSearchOracle(start_mv, start_sad, &ms, tot_steps, &num00_ref,
                             &best_ref, null_second_best ? nullptr : &sec_ref);

  FULLPEL_MV best_c = { 99, 99 };
  FULLPEL_MV sec_c = { 77, -77 };
  int num00_c = -1;
  const int sad_c =
      av1_diamond_search_sad_c(start_mv, start_sad, &ms, tot_steps, &num00_c,
                               &best_c, null_second_best ? nullptr : &sec_c);

  EXPECT_EQ(sad_c, sad_ref) << "bsize=" << bsize << " hbd=" << is_hbd
                            << " bd=" << bd << " skip=" << is_skip;
  EXPECT_EQ(best_c.row, best_ref.row);
  EXPECT_EQ(best_c.col, best_ref.col);
  EXPECT_EQ(num00_c, num00_ref);
  if (!null_second_best) {
    EXPECT_EQ(sec_c.row, sec_ref.row);
    EXPECT_EQ(sec_c.col, sec_ref.col);
  }

  FULLPEL_MV best_t = { 99, 99 };
  FULLPEL_MV sec_t = { 77, -77 };
  int num00_t = -1;
  int sad_t = 0;
  API_REGISTER_STATE_CHECK(
      sad_t = test_fn(start_mv, start_sad, &ms, tot_steps, &num00_t, &best_t,
                      null_second_best ? nullptr : &sec_t));

  EXPECT_EQ(sad_t, sad_c) << "bsize=" << bsize << " hbd=" << is_hbd
                          << " bd=" << bd << " skip=" << is_skip
                          << " cost=" << cost_type << " pat=" << pattern_kind
                          << " tight=" << tight_bounds;
  EXPECT_EQ(best_t.row, best_c.row);
  EXPECT_EQ(best_t.col, best_c.col);
  EXPECT_EQ(num00_t, num00_c);
  if (!null_second_best) {
    EXPECT_EQ(sec_t.row, sec_c.row);
    EXPECT_EQ(sec_t.col, sec_c.col);
  }
}

TEST(DiamondSearchCTest, AllBlockSizesAndRtcdDispatch) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
    const BLOCK_SIZE bsize = static_cast<BLOCK_SIZE>(b);
    RunCase(av1_diamond_search_sad, bsize, /*is_hbd=*/0, /*bd=*/8,
            /*is_skip=*/0, MV_COST_ENTROPY, /*pattern_kind=*/b % kNumPatterns,
            /*tight_bounds=*/(b % 4 == 0), /*null_second_best=*/(b % 3 == 0),
            /*tie_test=*/false, /*misalign=*/b & 7, /*tot_steps_override=*/-1,
            /*start_sad_override=*/0U, &rnd);
  }
}

#if HAVE_AVX2

TEST(AVX2_DiamondSearchTest, AllLowBdBlockSizesAndSkipModes) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const MV_COST_TYPE cost_types[] = {
    MV_COST_ENTROPY,  MV_COST_L1_LOWRES, MV_COST_L1_MIDRES,
    MV_COST_L1_HDRES, MV_COST_NONE,
  };
  for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
    const BLOCK_SIZE bsize = static_cast<BLOCK_SIZE>(b);
    for (int is_skip = 0; is_skip <= 1; ++is_skip) {
      if (is_skip && block_size_high[bsize] < 16) continue;
      for (int c = 0; c < 5; ++c) {
        RunCase(av1_diamond_search_sad_avx2, bsize, /*is_hbd=*/0, /*bd=*/8,
                is_skip, cost_types[c],
                /*pattern_kind=*/(b + c) % kNumPatterns,
                /*tight_bounds=*/false, /*null_second_best=*/(c == 1),
                /*tie_test=*/false, /*misalign=*/(b * 3 + c) & 7,
                /*tot_steps_override=*/-1, /*start_sad_override=*/0U, &rnd);
      }
      // Exercise boundary clamping (r > mv_margin) on every block size.
      RunCase(av1_diamond_search_sad_avx2, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_ENTROPY, /*pattern_kind=*/0,
              /*tight_bounds=*/true, /*null_second_best=*/false,
              /*tie_test=*/false, /*misalign=*/(b + 5) & 7,
              /*tot_steps_override=*/-1, /*start_sad_override=*/0U, &rnd);
    }
  }
}

TEST(AVX2_DiamondSearchTest, TieBreakingAndEdgeCases) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kEdgePattern = kNumPatterns - 1;
  const BLOCK_SIZE sizes[] = {
    BLOCK_4X4,   BLOCK_4X8,   BLOCK_4X16,  BLOCK_8X4,
    BLOCK_8X8,   BLOCK_8X32,  BLOCK_16X8,  BLOCK_16X16,
    BLOCK_16X32, BLOCK_32X32, BLOCK_64X64, BLOCK_128X128,
  };
  for (BLOCK_SIZE bsize : sizes) {
    const int max_skip = block_size_high[bsize] >= 16 ? 1 : 0;
    for (int is_skip = 0; is_skip <= max_skip; ++is_skip) {
      // Exact tie-breaking across all 4 lanes (lowest lane index wins).
      RunCase(av1_diamond_search_sad_avx2, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_NONE, /*pattern_kind=*/0,
              /*tight_bounds=*/false, /*null_second_best=*/false,
              /*tie_test=*/true, /*misalign=*/3, /*tot_steps_override=*/-1,
              /*start_sad_override=*/0U, &rnd);
      // UINT_MAX, saturating-zero sad_th (start_sad < min_mvcost), and
      // INT_MAX initial SADs + tot_steps == 0.
      RunCase(av1_diamond_search_sad_avx2, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_ENTROPY, /*pattern_kind=*/kEdgePattern,
              /*tight_bounds=*/false, /*null_second_best=*/true,
              /*tie_test=*/false, /*misalign=*/5, /*tot_steps_override=*/-1,
              UINT_MAX, &rnd);
      RunCase(av1_diamond_search_sad_avx2, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_ENTROPY, /*pattern_kind=*/0,
              /*tight_bounds=*/false, /*null_second_best=*/false,
              /*tie_test=*/false, /*misalign=*/2, /*tot_steps_override=*/-1,
              /*start_sad_override=*/1U, &rnd);
      RunCase(av1_diamond_search_sad_avx2, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_ENTROPY, /*pattern_kind=*/0,
              /*tight_bounds=*/false, /*null_second_best=*/false,
              /*tie_test=*/false, /*misalign=*/1, /*tot_steps_override=*/0,
              static_cast<unsigned int>(INT_MAX), &rnd);
    }
  }
}

TEST(AVX2_DiamondSearchTest, CustomSdx4dfFallsBackToC) {
  const int stride = 64;
  std::vector<uint8_t> src(stride * 32, 40);
  std::vector<uint8_t> ref(stride * 80, 90);
  struct buf_2d src_buf = {};
  src_buf.buf = src.data();
  src_buf.stride = stride;
  struct buf_2d ref_buf = {};
  ref_buf.buf = ref.data() + 24 * stride + 24;
  ref_buf.stride = stride;
  search_site_config cfg = {};
  av1_init_motion_compensation[DIAMOND](&cfg, stride, 0);
  g_oracle_cfg = { 16, 16, 0, 8, 0 };
  aom_variance_fn_ptr_t vfp = {};
  vfp.sdf = OracleSdf;
  vfp.sdx4df = OracleSdx4df;
  vfp.sdsf = OracleSdsf;
  vfp.sdsx4df = OracleSdsx4df;

  FULLPEL_MOTION_SEARCH_PARAMS ms = {};
  ms.bsize = BLOCK_16X16;
  ms.is_hbd = 0;
  ms.bit_depth = 8;
  ms.vfp = &vfp;
  ms.ms_buffers.src = &src_buf;
  ms.ms_buffers.ref = &ref_buf;
  ms.search_sites = &cfg;
  ms.sdf = CustomSdf;
  ms.sdx4df = CustomSdx4df;
  ms.mv_limits = { -16, 16, -16, 16 };
  ms.mv_cost_params.mv_cost_type = MV_COST_NONE;

  FULLPEL_MV best_c = { 0, 0 }, best_avx2 = { 0, 0 };
  int num00_c = 0, num00_avx2 = 0;
  const int sad_c = av1_diamond_search_sad_c({ 0, 0 }, 999999U, &ms, 3,
                                             &num00_c, &best_c, nullptr);
  g_oracle_cfg.custom_calls = 0;
  int sad_avx2 = 0;
  API_REGISTER_STATE_CHECK(
      sad_avx2 = av1_diamond_search_sad_avx2({ 0, 0 }, 999999U, &ms, 3,
                                             &num00_avx2, &best_avx2, nullptr));
  EXPECT_GT(g_oracle_cfg.custom_calls, 0);
  EXPECT_EQ(sad_avx2, sad_c);
  EXPECT_EQ(best_avx2.row, best_c.row);
  EXPECT_EQ(best_avx2.col, best_c.col);
  EXPECT_EQ(num00_avx2, num00_c);
}

#if CONFIG_AV1_HIGHBITDEPTH
TEST(AVX2_DiamondSearchTest, AllHighBdBlockSizesAndBitDepths) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const int bds[] = { 8, 10, 12 };
  const MV_COST_TYPE cost_types[] = {
    MV_COST_ENTROPY,
    MV_COST_L1_LOWRES,
    MV_COST_L1_HDRES,
    MV_COST_NONE,
  };
  for (int bd : bds) {
    for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
      const BLOCK_SIZE bsize = static_cast<BLOCK_SIZE>(b);
      for (int is_skip = 0; is_skip <= 1; ++is_skip) {
        if (is_skip && block_size_high[bsize] < 16) continue;
        for (int c = 0; c < 4; ++c) {
          RunCase(av1_diamond_search_sad_avx2, bsize, /*is_hbd=*/1, bd, is_skip,
                  cost_types[c], /*pattern_kind=*/(b + bd + c) % kNumPatterns,
                  /*tight_bounds=*/(c == 3), /*null_second_best=*/(c == 2),
                  /*tie_test=*/false, /*misalign=*/(b + bd) & 7,
                  /*tot_steps_override=*/-1, /*start_sad_override=*/0U, &rnd);
        }
      }
    }
  }
}

TEST(AVX2_DiamondSearchTest, HighBdExtremeContrast12Bit) {
  // Verify 0 vs 4095 pixel differences do not overflow 16-bit/32-bit HBD lanes,
  // including 4xN/8xN 16-bit accumulation (8 * 4095 = 32760 <= INT16_MAX,
  // normal + skip), fold_hbd_4d_pairs_avx2 (16x16 normal + skip, 32x32,
  // 64x64), and 128x128.
  struct Case {
    BLOCK_SIZE bsize;
    int is_skip;
  };
  const Case kCases[] = {
    { BLOCK_4X4, 0 },   { BLOCK_4X8, 0 },     { BLOCK_4X16, 0 },
    { BLOCK_4X16, 1 },  { BLOCK_8X4, 0 },     { BLOCK_8X8, 0 },
    { BLOCK_8X16, 0 },  { BLOCK_8X32, 0 },    { BLOCK_8X32, 1 },
    { BLOCK_16X16, 0 }, { BLOCK_16X16, 1 },   { BLOCK_32X32, 0 },
    { BLOCK_64X64, 0 }, { BLOCK_128X128, 0 },
  };
  const int margin = 32;
  const int stride = 128 + 2 * margin;
  std::vector<uint16_t> src(stride * 128, 0);
  std::vector<uint16_t> ref(stride * (128 + 2 * margin), 4095);
  struct buf_2d src_buf = {};
  src_buf.buf = CONVERT_TO_BYTEPTR(src.data());
  src_buf.stride = stride;
  struct buf_2d ref_buf = {};
  ref_buf.buf = CONVERT_TO_BYTEPTR(ref.data() + margin * stride + margin);
  ref_buf.stride = stride;

  search_site_config cfg = {};
  av1_init_motion_compensation[DIAMOND](&cfg, stride, 0);
  aom_variance_fn_ptr_t vfp = {};
  vfp.sdf = OracleSdf;
  vfp.sdx4df = OracleSdx4df;
  vfp.sdsf = OracleSdsf;
  vfp.sdsx4df = OracleSdsx4df;

  for (const Case &tc : kCases) {
    const int w = block_size_wide[tc.bsize];
    const int h = block_size_high[tc.bsize];
    g_oracle_cfg = { w, h, 1, 12, 0 };

    FULLPEL_MOTION_SEARCH_PARAMS ms = {};
    ms.bsize = tc.bsize;
    ms.is_hbd = 1;
    ms.bit_depth = 12;
    ms.vfp = &vfp;
    ms.ms_buffers.src = &src_buf;
    ms.ms_buffers.ref = &ref_buf;
    ms.search_sites = &cfg;
    ms.sdf = tc.is_skip ? vfp.sdsf : vfp.sdf;
    ms.sdx4df = tc.is_skip ? vfp.sdsx4df : vfp.sdx4df;
    ms.mv_limits = { -(margin - 2), margin - 2, -(margin - 2), margin - 2 };
    ms.mv_cost_params.mv_cost_type = MV_COST_NONE;

    // Pass 0: uniform ref = 4095 so every pixel in every lane hits exact max
    // diff 4095.
    // Pass 1: set top diamond neighbor (row -1, col 0) to match src = 0.
    for (int plant_match = 0; plant_match <= 1; ++plant_match) {
      if (plant_match) {
        for (int r = 0; r < h; ++r) {
          std::fill_n(&ref[(margin - 1 + r) * stride + margin], w,
                      static_cast<uint16_t>(0));
        }
      }
      const unsigned int start_sad =
          plant_match ? OracleSad1d(src_buf.buf, src_buf.stride, ref_buf.buf,
                                    ref_buf.stride, tc.is_skip) +
                            1U
                      : UINT_MAX;
      FULLPEL_MV best_c = { 0, 0 }, best_avx2 = { 0, 0 };
      int num00_c = 0, num00_avx2 = 0;
      const int sad_c = av1_diamond_search_sad_c({ 0, 0 }, start_sad, &ms, 4,
                                                 &num00_c, &best_c, nullptr);
      int sad_avx2 = 0;
      API_REGISTER_STATE_CHECK(
          sad_avx2 = av1_diamond_search_sad_avx2(
              { 0, 0 }, start_sad, &ms, 4, &num00_avx2, &best_avx2, nullptr));
      if (!plant_match) {
        EXPECT_EQ(sad_c, (w * h * 4095) >> 4);
      } else {
        EXPECT_EQ(sad_c, 0);
        EXPECT_EQ(best_c.row, -1);
        EXPECT_EQ(best_c.col, 0);
      }
      EXPECT_EQ(sad_avx2, sad_c)
          << "bsize=" << tc.bsize << " skip=" << tc.is_skip
          << " plant=" << plant_match;
      EXPECT_EQ(best_avx2.row, best_c.row);
      EXPECT_EQ(best_avx2.col, best_c.col);
      EXPECT_EQ(num00_avx2, num00_c);
      if (plant_match) {
        for (int r = 0; r < h; ++r) {
          std::fill_n(&ref[(margin - 1 + r) * stride + margin], w,
                      static_cast<uint16_t>(4095));
        }
      }
    }

    // Directly exercise sad_hbd_16xN_4d_avx2()'s r == 1 diagonal skip-overlap
    // path (o3 - o0 == rs && o1 - o2 == rs) starting from UINT_MAX so earlier
    // steps/cardinals cannot mask a 16-bit wraparound.
    if (tc.bsize == BLOCK_16X16 && tc.is_skip == 1) {
      search_site_config diag_cfg = {};
      const FULLPEL_MV diag_mvs[4] = {
        { -1, -1 }, { 1, 1 }, { -1, 1 }, { 1, -1 }
      };
      for (int i = 0; i < 4; ++i) {
        diag_cfg.site[0][i + 1] = { diag_mvs[i], diag_mvs[i].row * stride +
                                                     diag_mvs[i].col };
      }
      diag_cfg.searches_per_step[0] = 4;
      diag_cfg.radius[0] = 1;
      diag_cfg.num_search_steps = 1;
      diag_cfg.stride = stride;
      FULLPEL_MOTION_SEARCH_PARAMS diag_ms = ms;
      diag_ms.search_sites = &diag_cfg;

      // Test uniform 4095 (lane 0 wins) and a -8 drop at the pixel read only by
      // lane 1 (1, 1) on its tail-fold row (forces lane 1 to win while 15/16
      // columns stay at exact 4095).
      const int unique_idx = (margin + h - 1) * stride + (margin + w);
      for (int drop_lane1 = 0; drop_lane1 <= 1; ++drop_lane1) {
        ref[unique_idx] = static_cast<uint16_t>(drop_lane1 ? 4087 : 4095);
        FULLPEL_MV best_c = { 0, 0 }, best_avx2 = { 0, 0 };
        int num00_c = 0, num00_avx2 = 0;
        const int sad_c = av1_diamond_search_sad_c(
            { 0, 0 }, UINT_MAX, &diag_ms, 1, &num00_c, &best_c, nullptr);
        int sad_avx2 = 0;
        API_REGISTER_STATE_CHECK(sad_avx2 = av1_diamond_search_sad_avx2(
                                     { 0, 0 }, UINT_MAX, &diag_ms, 1,
                                     &num00_avx2, &best_avx2, nullptr));
        const int expected_sad = ((w * h * 4095) >> 4) - drop_lane1;
        EXPECT_EQ(sad_c, expected_sad);
        EXPECT_EQ(sad_avx2, sad_c) << "drop_lane1=" << drop_lane1;
        EXPECT_EQ(best_avx2.row, drop_lane1 ? 1 : -1);
        EXPECT_EQ(best_avx2.col, drop_lane1 ? 1 : -1);
        EXPECT_EQ(best_avx2.row, best_c.row);
        EXPECT_EQ(best_avx2.col, best_c.col);
        EXPECT_EQ(num00_avx2, num00_c);
      }
      ref[unique_idx] = 4095;
    }
  }
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

#endif  // HAVE_AVX2

#if HAVE_NEON

TEST(NEON_DiamondSearchTest, AllLowBdBlockSizesAndSkipModes) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const MV_COST_TYPE cost_types[] = {
    MV_COST_ENTROPY,  MV_COST_L1_LOWRES, MV_COST_L1_MIDRES,
    MV_COST_L1_HDRES, MV_COST_NONE,
  };
  for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
    const BLOCK_SIZE bsize = static_cast<BLOCK_SIZE>(b);
    for (int is_skip = 0; is_skip <= 1; ++is_skip) {
      if (is_skip && block_size_high[bsize] < 16) continue;
      for (int c = 0; c < 5; ++c) {
        RunCase(av1_diamond_search_sad_neon, bsize, /*is_hbd=*/0, /*bd=*/8,
                is_skip, cost_types[c],
                /*pattern_kind=*/(b + c) % kNumPatterns,
                /*tight_bounds=*/false, /*null_second_best=*/(c == 1),
                /*tie_test=*/false, /*misalign=*/(b * 3 + c) & 7,
                /*tot_steps_override=*/-1, /*start_sad_override=*/0U, &rnd);
      }
      // Exercise boundary clamping (r > mv_margin) on every block size.
      RunCase(av1_diamond_search_sad_neon, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_ENTROPY, /*pattern_kind=*/0,
              /*tight_bounds=*/true, /*null_second_best=*/false,
              /*tie_test=*/false, /*misalign=*/(b + 5) & 7,
              /*tot_steps_override=*/-1, /*start_sad_override=*/0U, &rnd);
    }
  }
}

TEST(NEON_DiamondSearchTest, TieBreakingAndEdgeCases) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kEdgePattern = kNumPatterns - 1;
  const BLOCK_SIZE sizes[] = {
    BLOCK_4X4,   BLOCK_8X8,   BLOCK_16X8,  BLOCK_16X16,
    BLOCK_16X32, BLOCK_32X32, BLOCK_64X64, BLOCK_128X128,
  };
  for (BLOCK_SIZE bsize : sizes) {
    const int max_skip = block_size_high[bsize] >= 16 ? 1 : 0;
    for (int is_skip = 0; is_skip <= max_skip; ++is_skip) {
      // Exact tie-breaking across all 4 lanes (lowest lane index wins).
      RunCase(av1_diamond_search_sad_neon, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_NONE, /*pattern_kind=*/0,
              /*tight_bounds=*/false, /*null_second_best=*/false,
              /*tie_test=*/true, /*misalign=*/3, /*tot_steps_override=*/-1,
              /*start_sad_override=*/0U, &rnd);
      // UINT_MAX and INT_MAX initial SADs + tot_steps == 0.
      RunCase(av1_diamond_search_sad_neon, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_ENTROPY, /*pattern_kind=*/kEdgePattern,
              /*tight_bounds=*/false, /*null_second_best=*/true,
              /*tie_test=*/false, /*misalign=*/5, /*tot_steps_override=*/-1,
              UINT_MAX, &rnd);
      RunCase(av1_diamond_search_sad_neon, bsize, /*is_hbd=*/0, /*bd=*/8,
              is_skip, MV_COST_ENTROPY, /*pattern_kind=*/0,
              /*tight_bounds=*/false, /*null_second_best=*/false,
              /*tie_test=*/false, /*misalign=*/1, /*tot_steps_override=*/0,
              static_cast<unsigned int>(INT_MAX), &rnd);
    }
  }
}

TEST(NEON_DiamondSearchTest, CustomSdx4dfFallsBackToC) {
  const int stride = 64;
  std::vector<uint8_t> src(stride * 32, 40);
  std::vector<uint8_t> ref(stride * 80, 90);
  struct buf_2d src_buf = {};
  src_buf.buf = src.data();
  src_buf.stride = stride;
  struct buf_2d ref_buf = {};
  ref_buf.buf = ref.data() + 24 * stride + 24;
  ref_buf.stride = stride;
  search_site_config cfg = {};
  av1_init_motion_compensation[DIAMOND](&cfg, stride, 0);
  g_oracle_cfg = { 16, 16, 0, 8, 0 };
  aom_variance_fn_ptr_t vfp = {};
  vfp.sdf = OracleSdf;
  vfp.sdx4df = OracleSdx4df;
  vfp.sdsf = OracleSdsf;
  vfp.sdsx4df = OracleSdsx4df;

  FULLPEL_MOTION_SEARCH_PARAMS ms = {};
  ms.bsize = BLOCK_16X16;
  ms.is_hbd = 0;
  ms.bit_depth = 8;
  ms.vfp = &vfp;
  ms.ms_buffers.src = &src_buf;
  ms.ms_buffers.ref = &ref_buf;
  ms.search_sites = &cfg;
  ms.sdf = CustomSdf;
  ms.sdx4df = CustomSdx4df;
  ms.mv_limits = { -16, 16, -16, 16 };
  ms.mv_cost_params.mv_cost_type = MV_COST_NONE;

  FULLPEL_MV best_c = { 0, 0 }, best_neon = { 0, 0 };
  int num00_c = 0, num00_neon = 0;
  const int sad_c = av1_diamond_search_sad_c({ 0, 0 }, 999999U, &ms, 3,
                                             &num00_c, &best_c, nullptr);
  g_oracle_cfg.custom_calls = 0;
  int sad_neon = 0;
  API_REGISTER_STATE_CHECK(
      sad_neon = av1_diamond_search_sad_neon({ 0, 0 }, 999999U, &ms, 3,
                                             &num00_neon, &best_neon, nullptr));
  EXPECT_GT(g_oracle_cfg.custom_calls, 0);
  EXPECT_EQ(sad_neon, sad_c);
  EXPECT_EQ(best_neon.row, best_c.row);
  EXPECT_EQ(best_neon.col, best_c.col);
  EXPECT_EQ(num00_neon, num00_c);
}

TEST(NEON_DiamondSearchTest, LowBdExtremeContrast) {
  // Verify 0 vs 255 pixel differences do not overflow 16-bit lane sums in
  // 16xN/32xN/64xN/128xN strips, including r == 1 diagonal skip-overlap.
  struct Case {
    BLOCK_SIZE bsize;
    int is_skip;
  };
  const Case kCases[] = {
    { BLOCK_16X16, 1 },   { BLOCK_16X32, 1 },  { BLOCK_16X64, 0 },
    { BLOCK_16X64, 1 },   { BLOCK_32X64, 0 },  { BLOCK_32X64, 1 },
    { BLOCK_64X128, 0 },  { BLOCK_64X128, 1 }, { BLOCK_128X128, 0 },
    { BLOCK_128X128, 1 },
  };
  const int margin = 32;
  const int stride = 128 + 2 * margin;
  std::vector<uint8_t> src(stride * 128, 0);
  std::vector<uint8_t> ref(stride * (128 + 2 * margin), 255);
  struct buf_2d src_buf = {};
  src_buf.buf = src.data();
  src_buf.stride = stride;
  struct buf_2d ref_buf = {};
  ref_buf.buf = ref.data() + margin * stride + margin;
  ref_buf.stride = stride;

  search_site_config cfg = {};
  av1_init_motion_compensation[DIAMOND](&cfg, stride, 0);
  aom_variance_fn_ptr_t vfp = {};
  vfp.sdf = OracleSdf;
  vfp.sdx4df = OracleSdx4df;
  vfp.sdsf = OracleSdsf;
  vfp.sdsx4df = OracleSdsx4df;

  for (const Case &tc : kCases) {
    const int w = block_size_wide[tc.bsize];
    const int h = block_size_high[tc.bsize];
    g_oracle_cfg = { w, h, 0, 8, 0 };

    FULLPEL_MOTION_SEARCH_PARAMS ms = {};
    ms.bsize = tc.bsize;
    ms.is_hbd = 0;
    ms.bit_depth = 8;
    ms.vfp = &vfp;
    ms.ms_buffers.src = &src_buf;
    ms.ms_buffers.ref = &ref_buf;
    ms.search_sites = &cfg;
    ms.sdf = tc.is_skip ? vfp.sdsf : vfp.sdf;
    ms.sdx4df = tc.is_skip ? vfp.sdsx4df : vfp.sdx4df;
    ms.mv_limits = { -(margin - 2), margin - 2, -(margin - 2), margin - 2 };
    ms.mv_cost_params.mv_cost_type = MV_COST_NONE;

    for (int plant_match = 0; plant_match <= 1; ++plant_match) {
      if (plant_match) {
        for (int r = 0; r < h; ++r) {
          std::fill_n(&ref[(margin - 1 + r) * stride + margin], w,
                      static_cast<uint8_t>(0));
        }
      }
      const unsigned int start_sad =
          plant_match ? OracleSad1d(src_buf.buf, src_buf.stride, ref_buf.buf,
                                    ref_buf.stride, tc.is_skip) +
                            1U
                      : UINT_MAX;
      FULLPEL_MV best_c = { 0, 0 }, best_neon = { 0, 0 };
      int num00_c = 0, num00_neon = 0;
      const int sad_c = av1_diamond_search_sad_c({ 0, 0 }, start_sad, &ms, 4,
                                                 &num00_c, &best_c, nullptr);
      int sad_neon = 0;
      API_REGISTER_STATE_CHECK(
          sad_neon = av1_diamond_search_sad_neon(
              { 0, 0 }, start_sad, &ms, 4, &num00_neon, &best_neon, nullptr));
      if (!plant_match) {
        EXPECT_EQ(sad_c, w * h * 255);
      } else {
        EXPECT_EQ(sad_c, 0);
        EXPECT_EQ(best_c.row, -1);
        EXPECT_EQ(best_c.col, 0);
      }
      EXPECT_EQ(sad_neon, sad_c)
          << "bsize=" << tc.bsize << " skip=" << tc.is_skip
          << " plant=" << plant_match;
      EXPECT_EQ(best_neon.row, best_c.row);
      EXPECT_EQ(best_neon.col, best_c.col);
      EXPECT_EQ(num00_neon, num00_c);
      if (plant_match) {
        for (int r = 0; r < h; ++r) {
          std::fill_n(&ref[(margin - 1 + r) * stride + margin], w,
                      static_cast<uint8_t>(255));
        }
      }
    }

    // Directly exercise r == 1 diagonal skip-overlap (o3 - o0 == rs &&
    // o1 - o2 == rs) on 16x16, 16x32, 16x64, 32x64, and 64x128 skip searches
    // (128x128 takes the general strip path), testing both lane 1 and lane 3
    // lagged-row winners.
    if (tc.is_skip == 1) {
      search_site_config diag_cfg = {};
      const FULLPEL_MV diag_mvs[4] = {
        { -1, -1 }, { 1, 1 }, { -1, 1 }, { 1, -1 }
      };
      for (int i = 0; i < 4; ++i) {
        diag_cfg.site[0][i + 1] = { diag_mvs[i], diag_mvs[i].row * stride +
                                                     diag_mvs[i].col };
      }
      diag_cfg.searches_per_step[0] = 4;
      diag_cfg.radius[0] = 1;
      diag_cfg.num_search_steps = 1;
      diag_cfg.stride = stride;
      FULLPEL_MOTION_SEARCH_PARAMS diag_ms = ms;
      diag_ms.search_sites = &diag_cfg;

      // mode 0: tie (lane 0 wins); mode 1: drop lane 1; mode 2: drop lane 3.
      const int lane1_idx = (margin + h - 1) * stride + (margin + w);
      const int lane3_idx = (margin + h - 1) * stride + (margin - 1);
      for (int mode = 0; mode <= 2; ++mode) {
        ref[lane1_idx] = static_cast<uint8_t>(mode == 1 ? 254 : 255);
        ref[lane3_idx] = static_cast<uint8_t>(mode == 2 ? 254 : 255);
        FULLPEL_MV best_c = { 0, 0 }, best_neon = { 0, 0 };
        int num00_c = 0, num00_neon = 0;
        const int sad_c = av1_diamond_search_sad_c(
            { 0, 0 }, UINT_MAX, &diag_ms, 1, &num00_c, &best_c, nullptr);
        int sad_neon = 0;
        API_REGISTER_STATE_CHECK(sad_neon = av1_diamond_search_sad_neon(
                                     { 0, 0 }, UINT_MAX, &diag_ms, 1,
                                     &num00_neon, &best_neon, nullptr));
        const int expected_sad = (w * h * 255) - (mode != 0 ? 2 : 0);
        const int exp_row = mode == 0 ? -1 : 1;
        const int exp_col = mode == 1 ? 1 : -1;
        EXPECT_EQ(sad_c, expected_sad);
        EXPECT_EQ(sad_neon, sad_c) << "bsize=" << tc.bsize << " mode=" << mode;
        EXPECT_EQ(best_neon.row, exp_row);
        EXPECT_EQ(best_neon.col, exp_col);
        EXPECT_EQ(best_neon.row, best_c.row);
        EXPECT_EQ(best_neon.col, best_c.col);
        EXPECT_EQ(num00_neon, num00_c);
      }
      ref[lane1_idx] = 255;
      ref[lane3_idx] = 255;
    }
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
TEST(NEON_DiamondSearchTest, AllHighBdBlockSizesAndBitDepths) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const int bds[] = { 8, 10, 12 };
  const MV_COST_TYPE cost_types[] = {
    MV_COST_ENTROPY,
    MV_COST_L1_LOWRES,
    MV_COST_L1_HDRES,
    MV_COST_NONE,
  };
  for (int bd : bds) {
    for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
      const BLOCK_SIZE bsize = static_cast<BLOCK_SIZE>(b);
      for (int is_skip = 0; is_skip <= 1; ++is_skip) {
        if (is_skip && block_size_high[bsize] < 16) continue;
        for (int c = 0; c < 4; ++c) {
          RunCase(av1_diamond_search_sad_neon, bsize, /*is_hbd=*/1, bd, is_skip,
                  cost_types[c], /*pattern_kind=*/(b + bd + c) % kNumPatterns,
                  /*tight_bounds=*/(c == 3), /*null_second_best=*/(c == 2),
                  /*tie_test=*/false, /*misalign=*/(b + bd) & 7,
                  /*tot_steps_override=*/-1, /*start_sad_override=*/0U, &rnd);
        }
      }
    }
  }
}

TEST(NEON_DiamondSearchTest, HighBdExtremeContrast12Bit) {
  // Verify 0 vs 4095 pixel differences do not overflow 16-bit/32-bit HBD lanes,
  // including 4x4/8x8/16x8 and 16xN/32xN/64xN/128xN overflow strips.
  struct Case {
    BLOCK_SIZE bsize;
    int is_skip;
  };
  const Case kCases[] = {
    { BLOCK_4X4, 0 },   { BLOCK_8X8, 0 },    { BLOCK_16X8, 0 },
    { BLOCK_16X16, 0 }, { BLOCK_16X16, 1 },  { BLOCK_16X32, 1 },
    { BLOCK_16X64, 0 }, { BLOCK_16X64, 1 },  { BLOCK_32X32, 0 },
    { BLOCK_64X64, 0 }, { BLOCK_64X128, 0 }, { BLOCK_128X128, 0 },
  };
  const int margin = 32;
  const int stride = 128 + 2 * margin;
  std::vector<uint16_t> src(stride * 128, 0);
  std::vector<uint16_t> ref(stride * (128 + 2 * margin), 4095);
  struct buf_2d src_buf = {};
  src_buf.buf = CONVERT_TO_BYTEPTR(src.data());
  src_buf.stride = stride;
  struct buf_2d ref_buf = {};
  ref_buf.buf = CONVERT_TO_BYTEPTR(ref.data() + margin * stride + margin);
  ref_buf.stride = stride;

  search_site_config cfg = {};
  av1_init_motion_compensation[DIAMOND](&cfg, stride, 0);
  aom_variance_fn_ptr_t vfp = {};
  vfp.sdf = OracleSdf;
  vfp.sdx4df = OracleSdx4df;
  vfp.sdsf = OracleSdsf;
  vfp.sdsx4df = OracleSdsx4df;

  for (const Case &tc : kCases) {
    const int w = block_size_wide[tc.bsize];
    const int h = block_size_high[tc.bsize];
    g_oracle_cfg = { w, h, 1, 12, 0 };

    FULLPEL_MOTION_SEARCH_PARAMS ms = {};
    ms.bsize = tc.bsize;
    ms.is_hbd = 1;
    ms.bit_depth = 12;
    ms.vfp = &vfp;
    ms.ms_buffers.src = &src_buf;
    ms.ms_buffers.ref = &ref_buf;
    ms.search_sites = &cfg;
    ms.sdf = tc.is_skip ? vfp.sdsf : vfp.sdf;
    ms.sdx4df = tc.is_skip ? vfp.sdsx4df : vfp.sdx4df;
    ms.mv_limits = { -(margin - 2), margin - 2, -(margin - 2), margin - 2 };
    ms.mv_cost_params.mv_cost_type = MV_COST_NONE;

    for (int plant_match = 0; plant_match <= 1; ++plant_match) {
      if (plant_match) {
        for (int r = 0; r < h; ++r) {
          std::fill_n(&ref[(margin - 1 + r) * stride + margin], w,
                      static_cast<uint16_t>(0));
        }
      }
      const unsigned int start_sad =
          plant_match ? OracleSad1d(src_buf.buf, src_buf.stride, ref_buf.buf,
                                    ref_buf.stride, tc.is_skip) +
                            1U
                      : UINT_MAX;
      FULLPEL_MV best_c = { 0, 0 }, best_neon = { 0, 0 };
      int num00_c = 0, num00_neon = 0;
      const int sad_c = av1_diamond_search_sad_c({ 0, 0 }, start_sad, &ms, 4,
                                                 &num00_c, &best_c, nullptr);
      int sad_neon = 0;
      API_REGISTER_STATE_CHECK(
          sad_neon = av1_diamond_search_sad_neon(
              { 0, 0 }, start_sad, &ms, 4, &num00_neon, &best_neon, nullptr));
      if (!plant_match) {
        EXPECT_EQ(sad_c, (w * h * 4095) >> 4);
      } else {
        EXPECT_EQ(sad_c, 0);
        EXPECT_EQ(best_c.row, -1);
        EXPECT_EQ(best_c.col, 0);
      }
      EXPECT_EQ(sad_neon, sad_c)
          << "bsize=" << tc.bsize << " skip=" << tc.is_skip
          << " plant=" << plant_match;
      EXPECT_EQ(best_neon.row, best_c.row);
      EXPECT_EQ(best_neon.col, best_c.col);
      EXPECT_EQ(num00_neon, num00_c);
      if (plant_match) {
        for (int r = 0; r < h; ++r) {
          std::fill_n(&ref[(margin - 1 + r) * stride + margin], w,
                      static_cast<uint16_t>(4095));
        }
      }
    }

    // Directly exercise r == 1 diagonal skip-overlap (o3 - o0 == rs &&
    // o1 - o2 == rs) on 16x16 (16x8), 16x32 (16x16), and 16x64 (16x32) skip.
    if (w == 16 && tc.is_skip == 1) {
      search_site_config diag_cfg = {};
      const FULLPEL_MV diag_mvs[4] = {
        { -1, -1 }, { 1, 1 }, { -1, 1 }, { 1, -1 }
      };
      for (int i = 0; i < 4; ++i) {
        diag_cfg.site[0][i + 1] = { diag_mvs[i], diag_mvs[i].row * stride +
                                                     diag_mvs[i].col };
      }
      diag_cfg.searches_per_step[0] = 4;
      diag_cfg.radius[0] = 1;
      diag_cfg.num_search_steps = 1;
      diag_cfg.stride = stride;
      FULLPEL_MOTION_SEARCH_PARAMS diag_ms = ms;
      diag_ms.search_sites = &diag_cfg;

      // mode 0: tie (lane 0 wins); mode 1: drop lane 1; mode 2: drop lane 3.
      const int lane1_idx = (margin + h - 1) * stride + (margin + w);
      const int lane3_idx = (margin + h - 1) * stride + (margin - 1);
      for (int mode = 0; mode <= 2; ++mode) {
        ref[lane1_idx] = static_cast<uint16_t>(mode == 1 ? 4087 : 4095);
        ref[lane3_idx] = static_cast<uint16_t>(mode == 2 ? 4087 : 4095);
        FULLPEL_MV best_c = { 0, 0 }, best_neon = { 0, 0 };
        int num00_c = 0, num00_neon = 0;
        const int sad_c = av1_diamond_search_sad_c(
            { 0, 0 }, UINT_MAX, &diag_ms, 1, &num00_c, &best_c, nullptr);
        int sad_neon = 0;
        API_REGISTER_STATE_CHECK(sad_neon = av1_diamond_search_sad_neon(
                                     { 0, 0 }, UINT_MAX, &diag_ms, 1,
                                     &num00_neon, &best_neon, nullptr));
        const int expected_sad = ((w * h * 4095) >> 4) - (mode != 0 ? 1 : 0);
        const int exp_row = mode == 0 ? -1 : 1;
        const int exp_col = mode == 1 ? 1 : -1;
        EXPECT_EQ(sad_c, expected_sad);
        EXPECT_EQ(sad_neon, sad_c) << "bsize=" << tc.bsize << " mode=" << mode;
        EXPECT_EQ(best_neon.row, exp_row);
        EXPECT_EQ(best_neon.col, exp_col);
        EXPECT_EQ(best_neon.row, best_c.row);
        EXPECT_EQ(best_neon.col, best_c.col);
        EXPECT_EQ(num00_neon, num00_c);
      }
      ref[lane1_idx] = 4095;
      ref[lane3_idx] = 4095;
    }
  }
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

TEST(NEON_DiamondSearchTest, DISABLED_Speed) {
  // Benchmark NEON vs C (using real RTCD vfp->sdx4df / sdsx4df pointers) across
  // representative block sizes and skip modes.
  struct SpeedCase {
    BLOCK_SIZE bsize;
    int is_skip;
    const char *label;
    aom_sad_fn_t sdf;
    aom_sad_multi_d_fn_t sdx4df;
    aom_sad_fn_t sdsf;
    aom_sad_multi_d_fn_t sdsx4df;
  };
  const SpeedCase kCases[] = {
    { BLOCK_4X4, 0, "4x4", aom_sad4x4, aom_sad4x4x4d, nullptr, nullptr },
    { BLOCK_8X8, 0, "8x8", aom_sad8x8, aom_sad8x8x4d, nullptr, nullptr },
    { BLOCK_16X8, 0, "16x8", aom_sad16x8, aom_sad16x8x4d, nullptr, nullptr },
    { BLOCK_16X16, 0, "16x16", aom_sad16x16, aom_sad16x16x4d,
      aom_sad_skip_16x16, aom_sad_skip_16x16x4d },
    { BLOCK_16X16, 1, "16x16_skip", aom_sad16x16, aom_sad16x16x4d,
      aom_sad_skip_16x16, aom_sad_skip_16x16x4d },
    { BLOCK_32X32, 0, "32x32", aom_sad32x32, aom_sad32x32x4d,
      aom_sad_skip_32x32, aom_sad_skip_32x32x4d },
    { BLOCK_32X32, 1, "32x32_skip", aom_sad32x32, aom_sad32x32x4d,
      aom_sad_skip_32x32, aom_sad_skip_32x32x4d },
    { BLOCK_64X64, 0, "64x64", aom_sad64x64, aom_sad64x64x4d,
      aom_sad_skip_64x64, aom_sad_skip_64x64x4d },
    { BLOCK_64X64, 1, "64x64_skip", aom_sad64x64, aom_sad64x64x4d,
      aom_sad_skip_64x64, aom_sad_skip_64x64x4d },
    { BLOCK_128X128, 0, "128x128", aom_sad128x128, aom_sad128x128x4d,
      aom_sad_skip_128x128, aom_sad_skip_128x128x4d },
    { BLOCK_128X128, 1, "128x128_skip", aom_sad128x128, aom_sad128x128x4d,
      aom_sad_skip_128x128, aom_sad_skip_128x128x4d },
  };
  const int margin = 64;
  const int stride = 128 + 2 * margin;
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  std::vector<uint8_t> src(stride * 128);
  std::vector<uint8_t> ref(stride * (128 + 2 * margin));
  for (uint8_t &v : src) v = rnd.Rand8();
  for (uint8_t &v : ref) v = rnd.Rand8();
  struct buf_2d src_buf = {};
  src_buf.buf = src.data();
  src_buf.stride = stride;
  struct buf_2d ref_buf = {};
  ref_buf.buf = ref.data() + margin * stride + margin;
  ref_buf.stride = stride;
  search_site_config cfg = {};
  av1_init_motion_compensation[DIAMOND](&cfg, stride, 0);

  int mvjcost[MV_JOINTS] = { 100, 200, 200, 300 };
  std::vector<int> mvcost_storage(2 * MV_VALS, 0);
  int *mvcost[2] = { &mvcost_storage[MV_MAX],
                     &mvcost_storage[MV_VALS + MV_MAX] };
  for (int i = -MV_MAX; i <= MV_MAX; ++i) {
    mvcost[0][i] = std::abs(i) * 4;
    mvcost[1][i] = std::abs(i) * 4;
  }

  for (const SpeedCase &tc : kCases) {
    aom_variance_fn_ptr_t vfp = {};
    vfp.sdf = tc.sdf;
    vfp.sdx4df = tc.sdx4df;
    vfp.sdsf = tc.sdsf;
    vfp.sdsx4df = tc.sdsx4df;
    FULLPEL_MOTION_SEARCH_PARAMS ms = {};
    ms.bsize = tc.bsize;
    ms.is_hbd = 0;
    ms.bit_depth = 8;
    ms.vfp = &vfp;
    ms.ms_buffers.src = &src_buf;
    ms.ms_buffers.ref = &ref_buf;
    ms.search_sites = &cfg;
    ms.sdf = tc.is_skip ? vfp.sdsf : vfp.sdf;
    ms.sdx4df = tc.is_skip ? vfp.sdsx4df : vfp.sdx4df;
    ms.mv_limits = { -(margin - 4), margin - 4, -(margin - 4), margin - 4 };
    ms.mv_cost_params.mv_cost_type = MV_COST_ENTROPY;
    ms.mv_cost_params.mvjcost = mvjcost;
    ms.mv_cost_params.mvcost[0] = mvcost[0];
    ms.mv_cost_params.mvcost[1] = mvcost[1];
    ms.mv_cost_params.sad_per_bit = 16;

    const int kIters = 4096;
    const unsigned int start_sad =
        ms.sdf(src_buf.buf, src_buf.stride, ref_buf.buf, ref_buf.stride);
    FULLPEL_MV best_mv = { 0, 0 };
    int num00 = 0;
    aom_usec_timer timer_c;
    aom_usec_timer_start(&timer_c);
    for (int i = 0; i < kIters; ++i) {
      av1_diamond_search_sad_c({ 0, 0 }, start_sad, &ms, 6, &num00, &best_mv,
                               nullptr);
    }
    aom_usec_timer_mark(&timer_c);
    const int64_t time_c = aom_usec_timer_elapsed(&timer_c);

    aom_usec_timer timer_neon;
    aom_usec_timer_start(&timer_neon);
    for (int i = 0; i < kIters; ++i) {
      av1_diamond_search_sad_neon({ 0, 0 }, start_sad, &ms, 6, &num00, &best_mv,
                                  nullptr);
    }
    aom_usec_timer_mark(&timer_neon);
    const int64_t time_neon = aom_usec_timer_elapsed(&timer_neon);
    printf("[NEON_DiamondSearch %12s] C=%lld us, NEON=%lld us (%.2fx)\n",
           tc.label, static_cast<long long>(time_c),
           static_cast<long long>(time_neon),
           time_neon > 0 ? static_cast<double>(time_c) / time_neon : 0.0);
  }
}

#endif  // HAVE_NEON

}  // namespace

#endif  // CONFIG_AV1_ENCODER
