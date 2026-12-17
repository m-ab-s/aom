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
#include <cstring>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#if HAVE_AVX2
#include "aom_ports/x86.h"
#endif
#include "av1/common/mv.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/mcomp.h"
#include "av1/encoder/mcomp_structs.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"

#if CONFIG_AV1_ENCODER

namespace {

using ::libaom_test::ACMRandom;

struct MvCostTables {
  int mvjcost[4];
  std::vector<int> mvr_storage;
  std::vector<int> mvc_storage;
  int *mvcost[2];

  void Init(ACMRandom *rnd, bool flat_zero = false) {
    constexpr int kHalf = MV_MAX;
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

void InitSearchBuffers(ACMRandom *rnd, bool flat, int ref_stride,
                       std::vector<uint8_t> *src, std::vector<uint8_t> *ref,
                       struct buf_2d *ref_buf) {
  std::fill(src->begin(), src->end(), flat ? 42 : 0);
  std::fill(ref->begin(), ref->end(), flat ? 42 : 0);
  if (!flat) {
    for (size_t i = 0; i < src->size(); ++i) (*src)[i] = rnd->Rand8();
    for (size_t i = 0; i < ref->size(); ++i) (*ref)[i] = rnd->Rand8();
    const int mr = static_cast<int>(rnd->Rand8() % 17) - 8;
    const int mc = static_cast<int>(rnd->Rand8() % 17) - 8;
    for (int r = 0; r < 16; ++r) {
      for (int c = 0; c < 16; ++c) {
        const int v = std::clamp(
            static_cast<int>((*src)[r * 64 + c]) + (rnd->Rand8() % 11) - 5, 0,
            255);
        ref_buf->buf[(r + mr) * ref_stride + (c + mc)] =
            static_cast<uint8_t>(v);
      }
    }
  }
}

void SetupVarianceFnPtrs(aom_variance_fn_ptr_t *vfp) {
  *vfp = {};
  vfp->sdf = aom_sad16x16;
  vfp->sdx4df = aom_sad16x16x4d;
  vfp->sdx3df = aom_sad16x16x3d;
  vfp->sdsf = aom_sad_skip_16x16;
  vfp->sdsx4df = aom_sad_skip_16x16x4d;
  vfp->sdaf = aom_sad16x16_avg;
  vfp->vf = aom_variance16x16;
  vfp->svaf = aom_sub_pixel_avg_variance16x16;
  vfp->msdf = aom_masked_sad16x16;
  vfp->msvf = aom_masked_sub_pixel_variance16x16;
}

TEST(FullPixelDiamondDispatchTest, RtcdDispatchMatchesCReference) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kMargin = 48;
  constexpr int kStride = 160;
  std::vector<uint8_t> src(16 * 64);
  std::vector<uint8_t> ref((16 + 2 * kMargin) * kStride);
  struct buf_2d src_buf = { src.data(), nullptr, 16, 16, 64 };
  struct buf_2d ref_buf = { ref.data() + kMargin * kStride + kMargin, nullptr,
                            16, 16, kStride };

  aom_variance_fn_ptr_t vfp;
  SetupVarianceFnPtrs(&vfp);

  search_site_config fpf_cfg = {};
  av1_init_motion_fpf(&fpf_cfg, kStride);

  for (int trial = 0; trial < 20; ++trial) {
    const bool flat = (trial % 4 == 0);
    InitSearchBuffers(&rnd, flat, kStride, &src, &ref, &ref_buf);
    MvCostTables costs;
    costs.Init(&rnd, flat);

    MV ref_mv = {
      static_cast<int16_t>((static_cast<int>(rnd.Rand8() % 17) - 8) * 8),
      static_cast<int16_t>((static_cast<int>(rnd.Rand8() % 17) - 8) * 8),
    };
    FULLPEL_MOTION_SEARCH_PARAMS ms = {};
    ms.bsize = BLOCK_16X16;
    ms.vfp = &vfp;
    ms.ms_buffers.src = &src_buf;
    ms.ms_buffers.ref = &ref_buf;
    ms.force_mesh_thresh = INT_MAX;
    ms.search_method = DIAMOND;
    ms.search_sites = &fpf_cfg;
    const int is_skip = trial & 1;
    ms.sdf = is_skip ? vfp.sdsf : vfp.sdf;
    ms.sdx4df = is_skip ? vfp.sdsx4df : vfp.sdx4df;
    ms.sdx3df = is_skip ? vfp.sdsx4df : vfp.sdx3df;
    const int lim_m = (trial % 5 == 0) ? 2 : (kMargin - 4);
    ms.mv_limits = { -lim_m, lim_m, -lim_m, lim_m };
    ms.mv_cost_params.ref_mv = &ref_mv;
    ms.mv_cost_params.full_ref_mv = {
      static_cast<int16_t>(ref_mv.row / 8),
      static_cast<int16_t>(ref_mv.col / 8),
    };
    ms.mv_cost_params.mv_cost_type =
        is_skip ? MV_COST_L1_MIDRES : MV_COST_ENTROPY;
    ms.mv_cost_params.mvjcost = costs.mvjcost;
    ms.mv_cost_params.mvcost[0] = costs.mvcost[0];
    ms.mv_cost_params.mvcost[1] = costs.mvcost[1];
    ms.mv_cost_params.sad_per_bit = 1 + (rnd.Rand8() & 31);
    ms.mv_cost_params.error_per_bit = 1 + (rnd.Rand8() & 63);

    const int step_param = trial % fpf_cfg.num_search_steps;
    const FULLPEL_MV start_mv = {
      static_cast<int16_t>(static_cast<int>(rnd.Rand8() % 9) - 4),
      static_cast<int16_t>(static_cast<int>(rnd.Rand8() % 9) - 4),
    };

    FULLPEL_MV best_rtcd = { 0, 0 };
    FULLPEL_MV sec_rtcd = { 7, -5 };
    FULLPEL_MV_STATS st_rtcd = {};
    int sme_rtcd = 0;
    API_REGISTER_STATE_CHECK(
        sme_rtcd = av1_full_pixel_diamond(start_mv, &ms, step_param, &best_rtcd,
                                          &st_rtcd, &sec_rtcd));

    FULLPEL_MV best_c = { 0, 0 };
    FULLPEL_MV sec_c = { 7, -5 };
    FULLPEL_MV_STATS st_c = {};
    const int sme_c = av1_full_pixel_diamond_c(start_mv, &ms, step_param,
                                               &best_c, &st_c, &sec_c);

    ASSERT_EQ(sme_rtcd, sme_c) << "trial=" << trial;
    ASSERT_EQ(best_rtcd.row, best_c.row) << "trial=" << trial;
    ASSERT_EQ(best_rtcd.col, best_c.col) << "trial=" << trial;
    ASSERT_EQ(st_rtcd.distortion, st_c.distortion) << "trial=" << trial;
    ASSERT_EQ(st_rtcd.sse, st_c.sse) << "trial=" << trial;
    ASSERT_EQ(st_rtcd.err_cost, st_c.err_cost) << "trial=" << trial;
    ASSERT_EQ(sec_rtcd.row, sec_c.row) << "trial=" << trial;
    ASSERT_EQ(sec_rtcd.col, sec_c.col) << "trial=" << trial;
  }
}

#if HAVE_AVX2

int g_custom_calls = 0;

unsigned int CustomSdf(const uint8_t *src, int src_stride, const uint8_t *ref,
                       int ref_stride) {
  ++g_custom_calls;
  return aom_sad16x16(src, src_stride, ref, ref_stride) + 7U;
}

void CustomSdx4df(const uint8_t *src, int src_stride,
                  const uint8_t *const ref[4], int ref_stride,
                  uint32_t res[4]) {
  ++g_custom_calls;
  aom_sad16x16x4d(src, src_stride, ref, ref_stride, res);
  for (int k = 0; k < 4; ++k) res[k] += 7U;
}

TEST(AVX2_FullPixelDiamondTest, MatchesCReference) {
  if (!(x86_simd_caps() & HAS_AVX2)) {
    GTEST_SKIP() << "AVX2 not supported on this CPU";
  }
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kMargin = 48;
  constexpr int kStride = 160;
  std::vector<uint8_t> src(16 * 64);
  std::vector<uint8_t> ref((16 + 2 * kMargin) * kStride);
  struct buf_2d src_buf = { src.data(), nullptr, 16, 16, 64 };
  struct buf_2d ref_buf = { ref.data() + kMargin * kStride + kMargin, nullptr,
                            16, 16, kStride };

  aom_variance_fn_ptr_t vfp;
  SetupVarianceFnPtrs(&vfp);

  search_site_config cfgs[NUM_DISTINCT_SEARCH_METHODS];
  std::memset(cfgs, 0, sizeof(cfgs));
  av1_refresh_search_site_config(cfgs, DIAMOND, kStride);
  av1_refresh_search_site_config(cfgs, CLAMPED_DIAMOND, kStride);
  av1_refresh_search_site_config(cfgs, NSTEP, kStride);
  av1_refresh_search_site_config(cfgs, NSTEP_8PT, kStride);
  search_site_config fpf_cfg = {};
  av1_init_motion_fpf(&fpf_cfg, kStride);

  const SEARCH_METHODS methods[] = { DIAMOND, CLAMPED_DIAMOND, NSTEP,
                                     NSTEP_8PT };
  const MV_COST_TYPE cost_types[] = { MV_COST_ENTROPY, MV_COST_NONE,
                                      MV_COST_L1_LOWRES, MV_COST_L1_MIDRES,
                                      MV_COST_L1_HDRES };

  int trial = 0;
  for (int flat_i = 0; flat_i < 2; ++flat_i) {
    const bool flat = (flat_i != 0);
    for (int use_fpf = 0; use_fpf < 2; ++use_fpf) {
      const int num_methods = use_fpf ? 1 : 4;
      for (int m_idx = 0; m_idx < num_methods; ++m_idx) {
        const SEARCH_METHODS method = methods[m_idx];
        for (int is_skip = 0; is_skip < 2; ++is_skip) {
          const int num_cts = is_skip ? 5 : 1;
          for (int ct_idx = 0; ct_idx < num_cts; ++ct_idx) {
            for (int edge = 0; edge < 2; ++edge) {
              ++trial;
              InitSearchBuffers(&rnd, flat, kStride, &src, &ref, &ref_buf);
              MvCostTables costs;
              costs.Init(&rnd, flat);

              const MV_COST_TYPE ct =
                  is_skip ? cost_types[ct_idx]
                          : static_cast<MV_COST_TYPE>(MV_COST_ENTROPY);
              const int ref_r_base =
                  (static_cast<int>(rnd.Rand8() % 17) - 8) * 8;
              const int ref_r_frac = (trial & 2) ? (rnd.Rand8() & 7) : 0;
              const int ref_c_base =
                  (static_cast<int>(rnd.Rand8() % 17) - 8) * 8;
              const int ref_c_frac = (trial & 4) ? (rnd.Rand8() & 7) : 0;
              MV ref_mv = {
                static_cast<int16_t>(ref_r_base + ref_r_frac),
                static_cast<int16_t>(ref_c_base + ref_c_frac),
              };

              FULLPEL_MOTION_SEARCH_PARAMS ms = {};
              ms.bsize = BLOCK_16X16;
              ms.vfp = &vfp;
              ms.ms_buffers.src = &src_buf;
              ms.ms_buffers.ref = &ref_buf;
              ms.force_mesh_thresh = INT_MAX;
              if (use_fpf) {
                ms.search_method = DIAMOND;
                ms.search_sites = &fpf_cfg;
              } else {
                av1_set_mv_search_method(&ms, cfgs, method);
              }
              ms.sdf = is_skip ? vfp.sdsf : vfp.sdf;
              ms.sdx4df = is_skip ? vfp.sdsx4df : vfp.sdx4df;
              ms.sdx3df = is_skip ? vfp.sdsx4df : vfp.sdx3df;

              const int lim_m = edge ? (trial % 5) : (kMargin - 4);
              ms.mv_limits = { -lim_m, lim_m, -lim_m, lim_m };
              ms.mv_cost_params.ref_mv =
                  (ct == MV_COST_NONE && (trial & 1)) ? nullptr : &ref_mv;
              ms.mv_cost_params.full_ref_mv = {
                static_cast<int16_t>(ref_mv.row / 8),
                static_cast<int16_t>(ref_mv.col / 8),
              };
              ms.mv_cost_params.mv_cost_type = ct;
              ms.mv_cost_params.mvjcost = costs.mvjcost;
              ms.mv_cost_params.mvcost[0] = costs.mvcost[0];
              ms.mv_cost_params.mvcost[1] = costs.mvcost[1];
              ms.mv_cost_params.sad_per_bit = 1 + (rnd.Rand8() & 31);
              ms.mv_cost_params.error_per_bit = 1 + (rnd.Rand8() & 63);

              const int max_sp = ms.search_sites->num_search_steps - 1;
              const int step_param =
                  (trial % 5 == 0) ? max_sp : (trial % (max_sp + 1));
              const FULLPEL_MV start_mv = {
                static_cast<int16_t>(static_cast<int>(rnd.Rand8() % 13) - 6),
                static_cast<int16_t>(static_cast<int>(rnd.Rand8() % 13) - 6),
              };
              const bool use_sec = (trial % 3 != 0);

              FULLPEL_MV best_a = { 0, 0 };
              FULLPEL_MV sec_a = { 7, -5 };
              FULLPEL_MV_STATS st_a = {};
              int sme_a = 0;
              API_REGISTER_STATE_CHECK(sme_a = av1_full_pixel_diamond_avx2(
                                           start_mv, &ms, step_param, &best_a,
                                           &st_a, use_sec ? &sec_a : nullptr));

              FULLPEL_MV best_c = { 0, 0 };
              FULLPEL_MV sec_c = { 7, -5 };
              FULLPEL_MV_STATS st_c = {};
              const int sme_c =
                  av1_full_pixel_diamond_c(start_mv, &ms, step_param, &best_c,
                                           &st_c, use_sec ? &sec_c : nullptr);

              ASSERT_EQ(sme_a, sme_c)
                  << "trial=" << trial << " flat=" << flat << " fpf=" << use_fpf
                  << " method=" << method << " skip=" << is_skip << " ct=" << ct
                  << " edge=" << edge;
              ASSERT_EQ(best_a.row, best_c.row) << "trial=" << trial;
              ASSERT_EQ(best_a.col, best_c.col) << "trial=" << trial;
              ASSERT_EQ(st_a.distortion, st_c.distortion) << "trial=" << trial;
              ASSERT_EQ(st_a.sse, st_c.sse) << "trial=" << trial;
              ASSERT_EQ(st_a.err_cost, st_c.err_cost) << "trial=" << trial;
              if (use_sec) {
                ASSERT_EQ(sec_a.row, sec_c.row) << "trial=" << trial;
                ASSERT_EQ(sec_a.col, sec_c.col) << "trial=" << trial;
              }
            }
          }
        }
      }
    }
  }
}

TEST(AVX2_FullPixelDiamondTest, Fallbacks) {
  if (!(x86_simd_caps() & HAS_AVX2)) {
    GTEST_SKIP() << "AVX2 not supported on this CPU";
  }
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kMargin = 24;
  constexpr int kStride = 96;
  std::vector<uint8_t> src(16 * 32, 100);
  std::vector<uint8_t> ref((16 + 2 * kMargin) * kStride, 110);
  std::vector<uint8_t> sec_pred(16 * 16, 105);
  struct buf_2d src_buf = { src.data(), nullptr, 16, 16, 32 };
  struct buf_2d ref_buf = { ref.data() + kMargin * kStride + kMargin, nullptr,
                            16, 16, kStride };
  aom_variance_fn_ptr_t vfp;
  SetupVarianceFnPtrs(&vfp);
  search_site_config fpf_cfg = {};
  av1_init_motion_fpf(&fpf_cfg, kStride);
  MvCostTables costs;
  costs.Init(&rnd);
  MV ref_mv = { 0, 0 };

  auto check_matches_c = [&](const FULLPEL_MOTION_SEARCH_PARAMS &params,
                             const char *label) {
    FULLPEL_MV best_a = { 0, 0 }, best_c = { 0, 0 };
    FULLPEL_MV sec_a = { 5, -3 }, sec_c = { 5, -3 };
    FULLPEL_MV_STATS stats_a = {}, stats_c = {};
    int sme_a = 0;
    API_REGISTER_STATE_CHECK(
        sme_a = av1_full_pixel_diamond_avx2({ 0, 0 }, &params, 2, &best_a,
                                            &stats_a, &sec_a));
    const int sme_c = av1_full_pixel_diamond_c({ 0, 0 }, &params, 2, &best_c,
                                               &stats_c, &sec_c);
    EXPECT_EQ(sme_a, sme_c) << label;
    EXPECT_EQ(best_a.row, best_c.row) << label;
    EXPECT_EQ(best_a.col, best_c.col) << label;
    EXPECT_EQ(stats_a.distortion, stats_c.distortion) << label;
    EXPECT_EQ(stats_a.sse, stats_c.sse) << label;
    EXPECT_EQ(stats_a.err_cost, stats_c.err_cost) << label;
    EXPECT_EQ(sec_a.row, sec_c.row) << label;
    EXPECT_EQ(sec_a.col, sec_c.col) << label;
  };

  FULLPEL_MOTION_SEARCH_PARAMS ms = {};
  ms.bsize = BLOCK_16X16;
  ms.vfp = &vfp;
  ms.ms_buffers.src = &src_buf;
  ms.ms_buffers.ref = &ref_buf;
  ms.search_method = DIAMOND;
  ms.search_sites = &fpf_cfg;
  ms.sdf = vfp.sdf;
  ms.sdx4df = vfp.sdx4df;
  ms.sdx3df = vfp.sdx3df;
  ms.mv_limits = { -12, 12, -12, 12 };
  ms.mv_cost_params.ref_mv = &ref_mv;
  ms.mv_cost_params.full_ref_mv = { 0, 0 };
  ms.mv_cost_params.mv_cost_type = MV_COST_ENTROPY;
  ms.mv_cost_params.mvjcost = costs.mvjcost;
  ms.mv_cost_params.mvcost[0] = costs.mvcost[0];
  ms.mv_cost_params.mvcost[1] = costs.mvcost[1];
  ms.mv_cost_params.sad_per_bit = 16;
  ms.mv_cost_params.error_per_bit = 16;

  // 1) Non-entropy MV cost on non-skip path (plus NULL mvcost[0]) falls back to
  // C.
  ms.mv_cost_params.mv_cost_type = MV_COST_L1_LOWRES;
  ms.mv_cost_params.mvcost[0] = nullptr;
  check_matches_c(ms, "non_entropy_null_mvcost0");

  // 2) Non-null second_pred falls back to C.
  ms.mv_cost_params.mv_cost_type = MV_COST_ENTROPY;
  ms.mv_cost_params.mvcost[0] = costs.mvcost[0];
  ms.ms_buffers.second_pred = sec_pred.data();
  check_matches_c(ms, "second_pred");

  // 3) Custom sdf/sdx4df falls back to C (both ms != vfp and ms == vfp != sad).
  ms.ms_buffers.second_pred = nullptr;
  ms.sdf = CustomSdf;
  ms.sdx4df = CustomSdx4df;
  g_custom_calls = 0;
  check_matches_c(ms, "custom_sdf_ms");
  EXPECT_GT(g_custom_calls, 0);

  aom_variance_fn_ptr_t vfp_custom = vfp;
  vfp_custom.sdf = CustomSdf;
  vfp_custom.sdx4df = CustomSdx4df;
  ms.vfp = &vfp_custom;
  g_custom_calls = 0;
  check_matches_c(ms, "custom_sdf_vfp");
  EXPECT_GT(g_custom_calls, 0);
  ms.vfp = &vfp;

  // 3b) Non-null mask + second_pred falls back to C.
  std::vector<uint8_t> mask_buf(16 * 16, 32);
  ms.sdf = vfp.sdf;
  ms.sdx4df = vfp.sdx4df;
  ms.ms_buffers.second_pred = sec_pred.data();
  ms.ms_buffers.mask = mask_buf.data();
  ms.ms_buffers.mask_stride = 16;
  check_matches_c(ms, "non_null_mask");
  ms.ms_buffers.second_pred = nullptr;
  ms.ms_buffers.mask = nullptr;
  ms.ms_buffers.mask_stride = 0;

  // 4) Non-16x16 block size falls back to C.
  aom_variance_fn_ptr_t vfp_8x8 = {};
  vfp_8x8.sdf = aom_sad8x8;
  vfp_8x8.sdx4df = aom_sad8x8x4d;
  vfp_8x8.sdx3df = aom_sad8x8x3d;
  vfp_8x8.vf = aom_variance8x8;
  ms.bsize = BLOCK_8X8;
  ms.vfp = &vfp_8x8;
  ms.sdf = vfp_8x8.sdf;
  ms.sdx4df = vfp_8x8.sdx4df;
  ms.sdx3df = vfp_8x8.sdx3df;
  check_matches_c(ms, "block_8x8");

  // 5) Non-8bit vf falls back to C.
  aom_variance_fn_ptr_t vfp_other = vfp;
  vfp_other.vf = aom_variance8x8;
  ms.bsize = BLOCK_16X16;
  ms.vfp = &vfp_other;
  ms.sdf = vfp_other.sdf;
  ms.sdx4df = vfp_other.sdx4df;
  ms.sdx3df = vfp_other.sdx3df;
  check_matches_c(ms, "non_lbd16x16_vf");
}

TEST(AVX2_FullPixelDiamondTest, PerSiteOverlapExtremeAndMultiRestart) {
  if (!(x86_simd_caps() & HAS_AVX2)) {
    GTEST_SKIP() << "AVX2 not supported on this CPU";
  }
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kMargin = 80;
  constexpr int kStride = 256;
  std::vector<uint8_t> src(16 * 32, 0);
  std::vector<uint8_t> ref((16 + 2 * kMargin) * kStride, 128);
  struct buf_2d src_buf = { src.data(), nullptr, 16, 16, 32 };
  struct buf_2d ref_buf = { ref.data() + kMargin * kStride + kMargin, nullptr,
                            16, 16, kStride };
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 16; ++c) {
      src[r * 32 + c] = static_cast<uint8_t>((r * 13 + c * 7 + 20) & 255);
    }
  }

  aom_variance_fn_ptr_t vfp;
  SetupVarianceFnPtrs(&vfp);
  search_site_config dia_cfgs[NUM_DISTINCT_SEARCH_METHODS];
  std::memset(dia_cfgs, 0, sizeof(dia_cfgs));
  av1_refresh_search_site_config(dia_cfgs, DIAMOND, kStride);
  av1_refresh_search_site_config(dia_cfgs, NSTEP_8PT, kStride);
  search_site_config fpf_cfg = {};
  av1_init_motion_fpf(&fpf_cfg, kStride);

  MvCostTables costs;
  costs.Init(&rnd);
  MV ref_mv = { 0, 0 };

  auto verify_match = [&](const FULLPEL_MOTION_SEARCH_PARAMS &params,
                          FULLPEL_MV start_mv, int step_param,
                          const char *label) {
    FULLPEL_MV best_a = { 0, 0 }, best_c = { 0, 0 };
    FULLPEL_MV sec_a = { 3, -4 }, sec_c = { 3, -4 };
    FULLPEL_MV_STATS st_a = {}, st_c = {};
    int sme_a = 0;
    API_REGISTER_STATE_CHECK(
        sme_a = av1_full_pixel_diamond_avx2(start_mv, &params, step_param,
                                            &best_a, &st_a, &sec_a));
    const int sme_c = av1_full_pixel_diamond_c(start_mv, &params, step_param,
                                               &best_c, &st_c, &sec_c);
    ASSERT_EQ(sme_a, sme_c) << label;
    ASSERT_EQ(best_a.row, best_c.row) << label;
    ASSERT_EQ(best_a.col, best_c.col) << label;
    ASSERT_EQ(st_a.distortion, st_c.distortion) << label;
    ASSERT_EQ(st_a.sse, st_c.sse) << label;
    ASSERT_EQ(st_a.err_cost, st_c.err_cost) << label;
    ASSERT_EQ(sec_a.row, sec_c.row) << label;
    ASSERT_EQ(sec_a.col, sec_c.col) << label;
  };

  FULLPEL_MOTION_SEARCH_PARAMS ms = {};
  ms.bsize = BLOCK_16X16;
  ms.vfp = &vfp;
  ms.ms_buffers.src = &src_buf;
  ms.ms_buffers.ref = &ref_buf;
  ms.mv_limits = { -kMargin + 16, kMargin - 16, -kMargin + 16, kMargin - 16 };
  ms.mv_cost_params.ref_mv = &ref_mv;
  ms.mv_cost_params.full_ref_mv = { 0, 0 };
  ms.mv_cost_params.mv_cost_type = MV_COST_ENTROPY;
  ms.mv_cost_params.mvjcost = costs.mvjcost;
  ms.mv_cost_params.mvcost[0] = costs.mvcost[0];
  ms.mv_cost_params.mvcost[1] = costs.mvcost[1];
  ms.mv_cost_params.sad_per_bit = 12;
  ms.mv_cost_params.error_per_bit = 16;

  // 1) Plant an exact match at every individual site of std_r1, std_r2,
  // fpf_r2, fpf_r4, skip_r1, skip_r2, and skip_r4.
  for (int use_fpf = 0; use_fpf < 2; ++use_fpf) {
    if (use_fpf) {
      ms.search_method = DIAMOND;
      ms.search_sites = &fpf_cfg;
    } else {
      av1_set_mv_search_method(&ms, dia_cfgs, DIAMOND);
    }
    const int max_sp = ms.search_sites->num_search_steps - 1;
    const int max_step = use_fpf ? 2 : 1;
    for (int is_skip = 0; is_skip < 2; ++is_skip) {
      if (use_fpf && is_skip) continue;
      ms.sdf = is_skip ? vfp.sdsf : vfp.sdf;
      ms.sdx4df = is_skip ? vfp.sdsx4df : vfp.sdx4df;
      ms.sdx3df = is_skip ? vfp.sdsx4df : vfp.sdx3df;
      const int step_hi = is_skip ? 2 : max_step;
      for (int step = 0; step <= step_hi; ++step) {
        const int sp = max_sp - step;
        const int num_s = ms.search_sites->searches_per_step[step];
        for (int site_i = 1; site_i <= num_s; ++site_i) {
          std::fill(ref.begin(), ref.end(), 200);
          const FULLPEL_MV mv = ms.search_sites->site[step][site_i].mv;
          for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
              ref_buf.buf[(r + mv.row) * kStride + (c + mv.col)] =
                  src[r * 32 + c];
            }
          }
          verify_match(ms, { 0, 0 }, sp, "per_site");
        }
      }
    }
  }

  // 2) Extreme 0/255 contrast exercising max |sum| = 65280 and max sse.
  for (int flip = 0; flip < 2; ++flip) {
    std::fill(src.begin(), src.end(), flip ? 255 : 0);
    std::fill(ref.begin(), ref.end(), flip ? 0 : 255);
    ms.sdf = vfp.sdf;
    ms.sdx4df = vfp.sdx4df;
    ms.sdx3df = vfp.sdx3df;
    av1_set_mv_search_method(&ms, dia_cfgs, DIAMOND);
    verify_match(ms, { 0, 0 }, ms.search_sites->num_search_steps - 1,
                 "extreme_contrast_nonskip");
    ms.sdf = vfp.sdsf;
    ms.sdx4df = vfp.sdsx4df;
    ms.sdx3df = vfp.sdsx4df;
    verify_match(ms, { 0, 0 }, ms.search_sites->num_search_steps - 1,
                 "extreme_contrast_skip");
  }

  // 3) Multi-restart NSTEP_8PT driving seen_cnt > 8u (distinct best MVs).
  av1_set_mv_search_method(&ms, dia_cfgs, NSTEP_8PT);
  for (size_t i = 0; i < ref.size(); ++i) ref[i] = rnd.Rand8();
  for (size_t i = 0; i < src.size(); ++i) src[i] = rnd.Rand8();
  ms.mv_cost_params.sad_per_bit = 1;
  ms.sdf = vfp.sdf;
  ms.sdx4df = vfp.sdx4df;
  ms.sdx3df = vfp.sdx3df;
  verify_match(ms, { 0, 0 }, 0, "multi_restart_nstep_8pt_nonskip");
  ms.sdf = vfp.sdsf;
  ms.sdx4df = vfp.sdsx4df;
  ms.sdx3df = vfp.sdsx4df;
  verify_match(ms, { 0, 0 }, 0, "multi_restart_nstep_8pt_skip");
}

#endif  // HAVE_AVX2

}  // namespace

#endif  // CONFIG_AV1_ENCODER
