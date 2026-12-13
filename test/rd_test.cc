/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "aom/aom_codec.h"
#include "aom_mem/aom_mem.h"
#include "av1/common/enums.h"
#include "av1/common/quant_common.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/rd.h"
#include "av1/encoder/rdopt.h"
#include "gtest/gtest.h"

namespace {

TEST(RdTest, GetDeltaqOffsetValueTest1) {
  aom_bit_depth_t bit_depth = AOM_BITS_8;
  double beta = 4;
  int q_index = 29;
  int dc_q_step =
      av1_dc_quant_QTX(q_index, 0, static_cast<aom_bit_depth_t>(bit_depth));
  EXPECT_EQ(dc_q_step, 32);

  int ref_new_dc_q_step =
      static_cast<int>(std::round(dc_q_step / std::sqrt(beta)));
  EXPECT_EQ(ref_new_dc_q_step, 16);

  int delta_q = av1_get_deltaq_offset(bit_depth, q_index, beta);
  int new_dc_q_step = av1_dc_quant_QTX(q_index, delta_q,
                                       static_cast<aom_bit_depth_t>(bit_depth));

  EXPECT_EQ(new_dc_q_step, ref_new_dc_q_step);
}

TEST(RdTest, GetDeltaqOffsetValueTest2) {
  aom_bit_depth_t bit_depth = AOM_BITS_8;
  double beta = 1.0 / 4.0;
  int q_index = 29;
  int dc_q_step =
      av1_dc_quant_QTX(q_index, 0, static_cast<aom_bit_depth_t>(bit_depth));
  EXPECT_EQ(dc_q_step, 32);

  int ref_new_dc_q_step =
      static_cast<int>(std::round(dc_q_step / std::sqrt(beta)));
  EXPECT_EQ(ref_new_dc_q_step, 64);

  int delta_q = av1_get_deltaq_offset(bit_depth, q_index, beta);
  int new_dc_q_step = av1_dc_quant_QTX(q_index, delta_q,
                                       static_cast<aom_bit_depth_t>(bit_depth));

  EXPECT_EQ(new_dc_q_step, ref_new_dc_q_step);
}

TEST(RdTest, GetDeltaqOffsetBoundaryTest1) {
  aom_bit_depth_t bit_depth = AOM_BITS_8;
  double beta = 0.000000001;
  std::vector<int> q_index_ls = { 254, 255 };
  for (auto q_index : q_index_ls) {
    int delta_q = av1_get_deltaq_offset(bit_depth, q_index, beta);
    EXPECT_EQ(q_index + delta_q, 255);
  }
}

TEST(RdTest, GetDeltaqOffsetBoundaryTest2) {
  aom_bit_depth_t bit_depth = AOM_BITS_8;
  double beta = 100;
  std::vector<int> q_index_ls = { 1, 0 };
  for (auto q_index : q_index_ls) {
    int delta_q = av1_get_deltaq_offset(bit_depth, q_index, beta);
    EXPECT_EQ(q_index + delta_q, 0);
  }
}

TEST(RdTest, GetDeltaqOffsetUnitaryTest1) {
  aom_bit_depth_t bit_depth = AOM_BITS_8;
  double beta = 1;
  for (int q_index = 0; q_index < 255; ++q_index) {
    int delta_q = av1_get_deltaq_offset(bit_depth, q_index, beta);
    EXPECT_EQ(delta_q, 0);
  }
}

using TileDataPtr = std::unique_ptr<TileDataEnc, decltype(&aom_free)>;

TileDataPtr AllocateTileData() {
  // TileDataEnc needs to be 16-byte aligned. Allocate it with 32-byte alignment
  // to match how cpi->tile_data is allocated in av1_alloc_tile_data().
  return TileDataPtr(
      static_cast<TileDataEnc *>(aom_memalign(32, sizeof(TileDataEnc))),
      aom_free);
}

TEST(RdTest, InterModeDataFitConstantSse) {
  TileDataPtr tile_data = AllocateTileData();
  ASSERT_NE(tile_data, nullptr);
  av1_inter_mode_data_init(tile_data.get());

  constexpr BLOCK_SIZE kBsize = BLOCK_8X8;
  constexpr int kNumSamples = 200;
  constexpr double kSse = 4096.0;
  constexpr double kDist = 1024.0;
  constexpr double kLd = 2.5;

  InterModeRdModel *md = &tile_data->inter_mode_rd_models[kBsize];
  md->num = kNumSamples;
  md->dist_sum = kNumSamples * kDist;
  md->ld_sum = kNumSamples * kLd;
  md->sse_sum = kNumSamples * kSse;
  md->sse_sse_sum = kNumSamples * kSse * kSse;
  md->sse_ld_sum = kNumSamples * kSse * kLd;

  av1_inter_mode_data_fit(tile_data.get(), /*rdmult=*/100);

  EXPECT_EQ(md->ready, 1);
  EXPECT_EQ(md->num, 0);
  EXPECT_TRUE(std::isfinite(md->a));
  EXPECT_TRUE(std::isfinite(md->b));
  EXPECT_DOUBLE_EQ(md->a, 0.0);
  EXPECT_DOUBLE_EQ(md->b, kLd);
  EXPECT_DOUBLE_EQ(md->ld_mean, kLd);
}

TEST(RdTest, InterModeDataFitConstantSseEmaUpdate) {
  TileDataPtr tile_data = AllocateTileData();
  ASSERT_NE(tile_data, nullptr);
  av1_inter_mode_data_init(tile_data.get());

  constexpr BLOCK_SIZE kBsize = BLOCK_8X8;
  constexpr double kSse = 4096.0;
  constexpr double kDist = 1024.0;
  constexpr double kInitialLd = 2.0;
  constexpr double kUpdateLd = 6.0;

  InterModeRdModel *md = &tile_data->inter_mode_rd_models[kBsize];
  md->num = 200;
  md->dist_sum = 200 * kDist;
  md->ld_sum = 200 * kInitialLd;
  md->sse_sum = 200 * kSse;
  md->sse_sse_sum = 200 * kSse * kSse;
  md->sse_ld_sum = 200 * kSse * kInitialLd;

  av1_inter_mode_data_fit(tile_data.get(), /*rdmult=*/100);
  ASSERT_EQ(md->ready, 1);
  EXPECT_DOUBLE_EQ(md->a, 0.0);
  EXPECT_DOUBLE_EQ(md->b, kInitialLd);

  // Second-stage EMA update with 64 constant-SSE samples:
  // ld_mean = (3 * 2.0 + 6.0) / 4 = 3.0.
  md->num = 64;
  md->dist_sum = 64 * kDist;
  md->ld_sum = 64 * kUpdateLd;
  md->sse_sum = 64 * kSse;
  md->sse_sse_sum = 64 * kSse * kSse;
  md->sse_ld_sum = 64 * kSse * kUpdateLd;

  av1_inter_mode_data_fit(tile_data.get(), /*rdmult=*/100);

  EXPECT_EQ(md->ready, 1);
  EXPECT_EQ(md->num, 0);
  EXPECT_TRUE(std::isfinite(md->a));
  EXPECT_TRUE(std::isfinite(md->b));
  EXPECT_DOUBLE_EQ(md->a, 0.0);
  EXPECT_DOUBLE_EQ(md->b, 3.0);
  EXPECT_DOUBLE_EQ(md->ld_mean, 3.0);
}

TEST(RdTest, InterModeDataFitConstantLargeSseCancellation) {
  TileDataPtr tile_data = AllocateTileData();
  ASSERT_NE(tile_data, nullptr);
  av1_inter_mode_data_init(tile_data.get());

  constexpr BLOCK_SIZE kBsize = BLOCK_64X64;
  constexpr int kNumSamples = 200;
  // Large constant SSE where repeated double accumulation produces a negative
  // variance denominator (dx * dx - mx * mx < 0) and a non-zero numerator
  // (dxy - mx * my != 0).
  constexpr double kSse = 10000000000.0;
  constexpr double kDist = 0.0;
  constexpr double kLd = 5000.3;

  InterModeRdModel *md = &tile_data->inter_mode_rd_models[kBsize];
  md->num = kNumSamples;
  for (int i = 0; i < kNumSamples; ++i) {
    md->dist_sum += kDist;
    md->ld_sum += kLd;
    md->sse_sum += kSse;
    md->sse_sse_sum += kSse * kSse;
    md->sse_ld_sum += kSse * kLd;
  }

  av1_inter_mode_data_fit(tile_data.get(), /*rdmult=*/100);

  EXPECT_EQ(md->ready, 1);
  EXPECT_EQ(md->num, 0);
  EXPECT_TRUE(std::isfinite(md->a));
  EXPECT_TRUE(std::isfinite(md->b));
  EXPECT_DOUBLE_EQ(md->a, 0.0);
  EXPECT_DOUBLE_EQ(md->b, md->ld_mean);
}

TEST(RdTest, InterModeDataFitLinearRegression) {
  TileDataPtr tile_data = AllocateTileData();
  ASSERT_NE(tile_data, nullptr);
  av1_inter_mode_data_init(tile_data.get());

  constexpr BLOCK_SIZE kBsize = BLOCK_8X8;
  constexpr double kSlope = 0.25;
  constexpr double kIntercept = 1.5;
  constexpr double kSse1 = 1024.0;
  constexpr double kSse2 = 2048.0;
  constexpr double kLd1 = kSlope * kSse1 + kIntercept;
  constexpr double kLd2 = kSlope * kSse2 + kIntercept;

  InterModeRdModel *md = &tile_data->inter_mode_rd_models[kBsize];
  md->num = 200;
  md->dist_sum = 100 * 512.0 + 100 * 1024.0;
  md->ld_sum = 100 * kLd1 + 100 * kLd2;
  md->sse_sum = 100 * kSse1 + 100 * kSse2;
  md->sse_sse_sum = 100 * kSse1 * kSse1 + 100 * kSse2 * kSse2;
  md->sse_ld_sum = 100 * kSse1 * kLd1 + 100 * kSse2 * kLd2;

  av1_inter_mode_data_fit(tile_data.get(), /*rdmult=*/100);

  EXPECT_EQ(md->ready, 1);
  EXPECT_EQ(md->num, 0);
  EXPECT_TRUE(std::isfinite(md->a));
  EXPECT_TRUE(std::isfinite(md->b));
  EXPECT_NEAR(md->a, kSlope, 1e-12);
  EXPECT_NEAR(md->b, kIntercept, 1e-9);
}

TEST(RdTest, GetEstRateDistNotReady) {
  TileDataPtr tile_data = AllocateTileData();
  ASSERT_NE(tile_data, nullptr);
  av1_inter_mode_data_init(tile_data.get());

  int est_residue_cost = -1;
  int64_t est_dist = -1;
  EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), BLOCK_8X8, 4096,
                                  &est_residue_cost, &est_dist),
            0);
  EXPECT_EQ(est_residue_cost, -1);
  EXPECT_EQ(est_dist, -1);
}

TEST(RdTest, GetEstRateDistNormal) {
  TileDataPtr tile_data = AllocateTileData();
  ASSERT_NE(tile_data, nullptr);
  av1_inter_mode_data_init(tile_data.get());

  constexpr BLOCK_SIZE kBsize = BLOCK_8X8;
  InterModeRdModel *md = &tile_data->inter_mode_rd_models[kBsize];
  md->ready = 1;
  md->dist_mean = 1000.0;
  md->a = 0.0;
  md->b = 2.0;

  int est_residue_cost = -1;
  int64_t est_dist = -1;
  // sse >= dist_mean: residue cost = (4000 - 1000) / 2.0 = 1500.
  EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, 4000,
                                  &est_residue_cost, &est_dist),
            1);
  EXPECT_EQ(est_residue_cost, 1500);
  EXPECT_EQ(est_dist, 1000);

  // sse < dist_mean: zero residue cost, est_dist = sse.
  EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, 500,
                                  &est_residue_cost, &est_dist),
            1);
  EXPECT_EQ(est_residue_cost, 0);
  EXPECT_EQ(est_dist, 500);
}

TEST(RdTest, GetEstRateDistNonFiniteModel) {
  TileDataPtr tile_data = AllocateTileData();
  ASSERT_NE(tile_data, nullptr);
  av1_inter_mode_data_init(tile_data.get());

  constexpr BLOCK_SIZE kBsize = BLOCK_8X8;
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  InterModeRdModel *md = &tile_data->inter_mode_rd_models[kBsize];
  md->ready = 1;

  int est_residue_cost = -1;
  int64_t est_dist = -1;

  // NaN slope/intercept (reproduces float-cast-overflow path).
  md->dist_mean = 1000.0;
  md->a = kNan;
  md->b = kNan;
  EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, 4096,
                                  &est_residue_cost, &est_dist),
            1);
  EXPECT_EQ(est_residue_cost, INT_MAX / 2);
  EXPECT_EQ(est_dist, 1000);

  // Infinite slope/intercept canceling to NaN est_ld.
  md->a = kInf;
  md->b = -kInf;
  EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, 4096,
                                  &est_residue_cost, &est_dist),
            1);
  EXPECT_EQ(est_residue_cost, INT_MAX / 2);
  EXPECT_EQ(est_dist, 1000);

  // Positive infinity est_ld yields 0 residue cost and est_dist = sse.
  md->a = 0.0;
  md->b = kInf;
  EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, 4096,
                                  &est_residue_cost, &est_dist),
            1);
  EXPECT_EQ(est_residue_cost, 0);
  EXPECT_EQ(est_dist, 4096);

  // Non-finite or negative dist_mean (NaN, +inf, -inf, < 0).
  md->a = 0.0;
  md->b = 2.0;
  for (double bad_dist_mean : { kNan, kInf, -kInf, -10.0 }) {
    md->dist_mean = bad_dist_mean;
    EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, 4096,
                                    &est_residue_cost, &est_dist),
              1);
    EXPECT_EQ(est_residue_cost, 0);
    EXPECT_EQ(est_dist, 4096);
  }
}

TEST(RdTest, GetEstRateDistNearZeroAndOutOfRange) {
  TileDataPtr tile_data = AllocateTileData();
  ASSERT_NE(tile_data, nullptr);
  av1_inter_mode_data_init(tile_data.get());

  constexpr BLOCK_SIZE kBsize = BLOCK_8X8;
  InterModeRdModel *md = &tile_data->inter_mode_rd_models[kBsize];
  md->ready = 1;
  md->dist_mean = 0.0;
  md->a = 0.0;

  int est_residue_cost = -1;
  int64_t est_dist = -1;

  // Near-zero est_ld clamps to INT_MAX / 2.
  for (double small_ld : { 0.0, 1e-4, -1e-4 }) {
    md->b = small_ld;
    EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, 4096,
                                    &est_residue_cost, &est_dist),
              1);
    EXPECT_EQ(est_residue_cost, INT_MAX / 2);
    EXPECT_EQ(est_dist, 0);
  }

  // Negative est_ld yields negative residue cost -> clamped to 0, est_dist=sse.
  md->b = -1.0;
  EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, 4096,
                                  &est_residue_cost, &est_dist),
            1);
  EXPECT_EQ(est_residue_cost, 0);
  EXPECT_EQ(est_dist, 4096);

  // Finite est_residue_cost_dbl exceeding INT_MAX / 2 and INT64_MAX.
  md->b = 1e-2;
  EXPECT_EQ(av1_get_est_rate_dist(tile_data.get(), kBsize, INT64_MAX / 2,
                                  &est_residue_cost, &est_dist),
            1);
  EXPECT_EQ(est_residue_cost, INT_MAX / 2);
  EXPECT_EQ(est_dist, 0);
}

}  // namespace
