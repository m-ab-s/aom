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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_ports/aom_timer.h"
#include "av1/encoder/encoder.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"

namespace {

using libaom_test::ACMRandom;
using Vbp4x4AvgFunc = void (*)(const uint8_t *, int, VP16x16 *);
using Vbp4x4NoneFunc = int (*)(const uint8_t *, int, VP16x16 *);
using Vbp4x4Params = std::tuple<Vbp4x4AvgFunc, Vbp4x4NoneFunc>;

class Vbp4x4AvgTest : public ::testing::TestWithParam<Vbp4x4Params> {
 protected:
  void CheckMatch(const uint8_t *src, int stride) {
    Vbp4x4AvgFunc target_full = std::get<0>(GetParam());
    Vbp4x4NoneFunc target_none = std::get<1>(GetParam());

    VP16x16 vst_ref;
    VP16x16 vst_opt;
    std::memset(&vst_ref, 0x55, sizeof(vst_ref));
    std::memset(&vst_opt, 0x55, sizeof(vst_opt));

    av1_vbp_fill_variance_16x16_4x4avg_c(src, stride, &vst_ref);
    API_REGISTER_STATE_CHECK(target_full(src, stride, &vst_opt));

    EXPECT_EQ(vst_opt.part_variances.none.sum_square_error,
              vst_ref.part_variances.none.sum_square_error);
    EXPECT_EQ(vst_opt.part_variances.none.sum_error,
              vst_ref.part_variances.none.sum_error);
    EXPECT_EQ(vst_opt.part_variances.none.log2_count,
              vst_ref.part_variances.none.log2_count);
    EXPECT_EQ(vst_opt.part_variances.none.variance,
              vst_ref.part_variances.none.variance);

    for (int i = 0; i < 2; ++i) {
      EXPECT_EQ(vst_opt.part_variances.horz[i].sum_square_error,
                vst_ref.part_variances.horz[i].sum_square_error);
      EXPECT_EQ(vst_opt.part_variances.horz[i].sum_error,
                vst_ref.part_variances.horz[i].sum_error);
      EXPECT_EQ(vst_opt.part_variances.horz[i].log2_count,
                vst_ref.part_variances.horz[i].log2_count);
      EXPECT_EQ(vst_opt.part_variances.vert[i].sum_square_error,
                vst_ref.part_variances.vert[i].sum_square_error);
      EXPECT_EQ(vst_opt.part_variances.vert[i].sum_error,
                vst_ref.part_variances.vert[i].sum_error);
      EXPECT_EQ(vst_opt.part_variances.vert[i].log2_count,
                vst_ref.part_variances.vert[i].log2_count);
    }

    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(vst_opt.split[i].part_variances.none.sum_square_error,
                vst_ref.split[i].part_variances.none.sum_square_error);
      EXPECT_EQ(vst_opt.split[i].part_variances.none.sum_error,
                vst_ref.split[i].part_variances.none.sum_error);
      EXPECT_EQ(vst_opt.split[i].part_variances.none.log2_count,
                vst_ref.split[i].part_variances.none.log2_count);
    }

    VP16x16 vst_none_ref;
    VP16x16 vst_none_opt;
    std::memset(&vst_none_ref, 0x55, sizeof(vst_none_ref));
    std::memset(&vst_none_opt, 0x55, sizeof(vst_none_opt));
    const int ref_var =
        av1_vbp_fill_variance_16x16_none_4x4avg_c(src, stride, &vst_none_ref);
    int opt_var = 0;
    API_REGISTER_STATE_CHECK(opt_var = target_none(src, stride, &vst_none_opt));

    EXPECT_EQ(opt_var, ref_var);
    EXPECT_EQ(opt_var, vst_ref.part_variances.none.variance);
    EXPECT_EQ(vst_none_opt.part_variances.none.sum_square_error,
              vst_none_ref.part_variances.none.sum_square_error);
    EXPECT_EQ(vst_none_opt.part_variances.none.sum_error,
              vst_none_ref.part_variances.none.sum_error);
    EXPECT_EQ(vst_none_opt.part_variances.none.log2_count,
              vst_none_ref.part_variances.none.log2_count);
    EXPECT_EQ(vst_none_opt.part_variances.none.variance,
              vst_none_ref.part_variances.none.variance);
  }
};

TEST_P(Vbp4x4AvgTest, RandomAndExtremeInputs) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kStrides[] = { 16, 19, 32, 64, 128 };
  for (int stride : kStrides) {
    std::vector<uint8_t> buf(16 * stride + 15, 0);
    for (int trial = 0; trial < 100; ++trial) {
      const int offset = trial & 15;
      if (trial == 0) {
        std::fill(buf.begin(), buf.end(), 0);
      } else if (trial == 1) {
        std::fill(buf.begin(), buf.end(), 255);
      } else if (trial == 2) {
        for (size_t i = 0; i < buf.size(); ++i) {
          buf[i] = (i & 1) ? 255 : 0;
        }
      } else if (trial == 3) {
        // Quadrant-asymmetric high-variance stripes and 4x4 % 16 == 8 ties.
        for (int r = 0; r < 16; ++r) {
          for (int c = 0; c < stride; ++c) {
            const uint8_t val =
                (r < 8 && c - offset < 8)
                    ? ((c & 1) ? 255 : 0)
                    : ((r < 8) ? 255 : ((c - offset < 8) ? 0 : 129));
            buf[static_cast<size_t>(r) * stride + c] = val;
          }
        }
      } else if (trial == 4) {
        // Rounding tie: every 4x4 block sums to 8 * 16 + 8 -> vrshr(,4) tie.
        for (size_t i = 0; i < buf.size(); ++i) {
          buf[i] = ((i & 15) < 8) ? 9 : 8;
        }
      } else {
        for (size_t i = 0; i < buf.size(); ++i) {
          buf[i] = rnd.Rand8();
        }
      }
      CheckMatch(buf.data() + offset, stride);
    }
  }
}

TEST_P(Vbp4x4AvgTest, DISABLED_Speed) {
  Vbp4x4AvgFunc target_full = std::get<0>(GetParam());
  Vbp4x4NoneFunc target_none = std::get<1>(GetParam());
  std::vector<uint8_t> buf(16 * 64, 128);
  VP16x16 vst;
  const int kIters = 100000;
  aom_usec_timer timer;
  aom_usec_timer_start(&timer);
  for (int i = 0; i < kIters; ++i) {
    target_full(buf.data(), 64, &vst);
  }
  aom_usec_timer_mark(&timer);
  const double full_us = static_cast<double>(aom_usec_timer_elapsed(&timer));
  aom_usec_timer_start(&timer);
  int sink = 0;
  for (int i = 0; i < kIters; ++i) {
    sink ^= target_none(buf.data(), 64, &vst);
  }
  aom_usec_timer_mark(&timer);
  const double none_us = static_cast<double>(aom_usec_timer_elapsed(&timer));
  printf("full=%.2f us, none=%.2f us (sink=%d)\n", full_us, none_us, sink);
}

INSTANTIATE_TEST_SUITE_P(C, Vbp4x4AvgTest,
                         ::testing::Values(std::make_tuple(
                             &av1_vbp_fill_variance_16x16_4x4avg_c,
                             &av1_vbp_fill_variance_16x16_none_4x4avg_c)));

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, Vbp4x4AvgTest,
                         ::testing::Values(std::make_tuple(
                             &av1_vbp_fill_variance_16x16_4x4avg_neon,
                             &av1_vbp_fill_variance_16x16_none_4x4avg_neon)));
#endif  // HAVE_NEON

}  // namespace
