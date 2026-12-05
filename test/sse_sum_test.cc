/*
 * Copyright (c) 2020, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <cmath>
#include <cstdlib>
#include <string>
#include <tuple>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"

#include "aom_ports/mem.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"
#include "test/function_equivalence_test.h"

using libaom_test::ACMRandom;
using libaom_test::FunctionEquivalenceTest;
using ::testing::Combine;
using ::testing::Range;
using ::testing::Values;
using ::testing::ValuesIn;

namespace {
const int kNumIterations = 10000;

using SSI16Func = uint64_t (*)(const int16_t *src, int src_stride, int width,
                               int height, int *sum);
using TestFuncs = libaom_test::FuncParam<SSI16Func>;

class SumSSETest : public ::testing::TestWithParam<TestFuncs> {
 public:
  ~SumSSETest() override = default;
  void SetUp() override {
    params_ = this->GetParam();
    rnd_.Reset(ACMRandom::DeterministicSeed());
    src_ = reinterpret_cast<int16_t *>(aom_memalign(16, 256 * 256 * 2));
    ASSERT_NE(src_, nullptr);
  }

  void TearDown() override { aom_free(src_); }
  void RunTest(int is_random, int multiple_of_4);
  void RunSpeedTest();

  void GenRandomData(int width, int height, int stride) {
    const int msb = 11;  // Up to 12 bit input
    const int limit = 1 << (msb + 1);
    for (int ii = 0; ii < height; ii++) {
      for (int jj = 0; jj < width; jj++) {
        src_[ii * stride + jj] = rnd_(2) ? rnd_(limit) : -rnd_(limit);
      }
    }
  }

  void GenExtremeData(int width, int height, int stride) {
    const int msb = 11;  // Up to 12 bit input
    const int limit = 1 << (msb + 1);
    const int val = rnd_(2) ? limit - 1 : -(limit - 1);
    for (int ii = 0; ii < height; ii++) {
      for (int jj = 0; jj < width; jj++) {
        src_[ii * stride + jj] = val;
      }
    }
  }

 protected:
  TestFuncs params_;
  int16_t *src_;
  ACMRandom rnd_;
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SumSSETest);

void SumSSETest::RunTest(int is_random, int multiple_of_4) {
  for (int k = 0; k < kNumIterations; k++) {
    // Up to 128x128
    const int width = multiple_of_4 ? 4 * (rnd_(31) + 1) : rnd_(127) + 1;
    // Up to 128x128
    const int height = multiple_of_4 ? 4 * (rnd_(31) + 1) : rnd_(127) + 1;
    int stride = 4 << rnd_(7);  // Up to 256 stride
    while (stride < width) {    // Make sure it's valid
      stride = 4 << rnd_(7);
    }
    if (is_random) {
      GenRandomData(width, height, stride);
    } else {
      GenExtremeData(width, height, stride);
    }
    int sum_ref = 0, sum_tst = 0;
    const uint64_t sse_ref =
        params_.ref_func(src_, stride, width, height, &sum_ref);
    const uint64_t sse_tst =
        params_.tst_func(src_, stride, width, height, &sum_tst);

    EXPECT_EQ(sse_ref, sse_tst)
        << "Error: SumSSETest [" << width << "x" << height
        << "] C SSE does not match optimized output.";
    EXPECT_EQ(sum_ref, sum_tst)
        << "Error: SumSSETest [" << width << "x" << height
        << "] C Sum does not match optimized output.";
  }
}

void SumSSETest::RunSpeedTest() {
  for (int block = BLOCK_4X4; block < BLOCK_SIZES_ALL; block++) {
    const int width = block_size_wide[block];   // Up to 128x128
    const int height = block_size_high[block];  // Up to 128x128
    int stride = 4 << rnd_(7);                  // Up to 256 stride
    while (stride < width) {                    // Make sure it's valid
      stride = 4 << rnd_(7);
    }
    GenExtremeData(width, height, stride);
    const int num_loops = 1000000000 / (width + height);
    int sum_ref = 0, sum_tst = 0;

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);

    for (int i = 0; i < num_loops; ++i)
      params_.ref_func(src_, stride, width, height, &sum_ref);

    aom_usec_timer_mark(&timer);
    const int elapsed_time = static_cast<int>(aom_usec_timer_elapsed(&timer));
    printf("SumSquaresTest C %3dx%-3d: %7.2f ns\n", width, height,
           1000.0 * elapsed_time / num_loops);

    aom_usec_timer timer1;
    aom_usec_timer_start(&timer1);
    for (int i = 0; i < num_loops; ++i)
      params_.tst_func(src_, stride, width, height, &sum_tst);
    aom_usec_timer_mark(&timer1);
    const int elapsed_time1 = static_cast<int>(aom_usec_timer_elapsed(&timer1));
    printf("SumSquaresTest Test %3dx%-3d: %7.2f ns\n", width, height,
           1000.0 * elapsed_time1 / num_loops);
  }
}

TEST_P(SumSSETest, OperationCheck) {
  RunTest(1, 1);  // GenRandomData, width and height multiple of 4
}

TEST_P(SumSSETest, ExtremeValues) {
  RunTest(0, 1);  // GenExtremeData, width and height multiple of 4
}

TEST_P(SumSSETest, ArbitraryWidthAndHeight) {
  // GenRandomData, width and height not necessarily multiple of 4
  RunTest(1, 0);
}

TEST_P(SumSSETest, EdgeValues) {
  static constexpr int kEdgeSizes[][2] = { { 8, 128 }, { 16, 128 } };
  static constexpr int16_t kExtremeVals[] = { (1 << 12) - 1, -((1 << 12) - 1) };
  for (const auto &size : kEdgeSizes) {
    const int width = size[0];
    const int height = size[1];
    const int strides[] = { width, 256 };
    for (int stride : strides) {
      for (int16_t val : kExtremeVals) {
        for (int r = 0; r < height; ++r) {
          for (int c = 0; c < width; ++c) {
            src_[r * stride + c] = val;
          }
        }
        int sum_ref = 777;
        int sum_tst = 777;
        const uint64_t sse_ref =
            params_.ref_func(src_, stride, width, height, &sum_ref);
        uint64_t sse_tst = 0;
        API_REGISTER_STATE_CHECK(
            sse_tst = params_.tst_func(src_, stride, width, height, &sum_tst));
        EXPECT_EQ(sse_ref, sse_tst)
            << "Error: SumSSE Edge Test [" << width << "x" << height
            << ", stride=" << stride << "] C SSE does not match optimized.";
        EXPECT_EQ(sum_ref, sum_tst)
            << "Error: SumSSE Edge Test [" << width << "x" << height
            << ", stride=" << stride << "] C Sum does not match optimized.";
      }
    }
  }
#if HAVE_AVX2
  // SSE2/NEON lack non-positive bounds guards, 4x4 *sum += accumulation (SSE2),
  // and 32-bit lane overflow guards on large heights, so these target AVX2.
  if (params_.tst_func == &aom_sum_sse_2d_i16_avx2) {
    static constexpr int kAvx2EdgeSizes[][2] = {
      { 4, 4 },  { 4, 256 }, { 4, 260 }, { 8, 132 },  { 16, 132 },
      { 32, 4 }, { 512, 4 }, { 528, 8 }, { 1024, 4 }, { 0, 4 },
      { 4, 0 },  { 0, 0 },   { -16, 4 }, { 4, -4 }
    };
    for (const auto &size : kAvx2EdgeSizes) {
      const int width = size[0];
      const int height = size[1];
      const int strides[] = {
        width > 0 ? width + (width == 528 ? 8 : 0) : 4,
        (width > 0 && width <= 16) ? (height <= 256 ? 256 : 128) : 0,
      };
      for (int stride : strides) {
        if (stride == 0) continue;
        for (int iter = 0; iter < 4; ++iter) {
          if (width > 0 && height > 0) {
            // Poison stride padding columns to catch over-reads.
            for (int r = 0; r < height; ++r) {
              for (int c = width; c < stride; ++c) {
                src_[r * stride + c] = 1234;
              }
            }
          }
          if (iter < 2) {
            const int16_t val = kExtremeVals[iter];
            for (int r = 0; r < height; ++r) {
              for (int c = 0; c < width; ++c) {
                src_[r * stride + c] = val;
              }
            }
          } else if (iter == 2) {
            for (int r = 0; r < height; ++r) {
              for (int c = 0; c < width; ++c) {
                src_[r * stride + c] =
                    ((r + c) & 1) ? kExtremeVals[0] : kExtremeVals[1];
              }
            }
          } else {
            if (width <= 0 || height <= 0) continue;
            GenRandomData(width, height, stride);
          }
          int sum_ref = 777;
          int sum_tst = 777;
          const uint64_t sse_ref =
              params_.ref_func(src_, stride, width, height, &sum_ref);
          uint64_t sse_tst = 0;
          API_REGISTER_STATE_CHECK(sse_tst = params_.tst_func(
                                       src_, stride, width, height, &sum_tst));
          EXPECT_EQ(sse_ref, sse_tst)
              << "Error: SumSSE AVX2 Edge Test [" << width << "x" << height
              << ", stride=" << stride << "] C SSE does not match optimized.";
          EXPECT_EQ(sum_ref, sum_tst)
              << "Error: SumSSE AVX2 Edge Test [" << width << "x" << height
              << ", stride=" << stride << "] C Sum does not match optimized.";
        }
      }
    }
  }
#endif  // HAVE_AVX2
}

TEST_P(SumSSETest, DISABLED_Speed) { RunSpeedTest(); }

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, SumSSETest,
                         ::testing::Values(TestFuncs(
                             &aom_sum_sse_2d_i16_c, &aom_sum_sse_2d_i16_sse2)));

#endif  // HAVE_SSE2

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, SumSSETest,
                         ::testing::Values(TestFuncs(
                             &aom_sum_sse_2d_i16_c, &aom_sum_sse_2d_i16_neon)));
#endif  // HAVE_NEON

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(AVX2, SumSSETest,
                         ::testing::Values(TestFuncs(
                             &aom_sum_sse_2d_i16_c, &aom_sum_sse_2d_i16_avx2)));
#endif  // HAVE_AVX2

#if HAVE_SVE
INSTANTIATE_TEST_SUITE_P(SVE, SumSSETest,
                         ::testing::Values(TestFuncs(&aom_sum_sse_2d_i16_c,
                                                     &aom_sum_sse_2d_i16_sve)));
#endif  // HAVE_SVE

}  // namespace
