/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved.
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
#include <tuple>
#include <vector>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_ports/aom_timer.h"
#include "av1/common/common_data.h"
#include "av1/common/enums.h"
#include "gtest/gtest.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"

namespace {

using libaom_test::ACMRandom;
using std::tuple;

using Predictor = void (*)(uint8_t *dst, ptrdiff_t stride, TX_SIZE tx_size,
                           const uint8_t *above, const uint8_t *left, int mode);

// Note:
//  Test parameter list:
//  Reference predictor, optimized predictor, prediction mode, tx size
//
using PredFuncMode = tuple<Predictor, Predictor, int>;
using PredParams = tuple<PredFuncMode, TX_SIZE>;

const int MaxTxSize = 32;

const int MaxTestNum = 100;

class AV1FilterIntraPredTest : public ::testing::TestWithParam<PredParams> {
 public:
  ~AV1FilterIntraPredTest() override = default;
  void SetUp() override {
    PredFuncMode funcMode = GET_PARAM(0);
    predFuncRef_ = std::get<0>(funcMode);
    predFunc_ = std::get<1>(funcMode);
    mode_ = std::get<2>(funcMode);
    txSize_ = GET_PARAM(1);

    alloc_ = new uint8_t[2 * MaxTxSize + 1];
    predRef_ = new uint8_t[MaxTxSize * MaxTxSize];
    pred_ = new uint8_t[MaxTxSize * MaxTxSize];
    ASSERT_NE(alloc_, nullptr);
    ASSERT_NE(predRef_, nullptr);
    ASSERT_NE(pred_, nullptr);
  }

  void TearDown() override {
    delete[] alloc_;
    delete[] predRef_;
    delete[] pred_;
  }

 protected:
  void RunTest() const {
    int tstIndex = 0;
    int stride = tx_size_wide[txSize_];
    uint8_t *left = alloc_;
    uint8_t *above = alloc_ + MaxTxSize;
    while (tstIndex < MaxTestNum) {
      PrepareBuffer();
      predFuncRef_(predRef_, stride, txSize_, &above[1], left, mode_);
      API_REGISTER_STATE_CHECK(
          predFunc_(pred_, stride, txSize_, &above[1], left, mode_));
      DiffPred(tstIndex);
      tstIndex += 1;
    }
  }
  void RunSpeedTest() const {
    int stride = tx_size_wide[txSize_];
    uint8_t *left = alloc_;
    uint8_t *above = alloc_ + MaxTxSize;
    const int numIter = 5000;

    PrepareBuffer();
    aom_usec_timer ref_timer;
    aom_usec_timer_start(&ref_timer);
    for (int i = 0; i < numIter; i++) {
      predFuncRef_(predRef_, stride, txSize_, &above[1], left, mode_);
    }
    aom_usec_timer_mark(&ref_timer);

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < numIter; i++) {
      predFunc_(pred_, stride, txSize_, &above[1], left, mode_);
    }
    aom_usec_timer_mark(&timer);

    const int ref_sum_time =
        static_cast<int>(aom_usec_timer_elapsed(&ref_timer));
    const int sum_time = static_cast<int>(aom_usec_timer_elapsed(&timer));

    printf("c_time = %d \t simd_time = %d \t Gain = %4.2f \t mode =  %d \n",
           ref_sum_time, sum_time,
           (static_cast<float>(ref_sum_time) / static_cast<float>(sum_time)),
           static_cast<int>(mode_));

    DiffPred(0);
  }

 private:
  void PrepareBuffer() const {
    ACMRandom rnd(ACMRandom::DeterministicSeed());
    int i = 0;
    while (i < (2 * MaxTxSize + 1)) {
      alloc_[i] = rnd.Rand8();
      i++;
    }
  }

  void DiffPred(int testNum) const {
    int i = 0;
    while (i < tx_size_wide[txSize_] * tx_size_high[txSize_]) {
      EXPECT_EQ(predRef_[i], pred_[i]) << "Error at position: " << i << " "
                                       << "Tx size: " << tx_size_wide[txSize_]
                                       << "x" << tx_size_high[txSize_] << " "
                                       << "Test number: " << testNum;
      i++;
    }
  }

  Predictor predFunc_;
  Predictor predFuncRef_;
  int mode_;
  TX_SIZE txSize_;
  uint8_t *alloc_;
  uint8_t *pred_;
  uint8_t *predRef_;
};

TEST_P(AV1FilterIntraPredTest, BitExactCheck) { RunTest(); }

TEST_P(AV1FilterIntraPredTest, DISABLED_Speed) { RunSpeedTest(); }

using ::testing::make_tuple;
#if HAVE_SSE4_1
const PredFuncMode kPredFuncMdArray[] = {
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_sse4_1,
             FILTER_DC_PRED),
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_sse4_1,
             FILTER_V_PRED),
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_sse4_1,
             FILTER_H_PRED),
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_sse4_1,
             FILTER_D157_PRED),
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_sse4_1,
             FILTER_PAETH_PRED),
};

const TX_SIZE kTxSize[] = { TX_4X4,  TX_8X8,  TX_16X16, TX_32X32, TX_4X8,
                            TX_8X4,  TX_8X16, TX_16X8,  TX_16X32, TX_32X16,
                            TX_4X16, TX_16X4, TX_8X32,  TX_32X8 };

INSTANTIATE_TEST_SUITE_P(
    SSE4_1, AV1FilterIntraPredTest,
    ::testing::Combine(::testing::ValuesIn(kPredFuncMdArray),
                       ::testing::ValuesIn(kTxSize)));
#endif  // HAVE_SSE4_1

#if HAVE_NEON
const PredFuncMode kPredFuncMdArrayNEON[] = {
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_neon,
             FILTER_DC_PRED),
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_neon,
             FILTER_V_PRED),
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_neon,
             FILTER_H_PRED),
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_neon,
             FILTER_D157_PRED),
  make_tuple(&av1_filter_intra_predictor_c, &av1_filter_intra_predictor_neon,
             FILTER_PAETH_PRED),
};

const TX_SIZE kTxSizeNEON[] = { TX_4X4,  TX_8X8,  TX_16X16, TX_32X32, TX_4X8,
                                TX_8X4,  TX_8X16, TX_16X8,  TX_16X32, TX_32X16,
                                TX_4X16, TX_16X4, TX_8X32,  TX_32X8 };

INSTANTIATE_TEST_SUITE_P(
    NEON, AV1FilterIntraPredTest,
    ::testing::Combine(::testing::ValuesIn(kPredFuncMdArrayNEON),
                       ::testing::ValuesIn(kTxSizeNEON)));
#endif  // HAVE_NEON

#if HAVE_NEON_I8MM
const PredFuncMode kPredFuncMdArrayNEON_I8MM[] = {
  make_tuple(&av1_filter_intra_predictor_c,
             &av1_filter_intra_predictor_neon_i8mm, FILTER_DC_PRED),
  make_tuple(&av1_filter_intra_predictor_c,
             &av1_filter_intra_predictor_neon_i8mm, FILTER_V_PRED),
  make_tuple(&av1_filter_intra_predictor_c,
             &av1_filter_intra_predictor_neon_i8mm, FILTER_H_PRED),
  make_tuple(&av1_filter_intra_predictor_c,
             &av1_filter_intra_predictor_neon_i8mm, FILTER_D157_PRED),
  make_tuple(&av1_filter_intra_predictor_c,
             &av1_filter_intra_predictor_neon_i8mm, FILTER_PAETH_PRED),
};

const TX_SIZE kTxSizeNEON_I8MM[] = { TX_4X4,   TX_8X8,   TX_16X16, TX_32X32,
                                     TX_4X8,   TX_8X4,   TX_8X16,  TX_16X8,
                                     TX_16X32, TX_32X16, TX_4X16,  TX_16X4,
                                     TX_8X32,  TX_32X8 };

INSTANTIATE_TEST_SUITE_P(
    NEON_I8MM, AV1FilterIntraPredTest,
    ::testing::Combine(::testing::ValuesIn(kPredFuncMdArrayNEON_I8MM),
                       ::testing::ValuesIn(kTxSizeNEON_I8MM)));
#endif  // HAVE_NEON_I8MM

#if CONFIG_AV1_HIGHBITDEPTH
using HighbdPredictor = void (*)(uint16_t *dst, ptrdiff_t stride,
                                 TX_SIZE tx_size, const uint16_t *above,
                                 const uint16_t *left, int mode, int bd);
using HighbdPredFuncMode = tuple<HighbdPredictor, HighbdPredictor, int>;
using HighbdPredParams = tuple<HighbdPredFuncMode, TX_SIZE, int>;

class AV1HighbdFilterIntraPredTest
    : public ::testing::TestWithParam<HighbdPredParams> {
 public:
  ~AV1HighbdFilterIntraPredTest() override = default;
  void SetUp() override {
    HighbdPredFuncMode func_mode = GET_PARAM(0);
    pred_func_ref_ = std::get<0>(func_mode);
    pred_func_ = std::get<1>(func_mode);
    mode_ = std::get<2>(func_mode);
    tx_size_ = GET_PARAM(1);
    bd_ = GET_PARAM(2);
  }

 protected:
  void RunTest() const {
    const int bw = tx_size_wide[tx_size_];
    const int bh = tx_size_high[tx_size_];
    const int stride = bw + 7;
    const uint16_t max_px = static_cast<uint16_t>((1 << bd_) - 1);
    constexpr uint16_t kCanary = 0xBEEF;
    std::vector<uint16_t> left(1 + bh, kCanary);
    std::vector<uint16_t> above(bw + 1);
    std::vector<uint16_t> pred_ref(1 + (bh + 1) * stride, kCanary);
    std::vector<uint16_t> pred_opt(1 + (bh + 1) * stride, kCanary);
    ACMRandom rnd(ACMRandom::DeterministicSeed());

    for (int iter = 0; iter < MaxTestNum; ++iter) {
      for (int i = 0; i < bh; ++i) {
        left[1 + i] = (iter == 0 || iter == 2) ? 0
                      : (iter == 1 || iter == 3)
                          ? max_px
                          : static_cast<uint16_t>(rnd.Rand16() & max_px);
      }
      for (int i = 0; i < bw + 1; ++i) {
        if (iter == 0) {
          above[i] = max_px;
        } else if (iter == 1) {
          above[i] = 0;
        } else if (iter == 2) {
          // Peak negative underflow (-12 * max_px on FILTER_PAETH_PRED).
          above[i] = (i == 0) ? max_px : 0;
        } else if (iter == 3) {
          // Peak positive overflow (+28 * max_px on FILTER_PAETH_PRED).
          above[i] = (i == 0) ? 0 : max_px;
        } else {
          above[i] = static_cast<uint16_t>(rnd.Rand16() & max_px);
        }
      }
      std::fill(pred_opt.begin(), pred_opt.end(), kCanary);
      pred_func_ref_(pred_ref.data() + 1, stride, tx_size_, above.data() + 1,
                     left.data() + 1, mode_, bd_);
      API_REGISTER_STATE_CHECK(pred_func_(pred_opt.data() + 1, stride, tx_size_,
                                          above.data() + 1, left.data() + 1,
                                          mode_, bd_));
      ASSERT_EQ(pred_opt[0], kCanary);
      for (int c = 0; c < stride; ++c) {
        ASSERT_EQ(pred_opt[1 + bh * stride + c], kCanary);
      }
      for (int r = 0; r < bh; ++r) {
        for (int c = 0; c < bw; ++c) {
          ASSERT_EQ(pred_ref[1 + r * stride + c], pred_opt[1 + r * stride + c])
              << "Error at (" << r << ", " << c << ") " << bw << "x" << bh
              << " bd=" << bd_ << " mode=" << mode_ << " iter=" << iter;
        }
        for (int c = bw; c < stride; ++c) {
          ASSERT_EQ(pred_opt[1 + r * stride + c], kCanary);
        }
      }
    }
  }

  void RunSpeedTest() const {
    const int bw = tx_size_wide[tx_size_];
    const int bh = tx_size_high[tx_size_];
    const uint16_t max_px = static_cast<uint16_t>((1 << bd_) - 1);
    std::vector<uint16_t> left(bh);
    std::vector<uint16_t> above(bw + 1);
    std::vector<uint16_t> pred_ref(bh * bw);
    std::vector<uint16_t> pred_opt(bh * bw);
    ACMRandom rnd(ACMRandom::DeterministicSeed());
    for (int i = 0; i < bh; ++i) {
      left[i] = static_cast<uint16_t>(rnd.Rand16() & max_px);
    }
    for (int i = 0; i < bw + 1; ++i) {
      above[i] = static_cast<uint16_t>(rnd.Rand16() & max_px);
    }

    const int num_loops = 100000;
    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < num_loops; ++i) {
      pred_func_ref_(pred_ref.data(), bw, tx_size_, above.data() + 1,
                     left.data(), mode_, bd_);
    }
    aom_usec_timer_mark(&timer);
    const int c_time = static_cast<int>(aom_usec_timer_elapsed(&timer));

    aom_usec_timer_start(&timer);
    for (int i = 0; i < num_loops; ++i) {
      pred_func_(pred_opt.data(), bw, tx_size_, above.data() + 1, left.data(),
                 mode_, bd_);
    }
    aom_usec_timer_mark(&timer);
    const int simd_time = static_cast<int>(aom_usec_timer_elapsed(&timer));

    printf(
        "%2dx%-2d bd=%2d mode=%d: c_time=%d us  simd_time=%d us  gain=%.2fx\n",
        bw, bh, bd_, mode_, c_time, simd_time,
        static_cast<double>(c_time) / (simd_time > 0 ? simd_time : 1));
  }

  HighbdPredictor pred_func_ref_;
  HighbdPredictor pred_func_;
  int mode_;
  TX_SIZE tx_size_;
  int bd_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AV1HighbdFilterIntraPredTest);

TEST_P(AV1HighbdFilterIntraPredTest, BitExactCheck) { RunTest(); }
TEST_P(AV1HighbdFilterIntraPredTest, DISABLED_Speed) { RunSpeedTest(); }

#if HAVE_SSE4_1
const HighbdPredFuncMode kHighbdPredFuncMdArray[] = {
  make_tuple(&av1_highbd_filter_intra_predictor_c,
             &av1_highbd_filter_intra_predictor_sse4_1, FILTER_DC_PRED),
  make_tuple(&av1_highbd_filter_intra_predictor_c,
             &av1_highbd_filter_intra_predictor_sse4_1, FILTER_V_PRED),
  make_tuple(&av1_highbd_filter_intra_predictor_c,
             &av1_highbd_filter_intra_predictor_sse4_1, FILTER_H_PRED),
  make_tuple(&av1_highbd_filter_intra_predictor_c,
             &av1_highbd_filter_intra_predictor_sse4_1, FILTER_D157_PRED),
  make_tuple(&av1_highbd_filter_intra_predictor_c,
             &av1_highbd_filter_intra_predictor_sse4_1, FILTER_PAETH_PRED),
};

const TX_SIZE kHighbdTxSize[] = { TX_4X4,   TX_8X8,   TX_16X16, TX_32X32,
                                  TX_4X8,   TX_8X4,   TX_8X16,  TX_16X8,
                                  TX_16X32, TX_32X16, TX_4X16,  TX_16X4,
                                  TX_8X32,  TX_32X8 };

const int kHighbdBitDepths[] = { 8, 10, 12 };

INSTANTIATE_TEST_SUITE_P(
    SSE4_1, AV1HighbdFilterIntraPredTest,
    ::testing::Combine(::testing::ValuesIn(kHighbdPredFuncMdArray),
                       ::testing::ValuesIn(kHighbdTxSize),
                       ::testing::ValuesIn(kHighbdBitDepths)));
#endif  // HAVE_SSE4_1
#endif  // CONFIG_AV1_HIGHBITDEPTH

}  // namespace
