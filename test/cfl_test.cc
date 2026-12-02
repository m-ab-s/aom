/*
 * Copyright (c) 2017, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom_ports/aom_timer.h"
#include "aom_ports/mem.h"
#include "test/util.h"
#include "test/acm_random.h"
#if CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY
#include "aom_dsp/txfm_common.h"
#include "av1/common/cfl.h"
#include "av1/common/reconintra.h"
#include "av1/encoder/hybrid_fwd_txfm.h"
#include "test/register_state_check.h"
#endif  // CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY

using std::make_tuple;

using libaom_test::ACMRandom;

#define NUM_ITERATIONS (100)
#define NUM_ITERATIONS_SPEED (INT16_MAX)

#define ALL_CFL_TX_SIZES(function)                           \
  make_tuple(static_cast<TX_SIZE>(TX_4X4), &function),       \
      make_tuple(static_cast<TX_SIZE>(TX_4X8), &function),   \
      make_tuple(static_cast<TX_SIZE>(TX_4X16), &function),  \
      make_tuple(static_cast<TX_SIZE>(TX_8X4), &function),   \
      make_tuple(static_cast<TX_SIZE>(TX_8X8), &function),   \
      make_tuple(static_cast<TX_SIZE>(TX_8X16), &function),  \
      make_tuple(static_cast<TX_SIZE>(TX_8X32), &function),  \
      make_tuple(static_cast<TX_SIZE>(TX_16X4), &function),  \
      make_tuple(static_cast<TX_SIZE>(TX_16X8), &function),  \
      make_tuple(static_cast<TX_SIZE>(TX_16X16), &function), \
      make_tuple(static_cast<TX_SIZE>(TX_16X32), &function), \
      make_tuple(static_cast<TX_SIZE>(TX_32X8), &function),  \
      make_tuple(static_cast<TX_SIZE>(TX_32X16), &function), \
      make_tuple(static_cast<TX_SIZE>(TX_32X32), &function)

#define ALL_CFL_TX_SIZES_SUBSAMPLE(fun420, fun422, fun444)                   \
  make_tuple(static_cast<TX_SIZE>(TX_4X4), &fun420, &fun422, &fun444),       \
      make_tuple(static_cast<TX_SIZE>(TX_4X8), &fun420, &fun422, &fun444),   \
      make_tuple(static_cast<TX_SIZE>(TX_4X16), &fun420, &fun422, &fun444),  \
      make_tuple(static_cast<TX_SIZE>(TX_8X4), &fun420, &fun422, &fun444),   \
      make_tuple(static_cast<TX_SIZE>(TX_8X8), &fun420, &fun422, &fun444),   \
      make_tuple(static_cast<TX_SIZE>(TX_8X16), &fun420, &fun422, &fun444),  \
      make_tuple(static_cast<TX_SIZE>(TX_8X32), &fun420, &fun422, &fun444),  \
      make_tuple(static_cast<TX_SIZE>(TX_16X4), &fun420, &fun422, &fun444),  \
      make_tuple(static_cast<TX_SIZE>(TX_16X8), &fun420, &fun422, &fun444),  \
      make_tuple(static_cast<TX_SIZE>(TX_16X16), &fun420, &fun422, &fun444), \
      make_tuple(static_cast<TX_SIZE>(TX_16X32), &fun420, &fun422, &fun444), \
      make_tuple(static_cast<TX_SIZE>(TX_32X8), &fun420, &fun422, &fun444),  \
      make_tuple(static_cast<TX_SIZE>(TX_32X16), &fun420, &fun422, &fun444), \
      make_tuple(static_cast<TX_SIZE>(TX_32X32), &fun420, &fun422, &fun444)

namespace {

template <typename A>
static void assert_eq(const A *a, const A *b, int width, int height,
                      int stride = CFL_BUF_LINE) {
  for (int j = 0; j < height; j++) {
    for (int i = 0; i < width; i++) {
      ASSERT_EQ(a[j * stride + i], b[j * stride + i]);
    }
  }
}

static void assertFaster(int ref_elapsed_time, int elapsed_time) {
  EXPECT_GT(ref_elapsed_time, elapsed_time)
      << "Error: CFLSubtractSpeedTest, SIMD slower than C." << std::endl
      << "C time: " << ref_elapsed_time << " us" << std::endl
      << "SIMD time: " << elapsed_time << " us" << std::endl;
}

static void printSpeed(int ref_elapsed_time, int elapsed_time, int width,
                       int height) {
  std::cout.precision(2);
  std::cout << "[          ] " << width << "x" << height
            << ": C time = " << ref_elapsed_time
            << " us, SIMD time = " << elapsed_time << " us"
            << " (~" << ref_elapsed_time / (double)elapsed_time << "x) "
            << std::endl;
}

class CFLTest {
 public:
  virtual ~CFLTest() = default;
  void init(TX_SIZE tx) {
    tx_size = tx;
    width = tx_size_wide[tx_size];
    height = tx_size_high[tx_size];
    rnd.Reset(ACMRandom::DeterministicSeed());
  }

 protected:
  TX_SIZE tx_size;
  int width;
  int height;
  ACMRandom rnd;
};

template <typename I>
class CFLTestWithData : public CFLTest {
 public:
  ~CFLTestWithData() override = default;

 protected:
  I data[CFL_BUF_SQUARE];
  I data_ref[CFL_BUF_SQUARE];
  void randData(I (ACMRandom::*random)()) {
    for (int j = 0; j < this->height; j++) {
      for (int i = 0; i < this->width; i++) {
        const I d = (this->rnd.*random)();
        data[j * CFL_BUF_LINE + i] = d;
        data_ref[j * CFL_BUF_LINE + i] = d;
      }
    }
  }
};

template <typename I>
class CFLTestWithAlignedData : public CFLTest {
 public:
  ~CFLTestWithAlignedData() override {
    aom_free(chroma_pels_ref);
    aom_free(sub_luma_pels_ref);
    aom_free(chroma_pels);
    aom_free(sub_luma_pels);
  }

 protected:
  void init() {
    chroma_pels_ref =
        reinterpret_cast<I *>(aom_memalign(32, sizeof(I) * CFL_BUF_SQUARE));
    ASSERT_NE(chroma_pels_ref, nullptr);
    chroma_pels =
        reinterpret_cast<I *>(aom_memalign(32, sizeof(I) * CFL_BUF_SQUARE));
    ASSERT_NE(chroma_pels, nullptr);
    sub_luma_pels_ref = reinterpret_cast<int16_t *>(
        aom_memalign(32, sizeof(int16_t) * CFL_BUF_SQUARE));
    ASSERT_NE(sub_luma_pels_ref, nullptr);
    sub_luma_pels = reinterpret_cast<int16_t *>(
        aom_memalign(32, sizeof(int16_t) * CFL_BUF_SQUARE));
    ASSERT_NE(sub_luma_pels, nullptr);
    memset(chroma_pels_ref, 0, sizeof(I) * CFL_BUF_SQUARE);
    memset(chroma_pels, 0, sizeof(I) * CFL_BUF_SQUARE);
    memset(sub_luma_pels_ref, 0, sizeof(int16_t) * CFL_BUF_SQUARE);
    memset(sub_luma_pels, 0, sizeof(int16_t) * CFL_BUF_SQUARE);
  }

  I *chroma_pels_ref;
  I *chroma_pels;
  int16_t *sub_luma_pels_ref;
  int16_t *sub_luma_pels;
  int alpha_q3;
  I dc;
  void randData(int bd) {
    alpha_q3 = this->rnd(33) - 16;
    dc = this->rnd(1 << bd);
    for (int j = 0; j < this->height; j++) {
      for (int i = 0; i < this->width; i++) {
        chroma_pels[j * CFL_BUF_LINE + i] = dc;
        chroma_pels_ref[j * CFL_BUF_LINE + i] = dc;
        sub_luma_pels_ref[j * CFL_BUF_LINE + i] =
            sub_luma_pels[j * CFL_BUF_LINE + i] = this->rnd(1 << (bd + 3));
      }
    }
  }

  template <typename PredictFn, typename RefFn>
  void runUnalignedPredictTest(int bd, PredictFn fn, RefFn ref_fn) {
    constexpr int kOffset = 1;
    constexpr int kDstStride = CFL_BUF_LINE + 1;
    constexpr int kChromaSize = kDstStride * CFL_BUF_LINE + kOffset;
    constexpr I kSentinel = static_cast<I>(sizeof(I) == 1 ? 0x5A : 0x5A5A);
    DECLARE_ALIGNED(32, int16_t, sub_buf[CFL_BUF_SQUARE + kOffset]) = {};
    DECLARE_ALIGNED(32, I, chroma_buf[kChromaSize]);
    DECLARE_ALIGNED(32, I, chroma_ref_buf[kChromaSize]);
    int16_t *const sub = sub_buf + kOffset;
    I *const chroma = chroma_buf + kOffset;
    I *const chroma_ref = chroma_ref_buf + kOffset;
    for (int it = 0; it < NUM_ITERATIONS; it++) {
      for (int k = 0; k < kChromaSize; k++) {
        chroma_buf[k] = kSentinel;
        chroma_ref_buf[k] = kSentinel;
      }
      alpha_q3 = this->rnd(33) - 16;
      dc = this->rnd(1 << bd);
      for (int j = 0; j < this->height; j++) {
        for (int i = 0; i < this->width; i++) {
          chroma[j * kDstStride + i] = dc;
          chroma_ref[j * kDstStride + i] = dc;
          sub[j * CFL_BUF_LINE + i] =
              this->rnd(1 << (bd + 3)) - (1 << (bd + 2));
        }
      }
      fn(sub, chroma, kDstStride);
      ref_fn(sub, chroma_ref, kDstStride);
      ASSERT_EQ(chroma_buf[0], kSentinel);
      ASSERT_NO_FATAL_FAILURE(assert_eq<I>(chroma, chroma_ref, kDstStride,
                                           CFL_BUF_LINE, kDstStride));
    }
  }
};

using sub_avg_fn = cfl_subtract_average_fn (*)(TX_SIZE tx_size);
using sub_avg_param = std::tuple<TX_SIZE, sub_avg_fn>;
class CFLSubAvgTest : public ::testing::TestWithParam<sub_avg_param>,
                      public CFLTestWithData<uint16_t> {
 public:
  void SetUp() override {
    CFLTest::init(std::get<0>(this->GetParam()));
    sub_avg = std::get<1>(this->GetParam())(tx_size);
    sub_avg_ref = cfl_get_subtract_average_fn_c(tx_size);
  }
  ~CFLSubAvgTest() override = default;

 protected:
  cfl_subtract_average_fn sub_avg;
  cfl_subtract_average_fn sub_avg_ref;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CFLSubAvgTest);

TEST_P(CFLSubAvgTest, SubAvgTest) {
  int16_t dst[CFL_BUF_SQUARE];
  int16_t dst_ref[CFL_BUF_SQUARE];
  for (int it = 0; it < NUM_ITERATIONS; it++) {
    randData(&ACMRandom::Rand15);
    sub_avg(data, dst);
    sub_avg_ref(data_ref, dst_ref);
    assert_eq<int16_t>(dst, dst_ref, width, height);
  }
}

TEST_P(CFLSubAvgTest, DISABLED_SubAvgSpeedTest) {
  int16_t dst[CFL_BUF_SQUARE];
  int16_t dst_ref[CFL_BUF_SQUARE];
  aom_usec_timer ref_timer;
  aom_usec_timer timer;
  randData(&ACMRandom::Rand15);
  aom_usec_timer_start(&ref_timer);
  for (int k = 0; k < NUM_ITERATIONS_SPEED; k++) {
    sub_avg_ref(data_ref, dst_ref);
  }
  aom_usec_timer_mark(&ref_timer);
  int ref_elapsed_time = (int)aom_usec_timer_elapsed(&ref_timer);
  aom_usec_timer_start(&timer);
  for (int k = 0; k < NUM_ITERATIONS_SPEED; k++) {
    sub_avg(data, dst);
  }
  aom_usec_timer_mark(&timer);
  int elapsed_time = (int)aom_usec_timer_elapsed(&timer);
  printSpeed(ref_elapsed_time, elapsed_time, width, height);
  assertFaster(ref_elapsed_time, elapsed_time);
}

template <typename S, typename T, typename I>
class CFLSubsampleTest : public ::testing::TestWithParam<S>,
                         public CFLTestWithData<I> {
 public:
  void SetUp() override {
    CFLTest::init(std::get<0>(this->GetParam()));
    fun_420 = std::get<1>(this->GetParam())(this->tx_size);
    fun_422 = std::get<2>(this->GetParam())(this->tx_size);
    fun_444 = std::get<3>(this->GetParam())(this->tx_size);
  }

 protected:
  T fun_420;
  T fun_422;
  T fun_444;
  T fun_420_ref;
  T fun_422_ref;
  T fun_444_ref;

  void subsampleTest(T fun, T fun_ref, int sub_width, int sub_height,
                     I (ACMRandom::*random)()) {
    uint16_t sub_luma_pels[CFL_BUF_SQUARE];
    uint16_t sub_luma_pels_ref[CFL_BUF_SQUARE];

    for (int it = 0; it < NUM_ITERATIONS; it++) {
      CFLTestWithData<I>::randData(random);
      fun(this->data, CFL_BUF_LINE, sub_luma_pels);
      fun_ref(this->data_ref, CFL_BUF_LINE, sub_luma_pels_ref);
      assert_eq<uint16_t>(sub_luma_pels, sub_luma_pels_ref, sub_width,
                          sub_height);
    }
  }

  void subsampleSpeedTest(T fun, T fun_ref, I (ACMRandom::*random)()) {
    uint16_t sub_luma_pels[CFL_BUF_SQUARE];
    uint16_t sub_luma_pels_ref[CFL_BUF_SQUARE];
    aom_usec_timer ref_timer;
    aom_usec_timer timer;

    CFLTestWithData<I>::randData(random);
    aom_usec_timer_start(&ref_timer);
    for (int k = 0; k < NUM_ITERATIONS_SPEED; k++) {
      fun_ref(this->data_ref, CFL_BUF_LINE, sub_luma_pels_ref);
    }
    aom_usec_timer_mark(&ref_timer);
    int ref_elapsed_time = (int)aom_usec_timer_elapsed(&ref_timer);
    aom_usec_timer_start(&timer);
    for (int k = 0; k < NUM_ITERATIONS_SPEED; k++) {
      fun(this->data, CFL_BUF_LINE, sub_luma_pels);
    }
    aom_usec_timer_mark(&timer);
    int elapsed_time = (int)aom_usec_timer_elapsed(&timer);
    printSpeed(ref_elapsed_time, elapsed_time, this->width, this->height);
    assertFaster(ref_elapsed_time, elapsed_time);
  }
};

using get_subsample_lbd_fn = cfl_subsample_lbd_fn (*)(TX_SIZE tx_size);
using subsample_lbd_param =
    std::tuple<TX_SIZE, get_subsample_lbd_fn, get_subsample_lbd_fn,
               get_subsample_lbd_fn>;
class CFLSubsampleLBDTest
    : public CFLSubsampleTest<subsample_lbd_param, cfl_subsample_lbd_fn,
                              uint8_t> {
 public:
  ~CFLSubsampleLBDTest() override = default;
  void SetUp() override {
    CFLSubsampleTest::SetUp();
    fun_420_ref = cfl_get_luma_subsampling_420_lbd_c(tx_size);
    fun_422_ref = cfl_get_luma_subsampling_422_lbd_c(tx_size);
    fun_444_ref = cfl_get_luma_subsampling_444_lbd_c(tx_size);
  }
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CFLSubsampleLBDTest);

TEST_P(CFLSubsampleLBDTest, SubsampleLBD420Test) {
  subsampleTest(fun_420, fun_420_ref, width >> 1, height >> 1,
                &ACMRandom::Rand8);
}

TEST_P(CFLSubsampleLBDTest, DISABLED_SubsampleLBD420SpeedTest) {
  subsampleSpeedTest(fun_420, fun_420_ref, &ACMRandom::Rand8);
}

TEST_P(CFLSubsampleLBDTest, SubsampleLBD422Test) {
  subsampleTest(fun_422, fun_422_ref, width >> 1, height, &ACMRandom::Rand8);
}

TEST_P(CFLSubsampleLBDTest, DISABLED_SubsampleLBD422SpeedTest) {
  subsampleSpeedTest(fun_422, fun_422_ref, &ACMRandom::Rand8);
}

TEST_P(CFLSubsampleLBDTest, SubsampleLBD444Test) {
  subsampleTest(fun_444, fun_444_ref, width, height, &ACMRandom::Rand8);
}

TEST_P(CFLSubsampleLBDTest, DISABLED_SubsampleLBD444SpeedTest) {
  subsampleSpeedTest(fun_444, fun_444_ref, &ACMRandom::Rand8);
}

#if CONFIG_AV1_HIGHBITDEPTH
using get_subsample_hbd_fn = cfl_subsample_hbd_fn (*)(TX_SIZE tx_size);
using subsample_hbd_param =
    std::tuple<TX_SIZE, get_subsample_hbd_fn, get_subsample_hbd_fn,
               get_subsample_hbd_fn>;
class CFLSubsampleHBDTest
    : public CFLSubsampleTest<subsample_hbd_param, cfl_subsample_hbd_fn,
                              uint16_t> {
 public:
  ~CFLSubsampleHBDTest() override = default;
  void SetUp() override {
    CFLSubsampleTest::SetUp();
    fun_420_ref = cfl_get_luma_subsampling_420_hbd_c(tx_size);
    fun_422_ref = cfl_get_luma_subsampling_422_hbd_c(tx_size);
    fun_444_ref = cfl_get_luma_subsampling_444_hbd_c(tx_size);
  }
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CFLSubsampleHBDTest);

TEST_P(CFLSubsampleHBDTest, SubsampleHBD420Test) {
  subsampleTest(fun_420, fun_420_ref, width >> 1, height >> 1,
                &ACMRandom::Rand12);
}

TEST_P(CFLSubsampleHBDTest, DISABLED_SubsampleHBD420SpeedTest) {
  subsampleSpeedTest(fun_420, fun_420_ref, &ACMRandom::Rand12);
}

TEST_P(CFLSubsampleHBDTest, SubsampleHBD422Test) {
  subsampleTest(fun_422, fun_422_ref, width >> 1, height, &ACMRandom::Rand12);
}

TEST_P(CFLSubsampleHBDTest, DISABLED_SubsampleHBD422SpeedTest) {
  subsampleSpeedTest(fun_422, fun_422_ref, &ACMRandom::Rand12);
}

TEST_P(CFLSubsampleHBDTest, SubsampleHBD444Test) {
  subsampleTest(fun_444, fun_444_ref, width, height, &ACMRandom::Rand12);
}

TEST_P(CFLSubsampleHBDTest, DISABLED_SubsampleHBD444SpeedTest) {
  subsampleSpeedTest(fun_444, fun_444_ref, &ACMRandom::Rand12);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

using get_predict_fn = cfl_predict_lbd_fn (*)(TX_SIZE tx_size);
using predict_param = std::tuple<TX_SIZE, get_predict_fn>;
class CFLPredictTest : public ::testing::TestWithParam<predict_param>,
                       public CFLTestWithAlignedData<uint8_t> {
 public:
  void SetUp() override {
    CFLTest::init(std::get<0>(this->GetParam()));
    CFLTestWithAlignedData::init();
    predict = std::get<1>(this->GetParam())(tx_size);
    predict_ref = cfl_get_predict_lbd_fn_c(tx_size);
  }
  ~CFLPredictTest() override = default;

 protected:
  cfl_predict_lbd_fn predict;
  cfl_predict_lbd_fn predict_ref;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CFLPredictTest);

TEST_P(CFLPredictTest, PredictTest) {
  for (int it = 0; it < NUM_ITERATIONS; it++) {
    randData(8);
    predict(sub_luma_pels, chroma_pels, CFL_BUF_LINE, alpha_q3);
    predict_ref(sub_luma_pels_ref, chroma_pels_ref, CFL_BUF_LINE, alpha_q3);
    assert_eq<uint8_t>(chroma_pels, chroma_pels_ref, width, height);
  }
}

TEST_P(CFLPredictTest, PredictReadsOnlyFirstDcPixelTest) {
  for (int it = 0; it < NUM_ITERATIONS; it++) {
    randData(8);
    if (it == 0) {
      dc = 0x12;
      for (int j = 0; j < height; j++) {
        for (int i = 0; i < width; i++) {
          chroma_pels_ref[j * CFL_BUF_LINE + i] = dc;
        }
      }
    }
    predict_ref(sub_luma_pels_ref, chroma_pels_ref, CFL_BUF_LINE, alpha_q3);

    for (int j = 0; j < height; j++) {
      for (int i = 0; i < width; i++) {
        chroma_pels[j * CFL_BUF_LINE + i] = 0xA5;
      }
    }
    chroma_pels[0] = dc;
    predict(sub_luma_pels, chroma_pels, CFL_BUF_LINE, alpha_q3);
    assert_eq<uint8_t>(chroma_pels, chroma_pels_ref, width, height);

    for (int j = 0; j < height; j++) {
      for (int i = 0; i < width; i++) {
        chroma_pels[j * CFL_BUF_LINE + i] = 0xA5;
      }
    }
    chroma_pels[0] = dc;
    predict_ref(sub_luma_pels, chroma_pels, CFL_BUF_LINE, alpha_q3);
    assert_eq<uint8_t>(chroma_pels, chroma_pels_ref, width, height);
  }
}

TEST(CFLPredictCTest, PredictReadsOnlyFirstDcPixelTest) {
  static constexpr TX_SIZE kCflTxSizes[] = {
    TX_4X4,  TX_4X8,  TX_4X16,  TX_8X4,   TX_8X8,  TX_8X16,  TX_8X32,
    TX_16X4, TX_16X8, TX_16X16, TX_16X32, TX_32X8, TX_32X16, TX_32X32,
  };
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  uint8_t ref_buf[CFL_BUF_SQUARE] = { 0 };
  uint8_t tst_buf[CFL_BUF_SQUARE] = { 0 };
  int16_t ac_buf[CFL_BUF_SQUARE] = { 0 };
  for (TX_SIZE tx_size : kCflTxSizes) {
    const int width = tx_size_wide[tx_size];
    const int height = tx_size_high[tx_size];
    const cfl_predict_lbd_fn predict_c = cfl_get_predict_lbd_fn_c(tx_size);
    const int alpha_q3 = rnd(33) - 16;
    const uint8_t dc = 0x12;
    for (int j = 0; j < height; j++) {
      for (int i = 0; i < width; i++) {
        ac_buf[j * CFL_BUF_LINE + i] =
            static_cast<int16_t>((rnd.Rand16() % 4081) - 2040);
        ref_buf[j * CFL_BUF_LINE + i] = dc;
        tst_buf[j * CFL_BUF_LINE + i] = 0xA5;
      }
    }
    tst_buf[0] = dc;
    predict_c(ac_buf, ref_buf, CFL_BUF_LINE, alpha_q3);
    predict_c(ac_buf, tst_buf, CFL_BUF_LINE, alpha_q3);
    assert_eq<uint8_t>(tst_buf, ref_buf, width, height);
  }
}

TEST_P(CFLPredictTest, PredictSignedAndStrideTest) {
  constexpr int kMaxStride = 64;
  constexpr int kGuard = 16;
  constexpr uint8_t kCanary = 0xa5;
  DECLARE_ALIGNED(32, uint8_t, dst_buf[kMaxStride * CFL_BUF_LINE + 2 * kGuard]);
  DECLARE_ALIGNED(32, uint8_t, ref_buf[kMaxStride * CFL_BUF_LINE + 2 * kGuard]);
  const int strides[] = { width, kMaxStride };

  // Test extreme signed ac_q3 in [-2040, 2040], alpha_q3 in [-16, 16], and
  // both negative and positive saturation across non-CFL_BUF_LINE strides.
  const int16_t extreme_ac[] = { -2040, -2039, -1025, -33,  -32,  -1,  0,
                                 1,     31,    32,    1025, 2039, 2040 };
  const int extreme_alphas[] = { -16, -15, -7, -1, 0, 1, 7, 15, 16 };
  const uint8_t extreme_dcs[] = { 0, 1, 128, 254, 255 };

  for (int stride : strides) {
    const int buf_bytes = stride * height;
    for (int alpha : extreme_alphas) {
      for (uint8_t dc_val : extreme_dcs) {
        memset(dst_buf, kCanary, sizeof(dst_buf));
        memset(ref_buf, kCanary, sizeof(ref_buf));
        uint8_t *const dst = dst_buf + kGuard;
        uint8_t *const ref = ref_buf + kGuard;
        for (int j = 0; j < height; ++j) {
          for (int i = 0; i < width; ++i) {
            const int16_t ac =
                extreme_ac[(j * width + i) %
                           static_cast<int>(sizeof(extreme_ac) /
                                            sizeof(extreme_ac[0]))];
            sub_luma_pels[j * CFL_BUF_LINE + i] = ac;
            sub_luma_pels_ref[j * CFL_BUF_LINE + i] = ac;
            dst[j * stride + i] = dc_val;
            ref[j * stride + i] = dc_val;
          }
        }
        predict(sub_luma_pels, dst, stride, alpha);
        predict_ref(sub_luma_pels_ref, ref, stride, alpha);
        ASSERT_EQ(memcmp(dst_buf, ref_buf, buf_bytes + 2 * kGuard), 0)
            << width << "x" << height << " stride=" << stride
            << " alpha=" << alpha << " dc=" << static_cast<int>(dc_val);
      }
    }

    for (int it = 0; it < NUM_ITERATIONS; ++it) {
      const int alpha = this->rnd(33) - 16;
      const uint8_t dc_val = this->rnd.Rand8();
      memset(dst_buf, kCanary, sizeof(dst_buf));
      memset(ref_buf, kCanary, sizeof(ref_buf));
      uint8_t *const dst = dst_buf + kGuard;
      uint8_t *const ref = ref_buf + kGuard;
      for (int j = 0; j < height; ++j) {
        for (int i = 0; i < width; ++i) {
          const int16_t ac = static_cast<int16_t>(this->rnd(4081) - 2040);
          sub_luma_pels[j * CFL_BUF_LINE + i] = ac;
          sub_luma_pels_ref[j * CFL_BUF_LINE + i] = ac;
          dst[j * stride + i] = dc_val;
          ref[j * stride + i] = dc_val;
        }
      }
      predict(sub_luma_pels, dst, stride, alpha);
      predict_ref(sub_luma_pels_ref, ref, stride, alpha);
      ASSERT_EQ(memcmp(dst_buf, ref_buf, buf_bytes + 2 * kGuard), 0)
          << width << "x" << height << " stride=" << stride << " it=" << it;
    }
  }
}

TEST_P(CFLPredictTest, PredictUnalignedTest) {
  runUnalignedPredictTest(
      8,
      [&](const int16_t *sub, uint8_t *chroma, int stride) {
        predict(sub, chroma, stride, alpha_q3);
      },
      [&](const int16_t *sub, uint8_t *chroma, int stride) {
        predict_ref(sub, chroma, stride, alpha_q3);
      });
}

TEST_P(CFLPredictTest, DISABLED_PredictSpeedTest) {
  aom_usec_timer ref_timer;
  aom_usec_timer timer;
  randData(8);
  aom_usec_timer_start(&ref_timer);
  for (int k = 0; k < NUM_ITERATIONS_SPEED; k++) {
    predict_ref(sub_luma_pels_ref, chroma_pels_ref, CFL_BUF_LINE, alpha_q3);
  }
  aom_usec_timer_mark(&ref_timer);
  int ref_elapsed_time = (int)aom_usec_timer_elapsed(&ref_timer);

  aom_usec_timer_start(&timer);
  for (int k = 0; k < NUM_ITERATIONS_SPEED; k++) {
    predict(sub_luma_pels, chroma_pels, CFL_BUF_LINE, alpha_q3);
  }
  aom_usec_timer_mark(&timer);
  int elapsed_time = (int)aom_usec_timer_elapsed(&timer);
  printSpeed(ref_elapsed_time, elapsed_time, width, height);
  assertFaster(ref_elapsed_time, elapsed_time);
}

#if CONFIG_AV1_HIGHBITDEPTH
using get_predict_fn_hbd = cfl_predict_hbd_fn (*)(TX_SIZE tx_size);
using predict_param_hbd = std::tuple<TX_SIZE, get_predict_fn_hbd>;
class CFLPredictHBDTest : public ::testing::TestWithParam<predict_param_hbd>,
                          public CFLTestWithAlignedData<uint16_t> {
 public:
  void SetUp() override {
    CFLTest::init(std::get<0>(this->GetParam()));
    CFLTestWithAlignedData::init();
    predict = std::get<1>(this->GetParam())(tx_size);
    predict_ref = cfl_get_predict_hbd_fn_c(tx_size);
  }
  ~CFLPredictHBDTest() override = default;

 protected:
  cfl_predict_hbd_fn predict;
  cfl_predict_hbd_fn predict_ref;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CFLPredictHBDTest);

TEST_P(CFLPredictHBDTest, PredictHBDTest) {
  int bd = 12;
  for (int it = 0; it < NUM_ITERATIONS; it++) {
    randData(bd);
    predict(sub_luma_pels, chroma_pels, CFL_BUF_LINE, alpha_q3, bd);
    predict_ref(sub_luma_pels_ref, chroma_pels_ref, CFL_BUF_LINE, alpha_q3, bd);
    assert_eq<uint16_t>(chroma_pels, chroma_pels_ref, width, height);
  }
}

TEST_P(CFLPredictHBDTest, PredictHBDUnalignedTest) {
  const int bd = 12;
  runUnalignedPredictTest(
      bd,
      [&](const int16_t *sub, uint16_t *chroma, int stride) {
        predict(sub, chroma, stride, alpha_q3, bd);
      },
      [&](const int16_t *sub, uint16_t *chroma, int stride) {
        predict_ref(sub, chroma, stride, alpha_q3, bd);
      });
}

TEST_P(CFLPredictHBDTest, DISABLED_PredictHBDSpeedTest) {
  aom_usec_timer ref_timer;
  aom_usec_timer timer;
  const int bd = 12;
  randData(bd);
  aom_usec_timer_start(&ref_timer);
  for (int k = 0; k < NUM_ITERATIONS_SPEED; k++) {
    predict_ref(sub_luma_pels_ref, chroma_pels_ref, CFL_BUF_LINE, alpha_q3, bd);
  }
  aom_usec_timer_mark(&ref_timer);
  int ref_elapsed_time = (int)aom_usec_timer_elapsed(&ref_timer);

  aom_usec_timer_start(&timer);
  for (int k = 0; k < NUM_ITERATIONS_SPEED; k++) {
    predict(sub_luma_pels, chroma_pels, CFL_BUF_LINE, alpha_q3, bd);
  }
  aom_usec_timer_mark(&timer);
  int elapsed_time = (int)aom_usec_timer_elapsed(&timer);
  printSpeed(ref_elapsed_time, elapsed_time, width, height);
  assertFaster(ref_elapsed_time, elapsed_time);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

#if HAVE_SSE2
const sub_avg_param sub_avg_sizes_sse2[] = { ALL_CFL_TX_SIZES(
    cfl_get_subtract_average_fn_sse2) };

INSTANTIATE_TEST_SUITE_P(SSE2, CFLSubAvgTest,
                         ::testing::ValuesIn(sub_avg_sizes_sse2));

#endif

#if HAVE_SSSE3
const subsample_lbd_param subsample_lbd_sizes_ssse3[] = {
  ALL_CFL_TX_SIZES_SUBSAMPLE(cfl_get_luma_subsampling_420_lbd_ssse3,
                             cfl_get_luma_subsampling_422_lbd_ssse3,
                             cfl_get_luma_subsampling_444_lbd_ssse3)
};

const predict_param predict_sizes_ssse3[] = { ALL_CFL_TX_SIZES(
    cfl_get_predict_lbd_fn_ssse3) };

INSTANTIATE_TEST_SUITE_P(SSSE3, CFLSubsampleLBDTest,
                         ::testing::ValuesIn(subsample_lbd_sizes_ssse3));

INSTANTIATE_TEST_SUITE_P(SSSE3, CFLPredictTest,
                         ::testing::ValuesIn(predict_sizes_ssse3));

#if CONFIG_AV1_HIGHBITDEPTH
const subsample_hbd_param subsample_hbd_sizes_ssse3[] = {
  ALL_CFL_TX_SIZES_SUBSAMPLE(cfl_get_luma_subsampling_420_hbd_ssse3,
                             cfl_get_luma_subsampling_422_hbd_ssse3,
                             cfl_get_luma_subsampling_444_hbd_ssse3)
};

const predict_param_hbd predict_sizes_hbd_ssse3[] = { ALL_CFL_TX_SIZES(
    cfl_get_predict_hbd_fn_ssse3) };

INSTANTIATE_TEST_SUITE_P(SSSE3, CFLSubsampleHBDTest,
                         ::testing::ValuesIn(subsample_hbd_sizes_ssse3));

INSTANTIATE_TEST_SUITE_P(SSSE3, CFLPredictHBDTest,
                         ::testing::ValuesIn(predict_sizes_hbd_ssse3));
#endif  // CONFIG_AV1_HIGHBITDEPTH
#endif  // HAVE_SSSE3

#if HAVE_AVX2
const sub_avg_param sub_avg_sizes_avx2[] = { ALL_CFL_TX_SIZES(
    cfl_get_subtract_average_fn_avx2) };

const subsample_lbd_param subsample_lbd_sizes_avx2[] = {
  ALL_CFL_TX_SIZES_SUBSAMPLE(cfl_get_luma_subsampling_420_lbd_avx2,
                             cfl_get_luma_subsampling_422_lbd_avx2,
                             cfl_get_luma_subsampling_444_lbd_avx2)
};

const predict_param predict_sizes_avx2[] = { ALL_CFL_TX_SIZES(
    cfl_get_predict_lbd_fn_avx2) };

INSTANTIATE_TEST_SUITE_P(AVX2, CFLSubAvgTest,
                         ::testing::ValuesIn(sub_avg_sizes_avx2));

INSTANTIATE_TEST_SUITE_P(AVX2, CFLSubsampleLBDTest,
                         ::testing::ValuesIn(subsample_lbd_sizes_avx2));

INSTANTIATE_TEST_SUITE_P(AVX2, CFLPredictTest,
                         ::testing::ValuesIn(predict_sizes_avx2));

#if CONFIG_AV1_HIGHBITDEPTH
const subsample_hbd_param subsample_hbd_sizes_avx2[] = {
  ALL_CFL_TX_SIZES_SUBSAMPLE(cfl_get_luma_subsampling_420_hbd_avx2,
                             cfl_get_luma_subsampling_422_hbd_avx2,
                             cfl_get_luma_subsampling_444_hbd_avx2)
};

const predict_param_hbd predict_sizes_hbd_avx2[] = { ALL_CFL_TX_SIZES(
    cfl_get_predict_hbd_fn_avx2) };

INSTANTIATE_TEST_SUITE_P(AVX2, CFLSubsampleHBDTest,
                         ::testing::ValuesIn(subsample_hbd_sizes_avx2));

INSTANTIATE_TEST_SUITE_P(AVX2, CFLPredictHBDTest,
                         ::testing::ValuesIn(predict_sizes_hbd_avx2));
#endif  // CONFIG_AV1_HIGHBITDEPTH
#endif  // HAVE_AVX2

#if HAVE_NEON
const sub_avg_param sub_avg_sizes_neon[] = { ALL_CFL_TX_SIZES(
    cfl_get_subtract_average_fn_neon) };

const predict_param predict_sizes_neon[] = { ALL_CFL_TX_SIZES(
    cfl_get_predict_lbd_fn_neon) };

const subsample_lbd_param subsample_lbd_sizes_neon[] = {
  ALL_CFL_TX_SIZES_SUBSAMPLE(cfl_get_luma_subsampling_420_lbd_neon,
                             cfl_get_luma_subsampling_422_lbd_neon,
                             cfl_get_luma_subsampling_444_lbd_neon)
};

INSTANTIATE_TEST_SUITE_P(NEON, CFLSubAvgTest,
                         ::testing::ValuesIn(sub_avg_sizes_neon));

INSTANTIATE_TEST_SUITE_P(NEON, CFLSubsampleLBDTest,
                         ::testing::ValuesIn(subsample_lbd_sizes_neon));

INSTANTIATE_TEST_SUITE_P(NEON, CFLPredictTest,
                         ::testing::ValuesIn(predict_sizes_neon));

#if CONFIG_AV1_HIGHBITDEPTH
const subsample_hbd_param subsample_hbd_sizes_neon[] = {
  ALL_CFL_TX_SIZES_SUBSAMPLE(cfl_get_luma_subsampling_420_hbd_neon,
                             cfl_get_luma_subsampling_422_hbd_neon,
                             cfl_get_luma_subsampling_444_hbd_neon)
};

const predict_param_hbd predict_sizes_hbd_neon[] = { ALL_CFL_TX_SIZES(
    cfl_get_predict_hbd_fn_neon) };

INSTANTIATE_TEST_SUITE_P(NEON, CFLSubsampleHBDTest,
                         ::testing::ValuesIn(subsample_hbd_sizes_neon));

INSTANTIATE_TEST_SUITE_P(NEON, CFLPredictHBDTest,
                         ::testing::ValuesIn(predict_sizes_hbd_neon));
#endif  // CONFIG_AV1_HIGHBITDEPTH
#endif  // HAVE_NEON

#if HAVE_VSX
const sub_avg_param sub_avg_sizes_vsx[] = { ALL_CFL_TX_SIZES(
    cfl_get_subtract_average_fn_vsx) };

INSTANTIATE_TEST_SUITE_P(VSX, CFLSubAvgTest,
                         ::testing::ValuesIn(sub_avg_sizes_vsx));
#endif

#if CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY
static constexpr TX_SIZE kCflLbdTxSizes[] = {
  TX_4X4,  TX_4X8,  TX_8X4,  TX_4X16,  TX_16X4,  TX_8X8,   TX_8X16,
  TX_16X8, TX_8X32, TX_32X8, TX_16X16, TX_16X32, TX_32X16, TX_32X32,
};

TEST(CflLbd, DispatchAndFallback) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const int dst_stride = 64;
  DECLARE_ALIGNED(32, uint8_t, src_buf[32 * 48 + 16]);
  DECLARE_ALIGNED(32, uint8_t, dst[32 * 64]);
  DECLARE_ALIGNED(32, int16_t, src_diff[32 * 32]);
  DECLARE_ALIGNED(32, tran_low_t, coeff[32 * 32]);
  std::vector<CFL_CTX> ctxs(3);

  for (TX_SIZE tx_size : kCflLbdTxSizes) {
    const int w = tx_size_wide[tx_size];
    const int h = tx_size_high[tx_size];
    const int n_coeffs = tx_size_2d[tx_size];
    const cfl_predict_lbd_fn predict_lbd = cfl_get_predict_lbd_fn(tx_size);
    ASSERT_NE(predict_lbd, nullptr);
    const cfl_subtract_average_fn sub_avg =
        cfl_get_subtract_average_fn(tx_size);

    // Flat buffer (<= CFL_FLAT_AC_THRESHOLD = 31): returns 1, populates
    // ac_buf_q3, and preserves 0x5a5a padding canaries.
    CFL_CTX &cfl_flat = ctxs[0];
    CFL_CTX &cfl_flat_rtcd = ctxs[1];
    CFL_CTX &cfl_ref = ctxs[2];
    memset(&cfl_flat, 0, sizeof(cfl_flat));
    memset(&cfl_ref, 0, sizeof(cfl_ref));
    cfl_flat.buf_width = w;
    cfl_flat.buf_height = h;
    memset(cfl_flat.ac_buf_q3, 0x5a, sizeof(cfl_flat.ac_buf_q3));
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        cfl_flat.recon_buf_q3[y * CFL_BUF_LINE + x] =
            1000 + ((y & 1) ? CFL_FLAT_AC_THRESHOLD : -CFL_FLAT_AC_THRESHOLD);
      }
    }
    cfl_flat_rtcd = cfl_flat;
    cfl_ref = cfl_flat;
    sub_avg(cfl_ref.recon_buf_q3, cfl_ref.ac_buf_q3);
    EXPECT_EQ(av1_cfl_prepare_ac_lbd_c(&cfl_flat, tx_size), 1);
    EXPECT_EQ(cfl_flat.are_parameters_computed, 1);
    int rtcd_flat = -1;
    API_REGISTER_STATE_CHECK(
        rtcd_flat = av1_cfl_prepare_ac_lbd(&cfl_flat_rtcd, tx_size));
    EXPECT_EQ(rtcd_flat, 1);
    EXPECT_EQ(cfl_flat_rtcd.are_parameters_computed, 1);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        ASSERT_EQ(cfl_flat.ac_buf_q3[y * CFL_BUF_LINE + x],
                  cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x]);
        ASSERT_EQ(cfl_flat_rtcd.ac_buf_q3[y * CFL_BUF_LINE + x],
                  cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x]);
      }
      for (int x = w; x < CFL_BUF_LINE; ++x) {
        ASSERT_EQ(cfl_flat.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
        ASSERT_EQ(cfl_flat_rtcd.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
      }
    }
    for (int y = h; y < CFL_BUF_LINE; ++y) {
      for (int x = 0; x < CFL_BUF_LINE; ++x) {
        ASSERT_EQ(cfl_flat.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
        ASSERT_EQ(cfl_flat_rtcd.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
      }
    }

    // Exact non-flat boundary: negative-only -32 exceedance (balanced by +16)
    // and trailing-row +/-32 pair must both return 0.
    for (int edge_case = 0; edge_case < 2; ++edge_case) {
      CFL_CTX &cfl_edge = ctxs[0];
      CFL_CTX &cfl_edge_rtcd = ctxs[1];
      memset(&cfl_edge, 0, sizeof(cfl_edge));
      cfl_edge.buf_width = w;
      cfl_edge.buf_height = h;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          cfl_edge.recon_buf_q3[y * CFL_BUF_LINE + x] = 1000;
        }
      }
      if (edge_case == 0) {
        cfl_edge.recon_buf_q3[(h - 1) * CFL_BUF_LINE + (w - 3)] = 1000 + 16;
        cfl_edge.recon_buf_q3[(h - 1) * CFL_BUF_LINE + (w - 2)] = 1000 + 16;
        cfl_edge.recon_buf_q3[(h - 1) * CFL_BUF_LINE + (w - 1)] =
            1000 - (CFL_FLAT_AC_THRESHOLD + 1);
      } else {
        cfl_edge.recon_buf_q3[(h - 1) * CFL_BUF_LINE + (w - 2)] =
            1000 + CFL_FLAT_AC_THRESHOLD + 1;
        cfl_edge.recon_buf_q3[(h - 1) * CFL_BUF_LINE + (w - 1)] =
            1000 - (CFL_FLAT_AC_THRESHOLD + 1);
      }
      cfl_edge_rtcd = cfl_edge;
      EXPECT_EQ(av1_cfl_prepare_ac_lbd_c(&cfl_edge, tx_size), 0);
      EXPECT_EQ(cfl_edge.are_parameters_computed, 1);
      int rtcd_edge = -1;
      API_REGISTER_STATE_CHECK(
          rtcd_edge = av1_cfl_prepare_ac_lbd(&cfl_edge_rtcd, tx_size));
      EXPECT_EQ(rtcd_edge, 0);
      EXPECT_EQ(cfl_edge_rtcd.are_parameters_computed, 1);
    }

    // Non-flat correlated buffer (testing cfl_pad, 0x5a5a canaries, +/- alpha,
    // dc clipping extremes, and unaligned w < 16 / 16B-aligned w >= 16 src).
    static constexpr uint8_t kDcVals[3] = { 0, 128, 255 };
    for (int dir_idx = 0; dir_idx < 3; ++dir_idx) {
      const bool misalign = (dir_idx == 0 && w < 16);
      const int src_stride = misalign ? 37 : 48;
      uint8_t *const src = src_buf + (misalign ? 1 : 0);
      const int bw = (dir_idx == 0 && w > 4) ? (w - 4) : w;
      const int bh = (dir_idx == 0 && h > 4) ? (h - 4) : h;
      CFL_CTX &cfl_c = ctxs[0];
      CFL_CTX &cfl_rtcd = ctxs[1];
      memset(&cfl_c, 0, sizeof(cfl_c));
      memset(&cfl_ref, 0, sizeof(cfl_ref));
      cfl_c.buf_width = bw;
      cfl_c.buf_height = bh;
      memset(cfl_c.ac_buf_q3, 0x5a, sizeof(cfl_c.ac_buf_q3));
      for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
          cfl_c.recon_buf_q3[y * CFL_BUF_LINE + x] =
              static_cast<uint16_t>(rnd.Rand8() << 3);
        }
      }
      cfl_rtcd = cfl_c;
      cfl_ref.buf_width = w;
      cfl_ref.buf_height = h;
      for (int y = 0; y < h; ++y) {
        const int sy = (y < bh) ? y : (bh - 1);
        for (int x = 0; x < w; ++x) {
          const int sx = (x < bw) ? x : (bw - 1);
          cfl_ref.recon_buf_q3[y * CFL_BUF_LINE + x] =
              cfl_c.recon_buf_q3[sy * CFL_BUF_LINE + sx];
        }
      }
      sub_avg(cfl_ref.recon_buf_q3, cfl_ref.ac_buf_q3);

      const int prep_c = av1_cfl_prepare_ac_lbd_c(&cfl_c, tx_size);
      int prep_rtcd = -1;
      API_REGISTER_STATE_CHECK(prep_rtcd =
                                   av1_cfl_prepare_ac_lbd(&cfl_rtcd, tx_size));
      EXPECT_EQ(prep_c, 0);
      EXPECT_EQ(prep_rtcd, prep_c);
      EXPECT_EQ(cfl_c.are_parameters_computed, 1);
      EXPECT_EQ(cfl_rtcd.are_parameters_computed, 1);
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          ASSERT_EQ(cfl_c.ac_buf_q3[y * CFL_BUF_LINE + x],
                    cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x]);
          ASSERT_EQ(cfl_rtcd.ac_buf_q3[y * CFL_BUF_LINE + x],
                    cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x]);
        }
        for (int x = w; x < CFL_BUF_LINE; ++x) {
          ASSERT_EQ(cfl_c.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
          ASSERT_EQ(cfl_rtcd.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
        }
      }
      for (int y = h; y < CFL_BUF_LINE; ++y) {
        for (int x = 0; x < CFL_BUF_LINE; ++x) {
          ASSERT_EQ(cfl_c.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
          ASSERT_EQ(cfl_rtcd.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
        }
      }

      const uint8_t dc_val = kDcVals[dir_idx];
      const int target_alpha = (dir_idx & 1) ? -6 : 5;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const int pred =
              dc_val +
              ROUND_POWER_OF_TWO_SIGNED(
                  target_alpha * cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x], 6) +
              (static_cast<int>(rnd(5)) - 2);
          src[y * src_stride + x] =
              static_cast<uint8_t>(std::max(0, std::min(255, pred)));
        }
      }

      const int pick_c = av1_cfl_pick_plane_parameter_lbd_c(
          cfl_c.ac_buf_q3, src, src_stride, dc_val, tx_size);
      int pick_rtcd = -1;
      API_REGISTER_STATE_CHECK(
          pick_rtcd = av1_cfl_pick_plane_parameter_lbd(
              cfl_rtcd.ac_buf_q3, src, src_stride, dc_val, tx_size));

      TxfmParam txfm_param = {};
      txfm_param.tx_type = DCT_DCT;
      txfm_param.tx_size = tx_size;
      txfm_param.bd = 8;
      txfm_param.tx_set_type = EXT_TX_SET_ALL16;
      for (int y = 0; y < h; ++y) memset(dst + y * dst_stride, dc_val, w);
      aom_subtract_block(h, w, src_diff, w, src, src_stride, dst, dst_stride);
      av1_lowbd_fwd_txfm(src_diff, coeff, w, &txfm_param);
      int64_t best_cfl_cost = aom_satd(coeff, n_coeffs);
      int ref_idx = CFL_INDEX_ZERO;
      for (int si = 0; si < 2; ++si) {
        const int dir = si ? -1 : 1;
        for (int i = 1; i <= CFL_INDEX_ZERO; ++i) {
          const int alpha_q3 = dir * i;
          for (int y = 0; y < h; ++y) memset(dst + y * dst_stride, dc_val, w);
          predict_lbd(cfl_ref.ac_buf_q3, dst, dst_stride, alpha_q3);
          aom_subtract_block(h, w, src_diff, w, src, src_stride, dst,
                             dst_stride);
          av1_lowbd_fwd_txfm(src_diff, coeff, w, &txfm_param);
          const int64_t cfl_cost = aom_satd(coeff, n_coeffs);
          if (cfl_cost < best_cfl_cost) {
            best_cfl_cost = cfl_cost;
            ref_idx = CFL_INDEX_ZERO + alpha_q3;
          } else {
            break;
          }
        }
      }
      EXPECT_NE(ref_idx, CFL_INDEX_ZERO);
      EXPECT_EQ(pick_c, ref_idx);
      EXPECT_EQ(pick_rtcd, ref_idx);
    }
  }
}

TEST(CflLbd, ComputeDcValCflLbdMatchRef) {
  av1_init_intra_predictors();
  static constexpr int kSubsampling[3][2] = { { 1, 1 }, { 1, 0 }, { 0, 0 } };
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const int stride = 65;
  DECLARE_ALIGNED(32, uint8_t, buf[48 * 80]);
  DECLARE_ALIGNED(32, uint8_t, ref_dst[32 * 80]);
  uint8_t *const dst = buf + 2 * stride + 16;
  std::unique_ptr<MACROBLOCKD> xd(new MACROBLOCKD());
  YV12_BUFFER_CONFIG cur_buf = {};
  MB_MODE_INFO mbmi = {};
  MB_MODE_INFO *mi_ptr = &mbmi;

  for (TX_SIZE tx_size : kCflLbdTxSizes) {
    const int w = tx_size_wide[tx_size];
    const int h = tx_size_high[tx_size];
    const int right_cases[] = { w + 4, w, std::max(4, w - 4), 2, 0, -4 };
    const int bottom_cases[] = { h + 4, h, std::max(4, h - 4), 2, 0, -4 };

    for (int ss_idx = 0; ss_idx < 3; ++ss_idx) {
      const int ss_x = kSubsampling[ss_idx][0];
      const int ss_y = kSubsampling[ss_idx][1];
      const int plane = (ss_idx & 1) ? AOM_PLANE_V : AOM_PLANE_U;
      for (int avail = 0; avail < 4; ++avail) {
        const bool have_top = (avail & 1) != 0;
        const bool have_left = (avail & 2) != 0;
        for (int r_idx = 0; r_idx < 6; ++r_idx) {
          for (int b_idx = 0; b_idx < 6; ++b_idx) {
            for (int x = -1; x < w; ++x) dst[-stride + x] = rnd.Rand8();
            for (int y = 0; y < h; ++y) dst[y * stride - 1] = rnd.Rand8();

            memset(xd.get(), 0, sizeof(*xd));
            xd->cur_buf = &cur_buf;
            xd->bd = 8;
            xd->mi = &mi_ptr;
            // Deliberately invert luma vs chroma availability to catch
            // subsampling lookup mismatches across 4:2:0, 4:2:2, and 4:4:4.
            xd->chroma_up_available = have_top;
            xd->chroma_left_available = have_left;
            xd->up_available = !have_top;
            xd->left_available = !have_left;
            xd->plane[plane].dst.buf = dst;
            xd->plane[plane].dst.stride = stride;
            xd->plane[plane].subsampling_x = ss_x;
            xd->plane[plane].subsampling_y = ss_y;
            xd->plane[plane].width = w;
            xd->plane[plane].height = h;
            xd->mb_to_right_edge = (right_cases[r_idx] - w) * (1 << (3 + ss_x));
            xd->mb_to_bottom_edge =
                (bottom_cases[b_idx] - h) * (1 << (3 + ss_y));

            const uint8_t got_dc =
                av1_compute_dc_val_cfl_lbd(xd.get(), plane, tx_size);
            ref_dst[0] = static_cast<uint8_t>(got_dc ^ 0xa5);
            av1_predict_intra_block(xd.get(), BLOCK_INVALID, 0, w, h, tx_size,
                                    DC_PRED, 0, 0, FILTER_INTRA_MODES, dst,
                                    stride, ref_dst, 64, 0, 0, plane);
            ASSERT_EQ(got_dc, ref_dst[0])
                << w << "x" << h << " plane=" << plane << " ss=" << ss_x << "x"
                << ss_y << " top=" << have_top << " left=" << have_left
                << " right=" << right_cases[r_idx]
                << " bottom=" << bottom_cases[b_idx];
          }
        }
      }
    }
  }
}
#endif  // CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY
}  // namespace
