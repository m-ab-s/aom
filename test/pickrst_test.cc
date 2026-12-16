/*
 * Copyright (c) 2018, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <cstdint>
#include <cstring>
#include <tuple>

#include "gtest/gtest.h"

#include "test/register_state_check.h"
#include "test/acm_random.h"
#include "test/util.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_ports/aom_timer.h"
#include "av1/encoder/pickrst.h"

#define MAX_DATA_BLOCK 384

namespace pickrst_test_lowbd {
static const int kIterations = 100;

using lowbd_pixel_proj_error_func = int64_t (*)(
    const uint8_t *src8, int width, int height, int src_stride,
    const uint8_t *dat8, int dat_stride, int32_t *flt0, int flt0_stride,
    int32_t *flt1, int flt1_stride, int xq[2], const sgr_params_type *params);

////////////////////////////////////////////////////////////////////////////////
// 8 bit
////////////////////////////////////////////////////////////////////////////////

using PixelProjErrorTestParam = std::tuple<const lowbd_pixel_proj_error_func>;

class PixelProjErrorTest
    : public ::testing::TestWithParam<PixelProjErrorTestParam> {
 public:
  void SetUp() override {
    target_func_ = GET_PARAM(0);
    src_ = (uint8_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                  sizeof(*src_)));
    ASSERT_NE(src_, nullptr);
    dgd_ = (uint8_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                  sizeof(*dgd_)));
    ASSERT_NE(dgd_, nullptr);
    flt0_ = (int32_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                   sizeof(*flt0_)));
    ASSERT_NE(flt0_, nullptr);
    flt1_ = (int32_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                   sizeof(*flt1_)));
    ASSERT_NE(flt1_, nullptr);
  }
  void TearDown() override {
    aom_free(src_);
    aom_free(dgd_);
    aom_free(flt0_);
    aom_free(flt1_);
  }
  void RunPixelProjErrorTest(int32_t run_times);
  void RunPixelProjErrorTest_ExtremeValues();

 private:
  lowbd_pixel_proj_error_func target_func_;
  libaom_test::ACMRandom rng_;
  uint8_t *src_;
  uint8_t *dgd_;
  int32_t *flt0_;
  int32_t *flt1_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(PixelProjErrorTest);

void PixelProjErrorTest::RunPixelProjErrorTest(int32_t run_times) {
  int h_end = run_times != 1 ? 128 : (rng_.Rand16() % MAX_DATA_BLOCK) + 1;
  int v_end = run_times != 1 ? 128 : (rng_.Rand16() % MAX_DATA_BLOCK) + 1;
  const int dgd_stride = MAX_DATA_BLOCK;
  const int src_stride = MAX_DATA_BLOCK;
  const int flt0_stride = MAX_DATA_BLOCK;
  const int flt1_stride = MAX_DATA_BLOCK;
  sgr_params_type params;
  int xq[2];
  const int iters = run_times == 1 ? kIterations : 4;
  for (int iter = 0; iter < iters && !HasFatalFailure(); ++iter) {
    int64_t err_ref = 0, err_test = 1;
    for (int i = 0; i < MAX_DATA_BLOCK * MAX_DATA_BLOCK; ++i) {
      dgd_[i] = rng_.Rand8();
      src_[i] = rng_.Rand8();
      flt0_[i] = rng_.Rand15Signed();
      flt1_[i] = rng_.Rand15Signed();
    }
    xq[0] = rng_.Rand8() % (1 << SGRPROJ_PRJ_BITS);
    xq[1] = rng_.Rand8() % (1 << SGRPROJ_PRJ_BITS);
    params.r[0] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : (iter % 2);
    params.r[1] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : (iter / 2);
    params.s[0] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : (iter % 2);
    params.s[1] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : (iter / 2);
    uint8_t *dgd = dgd_;
    uint8_t *src = src_;

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      err_ref = av1_lowbd_pixel_proj_error_c(src, h_end, v_end, src_stride, dgd,
                                             dgd_stride, flt0_, flt0_stride,
                                             flt1_, flt1_stride, xq, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time1 = static_cast<double>(aom_usec_timer_elapsed(&timer));
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      err_test =
          target_func_(src, h_end, v_end, src_stride, dgd, dgd_stride, flt0_,
                       flt0_stride, flt1_, flt1_stride, xq, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time2 = static_cast<double>(aom_usec_timer_elapsed(&timer));
    if (run_times > 10) {
      printf("r0 %d r1 %d %3dx%-3d:%7.2f/%7.2fns (%3.2f)\n", params.r[0],
             params.r[1], h_end, v_end, time1, time2, time1 / time2);
    }
    ASSERT_EQ(err_ref, err_test);
  }
}

void PixelProjErrorTest::RunPixelProjErrorTest_ExtremeValues() {
  const int h_start = 0;
  int h_end = 192;
  const int v_start = 0;
  int v_end = 192;
  const int dgd_stride = MAX_DATA_BLOCK;
  const int src_stride = MAX_DATA_BLOCK;
  const int flt0_stride = MAX_DATA_BLOCK;
  const int flt1_stride = MAX_DATA_BLOCK;
  sgr_params_type params;
  int xq[2];
  const int iters = kIterations;
  for (int iter = 0; iter < iters && !HasFatalFailure(); ++iter) {
    int64_t err_ref = 0, err_test = 1;
    for (int i = 0; i < MAX_DATA_BLOCK * MAX_DATA_BLOCK; ++i) {
      dgd_[i] = 0;
      src_[i] = 255;
      flt0_[i] = rng_.Rand15Signed();
      flt1_[i] = rng_.Rand15Signed();
    }
    xq[0] = rng_.Rand8() % (1 << SGRPROJ_PRJ_BITS);
    xq[1] = rng_.Rand8() % (1 << SGRPROJ_PRJ_BITS);
    params.r[0] = rng_.Rand8() % MAX_RADIUS;
    params.r[1] = rng_.Rand8() % MAX_RADIUS;
    params.s[0] = rng_.Rand8() % MAX_RADIUS;
    params.s[1] = rng_.Rand8() % MAX_RADIUS;
    uint8_t *dgd = dgd_;
    uint8_t *src = src_;

    err_ref = av1_lowbd_pixel_proj_error_c(
        src, h_end - h_start, v_end - v_start, src_stride, dgd, dgd_stride,
        flt0_, flt0_stride, flt1_, flt1_stride, xq, &params);

    err_test = target_func_(src, h_end - h_start, v_end - v_start, src_stride,
                            dgd, dgd_stride, flt0_, flt0_stride, flt1_,
                            flt1_stride, xq, &params);

    ASSERT_EQ(err_ref, err_test);
  }
}

TEST_P(PixelProjErrorTest, RandomValues) { RunPixelProjErrorTest(1); }

TEST_P(PixelProjErrorTest, ExtremeValues) {
  RunPixelProjErrorTest_ExtremeValues();
}

TEST_P(PixelProjErrorTest, DISABLED_Speed) { RunPixelProjErrorTest(200000); }

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(SSE4_1, PixelProjErrorTest,
                         ::testing::Values(av1_lowbd_pixel_proj_error_sse4_1));
#endif  // HAVE_SSE4_1

#if HAVE_AVX2

INSTANTIATE_TEST_SUITE_P(AVX2, PixelProjErrorTest,
                         ::testing::Values(av1_lowbd_pixel_proj_error_avx2));
#endif  // HAVE_AVX2

#if HAVE_NEON

INSTANTIATE_TEST_SUITE_P(NEON, PixelProjErrorTest,
                         ::testing::Values(av1_lowbd_pixel_proj_error_neon));
#endif  // HAVE_NEON

using lowbd_finer_search_func = int64_t (*)(const uint8_t *src8, int width,
                                            int height, int src_stride,
                                            const uint8_t *dat8, int dat_stride,
                                            int32_t *flt0, int flt0_stride,
                                            int32_t *flt1, int flt1_stride,
                                            int start_step, int *xqd,
                                            const sgr_params_type *params);

static int64_t RefLowbdPixelProjError(const uint8_t *src, int width, int height,
                                      int src_stride, const uint8_t *dat,
                                      int dat_stride, const int32_t *flt0,
                                      int flt0_stride, const int32_t *flt1,
                                      int flt1_stride, const int *xqd,
                                      const sgr_params_type *params) {
  int xq[2];
  if (params->r[0] == 0) {
    xq[0] = 0;
    xq[1] = (1 << SGRPROJ_PRJ_BITS) - xqd[1];
  } else if (params->r[1] == 0) {
    xq[0] = xqd[0];
    xq[1] = 0;
  } else {
    xq[0] = xqd[0];
    xq[1] = (1 << SGRPROJ_PRJ_BITS) - xq[0] - xqd[1];
  }
  int64_t err = 0;
  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; ++j) {
      const int32_t u = (int32_t)dat[i * dat_stride + j] << SGRPROJ_RST_BITS;
      int32_t v = u << SGRPROJ_PRJ_BITS;
      if (params->r[0] > 0) v += xq[0] * (flt0[i * flt0_stride + j] - u);
      if (params->r[1] > 0) v += xq[1] * (flt1[i * flt1_stride + j] - u);
      const int32_t e =
          ROUND_POWER_OF_TWO(v, SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS) -
          src[i * src_stride + j];
      err += (int64_t)e * e;
    }
  }
  return err;
}

static int64_t RefFinerSearchPixelProjError(
    const uint8_t *src, int width, int height, int src_stride,
    const uint8_t *dat, int dat_stride, const int32_t *flt0, int flt0_stride,
    const int32_t *flt1, int flt1_stride, int start_step, int *xqd,
    const sgr_params_type *params) {
  int64_t err =
      RefLowbdPixelProjError(src, width, height, src_stride, dat, dat_stride,
                             flt0, flt0_stride, flt1, flt1_stride, xqd, params);
  const int tap_min[2] = { SGRPROJ_PRJ_MIN0, SGRPROJ_PRJ_MIN1 };
  const int tap_max[2] = { SGRPROJ_PRJ_MAX0, SGRPROJ_PRJ_MAX1 };
  for (int s = start_step; s >= 1; s >>= 1) {
    for (int p = 0; p < 2; ++p) {
      if ((params->r[0] == 0 && p == 0) || (params->r[1] == 0 && p == 1)) {
        continue;
      }
      int skip = 0;
      do {
        if (xqd[p] - s >= tap_min[p]) {
          xqd[p] -= s;
          const int64_t err2 = RefLowbdPixelProjError(
              src, width, height, src_stride, dat, dat_stride, flt0,
              flt0_stride, flt1, flt1_stride, xqd, params);
          if (err2 > err) {
            xqd[p] += s;
          } else {
            err = err2;
            skip = 1;
            if (s == start_step) continue;
          }
        }
        break;
      } while (1);
      if (skip) break;
      do {
        if (xqd[p] + s <= tap_max[p]) {
          xqd[p] += s;
          const int64_t err2 = RefLowbdPixelProjError(
              src, width, height, src_stride, dat, dat_stride, flt0,
              flt0_stride, flt1, flt1_stride, xqd, params);
          if (err2 > err) {
            xqd[p] -= s;
          } else {
            err = err2;
            if (s == start_step) continue;
          }
        }
        break;
      } while (1);
    }
  }
  return err;
}

using FinerSearchTestParam = std::tuple<const lowbd_finer_search_func>;

class FinerSearchPixelProjErrorTest
    : public ::testing::TestWithParam<FinerSearchTestParam> {
 public:
  void SetUp() override {
    target_func_ = GET_PARAM(0);
    src_ = (uint8_t *)aom_malloc((MAX_DATA_BLOCK + 16) * (MAX_DATA_BLOCK + 16) *
                                 sizeof(*src_));
    ASSERT_NE(src_, nullptr);
    dgd_ = (uint8_t *)aom_malloc((MAX_DATA_BLOCK + 16) * (MAX_DATA_BLOCK + 16) *
                                 sizeof(*dgd_));
    ASSERT_NE(dgd_, nullptr);
    flt0_ref_ = (int32_t *)aom_malloc(
        (MAX_DATA_BLOCK + 16) * (MAX_DATA_BLOCK + 16) * sizeof(*flt0_ref_));
    ASSERT_NE(flt0_ref_, nullptr);
    flt1_ref_ = (int32_t *)aom_malloc(
        (MAX_DATA_BLOCK + 16) * (MAX_DATA_BLOCK + 16) * sizeof(*flt1_ref_));
    ASSERT_NE(flt1_ref_, nullptr);
    flt0_test_ = (int32_t *)aom_malloc(
        (MAX_DATA_BLOCK + 16) * (MAX_DATA_BLOCK + 16) * sizeof(*flt0_test_));
    ASSERT_NE(flt0_test_, nullptr);
    flt1_test_ = (int32_t *)aom_malloc(
        (MAX_DATA_BLOCK + 16) * (MAX_DATA_BLOCK + 16) * sizeof(*flt1_test_));
    ASSERT_NE(flt1_test_, nullptr);
  }

  void TearDown() override {
    aom_free(src_);
    aom_free(dgd_);
    aom_free(flt0_ref_);
    aom_free(flt1_ref_);
    aom_free(flt0_test_);
    aom_free(flt1_test_);
  }

  void CheckCase(int width, int height, int src_stride, int dat_stride,
                 int flt0_stride, int flt1_stride, int start_step,
                 const int initial_xqd[2], const sgr_params_type &params,
                 bool check_oracle_vs_ref = true);
  void RunRandomValues();
  void RunExtremeValues();
  void RunMixedRowsAndEdgeWidths();
  void RunSpeed();

 private:
  lowbd_finer_search_func target_func_ = nullptr;
  libaom_test::ACMRandom rng_;
  uint8_t *src_ = nullptr;
  uint8_t *dgd_ = nullptr;
  int32_t *flt0_ref_ = nullptr;
  int32_t *flt1_ref_ = nullptr;
  int32_t *flt0_test_ = nullptr;
  int32_t *flt1_test_ = nullptr;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FinerSearchPixelProjErrorTest);

void FinerSearchPixelProjErrorTest::CheckCase(
    int width, int height, int src_stride, int dat_stride, int flt0_stride,
    int flt1_stride, int start_step, const int initial_xqd[2],
    const sgr_params_type &params, bool check_oracle_vs_ref) {
  static constexpr int32_t kPaddingCanary = 0x5a5a5a5a;
  std::memcpy(flt0_test_, flt0_ref_,
              sizeof(*flt0_ref_) * (size_t)height * flt0_stride);
  std::memcpy(flt1_test_, flt1_ref_,
              sizeof(*flt1_ref_) * (size_t)height * flt1_stride);
  if (width >= 16) {
    for (int y = 0; y < height; ++y) {
      for (int x = width; x < flt0_stride; ++x) {
        flt0_test_[y * flt0_stride + x] = kPaddingCanary;
      }
      for (int x = width; x < flt1_stride; ++x) {
        flt1_test_[y * flt1_stride + x] = kPaddingCanary;
      }
    }
    for (int x = 0; x < flt0_stride; ++x) {
      flt0_test_[height * flt0_stride + x] = kPaddingCanary;
    }
    for (int x = 0; x < flt1_stride; ++x) {
      flt1_test_[height * flt1_stride + x] = kPaddingCanary;
    }
  }
  int xqd_oracle[2] = { initial_xqd[0], initial_xqd[1] };
  int xqd_ref[2] = { initial_xqd[0], initial_xqd[1] };
  int xqd_test[2] = { initial_xqd[0], initial_xqd[1] };

  const int64_t err_oracle = RefFinerSearchPixelProjError(
      src_, width, height, src_stride, dgd_, dat_stride, flt0_ref_, flt0_stride,
      flt1_ref_, flt1_stride, start_step, xqd_oracle, &params);
  int64_t err_test = 0;
  API_REGISTER_STATE_CHECK(
      err_test = target_func_(src_, width, height, src_stride, dgd_, dat_stride,
                              flt0_test_, flt0_stride, flt1_test_, flt1_stride,
                              start_step, xqd_test, &params));

  if (check_oracle_vs_ref) {
    const int64_t err_ref = av1_lowbd_finer_search_pixel_proj_error_c(
        src_, width, height, src_stride, dgd_, dat_stride, flt0_ref_,
        flt0_stride, flt1_ref_, flt1_stride, start_step, xqd_ref, &params);
    ASSERT_EQ(err_oracle, err_ref);
    ASSERT_EQ(xqd_oracle[0], xqd_ref[0]);
    ASSERT_EQ(xqd_oracle[1], xqd_ref[1]);
    ASSERT_EQ(err_ref, err_test);
    ASSERT_EQ(xqd_ref[0], xqd_test[0]);
    ASSERT_EQ(xqd_ref[1], xqd_test[1]);
  } else {
    ASSERT_EQ(err_oracle, err_test);
    ASSERT_EQ(xqd_oracle[0], xqd_test[0]);
    ASSERT_EQ(xqd_oracle[1], xqd_test[1]);
  }

  if (width >= 16) {
    for (int y = 0; y < height; ++y) {
      for (int x = width; x < flt0_stride; ++x) {
        ASSERT_EQ(flt0_test_[y * flt0_stride + x], kPaddingCanary);
      }
      for (int x = width; x < flt1_stride; ++x) {
        ASSERT_EQ(flt1_test_[y * flt1_stride + x], kPaddingCanary);
      }
    }
    for (int x = 0; x < flt0_stride; ++x) {
      ASSERT_EQ(flt0_test_[height * flt0_stride + x], kPaddingCanary);
    }
    for (int x = 0; x < flt1_stride; ++x) {
      ASSERT_EQ(flt1_test_[height * flt1_stride + x], kPaddingCanary);
    }
  }
  if (params.r[0] == 0 || params.r[1] > 0) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        ASSERT_EQ(flt0_test_[y * flt0_stride + x],
                  flt0_ref_[y * flt0_stride + x]);
      }
    }
  }
  if (params.r[1] == 0) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        ASSERT_EQ(flt1_test_[y * flt1_stride + x],
                  flt1_ref_[y * flt1_stride + x]);
      }
    }
  }
}

void FinerSearchPixelProjErrorTest::RunRandomValues() {
  static constexpr int kR0[4] = { 1, 1, 0, 0 };
  static constexpr int kR1[4] = { 1, 0, 1, 0 };
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    const int width = (rng_.Rand16() % (MAX_DATA_BLOCK - 15)) + 16;
    const int height = (rng_.Rand16() % MAX_DATA_BLOCK) + 1;
    const bool use_tight_stride = (iter % 3 == 0);
    const int src_stride = use_tight_stride ? width : MAX_DATA_BLOCK;
    const int dat_stride = use_tight_stride ? width : MAX_DATA_BLOCK;
    const int flt0_stride = use_tight_stride ? width : (((width + 7) & ~7) + 8);
    const int flt1_stride = use_tight_stride ? width : (((width + 7) & ~7) + 8);
    const bool s8_mode = (iter % 2 == 0);

    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        if (s8_mode) {
          const int d = rng_.Rand8();
          const int min_s = AOMMAX(0, d - 127);
          const int max_s = AOMMIN(255, d + 127);
          dgd_[y * dat_stride + x] = (uint8_t)d;
          src_[y * src_stride + x] =
              (uint8_t)(min_s + (rng_.Rand8() % (max_s - min_s + 1)));
          const int u = d << SGRPROJ_RST_BITS;
          flt0_ref_[y * flt0_stride + x] =
              u + (int32_t)(int8_t)((rng_.Rand8() % 255) - 127);
          flt1_ref_[y * flt1_stride + x] =
              u + (int32_t)(int8_t)((rng_.Rand8() % 255) - 127);
        } else {
          dgd_[y * dat_stride + x] = rng_.Rand8();
          src_[y * src_stride + x] = rng_.Rand8();
          flt0_ref_[y * flt0_stride + x] = rng_.Rand15Signed();
          flt1_ref_[y * flt1_stride + x] = rng_.Rand15Signed();
        }
      }
    }

    sgr_params_type params;
    params.r[0] = kR0[iter % 4];
    params.r[1] = kR1[iter % 4];
    params.s[0] = params.r[0];
    params.s[1] = params.r[1];

    const int initial_xqd[2] = {
      SGRPROJ_PRJ_MIN0 +
          (rng_.Rand8() % (SGRPROJ_PRJ_MAX0 - SGRPROJ_PRJ_MIN0 + 1)),
      SGRPROJ_PRJ_MIN1 +
          (rng_.Rand8() % (SGRPROJ_PRJ_MAX1 - SGRPROJ_PRJ_MIN1 + 1)),
    };
    const int start_step = (iter % 10 == 0) ? 0 : ((iter % 5 == 0) ? 4 : 2);
    CheckCase(width, height, src_stride, dat_stride, flt0_stride, flt1_stride,
              start_step, initial_xqd, params);
  }
}

void FinerSearchPixelProjErrorTest::RunExtremeValues() {
  static constexpr int kR0[3] = { 1, 1, 0 };
  static constexpr int kR1[3] = { 1, 0, 1 };
  const int widths[] = { 16, 17, 192, 383, 384 };

  for (int w_idx = 0; w_idx < 5 && !HasFatalFailure(); ++w_idx) {
    const int width = widths[w_idx];
    const int height = (w_idx == 4) ? 64 : 192;
    const int flt_stride = ((width + 7) & ~7) + 8;

    // Case 1: Rand15Signed with dgd=0, src=255.
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        dgd_[y * width + x] = 0;
        src_[y * width + x] = 255;
        flt0_ref_[y * flt_stride + x] = rng_.Rand15Signed();
        flt1_ref_[y * flt_stride + x] = rng_.Rand15Signed();
      }
    }
    for (int m = 0; m < 3 && !HasFatalFailure(); ++m) {
      sgr_params_type params = { { kR0[m], kR1[m] }, { kR0[m], kR1[m] } };
      const int xqd[2] = { SGRPROJ_PRJ_MIN0, SGRPROJ_PRJ_MIN1 };
      CheckCase(width, height, width, width, flt_stride, flt_stride, 2, xqd,
                params);
    }

    // Case 2: Rand15Signed extremes (-16384 / 16383) + s8->s32 fallback
    // trigger (fits flt - u inside int16_t for x86 SSE4.1/AVX2 parity).
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        dgd_[y * width + x] = 255;
        src_[y * width + x] = (x & 1) ? 0 : 255;
        const int u = 255 << SGRPROJ_RST_BITS;
        flt0_ref_[y * flt_stride + x] =
            (y & 1) ? ((x & 1) ? 16383 : -16384) : (u + ((x & 1) ? 127 : -127));
        flt1_ref_[y * flt_stride + x] =
            (y & 1) ? ((x & 1) ? -16384 : 16383) : (u + ((x & 1) ? -127 : 127));
      }
    }
    for (int m = 0; m < 3 && !HasFatalFailure(); ++m) {
      sgr_params_type params = { { kR0[m], kR1[m] }, { kR0[m], kR1[m] } };
      const int xqd[2] = { SGRPROJ_PRJ_MIN0, SGRPROJ_PRJ_MIN1 };
      CheckCase(width, height, width, width, flt_stride, flt_stride, 2, xqd,
                params);
    }

    // Case 3: Packed s8 rows with large |xq| forcing !use_s16 (s32 on pkt)
    // and signed rounding boundaries around +-1024 / +-3072.
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        dgd_[y * width + x] = 128;
        src_[y * width + x] = (x & 2) ? 1 : 255;
        const int u = 128 << SGRPROJ_RST_BITS;
        const int8_t da = (int8_t)((x % 2 == 0) ? 127 : -127);
        const int8_t db = (int8_t)((y % 2 == 0) ? -127 : 127);
        flt0_ref_[y * flt_stride + x] = u + da;
        flt1_ref_[y * flt_stride + x] = u + db;
      }
    }
    sgr_params_type dual_params = { { 1, 1 }, { 1, 1 } };
    const int xqd_s32[2] = { SGRPROJ_PRJ_MIN0, SGRPROJ_PRJ_MIN1 };
    CheckCase(width, height, width, width, flt_stride, flt_stride, 2, xqd_s32,
              dual_params);

#if AOM_ARCH_AARCH64
    // Case 4 (AArch64 32-bit flt-u path): +-32767 adversarial values exceeding
    // int16_t flt-u range. Checked directly against the pure-C int64 oracle
    // because av1_lowbd_pixel_proj_error_neon (invoked by _c) accumulates row
    // SSE in signed int32x4_t.
    if (target_func_ != av1_lowbd_finer_search_pixel_proj_error_c) {
      for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
          dgd_[y * width + x] = 128;
          src_[y * width + x] = (x & 1) ? 1 : 255;
          flt0_ref_[y * flt_stride + x] = (x & 1) ? 32767 : -32767;
          flt1_ref_[y * flt_stride + x] = (x & 1) ? -32767 : 32767;
        }
      }
      for (int m = 0; m < 3 && !HasFatalFailure(); ++m) {
        sgr_params_type params = { { kR0[m], kR1[m] }, { kR0[m], kR1[m] } };
        const int xqd[2] = { SGRPROJ_PRJ_MIN0, SGRPROJ_PRJ_MIN1 };
        CheckCase(width, height, width, width, flt_stride, flt_stride, 2, xqd,
                  params, /*check_oracle_vs_ref=*/false);
      }
    }
#endif  // AOM_ARCH_AARCH64
  }
}

void FinerSearchPixelProjErrorTest::RunMixedRowsAndEdgeWidths() {
  static constexpr int kWidths[] = { 1,   2,   3,   7,   8,   9,   15, 16, 17,
                                     23,  31,  32,  33,  47,  63,  64, 65, 127,
                                     128, 129, 255, 256, 257, 383, 384 };
  static constexpr int kR0[4] = { 1, 1, 0, 0 };
  static constexpr int kR1[4] = { 1, 0, 1, 0 };
  const int num_widths = (int)(sizeof(kWidths) / sizeof(kWidths[0]));

  for (int wi = 0; wi < num_widths && !HasFatalFailure(); ++wi) {
    const int width = kWidths[wi];
    const int height = (width <= 32) ? 19 : 9;
    // Pad stride to >= 16 and zero padding so pre-existing
    // av1_lowbd_pixel_proj_error_neon (which reads 8/16-pixel chunks) stays
    // within initialized memory with zero tail contribution on width < 16.
    const int pix_stride = AOMMAX(width, 16);
    const int flt_stride = AOMMAX(width + 4, 16);
    std::memset(dgd_, 0, (size_t)height * pix_stride * sizeof(*dgd_));
    std::memset(src_, 0, (size_t)height * pix_stride * sizeof(*src_));
    std::memset(flt0_ref_, 0, (size_t)height * flt_stride * sizeof(*flt0_ref_));
    std::memset(flt1_ref_, 0, (size_t)height * flt_stride * sizeof(*flt1_ref_));

    // Pattern A: Mixed s8 + outlier rows (row 0 outlier, middle outlier,
    // last-row tail-only -128/+128 outlier, plus zero rows).
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const uint8_t d = (uint8_t)((x * 13 + y * 29) & 0xff);
        const int u = (int)d << SGRPROJ_RST_BITS;
        int ds = ((x * 7 + y * 11) % 255) - 127;
        int da = ((x * 17 - y * 5) % 255) - 127;
        int db = ((y * 19 - x * 3) % 255) - 127;
        if (y == 0 && x == 0) {
          da = 128;
        } else if (y == height / 2 && x == width - 1) {
          db = -128;
        } else if (y == height - 1 && x == width - 1) {
          ds = (d >= 128) ? 128 : -128;
        }
        const int s = clamp((int)d - ds, 0, 255);
        dgd_[y * pix_stride + x] = d;
        src_[y * pix_stride + x] = (uint8_t)s;
        flt0_ref_[y * flt_stride + x] = u + da;
        flt1_ref_[y * flt_stride + x] = u + db;
      }
    }

    for (int m = 0; m < 4 && !HasFatalFailure(); ++m) {
      sgr_params_type params = { { kR0[m], kR1[m] }, { kR0[m], kR1[m] } };
      const int xqd[2] = { -16, 32 };
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd, params);
    }

    // Pattern B: All-zero residual rows (max_a == 0, max_b == 0).
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        dgd_[y * pix_stride + x] = 128;
        src_[y * pix_stride + x] = 128;
        const int u = 128 << SGRPROJ_RST_BITS;
        flt0_ref_[y * flt_stride + x] = u;
        flt1_ref_[y * flt_stride + x] = u;
      }
    }
    for (int m = 0; m < 3 && !HasFatalFailure(); ++m) {
      sgr_params_type params = { { kR0[m], kR1[m] }, { kR0[m], kR1[m] } };
      const int xqd[2] = { -32, 64 };
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd, params);
    }

    // Pattern C: Exact signed rounding boundaries (-3073, -3072, -1025,
    // -1024, -1023, 1023, 1024, 1025) hit inside dual vrsraq_n_s16 on first
    // trial xqd={-1, 1} (xq={-1, 128}) from start xqd={1, 1}.
    static constexpr int8_t kBoundaryA[8] = { 1, 0, 1, 0, -1, 1, 0, -1 };
    static constexpr int8_t kBoundaryB[8] = { -24, -24, -8, -8, -8, 8, 8, 8 };
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int idx = (x + y) & 7;
        dgd_[y * pix_stride + x] = 128;
        src_[y * pix_stride + x] = (uint8_t)(128 + ((x & 1) ? 3 : -3));
        const int u = 128 << SGRPROJ_RST_BITS;
        flt0_ref_[y * flt_stride + x] = u + kBoundaryA[idx];
        flt1_ref_[y * flt_stride + x] = u + kBoundaryB[idx];
      }
    }
    {
      sgr_params_type params = { { 1, 1 }, { 1, 1 } };
      const int xqd[2] = { 1, 1 };
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd, params);
    }

    // Pattern D: Single-radius rounding boundaries (-3075, -3072, -3069,
    // -1025, -1024, -1023, 1023, 1024, 1025, 3069, 3072, 3075) across r0-only
    // (xq=-31, -64, -41) and r1-only (xq=64, 41) trials.
    static constexpr int8_t kSingle64[4] = { -48, -16, 16, 48 };
    static constexpr int8_t kSingle41[4] = { -75, -25, 25, 75 };
    static constexpr int8_t kSingle31[4] = { 99, 33, -33, -99 };
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int idx = (x + y) & 3;
        dgd_[y * pix_stride + x] = 128;
        src_[y * pix_stride + x] = (uint8_t)(128 + ((x & 1) ? 2 : -2));
        const int u = 128 << SGRPROJ_RST_BITS;
        flt0_ref_[y * flt_stride + x] = u + kSingle64[idx];
        flt1_ref_[y * flt_stride + x] = u + kSingle64[idx];
      }
    }
    {
      sgr_params_type p0 = { { 1, 0 }, { 1, 0 } };
      sgr_params_type p1 = { { 0, 1 }, { 0, 1 } };
      const int xqd0_64[2] = { -62, 0 };
      const int xqd1_64[2] = { 0, 66 };
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd0_64, p0);
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd1_64, p1);
    }
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int idx = (x + y) & 3;
        const int u = 128 << SGRPROJ_RST_BITS;
        flt0_ref_[y * flt_stride + x] = u + kSingle41[idx];
        flt1_ref_[y * flt_stride + x] = u + kSingle41[idx];
      }
    }
    {
      sgr_params_type p0 = { { 1, 0 }, { 1, 0 } };
      sgr_params_type p1 = { { 0, 1 }, { 0, 1 } };
      const int xqd0_41[2] = { -39, 0 };
      const int xqd1_41[2] = { 0, 89 };
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd0_41, p0);
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd1_41, p1);
    }
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int idx = (x + y) & 3;
        const int u = 128 << SGRPROJ_RST_BITS;
        flt0_ref_[y * flt_stride + x] = u + kSingle31[idx];
      }
    }
    {
      sgr_params_type p0 = { { 1, 0 }, { 1, 0 } };
      const int xqd0_31[2] = { -29, 0 };
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd0_31, p0);
    }

    // Pattern E: Exact use_s16 threshold (|xq0|*max_a + |xq1|*max_b == 31743
    // at xqd={-92, -31} -> xq={-92, 251}, max_a=4, max_b=125) stepping across
    // > 31743 (32001 at xqd={-94, -31}) within the same search, including both
    // -31743 and +31743 products.
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        dgd_[y * pix_stride + x] = 128;
        src_[y * pix_stride + x] = (uint8_t)(128 + ((x & 1) ? 15 : -15));
        const int u = 128 << SGRPROJ_RST_BITS;
        const int sign = ((x + y) & 1) ? 1 : -1;
        flt0_ref_[y * flt_stride + x] = u - sign * 4;
        flt1_ref_[y * flt_stride + x] = u + sign * 125;
      }
    }
    {
      sgr_params_type dual = { { 1, 1 }, { 1, 1 } };
      const int xqd[2] = { -92, -31 };
      CheckCase(width, height, pix_stride, pix_stride, flt_stride, flt_stride,
                2, xqd, dual);
    }
  }

  // Bottom-row restoration unit heights (385..391 <=
  // RESTORATION_UNITPELS_VERT_MAX).
  const int bottom_widths[] = { 17, 128, 384 };
  const int bottom_heights[] = { 385, 391 };
  for (int wi = 0; wi < 3 && !HasFatalFailure(); ++wi) {
    for (int hi = 0; hi < 2 && !HasFatalFailure(); ++hi) {
      const int width = bottom_widths[wi];
      const int height = bottom_heights[hi];
      const int flt_stride = ((width + 7) & ~7) + 8;
      for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
          const uint8_t d = (uint8_t)((x * 5 + y * 3) & 0xff);
          const int u = (int)d << SGRPROJ_RST_BITS;
          dgd_[y * width + x] = d;
          src_[y * width + x] =
              (uint8_t)clamp((int)d + ((x & 1) ? 9 : -9), 0, 255);
          flt0_ref_[y * flt_stride + x] = u + ((x & 3) * 17 - 25);
          flt1_ref_[y * flt_stride + x] = u + ((y & 3) * 13 - 20);
        }
      }
      for (int m = 0; m < 3 && !HasFatalFailure(); ++m) {
        sgr_params_type params = { { kR0[m], kR1[m] }, { kR0[m], kR1[m] } };
        const int xqd[2] = { -16, 32 };
        CheckCase(width, height, width, width, flt_stride, flt_stride, 2, xqd,
                  params);
      }
    }
  }
}

void FinerSearchPixelProjErrorTest::RunSpeed() {
  const int width = 256;
  const int height = 256;
  const int flt_stride = ((width + 7) & ~7) + 8;
  static constexpr int kR0[3] = { 1, 1, 0 };
  static constexpr int kR1[3] = { 1, 0, 1 };
  const int run_times = 1000;

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int d = rng_.Rand8();
      const int u = d << SGRPROJ_RST_BITS;
      dgd_[y * width + x] = (uint8_t)d;
      src_[y * width + x] =
          (uint8_t)clamp(d + (rng_.Rand8() % 33) - 16, 0, 255);
      flt0_ref_[y * flt_stride + x] = u + (rng_.Rand8() % 65) - 32;
      flt1_ref_[y * flt_stride + x] = u + (rng_.Rand8() % 65) - 32;
    }
  }

  for (int m = 0; m < 3; ++m) {
    sgr_params_type params = { { kR0[m], kR1[m] }, { kR0[m], kR1[m] } };
    int xqd_ref[2] = { -16, 32 };
    int xqd_test[2] = { -16, 32 };
    int64_t err_ref = 0;
    int64_t err_test = 0;

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      int tmp_xqd[2] = { xqd_ref[0], xqd_ref[1] };
      err_ref = av1_lowbd_finer_search_pixel_proj_error_c(
          src_, width, height, width, dgd_, width, flt0_ref_, flt_stride,
          flt1_ref_, flt_stride, 2, tmp_xqd, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time_c = static_cast<double>(aom_usec_timer_elapsed(&timer));

    double time_test = 0.0;
    for (int i = 0; i < run_times; ++i) {
      std::memcpy(flt0_test_, flt0_ref_,
                  sizeof(*flt0_ref_) * (size_t)height * flt_stride);
      std::memcpy(flt1_test_, flt1_ref_,
                  sizeof(*flt1_ref_) * (size_t)height * flt_stride);
      xqd_test[0] = -16;
      xqd_test[1] = 32;
      aom_usec_timer_start(&timer);
      err_test = target_func_(src_, width, height, width, dgd_, width,
                              flt0_test_, flt_stride, flt1_test_, flt_stride, 2,
                              xqd_test, &params);
      aom_usec_timer_mark(&timer);
      time_test += static_cast<double>(aom_usec_timer_elapsed(&timer));
    }
    printf("finer_search r0=%d r1=%d %dx%d: %.2f/%.2f us (%.2fx)\n",
           params.r[0], params.r[1], width, height, time_c, time_test,
           time_c / time_test);
    ASSERT_EQ(err_ref, err_test);
  }
}

TEST_P(FinerSearchPixelProjErrorTest, RandomValues) { RunRandomValues(); }

TEST_P(FinerSearchPixelProjErrorTest, ExtremeValues) { RunExtremeValues(); }

TEST_P(FinerSearchPixelProjErrorTest, MixedRowsAndEdgeWidths) {
  RunMixedRowsAndEdgeWidths();
}

TEST_P(FinerSearchPixelProjErrorTest, DISABLED_Speed) { RunSpeed(); }

INSTANTIATE_TEST_SUITE_P(
    C, FinerSearchPixelProjErrorTest,
    ::testing::Values(av1_lowbd_finer_search_pixel_proj_error_c));

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, FinerSearchPixelProjErrorTest,
    ::testing::Values(av1_lowbd_finer_search_pixel_proj_error_neon));
#endif  // HAVE_NEON

}  // namespace pickrst_test_lowbd

#if CONFIG_AV1_HIGHBITDEPTH
namespace pickrst_test_highbd {
static const int kIterations = 100;

using highbd_pixel_proj_error_func = int64_t (*)(
    const uint8_t *src8, int width, int height, int src_stride,
    const uint8_t *dat8, int dat_stride, int32_t *flt0, int flt0_stride,
    int32_t *flt1, int flt1_stride, int xq[2], const sgr_params_type *params);

////////////////////////////////////////////////////////////////////////////////
// High bit-depth
////////////////////////////////////////////////////////////////////////////////

using PixelProjErrorTestParam = std::tuple<const highbd_pixel_proj_error_func>;

class PixelProjHighbdErrorTest
    : public ::testing::TestWithParam<PixelProjErrorTestParam> {
 public:
  void SetUp() override {
    target_func_ = GET_PARAM(0);
    src_ =
        (uint16_t *)aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK * sizeof(*src_));
    ASSERT_NE(src_, nullptr);
    dgd_ =
        (uint16_t *)aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK * sizeof(*dgd_));
    ASSERT_NE(dgd_, nullptr);
    flt0_ =
        (int32_t *)aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK * sizeof(*flt0_));
    ASSERT_NE(flt0_, nullptr);
    flt1_ =
        (int32_t *)aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK * sizeof(*flt1_));
    ASSERT_NE(flt1_, nullptr);
  }
  void TearDown() override {
    aom_free(src_);
    aom_free(dgd_);
    aom_free(flt0_);
    aom_free(flt1_);
  }
  void RunPixelProjErrorTest(int32_t run_times);
  void RunPixelProjErrorTest_ExtremeValues();

 private:
  highbd_pixel_proj_error_func target_func_;
  libaom_test::ACMRandom rng_;
  uint16_t *src_;
  uint16_t *dgd_;
  int32_t *flt0_;
  int32_t *flt1_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(PixelProjHighbdErrorTest);

void PixelProjHighbdErrorTest::RunPixelProjErrorTest(int32_t run_times) {
  int h_end = run_times != 1 ? 128 : (rng_.Rand16() % MAX_DATA_BLOCK) + 1;
  int v_end = run_times != 1 ? 128 : (rng_.Rand16() % MAX_DATA_BLOCK) + 1;
  const int dgd_stride = MAX_DATA_BLOCK;
  const int src_stride = MAX_DATA_BLOCK;
  const int flt0_stride = MAX_DATA_BLOCK;
  const int flt1_stride = MAX_DATA_BLOCK;
  sgr_params_type params;
  int xq[2];
  const int iters = run_times == 1 ? kIterations : 4;
  for (int iter = 0; iter < iters && !HasFatalFailure(); ++iter) {
    int64_t err_ref = 0, err_test = 1;
    for (int i = 0; i < MAX_DATA_BLOCK * MAX_DATA_BLOCK; ++i) {
      dgd_[i] = rng_.Rand16() % (1 << 12);
      src_[i] = rng_.Rand16() % (1 << 12);
      flt0_[i] = rng_.Rand15Signed();
      flt1_[i] = rng_.Rand15Signed();
    }
    xq[0] = rng_.Rand8() % (1 << SGRPROJ_PRJ_BITS);
    xq[1] = rng_.Rand8() % (1 << SGRPROJ_PRJ_BITS);
    params.r[0] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : (iter % 2);
    params.r[1] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : (iter / 2);
    params.s[0] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : (iter % 2);
    params.s[1] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : (iter / 2);
    uint8_t *dgd8 = CONVERT_TO_BYTEPTR(dgd_);
    uint8_t *src8 = CONVERT_TO_BYTEPTR(src_);

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      err_ref = av1_highbd_pixel_proj_error_c(
          src8, h_end, v_end, src_stride, dgd8, dgd_stride, flt0_, flt0_stride,
          flt1_, flt1_stride, xq, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time1 = static_cast<double>(aom_usec_timer_elapsed(&timer));
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      err_test =
          target_func_(src8, h_end, v_end, src_stride, dgd8, dgd_stride, flt0_,
                       flt0_stride, flt1_, flt1_stride, xq, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time2 = static_cast<double>(aom_usec_timer_elapsed(&timer));
    if (run_times > 10) {
      printf("r0 %d r1 %d %3dx%-3d:%7.2f/%7.2fns (%3.2f)\n", params.r[0],
             params.r[1], h_end, v_end, time1, time2, time1 / time2);
    }
    ASSERT_EQ(err_ref, err_test);
  }
}

void PixelProjHighbdErrorTest::RunPixelProjErrorTest_ExtremeValues() {
  const int h_start = 0;
  int h_end = 192;
  const int v_start = 0;
  int v_end = 192;
  const int dgd_stride = MAX_DATA_BLOCK;
  const int src_stride = MAX_DATA_BLOCK;
  const int flt0_stride = MAX_DATA_BLOCK;
  const int flt1_stride = MAX_DATA_BLOCK;
  sgr_params_type params;
  int xq[2];
  const int iters = kIterations;
  for (int iter = 0; iter < iters && !HasFatalFailure(); ++iter) {
    int64_t err_ref = 0, err_test = 1;
    for (int i = 0; i < MAX_DATA_BLOCK * MAX_DATA_BLOCK; ++i) {
      dgd_[i] = 0;
      src_[i] = (1 << 12) - 1;
      flt0_[i] = rng_.Rand15Signed();
      flt1_[i] = rng_.Rand15Signed();
    }
    xq[0] = rng_.Rand8() % (1 << SGRPROJ_PRJ_BITS);
    xq[1] = rng_.Rand8() % (1 << SGRPROJ_PRJ_BITS);
    params.r[0] = rng_.Rand8() % MAX_RADIUS;
    params.r[1] = rng_.Rand8() % MAX_RADIUS;
    params.s[0] = rng_.Rand8() % MAX_RADIUS;
    params.s[1] = rng_.Rand8() % MAX_RADIUS;
    uint8_t *dgd8 = CONVERT_TO_BYTEPTR(dgd_);
    uint8_t *src8 = CONVERT_TO_BYTEPTR(src_);

    err_ref = av1_highbd_pixel_proj_error_c(
        src8, h_end - h_start, v_end - v_start, src_stride, dgd8, dgd_stride,
        flt0_, flt0_stride, flt1_, flt1_stride, xq, &params);

    err_test = target_func_(src8, h_end - h_start, v_end - v_start, src_stride,
                            dgd8, dgd_stride, flt0_, flt0_stride, flt1_,
                            flt1_stride, xq, &params);

    ASSERT_EQ(err_ref, err_test);
  }
}

TEST_P(PixelProjHighbdErrorTest, RandomValues) { RunPixelProjErrorTest(1); }

TEST_P(PixelProjHighbdErrorTest, ExtremeValues) {
  RunPixelProjErrorTest_ExtremeValues();
}

TEST_P(PixelProjHighbdErrorTest, DISABLED_Speed) {
  RunPixelProjErrorTest(200000);
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(SSE4_1, PixelProjHighbdErrorTest,
                         ::testing::Values(av1_highbd_pixel_proj_error_sse4_1));
#endif  // HAVE_SSE4_1

#if HAVE_AVX2

INSTANTIATE_TEST_SUITE_P(AVX2, PixelProjHighbdErrorTest,
                         ::testing::Values(av1_highbd_pixel_proj_error_avx2));
#endif  // HAVE_AVX2

#if HAVE_NEON

INSTANTIATE_TEST_SUITE_P(NEON, PixelProjHighbdErrorTest,
                         ::testing::Values(av1_highbd_pixel_proj_error_neon));
#endif  // HAVE_NEON

}  // namespace pickrst_test_highbd
#endif  // CONFIG_AV1_HIGHBITDEPTH

////////////////////////////////////////////////////////////////////////////////
// Get_proj_subspace_Test
////////////////////////////////////////////////////////////////////////////////

namespace get_proj_subspace_test_lowbd {
static const int kIterations = 100;

using set_get_proj_subspace = void (*)(const uint8_t *src8, int width,
                                       int height, int src_stride,
                                       const uint8_t *dat8, int dat_stride,
                                       int32_t *flt0, int flt0_stride,
                                       int32_t *flt1, int flt1_stride,
                                       int64_t H[2][2], int64_t C[2],
                                       const sgr_params_type *params);

using GetProjSubspaceTestParam = std::tuple<const set_get_proj_subspace>;

class GetProjSubspaceTest
    : public ::testing::TestWithParam<GetProjSubspaceTestParam> {
 public:
  void SetUp() override {
    target_func_ = GET_PARAM(0);
    src_ = (uint8_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                  sizeof(*src_)));
    ASSERT_NE(src_, nullptr);
    dgd_ = (uint8_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                  sizeof(*dgd_)));
    ASSERT_NE(dgd_, nullptr);
    flt0_ = (int32_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                   sizeof(*flt0_)));
    ASSERT_NE(flt0_, nullptr);
    flt1_ = (int32_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                   sizeof(*flt1_)));
    ASSERT_NE(flt1_, nullptr);
  }
  void TearDown() override {
    aom_free(src_);
    aom_free(dgd_);
    aom_free(flt0_);
    aom_free(flt1_);
  }
  void RunGetProjSubspaceTest(int32_t run_times);
  void RunGetProjSubspaceTest_ExtremeValues();

 private:
  set_get_proj_subspace target_func_;
  libaom_test::ACMRandom rng_;
  uint8_t *src_;
  uint8_t *dgd_;
  int32_t *flt0_;
  int32_t *flt1_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(GetProjSubspaceTest);

void GetProjSubspaceTest::RunGetProjSubspaceTest(int32_t run_times) {
  int h_end = run_times != 1
                  ? 128
                  : ((rng_.Rand16() % MAX_DATA_BLOCK) &
                     2147483640);  // We test for widths divisible by 8.
  int v_end =
      run_times != 1 ? 128 : ((rng_.Rand16() % MAX_DATA_BLOCK) & 2147483640);
  const int dgd_stride = MAX_DATA_BLOCK;
  const int src_stride = MAX_DATA_BLOCK;
  const int flt0_stride = MAX_DATA_BLOCK;
  const int flt1_stride = MAX_DATA_BLOCK;
  sgr_params_type params;
  const int iters = run_times == 1 ? kIterations : 3;
  static constexpr int kR0[3] = { 1, 1, 0 };
  static constexpr int kR1[3] = { 1, 0, 1 };
  for (int iter = 0; iter < iters && !HasFatalFailure(); ++iter) {
    int64_t C_ref[2] = { 0 }, C_test[2] = { 0 };
    int64_t H_ref[2][2] = { { 0, 0 }, { 0, 0 } };
    int64_t H_test[2][2] = { { 0, 0 }, { 0, 0 } };
    for (int i = 0; i < MAX_DATA_BLOCK * MAX_DATA_BLOCK; ++i) {
      dgd_[i] = rng_.Rand8();
      src_[i] = rng_.Rand8();
      flt0_[i] = rng_.Rand15Signed();
      flt1_[i] = rng_.Rand15Signed();
    }

    params.r[0] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : kR0[iter];
    params.r[1] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : kR1[iter];
    uint8_t *dgd = dgd_;
    uint8_t *src = src_;

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      av1_calc_proj_params_c(src, v_end, h_end, src_stride, dgd, dgd_stride,
                             flt0_, flt0_stride, flt1_, flt1_stride, H_ref,
                             C_ref, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time1 = static_cast<double>(aom_usec_timer_elapsed(&timer));
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      target_func_(src, v_end, h_end, src_stride, dgd, dgd_stride, flt0_,
                   flt0_stride, flt1_, flt1_stride, H_test, C_test, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time2 = static_cast<double>(aom_usec_timer_elapsed(&timer));
    if (run_times > 10) {
      printf("r0 %d r1 %d %3dx%-3d:%7.2f/%7.2fns (%3.2f)\n", params.r[0],
             params.r[1], h_end, v_end, time1, time2, time1 / time2);
    } else {
      ASSERT_EQ(H_ref[0][0], H_test[0][0]);
      ASSERT_EQ(H_ref[0][1], H_test[0][1]);
      ASSERT_EQ(H_ref[1][0], H_test[1][0]);
      ASSERT_EQ(H_ref[1][1], H_test[1][1]);
      ASSERT_EQ(C_ref[0], C_test[0]);
      ASSERT_EQ(C_ref[1], C_test[1]);
    }
  }
}

void GetProjSubspaceTest::RunGetProjSubspaceTest_ExtremeValues() {
  const int h_start = 0;
  int h_end = MAX_DATA_BLOCK;
  const int v_start = 0;
  int v_end = MAX_DATA_BLOCK;
  const int dgd_stride = MAX_DATA_BLOCK;
  const int src_stride = MAX_DATA_BLOCK;
  const int flt0_stride = MAX_DATA_BLOCK;
  const int flt1_stride = MAX_DATA_BLOCK;
  sgr_params_type params;
  const int iters = kIterations;
  static constexpr int kR0[3] = { 1, 1, 0 };
  static constexpr int kR1[3] = { 1, 0, 1 };
  for (int iter = 0; iter < iters && !HasFatalFailure(); ++iter) {
    int64_t C_ref[2] = { 0 }, C_test[2] = { 0 };
    int64_t H_ref[2][2] = { { 0, 0 }, { 0, 0 } };
    int64_t H_test[2][2] = { { 0, 0 }, { 0, 0 } };
    for (int i = 0; i < MAX_DATA_BLOCK * MAX_DATA_BLOCK; ++i) {
      dgd_[i] = 0;
      src_[i] = 255;
      flt0_[i] = rng_.Rand15Signed();
      flt1_[i] = rng_.Rand15Signed();
    }
    params.r[0] = kR0[iter % 3];
    params.r[1] = kR1[iter % 3];
    uint8_t *dgd = dgd_;
    uint8_t *src = src_;

    av1_calc_proj_params_c(src, h_end - h_start, v_end - v_start, src_stride,
                           dgd, dgd_stride, flt0_, flt0_stride, flt1_,
                           flt1_stride, H_ref, C_ref, &params);

    target_func_(src, h_end - h_start, v_end - v_start, src_stride, dgd,
                 dgd_stride, flt0_, flt0_stride, flt1_, flt1_stride, H_test,
                 C_test, &params);

    ASSERT_EQ(H_ref[0][0], H_test[0][0]);
    ASSERT_EQ(H_ref[0][1], H_test[0][1]);
    ASSERT_EQ(H_ref[1][0], H_test[1][0]);
    ASSERT_EQ(H_ref[1][1], H_test[1][1]);
    ASSERT_EQ(C_ref[0], C_test[0]);
    ASSERT_EQ(C_ref[1], C_test[1]);
  }
}

TEST_P(GetProjSubspaceTest, RandomValues) { RunGetProjSubspaceTest(1); }

TEST_P(GetProjSubspaceTest, ExtremeValues) {
  RunGetProjSubspaceTest_ExtremeValues();
}

TEST_P(GetProjSubspaceTest, DISABLED_Speed) { RunGetProjSubspaceTest(200000); }

#if HAVE_SSE4_1

INSTANTIATE_TEST_SUITE_P(SSE4_1, GetProjSubspaceTest,
                         ::testing::Values(av1_calc_proj_params_sse4_1));
#endif  // HAVE_SSE4_1

#if HAVE_AVX2

INSTANTIATE_TEST_SUITE_P(AVX2, GetProjSubspaceTest,
                         ::testing::Values(av1_calc_proj_params_avx2));
#endif  // HAVE_AVX2

#if HAVE_NEON

INSTANTIATE_TEST_SUITE_P(NEON, GetProjSubspaceTest,
                         ::testing::Values(av1_calc_proj_params_neon));
#endif  // HAVE_NEON

}  // namespace get_proj_subspace_test_lowbd

#if CONFIG_AV1_HIGHBITDEPTH
namespace get_proj_subspace_test_hbd {
static const int kIterations = 100;

using set_get_proj_subspace_hbd = void (*)(const uint8_t *src8, int width,
                                           int height, int src_stride,
                                           const uint8_t *dat8, int dat_stride,
                                           int32_t *flt0, int flt0_stride,
                                           int32_t *flt1, int flt1_stride,
                                           int64_t H[2][2], int64_t C[2],
                                           const sgr_params_type *params);

using GetProjSubspaceHBDTestParam = std::tuple<const set_get_proj_subspace_hbd>;

class GetProjSubspaceTestHBD
    : public ::testing::TestWithParam<GetProjSubspaceHBDTestParam> {
 public:
  void SetUp() override {
    target_func_ = GET_PARAM(0);
    src_ = (uint16_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                   sizeof(*src_)));
    ASSERT_NE(src_, nullptr);
    dgd_ = (uint16_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                   sizeof(*dgd_)));
    ASSERT_NE(dgd_, nullptr);
    flt0_ = (int32_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                   sizeof(*flt0_)));
    ASSERT_NE(flt0_, nullptr);
    flt1_ = (int32_t *)(aom_malloc(MAX_DATA_BLOCK * MAX_DATA_BLOCK *
                                   sizeof(*flt1_)));
    ASSERT_NE(flt1_, nullptr);
  }
  void TearDown() override {
    aom_free(src_);
    aom_free(dgd_);
    aom_free(flt0_);
    aom_free(flt1_);
  }
  void RunGetProjSubspaceTestHBD(int32_t run_times);
  void RunGetProjSubspaceTestHBD_ExtremeValues();

 private:
  set_get_proj_subspace_hbd target_func_;
  libaom_test::ACMRandom rng_;
  uint16_t *src_;
  uint16_t *dgd_;
  int32_t *flt0_;
  int32_t *flt1_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(GetProjSubspaceTestHBD);

void GetProjSubspaceTestHBD::RunGetProjSubspaceTestHBD(int32_t run_times) {
  int h_end = run_times != 1
                  ? 128
                  : ((rng_.Rand16() % MAX_DATA_BLOCK) &
                     2147483640);  // We test for widths divisible by 8.
  int v_end =
      run_times != 1 ? 128 : ((rng_.Rand16() % MAX_DATA_BLOCK) & 2147483640);
  const int dgd_stride = MAX_DATA_BLOCK;
  const int src_stride = MAX_DATA_BLOCK;
  const int flt0_stride = MAX_DATA_BLOCK;
  const int flt1_stride = MAX_DATA_BLOCK;
  sgr_params_type params;
  const int iters = run_times == 1 ? kIterations : 3;
  static constexpr int kR0[3] = { 1, 1, 0 };
  static constexpr int kR1[3] = { 1, 0, 1 };
  for (int iter = 0; iter < iters && !HasFatalFailure(); ++iter) {
    int64_t C_ref[2] = { 0 }, C_test[2] = { 0 };
    int64_t H_ref[2][2] = { { 0, 0 }, { 0, 0 } };
    int64_t H_test[2][2] = { { 0, 0 }, { 0, 0 } };
    for (int i = 0; i < MAX_DATA_BLOCK * MAX_DATA_BLOCK; ++i) {
      dgd_[i] = rng_.Rand16() % 4095;
      src_[i] = rng_.Rand16() % 4095;
      flt0_[i] = rng_.Rand15Signed();
      flt1_[i] = rng_.Rand15Signed();
    }

    params.r[0] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : kR0[iter];
    params.r[1] = run_times == 1 ? (rng_.Rand8() % MAX_RADIUS) : kR1[iter];
    uint8_t *dgd = CONVERT_TO_BYTEPTR(dgd_);
    uint8_t *src = CONVERT_TO_BYTEPTR(src_);

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      av1_calc_proj_params_high_bd_c(src, v_end, h_end, src_stride, dgd,
                                     dgd_stride, flt0_, flt0_stride, flt1_,
                                     flt1_stride, H_ref, C_ref, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time1 = static_cast<double>(aom_usec_timer_elapsed(&timer));
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      target_func_(src, v_end, h_end, src_stride, dgd, dgd_stride, flt0_,
                   flt0_stride, flt1_, flt1_stride, H_test, C_test, &params);
    }
    aom_usec_timer_mark(&timer);
    const double time2 = static_cast<double>(aom_usec_timer_elapsed(&timer));
    if (run_times > 10) {
      printf("r0 %d r1 %d %3dx%-3d:%7.2f/%7.2fns (%3.2f)\n", params.r[0],
             params.r[1], h_end, v_end, time1, time2, time1 / time2);
    } else {
      ASSERT_EQ(H_ref[0][0], H_test[0][0]);
      ASSERT_EQ(H_ref[0][1], H_test[0][1]);
      ASSERT_EQ(H_ref[1][0], H_test[1][0]);
      ASSERT_EQ(H_ref[1][1], H_test[1][1]);
      ASSERT_EQ(C_ref[0], C_test[0]);
      ASSERT_EQ(C_ref[1], C_test[1]);
    }
  }
}

void GetProjSubspaceTestHBD::RunGetProjSubspaceTestHBD_ExtremeValues() {
  const int h_start = 0;
  int h_end = MAX_DATA_BLOCK;
  const int v_start = 0;
  int v_end = MAX_DATA_BLOCK;
  const int dgd_stride = MAX_DATA_BLOCK;
  const int src_stride = MAX_DATA_BLOCK;
  const int flt0_stride = MAX_DATA_BLOCK;
  const int flt1_stride = MAX_DATA_BLOCK;
  sgr_params_type params;
  const int iters = kIterations;
  static constexpr int kR0[3] = { 1, 1, 0 };
  static constexpr int kR1[3] = { 1, 0, 1 };
  for (int iter = 0; iter < iters && !HasFatalFailure(); ++iter) {
    int64_t C_ref[2] = { 0 }, C_test[2] = { 0 };
    int64_t H_ref[2][2] = { { 0, 0 }, { 0, 0 } };
    int64_t H_test[2][2] = { { 0, 0 }, { 0, 0 } };
    for (int i = 0; i < MAX_DATA_BLOCK * MAX_DATA_BLOCK; ++i) {
      dgd_[i] = 0;
      src_[i] = 4095;
      flt0_[i] = rng_.Rand15Signed();
      flt1_[i] = rng_.Rand15Signed();
    }
    params.r[0] = kR0[iter % 3];
    params.r[1] = kR1[iter % 3];
    uint8_t *dgd = CONVERT_TO_BYTEPTR(dgd_);
    uint8_t *src = CONVERT_TO_BYTEPTR(src_);

    av1_calc_proj_params_high_bd_c(
        src, h_end - h_start, v_end - v_start, src_stride, dgd, dgd_stride,
        flt0_, flt0_stride, flt1_, flt1_stride, H_ref, C_ref, &params);

    target_func_(src, h_end - h_start, v_end - v_start, src_stride, dgd,
                 dgd_stride, flt0_, flt0_stride, flt1_, flt1_stride, H_test,
                 C_test, &params);

    ASSERT_EQ(H_ref[0][0], H_test[0][0]);
    ASSERT_EQ(H_ref[0][1], H_test[0][1]);
    ASSERT_EQ(H_ref[1][0], H_test[1][0]);
    ASSERT_EQ(H_ref[1][1], H_test[1][1]);
    ASSERT_EQ(C_ref[0], C_test[0]);
    ASSERT_EQ(C_ref[1], C_test[1]);
  }
}

TEST_P(GetProjSubspaceTestHBD, RandomValues) { RunGetProjSubspaceTestHBD(1); }

TEST_P(GetProjSubspaceTestHBD, ExtremeValues) {
  RunGetProjSubspaceTestHBD_ExtremeValues();
}

TEST_P(GetProjSubspaceTestHBD, DISABLED_Speed) {
  RunGetProjSubspaceTestHBD(200000);
}

#if HAVE_SSE4_1

INSTANTIATE_TEST_SUITE_P(
    SSE4_1, GetProjSubspaceTestHBD,
    ::testing::Values(av1_calc_proj_params_high_bd_sse4_1));
#endif  // HAVE_SSE4_1

#if HAVE_AVX2

INSTANTIATE_TEST_SUITE_P(AVX2, GetProjSubspaceTestHBD,
                         ::testing::Values(av1_calc_proj_params_high_bd_avx2));
#endif  // HAVE_AVX2

#if HAVE_NEON

INSTANTIATE_TEST_SUITE_P(NEON, GetProjSubspaceTestHBD,
                         ::testing::Values(av1_calc_proj_params_high_bd_neon));
#endif  // HAVE_NEON
}  // namespace get_proj_subspace_test_hbd

#endif  // CONFIG_AV1_HIGHBITDEPTH
