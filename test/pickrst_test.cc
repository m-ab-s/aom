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

#include <algorithm>
#include <climits>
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

namespace sgr_cached_search_test {

using sgr_prepare_func = int (*)(const uint8_t *dgd8, int width, int height,
                                 int dgd_stride, int bit_depth, int highbd,
                                 void *buf, size_t buf_size,
                                 SgrSearchStats *stats);
using sgr_filter_cached_func = int (*)(const SgrSearchStats *stats,
                                       const uint8_t *dgd8, int dgd_stride,
                                       const uint8_t *src8, int src_stride,
                                       int32_t *flt0, int32_t *flt1,
                                       int flt_stride, int sgr_params_idx,
                                       int highbd, int64_t H[2][2],
                                       int64_t C[2]);

using SgrCachedParam = std::tuple<sgr_prepare_func, sgr_filter_cached_func>;

class SgrCachedSearchTest : public ::testing::TestWithParam<SgrCachedParam> {
 public:
  static constexpr int kMaxRuHeight =
      RESTORATION_UNITSIZE_MAX * 3 / 2 + RESTORATION_UNIT_OFFSET;
  static constexpr int kFltPad = 16;

  void SetUp() override {
    prepare_func_ = GET_PARAM(0);
    filter_func_ = GET_PARAM(1);
    constexpr int kBorder = SGRPROJ_BORDER_VERT + SGRPROJ_BORDER_HORZ + 8;
    constexpr int kBufW = MAX_DATA_BLOCK + 2 * kBorder + 64;
    constexpr int kBufH = kMaxRuHeight + 2 * kBorder + 64;
    buf_pels_ = kBufW * kBufH;
    dgd_offset_ = kBorder * kBufW + kBorder;

    dgd8_raw_ = static_cast<uint8_t *>(aom_malloc(buf_pels_ * sizeof(uint8_t)));
    src8_raw_ = static_cast<uint8_t *>(aom_malloc(buf_pels_ * sizeof(uint8_t)));
    flt0_ref_ = static_cast<int32_t *>(aom_malloc(buf_pels_ * sizeof(int32_t)));
    flt1_ref_ = static_cast<int32_t *>(aom_malloc(buf_pels_ * sizeof(int32_t)));
    flt0_tst_ = static_cast<int32_t *>(aom_malloc(buf_pels_ * sizeof(int32_t)));
    flt1_tst_ = static_cast<int32_t *>(aom_malloc(buf_pels_ * sizeof(int32_t)));
#if CONFIG_AV1_HIGHBITDEPTH
    dgd16_raw_ =
        static_cast<uint16_t *>(aom_malloc(buf_pels_ * sizeof(uint16_t)));
    src16_raw_ =
        static_cast<uint16_t *>(aom_malloc(buf_pels_ * sizeof(uint16_t)));
    ASSERT_NE(dgd16_raw_, nullptr);
    ASSERT_NE(src16_raw_, nullptr);
    std::memset(dgd16_raw_, 0, buf_pels_ * sizeof(uint16_t));
    std::memset(src16_raw_, 0, buf_pels_ * sizeof(uint16_t));
#else
    dgd16_raw_ = nullptr;
    src16_raw_ = nullptr;
#endif
    ASSERT_NE(dgd8_raw_, nullptr);
    ASSERT_NE(src8_raw_, nullptr);
    ASSERT_NE(flt0_ref_, nullptr);
    ASSERT_NE(flt1_ref_, nullptr);
    ASSERT_NE(flt0_tst_, nullptr);
    ASSERT_NE(flt1_tst_, nullptr);
    std::memset(dgd8_raw_, 0, buf_pels_ * sizeof(uint8_t));
    std::memset(src8_raw_, 0, buf_pels_ * sizeof(uint8_t));

    stats_buf_size_ =
        av1_sgr_search_stats_buf_size(MAX_DATA_BLOCK, kMaxRuHeight, 12);
    stats_buf_ref_ = static_cast<uint8_t *>(
        aom_memalign(SGRPROJ_SGR_BUF_ALIGN, stats_buf_size_));
    stats_buf_tst_ = static_cast<uint8_t *>(
        aom_memalign(SGRPROJ_SGR_BUF_ALIGN, stats_buf_size_));
    sgr_buf_ = static_cast<int32_t *>(aom_memalign(
        SGRPROJ_SGR_BUF_ALIGN, SGRPROJ_SGR_BUF_ELTS * sizeof(*sgr_buf_)));
    ASSERT_NE(stats_buf_ref_, nullptr);
    ASSERT_NE(stats_buf_tst_, nullptr);
    ASSERT_NE(sgr_buf_, nullptr);
  }

  void TearDown() override {
    aom_free(dgd8_raw_);
    aom_free(src8_raw_);
    aom_free(flt0_ref_);
    aom_free(flt1_ref_);
    aom_free(flt0_tst_);
    aom_free(flt1_tst_);
#if CONFIG_AV1_HIGHBITDEPTH
    aom_free(dgd16_raw_);
    aom_free(src16_raw_);
#endif
    aom_free(stats_buf_ref_);
    aom_free(stats_buf_tst_);
    aom_free(sgr_buf_);
  }

 protected:
  void VerifyCase(int width, int height, int dgd_stride, int src_stride,
                  int flt_stride, int bit_depth, int highbd, int ep,
                  int pattern_mode);
  void VerifyPreparedStats(int width, int height, int dgd_stride, int bit_depth,
                           int highbd);
  void RunSpeedForBitDepth(int bit_depth);
  void RunSpeed();

  sgr_prepare_func prepare_func_ = nullptr;
  sgr_filter_cached_func filter_func_ = nullptr;
  libaom_test::ACMRandom rng_{ libaom_test::ACMRandom::DeterministicSeed() };
  int buf_pels_ = 0;
  int dgd_offset_ = 0;
  uint8_t *dgd8_raw_ = nullptr;
  uint8_t *src8_raw_ = nullptr;
  uint16_t *dgd16_raw_ = nullptr;
  uint16_t *src16_raw_ = nullptr;
  int32_t *flt0_ref_ = nullptr;
  int32_t *flt1_ref_ = nullptr;
  int32_t *flt0_tst_ = nullptr;
  int32_t *flt1_tst_ = nullptr;
  int32_t *sgr_buf_ = nullptr;
  uint8_t *stats_buf_ref_ = nullptr;
  uint8_t *stats_buf_tst_ = nullptr;
  size_t stats_buf_size_ = 0;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SgrCachedSearchTest);

void SgrCachedSearchTest::VerifyCase(int width, int height, int dgd_stride,
                                     int src_stride, int flt_stride,
                                     int bit_depth, int highbd, int ep,
                                     int pattern_mode) {
  const int max_val = (1 << bit_depth) - 1;
  const uint8_t *dgd_ptr = nullptr;
  const uint8_t *src_ptr = nullptr;

  if (!highbd) {
    for (int y = -3; y < height + 3; ++y) {
      for (int x = -3; x < width + 3; ++x) {
        const int idx = dgd_offset_ + y * dgd_stride + x;
        if (pattern_mode == 0) {
          dgd8_raw_[idx] = rng_.Rand8();
        } else if (pattern_mode == 1) {
          dgd8_raw_[idx] = 0;
        } else if (pattern_mode == 2) {
          dgd8_raw_[idx] = static_cast<uint8_t>(max_val);
        } else {
          dgd8_raw_[idx] = ((x + y) & 1) ? static_cast<uint8_t>(max_val) : 0;
        }
      }
    }
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int idx = y * src_stride + x;
        if (pattern_mode == 0) {
          src8_raw_[idx] = rng_.Rand8();
        } else if (pattern_mode == 1) {
          src8_raw_[idx] = static_cast<uint8_t>(max_val);
        } else if (pattern_mode == 2) {
          src8_raw_[idx] = 0;
        } else {
          src8_raw_[idx] = ((x ^ y) & 1) ? 0 : static_cast<uint8_t>(max_val);
        }
      }
    }
    dgd_ptr = dgd8_raw_ + dgd_offset_;
    src_ptr = src8_raw_;
  } else {
#if CONFIG_AV1_HIGHBITDEPTH
    for (int y = -3; y < height + 3; ++y) {
      for (int x = -3; x < width + 3; ++x) {
        const int idx = dgd_offset_ + y * dgd_stride + x;
        if (pattern_mode == 0) {
          dgd16_raw_[idx] = static_cast<uint16_t>(rng_.Rand16() & max_val);
        } else if (pattern_mode == 1) {
          dgd16_raw_[idx] = 0;
        } else if (pattern_mode == 2) {
          dgd16_raw_[idx] = static_cast<uint16_t>(max_val);
        } else {
          dgd16_raw_[idx] = ((x + y) & 1) ? static_cast<uint16_t>(max_val) : 0;
        }
      }
    }
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int idx = y * src_stride + x;
        if (pattern_mode == 0) {
          src16_raw_[idx] = static_cast<uint16_t>(rng_.Rand16() & max_val);
        } else if (pattern_mode == 1) {
          src16_raw_[idx] = static_cast<uint16_t>(max_val);
        } else if (pattern_mode == 2) {
          src16_raw_[idx] = 0;
        } else {
          src16_raw_[idx] = ((x ^ y) & 1) ? 0 : static_cast<uint16_t>(max_val);
        }
      }
    }
    dgd_ptr = CONVERT_TO_BYTEPTR(dgd16_raw_ + dgd_offset_);
    src_ptr = CONVERT_TO_BYTEPTR(src16_raw_);
#else
    GTEST_SKIP() << "High bit-depth disabled";
#endif
  }

  constexpr int32_t kSentinel = 0x5a5a5a5a;
  const int flt_guard_pels = kFltPad + (height + 1) * flt_stride;
  ASSERT_LE(flt_guard_pels, buf_pels_);
  for (int idx = 0; idx < flt_guard_pels; ++idx) {
    flt0_ref_[idx] = kSentinel;
    flt1_ref_[idx] = kSentinel;
    flt0_tst_[idx] = kSentinel;
    flt1_tst_[idx] = kSentinel;
  }
  int32_t *const flt0_ref_ptr = flt0_ref_ + kFltPad;
  int32_t *const flt1_ref_ptr = flt1_ref_ + kFltPad;
  int32_t *const flt0_tst_ptr = flt0_tst_ + kFltPad;
  int32_t *const flt1_tst_ptr = flt1_tst_ + kFltPad;

  SgrSearchStats stats;
  const size_t req_size =
      av1_sgr_search_stats_buf_size(width, height, bit_depth);
  ASSERT_LE(req_size, stats_buf_size_);
  int prep_ret = -1;
  API_REGISTER_STATE_CHECK(
      prep_ret = prepare_func_(dgd_ptr, width, height, dgd_stride, bit_depth,
                               highbd, stats_buf_tst_, req_size, &stats));
  ASSERT_EQ(prep_ret, 0);
  EXPECT_EQ(stats.width, width);
  EXPECT_EQ(stats.height, height);
  EXPECT_EQ(stats.stride, ALIGN_POWER_OF_TWO(width + 2, 3));
  EXPECT_EQ(stats.r0_rows, (height + 3) >> 1);
  EXPECT_EQ(stats.r1_rows, height + 2);

  for (int pu_y = 0; pu_y < height; pu_y += RESTORATION_PROC_UNIT_SIZE) {
    const int pu_h = AOMMIN(RESTORATION_PROC_UNIT_SIZE, height - pu_y);
    for (int pu_x = 0; pu_x < width; pu_x += RESTORATION_PROC_UNIT_SIZE) {
      const int pu_w = AOMMIN(RESTORATION_PROC_UNIT_SIZE, width - pu_x);
      ASSERT_EQ(av1_selfguided_restoration_c(
                    dgd_ptr + pu_y * dgd_stride + pu_x, pu_w, pu_h, dgd_stride,
                    flt0_ref_ptr + pu_y * flt_stride + pu_x,
                    flt1_ref_ptr + pu_y * flt_stride + pu_x, flt_stride, ep,
                    bit_depth, highbd, sgr_buf_),
                0);
    }
  }

  const sgr_params_type *const params = &av1_sgr_params[ep];
  int64_t H_ref[2][2] = { { 0, 0 }, { 0, 0 } };
  int64_t C_ref[2] = { 0, 0 };
  if (!highbd) {
    av1_calc_proj_params_c(src_ptr, width, height, src_stride, dgd_ptr,
                           dgd_stride, flt0_ref_ptr, flt_stride, flt1_ref_ptr,
                           flt_stride, H_ref, C_ref, params);
  } else {
#if CONFIG_AV1_HIGHBITDEPTH
    av1_calc_proj_params_high_bd_c(
        src_ptr, width, height, src_stride, dgd_ptr, dgd_stride, flt0_ref_ptr,
        flt_stride, flt1_ref_ptr, flt_stride, H_ref, C_ref, params);
#endif
  }

  int32_t *const flt0_arg = (params->r[0] > 0) ? flt0_tst_ptr : nullptr;
  int32_t *const flt1_arg = (params->r[1] > 0) ? flt1_tst_ptr : nullptr;
  int64_t H_tst[2][2] = { { -1, -1 }, { -1, -1 } };
  int64_t C_tst[2] = { -1, -1 };
  int filt_ret = -1;
  API_REGISTER_STATE_CHECK(
      filt_ret = filter_func_(&stats, dgd_ptr, dgd_stride, src_ptr, src_stride,
                              flt0_arg, flt1_arg, flt_stride, ep, highbd, H_tst,
                              C_tst));
  ASSERT_EQ(filt_ret, 0);

  for (int x = -kFltPad; x < 0; ++x) {
    ASSERT_EQ(flt0_tst_ptr[x], kSentinel) << "flt0 wrote before buffer start";
    ASSERT_EQ(flt1_tst_ptr[x], kSentinel) << "flt1 wrote before buffer start";
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if (params->r[0] > 0) {
        ASSERT_EQ(flt0_tst_ptr[y * flt_stride + x],
                  flt0_ref_ptr[y * flt_stride + x])
            << "flt0 mismatch w=" << width << " h=" << height
            << " bd=" << bit_depth << " highbd=" << highbd << " ep=" << ep
            << " at (" << x << "," << y << ")";
      }
      if (params->r[1] > 0) {
        ASSERT_EQ(flt1_tst_ptr[y * flt_stride + x],
                  flt1_ref_ptr[y * flt_stride + x])
            << "flt1 mismatch w=" << width << " h=" << height
            << " bd=" << bit_depth << " highbd=" << highbd << " ep=" << ep
            << " at (" << x << "," << y << ")";
      }
    }
    for (int x = width; x < flt_stride; ++x) {
      ASSERT_EQ(flt0_tst_ptr[y * flt_stride + x], kSentinel)
          << "flt0 wrote past width at x=" << x;
      ASSERT_EQ(flt1_tst_ptr[y * flt_stride + x], kSentinel)
          << "flt1 wrote past width at x=" << x;
    }
  }
  for (int x = 0; x < flt_stride; ++x) {
    ASSERT_EQ(flt0_tst_ptr[height * flt_stride + x], kSentinel)
        << "flt0 wrote past bottom row at x=" << x;
    ASSERT_EQ(flt1_tst_ptr[height * flt_stride + x], kSentinel)
        << "flt1 wrote past bottom row at x=" << x;
  }

  ASSERT_EQ(H_tst[0][0], H_ref[0][0]) << "H00 w=" << width << " ep=" << ep;
  ASSERT_EQ(H_tst[0][1], H_ref[0][1]) << "H01 w=" << width << " ep=" << ep;
  ASSERT_EQ(H_tst[1][0], H_ref[1][0]) << "H10 w=" << width << " ep=" << ep;
  ASSERT_EQ(H_tst[1][1], H_ref[1][1]) << "H11 w=" << width << " ep=" << ep;
  ASSERT_EQ(C_tst[0], C_ref[0]) << "C0 w=" << width << " ep=" << ep;
  ASSERT_EQ(C_tst[1], C_ref[1]) << "C1 w=" << width << " ep=" << ep;
}

void SgrCachedSearchTest::VerifyPreparedStats(int width, int height,
                                              int dgd_stride, int bit_depth,
                                              int highbd) {
  const int max_val = (1 << bit_depth) - 1;
  const uint8_t *dgd_ptr = nullptr;
  if (!highbd) {
    for (int y = -3; y < height + 3; ++y) {
      for (int x = -3; x < width + 3; ++x) {
        dgd8_raw_[dgd_offset_ + y * dgd_stride + x] = rng_.Rand8();
      }
    }
    dgd_ptr = dgd8_raw_ + dgd_offset_;
  } else {
#if CONFIG_AV1_HIGHBITDEPTH
    for (int y = -3; y < height + 3; ++y) {
      for (int x = -3; x < width + 3; ++x) {
        dgd16_raw_[dgd_offset_ + y * dgd_stride + x] =
            static_cast<uint16_t>(rng_.Rand16() & max_val);
      }
    }
    dgd_ptr = CONVERT_TO_BYTEPTR(dgd16_raw_ + dgd_offset_);
#else
    (void)max_val;
    return;
#endif
  }

  SgrSearchStats ref_stats, tst_stats;
  const size_t req_size =
      av1_sgr_search_stats_buf_size(width, height, bit_depth);
  ASSERT_LE(req_size, stats_buf_size_);
  std::memset(stats_buf_ref_, 0xA5, req_size);
  std::memset(stats_buf_tst_, 0xA5, req_size);
  ASSERT_EQ(av1_sgr_prepare_search_stats_c(dgd_ptr, width, height, dgd_stride,
                                           bit_depth, highbd, stats_buf_ref_,
                                           req_size, &ref_stats),
            0);
  int prep_ret = -1;
  API_REGISTER_STATE_CHECK(
      prep_ret = prepare_func_(dgd_ptr, width, height, dgd_stride, bit_depth,
                               highbd, stats_buf_tst_, req_size, &tst_stats));
  ASSERT_EQ(prep_ret, 0);

  ASSERT_EQ(tst_stats.stride, ref_stats.stride);
  ASSERT_EQ(tst_stats.r0_rows, ref_stats.r0_rows);
  ASSERT_EQ(tst_stats.r1_rows, ref_stats.r1_rows);
  const int cols = width + 2;
  for (int r = 0; r < ref_stats.r0_rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const int idx = r * ref_stats.stride + c;
      ASSERT_EQ(tst_stats.p_r0[idx], ref_stats.p_r0[idx]);
      if (bit_depth > 10) {
        ASSERT_EQ(static_cast<const int32_t *>(tst_stats.sum1_r0)[idx],
                  static_cast<const int32_t *>(ref_stats.sum1_r0)[idx]);
      } else {
        ASSERT_EQ(static_cast<const uint16_t *>(tst_stats.sum1_r0)[idx],
                  static_cast<const uint16_t *>(ref_stats.sum1_r0)[idx]);
      }
    }
    for (int c = cols; c < ref_stats.stride; ++c) {
      const int idx = r * ref_stats.stride + c;
      ASSERT_EQ(tst_stats.p_r0[idx], 0U);
      if (bit_depth > 10) {
        ASSERT_EQ(static_cast<const int32_t *>(tst_stats.sum1_r0)[idx], 0);
      } else {
        ASSERT_EQ(static_cast<const uint16_t *>(tst_stats.sum1_r0)[idx], 0U);
      }
    }
  }
  for (int r = 0; r < ref_stats.r1_rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const int idx = r * ref_stats.stride + c;
      ASSERT_EQ(tst_stats.p_r1[idx], ref_stats.p_r1[idx]);
      ASSERT_EQ(tst_stats.sum1_r1[idx], ref_stats.sum1_r1[idx]);
    }
    for (int c = cols; c < ref_stats.stride; ++c) {
      const int idx = r * ref_stats.stride + c;
      ASSERT_EQ(tst_stats.p_r1[idx], 0U);
      ASSERT_EQ(tst_stats.sum1_r1[idx], 0U);
    }
  }
}

void SgrCachedSearchTest::RunSpeedForBitDepth(int bit_depth) {
  const int width = 256;
  const int height = 256;
  const int stride = width + 16;
  const int highbd = (bit_depth > 8) ? 1 : 0;
  const int max_val = (1 << bit_depth) - 1;
  const int shift = bit_depth - 8;

  for (int y = -3; y < height + 3; ++y) {
    for (int x = -3; x < width + 3; ++x) {
      const int base = ((x * 5 + y * 3) & 0xff) >> 1;
      const int block = ((x & 3) * 19 + (y & 7) * 13) % 53;
      const int noise = rng_.PseudoUniform(9);
      const int val8 = std::min(255, base + block + noise);
      const int val = std::min(max_val, val8 << shift);
      if (!highbd) {
        dgd8_raw_[dgd_offset_ + y * stride + x] = static_cast<uint8_t>(val);
      } else {
#if CONFIG_AV1_HIGHBITDEPTH
        dgd16_raw_[dgd_offset_ + y * stride + x] = static_cast<uint16_t>(val);
#endif
      }
    }
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int delta = rng_.PseudoUniform(11) - 5;
      if (!highbd) {
        const int d = dgd8_raw_[dgd_offset_ + y * stride + x];
        src8_raw_[y * stride + x] =
            static_cast<uint8_t>(std::max(0, std::min(max_val, d + delta)));
      } else {
#if CONFIG_AV1_HIGHBITDEPTH
        const int d = dgd16_raw_[dgd_offset_ + y * stride + x];
        src16_raw_[y * stride + x] =
            static_cast<uint16_t>(std::max(0, std::min(max_val, d + delta)));
#endif
      }
    }
  }

#if CONFIG_AV1_HIGHBITDEPTH
  const uint8_t *const dgd_ptr =
      highbd ? CONVERT_TO_BYTEPTR(dgd16_raw_ + dgd_offset_)
             : dgd8_raw_ + dgd_offset_;
  const uint8_t *const src_ptr =
      highbd ? CONVERT_TO_BYTEPTR(src16_raw_) : src8_raw_;
#else
  const uint8_t *const dgd_ptr = dgd8_raw_ + dgd_offset_;
  const uint8_t *const src_ptr = src8_raw_;
#endif
  const bool use_c_baseline = (prepare_func_ == av1_sgr_prepare_search_stats_c);
  const size_t req_size =
      av1_sgr_search_stats_buf_size(width, height, bit_depth);
  constexpr int kRuns = 200;
  volatile int64_t sink = 0;

  aom_usec_timer timer;
  aom_usec_timer_start(&timer);
  for (int run = 0; run < kRuns; ++run) {
    for (int ep = 0; ep < SGRPROJ_PARAMS; ++ep) {
      int64_t H[2][2] = { { 0, 0 }, { 0, 0 } };
      int64_t C[2] = { 0, 0 };
      for (int pu_y = 0; pu_y < height; pu_y += RESTORATION_PROC_UNIT_SIZE) {
        const int pu_h = AOMMIN(RESTORATION_PROC_UNIT_SIZE, height - pu_y);
        for (int pu_x = 0; pu_x < width; pu_x += RESTORATION_PROC_UNIT_SIZE) {
          const int pu_w = AOMMIN(RESTORATION_PROC_UNIT_SIZE, width - pu_x);
          if (use_c_baseline) {
            av1_selfguided_restoration_c(
                dgd_ptr + pu_y * stride + pu_x, pu_w, pu_h, stride,
                flt0_ref_ + pu_y * stride + pu_x,
                flt1_ref_ + pu_y * stride + pu_x, stride, ep, bit_depth, highbd,
                sgr_buf_);
          } else {
            av1_selfguided_restoration(dgd_ptr + pu_y * stride + pu_x, pu_w,
                                       pu_h, stride,
                                       flt0_ref_ + pu_y * stride + pu_x,
                                       flt1_ref_ + pu_y * stride + pu_x, stride,
                                       ep, bit_depth, highbd, sgr_buf_);
          }
        }
      }
      if (!highbd) {
        if (use_c_baseline) {
          av1_calc_proj_params_c(src_ptr, width, height, stride, dgd_ptr,
                                 stride, flt0_ref_, stride, flt1_ref_, stride,
                                 H, C, &av1_sgr_params[ep]);
        } else {
          av1_calc_proj_params(src_ptr, width, height, stride, dgd_ptr, stride,
                               flt0_ref_, stride, flt1_ref_, stride, H, C,
                               &av1_sgr_params[ep]);
        }
      } else {
#if CONFIG_AV1_HIGHBITDEPTH
        if (use_c_baseline) {
          av1_calc_proj_params_high_bd_c(
              src_ptr, width, height, stride, dgd_ptr, stride, flt0_ref_,
              stride, flt1_ref_, stride, H, C, &av1_sgr_params[ep]);
        } else {
          av1_calc_proj_params_high_bd(src_ptr, width, height, stride, dgd_ptr,
                                       stride, flt0_ref_, stride, flt1_ref_,
                                       stride, H, C, &av1_sgr_params[ep]);
        }
#endif
      }
      sink += H[0][0] + H[1][1] + C[0] + C[1];
    }
  }
  aom_usec_timer_mark(&timer);
  const double base_us = static_cast<double>(aom_usec_timer_elapsed(&timer));

  aom_usec_timer_start(&timer);
  for (int run = 0; run < kRuns; ++run) {
    SgrSearchStats stats;
    prepare_func_(dgd_ptr, width, height, stride, bit_depth, highbd,
                  stats_buf_tst_, req_size, &stats);
    for (int ep = 0; ep < SGRPROJ_PARAMS; ++ep) {
      int64_t H[2][2] = { { 0, 0 }, { 0, 0 } };
      int64_t C[2] = { 0, 0 };
      filter_func_(&stats, dgd_ptr, stride, src_ptr, stride, flt0_tst_,
                   flt1_tst_, stride, ep, highbd, H, C);
      sink += H[0][0] + H[1][1] + C[0] + C[1];
    }
  }
  aom_usec_timer_mark(&timer);
  const double cached_us = static_cast<double>(aom_usec_timer_elapsed(&timer));
  (void)sink;
  printf("SGR 256x256 %db x16 ep: baseline=%.1f us cached=%.1f us (%.2fx)\n",
         bit_depth, base_us / kRuns, cached_us / kRuns, base_us / cached_us);
}

void SgrCachedSearchTest::RunSpeed() {
  RunSpeedForBitDepth(8);
#if CONFIG_AV1_HIGHBITDEPTH
  RunSpeedForBitDepth(10);
#endif
}

TEST_P(SgrCachedSearchTest, RandomWidthsHeightsAndStrides) {
  static constexpr int kWidths[] = { 1,   2,   3,   7,   8,   9,   15,
                                     16,  17,  31,  63,  64,  65,  79,
                                     127, 128, 129, 255, 257, 383, 384 };
  static constexpr int kHeights[] = { 1,  2,  3,  4,  5,   7,   8,
                                      17, 32, 64, 65, 129, 391, kMaxRuHeight };
  const int num_w = static_cast<int>(sizeof(kWidths) / sizeof(kWidths[0]));
  const int num_h = static_cast<int>(sizeof(kHeights) / sizeof(kHeights[0]));
#if CONFIG_AV1_HIGHBITDEPTH
  static constexpr int kBds[] = { 8, 10, 12 };
#else
  static constexpr int kBds[] = { 8 };
#endif
  for (int bd : kBds) {
    const int highbd = (bd > 8) ? 1 : 0;
    for (int wi = 0; wi < num_w && !HasFatalFailure(); ++wi) {
      const int w = kWidths[wi];
      const int h = kHeights[(wi + bd) % num_h];
      const int dgd_stride = w + 6 + ((wi & 1) ? 0 : 19);
      const int src_stride = w + ((wi & 2) ? 0 : 13);
      const int flt_stride = w + ((wi % 3 == 0) ? 0 : 17);
      const int ep = (wi * 5 + bd) % SGRPROJ_PARAMS;
      VerifyCase(w, h, dgd_stride, src_stride, flt_stride, bd, highbd, ep, 0);
    }
    for (int ep = 0; ep < SGRPROJ_PARAMS && !HasFatalFailure(); ++ep) {
      const int w = (rng_.Rand16() % MAX_DATA_BLOCK) + 1;
      const int h = (rng_.Rand16() % kMaxRuHeight) + 1;
      VerifyCase(w, h, w + 15, w + 11, w + 9, bd, highbd, ep, 0);
    }
  }
#if CONFIG_AV1_HIGHBITDEPTH
  VerifyCase(65, 17, 80, 72, 72, 8, 1, 0, 0);
#endif
}

TEST_P(SgrCachedSearchTest, ExtremeValuesAndErrorHandling) {
  EXPECT_EQ(av1_sgr_search_stats_buf_size(0, 16, 8), 0U);
  EXPECT_EQ(av1_sgr_search_stats_buf_size(16, 0, 8), 0U);
  EXPECT_EQ(av1_sgr_search_stats_buf_size(-1, 16, 8), 0U);
  EXPECT_EQ(av1_sgr_search_stats_buf_size(64, 16, 9), 0U);
  EXPECT_EQ(av1_sgr_search_stats_buf_size(INT_MAX, 16, 8), 0U);
  EXPECT_EQ(av1_sgr_search_stats_buf_size(64, INT_MAX, 8), 0U);

  SgrSearchStats stats;
  const size_t req = av1_sgr_search_stats_buf_size(64, 16, 8);
  EXPECT_EQ(prepare_func_(dgd8_raw_ + dgd_offset_, 64, 16, 80, 8, 0,
                          stats_buf_tst_, req - SGRPROJ_SGR_BUF_ALIGN, &stats),
            -1);
  EXPECT_EQ(prepare_func_(dgd8_raw_ + dgd_offset_, 64, 16, 80, 8, 0,
                          stats_buf_tst_ + 1, req - 1, &stats),
            -1);
  EXPECT_EQ(prepare_func_(dgd8_raw_ + dgd_offset_, 64, 16, 80, 8, 0,
                          stats_buf_tst_ + 1, req, &stats),
            0);
  EXPECT_EQ(
      prepare_func_(nullptr, 64, 16, 80, 8, 0, stats_buf_tst_, req, &stats),
      -1);
  EXPECT_EQ(prepare_func_(dgd8_raw_ + dgd_offset_, 64, 16, 63, 8, 0,
                          stats_buf_tst_, req, &stats),
            -1);

  ASSERT_EQ(prepare_func_(dgd8_raw_ + dgd_offset_, 64, 16, 80, 8, 0,
                          stats_buf_tst_, req, &stats),
            0);
  int64_t H_err[2][2];
  int64_t C_err[2];
  EXPECT_EQ(filter_func_(nullptr, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);
  EXPECT_EQ(filter_func_(&stats, nullptr, 80, src8_raw_, 64, flt0_tst_,
                         flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, nullptr, 64,
                         flt0_tst_, flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 64, -1, 0, H_err, C_err),
            -1);
  EXPECT_EQ(
      filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                   flt0_tst_, flt1_tst_, 64, SGRPROJ_PARAMS, 0, H_err, C_err),
      -1);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         nullptr, flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, nullptr, 64, 0, 0, H_err, C_err),
            -1);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 63, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 63,
                         flt0_tst_, flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 63, 0, 0, H_err, C_err),
            -1);
  SgrSearchStats bad_stats = stats;
  bad_stats.bit_depth = 9;
  EXPECT_EQ(filter_func_(&bad_stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);
  EXPECT_EQ(prepare_func_(dgd8_raw_ + dgd_offset_, 64, 16, 80, 10, 0,
                          stats_buf_tst_, req, &bad_stats),
            -1);
  EXPECT_EQ(bad_stats.bit_depth, 9);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 64, 0, 0, nullptr, C_err),
            -1);
  EXPECT_EQ(filter_func_(&stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 64, 0, 0, H_err, nullptr),
            -1);
  bad_stats = stats;
  bad_stats.width = INT_MAX - 1;
  EXPECT_EQ(filter_func_(&bad_stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);
  bad_stats = stats;
  bad_stats.bit_depth = 10;
  EXPECT_EQ(filter_func_(&bad_stats, dgd8_raw_ + dgd_offset_, 80, src8_raw_, 64,
                         flt0_tst_, flt1_tst_, 64, 0, 0, H_err, C_err),
            -1);

  static constexpr int kEdgeW[] = { 1, 7, 65, 129 };
  static constexpr int kEdgeH[] = { 1, 2, 3, 17 };
#if CONFIG_AV1_HIGHBITDEPTH
  static constexpr int kBds[] = { 8, 10, 12 };
#else
  static constexpr int kBds[] = { 8 };
#endif
  for (int bd : kBds) {
    const int highbd = (bd > 8) ? 1 : 0;
    for (int i = 0; i < 4 && !HasFatalFailure(); ++i) {
      const int w = kEdgeW[i];
      const int h = kEdgeH[i];
      for (int mode = 1; mode <= 3 && !HasFatalFailure(); ++mode) {
        VerifyCase(w, h, w + 6, w, w, bd, highbd, 0, mode);
        VerifyCase(w, h, w + 6, w, w, bd, highbd, 10, mode);
        VerifyCase(w, h, w + 6, w, w, bd, highbd, 14, mode);
      }
    }
  }
}

TEST_P(SgrCachedSearchTest, ComparePreparedStatsVsC) {
  static constexpr int kWidths[] = { 1,  7,   8,   15,  16,  63,  64,
                                     65, 128, 129, 255, 256, 383, 384 };
  static constexpr int kHeights[] = { 1, 2, 3, 16, 17, 65 };
  for (int w : kWidths) {
    for (int h : kHeights) {
      VerifyPreparedStats(w, h, w + 11, 8, 0);
#if CONFIG_AV1_HIGHBITDEPTH
      VerifyPreparedStats(w, h, w + 11, 10, 1);
      VerifyPreparedStats(w, h, w + 11, 12, 1);
#endif
    }
  }
  VerifyPreparedStats(MAX_DATA_BLOCK, kMaxRuHeight, MAX_DATA_BLOCK + 11, 8, 0);
#if CONFIG_AV1_HIGHBITDEPTH
  VerifyPreparedStats(MAX_DATA_BLOCK, kMaxRuHeight, MAX_DATA_BLOCK + 11, 10, 1);
  VerifyPreparedStats(MAX_DATA_BLOCK, kMaxRuHeight, MAX_DATA_BLOCK + 11, 12, 1);
#endif
}

TEST_P(SgrCachedSearchTest, DISABLED_Speed) { RunSpeed(); }

static int sgr_prepare_rtcd(const uint8_t *dgd8, int width, int height,
                            int dgd_stride, int bit_depth, int highbd,
                            void *buf, size_t buf_size, SgrSearchStats *stats) {
  return av1_sgr_prepare_search_stats(dgd8, width, height, dgd_stride,
                                      bit_depth, highbd, buf, buf_size, stats);
}

static int sgr_filter_rtcd(const SgrSearchStats *stats, const uint8_t *dgd8,
                           int dgd_stride, const uint8_t *src8, int src_stride,
                           int32_t *flt0, int32_t *flt1, int flt_stride,
                           int sgr_params_idx, int highbd, int64_t H[2][2],
                           int64_t C[2]) {
  return av1_sgr_filter_and_proj_params_cached(
      stats, dgd8, dgd_stride, src8, src_stride, flt0, flt1, flt_stride,
      sgr_params_idx, highbd, H, C);
}

INSTANTIATE_TEST_SUITE_P(C, SgrCachedSearchTest,
                         ::testing::Values(std::make_tuple(
                             av1_sgr_prepare_search_stats_c,
                             av1_sgr_filter_and_proj_params_cached_c)));

INSTANTIATE_TEST_SUITE_P(RTCD, SgrCachedSearchTest,
                         ::testing::Values(std::make_tuple(sgr_prepare_rtcd,
                                                           sgr_filter_rtcd)));

#if HAVE_NEON && AOM_ARCH_AARCH64
INSTANTIATE_TEST_SUITE_P(NEON, SgrCachedSearchTest,
                         ::testing::Values(std::make_tuple(
                             av1_sgr_prepare_search_stats_neon,
                             av1_sgr_filter_and_proj_params_cached_neon)));
#endif  // HAVE_NEON && AOM_ARCH_AARCH64

}  // namespace sgr_cached_search_test
