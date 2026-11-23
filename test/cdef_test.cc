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
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom_mem/aom_mem.h"
#include "aom_ports/aom_timer.h"
#include "av1/common/cdef_block.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"

using libaom_test::ACMRandom;

namespace {

using CdefFilterBlockFunctions = std::array<cdef_filter_block_func, 4>;

using cdef_dir_param_t =
    std::tuple<CdefFilterBlockFunctions, CdefFilterBlockFunctions, BLOCK_SIZE,
               int, int>;

class CDEFBlockTest : public ::testing::TestWithParam<cdef_dir_param_t> {
 public:
  ~CDEFBlockTest() override = default;
  void SetUp() override {
    cdef_ = GET_PARAM(0);
    ref_cdef_ = GET_PARAM(1);
    bsize_ = GET_PARAM(2);
    boundary_ = GET_PARAM(3);
    depth_ = GET_PARAM(4);
  }

 protected:
  BLOCK_SIZE bsize_;
  int boundary_;
  int depth_;
  CdefFilterBlockFunctions cdef_;
  CdefFilterBlockFunctions ref_cdef_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFBlockTest);

using CDEFBlockHighbdTest = CDEFBlockTest;
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFBlockHighbdTest);

using CDEFSpeedTest = CDEFBlockTest;
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFSpeedTest);

using CDEFSpeedHighbdTest = CDEFBlockTest;
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFSpeedHighbdTest);

int64_t test_cdef(BLOCK_SIZE bsize, int iterations,
                  CdefFilterBlockFunctions cdef,
                  CdefFilterBlockFunctions ref_cdef, int boundary, int depth) {
  aom_usec_timer ref_timer;
  int64_t ref_elapsed_time = 0;
  const int size = 8;
  const int ysize = size + 2 * CDEF_VBORDER;
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  DECLARE_ALIGNED(16, uint16_t, s[ysize * CDEF_BSTRIDE]);
  DECLARE_ALIGNED(16, static uint16_t, d[size * size]);
  DECLARE_ALIGNED(16, static uint16_t, ref_d[size * size]);
  memset(ref_d, 0, sizeof(ref_d));
  memset(d, 0, sizeof(d));

  int error = 0, pristrength = 0, secstrength, dir;
  int pridamping, secdamping, bits, level, count,
      errdepth = 0, errpristrength = 0, errsecstrength = 0, errboundary = 0,
      errpridamping = 0, errsecdamping = 0;
  unsigned int pos = 0;

  const int block_width =
      ((bsize == BLOCK_8X8) || (bsize == BLOCK_8X4)) ? 8 : 4;
  const int block_height =
      ((bsize == BLOCK_8X8) || (bsize == BLOCK_4X8)) ? 8 : 4;
  assert(depth >= 8);  // Suppress static analysis warning w/negative depth - 8.
  const unsigned int max_pos = size * size >> static_cast<int>(depth == 8);
  for (pridamping = 3 + depth - 8; pridamping < 7 - 3 * !!boundary + depth - 8;
       pridamping++) {
    for (secdamping = 3 + depth - 8;
         secdamping < 7 - 3 * !!boundary + depth - 8; secdamping++) {
      for (count = 0; count < iterations; count++) {
        for (level = 0; level < (1 << depth) && !error;
             level += (2 + 6 * !!boundary) << (depth - 8)) {
          for (bits = 1; bits <= depth && !error; bits += 1 + 3 * !!boundary) {
            for (unsigned int i = 0; i < sizeof(s) / sizeof(*s); i++)
              s[i] = clamp((rnd.Rand16() & ((1 << bits) - 1)) + level, 0,
                           (1 << depth) - 1);
            if (boundary) {
              if (boundary & 1) {  // Left
                for (int i = 0; i < ysize; i++)
                  for (int j = 0; j < CDEF_HBORDER; j++)
                    s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
              }
              if (boundary & 2) {  // Right
                for (int i = 0; i < ysize; i++)
                  for (int j = CDEF_HBORDER + size; j < CDEF_BSTRIDE; j++)
                    s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
              }
              if (boundary & 4) {  // Above
                for (int i = 0; i < CDEF_VBORDER; i++)
                  for (int j = 0; j < CDEF_BSTRIDE; j++)
                    s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
              }
              if (boundary & 8) {  // Below
                for (int i = CDEF_VBORDER + size; i < ysize; i++)
                  for (int j = 0; j < CDEF_BSTRIDE; j++)
                    s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
              }
            }
            for (dir = 0; dir < 8; dir++) {
              for (pristrength = 0; pristrength <= 19 << (depth - 8) && !error;
                   pristrength += (1 + 4 * !!boundary) << (depth - 8)) {
                if (pristrength == 16) pristrength = 19;
                for (secstrength = 0; secstrength <= 4 << (depth - 8) && !error;
                     secstrength += 1 << (depth - 8)) {
                  if (secstrength == 3 << (depth - 8)) continue;

                  const int strength_index =
                      (secstrength == 0) | ((pristrength == 0) << 1);

                  aom_usec_timer_start(&ref_timer);
                  ref_cdef[strength_index](
                      ref_d, size,
                      s + CDEF_HBORDER + CDEF_VBORDER * CDEF_BSTRIDE,
                      pristrength, secstrength, dir, pridamping, secdamping,
                      depth - 8, block_width, block_height);
                  aom_usec_timer_mark(&ref_timer);
                  ref_elapsed_time += aom_usec_timer_elapsed(&ref_timer);
                  // If cdef and ref_cdef are the same, we're just testing
                  // speed
                  if (cdef[0] != ref_cdef[0])
                    API_REGISTER_STATE_CHECK(cdef[strength_index](
                        d, size, s + CDEF_HBORDER + CDEF_VBORDER * CDEF_BSTRIDE,
                        pristrength, secstrength, dir, pridamping, secdamping,
                        depth - 8, block_width, block_height));
                  if (ref_cdef[0] != cdef[0]) {
                    for (pos = 0; pos < max_pos && !error; pos++) {
                      error = ref_d[pos] != d[pos];
                      errdepth = depth;
                      errpristrength = pristrength;
                      errsecstrength = secstrength;
                      errboundary = boundary;
                      errpridamping = pridamping;
                      errsecdamping = secdamping;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  pos--;
  EXPECT_EQ(0, error) << "Error: CDEFBlockTest, SIMD and C mismatch."
                      << std::endl
                      << "First error at " << pos % size << "," << pos / size
                      << " (" << (int16_t)ref_d[pos] << " : " << (int16_t)d[pos]
                      << ") " << std::endl
                      << "pristrength: " << errpristrength << std::endl
                      << "pridamping: " << errpridamping << std::endl
                      << "secstrength: " << errsecstrength << std::endl
                      << "secdamping: " << errsecdamping << std::endl
                      << "depth: " << errdepth << std::endl
                      << "size: " << bsize << std::endl
                      << "boundary: " << errboundary << std::endl
                      << std::endl;

  return ref_elapsed_time;
}

void test_cdef_speed(BLOCK_SIZE bsize, int iterations,
                     CdefFilterBlockFunctions cdef,
                     CdefFilterBlockFunctions ref_cdef, int boundary,
                     int depth) {
  int64_t ref_elapsed_time =
      test_cdef(bsize, iterations, ref_cdef, ref_cdef, boundary, depth);

  int64_t elapsed_time =
      test_cdef(bsize, iterations, cdef, cdef, boundary, depth);

  std::cout << "C time: " << ref_elapsed_time << " us" << std::endl
            << "SIMD time: " << elapsed_time << " us" << std::endl;

  EXPECT_GT(ref_elapsed_time, elapsed_time)
      << "Error: CDEFSpeedTest, SIMD slower than C." << std::endl
      << "C time: " << ref_elapsed_time << " us" << std::endl
      << "SIMD time: " << elapsed_time << " us" << std::endl;
}

using find_dir_t = int (*)(const uint16_t *img, int stride, int32_t *var,
                           int coeff_shift);

using find_dir_param_t = std::tuple<find_dir_t, find_dir_t>;

class CDEFFindDirTest : public ::testing::TestWithParam<find_dir_param_t> {
 public:
  ~CDEFFindDirTest() override = default;
  void SetUp() override {
    finddir_ = GET_PARAM(0);
    ref_finddir_ = GET_PARAM(1);
  }

 protected:
  find_dir_t finddir_;
  find_dir_t ref_finddir_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFFindDirTest);

using CDEFFindDirSpeedTest = CDEFFindDirTest;
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFFindDirSpeedTest);

void test_finddir(int (*finddir)(const uint16_t *img, int stride, int32_t *var,
                                 int coeff_shift),
                  int (*ref_finddir)(const uint16_t *img, int stride,
                                     int32_t *var, int coeff_shift)) {
  const int size = 8;
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  DECLARE_ALIGNED(16, uint16_t, s[size * size]);

  int error = 0;
  int depth, bits, level, count, errdepth = 0;
  int ref_res = 0, res = 0;
  int32_t ref_var = 0, var = 0;

  for (depth = 8; depth <= 12 && !error; depth += 2) {
    for (count = 0; count < 512 && !error; count++) {
      for (level = 0; level < (1 << depth) && !error;
           level += 1 << (depth - 8)) {
        for (bits = 1; bits <= depth && !error; bits++) {
          for (unsigned int i = 0; i < sizeof(s) / sizeof(*s); i++)
            s[i] = clamp((rnd.Rand16() & ((1 << bits) - 1)) + level, 0,
                         (1 << depth) - 1);
          for (int c = 0; c < 1 + 9 * (finddir == ref_finddir); c++)
            ref_res = ref_finddir(s, size, &ref_var, depth - 8);
          if (finddir != ref_finddir)
            API_REGISTER_STATE_CHECK(res = finddir(s, size, &var, depth - 8));
          if (ref_finddir != finddir) {
            if (res != ref_res || var != ref_var) error = 1;
            errdepth = depth;
          }
        }
      }
    }
  }

  EXPECT_EQ(0, error) << "Error: CDEFFindDirTest, SIMD and C mismatch."
                      << std::endl
                      << "return: " << res << " : " << ref_res << std::endl
                      << "var: " << var << " : " << ref_var << std::endl
                      << "depth: " << errdepth << std::endl
                      << std::endl;
}

void test_finddir_speed(int (*finddir)(const uint16_t *img, int stride,
                                       int32_t *var, int coeff_shift),
                        int (*ref_finddir)(const uint16_t *img, int stride,
                                           int32_t *var, int coeff_shift)) {
  aom_usec_timer ref_timer;
  aom_usec_timer timer;

  aom_usec_timer_start(&ref_timer);
  test_finddir(ref_finddir, ref_finddir);
  aom_usec_timer_mark(&ref_timer);
  int64_t ref_elapsed_time = aom_usec_timer_elapsed(&ref_timer);

  aom_usec_timer_start(&timer);
  test_finddir(finddir, finddir);
  aom_usec_timer_mark(&timer);
  int64_t elapsed_time = aom_usec_timer_elapsed(&timer);

  EXPECT_GT(ref_elapsed_time, elapsed_time)
      << "Error: CDEFFindDirSpeedTest, SIMD slower than C." << std::endl
      << "C time: " << ref_elapsed_time << " us" << std::endl
      << "SIMD time: " << elapsed_time << " us" << std::endl;
}

using find_dir_dual_t = void (*)(const uint16_t *img1, const uint16_t *img2,
                                 int stride, int32_t *var1, int32_t *var2,
                                 int coeff_shift, int *out1, int *out2);

using find_dir_dual_param_t = std::tuple<find_dir_dual_t, find_dir_dual_t>;

class CDEFFindDirDualTest
    : public ::testing::TestWithParam<find_dir_dual_param_t> {
 public:
  ~CDEFFindDirDualTest() override = default;
  void SetUp() override {
    finddir_ = GET_PARAM(0);
    ref_finddir_ = GET_PARAM(1);
  }

 protected:
  find_dir_dual_t finddir_;
  find_dir_dual_t ref_finddir_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFFindDirDualTest);

using CDEFFindDirDualSpeedTest = CDEFFindDirDualTest;
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFFindDirDualSpeedTest);

void test_finddir_dual(
    void (*finddir)(const uint16_t *img1, const uint16_t *img2, int stride,
                    int32_t *var1, int32_t *var2, int coeff_shift, int *out1,
                    int *out2),
    void (*ref_finddir)(const uint16_t *img1, const uint16_t *img2, int stride,
                        int32_t *var1, int32_t *var2, int coeff_shift,
                        int *out1, int *out2)) {
  const int size_wd = 16;
  const int size_ht = 8;
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  DECLARE_ALIGNED(16, uint16_t, s[size_ht * size_wd]);

  int error = 0, errdepth = 0;
  int32_t ref_var[2] = { 0 };
  int ref_dir[2] = { 0 };
  int32_t var[2] = { 0 };
  int dir[2] = { 0 };

  for (int depth = 8; depth <= 12 && !error; depth += 2) {
    for (int count = 0; count < 512 && !error; count++) {
      for (int level = 0; level < (1 << depth) && !error;
           level += 1 << (depth - 8)) {
        for (int bits = 1; bits <= depth && !error; bits++) {
          for (unsigned int i = 0; i < sizeof(s) / sizeof(*s); i++)
            s[i] = clamp((rnd.Rand16() & ((1 << bits) - 1)) + level, 0,
                         (1 << depth) - 1);
          for (int c = 0; c < 1 + 9 * (finddir == ref_finddir); c++)
            ref_finddir(s, s + 8, size_wd, &ref_var[0], &ref_var[1], depth - 8,
                        &ref_dir[0], &ref_dir[1]);
          if (finddir != ref_finddir)
            API_REGISTER_STATE_CHECK(finddir(s, s + 8, size_wd, &var[0],
                                             &var[1], depth - 8, &dir[0],
                                             &dir[1]));
          if (ref_finddir != finddir) {
            for (int j = 0; j < 2; j++) {
              if (ref_dir[j] != dir[j] || ref_var[j] != var[j]) error = 1;
            }
            errdepth = depth;
          }
        }
      }
    }
  }

  for (int j = 0; j < 2; j++) {
    EXPECT_EQ(0, error) << "Error: CDEFFindDirTest, SIMD and C mismatch."
                        << std::endl
                        << "direction: " << dir[j] << " : " << ref_dir[j]
                        << std::endl
                        << "variance: " << var[j] << " : " << ref_var[j]
                        << std::endl
                        << "depth: " << errdepth << std::endl
                        << std::endl;
  }
}

void test_finddir_dual_speed(
    void (*finddir)(const uint16_t *img1, const uint16_t *img2, int stride,
                    int32_t *var1, int32_t *var2, int coeff_shift, int *out1,
                    int *out2),
    void (*ref_finddir)(const uint16_t *img1, const uint16_t *img2, int stride,
                        int32_t *var1, int32_t *var2, int coeff_shift,
                        int *out1, int *out2)) {
  aom_usec_timer ref_timer;
  aom_usec_timer timer;

  aom_usec_timer_start(&ref_timer);
  test_finddir_dual(ref_finddir, ref_finddir);
  aom_usec_timer_mark(&ref_timer);
  const double ref_elapsed_time =
      static_cast<double>(aom_usec_timer_elapsed(&ref_timer));

  aom_usec_timer_start(&timer);
  test_finddir_dual(finddir, finddir);
  aom_usec_timer_mark(&timer);
  const double elapsed_time =
      static_cast<double>(aom_usec_timer_elapsed(&timer));

  printf(
      "ref_time=%lf \t simd_time=%lf \t "
      "gain=%lf \n",
      ref_elapsed_time, elapsed_time, ref_elapsed_time / elapsed_time);
}

#define MAX_CDEF_BLOCK 256

constexpr int kIterations = 100;

using CDEFCopyRect8To16 = void (*)(uint16_t *dst, int dstride,
                                   const uint8_t *src, int sstride, int width,
                                   int height);

using CDEFCopyRect8To16Param = std::tuple<CDEFCopyRect8To16, CDEFCopyRect8To16>;

class CDEFCopyRect8to16Test
    : public ::testing::TestWithParam<CDEFCopyRect8To16Param> {
 public:
  CDEFCopyRect8to16Test()
      : rnd_(libaom_test::ACMRandom::DeterministicSeed()),
        test_func_(GET_PARAM(0)), ref_func_(GET_PARAM(1)) {}
  ~CDEFCopyRect8to16Test() override = default;
  void SetUp() override {
    src_ = reinterpret_cast<uint8_t *>(
        aom_memalign(8, sizeof(uint8_t) * MAX_CDEF_BLOCK * MAX_CDEF_BLOCK));
    ASSERT_NE(src_, nullptr);
    ref_dst_ = reinterpret_cast<uint16_t *>(
        aom_memalign(16, sizeof(uint16_t) * MAX_CDEF_BLOCK * MAX_CDEF_BLOCK));
    ASSERT_NE(ref_dst_, nullptr);
    test_dst_ = reinterpret_cast<uint16_t *>(
        aom_memalign(16, sizeof(uint16_t) * MAX_CDEF_BLOCK * MAX_CDEF_BLOCK));
    ASSERT_NE(test_dst_, nullptr);
  }

  void TearDown() override {
    aom_free(src_);
    aom_free(ref_dst_);
    aom_free(test_dst_);
  }

  void test_copy_rect_8_to_16(CDEFCopyRect8To16 test_func,
                              CDEFCopyRect8To16 ref_func) {
    constexpr int stride = MAX_CDEF_BLOCK;
    int error = 0;
    for (int k = 0; k < kIterations && !error; k++) {
      // This function operates on values of width that are either 4 or a
      // multiple of 8. For height, generate a random value between 1 and 256,
      // making sure it is even.
      const int width = k == 0 ? 4 : (rnd_.Rand8() % 32 + 1) * 8;
      const int height = k == 0 ? 4 : (rnd_.Rand8() % 128 + 1) * 2;
      for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
          src_[i * stride + j] = rnd_.Rand8();
        }
      }

      ref_func(ref_dst_, stride, src_, stride, width, height);
      test_func(test_dst_, stride, src_, stride, width, height);

      int i, j;
      for (i = 0; i < height; i++) {
        for (j = 0; j < width; j++) {
          if (test_dst_[i * stride + j] != ref_dst_[i * stride + j]) {
            error = 1;
            break;
          }
        }
        if (error) {
          break;
        }
      }
      EXPECT_EQ(0, error)
          << "Error: CDEFCopyRect8to16Test, SIMD and C mismatch." << std::endl
          << "First error at " << i << "," << j << " ("
          << ref_dst_[i * stride + j] << " : " << test_dst_[i * stride + j]
          << ") " << std::endl
          << "width: " << width << std::endl
          << "height: " << height << std::endl
          << std::endl;
    }
  }

 protected:
  libaom_test::ACMRandom rnd_;
  uint8_t *src_;
  uint16_t *ref_dst_;
  uint16_t *test_dst_;
  CDEFCopyRect8To16 test_func_;
  CDEFCopyRect8To16 ref_func_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFCopyRect8to16Test);

#if CONFIG_AV1_HIGHBITDEPTH
using CDEFCopyRect16To16 = void (*)(uint16_t *dst, int dstride,
                                    const uint16_t *src, int sstride, int width,
                                    int height);

using CDEFCopyRect16To16Param =
    std::tuple<CDEFCopyRect16To16, CDEFCopyRect16To16>;

class CDEFCopyRect16to16Test
    : public ::testing::TestWithParam<CDEFCopyRect16To16Param> {
 public:
  CDEFCopyRect16to16Test()
      : rnd_(libaom_test::ACMRandom::DeterministicSeed()),
        test_func_(GET_PARAM(0)), ref_func_(GET_PARAM(1)) {}
  ~CDEFCopyRect16to16Test() override = default;
  void SetUp() override {
    src_ = reinterpret_cast<uint16_t *>(
        aom_memalign(16, sizeof(uint16_t) * MAX_CDEF_BLOCK * MAX_CDEF_BLOCK));
    ASSERT_NE(src_, nullptr);
    ref_dst_ = reinterpret_cast<uint16_t *>(
        aom_memalign(16, sizeof(uint16_t) * MAX_CDEF_BLOCK * MAX_CDEF_BLOCK));
    ASSERT_NE(ref_dst_, nullptr);
    test_dst_ = reinterpret_cast<uint16_t *>(
        aom_memalign(16, sizeof(uint16_t) * MAX_CDEF_BLOCK * MAX_CDEF_BLOCK));
    ASSERT_NE(test_dst_, nullptr);
  }

  void TearDown() override {
    aom_free(src_);
    aom_free(ref_dst_);
    aom_free(test_dst_);
  }

  void test_copy_rect_16_to_16(CDEFCopyRect16To16 test_func,
                               CDEFCopyRect16To16 ref_func) {
    constexpr int stride = MAX_CDEF_BLOCK;
    int error = 0;
    for (int k = 0; k < kIterations && !error; k++) {
      // This function operates on values of width that are either 4 or a
      // multiple of 8. For height, generate a random value between 1 and 256,
      // making sure it is even.
      const int width = k == 0 ? 4 : (rnd_.Rand8() % 32 + 1) * 8;
      const int height = k == 0 ? 4 : (rnd_.Rand8() % 128 + 1) * 2;
      for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
          src_[i * stride + j] = rnd_.Rand16();
        }
      }

      ref_func(ref_dst_, stride, src_, stride, width, height);
      test_func(test_dst_, stride, src_, stride, width, height);

      int i, j;
      for (i = 0; i < height; i++) {
        for (j = 0; j < width; j++) {
          if (test_dst_[i * stride + j] != ref_dst_[i * stride + j]) {
            error = 1;
            break;
          }
        }
        if (error) {
          break;
        }
      }
      EXPECT_EQ(0, error)
          << "Error: CDEFCopyRect16to16Test, SIMD and C mismatch." << std::endl
          << "First error at " << i << "," << j << " ("
          << ref_dst_[i * stride + j] << " : " << test_dst_[i * stride + j]
          << ") " << std::endl
          << "width: " << width << std::endl
          << "height: " << height << std::endl
          << std::endl;
    }
  }

 protected:
  libaom_test::ACMRandom rnd_;
  uint16_t *src_;
  uint16_t *ref_dst_;
  uint16_t *test_dst_;
  CDEFCopyRect16To16 test_func_;
  CDEFCopyRect16To16 ref_func_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFCopyRect16to16Test);
#endif  // CONFIG_AV1_HIGHBITDEPTH

void test_cdef_8bit_subblock_border(BLOCK_SIZE bsize,
                                    CdefFilterBlockFunctions cdef,
                                    CdefFilterBlockFunctions ref_cdef,
                                    int boundary, int depth) {
  ASSERT_EQ(depth, 8);
  constexpr int kDstride = 16;
  constexpr int kDstRows = 8 + 2;
  constexpr uint8_t kCanary = 0xa5;
  const int block_width =
      ((bsize == BLOCK_8X8) || (bsize == BLOCK_8X4)) ? 8 : 4;
  const int block_height =
      ((bsize == BLOCK_8X8) || (bsize == BLOCK_4X8)) ? 8 : 4;
  const int ysize = block_height + 2 * CDEF_VBORDER;
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  DECLARE_ALIGNED(16, uint16_t, s[(8 + 2 * CDEF_VBORDER) * CDEF_BSTRIDE]);
  DECLARE_ALIGNED(16, uint8_t, d_buf[kDstRows * kDstride]);
  DECLARE_ALIGNED(16, uint8_t, ref_buf[kDstRows * kDstride]);
  uint8_t *const d = d_buf + kDstride;
  uint8_t *const ref_d = ref_buf + kDstride;

  static constexpr int kPriStrengths[] = { 0, 2, 5, 12, 15 };
  static constexpr int kSecStrengths[] = { 0, 1, 2, 4 };
  static constexpr int kDampings[] = { 2, 3, 5, 6 };

  // Pattern 0: uniform random [0, 255]; pattern 1: extreme {0, 1, 254, 255};
  // pattern 2 (boundary == 0 only): CDEF_VERY_LARGE right outside the 2-pixel
  // tap window (col >= block_width + 2) to exercise interior unpack masking.
  const int num_patterns = (boundary == 0) ? 3 : 2;
  for (int pat = 0; pat < num_patterns; ++pat) {
    for (int i = 0; i < ysize * CDEF_BSTRIDE; ++i) {
      if (pat == 1) {
        static constexpr uint16_t kExtremes[4] = { 0, 1, 254, 255 };
        s[i] = kExtremes[rnd.Rand8() & 3];
      } else {
        s[i] = rnd.Rand8();
      }
    }
    if (boundary & 1) {  // Left (col < 0)
      for (int i = 0; i < ysize; ++i)
        for (int j = 0; j < CDEF_HBORDER; ++j)
          s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
    }
    if (boundary & 2) {  // Tight right border (col >= block_width)
      for (int i = 0; i < ysize; ++i)
        for (int j = CDEF_HBORDER + block_width; j < CDEF_BSTRIDE; ++j)
          s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
    }
    if (boundary & 4) {  // Above (row < 0)
      for (int i = 0; i < CDEF_VBORDER; ++i)
        for (int j = 0; j < CDEF_BSTRIDE; ++j)
          s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
    }
    if (boundary & 8) {  // Tight bottom border (row >= block_height)
      for (int i = CDEF_VBORDER + block_height; i < ysize; ++i)
        for (int j = 0; j < CDEF_BSTRIDE; ++j)
          s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
    }
    if (pat == 2) {
      for (int i = 0; i < ysize; ++i)
        for (int j = CDEF_HBORDER + block_width + 2; j < CDEF_BSTRIDE; ++j)
          s[i * CDEF_BSTRIDE + j] = CDEF_VERY_LARGE;
    }

    const uint16_t *const in = s + CDEF_HBORDER + CDEF_VBORDER * CDEF_BSTRIDE;
    memset(d_buf, kCanary, sizeof(d_buf));
    memset(ref_buf, kCanary, sizeof(ref_buf));

    for (int damping : kDampings) {
      for (int dir = 0; dir < 8; ++dir) {
        for (int pri_strength : kPriStrengths) {
          for (int sec_strength : kSecStrengths) {
            const int strength_index =
                (sec_strength == 0) | ((pri_strength == 0) << 1);
            ref_cdef[strength_index](ref_d, kDstride, in, pri_strength,
                                     sec_strength, dir, damping, damping, 0,
                                     block_width, block_height);
            API_REGISTER_STATE_CHECK(cdef[strength_index](
                d, kDstride, in, pri_strength, sec_strength, dir, damping,
                damping, 0, block_width, block_height));
            if (memcmp(ref_buf, d_buf, sizeof(d_buf)) != 0) {
              for (size_t idx = 0; idx < sizeof(d_buf); ++idx) {
                ASSERT_EQ(ref_buf[idx], d_buf[idx])
                    << "bsize=" << bsize << " boundary=" << boundary
                    << " pat=" << pat << " dir=" << dir
                    << " pri=" << pri_strength << " sec=" << sec_strength
                    << " damping=" << damping
                    << " row=" << (static_cast<int>(idx) / kDstride - 1)
                    << " col=" << (idx % kDstride);
              }
            }
          }
        }
      }
    }
  }
}

TEST_P(CDEFBlockTest, TestSIMDNoMismatch) {
  test_cdef(bsize_, 1, cdef_, ref_cdef_, boundary_, depth_);
}

TEST_P(CDEFBlockTest, TestSIMDSubblockBorder) {
  test_cdef_8bit_subblock_border(bsize_, cdef_, ref_cdef_, boundary_, depth_);
}

TEST_P(CDEFBlockHighbdTest, TestSIMDHighbdNoMismatch) {
  test_cdef(bsize_, 1, cdef_, ref_cdef_, boundary_, depth_);
}

TEST_P(CDEFSpeedTest, DISABLED_TestSpeed) {
  test_cdef_speed(bsize_, 4, cdef_, ref_cdef_, boundary_, depth_);
}

TEST_P(CDEFSpeedHighbdTest, DISABLED_TestSpeed) {
  test_cdef_speed(bsize_, 4, cdef_, ref_cdef_, boundary_, depth_);
}

TEST_P(CDEFFindDirTest, TestSIMDNoMismatch) {
  test_finddir(finddir_, ref_finddir_);
}

TEST_P(CDEFFindDirSpeedTest, DISABLED_TestSpeed) {
  test_finddir_speed(finddir_, ref_finddir_);
}

TEST_P(CDEFFindDirDualTest, TestSIMDNoMismatch) {
  test_finddir_dual(finddir_, ref_finddir_);
}

TEST_P(CDEFFindDirDualTest, TestCdefBStride) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  std::unique_ptr<uint16_t[], decltype(&aom_free)> inbuf_guard(
      static_cast<uint16_t *>(
          aom_memalign(32, CDEF_INBUF_SIZE * sizeof(uint16_t))),
      &aom_free);
  ASSERT_NE(inbuf_guard, nullptr);
  uint16_t *const inbuf = inbuf_guard.get();
  struct BlockPair {
    int r1, c1, r2, c2;
  };
  static const BlockPair kPairs[] = {
    { CDEF_VBORDER, CDEF_HBORDER, CDEF_VBORDER, CDEF_HBORDER + 16 },
    { CDEF_VBORDER, CDEF_HBORDER + 1, CDEF_VBORDER + 16, CDEF_HBORDER + 25 },
    { CDEF_VBORDER + 8, CDEF_HBORDER + 56, CDEF_VBORDER + 24,
      CDEF_HBORDER + 8 },
  };
  for (int shift = 0; shift <= 4; shift += 2) {
    const int depth = 8 + shift;
    const uint16_t max_val = static_cast<uint16_t>((1 << depth) - 1);
    for (size_t pair = 0; pair < sizeof(kPairs) / sizeof(kPairs[0]); ++pair) {
      const BlockPair &bp = kPairs[pair];
      for (int pat = 0; pat < 10; ++pat) {
        for (size_t idx = 0; idx < static_cast<size_t>(CDEF_INBUF_SIZE);
             ++idx) {
          inbuf[idx] = CDEF_VERY_LARGE;
        }
        uint16_t *const img1 = inbuf + bp.r1 * CDEF_BSTRIDE + bp.c1;
        uint16_t *const img2 = inbuf + bp.r2 * CDEF_BSTRIDE + bp.c2;
        for (int r = 0; r < 8; ++r) {
          for (int c = 0; c < 8; ++c) {
            uint16_t v1 = 0;
            uint16_t v2 = 0;
            if (pat == 0) {
              v1 = 0;
              v2 = max_val;
            } else if (pat == 1) {
              v1 = max_val;
              v2 = 0;
            } else if (pat == 2) {
              v1 = ((r ^ c) & 1) ? max_val : 0;
              v2 = ((r ^ c) & 1) ? 0 : max_val;
            } else if (pat == 3) {
              const uint16_t lo = static_cast<uint16_t>((1 << shift) - 1);
              v1 = (c < 4) ? lo : static_cast<uint16_t>(max_val - lo);
              v2 = (r < 4) ? static_cast<uint16_t>(max_val - lo) : lo;
            } else if (pat == 4) {
              v1 = static_cast<uint16_t>(((r * 31 + c * 3) << shift) & max_val);
              v2 = static_cast<uint16_t>(((c * 29 + r * 5) << shift) & max_val);
            } else {
              v1 = static_cast<uint16_t>(rnd.Rand16() & max_val);
              v2 = static_cast<uint16_t>(rnd.Rand16() & max_val);
            }
            img1[r * CDEF_BSTRIDE + c] = v1;
            img2[r * CDEF_BSTRIDE + c] = v2;
          }
        }
        int32_t ref_var[2] = { -1, -1 };
        int32_t tst_var[2] = { -2, -2 };
        int ref_dir[2] = { -1, -1 };
        int tst_dir[2] = { -2, -2 };
        ref_finddir_(img1, img2, CDEF_BSTRIDE, &ref_var[0], &ref_var[1], shift,
                     &ref_dir[0], &ref_dir[1]);
        API_REGISTER_STATE_CHECK(finddir_(img1, img2, CDEF_BSTRIDE, &tst_var[0],
                                          &tst_var[1], shift, &tst_dir[0],
                                          &tst_dir[1]));
        for (int j = 0; j < 2; ++j) {
          ASSERT_EQ(ref_dir[j], tst_dir[j])
              << "shift=" << shift << " pair=" << pair << " pat=" << pat
              << " blk=" << j;
          ASSERT_EQ(ref_var[j], tst_var[j])
              << "shift=" << shift << " pair=" << pair << " pat=" << pat
              << " blk=" << j;
        }
      }
    }
  }
}

TEST_P(CDEFFindDirDualSpeedTest, DISABLED_TestSpeed) {
  test_finddir_dual_speed(finddir_, ref_finddir_);
}

TEST_P(CDEFCopyRect8to16Test, TestSIMDNoMismatch) {
  test_copy_rect_8_to_16(test_func_, ref_func_);
}

#if CONFIG_AV1_HIGHBITDEPTH
TEST_P(CDEFCopyRect16to16Test, TestSIMDNoMismatch) {
  test_copy_rect_16_to_16(test_func_, ref_func_);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

using std::make_tuple;

#if ((AOM_ARCH_X86 && HAVE_SSSE3) || HAVE_SSE4_1 || HAVE_AVX2 || HAVE_NEON || \
     HAVE_RVV)
static const CdefFilterBlockFunctions kCdefFilterFuncC[] = {
  { &cdef_filter_8_0_c, &cdef_filter_8_1_c, &cdef_filter_8_2_c,
    &cdef_filter_8_3_c }
};

static const CdefFilterBlockFunctions kCdefFilterHighbdFuncC[] = {
  { &cdef_filter_16_0_c, &cdef_filter_16_0_c, &cdef_filter_16_0_c,
    &cdef_filter_16_0_c }
};
#endif

#if AOM_ARCH_X86 && HAVE_SSSE3
static const CdefFilterBlockFunctions kCdefFilterFuncSsse3[] = {
  { &cdef_filter_8_0_ssse3, &cdef_filter_8_1_ssse3, &cdef_filter_8_2_ssse3,
    &cdef_filter_8_3_ssse3 }
};

static const CdefFilterBlockFunctions kCdefFilterHighbdFuncSsse3[] = {
  { &cdef_filter_16_0_ssse3, &cdef_filter_16_1_ssse3, &cdef_filter_16_2_ssse3,
    &cdef_filter_16_3_ssse3 }
};

INSTANTIATE_TEST_SUITE_P(
    SSSE3, CDEFBlockTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncSsse3),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    SSSE3, CDEFBlockHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncSsse3),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Range(10, 13, 2)));
INSTANTIATE_TEST_SUITE_P(SSSE3, CDEFFindDirTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_ssse3,
                                                      &cdef_find_dir_c)));
INSTANTIATE_TEST_SUITE_P(SSSE3, CDEFFindDirDualTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_dual_ssse3,
                                                      &cdef_find_dir_dual_c)));

INSTANTIATE_TEST_SUITE_P(
    SSSE3, CDEFCopyRect8to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_8bit_to_16bit_c,
                                 &cdef_copy_rect8_8bit_to_16bit_ssse3)));

#if CONFIG_AV1_HIGHBITDEPTH
INSTANTIATE_TEST_SUITE_P(
    SSSE3, CDEFCopyRect16to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_16bit_to_16bit_c,
                                 &cdef_copy_rect8_16bit_to_16bit_ssse3)));
#endif  // CONFIG_AV1_HIGHBITDEPTH
#endif

#if HAVE_SSE4_1
static const CdefFilterBlockFunctions kCdefFilterFuncSse4_1[] = {
  { &cdef_filter_8_0_sse4_1, &cdef_filter_8_1_sse4_1, &cdef_filter_8_2_sse4_1,
    &cdef_filter_8_3_sse4_1 }
};

static const CdefFilterBlockFunctions kCdefFilterHighbdFuncSse4_1[] = {
  { &cdef_filter_16_0_sse4_1, &cdef_filter_16_1_sse4_1,
    &cdef_filter_16_2_sse4_1, &cdef_filter_16_3_sse4_1 }
};

INSTANTIATE_TEST_SUITE_P(
    SSE4_1, CDEFBlockTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncSse4_1),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, CDEFBlockHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncSse4_1),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Range(10, 13, 2)));
INSTANTIATE_TEST_SUITE_P(SSE4_1, CDEFFindDirTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_sse4_1,
                                                      &cdef_find_dir_c)));
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, CDEFFindDirDualTest,
    ::testing::Values(make_tuple(&cdef_find_dir_dual_sse4_1,
                                 &cdef_find_dir_dual_c)));

INSTANTIATE_TEST_SUITE_P(
    SSE4_1, CDEFCopyRect8to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_8bit_to_16bit_c,
                                 &cdef_copy_rect8_8bit_to_16bit_sse4_1)));

#if CONFIG_AV1_HIGHBITDEPTH
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, CDEFCopyRect16to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_16bit_to_16bit_c,
                                 &cdef_copy_rect8_16bit_to_16bit_sse4_1)));
#endif  // CONFIG_AV1_HIGHBITDEPTH
#endif

#if HAVE_AVX2
static const CdefFilterBlockFunctions kCdefFilterFuncAvx2[] = {
  { &cdef_filter_8_0_avx2, &cdef_filter_8_1_avx2, &cdef_filter_8_2_avx2,
    &cdef_filter_8_3_avx2 }
};

static const CdefFilterBlockFunctions kCdefFilterHighbdFuncAvx2[] = {
  { &cdef_filter_16_0_avx2, &cdef_filter_16_1_avx2, &cdef_filter_16_2_avx2,
    &cdef_filter_16_3_avx2 }
};

INSTANTIATE_TEST_SUITE_P(
    AVX2, CDEFBlockTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncAvx2),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    AVX2, CDEFBlockHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncAvx2),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Range(10, 13, 2)));
INSTANTIATE_TEST_SUITE_P(AVX2, CDEFFindDirTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_avx2,
                                                      &cdef_find_dir_c)));
INSTANTIATE_TEST_SUITE_P(AVX2, CDEFFindDirDualTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_dual_avx2,
                                                      &cdef_find_dir_dual_c)));

INSTANTIATE_TEST_SUITE_P(
    AVX2, CDEFCopyRect8to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_8bit_to_16bit_c,
                                 &cdef_copy_rect8_8bit_to_16bit_avx2)));

TEST(AVX2, CDEFCopyRect8to16WidthsAndAlignments) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  static const int kWidths[] = { 1,  2,  3,  4,  5,  6,  7,  8,   12,  15,
                                 16, 31, 32, 63, 64, 79, 95, 127, 128, 135 };
  static const int kHeights[] = { 2, 4, 6, 8 };
  constexpr int kSrcStride = 157;
  constexpr int kDstStride = 163;
  constexpr int kMaxRows = 12;
  constexpr uint16_t kCanary = 0x5aa5;
  std::vector<uint8_t> src_buf(static_cast<size_t>(kSrcStride) * kMaxRows + 32);
  std::vector<uint16_t> ref_buf(static_cast<size_t>(kDstStride) * kMaxRows +
                                32);
  std::vector<uint16_t> tst_buf(static_cast<size_t>(kDstStride) * kMaxRows +
                                32);

  for (int src_off : { 0, 1, 3, 7 }) {
    for (int dst_off : { 0, 1, 3 }) {
      for (int height : kHeights) {
        for (int width : kWidths) {
          for (size_t idx = 0; idx < src_buf.size(); ++idx) {
            src_buf[idx] = rnd.Rand8();
          }
          std::fill(ref_buf.begin(), ref_buf.end(), kCanary);
          std::fill(tst_buf.begin(), tst_buf.end(), kCanary);
          const uint8_t *const src_ptr = src_buf.data() + src_off;
          uint16_t *const ref_ptr = ref_buf.data() + dst_off;
          uint16_t *const tst_ptr = tst_buf.data() + dst_off;
          cdef_copy_rect8_8bit_to_16bit_c(ref_ptr, kDstStride, src_ptr,
                                          kSrcStride, width, height);
          API_REGISTER_STATE_CHECK(cdef_copy_rect8_8bit_to_16bit_avx2(
              tst_ptr, kDstStride, src_ptr, kSrcStride, width, height));
          for (size_t idx = 0; idx < ref_buf.size(); ++idx) {
            const bool in_dst = idx >= static_cast<size_t>(dst_off);
            const size_t rel = in_dst ? idx - static_cast<size_t>(dst_off) : 0;
            const size_t r = rel / static_cast<size_t>(kDstStride);
            const size_t c = rel % static_cast<size_t>(kDstStride);
            const bool in_rect = in_dst && r < static_cast<size_t>(height) &&
                                 c < static_cast<size_t>(width);
            ASSERT_EQ(ref_buf[idx], tst_buf[idx])
                << (in_rect ? "mismatch"
                            : (!in_dst ? "pre-dst canary overwrite"
                                       : "canary overwrite"))
                << " idx=" << idx << " r=" << r << " c=" << c
                << " width=" << width << " height=" << height
                << " src_off=" << src_off << " dst_off=" << dst_off;
          }
        }
      }
    }
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
INSTANTIATE_TEST_SUITE_P(
    AVX2, CDEFCopyRect16to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_16bit_to_16bit_c,
                                 &cdef_copy_rect8_16bit_to_16bit_avx2)));
#endif  // CONFIG_AV1_HIGHBITDEPTH
#endif

#if HAVE_NEON
static const CdefFilterBlockFunctions kCdefFilterFuncNeon[] = {
  { &cdef_filter_8_0_neon, &cdef_filter_8_1_neon, &cdef_filter_8_2_neon,
    &cdef_filter_8_3_neon }
};

static const CdefFilterBlockFunctions kCdefFilterHighbdFuncNeon[] = {
  { &cdef_filter_16_0_neon, &cdef_filter_16_1_neon, &cdef_filter_16_2_neon,
    &cdef_filter_16_3_neon }
};

INSTANTIATE_TEST_SUITE_P(
    NEON, CDEFBlockTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncNeon),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    NEON, CDEFBlockHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncNeon),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Range(10, 13, 2)));
INSTANTIATE_TEST_SUITE_P(NEON, CDEFFindDirTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_neon,
                                                      &cdef_find_dir_c)));
INSTANTIATE_TEST_SUITE_P(NEON, CDEFFindDirDualTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_dual_neon,
                                                      &cdef_find_dir_dual_c)));

INSTANTIATE_TEST_SUITE_P(
    NEON, CDEFCopyRect8to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_8bit_to_16bit_c,
                                 &cdef_copy_rect8_8bit_to_16bit_neon)));

#if CONFIG_AV1_HIGHBITDEPTH
INSTANTIATE_TEST_SUITE_P(
    NEON, CDEFCopyRect16to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_16bit_to_16bit_c,
                                 &cdef_copy_rect8_16bit_to_16bit_neon)));
#endif  // CONFIG_AV1_HIGHBITDEPTH
#endif

#if HAVE_RVV
static const CdefFilterBlockFunctions kCdefFilterFuncRvv[] = {
  { &cdef_filter_8_0_rvv, &cdef_filter_8_1_rvv, &cdef_filter_8_2_rvv,
    &cdef_filter_8_3_rvv }
};

static const CdefFilterBlockFunctions kCdefFilterHighbdFuncRvv[] = {
  { &cdef_filter_16_0_rvv, &cdef_filter_16_1_rvv, &cdef_filter_16_2_rvv,
    &cdef_filter_16_3_rvv }
};

INSTANTIATE_TEST_SUITE_P(
    RVV, CDEFBlockTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncRvv),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    RVV, CDEFBlockHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncRvv),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Range(10, 13, 2)));
INSTANTIATE_TEST_SUITE_P(RVV, CDEFFindDirTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_rvv,
                                                      &cdef_find_dir_c)));

INSTANTIATE_TEST_SUITE_P(
    RVV, CDEFCopyRect8to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_8bit_to_16bit_c,
                                 &cdef_copy_rect8_8bit_to_16bit_rvv)));

INSTANTIATE_TEST_SUITE_P(
    RVV, CDEFCopyRect16to16Test,
    ::testing::Values(make_tuple(&cdef_copy_rect8_16bit_to_16bit_c,
                                 &cdef_copy_rect8_16bit_to_16bit_rvv)));
#endif

// Test speed for all supported architectures
#if AOM_ARCH_X86 && HAVE_SSSE3
INSTANTIATE_TEST_SUITE_P(
    SSSE3, CDEFSpeedTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncSsse3),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    SSSE3, CDEFSpeedHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncSsse3),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(10)));
INSTANTIATE_TEST_SUITE_P(SSSE3, CDEFFindDirSpeedTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_ssse3,
                                                      &cdef_find_dir_c)));
INSTANTIATE_TEST_SUITE_P(SSSE3, CDEFFindDirDualSpeedTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_dual_ssse3,
                                                      &cdef_find_dir_dual_c)));
#endif

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, CDEFSpeedTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncSse4_1),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, CDEFSpeedHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncSse4_1),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(10)));
INSTANTIATE_TEST_SUITE_P(SSE4_1, CDEFFindDirSpeedTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_sse4_1,
                                                      &cdef_find_dir_c)));
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, CDEFFindDirDualSpeedTest,
    ::testing::Values(make_tuple(&cdef_find_dir_dual_sse4_1,
                                 &cdef_find_dir_dual_c)));
#endif

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(
    AVX2, CDEFSpeedTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncAvx2),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    AVX2, CDEFSpeedHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncAvx2),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(10)));
INSTANTIATE_TEST_SUITE_P(AVX2, CDEFFindDirSpeedTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_avx2,
                                                      &cdef_find_dir_c)));
INSTANTIATE_TEST_SUITE_P(AVX2, CDEFFindDirDualSpeedTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_dual_avx2,
                                                      &cdef_find_dir_dual_c)));
#endif

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, CDEFSpeedTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncNeon),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    NEON, CDEFSpeedHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncNeon),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(10)));
INSTANTIATE_TEST_SUITE_P(NEON, CDEFFindDirSpeedTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_neon,
                                                      &cdef_find_dir_c)));
INSTANTIATE_TEST_SUITE_P(NEON, CDEFFindDirDualSpeedTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_dual_neon,
                                                      &cdef_find_dir_dual_c)));
#endif

#if HAVE_RVV
INSTANTIATE_TEST_SUITE_P(
    RVV, CDEFSpeedTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterFuncRvv),
                       ::testing::ValuesIn(kCdefFilterFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(8)));
INSTANTIATE_TEST_SUITE_P(
    RVV, CDEFSpeedHighbdTest,
    ::testing::Combine(::testing::ValuesIn(kCdefFilterHighbdFuncRvv),
                       ::testing::ValuesIn(kCdefFilterHighbdFuncC),
                       ::testing::Values(BLOCK_4X4, BLOCK_4X8, BLOCK_8X4,
                                         BLOCK_8X8),
                       ::testing::Range(0, 16), ::testing::Values(10)));
INSTANTIATE_TEST_SUITE_P(RVV, CDEFFindDirSpeedTest,
                         ::testing::Values(make_tuple(&cdef_find_dir_rvv,
                                                      &cdef_find_dir_c)));
#endif

#if CONFIG_AV1_ENCODER
using cdef_mse_lvl4_fn_t = void (*)(
    const uint16_t *in, const uint8_t *ref_buffer, int ref_stride, int row,
    int col, const cdef_list *dlist, int cdef_count,
    int dir[CDEF_NBLOCKS][CDEF_NBLOCKS], int var[CDEF_NBLOCKS][CDEF_NBLOCKS],
    int damping, int pli, int xdec, uint64_t mse[4]);

void FillCdefLvl4Input(uint16_t *inbuf, int pattern, int grid, int xdec,
                       unsigned int seed) {
  ACMRandom rnd(seed);
  for (int i = 0; i < CDEF_INBUF_SIZE; ++i) {
    if (pattern == 0) {
      inbuf[i] = rnd.Rand8();
    } else if (pattern == 1) {
      // Uniform value exercises t == 0, (d & 3) == 0 path.
      inbuf[i] = 128;
    } else if (pattern == 2) {
      // High-contrast striped pattern exercises directional edges.
      const int r = i / CDEF_BSTRIDE;
      const int c = i % CDEF_BSTRIDE;
      inbuf[i] = (((r + c) & 3) < 2) ? 16 : 240;
    } else {
      // Low-amplitude (+-1..2) step pattern forcing var == 0 (t == 0) with
      // non-axis direction ((d & 3) != 0).
      const int r = i / CDEF_BSTRIDE - CDEF_VBORDER;
      const int c = i % CDEF_BSTRIDE - CDEF_HBORDER;
      const int br = r & 7;
      const int bc = c & 7;
      const int blk_parity = ((r >> 3) ^ (c >> 3)) & 1;
      int delta = 0;
      if (blk_parity == 0) {
        if (br == 3 && (bc == 2 || bc == 3))
          delta = 2;
        else if (br == 3 && (bc == 5 || bc == 6))
          delta = -2;
      } else {
        if (br == 3 && (bc == 2 || bc == 3))
          delta = 1;
        else if (br == 5 && (bc == 4 || bc == 5))
          delta = -1;
      }
      inbuf[i] = static_cast<uint16_t>(128 + delta);
    }
  }
  // Add CDEF_VERY_LARGE borders on all 4 sides around the active grid on
  // patterns 0, 2, and 3 to test boundary clipping across even t, large t, and
  // t == 0 with (d & 3) != 0 for both 8x8 and 4x4 chroma blocks.
  if (pattern == 0 || pattern == 2 || pattern == 3) {
    const int active = grid * (8 >> xdec);
    for (int r = 0; r < CDEF_VBORDER; ++r) {
      for (int c = 0; c < CDEF_BSTRIDE; ++c) {
        inbuf[r * CDEF_BSTRIDE + c] = CDEF_VERY_LARGE;
        inbuf[(CDEF_VBORDER + active + r) * CDEF_BSTRIDE + c] = CDEF_VERY_LARGE;
      }
    }
    for (int r = 0; r < active + 2 * CDEF_VBORDER; ++r) {
      for (int c = 0; c < CDEF_HBORDER; ++c) {
        inbuf[r * CDEF_BSTRIDE + c] = CDEF_VERY_LARGE;
        inbuf[r * CDEF_BSTRIDE + CDEF_HBORDER + active + c] = CDEF_VERY_LARGE;
      }
    }
  }
}

void BuildCdefTestList(int grid, int cdef_count, cdef_list *dlist) {
  const int max_blks = grid * grid;
  int idx = 0;
  for (int by = 0; by < grid && idx < cdef_count; ++by) {
    for (int bx = 0; bx < grid && idx < cdef_count; ++bx) {
      if (cdef_count == max_blks || ((by * 7 + bx * 3) % 2 == 0) ||
          idx + (max_blks - (by * grid + bx)) <= cdef_count) {
        dlist[idx].by = static_cast<uint8_t>(by);
        dlist[idx].bx = static_cast<uint8_t>(bx);
        ++idx;
      }
    }
  }
}

void ComputeFilterFbOracle(const uint16_t *in, const uint8_t *ref_buf,
                           int ref_stride, int row, int col, cdef_list *dlist,
                           int cdef_count, int dir[CDEF_NBLOCKS][CDEF_NBLOCKS],
                           int var[CDEF_NBLOCKS][CDEF_NBLOCKS], int damping,
                           int pli, int xdec, uint64_t mse[4]) {
  constexpr int kTmpStride = 1 << MAX_SB_SIZE_LOG2;
  DECLARE_ALIGNED(32, uint8_t, tmp_dst8[(kTmpStride + 1) * kTmpStride]);
  const int shift = 3 - xdec;
  const int blk_size = 1 << shift;
  static constexpr int kLevels[4] = { 0, 0, 11, 11 };
  static constexpr int kSecs[4] = { 0, 2, 0, 2 };
  uint64_t s[4] = { 0, 0, 0, 0 };
  for (int gi = 0; gi < 4; ++gi) {
    av1_cdef_filter_fb(tmp_dst8, nullptr, kTmpStride, in, xdec, xdec, dir,
                       nullptr, var, pli, dlist, cdef_count, kLevels[gi],
                       kSecs[gi], damping, 0);
    for (int bi = 0; bi < cdef_count; ++bi) {
      const int by = dlist[bi].by;
      const int bx = dlist[bi].bx;
      const int y = by << shift;
      const int x = bx << shift;
      const uint8_t *const ref_blk =
          &ref_buf[static_cast<ptrdiff_t>(row + y) * ref_stride + (col + x)];
      const uint8_t *const tmp_blk = &tmp_dst8[y * kTmpStride + x];
      // aom_sse SIMD kernels left-shift signed stride; use aom_sse_c for < 0.
      s[gi] += (ref_stride >= 0) ? aom_sse(ref_blk, ref_stride, tmp_blk,
                                           kTmpStride, blk_size, blk_size)
                                 : aom_sse_c(ref_blk, ref_stride, tmp_blk,
                                             kTmpStride, blk_size, blk_size);
    }
  }
  for (int gi = 0; gi < 4; ++gi) {
    if (pli < 2) {
      mse[gi] = s[gi];
    } else {
      mse[gi] += s[gi];
    }
  }
}

class CDEFMseCalcBlockLvl4OracleTest
    : public ::testing::TestWithParam<cdef_mse_lvl4_fn_t> {
 public:
  ~CDEFMseCalcBlockLvl4OracleTest() override = default;
  void SetUp() override { fn_ = GetParam(); }

 protected:
  cdef_mse_lvl4_fn_t fn_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFMseCalcBlockLvl4OracleTest);

TEST_P(CDEFMseCalcBlockLvl4OracleTest, MatchesFilterFbOracle) {
  constexpr uint64_t kGuardBefore = 0xDEADBEEFCAFEBABEULL;
  constexpr uint64_t kGuardAfter = 0x0123456789ABCDEFULL;
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  DECLARE_ALIGNED(32, uint16_t, inbuf[CDEF_INBUF_SIZE]);
  uint16_t *const in = inbuf + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;
  constexpr int kAbsRefStride = 149;
  constexpr int kRefRows = 144;
  std::vector<uint8_t> ref_buf(kAbsRefStride * kRefRows);

  const int counts[] = { 0, 1, 2, 3, 7, 16, 64, 256 };
  for (int pattern = 0; pattern < 4; ++pattern) {
    for (size_t i = 0; i < ref_buf.size(); ++i) {
      ref_buf[i] = rnd.Rand8();
    }
    for (int cdef_count : counts) {
      const int grid = (cdef_count > 64) ? CDEF_NBLOCKS : 8;
      cdef_list dlist[CDEF_NBLOCKS * CDEF_NBLOCKS];
      BuildCdefTestList(grid, cdef_count, dlist);
      const unsigned int in_seed =
          ACMRandom::DeterministicSeed() +
          static_cast<unsigned int>(pattern * 1024 + cdef_count);

      for (int damping = 0; damping <= 6; ++damping) {
        for (const int ref_stride : { kAbsRefStride, -kAbsRefStride }) {
          const uint8_t *const ref_base =
              (ref_stride >= 0)
                  ? ref_buf.data()
                  : ref_buf.data() +
                        static_cast<ptrdiff_t>(kRefRows - 1) * kAbsRefStride;
          const int row = 3;
          const int col = 5;
          int oracle_dir[CDEF_NBLOCKS][CDEF_NBLOCKS];
          int oracle_var[CDEF_NBLOCKS][CDEF_NBLOCKS];
          int tst_dir[CDEF_NBLOCKS][CDEF_NBLOCKS];
          int tst_var[CDEF_NBLOCKS][CDEF_NBLOCKS];
          for (int r = 0; r < CDEF_NBLOCKS; ++r) {
            for (int c = 0; c < CDEF_NBLOCKS; ++c) {
              const int dir_sentinel = 100 + r * CDEF_NBLOCKS + c;
              const int var_sentinel = 10000 + r * CDEF_NBLOCKS + c;
              oracle_dir[r][c] = dir_sentinel;
              tst_dir[r][c] = dir_sentinel;
              oracle_var[r][c] = var_sentinel;
              tst_var[r][c] = var_sentinel;
            }
          }

          FillCdefLvl4Input(inbuf, pattern, grid, 0, in_seed);
          uint64_t oracle_mse[4] = { 11, 22, 33, 44 };
          uint64_t tst_mse_buf[6] = {
            kGuardBefore, 11, 22, 33, 44, kGuardAfter
          };
          uint64_t *const tst_mse = tst_mse_buf + 1;
          ComputeFilterFbOracle(in, ref_base, ref_stride, row, col, dlist,
                                cdef_count, oracle_dir, oracle_var, damping, 0,
                                0, oracle_mse);
          API_REGISTER_STATE_CHECK(fn_(in, ref_base, ref_stride, row, col,
                                       dlist, cdef_count, tst_dir, tst_var,
                                       damping, 0, 0, tst_mse));
          ASSERT_EQ(tst_mse_buf[0], kGuardBefore);
          ASSERT_EQ(tst_mse_buf[5], kGuardAfter);
          for (int g = 0; g < 4; ++g) {
            ASSERT_EQ(oracle_mse[g], tst_mse[g])
                << "oracle luma mismatch g=" << g << " pattern=" << pattern
                << " count=" << cdef_count << " damping=" << damping
                << " ref_stride=" << ref_stride;
          }
          for (int r = 0; r < CDEF_NBLOCKS; ++r) {
            for (int c = 0; c < CDEF_NBLOCKS; ++c) {
              ASSERT_EQ(oracle_dir[r][c], tst_dir[r][c]);
              ASSERT_EQ(oracle_var[r][c], tst_var[r][c]);
            }
          }
          for (int bi = 0; bi < cdef_count; ++bi) {
            const int by = dlist[bi].by;
            const int bx = dlist[bi].bx;
            if (pattern == 3) {
              ASSERT_EQ(tst_var[by][bx], 0);
              ASSERT_NE(tst_dir[by][bx] & 3, 0);
            }
          }

          for (int xdec = 0; xdec <= 1; ++xdec) {
            FillCdefLvl4Input(inbuf, pattern, grid, xdec, in_seed);
            for (int pli = 1; pli <= 2; ++pli) {
              uint64_t o_mse[4] = { 101, 202, 303, 404 };
              uint64_t t_mse_buf[6] = { kGuardBefore, 101, 202,
                                        303,          404, kGuardAfter };
              uint64_t *const t_mse = t_mse_buf + 1;
              ComputeFilterFbOracle(in, ref_base, ref_stride, row, col, dlist,
                                    cdef_count, oracle_dir, oracle_var, damping,
                                    pli, xdec, o_mse);
              API_REGISTER_STATE_CHECK(fn_(in, ref_base, ref_stride, row, col,
                                           dlist, cdef_count, tst_dir, tst_var,
                                           damping, pli, xdec, t_mse));
              ASSERT_EQ(t_mse_buf[0], kGuardBefore);
              ASSERT_EQ(t_mse_buf[5], kGuardAfter);
              for (int g = 0; g < 4; ++g) {
                ASSERT_EQ(o_mse[g], t_mse[g])
                    << "oracle chroma mismatch pli=" << pli << " xdec=" << xdec
                    << " g=" << g << " pattern=" << pattern
                    << " count=" << cdef_count << " damping=" << damping
                    << " ref_stride=" << ref_stride;
              }
              for (int r = 0; r < CDEF_NBLOCKS; ++r) {
                for (int c = 0; c < CDEF_NBLOCKS; ++c) {
                  ASSERT_EQ(oracle_dir[r][c], tst_dir[r][c]);
                  ASSERT_EQ(oracle_var[r][c], tst_var[r][c]);
                }
              }
            }
          }
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(C, CDEFMseCalcBlockLvl4OracleTest,
                         ::testing::Values(&av1_cdef_mse_calc_block_lvl4_c));
#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(AVX2, CDEFMseCalcBlockLvl4OracleTest,
                         ::testing::Values(&av1_cdef_mse_calc_block_lvl4_avx2));
#endif  // HAVE_AVX2

using cdef_mse_lvl4_param_t =
    std::tuple<cdef_mse_lvl4_fn_t, cdef_mse_lvl4_fn_t>;

class CDEFMseCalcBlockLvl4Test
    : public ::testing::TestWithParam<cdef_mse_lvl4_param_t> {
 public:
  ~CDEFMseCalcBlockLvl4Test() override = default;
  void SetUp() override {
    fn_ = GET_PARAM(0);
    ref_fn_ = GET_PARAM(1);
  }

 protected:
  cdef_mse_lvl4_fn_t fn_;
  cdef_mse_lvl4_fn_t ref_fn_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CDEFMseCalcBlockLvl4Test);

TEST_P(CDEFMseCalcBlockLvl4Test, MatchC) {
  constexpr uint64_t kGuardBefore = 0xDEADBEEFCAFEBABEULL;
  constexpr uint64_t kGuardAfter = 0x0123456789ABCDEFULL;
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  DECLARE_ALIGNED(32, uint16_t, inbuf[CDEF_INBUF_SIZE]);
  uint16_t *const in = inbuf + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;
  // Use an unaligned stride (both positive and negative) and non-zero row/col
  // to exercise unaligned loads across up to 128x128 (CDEF_NBLOCKS=16,
  // cdef_count=256) blocks.
  constexpr int kAbsRefStride = 149;
  constexpr int kRefRows = 144;
  std::vector<uint8_t> ref_buf(kAbsRefStride * kRefRows);

  const int counts[] = { 0, 1, 2, 3, 7, 16, 64, 256 };
  for (int pattern = 0; pattern < 4; ++pattern) {
    for (size_t i = 0; i < ref_buf.size(); ++i) {
      ref_buf[i] = rnd.Rand8();
    }

    for (int cdef_count : counts) {
      const int grid = (cdef_count > 64) ? CDEF_NBLOCKS : 8;
      cdef_list dlist[CDEF_NBLOCKS * CDEF_NBLOCKS];
      BuildCdefTestList(grid, cdef_count, dlist);
      const unsigned int in_seed =
          ACMRandom::DeterministicSeed() +
          static_cast<unsigned int>(pattern * 1024 + cdef_count);

      for (int damping = 0; damping <= 6; ++damping) {
        for (const int ref_stride : { kAbsRefStride, -kAbsRefStride }) {
          const uint8_t *const ref_base =
              (ref_stride >= 0)
                  ? ref_buf.data()
                  : ref_buf.data() +
                        static_cast<ptrdiff_t>(kRefRows - 1) * kAbsRefStride;
          const int row = 3;
          const int col = 5;
          int ref_dir[CDEF_NBLOCKS][CDEF_NBLOCKS];
          int ref_var[CDEF_NBLOCKS][CDEF_NBLOCKS];
          int tst_dir[CDEF_NBLOCKS][CDEF_NBLOCKS];
          int tst_var[CDEF_NBLOCKS][CDEF_NBLOCKS];
          for (int r = 0; r < CDEF_NBLOCKS; ++r) {
            for (int c = 0; c < CDEF_NBLOCKS; ++c) {
              const int dir_sentinel = 100 + r * CDEF_NBLOCKS + c;
              const int var_sentinel = 10000 + r * CDEF_NBLOCKS + c;
              ref_dir[r][c] = dir_sentinel;
              tst_dir[r][c] = dir_sentinel;
              ref_var[r][c] = var_sentinel;
              tst_var[r][c] = var_sentinel;
            }
          }

          FillCdefLvl4Input(inbuf, pattern, grid, 0, in_seed);
          // Test luma (pli = 0, xdec = 0).
          uint64_t ref_mse_buf[6] = {
            kGuardBefore, 11, 22, 33, 44, kGuardAfter
          };
          uint64_t tst_mse_buf[6] = {
            kGuardBefore, 11, 22, 33, 44, kGuardAfter
          };
          uint64_t *const ref_mse = ref_mse_buf + 1;
          uint64_t *const tst_mse = tst_mse_buf + 1;
          ref_fn_(in, ref_base, ref_stride, row, col, dlist, cdef_count,
                  ref_dir, ref_var, damping, 0, 0, ref_mse);
          API_REGISTER_STATE_CHECK(fn_(in, ref_base, ref_stride, row, col,
                                       dlist, cdef_count, tst_dir, tst_var,
                                       damping, 0, 0, tst_mse));
          ASSERT_EQ(ref_mse_buf[0], kGuardBefore);
          ASSERT_EQ(ref_mse_buf[5], kGuardAfter);
          ASSERT_EQ(tst_mse_buf[0], kGuardBefore);
          ASSERT_EQ(tst_mse_buf[5], kGuardAfter);
          for (int g = 0; g < 4; ++g) {
            ASSERT_EQ(ref_mse[g], tst_mse[g])
                << "luma mismatch g=" << g << " pattern=" << pattern
                << " count=" << cdef_count << " damping=" << damping
                << " ref_stride=" << ref_stride;
          }
          for (int r = 0; r < CDEF_NBLOCKS; ++r) {
            for (int c = 0; c < CDEF_NBLOCKS; ++c) {
              ASSERT_EQ(ref_dir[r][c], tst_dir[r][c]);
              ASSERT_EQ(ref_var[r][c], tst_var[r][c]);
            }
          }

          // Test chroma U (pli = 1, overwrite) and V (pli = 2, accumulate) for
          // both 4:2:0 (xdec = 1) and 4:4:4 (xdec = 0).
          for (int xdec = 0; xdec <= 1; ++xdec) {
            FillCdefLvl4Input(inbuf, pattern, grid, xdec, in_seed);
            for (int pli = 1; pli <= 2; ++pli) {
              uint64_t r_mse_buf[6] = { kGuardBefore, 101, 202,
                                        303,          404, kGuardAfter };
              uint64_t t_mse_buf[6] = { kGuardBefore, 101, 202,
                                        303,          404, kGuardAfter };
              uint64_t *const r_mse = r_mse_buf + 1;
              uint64_t *const t_mse = t_mse_buf + 1;
              ref_fn_(in, ref_base, ref_stride, row, col, dlist, cdef_count,
                      ref_dir, ref_var, damping, pli, xdec, r_mse);
              API_REGISTER_STATE_CHECK(fn_(in, ref_base, ref_stride, row, col,
                                           dlist, cdef_count, tst_dir, tst_var,
                                           damping, pli, xdec, t_mse));
              ASSERT_EQ(r_mse_buf[0], kGuardBefore);
              ASSERT_EQ(r_mse_buf[5], kGuardAfter);
              ASSERT_EQ(t_mse_buf[0], kGuardBefore);
              ASSERT_EQ(t_mse_buf[5], kGuardAfter);
              for (int g = 0; g < 4; ++g) {
                ASSERT_EQ(r_mse[g], t_mse[g])
                    << "chroma mismatch pli=" << pli << " xdec=" << xdec
                    << " g=" << g << " pattern=" << pattern
                    << " count=" << cdef_count << " damping=" << damping
                    << " ref_stride=" << ref_stride;
              }
              for (int r = 0; r < CDEF_NBLOCKS; ++r) {
                for (int c = 0; c < CDEF_NBLOCKS; ++c) {
                  ASSERT_EQ(ref_dir[r][c], tst_dir[r][c]);
                  ASSERT_EQ(ref_var[r][c], tst_var[r][c]);
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST_P(CDEFMseCalcBlockLvl4Test, DISABLED_Speed) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kNumTiles = 8;
  constexpr int kWarmupIters = 64;
  constexpr int kScheduleSize = 4096;
  const int ref_stride = 144;
  std::vector<uint8_t> ref_buf(ref_stride * 144);
  for (auto &px : ref_buf) px = rnd.Rand8();

  // Build mixed tiles combining flat (t == 0), low-amplitude non-axis,
  // high-contrast directional, and textured random blocks across 128x128.
  struct alignas(32) AlignedInBuf {
    uint16_t data[CDEF_INBUF_SIZE];
  };
  std::vector<AlignedInBuf> in_pool(kNumTiles);
  struct TileDirVar {
    int dir[CDEF_NBLOCKS][CDEF_NBLOCKS];
    int var[CDEF_NBLOCKS][CDEF_NBLOCKS];
  };
  std::vector<TileDirVar> dv_pool(kNumTiles);
  cdef_list dlist_64[64];
  cdef_list dlist_256[CDEF_NBLOCKS * CDEF_NBLOCKS];
  BuildCdefTestList(8, 64, dlist_64);
  BuildCdefTestList(CDEF_NBLOCKS, 256, dlist_256);

  uint64_t tmp_mse[4] = { 0 };
  for (int t = 0; t < kNumTiles; ++t) {
    uint16_t *const tile = in_pool[t].data;
    FillCdefLvl4Input(
        tile, t & 3, CDEF_NBLOCKS, 0,
        ACMRandom::DeterministicSeed() + static_cast<unsigned>(t));
    // Assign a PRNG-shuffled per-block archetype table across the 256 8x8
    // blocks so every tile mixes all 4 patterns without period-4 regularity.
    int archetypes[CDEF_NBLOCKS * CDEF_NBLOCKS];
    for (int i = 0; i < CDEF_NBLOCKS * CDEF_NBLOCKS; ++i) {
      archetypes[i] = i & 3;
    }
    for (int i = CDEF_NBLOCKS * CDEF_NBLOCKS - 1; i > 0; --i) {
      const int j = static_cast<int>((static_cast<uint32_t>(rnd.Rand16()) *
                                      static_cast<uint32_t>(i + 1)) >>
                                     16);
      std::swap(archetypes[i], archetypes[j]);
    }
    for (int by = 0; by < CDEF_NBLOCKS; ++by) {
      for (int bx = 0; bx < CDEF_NBLOCKS; ++bx) {
        const int arch = archetypes[by * CDEF_NBLOCKS + bx];
        for (int br = 0; br < 8; ++br) {
          for (int bc = 0; bc < 8; ++bc) {
            const int r = CDEF_VBORDER + by * 8 + br;
            const int c = CDEF_HBORDER + bx * 8 + bc;
            if (arch == 0) {
              tile[r * CDEF_BSTRIDE + c] = rnd.Rand8();
            } else if (arch == 1) {
              tile[r * CDEF_BSTRIDE + c] = 128;
            } else if (arch == 2) {
              tile[r * CDEF_BSTRIDE + c] = (((r + c) & 3) < 2) ? 16 : 240;
            } else {
              const int parity = (by ^ bx) & 1;
              int delta = 0;
              if (parity == 0) {
                if (br == 3 && (bc == 2 || bc == 3))
                  delta = 2;
                else if (br == 3 && (bc == 5 || bc == 6))
                  delta = -2;
              } else {
                if (br == 3 && (bc == 2 || bc == 3))
                  delta = 1;
                else if (br == 5 && (bc == 4 || bc == 5))
                  delta = -1;
              }
              tile[r * CDEF_BSTRIDE + c] = static_cast<uint16_t>(128 + delta);
            }
          }
        }
      }
    }
    const uint16_t *const in =
        tile + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;
    ref_fn_(in, ref_buf.data(), ref_stride, 0, 0, dlist_256, 256,
            dv_pool[t].dir, dv_pool[t].var, 4, 0, 0, tmp_mse);
  }

  std::vector<int> schedule(kScheduleSize);
  for (int i = 0; i < kScheduleSize; ++i) schedule[i] = i % kNumTiles;
  for (int i = kScheduleSize - 1; i > 0; --i) {
    const int j = static_cast<int>(
        (static_cast<uint32_t>(rnd.Rand16()) * static_cast<uint32_t>(i + 1)) >>
        16);
    std::swap(schedule[i], schedule[j]);
  }

  struct SpeedCase {
    int pli;
    int xdec;
    int cdef_count;
    const char *label;
  };
  static constexpr SpeedCase kCases[] = {
    { 0, 0, 64, "8x8_luma_64" },
    { 0, 0, 256, "8x8_luma_256" },
    { 1, 1, 64, "420_chroma_64" },
    { 1, 0, 64, "444_chroma_64" },
  };
  for (const auto &sc : kCases) {
    const cdef_list *const sc_dlist =
        (sc.cdef_count == 64) ? dlist_64 : dlist_256;
    uint64_t ref_mse[4] = { 0 };
    uint64_t opt_mse[4] = { 0 };
    uint64_t ref_sink = 0;
    uint64_t opt_sink = 0;

    for (int i = 0; i < kWarmupIters; ++i) {
      const int tid = schedule[i];
      const uint16_t *const in =
          in_pool[tid].data + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;
      ref_fn_(in, ref_buf.data(), ref_stride, 0, 0, sc_dlist, sc.cdef_count,
              dv_pool[tid].dir, dv_pool[tid].var, 4, sc.pli, sc.xdec, ref_mse);
      fn_(in, ref_buf.data(), ref_stride, 0, 0, sc_dlist, sc.cdef_count,
          dv_pool[tid].dir, dv_pool[tid].var, 4, sc.pli, sc.xdec, opt_mse);
    }

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < kScheduleSize; ++i) {
      const int tid = schedule[i];
      const uint16_t *const in =
          in_pool[tid].data + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;
      ref_fn_(in, ref_buf.data(), ref_stride, 0, 0, sc_dlist, sc.cdef_count,
              dv_pool[tid].dir, dv_pool[tid].var, 4, sc.pli, sc.xdec, ref_mse);
      ref_sink += ref_mse[0] + ref_mse[1] + ref_mse[2] + ref_mse[3];
    }
    aom_usec_timer_mark(&timer);
    const double c_us = static_cast<double>(aom_usec_timer_elapsed(&timer));

    aom_usec_timer_start(&timer);
    for (int i = 0; i < kScheduleSize; ++i) {
      const int tid = schedule[i];
      const uint16_t *const in =
          in_pool[tid].data + CDEF_VBORDER * CDEF_BSTRIDE + CDEF_HBORDER;
      fn_(in, ref_buf.data(), ref_stride, 0, 0, sc_dlist, sc.cdef_count,
          dv_pool[tid].dir, dv_pool[tid].var, 4, sc.pli, sc.xdec, opt_mse);
      opt_sink += opt_mse[0] + opt_mse[1] + opt_mse[2] + opt_mse[3];
    }
    aom_usec_timer_mark(&timer);
    const double opt_us = static_cast<double>(aom_usec_timer_elapsed(&timer));
    ASSERT_EQ(ref_sink, opt_sink);
    const double speedup = opt_us > 0.0 ? c_us / opt_us : 0.0;
    printf(
        "CDEFMseLvl4 %s (pli=%d xdec=%d cnt=%d x %d): C=%.1f us opt=%.1f us "
        "(%.2fx)\n",
        sc.label, sc.pli, sc.xdec, sc.cdef_count, kScheduleSize, c_us, opt_us,
        speedup);
    EXPECT_GT(c_us, opt_us);
  }
}

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(
    AVX2, CDEFMseCalcBlockLvl4Test,
    ::testing::Values(make_tuple(&av1_cdef_mse_calc_block_lvl4_avx2,
                                 &av1_cdef_mse_calc_block_lvl4_c)));
#endif  // HAVE_AVX2
#endif  // CONFIG_AV1_ENCODER

}  // namespace
