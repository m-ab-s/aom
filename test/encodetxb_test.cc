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

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_ports/aom_timer.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/entropy.h"
#include "av1/common/idct.h"
#include "av1/common/scan.h"
#include "av1/common/txb_common.h"
#include "av1/encoder/block.h"
#include "av1/encoder/cost.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/txb_rdopt.h"
#include "av1/encoder/txb_rdopt_utils.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"

namespace {
using libaom_test::ACMRandom;

using GetNzMapContextsFunc = void (*)(const uint8_t *const levels,
                                      const int16_t *const scan, const int eob,
                                      const TX_SIZE tx_size,
                                      const TX_CLASS tx_class,
                                      int8_t *const coeff_contexts);

class EncodeTxbTest : public ::testing::TestWithParam<GetNzMapContextsFunc> {
 public:
  EncodeTxbTest() : get_nz_map_contexts_func_(GetParam()) {}

  ~EncodeTxbTest() override = default;

  void SetUp() override {
    coeff_contexts_ref_ = reinterpret_cast<int8_t *>(
        aom_memalign(16, sizeof(*coeff_contexts_ref_) * MAX_TX_SQUARE));
    ASSERT_NE(coeff_contexts_ref_, nullptr);
    coeff_contexts_ = reinterpret_cast<int8_t *>(
        aom_memalign(16, sizeof(*coeff_contexts_) * MAX_TX_SQUARE));
    ASSERT_NE(coeff_contexts_, nullptr);
  }

  void TearDown() override {
    aom_free(coeff_contexts_ref_);
    aom_free(coeff_contexts_);
  }

  void GetNzMapContextsRun(bool sparse = false) {
    const int kNumTests = sparse ? 4 : 10;
    int result = 0;

    static constexpr TX_TYPE kSparseTxTypes[] = { DCT_DCT, V_DCT, H_DCT };
    const int num_inter = sparse ? 1 : 2;
    const int num_tx_types = sparse
                                 ? static_cast<int>(sizeof(kSparseTxTypes) /
                                                    sizeof(kSparseTxTypes[0]))
                                 : static_cast<int>(TX_TYPES);

    for (int is_inter = 0; is_inter < num_inter; ++is_inter) {
      for (int tx_type_idx = 0; tx_type_idx < num_tx_types; ++tx_type_idx) {
        const int tx_type = sparse
                                ? static_cast<int>(kSparseTxTypes[tx_type_idx])
                                : tx_type_idx;
        const TX_CLASS tx_class = tx_type_to_class[tx_type];
        for (int tx_size = TX_4X4; tx_size < TX_SIZES_ALL; ++tx_size) {
          const int bhl = get_txb_bhl((TX_SIZE)tx_size);
          const int width = get_txb_wide((TX_SIZE)tx_size);
          const int height = get_txb_high((TX_SIZE)tx_size);
          const int real_width = tx_size_wide[tx_size];
          const int real_height = tx_size_high[tx_size];
          const int16_t *const scan = av1_scan_orders[tx_size][tx_type].scan;

          levels_ = set_levels(levels_buf_, height);
          for (int i = 0; i < kNumTests && !result; ++i) {
            for (int eob = 1; eob <= width * height && !result; ++eob) {
              InitDataWithEob(scan, bhl, eob, sparse);

              av1_get_nz_map_contexts_c(levels_, scan, eob, (TX_SIZE)tx_size,
                                        tx_class, coeff_contexts_ref_);
              if (is_inter == 0 && i == 0 &&
                  (eob <= 4 || eob == width * height || (eob & 63) == 0)) {
                API_REGISTER_STATE_CHECK(get_nz_map_contexts_func_(
                    levels_, scan, eob, (TX_SIZE)tx_size, tx_class,
                    coeff_contexts_));
              } else {
                get_nz_map_contexts_func_(levels_, scan, eob, (TX_SIZE)tx_size,
                                          tx_class, coeff_contexts_);
              }

              result = Compare(scan, eob);

              EXPECT_EQ(result, 0)
                  << " tx_class " << (int)tx_class << " width " << real_width
                  << " height " << real_height << " eob " << eob;
            }
          }
        }
      }
    }
  }

  void SpeedTestGetNzMapContextsRun() {
    const int kNumTests = 2000000000;
    aom_usec_timer timer;
    aom_usec_timer timer_ref;

    printf("Note: Only test the largest possible eob case!\n");
    for (int tx_size = TX_4X4; tx_size < TX_SIZES_ALL; ++tx_size) {
      const int bhl = get_txb_bhl((TX_SIZE)tx_size);
      const int width = get_txb_wide((TX_SIZE)tx_size);
      const int height = get_txb_high((TX_SIZE)tx_size);
      const int real_width = tx_size_wide[tx_size];
      const int real_height = tx_size_high[tx_size];
      const TX_TYPE tx_type = DCT_DCT;
      const TX_CLASS tx_class = tx_type_to_class[tx_type];
      const int16_t *const scan = av1_scan_orders[tx_size][tx_type].scan;
      const int eob = width * height;
      const int numTests = kNumTests / (width * height);

      levels_ = set_levels(levels_buf_, height);
      InitDataWithEob(scan, bhl, eob);

      aom_usec_timer_start(&timer_ref);
      for (int i = 0; i < numTests; ++i) {
        av1_get_nz_map_contexts_c(levels_, scan, eob, (TX_SIZE)tx_size,
                                  tx_class, coeff_contexts_ref_);
      }
      aom_usec_timer_mark(&timer_ref);

      levels_ = set_levels(levels_buf_, height);
      InitDataWithEob(scan, bhl, eob);

      aom_usec_timer_start(&timer);
      for (int i = 0; i < numTests; ++i) {
        get_nz_map_contexts_func_(levels_, scan, eob, (TX_SIZE)tx_size,
                                  tx_class, coeff_contexts_);
      }
      aom_usec_timer_mark(&timer);

      const int elapsed_time_ref =
          static_cast<int>(aom_usec_timer_elapsed(&timer_ref));
      const int elapsed_time = static_cast<int>(aom_usec_timer_elapsed(&timer));

      printf("get_nz_map_contexts_%2dx%2d: %7.1f ms ref %7.1f ms gain %4.2f\n",
             real_width, real_height, elapsed_time / 1000.0,
             elapsed_time_ref / 1000.0,
             (elapsed_time_ref * 1.0) / (elapsed_time * 1.0));
    }
  }

 private:
  void InitDataWithEob(const int16_t *const scan, const int bhl, const int eob,
                       bool sparse = false) {
    memset(levels_buf_, 0, sizeof(levels_buf_));
    memset(coeff_contexts_, 0, sizeof(*coeff_contexts_) * MAX_TX_SQUARE);

    for (int c = 0; c < eob; ++c) {
      levels_[get_padded_idx(scan[c], bhl)] =
          sparse ? static_cast<uint8_t>(rnd_.Rand8() & 3)
                 : static_cast<uint8_t>(clamp(rnd_.Rand8(), 0, INT8_MAX));
      coeff_contexts_[scan[c]] = static_cast<int8_t>(rnd_.Rand16() >> 1);
    }

    memcpy(coeff_contexts_ref_, coeff_contexts_,
           sizeof(*coeff_contexts_) * MAX_TX_SQUARE);
  }

  bool Compare(const int16_t *const scan, const int eob) const {
    bool result = false;
    if (memcmp(coeff_contexts_, coeff_contexts_ref_,
               sizeof(*coeff_contexts_ref_) * MAX_TX_SQUARE)) {
      for (int i = 0; i < eob; i++) {
        const int pos = scan[i];
        if (coeff_contexts_ref_[pos] != coeff_contexts_[pos]) {
          printf("coeff_contexts_[%d] diff:%6d (ref),%6d (opt)\n", pos,
                 coeff_contexts_ref_[pos], coeff_contexts_[pos]);
          result = true;
          break;
        }
      }
    }
    return result;
  }

  GetNzMapContextsFunc get_nz_map_contexts_func_;
  ACMRandom rnd_;
  uint8_t levels_buf_[TX_PAD_2D];
  uint8_t *levels_;
  int8_t *coeff_contexts_ref_;
  int8_t *coeff_contexts_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(EncodeTxbTest);

TEST_P(EncodeTxbTest, GetNzMapContexts) { GetNzMapContextsRun(); }

TEST_P(EncodeTxbTest, GetNzMapContextsSparse) { GetNzMapContextsRun(true); }

TEST_P(EncodeTxbTest, DISABLED_SpeedTestGetNzMapContexts) {
  SpeedTestGetNzMapContextsRun();
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, EncodeTxbTest,
                         ::testing::Values(av1_get_nz_map_contexts_sse2));
#endif

#if CONFIG_HIGHWAY && HAVE_AVX512
INSTANTIATE_TEST_SUITE_P(AVX512, EncodeTxbTest,
                         ::testing::Values(av1_get_nz_map_contexts_avx512));
#endif

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, EncodeTxbTest,
                         ::testing::Values(av1_get_nz_map_contexts_neon));
#endif

using av1_txb_init_levels_func = void (*)(const tran_low_t *const coeff,
                                          const int width, const int height,
                                          uint8_t *const levels);

using TxbInitLevelParam = std::tuple<av1_txb_init_levels_func, int>;

class EncodeTxbInitLevelTest
    : public ::testing::TestWithParam<TxbInitLevelParam> {
 public:
  ~EncodeTxbInitLevelTest() override = default;
  void RunTest(av1_txb_init_levels_func test_func, int tx_size, int is_speed);
  void RunHighBdTest(av1_txb_init_levels_func test_func, int tx_size);
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(EncodeTxbInitLevelTest);

void EncodeTxbInitLevelTest::RunTest(av1_txb_init_levels_func test_func,
                                     int tx_size, int is_speed) {
  const int width = get_txb_wide((TX_SIZE)tx_size);
  const int height = get_txb_high((TX_SIZE)tx_size);
  tran_low_t coeff[MAX_TX_SQUARE];

  uint8_t levels_buf[2][TX_PAD_2D];
  alignas(4) uint8_t levels_unaligned_buf[TX_PAD_2D + 1];
  uint8_t *const levels0 = set_levels(levels_buf[0], height);
  uint8_t *const levels1 = set_levels(levels_buf[1], height);
  uint8_t *const levels_unaligned =
      set_levels(levels_unaligned_buf + 1, height);

  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const int num_passes = is_speed ? 1 : 2;
  for (int pass = 0; pass < num_passes; ++pass) {
    for (int i = 0; i < width * height; i++) {
      // Pass 0 tests full 16-bit clamping; pass 1 tests [-128, 128] so
      // distinct non-saturated lane values verify lane permutations and row
      // ordering.
      coeff[i] = (pass == 0) ? rnd.Rand16Signed() : (rnd(257) - 128);
    }
    const uint8_t canary = rnd.Rand8();
    levels_unaligned_buf[0] = canary;
    for (int i = 0; i < TX_PAD_2D; i++) {
      const uint8_t init_byte = rnd.Rand8();
      levels_buf[0][i] = init_byte;
      levels_buf[1][i] = init_byte;
      levels_unaligned_buf[i + 1] = init_byte;
    }
    const int run_times = is_speed ? (width * height) * 10000 : 1;
    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      av1_txb_init_levels_c(coeff, width, height, levels0);
    }
    const double t1 = get_time_mark(&timer);
    aom_usec_timer_start(&timer);
    for (int i = 0; i < run_times; ++i) {
      test_func(coeff, width, height, levels1);
    }
    const double t2 = get_time_mark(&timer);
    if (is_speed) {
      printf("init %3dx%-3d:%7.2f/%7.2fns", width, height, t1, t2);
      printf("(%3.2f)\n", t1 / t2);
    } else {
      API_REGISTER_STATE_CHECK(
          test_func(coeff, width, height, levels_unaligned));
      ASSERT_EQ(canary, levels_unaligned_buf[0]);
    }
    const int stride = width + TX_PAD_HOR;
    for (int r = 0; r < height + TX_PAD_VER; ++r) {
      for (int c = 0; c < stride; ++c) {
        ASSERT_EQ(levels_buf[0][c + r * stride], levels_buf[1][c + r * stride])
            << "[" << r << "," << c << "] pass=" << pass << " " << run_times
            << " " << width << "x" << height;
        if (!is_speed) {
          ASSERT_EQ(levels_buf[0][c + r * stride],
                    levels_unaligned_buf[1 + c + r * stride])
              << "unaligned [" << r << "," << c << "] pass=" << pass << " "
              << width << "x" << height;
        }
      }
    }
  }
}

void EncodeTxbInitLevelTest::RunHighBdTest(av1_txb_init_levels_func test_func,
                                           int tx_size) {
  const int width = get_txb_wide((TX_SIZE)tx_size);
  const int height = get_txb_high((TX_SIZE)tx_size);
  tran_low_t coeff[MAX_TX_SQUARE];

  uint8_t levels_buf[2][TX_PAD_2D];
  alignas(4) uint8_t levels_unaligned_buf[TX_PAD_2D + 2];
  uint8_t *const levels0 = set_levels(levels_buf[0], height);
  uint8_t *const levels1 = set_levels(levels_buf[1], height);
  uint8_t *const levels_unaligned =
      set_levels(levels_unaligned_buf + 1, height);

  constexpr int kMaxHighBdCoeff = (1 << 18) - 1;
  constexpr tran_low_t kExtremeCoeffs[16] = { 0,
                                              127,
                                              -127,
                                              128,
                                              -128,
                                              INT16_MAX,
                                              -INT16_MAX,
                                              32768,
                                              65535,
                                              65536,
                                              kMaxHighBdCoeff,
                                              INT32_MAX,
                                              -1,
                                              -255,
                                              -16384,
                                              -32767 };
#if HAVE_NEON
  // Modes 2-3 exercise negative coeffs <= INT16_MIN. Gate on NEON because x86
  // av1_txb_init_levels_{sse4_1,avx2} pass _mm_abs_epi16(INT16_MIN) into signed
  // _mm_packs_epi16, saturating to -128 instead of 127.
  constexpr tran_low_t kNegExtremeCoeffs[16] = {
    -1,     -127,   -128,      -255,           -INT16_MAX,       INT16_MIN,
    -32769, -65535, -65536,    -131072,        -kMaxHighBdCoeff, -INT32_MAX,
    32768,  65536,  INT32_MAX, kMaxHighBdCoeff
  };
  const int num_modes = (test_func == &av1_txb_init_levels_neon) ? 4 : 2;
#else
  const int num_modes = 2;
#endif

  ACMRandom rnd(ACMRandom::DeterministicSeed());
  for (int mode = 0; mode < num_modes; ++mode) {
    for (int i = 0; i < width * height; ++i) {
      if (mode == 0) {
        coeff[i] = kExtremeCoeffs[i % 16];
      } else if (mode == 1) {
        const uint32_t hi = rnd.Rand16() & 7;
        const uint32_t lo = rnd.Rand16();
        const uint32_t mag = (hi << 16) | lo;
        const uint32_t span =
            static_cast<uint32_t>(kMaxHighBdCoeff) + INT16_MAX + 1u;
        coeff[i] = static_cast<tran_low_t>(mag % span) - INT16_MAX;
#if HAVE_NEON
      } else if (mode == 2) {
        coeff[i] = kNegExtremeCoeffs[i % 16];
      } else {
        const uint32_t hi = rnd.Rand16() & 7;
        const uint32_t lo = rnd.Rand16();
        const uint32_t mag = (hi << 16) | lo;
        coeff[i] = static_cast<tran_low_t>(mag) - kMaxHighBdCoeff;
#endif
      }
    }
    const uint8_t canary = rnd.Rand8();
    levels_unaligned_buf[0] = canary;
    levels_unaligned_buf[TX_PAD_2D + 1] = canary;
    for (int i = 0; i < TX_PAD_2D; ++i) {
      const uint8_t init_byte = rnd.Rand8();
      levels_buf[0][i] = init_byte;
      levels_buf[1][i] = init_byte;
      levels_unaligned_buf[i + 1] = init_byte;
    }
    av1_txb_init_levels_c(coeff, width, height, levels0);
    API_REGISTER_STATE_CHECK(test_func(coeff, width, height, levels1));
    API_REGISTER_STATE_CHECK(test_func(coeff, width, height, levels_unaligned));
    ASSERT_EQ(canary, levels_unaligned_buf[0]);
    ASSERT_EQ(canary, levels_unaligned_buf[TX_PAD_2D + 1]);
    const int stride = height + TX_PAD_HOR;
    for (int c = 0; c < width + TX_PAD_VER; ++c) {
      for (int r = 0; r < stride; ++r) {
        ASSERT_EQ(levels_buf[0][c * stride + r], levels_buf[1][c * stride + r])
            << "mode " << mode << " [" << c << "," << r << "] " << width << "x"
            << height;
        ASSERT_EQ(levels_buf[0][c * stride + r],
                  levels_unaligned_buf[1 + c * stride + r])
            << "unaligned mode " << mode << " [" << c << "," << r << "] "
            << width << "x" << height;
      }
    }
    int tail_start = (width + TX_PAD_VER) * stride + TX_PAD_END;
#if HAVE_NEON
    if (test_func == &av1_txb_init_levels_neon) tail_start -= TX_PAD_END;
#endif
    for (int i = tail_start; i < TX_PAD_2D; ++i) {
      ASSERT_EQ(levels_buf[0][i], levels_buf[1][i]) << "tail " << i;
      ASSERT_EQ(levels_buf[0][i], levels_unaligned_buf[1 + i]) << "tail " << i;
    }
  }
}

TEST_P(EncodeTxbInitLevelTest, match) {
  RunTest(GET_PARAM(0), GET_PARAM(1), 0);
}

TEST_P(EncodeTxbInitLevelTest, MatchHighBitdepth) {
  RunHighBdTest(GET_PARAM(0), GET_PARAM(1));
}

TEST_P(EncodeTxbInitLevelTest, DISABLED_Speed) {
  RunTest(GET_PARAM(0), GET_PARAM(1), 1);
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, EncodeTxbInitLevelTest,
    ::testing::Combine(::testing::Values(&av1_txb_init_levels_sse4_1),
                       ::testing::Range(0, static_cast<int>(TX_SIZES_ALL), 1)));
#endif
#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(
    AVX2, EncodeTxbInitLevelTest,
    ::testing::Combine(::testing::Values(&av1_txb_init_levels_avx2),
                       ::testing::Range(0, static_cast<int>(TX_SIZES_ALL), 1)));
#endif
#if CONFIG_HIGHWAY && HAVE_AVX512
INSTANTIATE_TEST_SUITE_P(
    AVX512, EncodeTxbInitLevelTest,
    ::testing::Combine(::testing::Values(&av1_txb_init_levels_avx512),
                       ::testing::Range(0, static_cast<int>(TX_SIZES_ALL), 1)));
#endif
#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, EncodeTxbInitLevelTest,
    ::testing::Combine(::testing::Values(&av1_txb_init_levels_neon),
                       ::testing::Range(0, static_cast<int>(TX_SIZES_ALL), 1)));
#endif

using CostCoeffsTxb2dFunc =
    int (*)(const tran_low_t *const qcoeff, const int16_t *const scan,
            const int16_t *const iscan, const int eob, const TX_SIZE tx_size,
            const int dc_sign_ctx, const int base_cost[][8],
            const int base_eob_cost[][4], const int lps_cost[][16],
            const int dc_sign_cost[][2]);

// Independent spec-level reference oracle computing exact 2D coefficient
// costs directly from qcoeff without reusing RTCD helpers.
int SpecCostCoeffsTxb2d(const tran_low_t *const qcoeff,
                        const int16_t *const scan, const int eob,
                        const TX_SIZE tx_size, const int dc_sign_ctx,
                        const int base_cost[][8], const int base_eob_cost[][4],
                        const int lps_cost[][16], const int dc_sign_cost[][2]) {
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  auto level_at = [&](int col, int row) -> int {
    if (col < 0 || col >= width || row < 0 || row >= height) return 0;
    const int v = abs(qcoeff[col * height + row]);
    return v > INT8_MAX ? INT8_MAX : v;
  };
  auto br_cost_fn = [&](int level, int br_ctx) -> int {
    const int base_range =
        AOMMIN(level - 1 - NUM_BASE_LEVELS, COEFF_BASE_RANGE);
    int c = lps_cost[br_ctx][base_range];
    if (level >= 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
      const int r = level - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
      const int len = get_msb(static_cast<unsigned int>(r)) + 1;
      c += av1_cost_literal(2 * len - 1);
    }
    return c;
  };

  int cost = 0;
  if (eob == 1) {
    const tran_low_t v = qcoeff[0];
    if (v != 0) {
      const int level = abs(v);
      cost += base_eob_cost[0][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) cost += br_cost_fn(level, 0);
      cost += dc_sign_cost[dc_sign_ctx][v < 0 ? 1 : 0];
    }
    return cost;
  }

  // EOB coeff (c == eob - 1).
  {
    const int c = eob - 1;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    if (v != 0) {
      const int level = abs(v);
      const int eob_ctx = get_lower_levels_ctx_eob(bhl, width, c);
      cost += base_eob_cost[eob_ctx][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        const int col = pos >> bhl;
        const int row = pos & (height - 1);
        const int br_ctx = (row < 2 && col < 2) ? 7 : 14;
        cost += br_cost_fn(level, br_ctx);
      }
      cost += av1_cost_literal(1);
    }
  }

  // AC coeffs (c == 1 .. eob - 2).
  for (int c = eob - 2; c >= 1; --c) {
    const int pos = scan[c];
    const int col = pos >> bhl;
    const int row = pos & (height - 1);
    const int mag = AOMMIN(level_at(col, row + 1), 3) +
                    AOMMIN(level_at(col, row + 2), 3) +
                    AOMMIN(level_at(col + 1, row), 3) +
                    AOMMIN(level_at(col + 1, row + 1), 3) +
                    AOMMIN(level_at(col + 2, row), 3);
    const int ctx =
        AOMMIN((mag + 1) >> 1, 4) + av1_nz_map_ctx_offset[tx_size][pos];
    const int level = abs(qcoeff[pos]);
    if (level <= NUM_BASE_LEVELS) {
      cost += base_cost[ctx][level] + ((level > 0) << AV1_PROB_COST_SHIFT);
    } else {
      cost += base_cost[ctx][3] + av1_cost_literal(1);
      const int br_mag = level_at(col, row + 1) + level_at(col + 1, row) +
                         level_at(col + 1, row + 1);
      const int br_ctx =
          AOMMIN((br_mag + 1) >> 1, 6) + ((row < 2 && col < 2) ? 7 : 14);
      cost += br_cost_fn(level, br_ctx);
    }
  }

  // DC coeff (c == 0).
  {
    const tran_low_t v = qcoeff[0];
    if (v == 0) {
      cost += base_cost[0][0];
    } else {
      const int level = abs(v);
      cost += base_cost[0][AOMMIN(level, 3)];
      cost += dc_sign_cost[dc_sign_ctx][v < 0 ? 1 : 0];
      if (level > NUM_BASE_LEVELS) {
        const int br_mag = level_at(0, 1) + level_at(1, 0) + level_at(1, 1);
        const int br_ctx = AOMMIN((br_mag + 1) >> 1, 6);
        cost += br_cost_fn(level, br_ctx);
      }
    }
  }
  return cost;
}

class EncodeTxbCostCoeffs2dTest
    : public ::testing::TestWithParam<CostCoeffsTxb2dFunc> {
 public:
  EncodeTxbCostCoeffs2dTest() : cost_func_(GetParam()) {}
  ~EncodeTxbCostCoeffs2dTest() override = default;

  void RunCorrectness() {
    constexpr int kLpsStride = 16;
    int base_cost[SIG_COEF_CONTEXTS][8];
    int base_eob_cost[SIG_COEF_CONTEXTS_EOB][4];
    int lps_cost[LEVEL_CONTEXTS][kLpsStride];
    int dc_sign_cost[DC_SIGN_CONTEXTS][2];

    for (int c = 0; c < SIG_COEF_CONTEXTS; ++c) {
      for (int k = 0; k < 4; ++k) {
        base_cost[c][k] = static_cast<int>(rnd_.Rand16() % 7680);
      }
      base_cost[c][4] = base_cost[c][0];
      for (int k = 1; k < 4; ++k) {
        base_cost[c][4 + k] = base_cost[c][k] + av1_cost_literal(1);
      }
    }
    for (int c = 0; c < SIG_COEF_CONTEXTS_EOB; ++c) {
      for (int k = 0; k < 4; ++k) {
        base_eob_cost[c][k] = static_cast<int>(rnd_.Rand16() % 7680);
      }
    }
    for (int c = 0; c < LEVEL_CONTEXTS; ++c) {
      for (int k = 0; k < kLpsStride; ++k) {
        lps_cost[c][k] = static_cast<int>(rnd_.Rand16() % 16384);
      }
    }
    for (int c = 0; c < DC_SIGN_CONTEXTS; ++c) {
      for (int k = 0; k < 2; ++k) {
        dc_sign_cost[c][k] = static_cast<int>(rnd_.Rand16() % 4096);
      }
    }

    for (int tx_size = TX_4X4; tx_size < TX_SIZES_ALL; ++tx_size) {
      const TX_SIZE txs = static_cast<TX_SIZE>(tx_size);
      const int width = get_txb_wide(txs);
      const int height = get_txb_high(txs);
      const int area = width * height;
      const int16_t *const scan = av1_scan_orders[txs][DCT_DCT].scan;
      const int16_t *const iscan = av1_scan_orders[txs][DCT_DCT].iscan;

      // Exact-sized heap vector so ASan catches any out-of-bounds read.
      std::vector<tran_low_t> qcoeff(area);

      for (int pattern = 0; pattern < 7; ++pattern) {
        for (int i = 0; i < area; ++i) {
          if (pattern == 0) {
            qcoeff[i] = 0;
          } else if (pattern == 1) {
            qcoeff[i] = (rnd_.Rand8() < 32)
                            ? static_cast<tran_low_t>(rnd_.Rand8() % 5) - 2
                            : 0;
          } else if (pattern == 2) {
            qcoeff[i] = (rnd_.Rand8() < 128)
                            ? static_cast<tran_low_t>(rnd_.Rand8() % 17) - 8
                            : 0;
          } else if (pattern == 3) {
            qcoeff[i] = (rnd_.Rand8() < 210)
                            ? static_cast<tran_low_t>(rnd_.Rand8() % 29) - 14
                            : 0;
          } else if (pattern == 4) {
            // Heavy >3 and Golomb (>= 15) including 10/12-bit extremes.
            const int r = rnd_.Rand8();
            if (r < 40) {
              qcoeff[i] = 0;
            } else if (r < 110) {
              qcoeff[i] = static_cast<tran_low_t>((rnd_.Rand8() % 25) - 12);
            } else if (r < 190) {
              const int mag = 15 + (rnd_.Rand16() % 500);
              qcoeff[i] = (r & 1) ? mag : -mag;
            } else if (r < 235) {
              const int mag = 32768 + (rnd_.Rand16() % 32768);
              qcoeff[i] = (r & 1) ? mag : -mag;
            } else if (r < 248) {
              qcoeff[i] = (r & 1) ? 262144 : -262144;
            } else {
              qcoeff[i] = -32768;
            }
          } else if (pattern == 5) {
            // Dense values across full block.
            qcoeff[i] = static_cast<tran_low_t>((rnd_.Rand8() % 35) - 17);
          } else {
            // Single > 2 in chunk 0, followed by >= 2 in a later chunk, to
            // exercise both the !lps_lut_ready fast path and lazy LUT packing.
            qcoeff[i] = 0;
          }
        }
        if (pattern == 6) {
          qcoeff[1] = 5;
          if (area >= 64) {
            qcoeff[32] = -7;
            qcoeff[33] = 18;
          } else if (area >= 16) {
            qcoeff[6] = -6;
            qcoeff[7] = 16;
          }
        }

        for (int eob = 1; eob <= area; eob = (eob < 24 || eob >= area - 8)
                                                 ? eob + 1
                                                 : AOMMIN(eob + 17, area - 8)) {
          const int dc_sign_ctx = (eob + pattern) % DC_SIGN_CONTEXTS;
          std::vector<tran_low_t> qbuf = qcoeff;
          for (int c = eob; c < area; ++c) qbuf[scan[c]] = 0;
          if (qbuf[scan[eob - 1]] == 0 && pattern != 0) {
            qbuf[scan[eob - 1]] = (eob & 1) ? 1 : -4;
          }
          const int spec = SpecCostCoeffsTxb2d(
              qbuf.data(), scan, eob, txs, dc_sign_ctx, base_cost,
              base_eob_cost, lps_cost, dc_sign_cost);
          const int ref = av1_cost_coeffs_txb_2d_c(
              qbuf.data(), scan, iscan, eob, txs, dc_sign_ctx, base_cost,
              base_eob_cost, lps_cost, dc_sign_cost);
          int opt = 0;
          API_REGISTER_STATE_CHECK(opt = cost_func_(qbuf.data(), scan, iscan,
                                                    eob, txs, dc_sign_ctx,
                                                    base_cost, base_eob_cost,
                                                    lps_cost, dc_sign_cost));
          ASSERT_EQ(spec, ref) << "spec vs C tx_size=" << tx_size
                               << " pattern=" << pattern << " eob=" << eob;
          ASSERT_EQ(ref, opt)
              << "C vs opt tx_size=" << tx_size << " pattern=" << pattern
              << " eob=" << eob << " dc_sign_ctx=" << dc_sign_ctx;

          // Verify unaligned qcoeff input (4-byte offset) on full-block eob.
          if (eob == area && pattern == 4) {
            std::vector<tran_low_t> unaligned_buf(area + 2, 0x5A5A5A5A);
            memcpy(unaligned_buf.data() + 1, qbuf.data(),
                   area * sizeof(tran_low_t));
            int opt_unaligned = 0;
            API_REGISTER_STATE_CHECK(
                opt_unaligned =
                    cost_func_(unaligned_buf.data() + 1, scan, iscan, eob, txs,
                               dc_sign_ctx, base_cost, base_eob_cost, lps_cost,
                               dc_sign_cost));
            ASSERT_EQ(ref, opt_unaligned) << "unaligned tx_size=" << tx_size;
            ASSERT_EQ(unaligned_buf[0], 0x5A5A5A5A);
            ASSERT_EQ(unaligned_buf[area + 1], 0x5A5A5A5A);
          }
        }
      }
    }
  }

  void RunSpeed() {
    constexpr int kLpsStride = 16;
    int base_cost[SIG_COEF_CONTEXTS][8];
    int base_eob_cost[SIG_COEF_CONTEXTS_EOB][4];
    int lps_cost[LEVEL_CONTEXTS][kLpsStride];
    int dc_sign_cost[DC_SIGN_CONTEXTS][2];
    for (int c = 0; c < SIG_COEF_CONTEXTS; ++c) {
      for (int k = 0; k < 4; ++k) {
        base_cost[c][k] = ((c * 8 + k) * 37) % 4096;
      }
      base_cost[c][4] = base_cost[c][0];
      for (int k = 1; k < 4; ++k) {
        base_cost[c][4 + k] = base_cost[c][k] + av1_cost_literal(1);
      }
    }
    for (int c = 0; c < SIG_COEF_CONTEXTS_EOB; ++c) {
      for (int k = 0; k < 4; ++k) {
        base_eob_cost[c][k] = ((c * 4 + k) * 53) % 4096;
      }
    }
    for (int c = 0; c < LEVEL_CONTEXTS; ++c) {
      for (int k = 0; k < kLpsStride; ++k) {
        lps_cost[c][k] = ((c * kLpsStride + k) * 29) % 4096;
      }
    }
    for (int c = 0; c < DC_SIGN_CONTEXTS; ++c) {
      for (int k = 0; k < 2; ++k) {
        dc_sign_cost[c][k] = ((c * 2 + k) * 19) % 1024;
      }
    }

    // Randomized schedule of >= 4096 entries over 256 buffers to avoid BTB/BP
    // memorization artifacts.
    constexpr int kSchedSize = 4096;
    constexpr int kNumBufs = 256;
    static constexpr TX_SIZE kSizes[] = {
      TX_4X4,  TX_8X8,   TX_16X16, TX_32X32, TX_4X8,  TX_8X4,  TX_8X16,
      TX_16X8, TX_16X32, TX_32X16, TX_4X16,  TX_16X4, TX_8X32, TX_32X8,
    };
    const char *const mode_names[] = { "sparse", "medium", "dense",
                                       "heavy_br" };
    for (int mode = 0; mode < 4; ++mode) {
      for (TX_SIZE txs : kSizes) {
        const int width = get_txb_wide(txs);
        const int height = get_txb_high(txs);
        const int area = width * height;
        const int16_t *const scan = av1_scan_orders[txs][DCT_DCT].scan;
        const int16_t *const iscan = av1_scan_orders[txs][DCT_DCT].iscan;

        std::vector<tran_low_t> bufs(kNumBufs * area, 0);
        std::vector<int> buf_eobs(kNumBufs);
        std::vector<int> eob_sched(kSchedSize);
        std::vector<int> buf_sched(kSchedSize);
        const int eob_min = 3;
        const int eob_max =
            (mode == 0) ? AOMMIN(area, AOMMAX(8, area / 4)) : area;
        for (int b = 0; b < kNumBufs; ++b) {
          tran_low_t *qc = &bufs[b * area];
          const int b_eob = eob_min + (rnd_.Rand16() % (eob_max - eob_min + 1));
          for (int c = 0; c < b_eob; ++c) {
            const int r = rnd_.Rand8();
            if (mode == 0) {
              qc[scan[c]] = (r < 32) ? static_cast<tran_low_t>((r % 3) - 1) : 0;
            } else if (mode == 1) {
              qc[scan[c]] = (r < 96) ? static_cast<tran_low_t>((r % 7) - 3) : 0;
            } else if (mode == 2) {
              qc[scan[c]] =
                  (r < 176) ? static_cast<tran_low_t>((r % 15) - 7) : 0;
            } else {
              qc[scan[c]] =
                  (r < 210) ? static_cast<tran_low_t>((r % 41) - 20) : 0;
            }
          }
          if (qc[scan[b_eob - 1]] == 0) qc[scan[b_eob - 1]] = 1;
          buf_eobs[b] = b_eob;
        }
        for (int s = 0; s < kSchedSize; ++s) {
          const int b = rnd_.Rand16() % kNumBufs;
          buf_sched[s] = b;
          eob_sched[s] = buf_eobs[b];
        }
        const int iters = AOMMAX(kSchedSize, 8000000 / AOMMAX(area, 16));
        aom_usec_timer t_ref, t_opt;
        volatile int64_t sink = 0;

        aom_usec_timer_start(&t_ref);
        for (int i = 0; i < iters; ++i) {
          const int s = i & (kSchedSize - 1);
          sink += av1_cost_coeffs_txb_2d_c(
              &bufs[buf_sched[s] * area], scan, iscan, eob_sched[s], txs,
              s % DC_SIGN_CONTEXTS, base_cost, base_eob_cost, lps_cost,
              dc_sign_cost);
        }
        aom_usec_timer_mark(&t_ref);

        aom_usec_timer_start(&t_opt);
        for (int i = 0; i < iters; ++i) {
          const int s = i & (kSchedSize - 1);
          sink += cost_func_(&bufs[buf_sched[s] * area], scan, iscan,
                             eob_sched[s], txs, s % DC_SIGN_CONTEXTS, base_cost,
                             base_eob_cost, lps_cost, dc_sign_cost);
        }
        aom_usec_timer_mark(&t_opt);

        const double ref_ms = aom_usec_timer_elapsed(&t_ref) / 1000.0;
        const double opt_ms = aom_usec_timer_elapsed(&t_opt) / 1000.0;
        printf(
            "cost_coeffs_2d_%2dx%2d [%8s]: opt=%6.1f ms ref=%6.1f ms"
            " gain=%4.2fx\n",
            width, height, mode_names[mode], opt_ms, ref_ms, ref_ms / opt_ms);
        (void)sink;
      }
    }
  }

 private:
  CostCoeffsTxb2dFunc cost_func_;
  ACMRandom rnd_;
};

TEST_P(EncodeTxbCostCoeffs2dTest, Match) { RunCorrectness(); }

TEST_P(EncodeTxbCostCoeffs2dTest, DISABLED_Speed) { RunSpeed(); }

INSTANTIATE_TEST_SUITE_P(C, EncodeTxbCostCoeffs2dTest,
                         ::testing::Values(av1_cost_coeffs_txb_2d_c));

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(AVX2, EncodeTxbCostCoeffs2dTest,
                         ::testing::Values(av1_cost_coeffs_txb_2d_avx2));
#endif

typedef int (*OptimizeTxb2dFunc)(int eob, int64_t rdmult,
                                 tran_low_t *const qcoeff,
                                 tran_low_t *const dqcoeff,
                                 OptimizeTxb2dParams *const params,
                                 TX_SIZE tx_size);

static OptimizeTxb2dParams MakeOpt2dParams(
    const int16_t *const dequant, const SCAN_ORDER *const scan_order,
    const int *const eob_cost_2d, const LV_MAP_COEFF_COST *const txb_costs,
    const tran_low_t *const tcoeff, int dc_sign_ctx, int txb_skip_ctx,
    int sharpness, int is_noise_pattern) {
  OptimizeTxb2dParams params = {};
  params.dequant = dequant;
  params.scan_order = scan_order;
  params.eob_cost_2d = eob_cost_2d;
  params.txb_costs = txb_costs;
  params.tcoeff = tcoeff;
  params.dc_sign_ctx = static_cast<uint8_t>(dc_sign_ctx);
  params.txb_skip_ctx = static_cast<uint8_t>(txb_skip_ctx);
  params.sharpness = static_cast<uint8_t>(sharpness);
  params.is_noise_pattern = static_cast<uint8_t>(is_noise_pattern);
  return params;
}

class EncodeTxbOptimize2dTest
    : public ::testing::TestWithParam<OptimizeTxb2dFunc> {
 public:
  void SetUp() override {
    opt_func_ = GetParam();
    rnd_.Reset(ACMRandom::DeterministicSeed());
  }

  static constexpr int kEobCostCount =
      sizeof(static_cast<LV_MAP_EOB_COST *>(nullptr)->eob_cost[0]) /
      sizeof(int);

  static void InitCosts(LV_MAP_COEFF_COST *txb_costs,
                        int eob_cost_2d[kEobCostCount], ACMRandom *rnd) {
    memset(txb_costs, 0, sizeof(*txb_costs));
    for (int i = 0; i < kEobCostCount; ++i) {
      eob_cost_2d[i] = 100 + static_cast<int>(rnd->Rand16() % 3000);
    }
    for (int i = 0; i < EOB_COEF_CONTEXTS; ++i) {
      txb_costs->eob_extra_cost[i][0] = 50 + static_cast<int>(rnd->Rand8());
      txb_costs->eob_extra_cost[i][1] = 50 + static_cast<int>(rnd->Rand8());
    }
    const int lit = av1_cost_literal(1);
    for (int c = 0; c < SIG_COEF_CONTEXTS; ++c) {
      for (int k = 0; k < 4; ++k) {
        txb_costs->base_cost[c][k] =
            100 + static_cast<int>(rnd->Rand16() % 4096);
      }
      txb_costs->base_cost[c][4] = txb_costs->base_cost[c][0];
      txb_costs->base_cost[c][5] = txb_costs->base_cost[c][1] + lit;
      txb_costs->base_cost[c][6] = txb_costs->base_cost[c][2] + lit;
      txb_costs->base_cost[c][7] = txb_costs->base_cost[c][3] + lit;
    }
    for (int c = 0; c < SIG_COEF_CONTEXTS_EOB; ++c) {
      for (int k = 0; k < 3; ++k) {
        txb_costs->base_eob_cost[c][k] =
            100 + static_cast<int>(rnd->Rand16() % 4096);
      }
    }
    for (int c = 0; c < TXB_SKIP_CONTEXTS; ++c) {
      txb_costs->txb_skip_cost[c][0] = 400 + static_cast<int>(rnd->Rand8());
      txb_costs->txb_skip_cost[c][1] = 150 + static_cast<int>(rnd->Rand8());
    }
    for (int c = 0; c < DC_SIGN_CONTEXTS; ++c) {
      txb_costs->dc_sign_cost[c][0] = 100 + static_cast<int>(rnd->Rand8());
      txb_costs->dc_sign_cost[c][1] = 100 + static_cast<int>(rnd->Rand8());
    }
    for (int c = 0; c < LEVEL_CONTEXTS; ++c) {
      int *const row = txb_costs->lps_cost[c];
      int prev = 0;
      for (int i = 0; i <= COEFF_BASE_RANGE; ++i) {
        prev += static_cast<int>(rnd->Rand8() % 256);
        row[i] = prev;
      }
    }
  }

  void InitCosts(LV_MAP_COEFF_COST *txb_costs, int eob_cost_2d[kEobCostCount]) {
    InitCosts(txb_costs, eob_cost_2d, &rnd_);
  }

  void RunCorrectness() {
    LV_MAP_COEFF_COST txb_costs;
    int eob_cost_2d[kEobCostCount];
    InitCosts(&txb_costs, eob_cost_2d);
    constexpr tran_low_t kCanary = 0x5A5A5A5A;

    for (int tx_size = TX_4X4; tx_size < TX_SIZES_ALL; ++tx_size) {
      const TX_SIZE txs = static_cast<TX_SIZE>(tx_size);
      const int width = get_txb_wide(txs);
      const int height = get_txb_high(txs);
      const int area = width * height;
      const int shift = av1_get_tx_scale(txs);
      const SCAN_ORDER *const scan_order = &av1_scan_orders[txs][DCT_DCT];
      const int16_t *const scan = scan_order->scan;
      const int off21_min = get_off21_min_si_2d(txs);

      std::vector<tran_low_t> tcoeff(area);
      std::vector<tran_low_t> qcoeff(area);
      std::vector<tran_low_t> dqcoeff(area);

      // 7 stress patterns:
      // 0: very sparse (long off21 + non-off21 zero runs, update_skip triggers)
      // 1: medium (EOB truncation + simple_2d transition)
      // 2: dense + Golomb (>= 15) + dirty_mask lowering chains
      // 3: sharpness == 3, is_noise_pattern == 0
      // 4: HighBD 12-bit large tcoeff/dequant/rdmult, sharpness == 3, noise 1
      // 5: mismatched dqcoeff + opposite-sign tcoeff edge cases
      // 6: |qc| >= 128 saturation-clamp boundary (128..300 and +/-32768)
      for (int pattern = 0; pattern < 7; ++pattern) {
        int16_t dequant[2];
        int64_t rdmult;
        if (pattern == 4) {
          dequant[0] = static_cast<int16_t>(1000 + (rnd_.Rand16() % 8000));
          dequant[1] = static_cast<int16_t>(1200 + (rnd_.Rand16() % 12000));
          rdmult = static_cast<int64_t>(500000 + (rnd_.Rand16() % 500000)) * 64;
        } else if (pattern == 6) {
          // High magnitudes (up to +/-32768) occur at small quantizers; keep
          // dequant small so |dqc| stays within valid 12-bit coeff bounds
          // and RDCOST int64_t arithmetic does not overflow.
          dequant[0] = static_cast<int16_t>(4 + (rnd_.Rand8() % 12));
          dequant[1] = static_cast<int16_t>(4 + (rnd_.Rand8() % 12));
          rdmult = static_cast<int64_t>(200 + (rnd_.Rand16() % 12000));
        } else {
          dequant[0] = static_cast<int16_t>(12 + (rnd_.Rand8() % 120));
          dequant[1] = static_cast<int16_t>(16 + (rnd_.Rand8() % 140));
          rdmult = static_cast<int64_t>(200 + (rnd_.Rand16() % 12000));
        }
        const int sharpness = (pattern == 3 || pattern == 4) ? 3 : 0;
        const int is_noise = (pattern == 4) ? 1 : 0;
        const int txb_skip_ctx = pattern % TXB_SKIP_CONTEXTS;

        for (int i = 0; i < area; ++i) {
          const int r = rnd_.Rand8();
          int qc = 0;
          if (pattern == 0) {
            qc = (r < 10) ? (static_cast<int>(rnd_.Rand8() % 3) - 1) : 0;
          } else if (pattern == 1) {
            qc = (r < 64) ? (static_cast<int>(rnd_.Rand8() % 9) - 4) : 0;
          } else if (pattern == 2) {
            qc = (r < 190) ? (static_cast<int>(rnd_.Rand8() % 45) - 22) : 0;
          } else if (pattern == 3) {
            qc = (r < 120) ? (static_cast<int>(rnd_.Rand8() % 15) - 7) : 0;
          } else if (pattern == 4) {
            qc = (r < 110) ? (static_cast<int>(rnd_.Rand8() % 51) - 25) : 0;
          } else if (pattern == 5) {
            qc = (r < 150) ? (static_cast<int>(rnd_.Rand8() % 13) - 6) : 0;
          } else {
            if (r < 80) {
              qc = 0;
            } else if (r < 190) {
              const int mag = 128 + (rnd_.Rand8() % 175);
              qc = (r & 1) ? mag : -mag;
            } else if (r < 235) {
              qc = (r & 1) ? 32768 : -32768;
            } else {
              qc = (r & 1) ? 2000 : -2000;
            }
          }
          qcoeff[i] = qc;
          const int dqv = (i == 0) ? dequant[0] : dequant[1];
          const int sign = qc < 0 ? 1 : 0;
          const int aqc = abs(qc);
          int adqc = (aqc * dqv) >> shift;
          if (pattern == 5 && qc != 0 && (r & 3) == 0) {
            adqc += static_cast<int>(rnd_.Rand8() % 31) - 15;
            if (adqc < 0) adqc = 0;
          }
          dqcoeff[i] = sign ? -adqc : adqc;
          const int jitter =
              static_cast<int>(rnd_.Rand16() % (dqv + 1)) - (dqv / 2);
          tcoeff[i] = dqcoeff[i] + jitter;
          if (pattern == 5 && (r & 7) == 0) tcoeff[i] = -tcoeff[i];
        }

        const int eob_list[] = {
          2,        3,    4,  5,  6,  7,  8,  10, 11,  15,        16,
          17,       18,   33, 34, 37, 49, 50, 64, 137, off21_min, off21_min + 1,
          area / 2, area,
        };
        for (int eob : eob_list) {
          if (eob < 2 || eob > area) continue;
          const int dc_sign_ctx = (eob + pattern) % DC_SIGN_CONTEXTS;
          std::vector<tran_low_t> q_ref_buf(area + 2, kCanary);
          std::vector<tran_low_t> dq_ref_buf(area + 2, kCanary);
          tran_low_t *const q_ref = q_ref_buf.data() + 1;
          tran_low_t *const dq_ref = dq_ref_buf.data() + 1;
          memcpy(q_ref, qcoeff.data(), area * sizeof(tran_low_t));
          memcpy(dq_ref, dqcoeff.data(), area * sizeof(tran_low_t));
          for (int c = eob; c < area; ++c) {
            q_ref[scan[c]] = 0;
            dq_ref[scan[c]] = 0;
          }
          const int last_ci = scan[eob - 1];
          if (q_ref[last_ci] == 0) {
            const int qc = (pattern == 6)
                               ? -130
                               : ((pattern == 2 || pattern == 4) ? -5 : 1);
            q_ref[last_ci] = qc;
            const int adqc = (abs(qc) * dequant[1]) >> shift;
            dq_ref[last_ci] = qc < 0 ? -adqc : adqc;
          }
          std::vector<tran_low_t> q_opt_buf = q_ref_buf;
          std::vector<tran_low_t> dq_opt_buf = dq_ref_buf;
          tran_low_t *const q_opt = q_opt_buf.data() + 1;
          tran_low_t *const dq_opt = dq_opt_buf.data() + 1;

          OptimizeTxb2dParams p_ref = MakeOpt2dParams(
              dequant, scan_order, eob_cost_2d, &txb_costs, tcoeff.data(),
              dc_sign_ctx, txb_skip_ctx, sharpness, is_noise);
          OptimizeTxb2dParams p_opt = p_ref;
          const int eob_ref =
              av1_optimize_txb_2d_c(eob, rdmult, q_ref, dq_ref, &p_ref, txs);
          int eob_opt = 0;
          API_REGISTER_STATE_CHECK(
              eob_opt = opt_func_(eob, rdmult, q_opt, dq_opt, &p_opt, txs));
          ASSERT_EQ(eob_ref, eob_opt)
              << "eob mismatch tx_size=" << tx_size << " pattern=" << pattern
              << " eob=" << eob;
          ASSERT_EQ(p_ref.rate_cost, p_opt.rate_cost)
              << "rate mismatch tx_size=" << tx_size << " pattern=" << pattern
              << " eob=" << eob;
          ASSERT_EQ(p_ref.txb_entropy_ctx, p_opt.txb_entropy_ctx)
              << "entropy_ctx mismatch tx_size=" << tx_size
              << " pattern=" << pattern << " eob=" << eob;
          ASSERT_EQ(q_ref_buf, q_opt_buf)
              << "qcoeff mismatch tx_size=" << tx_size << " pattern=" << pattern
              << " eob=" << eob;
          ASSERT_EQ(dq_ref_buf, dq_opt_buf)
              << "dqcoeff mismatch tx_size=" << tx_size
              << " pattern=" << pattern << " eob=" << eob;
        }
      }
    }
  }

  void RunLegacyMultiOracle() {
    LV_MAP_COEFF_COST txb_costs;
    int eob_cost_2d[kEobCostCount];
    InitCosts(&txb_costs, eob_cost_2d);

    std::unique_ptr<AV1_COMP> cpi(new AV1_COMP());
    std::unique_ptr<MACROBLOCK> x(new MACROBLOCK());
    MB_MODE_INFO mbmi = {};
    MB_MODE_INFO *mi_ptr = &mbmi;
    cpi->common.features.reduced_tx_set_used = 0;
    cpi->oxcf.tune_cfg.tuning = AOM_TUNE_PSNR;
    // Populate identity quantization matrices so av1_optimize_txb_multi takes
    // the legacy path instead of delegating back to av1_optimize_txb_2d.
    cpi->oxcf.tune_cfg.dist_metric = AOM_DIST_METRIC_QM_PSNR;
    mbmi.ref_frame[0] = INTRA_FRAME;
    mbmi.ref_frame[1] = NONE_FRAME;
    mbmi.mode = DC_PRED;
    mbmi.bsize = BLOCK_64X64;
    mbmi.segment_id = 0;
    x->e_mbd.mi = &mi_ptr;

#if CONFIG_AV1_HIGHBITDEPTH
    YV12_BUFFER_CONFIG cur_buf = {};
    cur_buf.flags = YV12_FLAG_HIGHBITDEPTH;
    x->e_mbd.cur_buf = &cur_buf;
    std::vector<uint16_t> hbd_src(64 * 64);
    for (size_t i = 0; i < hbd_src.size(); ++i) {
      hbd_src[i] = (i & 1) ? 514 : 510;
    }
    std::vector<uint16_t> hbd_dst(64 * 64, 512);
    x->plane[AOM_PLANE_Y].src.buf = CONVERT_TO_BYTEPTR(hbd_src.data());
    x->plane[AOM_PLANE_Y].src.stride = 64;
    x->e_mbd.plane[AOM_PLANE_Y].dst.buf = CONVERT_TO_BYTEPTR(hbd_dst.data());
    x->e_mbd.plane[AOM_PLANE_Y].dst.stride = 64;
#endif  // CONFIG_AV1_HIGHBITDEPTH

    std::vector<qm_val_t> id_qm(4096, static_cast<qm_val_t>(1 << AOM_QM_BITS));
    for (int tx_size = TX_4X4; tx_size < TX_SIZES_ALL; ++tx_size) {
      const TX_SIZE txs = static_cast<TX_SIZE>(tx_size);
      const int width = get_txb_wide(txs);
      const int height = get_txb_high(txs);
      const int area = width * height;
      const int shift = av1_get_tx_scale(txs);
      const TX_TYPE tx_type = (tx_size & 1) ? DCT_DCT : ADST_ADST;
      const SCAN_ORDER *const scan_order = &av1_scan_orders[txs][tx_type];
      const int16_t *const scan = scan_order->scan;
      const TX_SIZE txs_ctx = get_txsize_entropy_ctx(txs);
      const int eob_multi_size = txsize_log2_minus4[txs];

      x->e_mbd.plane[AOM_PLANE_Y].seg_iqmatrix[0][txs] = id_qm.data();
      x->e_mbd.plane[AOM_PLANE_Y].seg_qmatrix[0][txs] = id_qm.data();
      x->coeff_costs.coeff_costs[txs_ctx][PLANE_TYPE_Y] = txb_costs;
      for (int k = 0; k < kEobCostCount; ++k) {
        x->coeff_costs.eob_costs[eob_multi_size][PLANE_TYPE_Y].eob_cost[0][k] =
            eob_cost_2d[k];
      }

      std::vector<tran_low_t> tcoeff(area);
      std::vector<tran_low_t> qcoeff(area);
      std::vector<tran_low_t> dqcoeff(area);

      // Cases 0..7 cover sharpness 0..7; cases 8..11 add rdmult == 0 and sparse
      // blocks at sharpness == 0, |qc| >= 128 / +/-32768, and bd == 12.
      const int num_cases = CONFIG_AV1_HIGHBITDEPTH ? 12 : 11;
      for (int case_idx = 0; case_idx < num_cases; ++case_idx) {
        const int sharpness =
            (case_idx <= 7) ? case_idx : ((case_idx == 11) ? 3 : 0);
#if CONFIG_AV1_HIGHBITDEPTH
        const int is_hbd_10 = (case_idx == 3 || case_idx == 5);
        const int is_hbd_12 = (case_idx == 10 || case_idx == 11);
        x->e_mbd.bd = is_hbd_12 ? 12 : (is_hbd_10 ? 10 : 8);
        const int is_noise_pattern = (case_idx == 3 || case_idx == 11) ? 1 : 0;
#else
        x->e_mbd.bd = 8;
        const int is_noise_pattern = 0;
#endif  // CONFIG_AV1_HIGHBITDEPTH
        int16_t dequant[2];
        if (case_idx == 10) {
          dequant[0] = static_cast<int16_t>(4 + (rnd_.Rand8() % 12));
          dequant[1] = static_cast<int16_t>(4 + (rnd_.Rand8() % 12));
        } else if (x->e_mbd.bd > 8) {
          dequant[0] = static_cast<int16_t>(200 + (rnd_.Rand16() % 1200));
          dequant[1] = static_cast<int16_t>(240 + (rnd_.Rand16() % 1600));
        } else {
          dequant[0] = static_cast<int16_t>(16 + (rnd_.Rand8() % 120));
          dequant[1] = static_cast<int16_t>(20 + (rnd_.Rand8() % 140));
        }
        // Cover rdmult == 0 at both sharpness == 0 (case 8) and sharpness == 2.
        const int base_rdmult =
            (case_idx == 2 || case_idx == 8)
                ? 0
                : ((case_idx == 10) ? (10 + (rnd_.Rand8() % 180))
                                    : (10 + (rnd_.Rand16() % 800)));
        x->rdmult = base_rdmult;
        const int rshift = is_noise_pattern ? 6 : 5;
        const int64_t rdmult = ROUND_POWER_OF_TWO(
            static_cast<int64_t>(base_rdmult) * (8 - sharpness) *
                (plane_rd_mult[0][PLANE_TYPE_Y] << (2 * (x->e_mbd.bd - 8))),
            rshift);

        // Exercise sparse blocks (cases 1, 8, 9), Golomb >= 15 (case 4),
        // |qc| >= 128 / +/-32768 (case 10), and standard dense inputs.
        const int is_sparse = (case_idx == 1 || case_idx == 8 || case_idx == 9);
        const int prob = is_sparse ? 16 : 140;
        const int mod = (case_idx == 4) ? 61 : (is_sparse ? 5 : 29);
        const int bias = (case_idx == 4) ? 30 : (is_sparse ? 2 : 14);
        for (int i = 0; i < area; ++i) {
          const int r = rnd_.Rand8();
          int qc = 0;
          if (case_idx == 10) {
            if (r < 80) {
              qc = 0;
            } else if (r < 190) {
              const int mag = 128 + (rnd_.Rand8() % 175);
              qc = (r & 1) ? mag : -mag;
            } else if (r < 235) {
              qc = (r & 1) ? 32768 : -32768;
            } else {
              qc = (r & 1) ? 2000 : -2000;
            }
          } else {
            qc = (r < prob) ? (static_cast<int>(rnd_.Rand8() % mod) - bias) : 0;
          }
          qcoeff[i] = qc;
          const int dqv = (i == 0) ? dequant[0] : dequant[1];
          const int adqc = (abs(qc) * dqv) >> shift;
          dqcoeff[i] = (qc < 0) ? -adqc : adqc;
          const int jitter =
              static_cast<int>(rnd_.Rand16() % (dqv + 1)) - (dqv / 2);
          tcoeff[i] = dqcoeff[i] + jitter;
        }

        const int off21_min = get_off21_min_si_2d(txs);
        const int eob_list[] = {
          2,        3,    5,  8,  11, 16, 17,
          18,       33,   34, 37, 49, 50, off21_min + 1,
          area / 2, area,
        };
        for (int eob : eob_list) {
          if (eob < 2 || eob > area) continue;
          const int dc_sign_ctx = (eob + sharpness) % DC_SIGN_CONTEXTS;
          const int txb_skip_ctx = (eob + sharpness) % TXB_SKIP_CONTEXTS;
          std::vector<tran_low_t> q_legacy = qcoeff;
          std::vector<tran_low_t> dq_legacy = dqcoeff;
          for (int c = eob; c < area; ++c) {
            q_legacy[scan[c]] = 0;
            dq_legacy[scan[c]] = 0;
          }
          const int last_ci = scan[eob - 1];
          if (q_legacy[last_ci] == 0) {
            q_legacy[last_ci] = (eob & 1) ? 1 : -3;
            const int adqc = (abs(q_legacy[last_ci]) * dequant[1]) >> shift;
            dq_legacy[last_ci] = q_legacy[last_ci] < 0 ? -adqc : adqc;
          }
          std::vector<tran_low_t> q_opt = q_legacy;
          std::vector<tran_low_t> dq_opt = dq_legacy;

          uint16_t eobs_arr[1] = { static_cast<uint16_t>(eob) };
          uint8_t ent_arr[1] = { 0 };
          x->plane[AOM_PLANE_Y].qcoeff = q_legacy.data();
          x->plane[AOM_PLANE_Y].dqcoeff = dq_legacy.data();
          x->plane[AOM_PLANE_Y].coeff = tcoeff.data();
          x->plane[AOM_PLANE_Y].eobs = eobs_arr;
          x->plane[AOM_PLANE_Y].txb_entropy_ctx = ent_arr;
          x->plane[AOM_PLANE_Y].dequant_QTX = dequant;

          TXB_CTX txb_ctx = { static_cast<uint8_t>(txb_skip_ctx),
                              static_cast<uint8_t>(dc_sign_ctx) };
          int legacy_rate = 0;
          const int eob_legacy = av1_optimize_txb_multi(
              cpi.get(), x.get(), AOM_PLANE_Y, 0, txs, tx_type, &txb_ctx,
              &legacy_rate, sharpness);

          OptimizeTxb2dParams p_opt = MakeOpt2dParams(
              dequant, scan_order, eob_cost_2d, &txb_costs, tcoeff.data(),
              dc_sign_ctx, txb_skip_ctx, sharpness, is_noise_pattern);
          int eob_opt = 0;
          API_REGISTER_STATE_CHECK(eob_opt =
                                       opt_func_(eob, rdmult, q_opt.data(),
                                                 dq_opt.data(), &p_opt, txs));
          const int opt_rate =
              p_opt.rate_cost +
              ((eob_opt == 0) ? txb_costs.txb_skip_cost[txb_skip_ctx][1]
                              : txb_costs.txb_skip_cost[txb_skip_ctx][0]);
          const uint8_t opt_ent = (eob_opt == 0) ? 0 : p_opt.txb_entropy_ctx;
          ASSERT_EQ(eob_legacy, eob_opt)
              << "legacy eob mismatch tx_size=" << tx_size
              << " sharpness=" << sharpness << " eob=" << eob;
          ASSERT_EQ(legacy_rate, opt_rate)
              << "legacy rate mismatch tx_size=" << tx_size
              << " sharpness=" << sharpness << " eob=" << eob;
          ASSERT_EQ(ent_arr[0], opt_ent)
              << "legacy entropy_ctx mismatch tx_size=" << tx_size
              << " sharpness=" << sharpness << " eob=" << eob;
          ASSERT_EQ(q_legacy, q_opt)
              << "legacy qcoeff mismatch tx_size=" << tx_size
              << " sharpness=" << sharpness << " eob=" << eob;
          ASSERT_EQ(dq_legacy, dq_opt)
              << "legacy dqcoeff mismatch tx_size=" << tx_size
              << " sharpness=" << sharpness << " eob=" << eob;
        }
      }
    }
  }

  void RunSharpnessBoundary() {
    LV_MAP_COEFF_COST txb_costs;
    int eob_cost_2d[kEobCostCount];
    InitCosts(&txb_costs, eob_cost_2d);
    const int16_t dequant[2] = { 24, 32 };
    const int64_t rdmult = 2400;
    static constexpr TX_SIZE kSmallSizes[] = { TX_4X4, TX_8X8, TX_4X8 };

    // Test eob == 2..8 directly through av1_optimize_txb_2d() at
    // sharpness == 3 (eob == 1 is handled in av1_optimize_txb()): fast-path
    // hits (abs_qc <= 2 and |last_qc| >= 3, sparse) and Stage 2 fallbacks
    // (abs_qc == 1/2/3, nz_num > 2 with dc != 0, and eob == 6..8 cutoffs).
    for (TX_SIZE txs : kSmallSizes) {
      const int area = get_txb_wide(txs) * get_txb_high(txs);
      const int shift = av1_get_tx_scale(txs);
      const SCAN_ORDER *const scan_order = &av1_scan_orders[txs][DCT_DCT];
      const int16_t *const scan = scan_order->scan;

      for (int eob = 2; eob <= 8; ++eob) {
        const int is_noise = (eob >= 7) ? 1 : 0;
        for (int subcase = 0; subcase < 7; ++subcase) {
          std::vector<tran_low_t> tcoeff(area, 0);
          std::vector<tran_low_t> q_ref(area, 0);
          std::vector<tran_low_t> dq_ref(area, 0);
          for (int s = 0; s < eob - 1; ++s) {
            int v = 0;
            if (subcase == 0) {
              v = (s == 0 || s == eob - 2) ? ((s & 1) ? -1 : 1) : 0;
            } else if (subcase == 1) {
              v = 1;  // all abs_qc == 1, including dc != 0 (Stage 2 fallback)
            } else if (subcase == 2) {
              v = (s == 1) ? 2 : 1;  // abs_qc == 2 at si == 1 (Stage 2 skip)
            } else if (subcase == 3) {
              // fast_core hit with |2| for eob <= 4; Stage 2 at eob >= 5
              v = (s == 0) ? 0 : ((s & 1) ? 2 : -1);
            } else if (subcase == 4) {
              v = (s == 1) ? 3 : 1;  // abs_qc == 3 lowers to 2 -> Stage 2
            } else if (subcase == 5) {
              v = (s == 2) ? -2 : ((s == 0) ? 2 : 0);
            } else {
              // sparse interior with |last_qc| == 3 (stage1_gt1 in fast path)
              v = (s == 0) ? 1 : 0;
            }
            const int ci = scan[s];
            q_ref[ci] = v;
            const int dqv = (ci == 0) ? dequant[0] : dequant[1];
            const int adqc = (abs(v) * dqv) >> shift;
            dq_ref[ci] = (v < 0) ? -adqc : adqc;
            tcoeff[ci] = dq_ref[ci] / 2;
          }
          const int last_ci = scan[eob - 1];
          const int last_qc =
              (subcase == 6) ? 3 : ((subcase == 3 || subcase == 5) ? -2 : 1);
          q_ref[last_ci] = last_qc;
          const int adqc_last = (abs(last_qc) * dequant[1]) >> shift;
          dq_ref[last_ci] = (last_qc < 0) ? -adqc_last : adqc_last;
          tcoeff[last_ci] = dq_ref[last_ci] / 2;

          std::vector<tran_low_t> q_opt = q_ref;
          std::vector<tran_low_t> dq_opt = dq_ref;
          OptimizeTxb2dParams p_ref = MakeOpt2dParams(
              dequant, scan_order, eob_cost_2d, &txb_costs, tcoeff.data(),
              eob % DC_SIGN_CONTEXTS, eob % TXB_SKIP_CONTEXTS,
              /*sharpness=*/3, is_noise);
          OptimizeTxb2dParams p_opt = p_ref;
          const int eob_ref = av1_optimize_txb_2d_c(eob, rdmult, q_ref.data(),
                                                    dq_ref.data(), &p_ref, txs);
          int eob_opt = 0;
          API_REGISTER_STATE_CHECK(eob_opt =
                                       opt_func_(eob, rdmult, q_opt.data(),
                                                 dq_opt.data(), &p_opt, txs));
          ASSERT_EQ(eob_ref, eob_opt)
              << "tx_size=" << txs << " eob=" << eob << " subcase=" << subcase;
          ASSERT_EQ(p_ref.rate_cost, p_opt.rate_cost)
              << "tx_size=" << txs << " eob=" << eob << " subcase=" << subcase;
          ASSERT_EQ(p_ref.txb_entropy_ctx, p_opt.txb_entropy_ctx)
              << "tx_size=" << txs << " eob=" << eob << " subcase=" << subcase;
          ASSERT_EQ(q_ref, q_opt)
              << "tx_size=" << txs << " eob=" << eob << " subcase=" << subcase;
          ASSERT_EQ(dq_ref, dq_opt)
              << "tx_size=" << txs << " eob=" << eob << " subcase=" << subcase;
        }
      }
    }
  }

  void RunSpeed() {
    LV_MAP_COEFF_COST txb_costs;
    int eob_cost_2d[kEobCostCount];
    InitCosts(&txb_costs, eob_cost_2d);

    constexpr int kSchedSize = 4096;
    constexpr int kNumBufs = 256;
    static constexpr TX_SIZE kSizes[] = {
      TX_4X4,  TX_4X8,  TX_8X4,   TX_8X8,   TX_4X16,  TX_16X4,
      TX_8X16, TX_16X8, TX_16X16, TX_16X32, TX_32X16, TX_32X32,
    };
    const char *const mode_names[] = { "sparse", "medium", "dense" };
    const int16_t dequant[2] = { 32, 40 };
    const int64_t rdmult = 2000;

    for (int mode = 0; mode < 3; ++mode) {
      for (TX_SIZE txs : kSizes) {
        const int width = get_txb_wide(txs);
        const int height = get_txb_high(txs);
        const int area = width * height;
        const int shift = av1_get_tx_scale(txs);
        const SCAN_ORDER *const scan_order = &av1_scan_orders[txs][DCT_DCT];
        const int16_t *const scan = scan_order->scan;

        std::vector<tran_low_t> tbufs(kNumBufs * area, 0);
        std::vector<tran_low_t> qbufs(kNumBufs * area, 0);
        std::vector<tran_low_t> dqbufs(kNumBufs * area, 0);
        std::vector<int> eob_bufs(kNumBufs, 2);
        for (int b = 0; b < kNumBufs; ++b) {
          tran_low_t *tc = &tbufs[b * area];
          tran_low_t *qc = &qbufs[b * area];
          tran_low_t *dqc = &dqbufs[b * area];
          const int eob_max =
              (mode == 0) ? AOMMIN(area, AOMMAX(12, area / 2)) : area;
          const int eob = 2 + (rnd_.Rand16() % (eob_max - 1));
          eob_bufs[b] = eob;
          for (int c = 0; c < eob; ++c) {
            const int ci = scan[c];
            const int r = rnd_.Rand8();
            int v = 0;
            if (mode == 0) {
              v = (r < 12) ? ((r & 1) ? 1 : -1) : 0;
            } else if (mode == 1) {
              v = (r < 72) ? (static_cast<int>(rnd_.Rand8() % 7) - 3) : 0;
            } else {
              v = (r < 160) ? (static_cast<int>(rnd_.Rand8() % 15) - 7) : 0;
            }
            if (c == eob - 1 && v == 0) v = 1;
            qc[ci] = v;
            const int dqv = (ci == 0) ? dequant[0] : dequant[1];
            const int adqc = (abs(v) * dqv) >> shift;
            dqc[ci] = v < 0 ? -adqc : adqc;
            const int dqv_eff = AOMMAX(1, dqv >> shift);
            tc[ci] = dqc[ci] + static_cast<int>(rnd_.Rand16() % (dqv_eff + 1)) -
                     (dqv_eff / 2);
          }
        }
        std::vector<int> buf_sched(kSchedSize);
        for (int s = 0; s < kSchedSize; ++s) {
          buf_sched[s] = rnd_.Rand16() % kNumBufs;
        }
        const int iters = AOMMAX(kSchedSize, 4000000 / area);
        std::vector<tran_low_t> q(area), dq(area);
        aom_usec_timer t_ref, t_opt;
        volatile int64_t sink = 0;

        aom_usec_timer_start(&t_ref);
        for (int i = 0; i < iters; ++i) {
          const int b = buf_sched[i & (kSchedSize - 1)];
          memcpy(q.data(), &qbufs[b * area], area * sizeof(tran_low_t));
          memcpy(dq.data(), &dqbufs[b * area], area * sizeof(tran_low_t));
          OptimizeTxb2dParams params = MakeOpt2dParams(
              dequant, scan_order, eob_cost_2d, &txb_costs, &tbufs[b * area],
              i % DC_SIGN_CONTEXTS, i % TXB_SKIP_CONTEXTS, 0, 0);
          sink += av1_optimize_txb_2d_c(eob_bufs[b], rdmult, q.data(),
                                        dq.data(), &params, txs);
          sink += params.rate_cost;
        }
        aom_usec_timer_mark(&t_ref);

        aom_usec_timer_start(&t_opt);
        for (int i = 0; i < iters; ++i) {
          const int b = buf_sched[i & (kSchedSize - 1)];
          memcpy(q.data(), &qbufs[b * area], area * sizeof(tran_low_t));
          memcpy(dq.data(), &dqbufs[b * area], area * sizeof(tran_low_t));
          OptimizeTxb2dParams params = MakeOpt2dParams(
              dequant, scan_order, eob_cost_2d, &txb_costs, &tbufs[b * area],
              i % DC_SIGN_CONTEXTS, i % TXB_SKIP_CONTEXTS, 0, 0);
          sink +=
              opt_func_(eob_bufs[b], rdmult, q.data(), dq.data(), &params, txs);
          sink += params.rate_cost;
        }
        aom_usec_timer_mark(&t_opt);

        const double ref_ms = aom_usec_timer_elapsed(&t_ref) / 1000.0;
        const double opt_ms = aom_usec_timer_elapsed(&t_opt) / 1000.0;
        printf(
            "opt_txb_2d_%2dx%2d [%6s]: opt=%6.1f ms ref=%6.1f ms"
            " gain=%4.2fx\n",
            width, height, mode_names[mode], opt_ms, ref_ms, ref_ms / opt_ms);
        (void)sink;
      }
    }
  }

 private:
  OptimizeTxb2dFunc opt_func_;
  ACMRandom rnd_;
};

TEST_P(EncodeTxbOptimize2dTest, Match) { RunCorrectness(); }

TEST_P(EncodeTxbOptimize2dTest, MatchesLegacyMulti) { RunLegacyMultiOracle(); }

TEST_P(EncodeTxbOptimize2dTest, SharpnessBoundary) { RunSharpnessBoundary(); }

TEST_P(EncodeTxbOptimize2dTest, DISABLED_Speed) { RunSpeed(); }

// For C, Match tests determinism while MatchesLegacyMulti is the legacy oracle.
INSTANTIATE_TEST_SUITE_P(C, EncodeTxbOptimize2dTest,
                         ::testing::Values(av1_optimize_txb_2d_c));

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(AVX2, EncodeTxbOptimize2dTest,
                         ::testing::Values(av1_optimize_txb_2d_avx2));
#endif

// Standalone oracle test for av1_optimize_txb() at eob == 1..6, sharpness == 3
// (covering both pre-RTCD fast-path hits and fallbacks) vs identity-QM
// av1_optimize_txb_multi().
TEST(EncodeTxbOptimize2dSharpnessTest, BoundaryThroughOptimizeTxb) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  LV_MAP_COEFF_COST txb_costs;
  int eob_cost_2d[EncodeTxbOptimize2dTest::kEobCostCount];
  EncodeTxbOptimize2dTest::InitCosts(&txb_costs, eob_cost_2d, &rnd);
  const int16_t dequant[2] = { 24, 32 };
  static constexpr TX_SIZE kSmallSizes[] = { TX_4X4, TX_8X8, TX_4X8 };

  std::unique_ptr<AV1_COMP> cpi(new AV1_COMP());
  std::unique_ptr<MACROBLOCK> x(new MACROBLOCK());
  MB_MODE_INFO mbmi = {};
  MB_MODE_INFO *mi_ptr = &mbmi;
  cpi->common.features.reduced_tx_set_used = 0;
  cpi->oxcf.tune_cfg.tuning = AOM_TUNE_PSNR;
  cpi->oxcf.tune_cfg.dist_metric = AOM_DIST_METRIC_QM_PSNR;
  mbmi.ref_frame[0] = INTRA_FRAME;
  mbmi.ref_frame[1] = NONE_FRAME;
  mbmi.mode = DC_PRED;
  mbmi.bsize = BLOCK_16X16;
  mbmi.segment_id = 0;
  x->e_mbd.mi = &mi_ptr;
  x->e_mbd.bd = 8;
  x->rdmult = 400;
  std::vector<qm_val_t> id_qm(64, static_cast<qm_val_t>(1 << AOM_QM_BITS));
  for (TX_SIZE txs : kSmallSizes) {
    const int area = get_txb_wide(txs) * get_txb_high(txs);
    const int shift = av1_get_tx_scale(txs);
    const SCAN_ORDER *const scan_order = &av1_scan_orders[txs][DCT_DCT];
    const int16_t *const scan = scan_order->scan;
    const TX_SIZE txs_ctx = get_txsize_entropy_ctx(txs);
    const int eob_multi_size = txsize_log2_minus4[txs];
    x->coeff_costs.coeff_costs[txs_ctx][PLANE_TYPE_Y] = txb_costs;
    for (int k = 0; k < EncodeTxbOptimize2dTest::kEobCostCount; ++k) {
      x->coeff_costs.eob_costs[eob_multi_size][PLANE_TYPE_Y].eob_cost[0][k] =
          eob_cost_2d[k];
    }
    for (int eob = 1; eob <= 6; ++eob) {
      for (int sparse : { 0, 1 }) {
        for (int last_qc : { 1, -2, 3 }) {
          std::vector<tran_low_t> tcoeff(area, 0);
          std::vector<tran_low_t> q_opt(area, 0);
          std::vector<tran_low_t> dq_opt(area, 0);
          for (int s = 0; s < eob - 1; ++s) {
            const int ci = scan[s];
            const int v =
                sparse ? ((s == eob - 2 && s > 0) ? 1 : 0) : ((s == 1) ? 2 : 1);
            q_opt[ci] = v;
            const int dqv = (ci == 0) ? dequant[0] : dequant[1];
            dq_opt[ci] = (v * dqv) >> shift;
            tcoeff[ci] = dq_opt[ci] / 2;
          }
          const int last_ci = scan[eob - 1];
          q_opt[last_ci] = last_qc;
          const int adqc =
              (abs(last_qc) * (last_ci == 0 ? dequant[0] : dequant[1])) >>
              shift;
          dq_opt[last_ci] = (last_qc < 0) ? -adqc : adqc;
          tcoeff[last_ci] = dq_opt[last_ci] / 2;

          std::vector<tran_low_t> q_leg = q_opt;
          std::vector<tran_low_t> dq_leg = dq_opt;
          uint16_t eobs_opt[1] = { static_cast<uint16_t>(eob) };
          uint16_t eobs_leg[1] = { static_cast<uint16_t>(eob) };
          uint8_t ent_opt[1] = { 0 };
          uint8_t ent_leg[1] = { 0 };
          TXB_CTX txb_ctx = { 1, 1 };

          x->e_mbd.plane[AOM_PLANE_Y].seg_iqmatrix[0][txs] = nullptr;
          x->e_mbd.plane[AOM_PLANE_Y].seg_qmatrix[0][txs] = nullptr;
          x->plane[AOM_PLANE_Y].qcoeff = q_opt.data();
          x->plane[AOM_PLANE_Y].dqcoeff = dq_opt.data();
          x->plane[AOM_PLANE_Y].coeff = tcoeff.data();
          x->plane[AOM_PLANE_Y].eobs = eobs_opt;
          x->plane[AOM_PLANE_Y].txb_entropy_ctx = ent_opt;
          x->plane[AOM_PLANE_Y].dequant_QTX = dequant;
          int rate_opt = 0;
          const int out_eob_opt =
              av1_optimize_txb(cpi.get(), x.get(), AOM_PLANE_Y, 0, txs, DCT_DCT,
                               &txb_ctx, &rate_opt, /*sharpness=*/3);

          x->e_mbd.plane[AOM_PLANE_Y].seg_iqmatrix[0][txs] = id_qm.data();
          x->e_mbd.plane[AOM_PLANE_Y].seg_qmatrix[0][txs] = id_qm.data();
          x->plane[AOM_PLANE_Y].qcoeff = q_leg.data();
          x->plane[AOM_PLANE_Y].dqcoeff = dq_leg.data();
          x->plane[AOM_PLANE_Y].eobs = eobs_leg;
          x->plane[AOM_PLANE_Y].txb_entropy_ctx = ent_leg;
          int rate_leg = 0;
          const int out_eob_leg =
              (eob == 1)
                  ? av1_optimize_txb(cpi.get(), x.get(), AOM_PLANE_Y, 0, txs,
                                     DCT_DCT, &txb_ctx, &rate_leg,
                                     /*sharpness=*/3)
                  : av1_optimize_txb_multi(cpi.get(), x.get(), AOM_PLANE_Y, 0,
                                           txs, DCT_DCT, &txb_ctx, &rate_leg,
                                           /*sharpness=*/3);

          ASSERT_EQ(out_eob_leg, out_eob_opt)
              << "tx_size=" << txs << " eob=" << eob << " sparse=" << sparse
              << " last_qc=" << last_qc;
          ASSERT_EQ(rate_leg, rate_opt)
              << "tx_size=" << txs << " eob=" << eob << " sparse=" << sparse
              << " last_qc=" << last_qc;
          ASSERT_EQ(ent_leg[0], ent_opt[0])
              << "tx_size=" << txs << " eob=" << eob << " sparse=" << sparse
              << " last_qc=" << last_qc;
          ASSERT_EQ(q_leg, q_opt)
              << "tx_size=" << txs << " eob=" << eob << " sparse=" << sparse
              << " last_qc=" << last_qc;
          ASSERT_EQ(dq_leg, dq_opt)
              << "tx_size=" << txs << " eob=" << eob << " sparse=" << sparse
              << " last_qc=" << last_qc;
        }
      }
    }
  }
}

using CostCoeffsTxbFunc = int (*)(
    const tran_low_t *const qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const int dc_sign_ctx,
    const struct lv_map_coeff_cost *const coeff_costs, const int eob, int cost);

int RefGetBrCost(tran_low_t level, const int *coeff_lps) {
  if (level < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
    return coeff_lps[level - 1 - NUM_BASE_LEVELS];
  }
  const int r = level - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
  return coeff_lps[COEFF_BASE_RANGE] + av1_cost_literal((get_msb(r) << 1) + 1);
}

// Simple scalar reference using base_cost[][0..3] + literal rather than [4..7].
int RefCostCoeffsTxbCoeffs(const tran_low_t *qcoeff, TX_SIZE tx_size,
                           TX_TYPE tx_type, int dc_sign_ctx,
                           const LV_MAP_COEFF_COST *coeff_costs, int eob,
                           int cost) {
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
  std::vector<uint8_t> levels_buf((width + TX_PAD_VER) * (height + TX_PAD_HOR) +
                                  TX_PAD_BOTTOM * (height + TX_PAD_HOR) +
                                  TX_PAD_END);
  uint8_t *const levels = set_levels(levels_buf.data(), height);
  av1_txb_init_levels_c(qcoeff, width, height, levels);

  {
    const int c = eob - 1;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    if (v != 0) {
      const int level = abs(v);
      const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, c);
      cost += coeff_costs->base_eob_cost[coeff_ctx][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx_eob(pos, bhl, tx_class);
        cost += RefGetBrCost(level, coeff_costs->lps_cost[ctx]);
      }
      if (c == 0) {
        cost += coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0 ? 1 : 0];
      } else {
        cost += av1_cost_literal(1);
      }
    }
    if (eob == 1) return cost;
  }

  std::vector<int8_t> coeff_contexts(width * height);
  av1_get_nz_map_contexts_c(levels, scan, eob, tx_size, tx_class,
                            coeff_contexts.data());
  for (int c = eob - 2; c >= 1; --c) {
    const int pos = scan[c];
    const int coeff_ctx = static_cast<uint8_t>(coeff_contexts[pos]);
    const tran_low_t v = qcoeff[pos];
    if (v == 0) {
      cost += coeff_costs->base_cost[coeff_ctx][0];
    } else {
      const int level = abs(v);
      cost += coeff_costs->base_cost[coeff_ctx][AOMMIN(level, 3)] +
              av1_cost_literal(1);
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx_simple(levels, pos, bhl, tx_class);
        cost += RefGetBrCost(level, coeff_costs->lps_cost[ctx]);
      }
    }
  }

  {
    const tran_low_t v = qcoeff[0];
    const int coeff_ctx =
        (tx_class == TX_CLASS_2D) ? 0 : static_cast<uint8_t>(coeff_contexts[0]);
    if (v == 0) {
      cost += coeff_costs->base_cost[coeff_ctx][0];
    } else {
      const int level = abs(v);
      cost += coeff_costs->base_cost[coeff_ctx][AOMMIN(level, 3)];
      cost += coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0 ? 1 : 0];
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx(levels, 0, bhl, tx_class);
        cost += RefGetBrCost(level, coeff_costs->lps_cost[ctx]);
      }
    }
  }
  return cost;
}

class EncodeTxbCostCoeffsTest
    : public ::testing::TestWithParam<CostCoeffsTxbFunc> {
 protected:
  static void SyncAcBaseCosts(LV_MAP_COEFF_COST *costs) {
    for (int i = 0; i < SIG_COEF_CONTEXTS; ++i) {
      costs->base_cost[i][4] = costs->base_cost[i][0];
      for (int j = 1; j < 4; ++j) {
        costs->base_cost[i][4 + j] =
            costs->base_cost[i][j] + av1_cost_literal(1);
      }
    }
  }

  void InitCoeffCosts(LV_MAP_COEFF_COST *costs) {
    memset(costs, 0, sizeof(*costs));
    for (int i = 0; i < TXB_SKIP_CONTEXTS; ++i) {
      for (int j = 0; j < 2; ++j) {
        costs->txb_skip_cost[i][j] = rnd_.Rand16() & 0x3FFF;
      }
    }
    for (int i = 0; i < SIG_COEF_CONTEXTS_EOB; ++i) {
      for (int j = 0; j < 3; ++j) {
        costs->base_eob_cost[i][j] = rnd_.Rand16() & 0x3FFF;
      }
    }
    for (int i = 0; i < SIG_COEF_CONTEXTS; ++i) {
      for (int j = 0; j < 4; ++j) {
        costs->base_cost[i][j] = rnd_.Rand16() % 16000;
      }
    }
    SyncAcBaseCosts(costs);
    for (int i = 0; i < DC_SIGN_CONTEXTS; ++i) {
      for (int j = 0; j < 2; ++j) {
        costs->dc_sign_cost[i][j] = rnd_.Rand16() & 0x3FFF;
      }
    }
    for (int i = 0; i < LEVEL_CONTEXTS; ++i) {
      for (int j = 0; j <= COEFF_BASE_RANGE; ++j) {
        costs->lps_cost[i][j] = rnd_.Rand16() & 0x3FFF;
      }
    }
  }

  void VerifyCase(const tran_low_t *qcoeff, TX_SIZE tx_size, TX_TYPE tx_type,
                  int dc_sign_ctx, const LV_MAP_COEFF_COST *costs, int eob,
                  int init_cost, const char *tag) {
    const CostCoeffsTxbFunc test_func = GetParam();
    const int ref_oracle = RefCostCoeffsTxbCoeffs(
        qcoeff, tx_size, tx_type, dc_sign_ctx, costs, eob, init_cost);
    const int ref_c = av1_cost_coeffs_txb_coeffs_c(
        qcoeff, tx_size, tx_type, dc_sign_ctx, costs, eob, init_cost);
    int actual = 0;
    API_REGISTER_STATE_CHECK(actual =
                                 test_func(qcoeff, tx_size, tx_type,
                                           dc_sign_ctx, costs, eob, init_cost));
    ASSERT_EQ(ref_c, ref_oracle)
        << tag << " C vs oracle mismatch: tx_size=" << tx_size
        << " tx_type=" << tx_type << " eob=" << eob
        << " init_cost=" << init_cost;
    ASSERT_EQ(actual, ref_c)
        << tag << " SIMD vs C mismatch: tx_size=" << tx_size
        << " tx_type=" << tx_type << " eob=" << eob
        << " init_cost=" << init_cost;
  }

  ACMRandom rnd_{ ACMRandom::DeterministicSeed() };
};

TEST_P(EncodeTxbCostCoeffsTest, MatchAllTxSizesClassesAndEobs) {
  static constexpr int kTestEobs[] = {
    1,  2,   3,   4,   5,   9,   10,  15,  16,  17,  18,  19,
    20, 23,  24,  25,  27,  28,  34,  35,  36,  47,  48,  49,
    64, 100, 101, 102, 136, 137, 138, 256, 512, 528, 529,
  };
  static constexpr int kSmallEobs[] = { 4, 10, 16, 25, 36, 49, 138 };
  static constexpr tran_low_t kGolombLevels[] = {
    3, 4, 11, 12, 14, 15, 16, 30, 45, 46, 47, 127, 128, 511, 4095,
  };
  auto costs = std::make_unique<LV_MAP_COEFF_COST>();
  InitCoeffCosts(costs.get());

  for (int txs = TX_4X4; txs < TX_SIZES_ALL; ++txs) {
    const TX_SIZE tx_size = static_cast<TX_SIZE>(txs);
    const int max_eob = get_txb_wide(tx_size) * get_txb_high(tx_size);
    std::vector<tran_low_t> qcoeff_buf(static_cast<size_t>(max_eob) + 1);
    for (int tt = 0; tt < TX_TYPES; ++tt) {
      const TX_TYPE tx_type = static_cast<TX_TYPE>(tt);
      const bool full_eob_sweep = (tx_type == DCT_DCT || tx_type == IDTX ||
                                   tx_type == V_DCT || tx_type == H_DCT);
      const int *const eobs = full_eob_sweep ? kTestEobs : kSmallEobs;
      const int num_eobs = static_cast<int>(
          full_eob_sweep ? (sizeof(kTestEobs) / sizeof(kTestEobs[0]))
                         : (sizeof(kSmallEobs) / sizeof(kSmallEobs[0])));
      const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
      bool tested_max = false;
      for (int ei = 0; ei <= num_eobs; ++ei) {
        const int eob = (ei < num_eobs) ? eobs[ei] : max_eob;
        if (eob > max_eob || (ei == num_eobs && tested_max)) continue;
        if (eob == max_eob) tested_max = true;
        // dist 0: uniform small levels (0..3)
        // dist 1: base-range + Golomb levels >= 15 (both signs)
        // dist 2: zero at scan[eob - 1] with mixed Golomb interior (+1 offset)
        for (int dist = 0; dist < 3; ++dist) {
          tran_low_t *const qcoeff =
              (dist == 2) ? (qcoeff_buf.data() + 1) : qcoeff_buf.data();
          std::fill(qcoeff_buf.begin(), qcoeff_buf.end(), 0);
          for (int c = 0; c < eob; ++c) {
            tran_low_t val = 0;
            const uint8_t r = rnd_.Rand8();
            if (dist == 0) {
              val = static_cast<tran_low_t>(r & 3);
            } else {
              if ((r & 3) == 0) {
                val = 0;
              } else if ((r & 3) == 1) {
                val = static_cast<tran_low_t>((r >> 2) & 3);
              } else {
                val = kGolombLevels[rnd_.Rand8() % (sizeof(kGolombLevels) /
                                                    sizeof(kGolombLevels[0]))];
              }
            }
            if (val != 0 && (rnd_.Rand8() & 1)) val = -val;
            qcoeff[scan[c]] = val;
          }
          if (dist == 2) {
            qcoeff[scan[eob - 1]] = 0;
          } else if (qcoeff[scan[eob - 1]] == 0) {
            qcoeff[scan[eob - 1]] = (dist == 1) ? -19 : 1;
          }
          const int dc_sign_ctx = (txs + ei + dist) % DC_SIGN_CONTEXTS;
          const int init_cost = (dist == 0) ? 0 : (rnd_.Rand16() & 0x7FFF);
          VerifyCase(qcoeff, tx_size, tx_type, dc_sign_ctx, costs.get(), eob,
                     init_cost, "general");
          if (HasFatalFailure()) return;
        }
      }
    }
  }
}

TEST_P(EncodeTxbCostCoeffsTest, MatchExtremeHighBitdepth) {
  static constexpr TX_TYPE kTxTypes[] = { DCT_DCT, IDTX, V_DCT, H_DCT };
  static constexpr int kTestEobs[] = {
    1, 2, 3, 4, 9, 10, 15, 16, 17, 36, 100, 101, 102, 136, 137, 138,
  };
  // Covers 12-bit extremes where low 16 bits wrap into [0, 14] if truncated.
  static constexpr tran_low_t kExtremeCoeffs[] = {
    0,
    1,
    -1,
    3,
    -14,
    15,
    -15,
    127,
    -128,
    255,
    -255,
    256,
    -256,
    32767,
    -32768,
    65535,
    -65535,
    65536,
    -65536,
    65539,
    -65539,
    65540,
    -65540,
    (1 << 18) - 1,
    -((1 << 18) - 1),
    DCT_MAX_VALUE_HIGH12,
    -DCT_MAX_VALUE_HIGH12,
  };
  constexpr int kNumExtreme =
      static_cast<int>(sizeof(kExtremeCoeffs) / sizeof(kExtremeCoeffs[0]));
  auto costs = std::make_unique<LV_MAP_COEFF_COST>();
  InitCoeffCosts(costs.get());

  for (int txs = TX_4X4; txs < TX_SIZES_ALL; ++txs) {
    const TX_SIZE tx_size = static_cast<TX_SIZE>(txs);
    const int max_eob = get_txb_wide(tx_size) * get_txb_high(tx_size);
    std::vector<tran_low_t> qcoeff(max_eob);
    for (TX_TYPE tx_type : kTxTypes) {
      const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
      const int num_eobs =
          static_cast<int>(sizeof(kTestEobs) / sizeof(kTestEobs[0]));
      for (int ei = 0; ei <= num_eobs; ++ei) {
        const int eob = (ei < num_eobs) ? kTestEobs[ei] : max_eob;
        if (eob > max_eob) continue;
        std::fill(qcoeff.begin(), qcoeff.end(), 0);
        for (int c = 0; c < eob; ++c) {
          qcoeff[scan[c]] = kExtremeCoeffs[(c + txs + ei) % kNumExtreme];
        }
        VerifyCase(qcoeff.data(), tx_size, tx_type, ei % DC_SIGN_CONTEXTS,
                   costs.get(), eob, 512, "highbd_extreme");
        if (HasFatalFailure()) return;
      }
    }
  }
}

TEST_P(EncodeTxbCostCoeffsTest, MatchOverflowAndNegativeCostFallback) {
  static constexpr TX_TYPE kTxTypes[] = { DCT_DCT, IDTX, V_DCT, H_DCT };
  static constexpr int kTestEobs[] = { 1,   2,   3,   4,   9,   10,  16,  25,
                                       32,  33,  36,  49,  101, 102, 108, 136,
                                       137, 138, 152, 153, 167, 168, 530 };
  auto costs_max_u16 = std::make_unique<LV_MAP_COEFF_COST>();
  auto costs_overflow = std::make_unique<LV_MAP_COEFF_COST>();
  auto costs_single_overflow = std::make_unique<LV_MAP_COEFF_COST>();
  auto costs_neg_entry = std::make_unique<LV_MAP_COEFF_COST>();
  auto costs_normal = std::make_unique<LV_MAP_COEFF_COST>();
  auto costs_zero = std::make_unique<LV_MAP_COEFF_COST>();
  InitCoeffCosts(costs_max_u16.get());
  InitCoeffCosts(costs_overflow.get());
  InitCoeffCosts(costs_single_overflow.get());
  InitCoeffCosts(costs_neg_entry.get());
  InitCoeffCosts(costs_normal.get());
  memset(costs_zero.get(), 0, sizeof(*costs_zero));
  SyncAcBaseCosts(costs_zero.get());

  // Max in-range uint16 table entries: 65535 for level 0, 65023 + 512 = 65535
  // for levels 1..3.
  for (int i = 0; i < SIG_COEF_CONTEXTS; ++i) {
    costs_max_u16->base_cost[i][0] = 65535;
    for (int j = 1; j < 4; ++j) {
      costs_max_u16->base_cost[i][j] = 65535 - (1 << AV1_PROB_COST_SHIFT);
    }
    costs_overflow->base_cost[i][0] = 65536;
    for (int j = 1; j < 4; ++j) {
      costs_overflow->base_cost[i][j] = 65025 + i * 17 + j;
    }
  }
  // Overflow single far-context entries (>= 65024 + 512 == 65536) at the
  // last loaded 2D and 1D slots, and test a negative table entry.
  costs_single_overflow->base_cost[SIG_COEF_CONTEXTS_2D - 1][3] = 65024;
  costs_single_overflow->base_cost[NZ_MAP_CTX_10 + 4][2] = 65025;
  costs_neg_entry->base_cost[1][0] = -1;
  costs_neg_entry->base_cost[NZ_MAP_CTX_0][0] = -1;
  SyncAcBaseCosts(costs_max_u16.get());
  SyncAcBaseCosts(costs_overflow.get());
  SyncAcBaseCosts(costs_single_overflow.get());
  SyncAcBaseCosts(costs_neg_entry.get());

  for (int txs = TX_4X4; txs < TX_SIZES_ALL; ++txs) {
    const TX_SIZE tx_size = static_cast<TX_SIZE>(txs);
    const int max_eob = get_txb_wide(tx_size) * get_txb_high(tx_size);
    std::vector<tran_low_t> qcoeff(max_eob);
    for (TX_TYPE tx_type : kTxTypes) {
      const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
      const int num_eobs =
          static_cast<int>(sizeof(kTestEobs) / sizeof(kTestEobs[0]));
      for (int ei = 0; ei <= num_eobs; ++ei) {
        const int eob = (ei < num_eobs) ? kTestEobs[ei] : max_eob;
        if (eob > max_eob) continue;
        std::fill(qcoeff.begin(), qcoeff.end(), 0);
        for (int c = 0; c < eob; ++c) {
          const int mag = (c % 7 == 0) ? 0 : ((c % 5 == 0) ? 23 : (c & 3));
          qcoeff[scan[c]] = (c & 1) ? -mag : mag;
        }
        const int dc_ctx = txs % DC_SIGN_CONTEXTS;
        VerifyCase(qcoeff.data(), tx_size, tx_type, dc_ctx, costs_max_u16.get(),
                   eob, 0, "max_u16");
        VerifyCase(qcoeff.data(), tx_size, tx_type, dc_ctx,
                   costs_overflow.get(), eob, 100, "overflow_all");
        VerifyCase(qcoeff.data(), tx_size, tx_type, dc_ctx,
                   costs_single_overflow.get(), eob, 100, "overflow_single");
        VerifyCase(qcoeff.data(), tx_size, tx_type, dc_ctx,
                   costs_neg_entry.get(), eob, 100, "neg_entry");
        VerifyCase(qcoeff.data(), tx_size, tx_type, dc_ctx, costs_normal.get(),
                   eob, -100000, "neg_cost_large");
        qcoeff[scan[eob - 1]] = 0;
        std::vector<tran_low_t> qcoeff_zero(max_eob, 0);
        VerifyCase(qcoeff_zero.data(), tx_size, tx_type, dc_ctx,
                   costs_zero.get(), eob, -1, "neg_cost_exact_minus1");
        VerifyCase(qcoeff.data(), tx_size, tx_type, dc_ctx, costs_normal.get(),
                   eob, -1, "neg_cost_minus1");
        if (HasFatalFailure()) return;
      }
    }
  }
}

TEST_P(EncodeTxbCostCoeffsTest, DISABLED_Speed) {
  const CostCoeffsTxbFunc test_func = GetParam();
  static constexpr TX_TYPE kTxTypes[] = { DCT_DCT, IDTX, V_DCT, H_DCT };
  static constexpr int kNumPoolBlocks = 64;
  static constexpr int kScheduleSize = 4096;
  static constexpr int kScheduleMask = kScheduleSize - 1;
  struct SpeedEntry {
    TX_TYPE tx_type;
    int eob;
    int offset;
  };
  LV_MAP_COEFF_COST costs;
  InitCoeffCosts(&costs);

  for (int txs = TX_4X4; txs < TX_SIZES_ALL; ++txs) {
    const TX_SIZE tx_size = static_cast<TX_SIZE>(txs);
    const int max_eob = get_txb_wide(tx_size) * get_txb_high(tx_size);
    const int num_tt =
        (get_txb_wide(tx_size) <= 16 && get_txb_high(tx_size) <= 16) ? 4 : 2;
    std::vector<tran_low_t> qcoeff_pool(
        static_cast<size_t>(kNumPoolBlocks) * max_eob, 0);
    std::vector<SpeedEntry> pool_entries(kNumPoolBlocks);
    std::vector<SpeedEntry> schedule(kScheduleSize);
    int64_t total_eob = 0;

    for (int b = 0; b < kNumPoolBlocks; ++b) {
      const TX_TYPE tx_type = kTxTypes[rnd_.Rand8() % num_tt];
      const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
      int eob;
      const int bucket = rnd_.Rand8() & 3;
      if (tx_size == TX_4X4 && bucket == 0) {
        eob = 4 + (rnd_.Rand8() % 6);
      } else if (tx_size == TX_4X4 && bucket == 1) {
        eob = 10 + (rnd_.Rand8() % 6);
      } else if (bucket <= 2) {
        const int lo = AOMMIN(16, max_eob);
        const int span = AOMMAX(1, (max_eob / 2) - lo + 1);
        eob = lo + (rnd_.Rand16() % span);
      } else {
        eob = (rnd_.Rand8() & 1) ? max_eob
                                 : AOMMAX(4, max_eob - (rnd_.Rand16() % 8));
      }
      eob = AOMMAX(4, AOMMIN(eob, max_eob));
      const int off = b * max_eob;
      tran_low_t *const qcoeff = qcoeff_pool.data() + off;
      const int dense = rnd_.Rand8() & 1;
      for (int c = 0; c < eob; ++c) {
        const uint8_t r = rnd_.Rand8();
        const int mag = dense ? static_cast<int>(r & 7)
                              : (((r & 3) == 0) ? 0 : static_cast<int>(r & 3));
        qcoeff[scan[c]] = (r & 16) ? -mag : mag;
      }
      if (qcoeff[scan[eob - 1]] == 0) qcoeff[scan[eob - 1]] = 1;
      pool_entries[b] = { tx_type, eob, off };
    }
    for (int s = 0; s < kScheduleSize; ++s) {
      schedule[s] = pool_entries[s % kNumPoolBlocks];
      total_eob += schedule[s].eob;
    }
    for (int s = kScheduleSize - 1; s > 0; --s) {
      const int swap_idx = rnd_.Rand16() % (s + 1);
      const SpeedEntry tmp = schedule[s];
      schedule[s] = schedule[swap_idx];
      schedule[swap_idx] = tmp;
    }

    const int avg_eob = AOMMAX(1, static_cast<int>(total_eob / kScheduleSize));
    const int iters = 20000000 / avg_eob;
    aom_usec_timer timer_ref, timer_opt;
    int sink = 0;
    aom_usec_timer_start(&timer_ref);
    for (int i = 0; i < iters; ++i) {
      const SpeedEntry &e = schedule[i & kScheduleMask];
      sink ^=
          av1_cost_coeffs_txb_coeffs_c(qcoeff_pool.data() + e.offset, tx_size,
                                       e.tx_type, 0, &costs, e.eob, 0);
    }
    aom_usec_timer_mark(&timer_ref);

    aom_usec_timer_start(&timer_opt);
    for (int i = 0; i < iters; ++i) {
      const SpeedEntry &e = schedule[i & kScheduleMask];
      sink ^= test_func(qcoeff_pool.data() + e.offset, tx_size, e.tx_type, 0,
                        &costs, e.eob, 0);
    }
    aom_usec_timer_mark(&timer_opt);
    const double t_ref =
        static_cast<double>(aom_usec_timer_elapsed(&timer_ref));
    const double t_opt =
        static_cast<double>(aom_usec_timer_elapsed(&timer_opt));
    printf(
        "cost_coeffs_txb_%2dx%2d: opt %7.1f ms, ref %7.1f ms gain %4.2fx "
        "(%d)\n",
        tx_size_wide[txs], tx_size_high[txs], t_opt / 1000.0, t_ref / 1000.0,
        t_ref / (t_opt > 0.0 ? t_opt : 1.0), sink & 1);
  }
}

INSTANTIATE_TEST_SUITE_P(C, EncodeTxbCostCoeffsTest,
                         ::testing::Values(av1_cost_coeffs_txb_coeffs_c));

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, EncodeTxbCostCoeffsTest,
                         ::testing::Values(av1_cost_coeffs_txb_coeffs_neon));
#endif
}  // namespace
