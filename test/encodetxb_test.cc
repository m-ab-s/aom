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

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
#include "av1/encoder/cost.h"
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

}  // namespace
