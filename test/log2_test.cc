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

#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "aom_ports/bitops.h"
#include "gtest/gtest.h"

TEST(Log2Test, GetMsb) {
  // Test small numbers exhaustively.
  for (unsigned int n = 1; n < 10000; n++) {
    EXPECT_EQ(get_msb(n), static_cast<int>(floor(log2(n))));
  }

  // Test every power of 2 and the two adjacent numbers.
  for (int exponent = 2; exponent < 32; exponent++) {
    const unsigned int power_of_2 = 1U << exponent;
    EXPECT_EQ(get_msb(power_of_2 - 1), exponent - 1);
    EXPECT_EQ(get_msb(power_of_2), exponent);
    EXPECT_EQ(get_msb(power_of_2 + 1), exponent);
  }
}

TEST(Log2Test, AomCeilLog2) {
  // Test small numbers exhaustively.
  EXPECT_EQ(aom_ceil_log2(0), 0);
  for (int n = 1; n < 10000; n++) {
    EXPECT_EQ(aom_ceil_log2(n), static_cast<int>(ceil(log2(n))));
  }

  // Test every power of 2 and the two adjacent numbers.
  for (int exponent = 2; exponent < 31; exponent++) {
    const int power_of_2 = 1 << exponent;
    EXPECT_EQ(aom_ceil_log2(power_of_2 - 1), exponent);
    EXPECT_EQ(aom_ceil_log2(power_of_2), exponent);
    EXPECT_EQ(aom_ceil_log2(power_of_2 + 1), exponent + 1);
  }

  // INT_MAX = 2^31 - 1
  EXPECT_EQ(aom_ceil_log2(INT_MAX), 31);
}

TEST(Log2Test, AomCtz) {
  for (int bit = 0; bit < 32; ++bit) {
    const uint32_t v = 1u << bit;
    EXPECT_EQ(aom_ctz(v), bit);
    EXPECT_EQ(aom_ctz(v | (1u << 31)), bit);
    EXPECT_EQ(aom_ctz((UINT32_MAX >> bit) << bit), bit);
  }
}

TEST(Log2Test, AomCtzll) {
  for (int bit = 0; bit < 64; ++bit) {
    const uint64_t v = 1ULL << bit;
    EXPECT_EQ(aom_ctzll(v), bit);
    EXPECT_EQ(aom_ctzll(v | (1ULL << 63)), bit);
    EXPECT_EQ(aom_ctzll((UINT64_MAX >> bit) << bit), bit);
  }
}
