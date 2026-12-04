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

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "test/register_state_check.h"
#include "test/function_equivalence_test.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_ports/aom_timer.h"
#include "av1/common/enums.h"

using libaom_test::FunctionEquivalenceTest;

namespace {

template <typename F, typename T>
class UpsampleTest : public FunctionEquivalenceTest<F> {
 protected:
  static const int kIterations = 1000000;
  static const int kMinEdge = 4;
  static const int kMaxEdge = 16;
  static const int kBufSize = 2 * 64 + 32;
  static const int kOffset = 16;

  ~UpsampleTest() override = default;

  virtual void Execute(T *edge_tst) = 0;

  void Common() {
    edge_ref_ = &edge_ref_data_[kOffset];
    edge_tst_ = &edge_tst_data_[kOffset];

    Execute(edge_tst_);

    const int max_idx = (size_ - 1) * 2;
    for (int r = -2; r <= max_idx; ++r) {
      ASSERT_EQ(edge_ref_[r], edge_tst_[r]);
    }
  }

  T edge_ref_data_[kBufSize];
  T edge_tst_data_[kBufSize];

  T *edge_ref_;
  T *edge_tst_;

  int size_;
};

using UP8B = void (*)(uint8_t *p, int size);
using TestFuncs = libaom_test::FuncParam<UP8B>;

class UpsampleTest8B : public UpsampleTest<UP8B, uint8_t> {
 protected:
  void Execute(uint8_t *edge_tst) override {
    params_.ref_func(edge_ref_, size_);
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst, size_));
  }
};

TEST_P(UpsampleTest8B, RandomValues) {
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    size_ = 4 * (this->rng_(4) + 1);

    int i, pix = 0;
    for (i = 0; i < kOffset + size_; ++i) {
      pix = rng_.Rand8();
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = edge_ref_data_[i];
    }

    // Extend final sample
    while (i < kBufSize) {
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
      i++;
    }

    Common();
  }
}

TEST_P(UpsampleTest8B, DISABLED_Speed) {
  const int test_count = 10000000;
  size_ = kMaxEdge;
  for (int i = 0; i < kOffset + size_; ++i) {
    edge_tst_data_[i] = rng_.Rand8();
  }
  edge_tst_ = &edge_tst_data_[kOffset];
  for (int iter = 0; iter < test_count; ++iter) {
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst_, size_));
  }
}

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, UpsampleTest8B,
    ::testing::Values(TestFuncs(av1_upsample_intra_edge_c,
                                av1_upsample_intra_edge_neon)));
#endif  // HAVE_NEON

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(UpsampleTest8B);

template <typename F, typename T>
class FilterEdgeTest : public FunctionEquivalenceTest<F> {
 protected:
  static const int kIterations = 1000000;
  static const int kMaxEdge = 2 * 64;
  static const int kBufSize = kMaxEdge + 32;
  static const int kOffset = 15;

  ~FilterEdgeTest() override = default;

  virtual void Execute(T *edge_tst) = 0;

  void Common() {
    edge_ref_ = &edge_ref_data_[kOffset];
    edge_tst_ = &edge_tst_data_[kOffset];

    Execute(edge_tst_);

    for (int r = 0; r < size_; ++r) {
      ASSERT_EQ(edge_ref_[r], edge_tst_[r]);
    }
  }

  T edge_ref_data_[kBufSize];
  T edge_tst_data_[kBufSize];

  T *edge_ref_;
  T *edge_tst_;

  int size_;
  int strength_;
};

using FE8B = void (*)(uint8_t *p, int size, int strength);
using FilterEdgeTestFuncs = libaom_test::FuncParam<FE8B>;

class FilterEdgeTest8B : public FilterEdgeTest<FE8B, uint8_t> {
 protected:
  void Execute(uint8_t *edge_tst) override {
    params_.ref_func(edge_ref_, size_, strength_);
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst, size_, strength_));
  }
};

TEST_P(FilterEdgeTest8B, RandomValues) {
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    strength_ = this->rng_(4);
    size_ = 4 * (this->rng_(128 / 4) + 1) + 1;

    int i, pix = 0;
    for (i = 0; i < kOffset + size_; ++i) {
      pix = rng_.Rand8();
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
    }

    Common();
  }
}

TEST_P(FilterEdgeTest8B, AllSizes) {
  for (int sz = 1; sz <= kMaxEdge + 1; ++sz) {
    size_ = sz;
    for (int strength = 0; strength <= 3; ++strength) {
      strength_ = strength;
      for (int iter = 0; iter < 8 && !HasFatalFailure(); ++iter) {
        for (int i = 0; i < kBufSize; ++i) {
          const uint8_t pix = rng_.Rand8();
          edge_ref_data_[i] = pix;
          edge_tst_data_[i] = pix;
        }
        Common();
#if HAVE_NEON
        if (params_.tst_func == av1_filter_intra_edge_neon) {
          for (int i = 0; i < kOffset; ++i) {
            ASSERT_EQ(edge_ref_data_[i], edge_tst_data_[i]);
          }
          for (int i = size_; i < kBufSize - kOffset; ++i) {
            ASSERT_EQ(edge_ref_[i], edge_tst_[i]);
          }
        }
#endif  // HAVE_NEON
      }
    }
  }
}

TEST_P(FilterEdgeTest8B, DISABLED_Speed) {
  const int test_count = 10000000;
  size_ = kMaxEdge;
  strength_ = 1;
  for (int i = 0; i < kOffset + size_; ++i) {
    edge_tst_data_[i] = rng_.Rand8();
  }
  edge_tst_ = &edge_tst_data_[kOffset];
  for (int iter = 0; iter < test_count; ++iter) {
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst_, size_, strength_));
    // iterate over filter strengths (1,2,3)
    strength_ = strength_ == 3 ? 1 : strength_ + 1;
  }
}

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, FilterEdgeTest8B,
    ::testing::Values(FilterEdgeTestFuncs(av1_filter_intra_edge_c,
                                          av1_filter_intra_edge_neon)));
#endif  // HAVE_NEON

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FilterEdgeTest8B);

using FEFrom8B = void (*)(uint8_t *dst, const uint8_t *src, uint8_t corner,
                          int len, int strength);
using FilterEdgeFromTestFuncs = libaom_test::FuncParam<FEFrom8B>;

class FilterEdgeFromTest8B : public FunctionEquivalenceTest<FEFrom8B> {
 protected:
  static const int kMaxLen = 128;
  static const int kPad = 32;
  static const int kBufSize = kMaxLen + 2 * kPad;

  void RunInput(int len, int strength, int dst_off, int src_off, bool in_place,
                uint8_t corner, const uint8_t *input) {
    const uint8_t dst_canary = static_cast<uint8_t>(corner ^ 0xA5);
    const uint8_t src_canary =
        static_cast<uint8_t>((len > 0 ? input[len - 1] : corner) ^ 0x5A);
    uint8_t src_buf[kBufSize];
    uint8_t ref_buf[kBufSize];
    uint8_t c_from_buf[kBufSize];
    uint8_t tst_buf[kBufSize];
    memset(ref_buf, dst_canary, sizeof(ref_buf));
    memset(c_from_buf, dst_canary, sizeof(c_from_buf));
    memset(tst_buf, dst_canary, sizeof(tst_buf));
    memset(src_buf, src_canary, sizeof(src_buf));

    for (int i = 0; i < len; ++i) {
      const uint8_t v = input[i];
      src_buf[src_off + i] = v;
      ref_buf[dst_off + i] = v;
      if (in_place) {
        c_from_buf[dst_off + i] = v;
        tst_buf[dst_off + i] = v;
      }
    }

    // Compare against the independent av1_filter_intra_edge_c oracle so
    // fallback paths (strength == 0, len == 0, (len & 3) != 0) do not merely
    // self-compare _from_c.
    uint8_t *const ref_dst = ref_buf + dst_off;
    ref_dst[-1] = corner;
    if (strength && len > 0) {
      av1_filter_intra_edge_c(ref_dst - 1, len + 1, strength);
    }

    uint8_t *const c_from_dst = c_from_buf + dst_off;
    uint8_t *const tst_dst = tst_buf + dst_off;
    const uint8_t *const c_from_src =
        in_place ? c_from_dst : (src_buf + src_off);
    const uint8_t *const tst_src = in_place ? tst_dst : (src_buf + src_off);

    params_.ref_func(c_from_dst, c_from_src, corner, len, strength);
    API_REGISTER_STATE_CHECK(
        params_.tst_func(tst_dst, tst_src, corner, len, strength));

    for (int i = 0; i < kBufSize; ++i) {
      ASSERT_EQ(ref_buf[i], c_from_buf[i])
          << "ref_func mismatch at buf idx=" << i << " (dst_off=" << dst_off
          << ", len=" << len << ", strength=" << strength
          << ", in_place=" << in_place << ")";
      ASSERT_EQ(ref_buf[i], tst_buf[i])
          << "tst_func mismatch at buf idx=" << i << " (dst_off=" << dst_off
          << ", len=" << len << ", strength=" << strength
          << ", in_place=" << in_place << ")";
    }
    for (int i = 0; i < dst_off - 1; ++i) {
      ASSERT_EQ(dst_canary, tst_buf[i]);
    }
    for (int i = dst_off + len; i < kBufSize; ++i) {
      ASSERT_EQ(dst_canary, tst_buf[i]);
    }
  }

  void RunCase(int len, int strength, int dst_off, int src_off, bool in_place) {
    uint8_t input[kMaxLen];
    const uint8_t corner = rng_.Rand8();
    for (int i = 0; i < len; ++i) input[i] = rng_.Rand8();
    RunInput(len, strength, dst_off, src_off, in_place, corner, input);
  }
};

TEST_P(FilterEdgeFromTest8B, ExhaustiveLengths) {
  for (int len = 0; len <= kMaxLen && !HasFatalFailure(); ++len) {
    for (int strength = 0; strength <= 3 && !HasFatalFailure(); ++strength) {
      for (bool in_place : { false, true }) {
        if (HasFatalFailure()) break;
        const int dst_off = 16 + (len & 15);
        const int src_off = 16 + ((len + strength) & 15);
        RunCase(len, strength, dst_off, src_off, in_place);
      }
    }
  }
}

TEST_P(FilterEdgeFromTest8B, ExtremeValues) {
  static constexpr int kLens[] = { 0,  1,  3,  4,  8,  12, 16, 20,
                                   24, 28, 32, 36, 48, 64, 96, 128 };
  static constexpr uint8_t kCorners[7] = { 0x00, 0xFF, 0xFF, 0x00,
                                           0x00, 0xFF, 0xFF };
  uint8_t input[kMaxLen];
  for (int pat = 0; pat < 7 && !HasFatalFailure(); ++pat) {
    const uint8_t corner = kCorners[pat];
    for (int len : kLens) {
      for (int i = 0; i < len; ++i) {
        if (pat == 0 || pat == 6) {
          input[i] = 0x00;
        } else if (pat == 1) {
          input[i] = 0xFF;
        } else if (pat == 2) {
          input[i] = (i & 1) ? 0xFF : 0x00;
        } else if (pat == 3) {
          input[i] = (i & 1) ? 0x00 : 0xFF;
        } else if (pat == 4) {
          input[i] = (i < len / 2) ? 0x00 : 0xFF;
        } else {
          input[i] = (i < len / 2) ? 0xFF : 0x00;
        }
      }
      for (int strength = 0; strength <= 3 && !HasFatalFailure(); ++strength) {
        for (bool in_place : { false, true }) {
          if (HasFatalFailure()) break;
          const int dst_off = 16 + (pat & 15);
          const int src_off = 16 + ((len + pat) & 15);
          RunInput(len, strength, dst_off, src_off, in_place, corner, input);
        }
      }
    }
  }
}

TEST_P(FilterEdgeFromTest8B, RandomValues) {
  for (int iter = 0; iter < 50000 && !HasFatalFailure(); ++iter) {
    const int len = 4 * ((rng_.Rand8() >> 3) + 1);
    const int strength = rng_.Rand8() >> 6;
    const int dst_off = 16 + (rng_.Rand8() >> 4);
    const int src_off = 16 + (rng_.Rand8() >> 4);
    const bool in_place = (rng_.Rand8() >> 7) != 0;
    RunCase(len, strength, dst_off, src_off, in_place);
  }
}

TEST_P(FilterEdgeFromTest8B, DISABLED_Speed) {
  struct EdgeSpeedCase {
    int len;
    int strength;
    int src_off;
    uint8_t corner;
  };
  constexpr int kPoolSlots = 32;
  uint8_t src_pool[kPoolSlots][kBufSize];
  uint8_t dst_pool[kPoolSlots][kBufSize];
  for (int slot = 0; slot < kPoolSlots; ++slot) {
    for (int i = 0; i < kBufSize; ++i) src_pool[slot][i] = rng_.Rand8();
  }

  static constexpr int kLens[] = { 4, 8, 12, 16, 24, 32, 48, 64, 96, 128 };
  std::vector<EdgeSpeedCase> combos;
  for (int len : kLens) {
    for (int strength = 1; strength <= 3; ++strength) {
      combos.push_back({ len, strength, 16, 128 });
    }
  }
  constexpr int kScheduleSize = 4096;
  constexpr int kWarmupRounds = 8;
  constexpr int kRounds = 250;
  std::vector<EdgeSpeedCase> schedule(kScheduleSize);
  for (int i = 0; i < kScheduleSize; ++i) {
    schedule[i] = combos[static_cast<size_t>(i) % combos.size()];
    schedule[i].src_off = 16 + (rng_.Rand8() & 15);
    schedule[i].corner = rng_.Rand8();
  }
  for (int i = kScheduleSize - 1; i > 0; --i) {
    const int j =
        static_cast<int>(rng_.Rand16() % static_cast<uint16_t>(i + 1));
    std::swap(schedule[i], schedule[j]);
  }

  for (bool in_place : { false, true }) {
    const char *const mode_str = in_place ? "in_place" : "out_of_place";
    auto measure = [&](FEFrom8B fn) -> double {
      aom_usec_timer timer;
      uint32_t sum = 0;
      for (int round = 0; round < kWarmupRounds; ++round) {
        memcpy(dst_pool, src_pool, sizeof(dst_pool));
        for (int idx = 0; idx < kScheduleSize; ++idx) {
          const EdgeSpeedCase &c = schedule[static_cast<size_t>(idx)];
          const int slot = idx & (kPoolSlots - 1);
          uint8_t *const dst = dst_pool[slot] + 16;
          const uint8_t *const src =
              in_place ? dst : (src_pool[slot] + c.src_off);
          fn(dst, src, c.corner, c.len, c.strength);
        }
      }
      double total_us = 0.0;
      for (int round = 0; round < kRounds; ++round) {
        if (in_place) memcpy(dst_pool, src_pool, sizeof(dst_pool));
        aom_usec_timer_start(&timer);
        for (int idx = 0; idx < kScheduleSize; ++idx) {
          const EdgeSpeedCase &c = schedule[static_cast<size_t>(idx)];
          const int slot = idx & (kPoolSlots - 1);
          uint8_t *const dst = dst_pool[slot] + 16;
          const uint8_t *const src =
              in_place ? dst : (src_pool[slot] + c.src_off);
          fn(dst, src, c.corner, c.len, c.strength);
        }
        aom_usec_timer_mark(&timer);
        total_us += static_cast<double>(aom_usec_timer_elapsed(&timer));
        sum += dst_pool[round & (kPoolSlots - 1)][16] +
               dst_pool[round & (kPoolSlots - 1)][31];
      }
      const volatile uint32_t sink = sum;
      (void)sink;
      return total_us;
    };
    const double ref_us = measure(params_.ref_func);
    const double tst_us = measure(params_.tst_func);
    printf(
        "FilterEdgeFrom %s(4096x%d): from_c=%.1f us from_simd=%.1f us "
        "(%.2fx)\n",
        mode_str, kRounds, ref_us, tst_us, tst_us > 0.0 ? ref_us / tst_us : 0.);
  }
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, FilterEdgeFromTest8B,
                         ::testing::Values(FilterEdgeFromTestFuncs(
                             av1_filter_intra_edge_from_c,
                             av1_filter_intra_edge_from_sse2)));
#endif  // HAVE_SSE2

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FilterEdgeFromTest8B);

using UPFrom8B = void (*)(uint8_t *dst, const uint8_t *src, uint8_t corner,
                          int sz);
using UpsampleFromTestFuncs = libaom_test::FuncParam<UPFrom8B>;

class UpsampleFromTest8B : public FunctionEquivalenceTest<UPFrom8B> {
 protected:
  static const int kMaxSz = 16;
  static const int kPad = 32;
  static const int kBufSize = 2 * kMaxSz + 2 * kPad;

  void RunInput(int sz, int dst_off, int src_off, bool in_place, uint8_t corner,
                const uint8_t *input) {
    const uint8_t dst_canary = static_cast<uint8_t>(corner ^ 0x5A);
    const uint8_t src_canary = static_cast<uint8_t>(input[sz - 1] ^ 0xA5);
    uint8_t src_buf[kBufSize];
    uint8_t ref_buf[kBufSize];
    uint8_t c_from_buf[kBufSize];
    uint8_t tst_buf[kBufSize];
    memset(ref_buf, dst_canary, sizeof(ref_buf));
    memset(c_from_buf, dst_canary, sizeof(c_from_buf));
    memset(tst_buf, dst_canary, sizeof(tst_buf));
    memset(src_buf, src_canary, sizeof(src_buf));

    for (int i = 0; i < sz; ++i) {
      const uint8_t v = input[i];
      src_buf[src_off + i] = v;
      ref_buf[dst_off + i] = v;
      if (in_place) {
        c_from_buf[dst_off + i] = v;
        tst_buf[dst_off + i] = v;
      }
    }

    // Compare against the independent av1_upsample_intra_edge_c oracle so
    // non-{4, 8, 12, 16} fallback paths do not merely self-compare _from_c.
    uint8_t *const ref_dst = ref_buf + dst_off;
    ref_dst[-1] = corner;
    av1_upsample_intra_edge_c(ref_dst, sz);

    uint8_t *const c_from_dst = c_from_buf + dst_off;
    uint8_t *const tst_dst = tst_buf + dst_off;
    const uint8_t *const c_from_src =
        in_place ? c_from_dst : (src_buf + src_off);
    const uint8_t *const tst_src = in_place ? tst_dst : (src_buf + src_off);

    params_.ref_func(c_from_dst, c_from_src, corner, sz);
    API_REGISTER_STATE_CHECK(params_.tst_func(tst_dst, tst_src, corner, sz));

    for (int i = 0; i < kBufSize; ++i) {
      ASSERT_EQ(ref_buf[i], c_from_buf[i])
          << "ref_func mismatch at buf idx=" << i << " (dst_off=" << dst_off
          << ", sz=" << sz << ", in_place=" << in_place << ")";
      ASSERT_EQ(ref_buf[i], tst_buf[i])
          << "tst_func mismatch at buf idx=" << i << " (dst_off=" << dst_off
          << ", sz=" << sz << ", in_place=" << in_place << ")";
    }
    for (int i = 0; i < dst_off - 2; ++i) {
      ASSERT_EQ(dst_canary, tst_buf[i]);
    }
    for (int i = dst_off + 2 * sz - 1; i < kBufSize; ++i) {
      ASSERT_EQ(dst_canary, tst_buf[i]);
    }
  }

  void RunCase(int sz, int dst_off, int src_off, bool in_place) {
    uint8_t input[kMaxSz];
    const uint8_t corner = rng_.Rand8();
    for (int i = 0; i < sz; ++i) input[i] = rng_.Rand8();
    RunInput(sz, dst_off, src_off, in_place, corner, input);
  }
};

TEST_P(UpsampleFromTest8B, RandomValues) {
  for (int iter = 0; iter < 50000 && !HasFatalFailure(); ++iter) {
    const int sz = 4 * ((rng_.Rand8() >> 6) + 1);
    const int dst_off = 16 + (rng_.Rand8() >> 4);
    const int src_off = 16 + (rng_.Rand8() >> 4);
    const bool in_place = (rng_.Rand8() >> 7) != 0;
    RunCase(sz, dst_off, src_off, in_place);
  }
}

TEST_P(UpsampleFromTest8B, AllSizes) {
  for (int sz = 4; sz <= kMaxSz && !HasFatalFailure(); ++sz) {
    for (bool in_place : { false, true }) {
      if (HasFatalFailure()) break;
      RunCase(sz, 16 + (sz & 7), 16 + ((sz * 3) & 15), in_place);
    }
  }
}

TEST_P(UpsampleFromTest8B, ExtremeValues) {
  static constexpr uint8_t kCorners[8] = { 0x00, 0xFF, 0xFF, 0x00,
                                           0x00, 0xFF, 0x00, 0xFF };
  uint8_t input[kMaxSz];
  for (int pat = 0; pat < 8 && !HasFatalFailure(); ++pat) {
    const uint8_t corner = kCorners[pat];
    for (int sz = 4; sz <= kMaxSz && !HasFatalFailure(); ++sz) {
      for (int i = 0; i < sz; ++i) {
        if (pat == 0) {
          input[i] = 0x00;
        } else if (pat == 1) {
          input[i] = 0xFF;
        } else if (pat == 2) {
          input[i] = (i & 1) ? 0xFF : 0x00;
        } else if (pat == 3) {
          input[i] = (i & 1) ? 0x00 : 0xFF;
        } else if (pat == 4) {
          input[i] = (i < sz / 2) ? 0x00 : 0xFF;
        } else if (pat == 5) {
          input[i] = (i < sz / 2) ? 0xFF : 0x00;
        } else if (pat == 6) {
          input[i] = ((i & 3) == 1 || (i & 3) == 2) ? 0xFF : 0x00;
        } else {
          input[i] = ((i & 3) == 1 || (i & 3) == 2) ? 0x00 : 0xFF;
        }
      }
      for (bool in_place : { false, true }) {
        if (HasFatalFailure()) break;
        RunInput(sz, 16 + ((sz + pat) & 15), 16 + ((sz * 3 + pat) & 15),
                 in_place, corner, input);
      }
    }
  }
}

TEST_P(UpsampleFromTest8B, DISABLED_Speed) {
  struct UpsampleSpeedCase {
    int sz;
    int src_off;
    uint8_t corner;
  };
  constexpr int kPoolSlots = 32;
  uint8_t src_pool[kPoolSlots][kBufSize];
  uint8_t dst_pool[kPoolSlots][kBufSize];
  for (int slot = 0; slot < kPoolSlots; ++slot) {
    for (int i = 0; i < kBufSize; ++i) src_pool[slot][i] = rng_.Rand8();
  }

  static constexpr int kSizes[] = { 4, 8, 12, 16 };
  constexpr int kScheduleSize = 4096;
  constexpr int kWarmupRounds = 16;
  constexpr int kRounds = 500;
  std::vector<UpsampleSpeedCase> schedule(kScheduleSize);
  for (int i = 0; i < kScheduleSize; ++i) {
    schedule[i] = { kSizes[static_cast<size_t>(i) % 4],
                    16 + (rng_.Rand8() & 15), rng_.Rand8() };
  }
  for (int i = kScheduleSize - 1; i > 0; --i) {
    const int j =
        static_cast<int>(rng_.Rand16() % static_cast<uint16_t>(i + 1));
    std::swap(schedule[i], schedule[j]);
  }

  for (bool in_place : { false, true }) {
    const char *const mode_str = in_place ? "in_place" : "out_of_place";
    auto measure = [&](UPFrom8B fn) -> double {
      aom_usec_timer timer;
      uint32_t sum = 0;
      for (int round = 0; round < kWarmupRounds; ++round) {
        memcpy(dst_pool, src_pool, sizeof(dst_pool));
        for (int idx = 0; idx < kScheduleSize; ++idx) {
          const UpsampleSpeedCase &c = schedule[static_cast<size_t>(idx)];
          const int slot = idx & (kPoolSlots - 1);
          uint8_t *const dst = dst_pool[slot] + 16;
          const uint8_t *const src =
              in_place ? dst : (src_pool[slot] + c.src_off);
          fn(dst, src, c.corner, c.sz);
        }
      }
      double total_us = 0.0;
      for (int round = 0; round < kRounds; ++round) {
        if (in_place) memcpy(dst_pool, src_pool, sizeof(dst_pool));
        aom_usec_timer_start(&timer);
        for (int idx = 0; idx < kScheduleSize; ++idx) {
          const UpsampleSpeedCase &c = schedule[static_cast<size_t>(idx)];
          const int slot = idx & (kPoolSlots - 1);
          uint8_t *const dst = dst_pool[slot] + 16;
          const uint8_t *const src =
              in_place ? dst : (src_pool[slot] + c.src_off);
          fn(dst, src, c.corner, c.sz);
        }
        aom_usec_timer_mark(&timer);
        total_us += static_cast<double>(aom_usec_timer_elapsed(&timer));
        sum += dst_pool[round & (kPoolSlots - 1)][15] +
               dst_pool[round & (kPoolSlots - 1)][16];
      }
      const volatile uint32_t sink = sum;
      (void)sink;
      return total_us;
    };
    const double ref_us = measure(params_.ref_func);
    const double tst_us = measure(params_.tst_func);
    printf(
        "UpsampleFrom %s(4096x%d): from_c=%.1f us from_simd=%.1f us (%.2fx)\n",
        mode_str, kRounds, ref_us, tst_us, tst_us > 0.0 ? ref_us / tst_us : 0.);
  }
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, UpsampleFromTest8B,
                         ::testing::Values(UpsampleFromTestFuncs(
                             av1_upsample_intra_edge_from_c,
                             av1_upsample_intra_edge_from_sse2)));
#endif  // HAVE_SSE2

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(UpsampleFromTest8B);

#if CONFIG_AV1_HIGHBITDEPTH

using UPHB = void (*)(uint16_t *p, int size, int bd);
using TestFuncsHBD = libaom_test::FuncParam<UPHB>;

class UpsampleTestHB : public UpsampleTest<UPHB, uint16_t> {
 protected:
  void Execute(uint16_t *edge_tst) override {
    params_.ref_func(edge_ref_, size_, bit_depth_);
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst, size_, bit_depth_));
  }
  int bit_depth_;
};

TEST_P(UpsampleTestHB, RandomValues) {
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    switch (rng_(3)) {
      case 0: bit_depth_ = 8; break;
      case 1: bit_depth_ = 10; break;
      default: bit_depth_ = 12; break;
    }
    const int hi = 1 << bit_depth_;

    size_ = 4 * (this->rng_(4) + 1);

    int i, pix = 0;
    for (i = 0; i < kOffset + size_; ++i) {
      pix = rng_(hi);
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
    }

    // Extend final sample
    while (i < kBufSize) {
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
      i++;
    }

    Common();
  }
}

TEST_P(UpsampleTestHB, DISABLED_Speed) {
  const int test_count = 10000000;
  size_ = kMaxEdge;
  bit_depth_ = 12;
  const int hi = 1 << bit_depth_;
  for (int i = 0; i < kOffset + size_; ++i) {
    edge_tst_data_[i] = rng_(hi);
  }
  edge_tst_ = &edge_tst_data_[kOffset];
  for (int iter = 0; iter < test_count; ++iter) {
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst_, size_, bit_depth_));
  }
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, UpsampleTestHB,
    ::testing::Values(TestFuncsHBD(av1_highbd_upsample_intra_edge_c,
                                   av1_highbd_upsample_intra_edge_sse4_1)));
#endif  // HAVE_SSE4_1

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, UpsampleTestHB,
    ::testing::Values(TestFuncsHBD(av1_highbd_upsample_intra_edge_c,
                                   av1_highbd_upsample_intra_edge_neon)));
#endif  // HAVE_NEON

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(UpsampleTestHB);

using FEHB = void (*)(uint16_t *p, int size, int strength);
using FilterEdgeTestFuncsHBD = libaom_test::FuncParam<FEHB>;

class FilterEdgeTestHB : public FilterEdgeTest<FEHB, uint16_t> {
 protected:
  void Execute(uint16_t *edge_tst) override {
    params_.ref_func(edge_ref_, size_, strength_);
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst, size_, strength_));
  }
  int bit_depth_;
};

TEST_P(FilterEdgeTestHB, RandomValues) {
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    switch (rng_(3)) {
      case 0: bit_depth_ = 8; break;
      case 1: bit_depth_ = 10; break;
      default: bit_depth_ = 12; break;
    }
    const int hi = 1 << bit_depth_;
    strength_ = this->rng_(4);
    size_ = 4 * (this->rng_(128 / 4) + 1) + 1;

    int i, pix = 0;
    for (i = 0; i < kOffset + size_; ++i) {
      pix = rng_(hi);
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
    }

    Common();
  }
}

TEST_P(FilterEdgeTestHB, DISABLED_Speed) {
  const int test_count = 10000000;
  size_ = kMaxEdge;
  strength_ = 1;
  bit_depth_ = 12;
  const int hi = 1 << bit_depth_;
  for (int i = 0; i < kOffset + size_; ++i) {
    edge_tst_data_[i] = rng_(hi);
  }
  edge_tst_ = &edge_tst_data_[kOffset];
  for (int iter = 0; iter < test_count; ++iter) {
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst_, size_, strength_));
    // iterate over filter strengths (1,2,3)
    strength_ = strength_ == 3 ? 1 : strength_ + 1;
  }
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(SSE4_1, FilterEdgeTestHB,
                         ::testing::Values(FilterEdgeTestFuncsHBD(
                             av1_highbd_filter_intra_edge_c,
                             av1_highbd_filter_intra_edge_sse4_1)));
#endif  // HAVE_SSE4_1

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, FilterEdgeTestHB,
                         ::testing::Values(FilterEdgeTestFuncsHBD(
                             av1_highbd_filter_intra_edge_c,
                             av1_highbd_filter_intra_edge_neon)));
#endif  // HAVE_NEON

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FilterEdgeTestHB);

#endif  // CONFIG_AV1_HIGHBITDEPTH

}  // namespace
