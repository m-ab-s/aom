/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved.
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "av1/common/entropymv.h"
// encoder.h first: pyramid_me.h needs mcomp.h and speed_features.h, which
// only compile in the order encoder.h includes them.
#include "av1/encoder/encoder.h"
#include "av1/encoder/pyramid_me.h"
#include "aom_ports/aom_timer.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"

namespace {

using libaom_test::ACMRandom;

using PmeSadLoopKernelFunc =
    void (*)(const uint8_t *src, int src_stride, const uint8_t *ref,
             int ref_stride, int block_width, int block_height, int *best_sad,
             FULLPEL_MV *best_mv, int search_ref_stride, int search_area_width,
             int search_area_height, const PmeMvCost *mv_cost);

using PmeSadCalc8x8_16x16Func = void (*)(MvStats *best_b8, MvStats *best_b16,
                                         const uint8_t *src, int src_stride,
                                         const uint8_t *ref, int ref_stride,
                                         int_mv mv, int sad16x16_arr[16][8],
                                         int search_index, int skip_row,
                                         const PmeMvCost *mv_cost);

using PmeSadCalc32x32_64x64Func = void (*)(MvStats *best_32x32,
                                           MvStats *best_64x64, int_mv mv,
                                           const int sad16x16_arr[16][8],
                                           int search_index,
                                           const PmeMvCost *mv_cost);

// Buffers are kStride x kRows, large enough for a 64x64 block plus the search
// area and the columns the SIMD kernels read past the block.
constexpr int kStride = 256;
constexpr int kRows = 256;
constexpr int kBufSize = kStride * kRows;

// Position of the 16x16 blocks of a 64x64 block in the 8x8 / 16x16 kernel
// outputs, in raster order of the 16x16 blocks.
constexpr int kB16Offsets[16] = { 0, 1, 4,  5,  2,  3,  6,  7,
                                  8, 9, 12, 13, 10, 11, 14, 15 };

// Bytes the SIMD kernels may read past the last pixel the C version reads, on
// each row: of the reference and of the source in av1_pme_sad_loop_kernel(),
// and of the reference in av1_pme_sad_calc_8x8_16x16().
constexpr int kLoopRefReadSlack = 16;
constexpr int kLoopSrcReadSlack = 8;
constexpr int kCalc8x8RefReadSlack = 8;

// Sum of absolute differences, as ReferenceSAD() in sad_test.cc. With
// skip_rows set, only the even rows are summed and the result is doubled, as
// ReferenceSADSkip() in sad_test.cc.
int ReferenceSad(const uint8_t *src, int src_stride, const uint8_t *ref,
                 int ref_stride, int width, int height,
                 bool skip_rows = false) {
  int sad = 0;
  const int row_step = skip_rows ? 2 : 1;
  for (int h = 0; h < height; h += row_step) {
    for (int w = 0; w < width; ++w) {
      sad += abs(src[h * src_stride + w] - ref[h * ref_stride + w]);
    }
  }
  return skip_rows ? sad * 2 : sad;
}

// MV cost context with random cost tables.
class PmeMvCostContext {
 public:
  PmeMvCostContext()
      : joint_cost_(MV_JOINTS), row_cost_(MV_VALS), col_cost_(MV_VALS) {}

  // enable_cost clear gives MV_COST_NONE, i.e. a zero MV cost.
  void Init(ACMRandom *rnd, bool enable_cost, int sad_shift) {
    for (int &c : joint_cost_) c = rnd->PseudoUniform(1024);
    for (int &c : row_cost_) c = rnd->PseudoUniform(4096);
    for (int &c : col_cost_) c = rnd->PseudoUniform(4096);
    memset(&cost_, 0, sizeof(cost_));
    cost_.params.mv_cost_type = enable_cost ? MV_COST_ENTROPY : MV_COST_NONE;
    cost_.params.full_ref_mv.row = rnd->PseudoUniform(17) - 8;
    cost_.params.full_ref_mv.col = rnd->PseudoUniform(17) - 8;
    cost_.params.mvjcost = joint_cost_.data();
    cost_.params.mvcost[0] = row_cost_.data() + MV_MAX;
    cost_.params.mvcost[1] = col_cost_.data() + MV_MAX;
    cost_.params.sad_per_bit = 1 + rnd->PseudoUniform(128);
    cost_.origin.row = rnd->PseudoUniform(65) - 32;
    cost_.origin.col = rnd->PseudoUniform(65) - 32;
    cost_.sad_shift = sad_shift;
  }

  const PmeMvCost *get() const { return &cost_; }

  // MV cost of the candidate (mv_col, mv_row).
  int Cost(int mv_col, int mv_row) const {
    const FULLPEL_MV mv = { static_cast<int16_t>(mv_row),
                            static_cast<int16_t>(mv_col) };
    return cand_mv_cost(&cost_, mv);
  }

 private:
  std::vector<int> joint_cost_;
  std::vector<int> row_cost_;
  std::vector<int> col_cost_;
  PmeMvCost cost_;
};

// Pixel content of the test buffers.
enum DataType {
  kRandomData,       // Full-range random pixels.
  kLowContrastData,  // Pixels in [0, 3], so that SAD ties are frequent.
  kExtremeData,      // Source 255 and reference 0: largest possible SADs.
  kNearCapData,      // Block SADs around 65536, the 16-bit SIMD limit.
  kNumDataTypes
};

// Fills the source and reference buffers with pixels of the given type.
// block_pixels is the size of the block whose SADs kNearCapData targets.
void FillBuffers(ACMRandom *rnd, DataType type, std::vector<uint8_t> *src,
                 std::vector<uint8_t> *ref, int block_pixels = 64 * 64) {
  for (int i = 0; i < kBufSize; ++i) {
    switch (type) {
      case kNearCapData: {
        // The pixel difference averages 65536 / block_pixels.
        const int diff =
            65536 / block_pixels +
            (rnd->PseudoUniform(block_pixels) < 65536 % block_pixels) +
            rnd->PseudoUniform(5) - 2;
        (*src)[i] = 0;
        (*ref)[i] = static_cast<uint8_t>(clamp(diff, 0, 255));
        break;
      }
      case kRandomData:
        (*src)[i] = rnd->Rand8();
        (*ref)[i] = rnd->Rand8();
        break;
      case kLowContrastData:
        (*src)[i] = rnd->PseudoUniform(4);
        (*ref)[i] = rnd->PseudoUniform(4);
        break;
      default:
        (*src)[i] = 255;
        (*ref)[i] = 0;
        break;
    }
  }
}

// Returns whether two motion vectors are equal.
bool MvEqual(const FULLPEL_MV &a, const FULLPEL_MV &b) {
  return a.row == b.row && a.col == b.col;
}

bool MvEqual(const int_mv &a, const int_mv &b) { return a.as_int == b.as_int; }

// Returns the motion vector as an int_mv.
int_mv ToIntMv(FULLPEL_MV mv) {
  int_mv m;
  m.as_fullmv = mv;
  return m;
}

// Prints the run times of the C version and of the tested version.
void PrintSpeed(const char *name, int64_t c_time_us, int64_t test_time_us) {
  printf("%s: C %8.2f ms, tested %8.2f ms, %5.2fx\n", name, c_time_us / 1000.0,
         test_time_us / 1000.0,
         static_cast<double>(c_time_us) / std::max<int64_t>(test_time_us, 1));
}

//------------------------------------------------------------------------------
// av1_pme_sad_loop_kernel

// Full search of the search area, selecting the lowest (SAD << sad_shift) plus
// MV cost, the first in raster order on a tie. Updates *best_sad and *best_mv
// only on an improvement over the incoming *best_sad.
void ReferenceSadLoopKernel(const uint8_t *src, int src_stride,
                            const uint8_t *ref, int ref_stride, int bw, int bh,
                            int *best_sad, FULLPEL_MV *best_mv,
                            int ref_row_step, int area_w, int area_h,
                            const PmeMvCostContext &mv_cost) {
  const PmeMvCost *const c = mv_cost.get();
  for (int y = 0; y < area_h; ++y) {
    for (int x = 0; x < area_w; ++x) {
      const int sad = (ReferenceSad(src, src_stride, ref + y * ref_row_step + x,
                                    ref_stride, bw, bh)
                       << c->sad_shift) +
                      mv_cost.Cost(c->origin.col + x, c->origin.row + y);
      if (sad < *best_sad) {
        *best_sad = sad;
        best_mv->col = x;
        best_mv->row = y;
      }
    }
  }
}

class PmeSadLoopKernelTest
    : public ::testing::TestWithParam<PmeSadLoopKernelFunc> {
 public:
  PmeSadLoopKernelTest() : src_(kBufSize), ref_(kBufSize) {}

 protected:
  void SetUp() override {
    func_ = GetParam();
    rnd_.Reset(ACMRandom::DeterministicSeed());
  }

  // Runs one search of a bw x bh block over an area_w x area_h area, and
  // checks the result against ReferenceSadLoopKernel().
  void RunOne(int bw, int bh, int area_w, int area_h, DataType data_type,
              bool enable_cost, int sad_shift, bool finite_init_best) {
    FillBuffers(&rnd_, data_type, &src_, &ref_, bw * bh);
    mv_cost_.Init(&rnd_, enable_cost, sad_shift);

    // As pme_motion_search(): with sub-sampled rows the block strides are
    // doubled, while the search still advances one row at a time.
    const int src_stride = kStride << sad_shift;
    const int ref_stride = kStride << sad_shift;
    const int ref_row_step = kStride;

    int init_best_sad = INT_MAX;
    if (finite_init_best) {
      // Place the incoming best around the best of the search, so that both
      // the improving and the non-improving cases are covered.
      int search_best = INT_MAX;
      FULLPEL_MV unused_mv = { 0, 0 };
      ReferenceSadLoopKernel(src_.data(), src_stride, ref_.data(), ref_stride,
                             bw, bh, &search_best, &unused_mv, ref_row_step,
                             area_w, area_h, mv_cost_);
      const int range = 64;
      init_best_sad = search_best + rnd_.PseudoUniform(range) - range / 2;
    }
    const FULLPEL_MV init_mv = { -5, -7 };

    int ref_best_sad = init_best_sad;
    FULLPEL_MV ref_best_mv = init_mv;
    ReferenceSadLoopKernel(src_.data(), src_stride, ref_.data(), ref_stride, bw,
                           bh, &ref_best_sad, &ref_best_mv, ref_row_step,
                           area_w, area_h, mv_cost_);

    int best_sad = init_best_sad;
    FULLPEL_MV best_mv = init_mv;
    API_REGISTER_STATE_CHECK(func_(
        src_.data(), src_stride, ref_.data(), ref_stride, bw, bh, &best_sad,
        &best_mv, ref_row_step, area_w, area_h, mv_cost_.get()));

    ASSERT_EQ(ref_best_sad, best_sad)
        << "block " << bw << "x" << bh << ", area " << area_w << "x" << area_h
        << ", data " << data_type << ", cost " << enable_cost << ", sad_shift "
        << sad_shift << ", finite_init_best " << finite_init_best;
    ASSERT_TRUE(MvEqual(ref_best_mv, best_mv))
        << "block " << bw << "x" << bh << ", area " << area_w << "x" << area_h
        << ": expected (" << ref_best_mv.col << ", " << ref_best_mv.row
        << "), got (" << best_mv.col << ", " << best_mv.row << ")";
  }

  PmeSadLoopKernelFunc func_;
  ACMRandom rnd_;
  std::vector<uint8_t> src_;
  std::vector<uint8_t> ref_;
  PmeMvCostContext mv_cost_;
};

// Block widths with a dedicated SIMD path (4, 6, 8, 12, 16, 24, 32, 40, 48,
// 64) and some without (20, 56).
constexpr int kLoopBlockWidths[] = {
  4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64
};
constexpr int kLoopBlockHeights[] = { 1, 2, 4, 7, 8, 16, 32, 64 };

TEST_P(PmeSadLoopKernelTest, MatchesReference) {
  for (int bw : kLoopBlockWidths) {
    for (int bh : kLoopBlockHeights) {
      for (int trial = 0; trial < 8; ++trial) {
        // Widths that are not a multiple of 8 exercise the leftover columns.
        const int area_w = 1 + rnd_.PseudoUniform(48);
        const int area_h = 1 + rnd_.PseudoUniform(12);
        const DataType data_type =
            static_cast<DataType>(rnd_.PseudoUniform(kNumDataTypes));
        RunOne(bw, bh, area_w, area_h, data_type,
               /*enable_cost=*/rnd_.PseudoUniform(2),
               /*sad_shift=*/rnd_.PseudoUniform(2),
               /*finite_init_best=*/rnd_.PseudoUniform(2));
        if (HasFatalFailure()) return;
      }
    }
  }
}

TEST_P(PmeSadLoopKernelTest, AreaSizes) {
  constexpr int kAreaSizes[] = { 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64 };
  for (int bw : { 16, 32, 64 }) {
    for (int area_w : kAreaSizes) {
      for (int area_h : { 1, 2, 5 }) {
        for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
          RunOne(bw, /*bh=*/16, area_w, area_h, kRandomData, enable_cost,
                 /*sad_shift=*/0,
                 /*finite_init_best=*/false);
          if (HasFatalFailure()) return;
        }
      }
    }
  }
}

// SADs of 65535 and above saturate the 16-bit SIMD accumulators.
TEST_P(PmeSadLoopKernelTest, ExtremeValues) {
  for (int bw : kLoopBlockWidths) {
    for (int bh : { 16, 32, 64 }) {
      for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
        RunOne(bw, bh, /*area_w=*/21, /*area_h=*/3, kExtremeData, enable_cost,
               /*sad_shift=*/1,
               /*finite_init_best=*/false);
        if (HasFatalFailure()) return;
      }
    }
  }
}

// Some search positions have SADs above 65535 and others below, so a group of
// positions mixes capped and exact 16-bit SADs. With the MV cost on, a capped
// position can still win.
TEST_P(PmeSadLoopKernelTest, NearCapValues) {
  for (int bw : kLoopBlockWidths) {
    for (int bh : { 32, 64 }) {
      // Smaller blocks cannot reach a SAD of 65535.
      if (bw * bh * 255 < 65535) continue;
      for (int trial = 0; trial < 8; ++trial) {
        RunOne(bw, bh, /*area_w=*/21, /*area_h=*/3, kNearCapData,
               /*enable_cost=*/true, /*sad_shift=*/trial & 1,
               /*finite_init_best=*/false);
        if (HasFatalFailure()) return;
      }
    }
  }
}

// Each buffer ends right after the last byte the kernel may read, and the
// strides are odd, so that a memory checker such as AddressSanitizer reports
// any read past it.
TEST_P(PmeSadLoopKernelTest, TightBuffers) {
  for (int bw : kLoopBlockWidths) {
    for (int bh : { 1, 7, 16, 64 }) {
      for (int area_w : { 1, 7, 9, 21 }) {
        for (int area_h : { 1, 3 }) {
          const int src_stride =
              (bw + kLoopSrcReadSlack + rnd_.PseudoUniform(16)) | 1;
          const int ref_stride =
              (bw + area_w + kLoopRefReadSlack + rnd_.PseudoUniform(16)) | 1;
          std::vector<uint8_t> src((bh - 1) * src_stride + bw +
                                   kLoopSrcReadSlack);
          std::vector<uint8_t> ref((area_h - 1 + bh - 1) * ref_stride + area_w -
                                   1 + bw + kLoopRefReadSlack);
          for (uint8_t &p : src) p = rnd_.Rand8();
          for (uint8_t &p : ref) p = rnd_.Rand8();
          mv_cost_.Init(&rnd_, /*enable_cost=*/rnd_.PseudoUniform(2),
                        /*sad_shift=*/0);

          int ref_best_sad = INT_MAX;
          FULLPEL_MV ref_best_mv = { 0, 0 };
          ReferenceSadLoopKernel(src.data(), src_stride, ref.data(), ref_stride,
                                 bw, bh, &ref_best_sad, &ref_best_mv,
                                 ref_stride, area_w, area_h, mv_cost_);
          int best_sad = INT_MAX;
          FULLPEL_MV best_mv = { 0, 0 };
          API_REGISTER_STATE_CHECK(func_(
              src.data(), src_stride, ref.data(), ref_stride, bw, bh, &best_sad,
              &best_mv, ref_stride, area_w, area_h, mv_cost_.get()));
          ASSERT_EQ(ref_best_sad, best_sad)
              << "block " << bw << "x" << bh << ", area " << area_w << "x"
              << area_h << ", strides " << src_stride << " " << ref_stride;
          ASSERT_TRUE(MvEqual(ref_best_mv, best_mv))
              << "block " << bw << "x" << bh << ", area " << area_w << "x"
              << area_h;
        }
      }
    }
  }
}

TEST_P(PmeSadLoopKernelTest, DISABLED_Speed) {
  if (func_ == &av1_pme_sad_loop_kernel_c) GTEST_SKIP();
  constexpr int kBlockHeight = 32;
  constexpr int kAreaHeight = 16;
  const PmeSadLoopKernelFunc funcs[2] = { &av1_pme_sad_loop_kernel_c, func_ };
  // Area width 61 ends each row with a group of 5 positions.
  for (int area_w : { 64, 61 }) {
    for (int bw : { 4, 6, 8, 12, 16, 24, 32, 40, 48, 64 }) {
      for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
        FillBuffers(&rnd_, kRandomData, &src_, &ref_);
        mv_cost_.Init(&rnd_, enable_cost, /*sad_shift=*/0);
        // About the same number of pixels for every block width.
        const int num_iters = (1 << 22) / (bw * kBlockHeight);
        int64_t elapsed_us[2];
        for (int f = 0; f < 2; ++f) {
          aom_usec_timer timer;
          aom_usec_timer_start(&timer);
          for (int i = 0; i < num_iters; ++i) {
            int best_sad = INT_MAX;
            FULLPEL_MV best_mv = { 0, 0 };
            funcs[f](src_.data(), kStride, ref_.data(), kStride, bw,
                     kBlockHeight, &best_sad, &best_mv, kStride, area_w,
                     kAreaHeight, mv_cost_.get());
          }
          aom_usec_timer_mark(&timer);
          elapsed_us[f] = aom_usec_timer_elapsed(&timer);
        }
        char name[64];
        snprintf(name, sizeof(name), "block %2dx%d, area %dx%d, cost %d", bw,
                 kBlockHeight, area_w, kAreaHeight, enable_cost);
        PrintSpeed(name, elapsed_us[0], elapsed_us[1]);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(C, PmeSadLoopKernelTest,
                         ::testing::Values(&av1_pme_sad_loop_kernel_c));

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(AVX2, PmeSadLoopKernelTest,
                         ::testing::Values(&av1_pme_sad_loop_kernel_avx2));
#endif  // HAVE_AVX2

//------------------------------------------------------------------------------
// av1_pme_sad_calc_8x8_16x16

// Running bests of the 8x8 and 16x16 blocks of a 64x64 block.
struct SubBlockBests {
  MvStats b8[64];
  MvStats b16[16];
  int sad16x16[16][8];

  void Init() {
    for (int i = 0; i < 64; ++i) {
      b8[i].cost = INT_MAX;
      b8[i].mv.as_int = 0;
    }
    for (int i = 0; i < 16; ++i) {
      b16[i].cost = INT_MAX;
      b16[i].mv.as_int = 0;
      for (int j = 0; j < 8; ++j) sad16x16[i][j] = INT_MAX;
    }
  }
};

// For each of the search_index horizontal offsets, the SAD of every 8x8 and
// 16x16 block of the 64x64 block, plus the MV cost of (mv.col + offset,
// mv.row), updates the running bests. The 16x16 SADs, without MV cost, are
// stored in sad16x16[][offset].
void ReferenceSadCalc8x8_16x16(SubBlockBests *b, const uint8_t *src,
                               int src_stride, const uint8_t *ref,
                               int ref_stride, FULLPEL_MV mv, int search_index,
                               bool skip_row, const PmeMvCostContext &mv_cost) {
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 4; ++x) {
      const int pos = kB16Offsets[4 * y + x];
      for (int s = 0; s < search_index; ++s) {
        const int cost = mv_cost.Cost(mv.col + s, mv.row);
        const FULLPEL_MV this_mv = { mv.row, static_cast<int16_t>(mv.col + s) };
        int sad16 = 0;
        // 8x8 quadrants in the order top-left, top-right, bottom-left,
        // bottom-right.
        for (int k = 0; k < 4; ++k) {
          const int r = 16 * y + 8 * (k >> 1);
          const int c = 16 * x + 8 * (k & 1);
          const int sad8 = ReferenceSad(src + r * src_stride + c, src_stride,
                                        ref + r * ref_stride + c + s,
                                        ref_stride, 8, 8, skip_row);
          sad16 += sad8;
          if (sad8 + cost < b->b8[4 * pos + k].cost) {
            b->b8[4 * pos + k].cost = sad8 + cost;
            b->b8[4 * pos + k].mv.as_fullmv = this_mv;
          }
        }
        b->sad16x16[pos][s] = sad16;
        if (sad16 + cost < b->b16[pos].cost) {
          b->b16[pos].cost = sad16 + cost;
          b->b16[pos].mv.as_fullmv = this_mv;
        }
      }
    }
  }
}

class PmeSadCalc8x8_16x16Test
    : public ::testing::TestWithParam<PmeSadCalc8x8_16x16Func> {
 public:
  PmeSadCalc8x8_16x16Test() : src_(kBufSize), ref_(kBufSize) {}

 protected:
  void SetUp() override {
    func_ = GetParam();
    rnd_.Reset(ACMRandom::DeterministicSeed());
  }

  // Runs a sequence of calls over the search positions of a search area, as
  // post_pyramid_me() does, checking the running bests after each call. With
  // one_position set, each call searches a single position.
  void RunSearch(DataType data_type, bool skip_row, bool enable_cost,
                 bool one_position = false) {
    FillBuffers(&rnd_, data_type, &src_, &ref_);
    mv_cost_.Init(&rnd_, enable_cost, /*sad_shift=*/0);
    expected_.Init();
    actual_.Init();

    const FULLPEL_MV origin = {
      static_cast<int16_t>(rnd_.PseudoUniform(33) - 16),
      static_cast<int16_t>(rnd_.PseudoUniform(33) - 16)
    };
    for (int row = 0; row < 6; ++row) {
      for (int col = 0; col < 32; col += one_position ? 1 : 8) {
        // A partial group of offsets at the right edge of the search area.
        const int search_index = one_position ? 1
                                 : col < 24   ? 8
                                              : 1 + rnd_.PseudoUniform(8);
        const FULLPEL_MV mv = { static_cast<int16_t>(origin.row + row),
                                static_cast<int16_t>(origin.col + col) };
        uint8_t *const ref = ref_.data() + row * kStride + col;
        ReferenceSadCalc8x8_16x16(&expected_, src_.data(), kStride, ref,
                                  kStride, mv, search_index, skip_row,
                                  mv_cost_);
        API_REGISTER_STATE_CHECK(func_(actual_.b8, actual_.b16, src_.data(),
                                       kStride, ref, kStride, ToIntMv(mv),
                                       actual_.sad16x16, search_index, skip_row,
                                       mv_cost_.get()));
        Check(search_index, data_type, skip_row, enable_cost);
        if (HasFatalFailure()) return;
      }
    }
  }

  void Check(int search_index, DataType data_type, bool skip_row,
             bool enable_cost) {
    for (int i = 0; i < 64; ++i) {
      ASSERT_EQ(expected_.b8[i].cost, actual_.b8[i].cost)
          << "8x8 block " << i << ", data " << data_type << ", skip_row "
          << skip_row << ", cost " << enable_cost;
      ASSERT_TRUE(MvEqual(expected_.b8[i].mv, actual_.b8[i].mv))
          << "8x8 block " << i;
    }
    for (int i = 0; i < 16; ++i) {
      ASSERT_EQ(expected_.b16[i].cost, actual_.b16[i].cost)
          << "16x16 block " << i << ", data " << data_type << ", skip_row "
          << skip_row << ", cost " << enable_cost;
      ASSERT_TRUE(MvEqual(expected_.b16[i].mv, actual_.b16[i].mv))
          << "16x16 block " << i;
      // Only the first search_index entries are defined by the call.
      for (int s = 0; s < search_index; ++s) {
        ASSERT_EQ(expected_.sad16x16[i][s], actual_.sad16x16[i][s])
            << "16x16 block " << i << ", offset " << s;
      }
    }
  }

  PmeSadCalc8x8_16x16Func func_;
  ACMRandom rnd_;
  std::vector<uint8_t> src_;
  std::vector<uint8_t> ref_;
  PmeMvCostContext mv_cost_;
  SubBlockBests expected_;
  SubBlockBests actual_;
};

TEST_P(PmeSadCalc8x8_16x16Test, MatchesReference) {
  for (int data_type = 0; data_type < kNumDataTypes; ++data_type) {
    for (int skip_row = 0; skip_row <= 1; ++skip_row) {
      for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
        for (int trial = 0; trial < 4; ++trial) {
          RunSearch(static_cast<DataType>(data_type), skip_row, enable_cost);
          if (HasFatalFailure()) return;
        }
      }
    }
  }
}

// One position per call, as for a search area one position wide.
TEST_P(PmeSadCalc8x8_16x16Test, OnePosition) {
  for (int data_type = 0; data_type < kNumDataTypes; ++data_type) {
    for (int skip_row = 0; skip_row <= 1; ++skip_row) {
      for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
        RunSearch(static_cast<DataType>(data_type), skip_row, enable_cost,
                  /*one_position=*/true);
        if (HasFatalFailure()) return;
      }
    }
  }
}

// Each buffer ends right after the last byte the kernel may read, and the
// stride is odd, so that a memory checker such as AddressSanitizer reports any
// read past it.
TEST_P(PmeSadCalc8x8_16x16Test, TightBuffers) {
  for (int skip_row = 0; skip_row <= 1; ++skip_row) {
    for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
      for (int search_index = 1; search_index <= 8; ++search_index) {
        const int stride =
            (64 + 7 + kCalc8x8RefReadSlack + rnd_.PseudoUniform(16)) | 1;
        // With skip_row set, row 63 is not read.
        const int last_row = skip_row ? 62 : 63;
        std::vector<uint8_t> src(last_row * stride + 64);
        std::vector<uint8_t> ref(last_row * stride + search_index - 1 + 64 +
                                 kCalc8x8RefReadSlack);
        for (uint8_t &p : src) p = rnd_.Rand8();
        for (uint8_t &p : ref) p = rnd_.Rand8();
        mv_cost_.Init(&rnd_, enable_cost, /*sad_shift=*/0);
        expected_.Init();
        actual_.Init();
        const FULLPEL_MV mv = {
          static_cast<int16_t>(rnd_.PseudoUniform(33) - 16),
          static_cast<int16_t>(rnd_.PseudoUniform(33) - 16)
        };
        ReferenceSadCalc8x8_16x16(&expected_, src.data(), stride, ref.data(),
                                  stride, mv, search_index, skip_row, mv_cost_);
        API_REGISTER_STATE_CHECK(func_(actual_.b8, actual_.b16, src.data(),
                                       stride, ref.data(), stride, ToIntMv(mv),
                                       actual_.sad16x16, search_index, skip_row,
                                       mv_cost_.get()));
        Check(search_index, kRandomData, skip_row, enable_cost);
        if (HasFatalFailure()) return;
      }
    }
  }
}

TEST_P(PmeSadCalc8x8_16x16Test, DISABLED_Speed) {
  if (func_ == &av1_pme_sad_calc_8x8_16x16_c) GTEST_SKIP();
  constexpr int kNumIters = 50000;
  const PmeSadCalc8x8_16x16Func funcs[2] = { &av1_pme_sad_calc_8x8_16x16_c,
                                             func_ };
  FillBuffers(&rnd_, kRandomData, &src_, &ref_);
  for (int search_index : { 1, 8 }) {
    for (int skip_row = 0; skip_row <= 1; ++skip_row) {
      for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
        mv_cost_.Init(&rnd_, enable_cost, /*sad_shift=*/0);
        int64_t elapsed_us[2];
        for (int f = 0; f < 2; ++f) {
          SubBlockBests *const b = f == 0 ? &expected_ : &actual_;
          aom_usec_timer timer;
          aom_usec_timer_start(&timer);
          for (int i = 0; i < kNumIters; ++i) {
            b->Init();
            // One row of a search area of 32 positions, search_index
            // positions per call.
            for (int col = 0; col < 32; col += search_index) {
              const FULLPEL_MV mv = { 0, static_cast<int16_t>(col) };
              funcs[f](b->b8, b->b16, src_.data(), kStride, ref_.data() + col,
                       kStride, ToIntMv(mv), b->sad16x16, search_index,
                       skip_row, mv_cost_.get());
            }
          }
          aom_usec_timer_mark(&timer);
          elapsed_us[f] = aom_usec_timer_elapsed(&timer);
        }
        char name[64];
        snprintf(name, sizeof(name), "search_index %d, skip_row %d, cost %d",
                 search_index, skip_row, enable_cost);
        PrintSpeed(name, elapsed_us[0], elapsed_us[1]);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(C, PmeSadCalc8x8_16x16Test,
                         ::testing::Values(&av1_pme_sad_calc_8x8_16x16_c));

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(AVX2, PmeSadCalc8x8_16x16Test,
                         ::testing::Values(&av1_pme_sad_calc_8x8_16x16_avx2));
#endif  // HAVE_AVX2

//------------------------------------------------------------------------------
// av1_pme_sad_calc_32x32_64x64_core

// Running bests of the 32x32 and 64x64 blocks of a 64x64 block.
struct LargeBlockBests {
  MvStats b32[4];
  MvStats b64;

  void Init() {
    for (int i = 0; i < 4; ++i) {
      b32[i].cost = INT_MAX;
      b32[i].mv.as_int = 0;
    }
    b64.cost = INT_MAX;
    b64.mv.as_int = 0;
  }
};

// For each of the search_index horizontal offsets, the SAD of every 32x32
// block and of the 64x64 block, plus the MV cost of (mv.col + offset, mv.row),
// updates the running bests. The SADs are computed from the pixels, not from
// the 16x16 SADs the kernel sums.
void ReferenceSadCalc32x32_64x64(LargeBlockBests *b, const uint8_t *src,
                                 int src_stride, const uint8_t *ref,
                                 int ref_stride, FULLPEL_MV mv,
                                 int search_index,
                                 const PmeMvCostContext &mv_cost) {
  for (int s = 0; s < search_index; ++s) {
    const int cost = mv_cost.Cost(mv.col + s, mv.row);
    const FULLPEL_MV this_mv = { mv.row, static_cast<int16_t>(mv.col + s) };
    // 32x32 quadrants in the order top-left, top-right, bottom-left,
    // bottom-right.
    for (int q = 0; q < 4; ++q) {
      const int r = 32 * (q >> 1);
      const int c = 32 * (q & 1);
      const int sad32 =
          ReferenceSad(src + r * src_stride + c, src_stride,
                       ref + r * ref_stride + c + s, ref_stride, 32, 32);
      if (sad32 + cost < b->b32[q].cost) {
        b->b32[q].cost = sad32 + cost;
        b->b32[q].mv.as_fullmv = this_mv;
      }
    }
    const int sad64 =
        ReferenceSad(src, src_stride, ref + s, ref_stride, 64, 64);
    if (sad64 + cost < b->b64.cost) {
      b->b64.cost = sad64 + cost;
      b->b64.mv.as_fullmv = this_mv;
    }
  }
}

class PmeSadCalc32x32_64x64Test
    : public ::testing::TestWithParam<PmeSadCalc32x32_64x64Func> {
 public:
  PmeSadCalc32x32_64x64Test() : src_(kBufSize), ref_(kBufSize) {}

 protected:
  void SetUp() override {
    func_ = GetParam();
    rnd_.Reset(ACMRandom::DeterministicSeed());
  }

  // Fills sad16x16[][] with the 16x16 SADs of the 64x64 block at the
  // search_index offsets, in the layout av1_pme_sad_calc_8x8_16x16() writes.
  // The entries past search_index are not defined by that kernel and must not
  // change the result: they are set to INT_MAX, as init_post_pme_sb_stats()
  // leaves them, to negative values, or to random values.
  void Fill16x16Sads(const uint8_t *ref, int search_index,
                     int sad16x16[16][8]) {
    for (int y = 0; y < 4; ++y) {
      for (int x = 0; x < 4; ++x) {
        const int pos = kB16Offsets[4 * y + x];
        for (int s = 0; s < 8; ++s) {
          sad16x16[pos][s] =
              s < search_index
                  ? ReferenceSad(src_.data() + 16 * y * kStride + 16 * x,
                                 kStride, ref + 16 * y * kStride + 16 * x + s,
                                 kStride, 16, 16)
                  : UndefinedSad();
        }
      }
    }
  }

  int UndefinedSad() {
    switch (rnd_.PseudoUniform(3)) {
      case 0: return INT_MAX;
      case 1: return -1 - static_cast<int>(rnd_.Rand31() >> 1);
      default: return rnd_.PseudoUniform(65281);
    }
  }

  // Runs a sequence of calls over the search positions of a search area,
  // checking the running bests after each call.
  void RunSearch(DataType data_type, bool enable_cost) {
    FillBuffers(&rnd_, data_type, &src_, &ref_);
    mv_cost_.Init(&rnd_, enable_cost, /*sad_shift=*/0);
    expected_.Init();
    actual_.Init();

    const FULLPEL_MV origin = {
      static_cast<int16_t>(rnd_.PseudoUniform(33) - 16),
      static_cast<int16_t>(rnd_.PseudoUniform(33) - 16)
    };
    for (int row = 0; row < 6; ++row) {
      for (int col = 0; col < 32; col += 8) {
        const int search_index = col < 24 ? 8 : 1 + rnd_.PseudoUniform(8);
        const FULLPEL_MV mv = { static_cast<int16_t>(origin.row + row),
                                static_cast<int16_t>(origin.col + col) };
        const uint8_t *const ref = ref_.data() + row * kStride + col;
        int sad16x16[16][8];
        Fill16x16Sads(ref, search_index, sad16x16);

        ReferenceSadCalc32x32_64x64(&expected_, src_.data(), kStride, ref,
                                    kStride, mv, search_index, mv_cost_);
        API_REGISTER_STATE_CHECK(func_(actual_.b32, &actual_.b64, ToIntMv(mv),
                                       sad16x16, search_index, mv_cost_.get()));

        for (int q = 0; q < 4; ++q) {
          ASSERT_EQ(expected_.b32[q].cost, actual_.b32[q].cost)
              << "32x32 block " << q << ", data " << data_type << ", cost "
              << enable_cost << ", search_index " << search_index;
          ASSERT_TRUE(MvEqual(expected_.b32[q].mv, actual_.b32[q].mv))
              << "32x32 block " << q;
        }
        ASSERT_EQ(expected_.b64.cost, actual_.b64.cost)
            << "data " << data_type << ", cost " << enable_cost
            << ", search_index " << search_index;
        ASSERT_TRUE(MvEqual(expected_.b64.mv, actual_.b64.mv));
      }
    }
  }

  PmeSadCalc32x32_64x64Func func_;
  ACMRandom rnd_;
  std::vector<uint8_t> src_;
  std::vector<uint8_t> ref_;
  PmeMvCostContext mv_cost_;
  LargeBlockBests expected_;
  LargeBlockBests actual_;
};

TEST_P(PmeSadCalc32x32_64x64Test, MatchesReference) {
  for (int data_type = 0; data_type < kNumDataTypes; ++data_type) {
    for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
      for (int trial = 0; trial < 4; ++trial) {
        RunSearch(static_cast<DataType>(data_type), enable_cost);
        if (HasFatalFailure()) return;
      }
    }
  }
}

TEST_P(PmeSadCalc32x32_64x64Test, DISABLED_Speed) {
  if (func_ == &av1_pme_sad_calc_32x32_64x64_core_c) GTEST_SKIP();
  constexpr int kNumIters = 400000;
  constexpr int kGroups = 4;
  const PmeSadCalc32x32_64x64Func funcs[2] = {
    &av1_pme_sad_calc_32x32_64x64_core_c, func_
  };
  FillBuffers(&rnd_, kRandomData, &src_, &ref_);
  // The 16x16 SADs of 4 groups of 8 positions along a row.
  int sad16x16[kGroups][16][8];
  for (int g = 0; g < kGroups; ++g) {
    Fill16x16Sads(ref_.data() + 8 * g, /*search_index=*/8, sad16x16[g]);
  }
  for (int enable_cost = 0; enable_cost <= 1; ++enable_cost) {
    mv_cost_.Init(&rnd_, enable_cost, /*sad_shift=*/0);
    int64_t elapsed_us[2];
    for (int f = 0; f < 2; ++f) {
      LargeBlockBests *const b = f == 0 ? &expected_ : &actual_;
      aom_usec_timer timer;
      aom_usec_timer_start(&timer);
      for (int i = 0; i < kNumIters; ++i) {
        b->Init();
        // A search area of 6 rows of 32 positions, 8 positions per call, so
        // that most calls do not improve the running bests.
        for (int row = 0; row < 6; ++row) {
          for (int g = 0; g < kGroups; ++g) {
            const FULLPEL_MV mv = { static_cast<int16_t>(row),
                                    static_cast<int16_t>(8 * g) };
            funcs[f](b->b32, &b->b64, ToIntMv(mv), sad16x16[g],
                     /*search_index=*/8, mv_cost_.get());
          }
        }
      }
      aom_usec_timer_mark(&timer);
      elapsed_us[f] = aom_usec_timer_elapsed(&timer);
    }
    char name[64];
    snprintf(name, sizeof(name), "cost %d", enable_cost);
    PrintSpeed(name, elapsed_us[0], elapsed_us[1]);
  }
}

INSTANTIATE_TEST_SUITE_P(
    C, PmeSadCalc32x32_64x64Test,
    ::testing::Values(&av1_pme_sad_calc_32x32_64x64_core_c));

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(
    AVX2, PmeSadCalc32x32_64x64Test,
    ::testing::Values(&av1_pme_sad_calc_32x32_64x64_core_avx2));
#endif  // HAVE_AVX2

}  // namespace
