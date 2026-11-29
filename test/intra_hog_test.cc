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
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_mem/aom_mem.h"
#if CONFIG_AV1_HIGHBITDEPTH && HAVE_AVX2
#include "aom_ports/x86.h"
#endif  // CONFIG_AV1_HIGHBITDEPTH && HAVE_AVX2
#include "av1/common/blockd.h"
#include "av1/encoder/block.h"
#include "av1/encoder/intra_mode_search.h"
#include "av1/encoder/intra_mode_search_utils.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"

namespace {

using libaom_test::ACMRandom;

constexpr int kHogBins = 32;
constexpr int kFixPrecBits = 16;
constexpr float kHogTol = 1e-6f;

constexpr int32_t kHogThresholds[kHogBins] = {
  -1334015, -441798, -261605, -183158, -138560, -109331, -88359, -72303,
  -59392,   -48579,  -39272,  -30982,  -23445,  -16400,  -9715,  -3194,
  3227,     9748,    16433,   23478,   31015,   39305,   48611,  59425,
  72336,    88392,   109364,  138593,  183191,  261638,  441831, INT32_MAX
};

int RefGetHistBinIdx(int dx, int dy) {
  if (dy == 0) return 16;
  const int32_t ratio = (dy * (1 << kFixPrecBits)) / dx;
  for (int idx = 0; idx < kHogBins - 1; ++idx) {
    if (ratio <= kHogThresholds[idx]) return idx;
  }
  return kHogBins - 1;
}

template <typename Pixel>
void RefGenerateHog(const Pixel *src, int stride, int rows, int cols,
                    float *hist) {
  static constexpr int kSobelX[3][3] = { { -1, 0, 1 },
                                         { -2, 0, 2 },
                                         { -1, 0, 1 } };
  static constexpr int kSobelY[3][3] = { { -1, -2, -1 },
                                         { 0, 0, 0 },
                                         { 1, 2, 1 } };
  float total = 0.1f;
  for (int r = 1; r < rows - 1; ++r) {
    for (int c = 1; c < cols - 1; ++c) {
      int dx = 0;
      int dy = 0;
      for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
          const int val = src[(r + y) * stride + (c + x)];
          dx += kSobelX[y + 1][x + 1] * val;
          dy += kSobelY[y + 1][x + 1] * val;
        }
      }
      if (dx == 0 && dy == 0) continue;
      const int temp = std::abs(dx) + std::abs(dy);
      total += temp;
      if (dx == 0) {
        hist[0] += temp / 2;
        hist[kHogBins - 1] += temp / 2;
      } else {
        hist[RefGetHistBinIdx(dx, dy)] += temp;
      }
    }
  }
  for (int i = 0; i < kHogBins; ++i) hist[i] /= total;
}

enum class Pattern {
  kRandom = 0,
  kUniform,         // dx == 0 && dy == 0
  kHorizontalEdge,  // dx == 0, dy != 0
  kVerticalEdge,    // dx != 0, dy == 0
  kMaxChecker,      // alternating 0 and max_val
  kMaxDiagStep,     // maximum simultaneous |dx| and |dy|
  kGradientRamp,    // sweeps many dy/dx ratios across threshold boundaries
};

template <typename Pixel>
void FillPattern(Pixel *buf, int stride, int rows, int cols, int bd,
                 Pattern pat, ACMRandom *rnd) {
  const int max_val = (1 << bd) - 1;
  // Fill full stride including padding columns with sentinel noise to catch any
  // out-of-bounds column reads (such as cols < 3 priming).
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < stride; ++c) {
      buf[r * stride + c] = static_cast<Pixel>(rnd->Rand16() & max_val);
    }
  }
  const int const_val = rnd->Rand16() & max_val;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      int v = 0;
      switch (pat) {
        case Pattern::kRandom: v = rnd->Rand16() & max_val; break;
        case Pattern::kUniform: v = const_val; break;
        case Pattern::kHorizontalEdge: v = (r & 2) ? max_val : 0; break;
        case Pattern::kVerticalEdge: v = (c & 2) ? max_val : 0; break;
        case Pattern::kMaxChecker: v = ((r ^ c) & 1) ? max_val : 0; break;
        case Pattern::kMaxDiagStep: v = (r + c >= 3) ? max_val : 0; break;
        case Pattern::kGradientRamp:
          v = ((r * 37 + c * 13 + (r * c) * 3) * (1 << (bd - 8))) & max_val;
          break;
      }
      buf[r * stride + c] = static_cast<Pixel>(v);
    }
  }
}

void ExpectHogNear(const float *ref, const float *tst, int rows, int cols,
                   int stride, int bd) {
  for (int b = 0; b < kHogBins; ++b) {
    EXPECT_NEAR(ref[b], tst[b], kHogTol)
        << "bin=" << b << " rows=" << rows << " cols=" << cols
        << " stride=" << stride << " bd=" << bd;
  }
}

void ExpectGradInfoEq(const PixelLevelGradientInfo *ref,
                      const PixelLevelGradientInfo *tst, size_t count,
                      BLOCK_SIZE sb_size, PLANE_TYPE plane, int ss_x, int ss_y,
                      int stride, int bd) {
  for (size_t i = 0; i < count; ++i) {
    ASSERT_EQ(ref[i].abs_dx_abs_dy_sum, tst[i].abs_dx_abs_dy_sum)
        << "idx=" << i << " sb_size=" << sb_size << " plane=" << plane
        << " ss=(" << ss_x << "," << ss_y << ") stride=" << stride
        << " bd=" << bd;
    ASSERT_EQ(ref[i].hist_bin_idx, tst[i].hist_bin_idx)
        << "idx=" << i << " sb_size=" << sb_size << " plane=" << plane;
    ASSERT_EQ(ref[i].is_dx_zero, tst[i].is_dx_zero)
        << "idx=" << i << " sb_size=" << sb_size << " plane=" << plane;
  }
}

// Exercises the C Sobel sliding window and branchless binary search directly
// against an independent 3x3 Sobel + linear-scan oracle on all platforms,
// including cols == 1 with stride == 1 under ASan to verify no OOB column load.
TEST(IntraHogRefTest, LowbdGenerateHogMatchesTextbookOracle) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kDims[] = { 1, 2, 3, 4, 5, 7, 8, 16, 33 };
  constexpr Pattern kPatterns[] = {
    Pattern::kRandom,       Pattern::kUniform,    Pattern::kHorizontalEdge,
    Pattern::kVerticalEdge, Pattern::kMaxChecker, Pattern::kMaxDiagStep,
    Pattern::kGradientRamp,
  };

  for (int rows : kDims) {
    for (int cols : kDims) {
      for (int pad : { 0, 1, 13 }) {
        const int stride = cols + pad;
        // Exact-sized heap buffer so ASan catches any OOB read when cols < 3.
        std::vector<uint8_t> buf(static_cast<size_t>(rows * stride));
        for (Pattern pat : kPatterns) {
          FillPattern(buf.data(), stride, rows, cols, 8, pat, &rnd);
          float hist_ref[kHogBins] = { 0.0f };
          float hist_c[kHogBins] = { 0.0f };
          if (rows < 3 || cols < 3) {
            // Also verify non-zero initial bins are normalized identically.
            hist_ref[0] = hist_c[0] = 1.0f;
          }
          RefGenerateHog(buf.data(), stride, rows, cols, hist_ref);
          av1_lowbd_generate_hog_c(buf.data(), stride, rows, cols, hist_c);
          ExpectHogNear(hist_ref, hist_c, rows, cols, stride, 8);
        }
      }
    }
  }

  // Probe random 3x3 patches to cover diverse signed dy/dx ratios.
  uint8_t patch[9];
  for (int iter = 0; iter < 1000; ++iter) {
    for (int i = 0; i < 9; ++i) patch[i] = rnd.Rand8();
    float hist_ref[kHogBins] = { 0.0f };
    float hist_c[kHogBins] = { 0.0f };
    RefGenerateHog(patch, 3, 3, 3, hist_ref);
    av1_lowbd_generate_hog_c(patch, 3, 3, 3, hist_c);
    ExpectHogNear(hist_ref, hist_c, 3, 3, 3, 8);
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
TEST(IntraHogRefTest, HighbdGenerateHogMatchesTextbookOracle) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kDims[] = { 1, 2, 3, 4, 5, 8, 17 };
  constexpr Pattern kPatterns[] = {
    Pattern::kRandom,       Pattern::kUniform,    Pattern::kHorizontalEdge,
    Pattern::kVerticalEdge, Pattern::kMaxChecker, Pattern::kMaxDiagStep,
    Pattern::kGradientRamp,
  };

  for (int bd : { 8, 10, 12 }) {
    for (int rows : kDims) {
      for (int cols : kDims) {
        for (int pad : { 0, 7 }) {
          const int stride = cols + pad;
          std::vector<uint16_t> buf(static_cast<size_t>(rows * stride));
          for (Pattern pat : kPatterns) {
            FillPattern(buf.data(), stride, rows, cols, bd, pat, &rnd);
            float hist_ref[kHogBins] = { 0.0f };
            float hist_c[kHogBins] = { 0.0f };
            RefGenerateHog(buf.data(), stride, rows, cols, hist_ref);
            av1_highbd_generate_hog_c(CONVERT_TO_BYTEPTR(buf.data()), stride,
                                      rows, cols, hist_c);
            ExpectHogNear(hist_ref, hist_c, rows, cols, stride, bd);
          }
        }
      }
    }
  }

  // Explicitly probe every threshold boundary kHogThresholds[0..30] on C and
  // available SIMD implementations using 12-bit 3x3 patches where dx = +/-128
  // (via patch[5]=64 or patch[3]=64, leaving dy=0) and even dy values sweep
  // across each boundary (via patch[7]=dy/2 or patch[1]=-dy/2, leaving dx
  // unchanged).
#if HAVE_AVX2
  const bool has_avx2 = (x86_simd_caps() & HAS_AVX2) != 0;
#endif  // HAVE_AVX2
  for (int t = 0; t < kHogBins - 1; ++t) {
    for (int sign_dx : { 1, -1 }) {
      const int dx = sign_dx * 128;
      const int center_dy = static_cast<int>(
          (static_cast<int64_t>(kHogThresholds[t]) * dx) / (1 << kFixPrecBits));
      for (int delta = -2; delta <= 2; ++delta) {
        const int dy = center_dy + delta;
        if (std::abs(dy) > 8190 || (dy & 1) != 0) continue;
        uint16_t patch[9] = { 0 };
        if (dx > 0) {
          patch[5] = 64;  // dx = +128, dy += 0
        } else {
          patch[3] = 64;  // dx = -128, dy += 0
        }
        if (dy >= 0) {
          patch[7] = static_cast<uint16_t>(dy / 2);  // dy = +2 * patch[7]
        } else {
          patch[1] = static_cast<uint16_t>(-dy / 2);  // dy = -2 * patch[1]
        }
        float hist_ref[kHogBins] = { 0.0f };
        float hist_c[kHogBins] = { 0.0f };
        RefGenerateHog(patch, 3, 3, 3, hist_ref);
        av1_highbd_generate_hog_c(CONVERT_TO_BYTEPTR(patch), 3, 3, 3, hist_c);
        ExpectHogNear(hist_ref, hist_c, 3, 3, 3, 12);
#if HAVE_SSE2
        float hist_sse2[kHogBins] = { 0.0f };
        av1_highbd_generate_hog_sse2(CONVERT_TO_BYTEPTR(patch), 3, 3, 3,
                                     hist_sse2);
        ExpectHogNear(hist_ref, hist_sse2, 3, 3, 3, 12);
#endif  // HAVE_SSE2
#if HAVE_AVX2
        if (has_avx2) {
          float hist_avx2_3x3[kHogBins] = { 0.0f };
          API_REGISTER_STATE_CHECK(av1_highbd_generate_hog_avx2(
              CONVERT_TO_BYTEPTR(patch), 3, 3, 3, hist_avx2_3x3));
          ExpectHogNear(hist_ref, hist_avx2_3x3, 3, 3, 3, 12);

          // Embed at cols 0..2 and 8..10 so AVX2 enters both the 8-pixel and
          // 6-pixel loops with non-zero gradients (center at c=1 and c=9).
          uint16_t patch_3x16_avx2[3 * 16] = { 0 };
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
              patch_3x16_avx2[r * 16 + c] = patch[r * 3 + c];
              patch_3x16_avx2[r * 16 + 8 + c] = patch[r * 3 + c];
            }
          }
          float hist_ref_3x16_avx2[kHogBins] = { 0.0f };
          float hist_avx2_3x16[kHogBins] = { 0.0f };
          RefGenerateHog(patch_3x16_avx2, 16, 3, 16, hist_ref_3x16_avx2);
          API_REGISTER_STATE_CHECK(av1_highbd_generate_hog_avx2(
              CONVERT_TO_BYTEPTR(patch_3x16_avx2), 16, 3, 16, hist_avx2_3x16));
          ExpectHogNear(hist_ref_3x16_avx2, hist_avx2_3x16, 3, 16, 16, 12);
        }
#endif  // HAVE_AVX2
#if HAVE_NEON
        float hist_neon_3x3[kHogBins] = { 0.0f };
        av1_highbd_generate_hog_neon(CONVERT_TO_BYTEPTR(patch), 3, 3, 3,
                                     hist_neon_3x3);
        ExpectHogNear(hist_ref, hist_neon_3x3, 3, 3, 3, 12);

        // Embed the 3x3 patch in a 3x10 buffer (cols >= 10) so AArch64 NEON
        // enters the 8-pixel compute_8_bins_neon vector loop at c = 1.
        uint16_t patch_3x10[3 * 10] = { 0 };
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) patch_3x10[r * 10 + c] = patch[r * 3 + c];
        }
        float hist_ref_3x10[kHogBins] = { 0.0f };
        float hist_neon_3x10[kHogBins] = { 0.0f };
        RefGenerateHog(patch_3x10, 10, 3, 10, hist_ref_3x10);
        av1_highbd_generate_hog_neon(CONVERT_TO_BYTEPTR(patch_3x10), 10, 3, 10,
                                     hist_neon_3x10);
        ExpectHogNear(hist_ref_3x10, hist_neon_3x10, 3, 10, 10, 12);
#endif  // HAVE_NEON
      }
    }
  }
#if HAVE_AVX2
  // Probe threshold boundaries on the |dx| > 1609 64-bit AVX2 path (dx =
  // +/-2048 at 12-bit for thresholds where |dy| <= 8190).
  if (has_avx2) {
    for (int t = 0; t < kHogBins - 1; ++t) {
      for (int sign_dx : { 1, -1 }) {
        const int dx = sign_dx * 2048;
        const int center_dy =
            static_cast<int>((static_cast<int64_t>(kHogThresholds[t]) * dx) /
                             (1 << kFixPrecBits));
        for (int delta = -2; delta <= 2; ++delta) {
          const int dy = center_dy + delta;
          if (std::abs(dy) > 8190 || (dy & 1) != 0) continue;
          uint16_t patch_3x16[3 * 16] = { 0 };
          for (int col_off : { 0, 8 }) {
            if (dx > 0) {
              patch_3x16[1 * 16 + col_off + 2] = 1024;
            } else {
              patch_3x16[1 * 16 + col_off] = 1024;
            }
            if (dy >= 0) {
              patch_3x16[2 * 16 + col_off + 1] = static_cast<uint16_t>(dy / 2);
            } else {
              patch_3x16[0 * 16 + col_off + 1] = static_cast<uint16_t>(-dy / 2);
            }
          }
          float hist_ref[kHogBins] = { 0.0f };
          float hist_avx2[kHogBins] = { 0.0f };
          RefGenerateHog(patch_3x16, 16, 3, 16, hist_ref);
          API_REGISTER_STATE_CHECK(av1_highbd_generate_hog_avx2(
              CONVERT_TO_BYTEPTR(patch_3x16), 16, 3, 16, hist_avx2));
          EXPECT_EQ(std::memcmp(hist_ref, hist_avx2, sizeof(hist_ref)), 0);
        }
      }
    }
  }
#endif  // HAVE_AVX2
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

using GenerateHogFunc = void (*)(const uint8_t *src, int stride, int rows,
                                 int cols, float *hist);
using ComputeGradSbFunc = void (*)(MACROBLOCK *const x, BLOCK_SIZE sb_size,
                                   PLANE_TYPE plane);

class LowbdIntraHogSimdTest
    : public ::testing::TestWithParam<
          std::tuple<GenerateHogFunc, ComputeGradSbFunc>> {};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(LowbdIntraHogSimdTest);

TEST_P(LowbdIntraHogSimdTest, GenerateHogMatchesC) {
  const GenerateHogFunc test_fn = std::get<0>(GetParam());
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kDims[] = { 1, 2, 3, 4, 5, 7, 8, 16, 32, 33, 64 };
  constexpr Pattern kPatterns[] = {
    Pattern::kRandom,       Pattern::kUniform,    Pattern::kHorizontalEdge,
    Pattern::kVerticalEdge, Pattern::kMaxChecker, Pattern::kMaxDiagStep,
    Pattern::kGradientRamp,
  };

  for (int rows : kDims) {
    for (int cols : kDims) {
      for (int pad : { 0, 1, 19 }) {
        const int stride = cols + pad;
        std::vector<uint8_t> buf(static_cast<size_t>(rows * stride));
        for (Pattern pat : kPatterns) {
          FillPattern(buf.data(), stride, rows, cols, 8, pat, &rnd);
          float hist_ref[kHogBins] = { 0.0f };
          float hist_tst[kHogBins] = { 0.0f };
          av1_lowbd_generate_hog_c(buf.data(), stride, rows, cols, hist_ref);
          API_REGISTER_STATE_CHECK(
              test_fn(buf.data(), stride, rows, cols, hist_tst));
          ExpectHogNear(hist_ref, hist_tst, rows, cols, stride, 8);
        }
      }
    }
  }

  // Verify bit-exact equivalence with C for non-zero initial hist[].
  {
    constexpr int kDim = 64;
    std::vector<uint8_t> buf(kDim * kDim);
    FillPattern(buf.data(), kDim, kDim, kDim, 8, Pattern::kGradientRamp, &rnd);
    float hist_ref[kHogBins];
    float hist_tst[kHogBins];
    for (int b = 0; b < kHogBins; ++b) {
      hist_ref[b] = hist_tst[b] = 500.0f * (b + 1);
    }
    av1_lowbd_generate_hog_c(buf.data(), kDim, kDim, kDim, hist_ref);
    API_REGISTER_STATE_CHECK(test_fn(buf.data(), kDim, kDim, kDim, hist_tst));
    EXPECT_EQ(std::memcmp(hist_ref, hist_tst, sizeof(hist_ref)), 0);
  }
}

TEST_P(LowbdIntraHogSimdTest, ComputeGradientInfoSbMatchesC) {
  const ComputeGradSbFunc test_fn = std::get<1>(GetParam());
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr BLOCK_SIZE kSbSizes[] = { BLOCK_4X4,   BLOCK_4X8,   BLOCK_8X4,
                                      BLOCK_16X16, BLOCK_64X64, BLOCK_128X128 };
  constexpr Pattern kPatterns[] = {
    Pattern::kRandom,       Pattern::kUniform,    Pattern::kHorizontalEdge,
    Pattern::kVerticalEdge, Pattern::kMaxChecker, Pattern::kMaxDiagStep,
    Pattern::kGradientRamp,
  };

  const size_t grad_count = PLANE_TYPES * MAX_SB_SQUARE;
  std::vector<PixelLevelGradientInfo> grad_ref(grad_count);
  std::vector<PixelLevelGradientInfo> grad_tst(grad_count);

  for (BLOCK_SIZE sb_size : kSbSizes) {
    for (PLANE_TYPE plane : { PLANE_TYPE_Y, PLANE_TYPE_UV }) {
      for (int ss_x : { 0, 1 }) {
        for (int ss_y : { 0, 1 }) {
          if (plane == PLANE_TYPE_Y && (ss_x != 0 || ss_y != 0)) continue;
          const int sb_h = block_size_high[sb_size] >> ss_y;
          const int sb_w = block_size_wide[sb_size] >> ss_x;
          for (int pad : { 0, 17 }) {
            const int stride = sb_w + pad;
            std::vector<uint8_t> buf(static_cast<size_t>(sb_h * stride));
            for (Pattern pat : kPatterns) {
              FillPattern(buf.data(), stride, sb_h, sb_w, 8, pat, &rnd);
              const PixelLevelGradientInfo kCanary = { 0x5a5a, 0x5a, true };
              std::fill(grad_ref.begin(), grad_ref.end(), kCanary);
              std::fill(grad_tst.begin(), grad_tst.end(), kCanary);

              auto x = std::make_unique<MACROBLOCK>();
              memset(x.get(), 0, sizeof(*x));
              x->plane[plane].src.buf = buf.data();
              x->plane[plane].src.stride = stride;
              x->e_mbd.plane[plane].subsampling_x = ss_x;
              x->e_mbd.plane[plane].subsampling_y = ss_y;

              x->pixel_gradient_info = grad_ref.data();
              av1_lowbd_compute_gradient_info_sb_c(x.get(), sb_size, plane);

              x->pixel_gradient_info = grad_tst.data();
              API_REGISTER_STATE_CHECK(test_fn(x.get(), sb_size, plane));

              ExpectGradInfoEq(grad_ref.data(), grad_tst.data(), grad_count,
                               sb_size, plane, ss_x, ss_y, stride, 8);
            }
          }
        }
      }
    }
  }
}

// Constructs an 8-bit 3x3 patch with exact target Sobel gradient (dx, dy).
bool MakeLowbdSobelPatch(int dx, int dy, uint8_t patch[9]) {
  const int u_min = std::max(-255, (dx + dy) / 2 - 510);
  const int u_max = std::min(255, (dx + dy) / 2 + 510);
  const int v_min = std::max(-255, (dx - dy) / 2 - 510);
  const int v_max = std::min(255, (dx - dy) / 2 + 510);
  for (int u = u_min; u <= u_max; ++u) {
    for (int v = v_min; v <= v_max; ++v) {
      const int rx = dx - (u + v);
      const int ry = dy - (u - v);
      if ((rx & 1) == 0 && (ry & 1) == 0 && std::abs(rx) <= 510 &&
          std::abs(ry) <= 510) {
        const int hx = rx / 2;
        const int hy = ry / 2;
        patch[0] = static_cast<uint8_t>(u >= 0 ? 0 : -u);
        patch[8] = static_cast<uint8_t>(u >= 0 ? u : 0);
        patch[6] = static_cast<uint8_t>(v >= 0 ? 0 : -v);
        patch[2] = static_cast<uint8_t>(v >= 0 ? v : 0);
        patch[3] = static_cast<uint8_t>(hx >= 0 ? 0 : -hx);
        patch[5] = static_cast<uint8_t>(hx >= 0 ? hx : 0);
        patch[1] = static_cast<uint8_t>(hy >= 0 ? 0 : -hy);
        patch[7] = static_cast<uint8_t>(hy >= 0 ? hy : 0);
        patch[4] = 0;
        return true;
      }
    }
  }
  return false;
}

TEST_P(LowbdIntraHogSimdTest, ThresholdTiesAndExtremeGradients) {
  const GenerateHogFunc hog_fn = std::get<0>(GetParam());
  const ComputeGradSbFunc grad_fn = std::get<1>(GetParam());
  struct GradCase {
    int dx;
    int dy;
    int expected_bin;
  };
  // Tightest achievable 8-bit Sobel C-truncation tie pairs straddling
  // thresholds k = 0 (-1334015), 15 (-3194), 16 (3227), and 30 (441831) for
  // both signs of dx, plus extreme near-vertical/horizontal/zero gradients.
  static constexpr GradCase kCases[] = {
    { 28, -570, 0 },  { -28, 570, 0 },    { 31, -631, 1 },  { -31, 631, 1 },
    { 595, -29, 15 }, { -595, 29, 15 },   { 513, -25, 16 }, { -513, 25, 16 },
    { 467, 23, 16 },  { -467, -23, 16 },  { 873, 43, 17 },  { -873, -43, 17 },
    { 116, 782, 30 }, { -116, -782, 30 }, { 31, 209, 31 },  { -31, -209, 31 },
    { 1, 1019, 31 },  { -1, 1019, 0 },    { 1, -1019, 0 },  { -1, -1019, 31 },
    { 2, 1020, 31 },  { -2, 1020, 0 },    { 2, -1020, 0 },  { -2, -1020, 31 },
    { 0, 1020, 32 },  { 0, -1020, 32 },   { 1020, 0, 16 },  { -1020, 0, 16 },
  };

  constexpr int kSbW = 16;
  constexpr int kSbH = 16;
  const size_t grad_count = PLANE_TYPES * MAX_SB_SQUARE;
  std::vector<PixelLevelGradientInfo> grad_ref(grad_count);
  std::vector<PixelLevelGradientInfo> grad_tst(grad_count);
  auto x = std::make_unique<MACROBLOCK>();

  for (const GradCase &tc : kCases) {
    uint8_t patch[9];
    ASSERT_TRUE(MakeLowbdSobelPatch(tc.dx, tc.dy, patch))
        << "dx=" << tc.dx << " dy=" << tc.dy;
    if (tc.dx != 0) {
      ASSERT_EQ(RefGetHistBinIdx(tc.dx, tc.dy), tc.expected_bin);
    }
    // Test low vector half (col 1), high vector half (col 5), and scalar tail
    // (col 9) within a 16x16 block.
    for (int target_col : { 1, 5, 9 }) {
      uint8_t buf[kSbH * kSbW] = { 0 };
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          buf[r * kSbW + (target_col - 1 + c)] = patch[r * 3 + c];
        }
      }
      float hist_ref[kHogBins] = { 0.0f };
      float hist_tst[kHogBins] = { 0.0f };
      RefGenerateHog(buf, kSbW, kSbH, kSbW, hist_ref);
      API_REGISTER_STATE_CHECK(hog_fn(buf, kSbW, kSbH, kSbW, hist_tst));
      ExpectHogNear(hist_ref, hist_tst, kSbH, kSbW, kSbW, 8);

      memset(grad_ref.data(), 0, grad_count * sizeof(grad_ref[0]));
      memset(grad_tst.data(), 0, grad_count * sizeof(grad_tst[0]));
      memset(x.get(), 0, sizeof(*x));
      x->plane[PLANE_TYPE_Y].src.buf = buf;
      x->plane[PLANE_TYPE_Y].src.stride = kSbW;
      x->pixel_gradient_info = grad_ref.data();
      av1_lowbd_compute_gradient_info_sb_c(x.get(), BLOCK_16X16, PLANE_TYPE_Y);
      x->pixel_gradient_info = grad_tst.data();
      API_REGISTER_STATE_CHECK(grad_fn(x.get(), BLOCK_16X16, PLANE_TYPE_Y));
      ExpectGradInfoEq(grad_ref.data(), grad_tst.data(), grad_count,
                       BLOCK_16X16, PLANE_TYPE_Y, 0, 0, kSbW, 8);
      ASSERT_EQ(grad_tst[kSbW + target_col].hist_bin_idx, tc.expected_bin)
          << "dx=" << tc.dx << " dy=" << tc.dy << " col=" << target_col;
    }
  }
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, LowbdIntraHogSimdTest,
                         ::testing::Values(std::make_tuple(
                             &av1_lowbd_generate_hog_sse2,
                             &av1_lowbd_compute_gradient_info_sb_sse2)));
#endif  // HAVE_SSE2

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(AVX2, LowbdIntraHogSimdTest,
                         ::testing::Values(std::make_tuple(
                             &av1_lowbd_generate_hog_avx2,
                             &av1_lowbd_compute_gradient_info_sb_avx2)));
#endif  // HAVE_AVX2

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, LowbdIntraHogSimdTest,
                         ::testing::Values(std::make_tuple(
                             &av1_lowbd_generate_hog_neon,
                             &av1_lowbd_compute_gradient_info_sb_neon)));
#endif  // HAVE_NEON

#if CONFIG_AV1_HIGHBITDEPTH
class HighbdIntraHogSimdTest
    : public ::testing::TestWithParam<
          std::tuple<GenerateHogFunc, ComputeGradSbFunc, int>> {};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(HighbdIntraHogSimdTest);

TEST_P(HighbdIntraHogSimdTest, GenerateHogMatchesC) {
  const GenerateHogFunc test_fn = std::get<0>(GetParam());
  const int bd = std::get<2>(GetParam());
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr int kDims[] = { 1, 2, 3, 4, 5, 7, 8, 16, 33, 64 };
  constexpr Pattern kPatterns[] = {
    Pattern::kRandom,       Pattern::kUniform,    Pattern::kHorizontalEdge,
    Pattern::kVerticalEdge, Pattern::kMaxChecker, Pattern::kMaxDiagStep,
    Pattern::kGradientRamp,
  };

  for (int rows : kDims) {
    for (int cols : kDims) {
      for (int pad : { 0, 1, 11 }) {
        const int stride = cols + pad;
        std::vector<uint16_t> buf(static_cast<size_t>(rows * stride));
        for (Pattern pat : kPatterns) {
          FillPattern(buf.data(), stride, rows, cols, bd, pat, &rnd);
          float hist_ref[kHogBins] = { 0.0f };
          float hist_tst[kHogBins] = { 0.0f };
          const uint8_t *const src8 = CONVERT_TO_BYTEPTR(buf.data());
          av1_highbd_generate_hog_c(src8, stride, rows, cols, hist_ref);
          API_REGISTER_STATE_CHECK(test_fn(src8, stride, rows, cols, hist_tst));
          ExpectHogNear(hist_ref, hist_tst, rows, cols, stride, bd);
        }
      }
    }
  }

  // Verify bit-exact equivalence with C on large high-contrast and
  // 1-bit-jittered stripes (where bins can exceed 2^24 at 10/12-bit), plus
  // non-zero initial hist[].
  if (bd >= 10) {
    constexpr std::pair<int, int> kLargeDims[] = {
      { 64, 64 }, { 64, 128 }, { 128, 64 }, { 128, 128 }
    };
    const uint16_t max_val = static_cast<uint16_t>((1 << bd) - 1);
    for (const auto &dim : kLargeDims) {
      const int rows = dim.first;
      const int cols = dim.second;
      const int stride = cols + 7;
      std::vector<uint16_t> buf(static_cast<size_t>(rows * stride), 0);
      for (int mode = 0; mode < 4; ++mode) {
        for (int r = 0; r < rows; ++r) {
          for (int c = 0; c < cols; ++c) {
            if (mode == 0) {
              buf[r * stride + c] = (c & 2) ? max_val : 0;
            } else if (mode == 1) {
              buf[r * stride + c] = (r & 2) ? max_val : 0;
            } else if (mode == 2) {
              buf[r * stride + c] =
                  (c & 2) ? static_cast<uint16_t>(max_val - (r & 1)) : 0;
            } else {
              buf[r * stride + c] =
                  (r & 2) ? static_cast<uint16_t>(max_val - (c & 1)) : 0;
            }
          }
        }
        for (bool nonzero_init : { false, true }) {
          float hist_ref[kHogBins] = { 0.0f };
          float hist_tst[kHogBins] = { 0.0f };
          if (nonzero_init) {
            for (int b = 0; b < kHogBins; ++b) {
              hist_ref[b] = hist_tst[b] = 1000.0f * (b + 1);
            }
          }
          const uint8_t *const src8 = CONVERT_TO_BYTEPTR(buf.data());
          av1_highbd_generate_hog_c(src8, stride, rows, cols, hist_ref);
          API_REGISTER_STATE_CHECK(test_fn(src8, stride, rows, cols, hist_tst));
          EXPECT_EQ(std::memcmp(hist_ref, hist_tst, sizeof(hist_ref)), 0)
              << "bd=" << bd << " rows=" << rows << " cols=" << cols
              << " mode=" << mode << " nonzero_init=" << nonzero_init;
          ExpectHogNear(hist_ref, hist_tst, rows, cols, stride, bd);
        }
      }
    }
  }
}

TEST_P(HighbdIntraHogSimdTest, ComputeGradientInfoSbMatchesC) {
  const ComputeGradSbFunc test_fn = std::get<1>(GetParam());
  const int bd = std::get<2>(GetParam());
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  constexpr BLOCK_SIZE kSbSizes[] = { BLOCK_4X4,   BLOCK_4X8,   BLOCK_8X4,
                                      BLOCK_16X16, BLOCK_64X64, BLOCK_128X128 };
  constexpr Pattern kPatterns[] = {
    Pattern::kRandom,       Pattern::kUniform,    Pattern::kHorizontalEdge,
    Pattern::kVerticalEdge, Pattern::kMaxChecker, Pattern::kMaxDiagStep,
    Pattern::kGradientRamp,
  };

  const size_t grad_count = PLANE_TYPES * MAX_SB_SQUARE;
  std::vector<PixelLevelGradientInfo> grad_ref(grad_count);
  std::vector<PixelLevelGradientInfo> grad_tst(grad_count);

  for (BLOCK_SIZE sb_size : kSbSizes) {
    for (PLANE_TYPE plane : { PLANE_TYPE_Y, PLANE_TYPE_UV }) {
      for (int ss_x : { 0, 1 }) {
        for (int ss_y : { 0, 1 }) {
          if (plane == PLANE_TYPE_Y && (ss_x != 0 || ss_y != 0)) continue;
          const int sb_h = block_size_high[sb_size] >> ss_y;
          const int sb_w = block_size_wide[sb_size] >> ss_x;
          for (int pad : { 0, 13 }) {
            const int stride = sb_w + pad;
            std::vector<uint16_t> buf(static_cast<size_t>(sb_h * stride));
            for (Pattern pat : kPatterns) {
              FillPattern(buf.data(), stride, sb_h, sb_w, bd, pat, &rnd);
              const PixelLevelGradientInfo kCanary = { 0x5a5a, 0x5a, true };
              std::fill(grad_ref.begin(), grad_ref.end(), kCanary);
              std::fill(grad_tst.begin(), grad_tst.end(), kCanary);

              auto x = std::make_unique<MACROBLOCK>();
              memset(x.get(), 0, sizeof(*x));
              x->plane[plane].src.buf = CONVERT_TO_BYTEPTR(buf.data());
              x->plane[plane].src.stride = stride;
              x->e_mbd.plane[plane].subsampling_x = ss_x;
              x->e_mbd.plane[plane].subsampling_y = ss_y;
              x->e_mbd.bd = bd;
              x->e_mbd.cur_buf = nullptr;

              x->pixel_gradient_info = grad_ref.data();
              av1_highbd_compute_gradient_info_sb_c(x.get(), sb_size, plane);

              x->pixel_gradient_info = grad_tst.data();
              API_REGISTER_STATE_CHECK(test_fn(x.get(), sb_size, plane));

              ExpectGradInfoEq(grad_ref.data(), grad_tst.data(), grad_count,
                               sb_size, plane, ss_x, ss_y, stride, bd);
            }
          }
        }
      }
    }
  }
}

TEST_P(HighbdIntraHogSimdTest, EdgeDxOver1609DxZeroAndOddDims) {
  const GenerateHogFunc hog_fn = std::get<0>(GetParam());
  const ComputeGradSbFunc grad_fn = std::get<1>(GetParam());
  const int bd = std::get<2>(GetParam());
  const int max_val = (1 << bd) - 1;

  // Verify odd-dimension highbd HoG with mixed dx == 0 horizontal bands and
  // steep step edges (|dx| > 1609 at 10-bit and 12-bit).
  constexpr std::pair<int, int> kOddDims[] = { { 74, 98 }, { 73, 97 } };
  for (const auto &dim : kOddDims) {
    const int rows = dim.first;
    const int cols = dim.second;
    const int stride = cols + 5;
    std::vector<uint16_t> buf(static_cast<size_t>(rows * stride), 0);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        if (c < cols / 2) {
          buf[r * stride + c] = (r & 2) ? static_cast<uint16_t>(max_val) : 0;
        } else {
          buf[r * stride + c] =
              (((r * 3 + c * 5) & 7) >= 4) ? static_cast<uint16_t>(max_val) : 0;
        }
      }
    }
    float hist_ref[kHogBins] = { 0.0f };
    float hist_tst[kHogBins] = { 0.0f };
    const uint8_t *const src8 = CONVERT_TO_BYTEPTR(buf.data());
    av1_highbd_generate_hog_c(src8, stride, rows, cols, hist_ref);
    API_REGISTER_STATE_CHECK(hog_fn(src8, stride, rows, cols, hist_tst));
    EXPECT_EQ(std::memcmp(hist_ref, hist_tst, sizeof(hist_ref)), 0)
        << "bd=" << bd << " rows=" << rows << " cols=" << cols;
    ExpectHogNear(hist_ref, hist_tst, rows, cols, stride, bd);
  }

  // Verify compute_gradient_info_sb for 4:4:4 planes with explicit dx == 0 and
  // |dx| > 1609 transitions, plus valid [0..kHogBins] bin range.
  const size_t grad_count = PLANE_TYPES * MAX_SB_SQUARE;
  std::vector<PixelLevelGradientInfo> grad_ref(grad_count);
  std::vector<PixelLevelGradientInfo> grad_tst(grad_count);
  for (PLANE_TYPE plane : { PLANE_TYPE_Y, PLANE_TYPE_UV }) {
    const BLOCK_SIZE sb_size = BLOCK_64X64;
    const int sb_h = block_size_high[sb_size];
    const int sb_w = block_size_wide[sb_size];
    const int stride = sb_w + 7;
    std::vector<uint16_t> buf(static_cast<size_t>(sb_h * stride), 0);
    for (int r = 0; r < sb_h; ++r) {
      for (int c = 0; c < sb_w; ++c) {
        if (c < 16) {
          buf[r * stride + c] = (r & 2) ? static_cast<uint16_t>(max_val) : 0;
        } else {
          buf[r * stride + c] =
              ((c & 3) >= 2) ? static_cast<uint16_t>(max_val) : 0;
        }
      }
    }
    const PixelLevelGradientInfo kCanary = { 0x5a5a, 0x5a, true };
    std::fill(grad_ref.begin(), grad_ref.end(), kCanary);
    std::fill(grad_tst.begin(), grad_tst.end(), kCanary);

    auto x = std::make_unique<MACROBLOCK>();
    memset(x.get(), 0, sizeof(*x));
    x->plane[plane].src.buf = CONVERT_TO_BYTEPTR(buf.data());
    x->plane[plane].src.stride = stride;
    x->e_mbd.bd = bd;
    x->pixel_gradient_info = grad_ref.data();
    av1_highbd_compute_gradient_info_sb_c(x.get(), sb_size, plane);

    x->pixel_gradient_info = grad_tst.data();
    API_REGISTER_STATE_CHECK(grad_fn(x.get(), sb_size, plane));

    ExpectGradInfoEq(grad_ref.data(), grad_tst.data(), grad_count, sb_size,
                     plane, 0, 0, stride, bd);
    const PixelLevelGradientInfo *const tst_sb =
        grad_tst.data() + plane * MAX_SB_SQUARE;
    for (int r = 1; r < sb_h - 1; ++r) {
      for (int c = 1; c < sb_w - 1; ++c) {
        const uint8_t b =
            static_cast<uint8_t>(tst_sb[r * sb_w + c].hist_bin_idx);
        ASSERT_LE(b, static_cast<uint8_t>(kHogBins));
      }
    }
  }
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(
    SSE2, HighbdIntraHogSimdTest,
    ::testing::Combine(
        ::testing::Values(&av1_highbd_generate_hog_sse2),
        ::testing::Values(&av1_highbd_compute_gradient_info_sb_sse2),
        ::testing::Values(8, 10, 12)));
#endif  // HAVE_SSE2

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(
    AVX2, HighbdIntraHogSimdTest,
    ::testing::Combine(
        ::testing::Values(&av1_highbd_generate_hog_avx2),
        ::testing::Values(&av1_highbd_compute_gradient_info_sb_avx2),
        ::testing::Values(8, 10, 12)));
#endif  // HAVE_AVX2

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, HighbdIntraHogSimdTest,
    ::testing::Combine(
        ::testing::Values(&av1_highbd_generate_hog_neon),
        ::testing::Values(&av1_highbd_compute_gradient_info_sb_neon),
        ::testing::Values(8, 10, 12)));
#endif  // HAVE_NEON
#endif  // CONFIG_AV1_HIGHBITDEPTH

TEST(IntraModeSearchHelpersTest, ZeroHogScoresMatchNnPredict) {
  float zero_hist[HOG_BINS] = { 0.0f };
  float nn_scores[DIRECTIONAL_MODES] = { 0.0f };
  av1_nn_predict(zero_hist, &av1_intra_hog_model_nnconfig, 1, nn_scores);

  auto x = std::make_unique<MACROBLOCK>();
  memset(x.get(), 0, sizeof(*x));
  // Trigger the rows <= 2 zero-HoG fast path inside prune_intra_mode_with_hog.
  x->e_mbd.mb_to_bottom_edge = -16;
  x->e_mbd.mb_to_right_edge = 0;

  for (int i = 0; i < DIRECTIONAL_MODES; ++i) {
    const float s = nn_scores[i];
    uint8_t skip_eq[UV_INTRA_MODES] = { 0 };
    prune_intra_mode_with_hog(x.get(), BLOCK_4X4, BLOCK_64X64, s, skip_eq,
                              /*is_chroma=*/0);
    EXPECT_EQ(skip_eq[UV_V_PRED + i], 1) << "mode=" << i << " score=" << s;

    uint8_t skip_below[UV_INTRA_MODES] = { 0 };
    prune_intra_mode_with_hog(x.get(), BLOCK_4X4, BLOCK_64X64, s - 1e-4f,
                              skip_below, /*is_chroma=*/0);
    EXPECT_EQ(skip_below[UV_V_PRED + i], 0) << "mode=" << i << " score=" << s;
  }
}

TEST(IntraModeSearchHelpersTest, CachedHogMatchesRefLbdAndHbd) {
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  std::vector<PixelLevelGradientInfo> grad_buf(PLANE_TYPES * MAX_SB_SQUARE);
  auto x = std::make_unique<MACROBLOCK>();
  memset(x.get(), 0, sizeof(*x));
  YV12_BUFFER_CONFIG yv12;
  memset(&yv12, 0, sizeof(yv12));
  x->pixel_gradient_info = grad_buf.data();
  x->is_sb_gradient_cached[0] = 1;
  x->e_mbd.bd = 8;
  x->e_mbd.cur_buf = &yv12;

  auto compute_ref_cached_hog = [&](int dim, float *hist_ref) {
    uint32_t int_hist[HOG_BINS + 1] = { 0 };
    float total = 0.1f;
    for (int r = 1; r < dim - 1; ++r) {
      for (int c = 1; c < dim - 1; ++c) {
        const PixelLevelGradientInfo info = grad_buf[r * dim + c];
        const uint16_t amp = info.abs_dx_abs_dy_sum;
        if (amp == 0) continue;
        total += amp;
        int_hist[static_cast<uint8_t>(info.hist_bin_idx)] += amp;
      }
    }
    const uint32_t dx_zero_half = int_hist[HOG_BINS] >> 1;
    int_hist[0] += dx_zero_half;
    int_hist[HOG_BINS - 1] += dx_zero_half;
    for (int b = 0; b < HOG_BINS; ++b) {
      hist_ref[b] = static_cast<float>(int_hist[b]) / total;
    }
  };

  // 8-bit 64x64 and 128x128 random blocks plus a 128x128 [0, 0, 255, 255]
  // max-gradient stripe pattern; cached path must match reference
  // bit-for-bit.
  for (const BLOCK_SIZE sb_size : { BLOCK_64X64, BLOCK_128X128 }) {
    const int dim = block_size_wide[sb_size];
    std::vector<uint8_t> src(dim * dim);
    for (int pattern_idx = 0; pattern_idx < (sb_size == BLOCK_128X128 ? 2 : 1);
         ++pattern_idx) {
      if (pattern_idx == 0) {
        for (int i = 0; i < dim * dim; ++i) src[i] = rnd.Rand8();
      } else {
        for (int r = 0; r < dim; ++r) {
          for (int c = 0; c < dim; ++c) {
            src[r * dim + c] = (c & 2) ? 255 : 0;
          }
        }
      }
      x->plane[PLANE_TYPE_Y].src.buf = src.data();
      x->plane[PLANE_TYPE_Y].src.stride = dim;
      av1_lowbd_compute_gradient_info_sb(x.get(), sb_size, PLANE_TYPE_Y);
      float hist_cached[HOG_BINS] = { 0.0f };
      float hist_ref_cache[HOG_BINS] = { 0.0f };
      EXPECT_TRUE(generate_hog_using_gradient_cache(x.get(), dim, dim, sb_size,
                                                    PLANE_TYPE_Y, hist_cached));
      compute_ref_cached_hog(dim, hist_ref_cache);
      EXPECT_EQ(std::memcmp(hist_cached, hist_ref_cache, sizeof(hist_cached)),
                0)
          << "dim=" << dim << " pattern=" << pattern_idx;
      for (int b = 0; b < HOG_BINS; ++b) {
        EXPECT_EQ(hist_cached[b], hist_ref_cache[b])
            << "dim=" << dim << " pattern=" << pattern_idx << " bin=" << b;
      }
    }
  }

  // Exercise the 8-bit LBD int_total >= 2^24 sequential fallback directly
  // using max 8-bit Sobel gradient magnitudes (1530 / 1529 => total > 2^24).
  {
    const int dim = 128;
    std::fill(grad_buf.begin(), grad_buf.end(),
              PixelLevelGradientInfo{ 0, 0, 0 });
    for (int r = 1; r < dim - 1; ++r) {
      for (int c = 1; c < dim - 1; ++c) {
        grad_buf[r * dim + c].abs_dx_abs_dy_sum =
            static_cast<uint16_t>(1530 - ((r + c) & 1));
        grad_buf[r * dim + c].hist_bin_idx =
            static_cast<int8_t>((r * 7 + c) % (HOG_BINS + 1));
      }
    }
    float hist_cached[HOG_BINS] = { 0.0f };
    float hist_ref_cache[HOG_BINS] = { 0.0f };
    EXPECT_TRUE(generate_hog_using_gradient_cache(
        x.get(), dim, dim, BLOCK_128X128, PLANE_TYPE_Y, hist_cached));
    compute_ref_cached_hog(dim, hist_ref_cache);
    EXPECT_EQ(std::memcmp(hist_cached, hist_ref_cache, sizeof(hist_cached)), 0);
    for (int b = 0; b < HOG_BINS; ++b) {
      EXPECT_EQ(hist_cached[b], hist_ref_cache[b]) << "lbd_2p24 bin=" << b;
    }

    // All-zero gradients return false.
    std::fill(grad_buf.begin(), grad_buf.end(),
              PixelLevelGradientInfo{ 0, 0, 0 });
    EXPECT_FALSE(generate_hog_using_gradient_cache(
        x.get(), dim, dim, BLOCK_128X128, PLANE_TYPE_Y, hist_cached));
  }

#if CONFIG_AV1_HIGHBITDEPTH
  // 10-bit 64x64 (< 2^24) and 128x128 / 12-bit high-gradient blocks (where
  // int_total >= 2^24): cached path must match reference bit-for-bit.
  for (const int bd : { 10, 12 }) {
    for (const BLOCK_SIZE sb_size : { BLOCK_64X64, BLOCK_128X128 }) {
      const int dim = block_size_wide[sb_size];
      const uint16_t max_val = static_cast<uint16_t>((1 << bd) - 1);
      std::vector<uint16_t> src(dim * dim);
      for (int r = 0; r < dim; ++r) {
        for (int c = 0; c < dim; ++c) {
          if (sb_size == BLOCK_64X64) {
            src[r * dim + c] = static_cast<uint16_t>(rnd.Rand16() & max_val);
          } else {
            // High-contrast vertical stripes + diagonal modulation so Sobel
            // sums exceed 2^24 on both 10-bit and 12-bit 128x128 blocks.
            src[r * dim + c] = static_cast<uint16_t>(
                (((c >> 1) + (r >> 2)) & 1) ? max_val : 0);
          }
        }
      }
      yv12.flags = YV12_FLAG_HIGHBITDEPTH;
      x->e_mbd.bd = bd;
      x->plane[PLANE_TYPE_Y].src.buf = CONVERT_TO_BYTEPTR(src.data());
      x->plane[PLANE_TYPE_Y].src.stride = dim;
      av1_highbd_compute_gradient_info_sb(x.get(), sb_size, PLANE_TYPE_Y);
      float hist_cached[HOG_BINS] = { 0.0f };
      float hist_ref_cache[HOG_BINS] = { 0.0f };
      EXPECT_TRUE(generate_hog_using_gradient_cache(x.get(), dim, dim, sb_size,
                                                    PLANE_TYPE_Y, hist_cached));
      compute_ref_cached_hog(dim, hist_ref_cache);
      EXPECT_EQ(std::memcmp(hist_cached, hist_ref_cache, sizeof(hist_cached)),
                0)
          << "bd=" << bd << " dim=" << dim;
      for (int b = 0; b < HOG_BINS; ++b) {
        EXPECT_EQ(hist_cached[b], hist_ref_cache[b])
            << "bd=" << bd << " dim=" << dim << " bin=" << b;
      }
    }
  }
#endif  // CONFIG_AV1_HIGHBITDEPTH
}

TEST(IntraModeSearchHelpersTest, CountColorsWithThreshold) {
  int num_colors = -1;
  uint8_t dummy[1] = { 0 };
  EXPECT_TRUE(av1_count_colors_with_threshold(dummy, 1, 0, 8, 0, &num_colors));
  EXPECT_EQ(num_colors, 0);
  EXPECT_TRUE(av1_count_colors_with_threshold(dummy, 1, 0, 8, -1, &num_colors));
  EXPECT_EQ(num_colors, 0);
  EXPECT_TRUE(av1_count_colors_with_threshold(dummy, 1, 8, 0, -1, &num_colors));
  EXPECT_EQ(num_colors, 0);
  EXPECT_FALSE(
      av1_count_colors_with_threshold(dummy, 1, 1, 1, -1, &num_colors));
  EXPECT_EQ(num_colors, 1);

  // All 256 values across uint8_t has_color[256] with odd width and stride >
  // cols, exercising threshold ==, threshold - 1, 256, and INT_MAX.
  constexpr int kRows = 16;
  constexpr int kCols = 17;
  constexpr int kStride = 23;
  std::vector<uint8_t> buf(kRows * kStride, 0);
  int val = 0;
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      buf[r * kStride + c] = static_cast<uint8_t>(val & 255);
      ++val;
    }
    for (int c = kCols; c < kStride; ++c) {
      buf[r * kStride + c] = 0xAA;
    }
  }
  EXPECT_TRUE(av1_count_colors_with_threshold(buf.data(), kStride, kRows, kCols,
                                              256, &num_colors));
  EXPECT_EQ(num_colors, 256);
  EXPECT_TRUE(av1_count_colors_with_threshold(buf.data(), kStride, kRows, kCols,
                                              INT_MAX, &num_colors));
  EXPECT_EQ(num_colors, 256);
  EXPECT_FALSE(av1_count_colors_with_threshold(buf.data(), kStride, kRows,
                                               kCols, 255, &num_colors));
  EXPECT_EQ(num_colors, 256);

  // Subset with exact threshold boundary (5 distinct spread values: 0, 63,
  // 64, 191, 255).
  const uint8_t kFive[5] = { 0, 63, 64, 191, 255 };
  for (int r = 0; r < 7; ++r) {
    for (int c = 0; c < 9; ++c) {
      buf[r * kStride + c] = kFive[(r * 3 + c) % 5];
    }
  }
  EXPECT_TRUE(av1_count_colors_with_threshold(buf.data(), kStride, 7, 9, 5,
                                              &num_colors));
  EXPECT_EQ(num_colors, 5);
  EXPECT_FALSE(av1_count_colors_with_threshold(buf.data(), kStride, 7, 9, 4,
                                               &num_colors));
  EXPECT_GT(num_colors, 4);
}

TEST(IntraModeSearchHelpersTest, BlockdCopyAndFillPow2) {
  constexpr int kGuard = 16;
  constexpr uint8_t kCanary = 0xA5;
  for (int n = 1; n <= 1024; n <<= 1) {
    std::vector<uint8_t> src(n);
    for (int i = 0; i < n; ++i) src[i] = static_cast<uint8_t>((i * 37 + 13));
    std::vector<uint8_t> dst_buf(2 * kGuard + n, kCanary);
    av1_copy_tx_type_map(dst_buf.data() + kGuard, src.data(), n);
    for (int g = 0; g < kGuard; ++g) {
      ASSERT_EQ(dst_buf[g], kCanary) << "n=" << n << " lead g=" << g;
      ASSERT_EQ(dst_buf[kGuard + n + g], kCanary)
          << "n=" << n << " trail g=" << g;
    }
    for (int i = 0; i < n; ++i) {
      ASSERT_EQ(dst_buf[kGuard + i], src[i]) << "n=" << n << " i=" << i;
    }
  }
  for (int n = 1; n <= 32; n <<= 1) {
    std::vector<ENTROPY_CONTEXT> dst_buf(2 * kGuard + n,
                                         static_cast<ENTROPY_CONTEXT>(kCanary));
    av1_fill_entropy_ctx_pow2(dst_buf.data() + kGuard, 0x3C, n);
    for (int g = 0; g < kGuard; ++g) {
      ASSERT_EQ(static_cast<uint8_t>(dst_buf[g]), kCanary)
          << "n=" << n << " lead g=" << g;
      ASSERT_EQ(static_cast<uint8_t>(dst_buf[kGuard + n + g]), kCanary)
          << "n=" << n << " trail g=" << g;
    }
    for (int i = 0; i < n; ++i) {
      ASSERT_EQ(static_cast<uint8_t>(dst_buf[kGuard + i]), 0x3C)
          << "n=" << n << " i=" << i;
    }
  }
}

}  // namespace
