/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved.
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
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"

#include "aom/aom_encoder.h"
#include "aom/aom_image.h"
#include "aom/aomcx.h"
#include "av1/encoder/encoder.h"
#include "test/acm_random.h"

namespace {

/* clang-format off */
// Test the example taken from av1_dilate_block()
constexpr uint8_t kSource[] =   {   0,   0,   1,   2, 255,   3,   4,   0,   0,
                                    0,   5,   6, 255, 255, 255,   7,   8,   0,
                                    0, 255, 255, 255, 255, 255, 255, 255,   0,
                                    0, 255, 255, 255, 255, 255, 255, 255,   0,
                                    0,   9,  10, 255, 255, 255,  11,  12,   0,
                                    0,   0,  13,  14, 255,  15,  16,   0,   0};

constexpr uint8_t kExpected[] = {   0,   0, 255, 255, 255, 255, 255,   0,   0,
                                  255, 255, 255, 255, 255, 255, 255, 255, 255,
                                  255, 255, 255, 255, 255, 255, 255, 255, 255,
                                  255, 255, 255, 255, 255, 255, 255, 255, 255,
                                  255, 255, 255, 255, 255, 255, 255, 255, 255,
                                    0,   0, 255, 255, 255, 255, 255,   0,   0};
/* clang-format on */

constexpr int kWidth = 9;
constexpr int kHeight = 6;

TEST(ScreenContentDetectionMode2, FindDominantValue) {
  // Find the dominant value of kSource[], which should be 255,
  // as it appears 22 times. This is in contrast to 0 (16 times).
  EXPECT_EQ(av1_find_dominant_value(kSource, kWidth, /*rows=*/kHeight,
                                    /*cols=*/kWidth),
            255);
}

TEST(ScreenContentDetectionMode2, DilateBlock) {
  uint8_t dilated[kWidth * kHeight] = { 0 };

  av1_dilate_block(kSource, kWidth, dilated, kWidth, /*rows=*/kHeight,
                   /*cols=*/kWidth);

  // Compare values coming from av1_dilate_block() against the expected values
  for (int r = 0; r < kHeight; ++r) {
    for (int c = 0; c < kWidth; ++c) {
      EXPECT_EQ(kExpected[r * kHeight + c], dilated[r * kHeight + c]);
    }
  }
}

TEST(ScreenContentDetectionMode2, DilateBlock16x16FastPath) {
  libaom_test::ACMRandom rnd(libaom_test::ACMRandom::DeterministicSeed());
  constexpr int kDim = 16;
  constexpr int kSrcStride = 23;
  constexpr int kDstStride = 19;
  std::vector<uint8_t> src(kDim * kSrcStride, 0x55);
  std::vector<uint8_t> got(kDim * kDstStride, 0xaa);
  std::vector<uint8_t> ref(kDim * kDstStride, 0xaa);

  auto verify = [&]() {
    const uint8_t dom =
        av1_find_dominant_value(src.data(), kSrcStride, kDim, kDim);
    for (int r = 0; r < kDim; ++r) {
      for (int c = 0; c < kDim; ++c) {
        bool has_dom = false;
        for (int dr = -1; dr <= 1 && !has_dom; ++dr) {
          for (int dc = -1; dc <= 1; ++dc) {
            const int nr = r + dr;
            const int nc = c + dc;
            if (nr >= 0 && nr < kDim && nc >= 0 && nc < kDim &&
                src[nr * kSrcStride + nc] == dom) {
              has_dom = true;
              break;
            }
          }
        }
        ref[r * kDstStride + c] = has_dom ? dom : src[r * kSrcStride + c];
      }
    }
    std::fill(got.begin(), got.end(), 0xaa);
    av1_dilate_block(src.data(), kSrcStride, got.data(), kDstStride, kDim,
                     kDim);
    for (int r = 0; r < kDim; ++r) {
      for (int c = 0; c < kDim; ++c) {
        EXPECT_EQ(got[r * kDstStride + c], ref[r * kDstStride + c])
            << "r=" << r << " c=" << c;
      }
      for (int c = kDim; c < kDstStride; ++c) {
        EXPECT_EQ(got[r * kDstStride + c], 0xaa);
      }
    }
  };

  // Case 1: Random 4-color block (< 128 dominant pixels).
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      src[r * kSrcStride + c] = static_cast<uint8_t>((rnd.Rand8() & 3) * 60);
    }
  }
  verify();

  // Case 2: Dominant color > 128 pixels (triggers early break in 16x16 path).
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      src[r * kSrcStride + c] = (r < 9 || (r == 15 && c == 15))
                                    ? 200
                                    : static_cast<uint8_t>(rnd.Rand8() & 31);
    }
  }
  verify();

  // Case 3: Exact 128/128 tie between two colors (tie-breaking match).
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      src[r * kSrcStride + c] = ((r + c) & 1) ? 99 : 42;
    }
  }
  verify();

  // Case 4: Solid 256 identical pixels (bounds histogram counts <= 143).
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      src[r * kSrcStride + c] = 255;
    }
  }
  verify();

  // Case 5: Sparse corner pixels and late >128 threshold crossing on row 15.
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      if (r < 8 || (r == 15 && c < 2)) {
        src[r * kSrcStride + c] = 200;
      } else {
        src[r * kSrcStride + c] = static_cast<uint8_t>(1 + ((r * 17 + c) % 7));
      }
    }
  }
  src[0 * kSrcStride + 0] = 15;
  src[0 * kSrcStride + 15] = 200;
  src[15 * kSrcStride + 0] = 200;
  src[15 * kSrcStride + 15] = 200;
  verify();
}

#if !CONFIG_REALTIME_ONLY
std::vector<uint8_t> EncodeScreenContentMode2(int width, int height,
                                              int bit_depth, int threads,
                                              int cpu_used) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  EXPECT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
            AOM_CODEC_OK);
  cfg.g_w = width;
  cfg.g_h = height;
  cfg.g_threads = threads;
  cfg.g_lag_in_frames = 0;
  cfg.g_bit_depth = static_cast<aom_bit_depth_t>(bit_depth);
  cfg.g_input_bit_depth = bit_depth;
  cfg.rc_end_usage = AOM_Q;

  aom_codec_ctx_t enc;
  aom_codec_flags_t flags = (bit_depth > 8) ? AOM_CODEC_USE_HIGHBITDEPTH : 0;
  EXPECT_EQ(aom_codec_enc_init(&enc, iface, &cfg, flags), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, cpu_used), AOM_CODEC_OK);
  // Enable 2x2 tiling with row_mt=0 so threads=4 creates multiple workers for
  // screen_content_strip() while remaining bit-exact with threads=1.
  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, 1), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_ROWS, 1), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, 0), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_control(
                &enc, AV1E_SET_SCREEN_CONTENT_DETECTION_MODE,
                static_cast<int>(AOM_SCREEN_DETECTION_ANTIALIASING_AWARE)),
            AOM_CODEC_OK);

  const aom_img_fmt_t fmt =
      (bit_depth > 8) ? AOM_IMG_FMT_I42016 : AOM_IMG_FMT_I420;
  aom_image_t img;
  EXPECT_NE(aom_img_alloc(&img, fmt, width, height, 16), nullptr);
  const int max_val = (1 << bit_depth) - 1;
  const int shift = bit_depth - 8;
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      // Mix high-contrast glyph checkerboards and anti-aliased steps.
      const int bx = c >> 4;
      const int by = r >> 4;
      int val;
      if (((bx + by) & 3) == 0) {
        val = ((r & 3) == 0 || (c & 3) == 0) ? 240 : 16;
      } else {
        val = ((c + r) & 7) * 30 + ((c & 1) ? 8 : 0);
      }
      val = std::min(val << shift, max_val);
      if (bit_depth > 8) {
        reinterpret_cast<uint16_t *>(img.planes[AOM_PLANE_Y] +
                                     r * img.stride[AOM_PLANE_Y])[c] =
            static_cast<uint16_t>(val);
      } else {
        img.planes[AOM_PLANE_Y][r * img.stride[AOM_PLANE_Y] + c] =
            static_cast<uint8_t>(val);
      }
    }
  }
  const int uv_val = 128 << shift;
  for (int p = AOM_PLANE_U; p <= AOM_PLANE_V; ++p) {
    const int cw = width >> 1;
    const int ch = height >> 1;
    for (int r = 0; r < ch; ++r) {
      if (bit_depth > 8) {
        uint16_t *const row =
            reinterpret_cast<uint16_t *>(img.planes[p] + r * img.stride[p]);
        std::fill_n(row, cw, static_cast<uint16_t>(uv_val));
      } else {
        std::memset(img.planes[p] + r * img.stride[p], 128, cw);
      }
    }
  }

  std::vector<uint8_t> bitstream;
  auto collect_packets = [&]() {
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        const auto *buf = static_cast<const uint8_t *>(pkt->data.frame.buf);
        bitstream.insert(bitstream.end(), buf, buf + pkt->data.frame.sz);
      }
    }
  };

  for (int f = 0; f < 2; ++f) {
    EXPECT_EQ(aom_codec_encode(&enc, &img, f, 1, 0), AOM_CODEC_OK);
    collect_packets();
  }
  EXPECT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
  collect_packets();

  aom_img_free(&img);
  EXPECT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  EXPECT_FALSE(bitstream.empty());
  return bitstream;
}

TEST(ScreenContentDetectionMode2, ScreenContentDetectionMode2MtBitExact) {
  constexpr int kMtWidth = 256;
  constexpr int kMtHeight = 192;
  for (int cpu_used : { 2, 5 }) {
    const std::vector<uint8_t> serial =
        EncodeScreenContentMode2(kMtWidth, kMtHeight, 8, 1, cpu_used);
    const std::vector<uint8_t> parallel =
        EncodeScreenContentMode2(kMtWidth, kMtHeight, 8, 4, cpu_used);
    EXPECT_EQ(serial, parallel) << "cpu_used=" << cpu_used;
  }
#if CONFIG_AV1_HIGHBITDEPTH
  const std::vector<uint8_t> hbd_serial =
      EncodeScreenContentMode2(kMtWidth, kMtHeight, 10, 1, 5);
  const std::vector<uint8_t> hbd_parallel =
      EncodeScreenContentMode2(kMtWidth, kMtHeight, 10, 4, 5);
  EXPECT_EQ(hbd_serial, hbd_parallel);
#endif  // CONFIG_AV1_HIGHBITDEPTH
}
#endif  // !CONFIG_REALTIME_ONLY

}  // namespace
