/*
 * Copyright (c) 2024, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"

#if CONFIG_QUANT_MATRIX
#include "aom/aom_codec.h"
#if CONFIG_AV1_DECODER
#include "aom/aom_decoder.h"
#include "aom/aomdx.h"
#endif  // CONFIG_AV1_DECODER
#include "aom/aom_encoder.h"
#include "aom/aom_image.h"
#include "aom/aomcx.h"
#endif  // CONFIG_QUANT_MATRIX
#include "av1/common/quant_common.h"

namespace {

TEST(GetQmLevelTest, Regular) {
  // Get some QM levels from representative qindex values.
  int qindex_1_qmlevel = aom_get_qmlevel(1, DEFAULT_QM_FIRST, DEFAULT_QM_LAST);
  int qindex_60_qmlevel =
      aom_get_qmlevel(60, DEFAULT_QM_FIRST, DEFAULT_QM_LAST);
  int qindex_120_qmlevel =
      aom_get_qmlevel(120, DEFAULT_QM_FIRST, DEFAULT_QM_LAST);
  int qindex_180_qmlevel =
      aom_get_qmlevel(180, DEFAULT_QM_FIRST, DEFAULT_QM_LAST);
  int qindex_255_qmlevel =
      aom_get_qmlevel(255, DEFAULT_QM_FIRST, DEFAULT_QM_LAST);

  // Extreme qindex values should also result in extreme QM levels.
  EXPECT_EQ(qindex_1_qmlevel, DEFAULT_QM_FIRST);
  EXPECT_EQ(qindex_255_qmlevel, DEFAULT_QM_LAST);

  // aom_get_qmlevel() QMs become steeper (i.e. QM levels become lower) the
  // lower the qindex.
  EXPECT_GE(qindex_255_qmlevel, qindex_180_qmlevel);
  EXPECT_GE(qindex_180_qmlevel, qindex_120_qmlevel);
  EXPECT_GE(qindex_120_qmlevel, qindex_60_qmlevel);
  EXPECT_GE(qindex_60_qmlevel, qindex_1_qmlevel);
  EXPECT_GT(qindex_255_qmlevel, qindex_1_qmlevel);

  // Set min and max QM levels to be lower than DEFAULT_QM_FIRST.
  int qindex_1_qmlevel_belowfirst = aom_get_qmlevel(1, 1, DEFAULT_QM_FIRST - 1);
  int qindex_255_qmlevel_belowfirst =
      aom_get_qmlevel(255, 1, DEFAULT_QM_FIRST - 1);

  // Formula should always respect QM level boundaries, even when they're below
  // DEFAULT_QM_FIRST.
  EXPECT_LT(qindex_1_qmlevel_belowfirst, DEFAULT_QM_FIRST);
  EXPECT_LT(qindex_255_qmlevel_belowfirst, DEFAULT_QM_FIRST);

  // Set min and max QM levels to be higher than DEFAULT_QM_LAST.
  int qindex_1_qmlevel_abovelast = aom_get_qmlevel(1, DEFAULT_QM_LAST + 1, 15);
  int qindex_255_qmlevel_abovelast =
      aom_get_qmlevel(255, DEFAULT_QM_LAST + 1, 15);

  // Formula should always respect QM level boundaries, even when they're above
  // DEFAULT_QM_LAST.
  EXPECT_GT(qindex_1_qmlevel_abovelast, DEFAULT_QM_LAST);
  EXPECT_GT(qindex_255_qmlevel_abovelast, DEFAULT_QM_LAST);
}

TEST(GetQmLevelTest, AllIntra) {
  // Get some QM levels from representative qindex values.
  int qindex_1_qmlevel = aom_get_qmlevel_allintra(1, DEFAULT_QM_FIRST_ALLINTRA,
                                                  DEFAULT_QM_LAST_ALLINTRA);
  int qindex_60_qmlevel = aom_get_qmlevel_allintra(
      60, DEFAULT_QM_FIRST_ALLINTRA, DEFAULT_QM_LAST_ALLINTRA);
  int qindex_120_qmlevel = aom_get_qmlevel_allintra(
      120, DEFAULT_QM_FIRST_ALLINTRA, DEFAULT_QM_LAST_ALLINTRA);
  int qindex_180_qmlevel = aom_get_qmlevel_allintra(
      180, DEFAULT_QM_FIRST_ALLINTRA, DEFAULT_QM_LAST_ALLINTRA);
  int qindex_255_qmlevel = aom_get_qmlevel_allintra(
      255, DEFAULT_QM_FIRST_ALLINTRA, DEFAULT_QM_LAST_ALLINTRA);

  // Extreme qindex values should also result in extreme QM levels.
  EXPECT_EQ(qindex_1_qmlevel, DEFAULT_QM_LAST_ALLINTRA);
  EXPECT_EQ(qindex_255_qmlevel, DEFAULT_QM_FIRST_ALLINTRA);

  // Unlike with aom_get_qmlevel(), aom_get_qmlevel_allintra() QMs become
  // flatter (i.e. QM levels become higher) the lower the qindex.
  EXPECT_LE(qindex_255_qmlevel, qindex_180_qmlevel);
  EXPECT_LE(qindex_180_qmlevel, qindex_120_qmlevel);
  EXPECT_LE(qindex_120_qmlevel, qindex_60_qmlevel);
  EXPECT_LE(qindex_60_qmlevel, qindex_1_qmlevel);
  EXPECT_LT(qindex_255_qmlevel, qindex_1_qmlevel);

  // Set min and max QM levels to be lower than DEFAULT_QM_FIRST_ALLINTRA.
  int qindex_1_qmlevel_belowfirst =
      aom_get_qmlevel_allintra(1, 1, DEFAULT_QM_FIRST_ALLINTRA - 1);
  int qindex_255_qmlevel_belowfirst =
      aom_get_qmlevel_allintra(255, 1, DEFAULT_QM_FIRST_ALLINTRA - 1);

  // Formula should always respect QM level boundaries, even when they're below
  // DEFAULT_QM_FIRST_ALLINTRA.
  EXPECT_EQ(qindex_1_qmlevel_belowfirst, DEFAULT_QM_FIRST_ALLINTRA - 1);
  EXPECT_EQ(qindex_255_qmlevel_belowfirst, DEFAULT_QM_FIRST_ALLINTRA - 1);

  // Set min and max QM levels to be higher than DEFAULT_QM_LAST_ALLINTRA.
  int qindex_1_qmlevel_abovelast =
      aom_get_qmlevel_allintra(1, DEFAULT_QM_LAST_ALLINTRA + 1, 15);
  int qindex_255_qmlevel_abovelast =
      aom_get_qmlevel_allintra(255, DEFAULT_QM_LAST_ALLINTRA + 1, 15);

  // Formula should always respect QM level boundaries, even when they're above
  // DEFAULT_QM_LAST_ALLINTRA.
  EXPECT_EQ(qindex_1_qmlevel_abovelast, DEFAULT_QM_LAST_ALLINTRA + 1);
  EXPECT_EQ(qindex_255_qmlevel_abovelast, DEFAULT_QM_LAST_ALLINTRA + 1);
}

TEST(GetQmLevelTest, ClampsOutOfRangeQindex) {
  // qindex > MAXQ must clamp to MAXQ (yielding last).
  EXPECT_EQ(aom_get_qmlevel(256, 5, 15), 15);
  EXPECT_EQ(aom_get_qmlevel(257, 5, 15), 15);
  EXPECT_EQ(aom_get_qmlevel(300, 5, 15), 15);
  EXPECT_EQ(aom_get_qmlevel(256, DEFAULT_QM_FIRST, DEFAULT_QM_LAST),
            DEFAULT_QM_LAST);
  EXPECT_EQ(aom_get_qmlevel(257, DEFAULT_QM_FIRST, DEFAULT_QM_LAST),
            DEFAULT_QM_LAST);
  EXPECT_EQ(aom_get_qmlevel(300, DEFAULT_QM_FIRST, DEFAULT_QM_LAST),
            DEFAULT_QM_LAST);
  EXPECT_EQ(aom_get_qmlevel(256, 0, NUM_QM_LEVELS - 1), NUM_QM_LEVELS - 1);
  EXPECT_EQ(aom_get_qmlevel(257, 0, NUM_QM_LEVELS - 1), NUM_QM_LEVELS - 1);
  EXPECT_EQ(aom_get_qmlevel(300, 0, NUM_QM_LEVELS - 1), NUM_QM_LEVELS - 1);

  // qindex < MINQ must clamp to MINQ (yielding first).
  EXPECT_EQ(aom_get_qmlevel(-1, 5, 15), 5);
  EXPECT_EQ(aom_get_qmlevel(-24, 5, 15), 5);
  EXPECT_EQ(aom_get_qmlevel(-300, 5, 15), 5);
  EXPECT_EQ(aom_get_qmlevel(-1, DEFAULT_QM_FIRST, DEFAULT_QM_LAST),
            DEFAULT_QM_FIRST);
  EXPECT_EQ(aom_get_qmlevel(-52, DEFAULT_QM_FIRST, DEFAULT_QM_LAST),
            DEFAULT_QM_FIRST);
  EXPECT_EQ(aom_get_qmlevel(-1, 0, NUM_QM_LEVELS - 1), 0);
  EXPECT_EQ(aom_get_qmlevel(-20, 0, NUM_QM_LEVELS - 1), 0);
  EXPECT_EQ(aom_get_qmlevel(-300, 0, NUM_QM_LEVELS - 1), 0);

  // Single-level range, valid endpoints, and integer extremes.
  EXPECT_EQ(aom_get_qmlevel(MINQ, 0, NUM_QM_LEVELS - 1), 0);
  EXPECT_EQ(aom_get_qmlevel(MAXQ, 0, NUM_QM_LEVELS - 1), NUM_QM_LEVELS - 1);
  EXPECT_EQ(aom_get_qmlevel(257, 5, 5), 5);
  EXPECT_EQ(aom_get_qmlevel(-256, 5, 5), 5);
  EXPECT_EQ(aom_get_qmlevel(INT_MAX, 0, NUM_QM_LEVELS - 1), NUM_QM_LEVELS - 1);
  EXPECT_EQ(aom_get_qmlevel(INT_MIN, 0, NUM_QM_LEVELS - 1), 0);
}

#if CONFIG_QUANT_MATRIX
struct ScopedCodec {
  ScopedCodec() = default;
  ~ScopedCodec() { aom_codec_destroy(&ctx); }
  ScopedCodec(const ScopedCodec &) = delete;
  ScopedCodec &operator=(const ScopedCodec &) = delete;

  aom_codec_ctx_t ctx = {};
};

struct ImageDeleter {
  void operator()(aom_image_t *img) const { aom_img_free(img); }
};

// Drives base_qindex to MAXQ (255) with chroma delta-q enabled (+2) and
// qm_max = 15 so chroma qindex exceeds MAXQ (257). Without clamping,
// aom_get_qmlevel() returns 16 (OOB in set_qmatrix()) and the 4-bit header
// write truncates 16 to 0, causing an encoder/decoder reconstruction mismatch.
void RunMaxQindexChromaDeltaQQmEncode(unsigned int usage, int cpu_used) {
  aom_codec_iface_t *const enc_iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(enc_iface, &cfg, usage), AOM_CODEC_OK);
  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_Q;
  // Quantizer 63 maps to base_qindex == MAXQ (255).
  constexpr unsigned int kMaxQuantizer = 63;
  cfg.rc_min_quantizer = kMaxQuantizer;
  cfg.rc_max_quantizer = kMaxQuantizer;

  ScopedCodec enc;
  ASSERT_EQ(aom_codec_enc_init(&enc.ctx, enc_iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CPUUSED, cpu_used),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CQ_LEVEL, kMaxQuantizer),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_QM, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_QM_MIN, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_QM_MAX, NUM_QM_LEVELS - 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_CHROMA_DELTAQ, 1),
            AOM_CODEC_OK);

  std::unique_ptr<aom_image_t, ImageDeleter> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 16));
  ASSERT_NE(img, nullptr);
  // Use a high-contrast 2D pattern so chroma AC coefficients survive at MAXQ.
  for (int plane = AOM_PLANE_Y; plane <= AOM_PLANE_V; ++plane) {
    const unsigned int plane_h = (plane == AOM_PLANE_Y)
                                     ? img->d_h
                                     : ((img->d_h + 1) >> img->y_chroma_shift);
    const unsigned int plane_w = (plane == AOM_PLANE_Y)
                                     ? img->d_w
                                     : ((img->d_w + 1) >> img->x_chroma_shift);
    for (unsigned int r = 0; r < plane_h; ++r) {
      uint8_t *const row =
          img->planes[plane] + static_cast<size_t>(r) * img->stride[plane];
      for (unsigned int c = 0; c < plane_w; ++c) {
        const bool high = (((r / 4) + (c / 4) + plane) & 1) != 0;
        row[c] = high ? 240 : 16;
      }
    }
  }

  std::vector<uint8_t> encoded_frame;
  auto collect_packets = [&]() {
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt = nullptr;
    while ((pkt = aom_codec_get_cx_data(&enc.ctx, &iter)) != nullptr) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        const auto *bytes = static_cast<const uint8_t *>(pkt->data.frame.buf);
        encoded_frame.insert(encoded_frame.end(), bytes,
                             bytes + pkt->data.frame.sz);
      }
    }
  };

  ASSERT_EQ(aom_codec_encode(&enc.ctx, img.get(), 0, 1, 0), AOM_CODEC_OK);
  collect_packets();
  const aom_image_t *const preview = aom_codec_get_preview_frame(&enc.ctx);
  ASSERT_NE(preview, nullptr);

#if CONFIG_AV1_DECODER
  // Decode to 8-bit buffers like the encoder reconstruction, even when
  // FORCE_HIGHBITDEPTH_DECODING is on.
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  ScopedCodec dec;
  ASSERT_EQ(aom_codec_dec_init(&dec.ctx, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  ASSERT_FALSE(encoded_frame.empty());
  ASSERT_EQ(aom_codec_decode(&dec.ctx, encoded_frame.data(),
                             encoded_frame.size(), nullptr),
            AOM_CODEC_OK);
  int base_qindex = -1;
  ASSERT_EQ(aom_codec_control(&dec.ctx, AOMD_GET_BASE_Q_IDX, &base_qindex),
            AOM_CODEC_OK);
  EXPECT_EQ(base_qindex, MAXQ);

  aom_codec_iter_t dec_iter = nullptr;
  const aom_image_t *const decoded = aom_codec_get_frame(&dec.ctx, &dec_iter);
  ASSERT_NE(decoded, nullptr);
  ASSERT_EQ(decoded->fmt, AOM_IMG_FMT_I420);
  ASSERT_EQ(decoded->fmt, preview->fmt);
  ASSERT_EQ(decoded->d_w, preview->d_w);
  ASSERT_EQ(decoded->d_h, preview->d_h);
  for (int plane = AOM_PLANE_Y; plane <= AOM_PLANE_V; ++plane) {
    const unsigned int plane_h =
        (plane == AOM_PLANE_Y)
            ? decoded->d_h
            : ((decoded->d_h + 1) >> decoded->y_chroma_shift);
    const unsigned int plane_w =
        (plane == AOM_PLANE_Y)
            ? decoded->d_w
            : ((decoded->d_w + 1) >> decoded->x_chroma_shift);
    for (unsigned int r = 0; r < plane_h; ++r) {
      const uint8_t *const dec_row =
          decoded->planes[plane] +
          static_cast<size_t>(r) * decoded->stride[plane];
      const uint8_t *const enc_row =
          preview->planes[plane] +
          static_cast<size_t>(r) * preview->stride[plane];
      ASSERT_EQ(std::memcmp(dec_row, enc_row, plane_w), 0)
          << "Reconstruction mismatch on plane " << plane << " row " << r;
    }
  }
#endif  // CONFIG_AV1_DECODER
  ASSERT_EQ(aom_codec_encode(&enc.ctx, nullptr, 0, 0, 0), AOM_CODEC_OK);
  collect_packets();
  ASSERT_FALSE(encoded_frame.empty());
}

TEST(GetQmLevelTest, MaxQindexWithChromaDeltaQRealtime) {
  RunMaxQindexChromaDeltaQQmEncode(AOM_USAGE_REALTIME, /*cpu_used=*/8);
}

#if !CONFIG_REALTIME_ONLY
TEST(GetQmLevelTest, MaxQindexWithChromaDeltaQGoodQuality) {
  RunMaxQindexChromaDeltaQQmEncode(AOM_USAGE_GOOD_QUALITY, /*cpu_used=*/6);
}
#endif  // !CONFIG_REALTIME_ONLY
#endif  // CONFIG_QUANT_MATRIX

}  // namespace
