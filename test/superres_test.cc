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

// Regression tests for bug aomedia:597116606: external frame buffer handling
// in av1_superres_upscale(), including double-free and leak of copy_buffer
// when allocation of the frame buffer for superres upscaling fails.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"

#include "aom/aom_decoder.h"
#include "aom/aom_encoder.h"
#include "aom/aom_frame_buffer.h"
#include "aom/aom_image.h"
#include "aom/aomcx.h"
#include "aom/aomdx.h"

namespace {

constexpr unsigned int kWidth = 256;
constexpr unsigned int kHeight = 256;

struct ExtPool {
  size_t max_size = 0;
  int alloc_calls = 0;
  int release_calls = 0;
  std::array<size_t, 4> sizes = {};
};

int ExtGetFb(void *priv, size_t min_size, aom_codec_frame_buffer_t *fb) {
  auto *pool = static_cast<ExtPool *>(priv);
  if (pool->alloc_calls < static_cast<int>(pool->sizes.size())) {
    pool->sizes[pool->alloc_calls] = min_size;
  }
  pool->alloc_calls++;
  if (pool->max_size > 0 && min_size > pool->max_size) {
    return -1;
  }
  auto *buf = static_cast<uint8_t *>(std::calloc(1, min_size));
  if (buf == nullptr) return -1;
  fb->data = buf;
  fb->size = min_size;
  fb->priv = buf;
  return 0;
}

int ExtReleaseFb(void *priv, aom_codec_frame_buffer_t *fb) {
  auto *pool = static_cast<ExtPool *>(priv);
  pool->release_calls++;
  // Per aom/aom_frame_buffer.h, fb is an [in] parameter and each buffer
  // returned by get_fb_cb must be released at most once.
  std::free(fb->data);
  return 0;
}

void EncodeSuperresKeyframe(std::vector<uint8_t> *pkt_buf) {
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(aom_codec_av1_cx(), &cfg,
                                         AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_profile = 0;
  cfg.g_bit_depth = AOM_BITS_8;
  cfg.g_input_bit_depth = 8;
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 30;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_VBR;
  cfg.rc_target_bitrate = 500;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.rc_superres_mode = AOM_SUPERRES_FIXED;
  // 2x horizontal superres (128x256 -> 256x256).
  cfg.rc_superres_denominator = 16;
  cfg.rc_superres_kf_denominator = 16;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, aom_codec_av1_cx(), &cfg, 0),
            AOM_CODEC_OK);
  std::unique_ptr<aom_codec_ctx_t, decltype(&aom_codec_destroy)> enc_guard(
      &enc, &aom_codec_destroy);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 8), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_SUPERRES, 1), AOM_CODEC_OK);

  aom_image_t raw;
  ASSERT_NE(aom_img_alloc(&raw, AOM_IMG_FMT_I420, kWidth, kHeight, 32),
            nullptr);
  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> raw_guard(
      &raw, &aom_img_free);
  std::memset(raw.img_data, 0x40, raw.sz);

  ASSERT_EQ(aom_codec_encode(&enc, &raw, 0, 1, 0), AOM_CODEC_OK);
  pkt_buf->clear();
  aom_codec_iter_t iter = nullptr;
  const aom_codec_cx_pkt_t *pkt;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      const auto *data = static_cast<const uint8_t *>(pkt->data.frame.buf);
      pkt_buf->assign(data, data + pkt->data.frame.sz);
      break;
    }
  }
  ASSERT_FALSE(pkt_buf->empty());
  raw_guard.reset();
  EXPECT_EQ(aom_codec_destroy(enc_guard.release()), AOM_CODEC_OK);
}

void DecodeSuperres(const std::vector<uint8_t> &pkt, size_t max_size,
                    bool expect_ok, ExtPool *pool) {
  aom_codec_dec_cfg_t dcfg = {};
  dcfg.w = kWidth;
  dcfg.h = kHeight;
  dcfg.allow_lowbitdepth = !FORCE_HIGHBITDEPTH_DECODING;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dcfg, 0),
            AOM_CODEC_OK);
  std::unique_ptr<aom_codec_ctx_t, decltype(&aom_codec_destroy)> dec_guard(
      &dec, &aom_codec_destroy);

  *pool = {};
  pool->max_size = max_size;
  ASSERT_EQ(
      aom_codec_set_frame_buffer_functions(&dec, ExtGetFb, ExtReleaseFb, pool),
      AOM_CODEC_OK);

  const aom_codec_err_t err =
      aom_codec_decode(&dec, pkt.data(), pkt.size(), nullptr);
  bool got_frame = false;
  unsigned int dw = 0;
  unsigned int dh = 0;
  if (err == AOM_CODEC_OK) {
    aom_codec_iter_t iter = nullptr;
    const aom_image_t *img = aom_codec_get_frame(&dec, &iter);
    if (img != nullptr) {
      got_frame = true;
      dw = img->d_w;
      dh = img->d_h;
    }
  }
  EXPECT_EQ(aom_codec_destroy(dec_guard.release()), AOM_CODEC_OK);

  if (expect_ok) {
    EXPECT_EQ(err, AOM_CODEC_OK);
    EXPECT_TRUE(got_frame);
    EXPECT_EQ(dw, kWidth);
    EXPECT_EQ(dh, kHeight);
    EXPECT_EQ(pool->alloc_calls, pool->release_calls);
  } else {
    EXPECT_EQ(err, AOM_CODEC_MEM_ERROR);
    EXPECT_EQ(pool->alloc_calls, 2);
    EXPECT_EQ(pool->release_calls, 1);
  }
}

TEST(SuperresTest, ValidSuperres) {
  std::vector<uint8_t> pkt;
  ASSERT_NO_FATAL_FAILURE(EncodeSuperresKeyframe(&pkt));

  ExtPool pool;
  DecodeSuperres(pkt, /*max_size=*/0, /*expect_ok=*/true, &pool);
}

TEST(SuperresTest, GetExternalFrameBufferFailure) {
  std::vector<uint8_t> pkt;
  ASSERT_NO_FATAL_FAILURE(EncodeSuperresKeyframe(&pkt));

  ExtPool probe_pool;
  ASSERT_NO_FATAL_FAILURE(
      DecodeSuperres(pkt, /*max_size=*/0, /*expect_ok=*/true, &probe_pool));
  ASSERT_EQ(probe_pool.alloc_calls, 2);
  ASSERT_GT(probe_pool.sizes[1], probe_pool.sizes[0]);

  const size_t max_size = probe_pool.sizes[0];
  ExtPool pool;
  DecodeSuperres(pkt, max_size, /*expect_ok=*/false, &pool);
}

}  // namespace
