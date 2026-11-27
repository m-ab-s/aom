/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <cstdint>
#include <unordered_map>

#include "gtest/gtest.h"

#include "aom/aom_codec.h"
#include "aom/aom_encoder.h"
#include "aom/aom_image.h"
#include "aom/aomcx.h"
#include "config/aom_config.h"
#include "test/codec_factory.h"
#include "test/encode_test_driver.h"
#include "test/util.h"
#include "test/y4m_video_source.h"

namespace {
const unsigned int kFrames = 10;
const int kBitrate = 500;
const unsigned int kCqLevel = 18;

// List of psnr thresholds for different test combinations
// keys: test-mode, cpu-used, sharpness.
const std::unordered_map<
    int, std::unordered_map<int, std::unordered_map<int, double>>>
    kPsnrThreshold = { { static_cast<int>(::libaom_test::kTwoPassGood),
                         { { 2, { { 2, 37.6 }, { 5, 37.6 } } },
                           { 4, { { 2, 37.5 }, { 5, 37.5 } } },
                           { 6, { { 2, 37.2 }, { 5, 37.2 } } } } },
                       { static_cast<int>(::libaom_test::kAllIntra),
                         { { 3, { { 2, 42.2 }, { 5, 42.2 } } },
                           { 6, { { 2, 41.7 }, { 4, 41.9 }, { 5, 41.9 } } },
                           { 9, { { 2, 40.6 }, { 5, 40.6 } } } } } };

// This class is used to test sharpness parameter configured through control
// call using AOME_SET_SHARPNESS for different encoder configurations.
class SharpnessTest
    : public ::libaom_test::CodecTestWith3Params<libaom_test::TestMode, int,
                                                 int>,
      public ::libaom_test::EncoderTest {
 protected:
  SharpnessTest()
      : EncoderTest(GET_PARAM(0)), encoding_mode_(GET_PARAM(1)),
        cpu_used_(GET_PARAM(2)), sharpness_level_(GET_PARAM(3)), psnr_(0.0),
        nframes_(0) {}

  ~SharpnessTest() override = default;

  void SetUp() override {
    InitializeConfig(encoding_mode_);
    if (encoding_mode_ == ::libaom_test::kTwoPassGood) {
      cfg_.rc_target_bitrate = kBitrate;
      cfg_.g_lag_in_frames = 5;
    }
  }

  void BeginPassHook(unsigned int) override {
    psnr_ = 0.0;
    nframes_ = 0;
  }

  void PSNRPktHook(const aom_codec_cx_pkt_t *pkt) override {
    psnr_ += pkt->data.psnr.psnr[0];
    nframes_++;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() == 0) {
      encoder->Control(AOME_SET_CPUUSED, cpu_used_);
      encoder->Control(AOME_SET_SHARPNESS, sharpness_level_);
      if (encoding_mode_ == ::libaom_test::kTwoPassGood) {
        encoder->Control(AOME_SET_ENABLEAUTOALTREF, 1);
        encoder->Control(AOME_SET_ARNR_MAXFRAMES, 7);
        encoder->Control(AOME_SET_ARNR_STRENGTH, 5);
      } else if (encoding_mode_ == ::libaom_test::kAllIntra) {
        encoder->Control(AOME_SET_CQ_LEVEL, kCqLevel);
      }
    }
  }

  double GetAveragePsnr() const {
    if (nframes_) return psnr_ / nframes_;
    return 0.0;
  }

  double GetPsnrThreshold() {
    return kPsnrThreshold.at(encoding_mode_).at(cpu_used_).at(sharpness_level_);
  }

  void DoTest() {
    init_flags_ = AOM_CODEC_USE_PSNR;

    std::unique_ptr<libaom_test::VideoSource> video(
        new libaom_test::Y4mVideoSource("paris_352_288_30.y4m", 0, kFrames));
    ASSERT_NE(video, nullptr);

    ASSERT_NO_FATAL_FAILURE(RunLoop(video.get()));
    const double psnr = GetAveragePsnr();
    EXPECT_GT(psnr, GetPsnrThreshold())
        << "encoding mode = " << encoding_mode_ << ", cpu used = " << cpu_used_
        << ", sharpness level = " << sharpness_level_;
  }

 private:
  const libaom_test::TestMode encoding_mode_;
  const int cpu_used_;
  const int sharpness_level_;
  double psnr_;
  unsigned int nframes_;
};

class SharpnessTestLarge : public SharpnessTest {};

class SharpnessAllIntraTest : public SharpnessTest {};

class SharpnessAllIntraTestLarge : public SharpnessTest {};

TEST_P(SharpnessTestLarge, SharpnessPSNRTest) { DoTest(); }

TEST_P(SharpnessAllIntraTest, SharpnessPSNRTest) { DoTest(); }

TEST_P(SharpnessAllIntraTestLarge, SharpnessPSNRTest) { DoTest(); }

AV1_INSTANTIATE_TEST_SUITE(SharpnessTestLarge,
                           ::testing::Values(::libaom_test::kTwoPassGood),
                           ::testing::Values(2, 4, 6),  // cpu_used
                           ::testing::Values(2, 5));    // sharpness level

AV1_INSTANTIATE_TEST_SUITE(SharpnessAllIntraTest,
                           ::testing::Values(::libaom_test::kAllIntra),
                           ::testing::Values(6),   // cpu_used
                           ::testing::Values(4));  // sharpness level

AV1_INSTANTIATE_TEST_SUITE(SharpnessAllIntraTestLarge,
                           ::testing::Values(::libaom_test::kAllIntra),
                           ::testing::Values(3, 6, 9),  // cpu_used
                           ::testing::Values(2, 5));    // sharpness level

struct ScopedImage {
  ScopedImage() = default;
  ScopedImage(const ScopedImage &) = delete;
  ScopedImage &operator=(const ScopedImage &) = delete;
  aom_image_t img;
  bool allocated = false;
  ~ScopedImage() {
    if (allocated) aom_img_free(&img);
  }
};

struct ScopedCodec {
  ScopedCodec() = default;
  ScopedCodec(const ScopedCodec &) = delete;
  ScopedCodec &operator=(const ScopedCodec &) = delete;
  aom_codec_ctx_t ctx;
  bool initialized = false;
  ~ScopedCodec() {
    if (initialized) aom_codec_destroy(&ctx);
  }
};

void FillTestFrame(aom_image_t *img, int bit_depth, int frame_idx) {
  const unsigned int mask = (1u << bit_depth) - 1u;
  for (int plane = 0; plane < 3; ++plane) {
    const int w = img->d_w >> (plane == 0 ? 0 : img->x_chroma_shift);
    const int h = img->d_h >> (plane == 0 ? 0 : img->y_chroma_shift);
    for (int y = 0; y < h; ++y) {
      if (bit_depth > 8) {
        uint16_t *row = reinterpret_cast<uint16_t *>(img->planes[plane] +
                                                     y * img->stride[plane]);
        for (int x = 0; x < w; ++x) {
          row[x] = static_cast<uint16_t>(
              ((x * 7 + y * 13 + frame_idx * 17) << 2) & mask);
        }
      } else {
        uint8_t *row = img->planes[plane] + y * img->stride[plane];
        for (int x = 0; x < w; ++x) {
          row[x] =
              static_cast<uint8_t>((x * 7 + y * 13 + frame_idx * 17) & mask);
        }
      }
    }
  }
}

void RunInterAdjustRdcostTest(unsigned int usage, aom_bit_depth_t bit_depth,
                              bool is_444, int cpu_used, int sharpness,
                              aom_tune_metric tuning) {
  SCOPED_TRACE(::testing::Message()
               << "usage=" << usage << " bit_depth=" << bit_depth
               << " is_444=" << is_444 << " cpu_used=" << cpu_used
               << " sharpness=" << sharpness << " tuning=" << tuning);
  constexpr int kWidth = 192;
  constexpr int kHeight = 96;
  constexpr int kNumFrames = 3;

  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, usage));
  cfg.g_profile = is_444 ? 1 : 0;
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_threads = 2;
  cfg.g_bit_depth = bit_depth;
  cfg.g_input_bit_depth = bit_depth;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_min_quantizer = 52;
  cfg.rc_max_quantizer = 52;

  ScopedCodec codec;
  ASSERT_EQ(AOM_CODEC_OK,
            aom_codec_enc_init(
                &codec.ctx, iface, &cfg,
                bit_depth > AOM_BITS_8 ? AOM_CODEC_USE_HIGHBITDEPTH : 0));
  codec.initialized = true;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_control(&codec.ctx, AOME_SET_CQ_LEVEL, 52));
  ASSERT_EQ(AOM_CODEC_OK,
            aom_codec_control(&codec.ctx, AOME_SET_CPUUSED, cpu_used));
  ASSERT_EQ(AOM_CODEC_OK,
            aom_codec_control(&codec.ctx, AOME_SET_SHARPNESS, sharpness));
  ASSERT_EQ(AOM_CODEC_OK,
            aom_codec_control(&codec.ctx, AOME_SET_TUNING, tuning));
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_control(&codec.ctx, AV1E_SET_ROW_MT, 1));

  const aom_img_fmt_t fmt =
      is_444 ? (bit_depth > AOM_BITS_8 ? AOM_IMG_FMT_I44416 : AOM_IMG_FMT_I444)
             : (bit_depth > AOM_BITS_8 ? AOM_IMG_FMT_I42016 : AOM_IMG_FMT_I420);
  ScopedImage frame;
  ASSERT_NE(nullptr, aom_img_alloc(&frame.img, fmt, kWidth, kHeight, 16));
  frame.allocated = true;

  int encoded_frames = 0;
  int inter_frames = 0;
  auto drain_packets = [&]() {
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt =
               aom_codec_get_cx_data(&codec.ctx, &iter)) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        ++encoded_frames;
        if ((pkt->data.frame.flags & AOM_FRAME_IS_KEY) == 0) {
          ++inter_frames;
        }
      }
    }
  };
  for (int i = 0; i < kNumFrames; ++i) {
    FillTestFrame(&frame.img, bit_depth, i);
    ASSERT_EQ(AOM_CODEC_OK, aom_codec_encode(&codec.ctx, &frame.img, i, 1, 0));
    drain_packets();
  }
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_encode(&codec.ctx, nullptr, 0, 0, 0));
  drain_packets();
  EXPECT_EQ(encoded_frames, kNumFrames);
  EXPECT_GT(inter_frames, 0);
}

TEST(SharpnessInterRegressionTest, AdjustRdcostInterSanitizerClean) {
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_GOOD_QUALITY, AOM_BITS_8, false, 3, 3, AOM_TUNE_PSNR));
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_GOOD_QUALITY, AOM_BITS_8, false, 4, 0, AOM_TUNE_PSNR));
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_REALTIME, AOM_BITS_8, true, 6, 3, AOM_TUNE_PSNR));
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_REALTIME, AOM_BITS_8, true, 6, 0, AOM_TUNE_IQ));
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_GOOD_QUALITY, AOM_BITS_8, false, 6, 0, AOM_TUNE_IQ));
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_GOOD_QUALITY, AOM_BITS_8, false, 3, 0, AOM_TUNE_SSIMULACRA2));
#if CONFIG_AV1_HIGHBITDEPTH
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_GOOD_QUALITY, AOM_BITS_10, false, 3, 3, AOM_TUNE_PSNR));
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_REALTIME, AOM_BITS_10, true, 6, 3, AOM_TUNE_PSNR));
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_REALTIME, AOM_BITS_10, true, 6, 0, AOM_TUNE_SSIMULACRA2));
  ASSERT_NO_FATAL_FAILURE(RunInterAdjustRdcostTest(
      AOM_USAGE_GOOD_QUALITY, AOM_BITS_10, false, 6, 0, AOM_TUNE_IQ));
#endif
}
}  // namespace
