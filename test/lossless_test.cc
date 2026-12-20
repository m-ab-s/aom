/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved.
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
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"

#include "aom/aom_image.h"
#include "aom/aomcx.h"
#include "test/codec_factory.h"
#include "test/encode_test_driver.h"
#include "test/i420_video_source.h"
#include "test/util.h"
#include "test/video_source.h"
#include "test/y4m_video_source.h"

namespace {

const int kMaxPsnr = 100;

class LosslessTestLarge
    : public ::libaom_test::CodecTestWith3Params<libaom_test::TestMode,
                                                 aom_rc_mode, int>,
      public ::libaom_test::EncoderTest {
 protected:
  LosslessTestLarge()
      : EncoderTest(GET_PARAM(0)), psnr_(kMaxPsnr), nframes_(0),
        encoding_mode_(GET_PARAM(1)), rc_end_usage_(GET_PARAM(2)),
        cpu_used_(GET_PARAM(3)) {}

  ~LosslessTestLarge() override = default;

  void SetUp() override {
    InitializeConfig(encoding_mode_);
    cfg_.rc_end_usage = rc_end_usage_;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() == 0) {
      // Only call Control if quantizer > 0 to verify that using quantizer
      // alone will activate lossless
      if (cfg_.rc_max_quantizer > 0 || cfg_.rc_min_quantizer > 0) {
        encoder->Control(AV1E_SET_LOSSLESS, 1);
      }
      encoder->Control(AOME_SET_CPUUSED, cpu_used_);
    }
  }

  void BeginPassHook(unsigned int /*pass*/) override {
    psnr_ = kMaxPsnr;
    nframes_ = 0;
  }

  void PSNRPktHook(const aom_codec_cx_pkt_t *pkt) override {
    if (pkt->data.psnr.psnr[0] < psnr_) psnr_ = pkt->data.psnr.psnr[0];
  }

  double GetMinPsnr() const { return psnr_; }

  bool HandleDecodeResult(const aom_codec_err_t res_dec,
                          libaom_test::Decoder *decoder) override {
    EXPECT_EQ(AOM_CODEC_OK, res_dec) << decoder->DecodeError();
    if (AOM_CODEC_OK == res_dec) {
      aom_codec_ctx_t *ctx_dec = decoder->GetDecoder();
      AOM_CODEC_CONTROL_TYPECHECKED(ctx_dec, AOMD_GET_LAST_QUANTIZER,
                                    &base_qindex_);
      EXPECT_EQ(base_qindex_, 0)
          << "Error: Base_qindex is non zero for lossless coding";
    }
    return AOM_CODEC_OK == res_dec;
  }

  void TestLosslessEncoding();
  void TestLosslessEncodingVGALag0();
  void TestLosslessEncoding444();
  void TestLosslessEncodingCtrl();

 private:
  double psnr_;
  unsigned int nframes_;
  libaom_test::TestMode encoding_mode_;
  aom_rc_mode rc_end_usage_;
  int cpu_used_;
  int base_qindex_;
};

void LosslessTestLarge::TestLosslessEncoding() {
  const aom_rational timebase = { 33333333, 1000000000 };
  cfg_.g_timebase = timebase;
  cfg_.rc_target_bitrate = 2000;
  cfg_.g_lag_in_frames = 25;
  cfg_.rc_min_quantizer = 0;
  cfg_.rc_max_quantizer = 0;

  init_flags_ = AOM_CODEC_USE_PSNR;

  // intentionally changed the dimension for better testing coverage
  libaom_test::I420VideoSource video("hantro_collage_w352h288.yuv", 352, 288,
                                     timebase.den, timebase.num, 0, 5);
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  const double psnr_lossless = GetMinPsnr();
  EXPECT_GE(psnr_lossless, kMaxPsnr);
}

void LosslessTestLarge::TestLosslessEncodingVGALag0() {
  const aom_rational timebase = { 33333333, 1000000000 };
  cfg_.g_timebase = timebase;
  cfg_.rc_target_bitrate = 2000;
  cfg_.g_lag_in_frames = 0;
  cfg_.rc_min_quantizer = 0;
  cfg_.rc_max_quantizer = 0;

  init_flags_ = AOM_CODEC_USE_PSNR;

  libaom_test::I420VideoSource video("niklas_640_480_30.yuv", 640, 480,
                                     timebase.den, timebase.num, 0, 30);
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  const double psnr_lossless = GetMinPsnr();
  EXPECT_GE(psnr_lossless, kMaxPsnr);
}

void LosslessTestLarge::TestLosslessEncoding444() {
  libaom_test::Y4mVideoSource video("rush_hour_444.y4m", 0, 5);

  cfg_.g_profile = 1;
  cfg_.g_timebase = video.timebase();
  cfg_.rc_target_bitrate = 2000;
  cfg_.g_lag_in_frames = 25;
  cfg_.rc_min_quantizer = 0;
  cfg_.rc_max_quantizer = 0;

  init_flags_ = AOM_CODEC_USE_PSNR;

  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  const double psnr_lossless = GetMinPsnr();
  EXPECT_GE(psnr_lossless, kMaxPsnr);
}

void LosslessTestLarge::TestLosslessEncodingCtrl() {
  const aom_rational timebase = { 33333333, 1000000000 };
  cfg_.g_timebase = timebase;
  cfg_.rc_target_bitrate = 2000;
  cfg_.g_lag_in_frames = 25;
  // Intentionally set Q > 0, to make sure control can be used to activate
  // lossless
  cfg_.rc_min_quantizer = 10;
  cfg_.rc_max_quantizer = 20;

  init_flags_ = AOM_CODEC_USE_PSNR;

  libaom_test::I420VideoSource video("hantro_collage_w352h288.yuv", 352, 288,
                                     timebase.den, timebase.num, 0, 5);
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  const double psnr_lossless = GetMinPsnr();
  EXPECT_GE(psnr_lossless, kMaxPsnr);
}

TEST_P(LosslessTestLarge, TestLosslessEncoding) { TestLosslessEncoding(); }

TEST_P(LosslessTestLarge, TestLosslessEncodingVGALag0) {
  TestLosslessEncodingVGALag0();
}

TEST_P(LosslessTestLarge, TestLosslessEncoding444) {
  TestLosslessEncoding444();
}

TEST_P(LosslessTestLarge, TestLosslessEncodingCtrl) {
  TestLosslessEncodingCtrl();
}

class LosslessAllIntraTestLarge : public LosslessTestLarge {};

TEST_P(LosslessAllIntraTestLarge, TestLosslessEncodingCtrl) {
  const aom_rational timebase = { 33333333, 1000000000 };
  cfg_.g_timebase = timebase;
  // Intentionally set Q > 0, to make sure control can be used to activate
  // lossless
  cfg_.rc_min_quantizer = 10;
  cfg_.rc_max_quantizer = 20;

  init_flags_ = AOM_CODEC_USE_PSNR;

  libaom_test::I420VideoSource video("hantro_collage_w352h288.yuv", 352, 288,
                                     timebase.den, timebase.num, 0, 5);
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  const double psnr_lossless = GetMinPsnr();
  EXPECT_GE(psnr_lossless, kMaxPsnr);
}

using LosslessRealtimeTestLarge = LosslessTestLarge;

TEST_P(LosslessRealtimeTestLarge, TestLosslessEncoding) {
  TestLosslessEncoding();
}

TEST_P(LosslessRealtimeTestLarge, TestLosslessEncodingVGALag0) {
  TestLosslessEncodingVGALag0();
}

TEST_P(LosslessRealtimeTestLarge, TestLosslessEncoding444) {
  TestLosslessEncoding444();
}

TEST_P(LosslessRealtimeTestLarge, TestLosslessEncodingCtrl) {
  TestLosslessEncodingCtrl();
}

AV1_INSTANTIATE_TEST_SUITE(LosslessTestLarge,
                           ::testing::Values(::libaom_test::kOnePassGood,
                                             ::libaom_test::kTwoPassGood),
                           ::testing::Values(AOM_Q, AOM_VBR, AOM_CBR, AOM_CQ),
                           ::testing::Values(0));  // cpu_used

AV1_INSTANTIATE_TEST_SUITE(LosslessAllIntraTestLarge,
                           ::testing::Values(::libaom_test::kAllIntra),
                           ::testing::Values(AOM_Q),
                           ::testing::Values(6, 9));  // cpu_used

AV1_INSTANTIATE_TEST_SUITE(LosslessRealtimeTestLarge,
                           ::testing::Values(::libaom_test::kRealTime),
                           ::testing::Values(AOM_Q, AOM_VBR, AOM_CBR, AOM_CQ),
                           ::testing::Range(6, 11));  // cpu_used

#if CONFIG_AV1_HIGHBITDEPTH
uint16_t ExpectedHighbdSkipModeSample(unsigned int frame, int plane, int row,
                                      int col, int bit_depth) {
  const uint16_t base = static_cast<uint16_t>(1 << (bit_depth - 1));
  if (plane == 0 && (frame == 1 || frame == 3) && row == 8 && col == 8) {
    return base + 1;
  }
  if (plane == 0 && (frame == 2 || frame == 4) && row == 8 && col == 9) {
    return base + 2;
  }
  if (plane == 1 && frame == 5 && row == 4 && col == 4) {
    return base + 1;
  }
  if (plane == 2 && frame == 6 && row == 4 && col == 4) {
    return base + 2;
  }
  return base;
}

class HighbdSkipModeVideoSource : public ::libaom_test::DummyVideoSource {
 public:
  explicit HighbdSkipModeVideoSource(int bit_depth) : bit_depth_(bit_depth) {
    SetSize(64, 64);
    SetImageFormat(AOM_IMG_FMT_I42016);
    set_limit(7);
  }

 protected:
  void FillFrame() override {
    if (!img_) return;
    for (int p = 0; p < 3; ++p) {
      const int h = (p == 0) ? static_cast<int>(img_->d_h)
                             : static_cast<int>((img_->d_h + 1) / 2);
      const int w = (p == 0) ? static_cast<int>(img_->d_w)
                             : static_cast<int>((img_->d_w + 1) / 2);
      for (int r = 0; r < h; ++r) {
        uint16_t *row =
            reinterpret_cast<uint16_t *>(img_->planes[p] + r * img_->stride[p]);
        for (int c = 0; c < w; ++c) {
          row[c] = ExpectedHighbdSkipModeSample(frame_, p, r, c, bit_depth_);
        }
      }
    }
  }

 private:
  int bit_depth_;
};

// Regression test for Bug 387472912: skip_mode_rd() must not treat non-zero
// 10-bit/12-bit residual SSE that rounds to 0 under 8-bit scaling as lossless.
class LosslessHighbdSkipModeTest
    : public ::libaom_test::CodecTestWith3Params<libaom_test::TestMode, int,
                                                 int>,
      public ::libaom_test::EncoderTest {
 protected:
  LosslessHighbdSkipModeTest()
      : EncoderTest(GET_PARAM(0)), encoding_mode_(GET_PARAM(1)),
        bit_depth_(GET_PARAM(2)), cpu_used_(GET_PARAM(3)), max_sse_(0),
        min_psnr_(kMaxPsnr), last_frame_pts_(0), decoded_frames_(0) {}

  void SetUp() override {
    InitializeConfig(encoding_mode_);
    cfg_.rc_end_usage = AOM_Q;
    cfg_.g_lag_in_frames = 25;
    cfg_.g_profile = (bit_depth_ == 12) ? 2 : 0;
    cfg_.g_input_bit_depth = bit_depth_;
    cfg_.g_bit_depth = (bit_depth_ == 12) ? AOM_BITS_12 : AOM_BITS_10;
    init_flags_ = AOM_CODEC_USE_PSNR | AOM_CODEC_USE_HIGHBITDEPTH;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() == 0) {
      encoder->Control(AV1E_SET_LOSSLESS, 1);
      encoder->Control(AOME_SET_CPUUSED, cpu_used_);
    }
  }

  void BeginPassHook(unsigned int /*pass*/) override {
    max_sse_ = 0;
    min_psnr_ = kMaxPsnr;
    last_frame_pts_ = 0;
    decoded_frames_ = 0;
  }

  void FramePktHook(const aom_codec_cx_pkt_t *pkt) override {
    last_frame_pts_ = pkt->data.frame.pts;
  }

  void PSNRPktHook(const aom_codec_cx_pkt_t *pkt) override {
    max_sse_ = std::max(max_sse_, pkt->data.psnr.sse[0]);
    if (pkt->data.psnr.psnr[0] < min_psnr_) {
      min_psnr_ = pkt->data.psnr.psnr[0];
    }
  }

  void DecompressedFrameHook(const aom_image_t &img,
                             aom_codec_pts_t /*pts*/) override {
    ++decoded_frames_;
    ASSERT_EQ(img.fmt, AOM_IMG_FMT_I42016);
    ASSERT_EQ(img.d_w, 64u);
    ASSERT_EQ(img.d_h, 64u);
    // The passed-in pts reflects the lagged input cursor, so use the display
    // pts recorded in FramePktHook() for the emitted packet.
    const unsigned int frame = static_cast<unsigned int>(last_frame_pts_);
    for (int p = 0; p < 3; ++p) {
      const int h = (p == 0) ? static_cast<int>(img.d_h)
                             : static_cast<int>((img.d_h + 1) / 2);
      const int w = (p == 0) ? static_cast<int>(img.d_w)
                             : static_cast<int>((img.d_w + 1) / 2);
      for (int r = 0; r < h; ++r) {
        const uint16_t *row = reinterpret_cast<const uint16_t *>(
            img.planes[p] + r * img.stride[p]);
        for (int c = 0; c < w; ++c) {
          ASSERT_EQ(row[c],
                    ExpectedHighbdSkipModeSample(frame, p, r, c, bit_depth_))
              << "Mismatch at frame=" << frame << " plane=" << p << " row=" << r
              << " col=" << c;
        }
      }
    }
  }

  int bit_depth() const { return bit_depth_; }
  uint64_t max_sse() const { return max_sse_; }
  double min_psnr() const { return min_psnr_; }
  unsigned int decoded_frames() const { return decoded_frames_; }

 private:
  libaom_test::TestMode encoding_mode_;
  int bit_depth_;
  int cpu_used_;
  uint64_t max_sse_;
  double min_psnr_;
  aom_codec_pts_t last_frame_pts_;
  unsigned int decoded_frames_;
};

TEST_P(LosslessHighbdSkipModeTest, SmallResidualNotSkipped) {
  HighbdSkipModeVideoSource video(bit_depth());
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  EXPECT_EQ(max_sse(), 0u);
  EXPECT_GE(min_psnr(), kMaxPsnr);
  EXPECT_EQ(decoded_frames(), 7u);
}

AV1_INSTANTIATE_TEST_SUITE(LosslessHighbdSkipModeTest,
                           ::testing::Values(::libaom_test::kOnePassGood,
                                             ::libaom_test::kTwoPassGood),
                           ::testing::Values(10, 12), ::testing::Values(1, 4));
#endif  // CONFIG_AV1_HIGHBITDEPTH

#if !CONFIG_REALTIME_ONLY
constexpr int kTemporalFilterFrameSize = 64;
constexpr unsigned int kTemporalFilterNumFrames = 17;

enum class TemporalFilterPattern {
  // Moving block in the lower half keeps internal ARFs enabled while an
  // isolated delta on frame 8 exercises INTNL_ARF_UPDATE ->
  // INTNL_OVERLAY_UPDATE.
  kInternalArf,
  // Static background with isolated +2 deltas on frame 16 exercises
  // ARF_UPDATE -> OVERLAY_UPDATE for both enable_overlay=0 and
  // enable_overlay=1. A 64x64 frame is a single TF_BLOCK_SIZE (BLOCK_64X64)
  // block, so std == 0 < mean * 1.2 and mean < 11.2 hold in
  // av1_check_show_filtered_frame().
  kArfOverlay,
};

uint16_t ExpectedTemporalFilterSample(unsigned int frame, int plane, int row,
                                      int col, int bit_depth,
                                      TemporalFilterPattern pattern) {
  const uint16_t base = static_cast<uint16_t>(1 << (bit_depth - 1));
  if (plane != AOM_PLANE_Y) return base;
  if (pattern == TemporalFilterPattern::kInternalArf) {
    if (frame == 8 && row == 16 && col == 16) {
      return static_cast<uint16_t>(base + 2);
    }
    const int block_col = static_cast<int>(frame) * 2;
    if (row >= 32 && row < 48 && col >= block_col && col < block_col + 16) {
      return static_cast<uint16_t>(base + (60 << (bit_depth - 8)));
    }
    return base;
  }
  if (frame == 16) {
    // Place 1 << (2 * (bit_depth - 8)) isolated +2 pixels so bit-depth-scaled
    // block SSE stays in [1, 4] (< 11.2) across 8-, 10-, and 12-bit encodes.
    // Because 64x64 is a single TF block (std == 0), this satisfies
    // mean < 11.2 && std < mean * 1.2 even when enable_overlay=1.
    const int side = 1 << (bit_depth - 8);
    const int step = kTemporalFilterFrameSize / side;
    if ((row % step) == 0 && (col % step) == 0) {
      return static_cast<uint16_t>(base + 2);
    }
  }
  return base;
}

void ExpectTemporalFilterFrameEq(const aom_image_t &img, unsigned int frame,
                                 int bit_depth, TemporalFilterPattern pattern) {
  const aom_img_fmt_t expected_fmt =
      bit_depth > 8 ? AOM_IMG_FMT_I42016 : AOM_IMG_FMT_I420;
  ASSERT_EQ(img.fmt, expected_fmt);
  ASSERT_EQ(img.d_w, static_cast<unsigned int>(kTemporalFilterFrameSize));
  ASSERT_EQ(img.d_h, static_cast<unsigned int>(kTemporalFilterFrameSize));
  for (int p = 0; p < 3; ++p) {
    const int h = (p == AOM_PLANE_Y) ? static_cast<int>(img.d_h)
                                     : static_cast<int>((img.d_h + 1) / 2);
    const int w = (p == AOM_PLANE_Y) ? static_cast<int>(img.d_w)
                                     : static_cast<int>((img.d_w + 1) / 2);
    for (int r = 0; r < h; ++r) {
      for (int c = 0; c < w; ++c) {
        const uint16_t actual = bit_depth > 8
                                    ? reinterpret_cast<const uint16_t *>(
                                          img.planes[p] + r * img.stride[p])[c]
                                    : img.planes[p][r * img.stride[p] + c];
        ASSERT_EQ(actual, ExpectedTemporalFilterSample(frame, p, r, c,
                                                       bit_depth, pattern))
            << "Mismatch at frame=" << frame << " plane=" << p << " row=" << r
            << " col=" << c;
      }
    }
  }
}

class LosslessTemporalFilterVideoSource
    : public ::libaom_test::DummyVideoSource {
 public:
  LosslessTemporalFilterVideoSource(int bit_depth,
                                    TemporalFilterPattern pattern)
      : bit_depth_(bit_depth), pattern_(pattern) {
    SetSize(kTemporalFilterFrameSize, kTemporalFilterFrameSize);
    SetImageFormat(bit_depth_ > 8 ? AOM_IMG_FMT_I42016 : AOM_IMG_FMT_I420);
    set_limit(kTemporalFilterNumFrames);
  }

 protected:
  void FillFrame() override {
    if (!img_) return;
    for (int p = 0; p < 3; ++p) {
      const int h = (p == AOM_PLANE_Y) ? static_cast<int>(img_->d_h)
                                       : static_cast<int>((img_->d_h + 1) / 2);
      const int w = (p == AOM_PLANE_Y) ? static_cast<int>(img_->d_w)
                                       : static_cast<int>((img_->d_w + 1) / 2);
      for (int r = 0; r < h; ++r) {
        if (bit_depth_ > 8) {
          uint16_t *const row = reinterpret_cast<uint16_t *>(
              img_->planes[p] + r * img_->stride[p]);
          for (int c = 0; c < w; ++c) {
            row[c] = ExpectedTemporalFilterSample(frame_, p, r, c, bit_depth_,
                                                  pattern_);
          }
        } else {
          uint8_t *const row = img_->planes[p] + r * img_->stride[p];
          for (int c = 0; c < w; ++c) {
            row[c] = static_cast<uint8_t>(ExpectedTemporalFilterSample(
                frame_, p, r, c, bit_depth_, pattern_));
          }
        }
      }
    }
  }

 private:
  int bit_depth_;
  TemporalFilterPattern pattern_;
};

// Regression test for Bug 599142791: ARF and internal-ARF temporal filtering
// must be disabled in lossless mode so show_existing_frame does not emit
// temporally filtered (lossy) output.
class LosslessTemporalFilterTest
    : public ::libaom_test::CodecTestWith4Params<libaom_test::TestMode,
                                                 aom_rc_mode, int, int>,
      public ::libaom_test::EncoderTest {
 protected:
  LosslessTemporalFilterTest()
      : EncoderTest(GET_PARAM(0)), encoding_mode_(GET_PARAM(1)),
        rc_end_usage_(GET_PARAM(2)), bit_depth_(GET_PARAM(3)),
        enable_overlay_(GET_PARAM(4)),
        pattern_(TemporalFilterPattern::kArfOverlay), max_sse_(0),
        min_psnr_(kMaxPsnr), last_frame_pts_(0), decoded_frames_(0) {}

  void SetUp() override {
    InitializeConfig(encoding_mode_);
    cfg_.rc_end_usage = rc_end_usage_;
    if (rc_end_usage_ == AOM_VBR) {
      cfg_.rc_target_bitrate = 2000;
    }
    cfg_.g_lag_in_frames = 25;
    cfg_.g_profile = (bit_depth_ == 12) ? 2 : 0;
    cfg_.g_input_bit_depth = bit_depth_;
    cfg_.g_bit_depth = static_cast<aom_bit_depth_t>(bit_depth_);
    init_flags_ = AOM_CODEC_USE_PSNR;
    if (bit_depth_ > 8) {
      init_flags_ |= AOM_CODEC_USE_HIGHBITDEPTH;
    }
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() == 0) {
      encoder->Control(AV1E_SET_LOSSLESS, 1);
      encoder->Control(AOME_SET_CPUUSED, 4);
      encoder->Control(AV1E_SET_ENABLE_OVERLAY, enable_overlay_);
      if (rc_end_usage_ == AOM_Q) {
        // In AOM_Q mode, get_q() in temporal_filter.c reads rc_cfg.cq_level
        // even when lossless forces q=0, so a non-zero cq_level reproduces
        // strong 8-bit ARF/internal-ARF filtering before the fix.
        encoder->Control(AOME_SET_CQ_LEVEL, 30);
      }
    }
  }

  void BeginPassHook(unsigned int /*pass*/) override {
    max_sse_ = 0;
    min_psnr_ = kMaxPsnr;
    last_frame_pts_ = 0;
    decoded_frames_ = 0;
  }

  void FramePktHook(const aom_codec_cx_pkt_t *pkt) override {
    last_frame_pts_ = pkt->data.frame.pts;
  }

  void PSNRPktHook(const aom_codec_cx_pkt_t *pkt) override {
    max_sse_ = std::max(max_sse_, pkt->data.psnr.sse[0]);
    if (pkt->data.psnr.psnr[0] < min_psnr_) {
      min_psnr_ = pkt->data.psnr.psnr[0];
    }
  }

  void DecompressedFrameHook(const aom_image_t &img,
                             aom_codec_pts_t /*pts*/) override {
    ++decoded_frames_;
    // The passed-in pts reflects the lagged input cursor, so use the display
    // pts recorded in FramePktHook() for the emitted packet.
    const unsigned int frame = static_cast<unsigned int>(last_frame_pts_);
    ASSERT_NO_FATAL_FAILURE(
        ExpectTemporalFilterFrameEq(img, frame, bit_depth_, pattern_));
  }

  void RunPattern(TemporalFilterPattern pattern) {
    pattern_ = pattern;
    LosslessTemporalFilterVideoSource video(bit_depth_, pattern_);
    ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
    EXPECT_EQ(max_sse_, 0u);
    EXPECT_GE(min_psnr_, kMaxPsnr);
    EXPECT_EQ(decoded_frames_, kTemporalFilterNumFrames);
  }

 private:
  libaom_test::TestMode encoding_mode_;
  aom_rc_mode rc_end_usage_;
  int bit_depth_;
  int enable_overlay_;
  TemporalFilterPattern pattern_;
  uint64_t max_sse_;
  double min_psnr_;
  aom_codec_pts_t last_frame_pts_;
  unsigned int decoded_frames_;
};

TEST_P(LosslessTemporalFilterTest, InternalArfNotFiltered) {
  RunPattern(TemporalFilterPattern::kInternalArf);
}

TEST_P(LosslessTemporalFilterTest, ArfOverlayNotFiltered) {
  RunPattern(TemporalFilterPattern::kArfOverlay);
}

AV1_INSTANTIATE_TEST_SUITE(LosslessTemporalFilterTest,
                           ::testing::Values(::libaom_test::kOnePassGood,
                                             ::libaom_test::kTwoPassGood),
                           ::testing::Values(AOM_Q), ::testing::Values(8),
                           ::testing::Values(0, 1));

#if CONFIG_AV1_HIGHBITDEPTH
INSTANTIATE_TEST_SUITE_P(
    AV1Highbd, LosslessTemporalFilterTest,
    ::testing::Combine(
        ::testing::Values(
            static_cast<const libaom_test::CodecFactory *>(&libaom_test::kAV1)),
        ::testing::Values(::libaom_test::kOnePassGood,
                          ::libaom_test::kTwoPassGood),
        ::testing::Values(AOM_VBR), ::testing::Values(10, 12),
        ::testing::Values(0, 1)));
#endif  // CONFIG_AV1_HIGHBITDEPTH

// Tests toggling AV1E_SET_LOSSLESS between initial av1_tf_info_alloc() on
// frame 0 and actual frame encoding (g_lag_in_frames = 25 > 17 input frames,
// so all frames remain buffered in lookahead until flush). Verifies:
// - lossy -> lossless skips av1_tf_info_filtering() and matches an
//   always-lossless 1-pass encode bit-for-bit;
// - lossless -> lossy lazily allocates tf_buf[], restores KF/ARF filtering to
//   match an always-lossy 1-pass encode bit-for-bit, and frees tf_buf[] and
//   tf_buf_second_arf cleanly without leaking.
class LosslessTemporalFilterToggleTest
    : public ::libaom_test::CodecTestWith2Params<libaom_test::TestMode, bool>,
      public ::libaom_test::EncoderTest {
 protected:
  LosslessTemporalFilterToggleTest()
      : EncoderTest(GET_PARAM(0)), encoding_mode_(GET_PARAM(1)),
        start_lossless_(GET_PARAM(2)), toggle_at_frame1_(true),
        pattern_(TemporalFilterPattern::kInternalArf), last_frame_pts_(0),
        decoded_frames_(0) {}

  void SetUp() override {
    InitializeConfig(encoding_mode_);
    cfg_.rc_end_usage = AOM_Q;
    cfg_.g_lag_in_frames = 25;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    const int target_lossless = start_lossless_ ? 0 : 1;
    if (video->frame() == 0) {
      encoder->Control(AOME_SET_CPUUSED, 4);
      encoder->Control(AOME_SET_CQ_LEVEL, 30);
      encoder->Control(AV1E_SET_LOSSLESS, toggle_at_frame1_
                                              ? (start_lossless_ ? 1 : 0)
                                              : target_lossless);
    } else if (toggle_at_frame1_ && video->frame() == 1) {
      // Frame 0 ran av1_tf_info_alloc() with start_lossless_ while all frames
      // remain buffered in lookahead (lag=25 > 17). Toggle to target_lossless
      // before any frame is encoded.
      encoder->Control(AV1E_SET_LOSSLESS, target_lossless);
    }
  }

  void BeginPassHook(unsigned int /*pass*/) override {
    last_frame_pts_ = 0;
    decoded_frames_ = 0;
    bitstream_.clear();
  }

  void FramePktHook(const aom_codec_cx_pkt_t *pkt) override {
    last_frame_pts_ = pkt->data.frame.pts;
    const auto *const buf = static_cast<const uint8_t *>(pkt->data.frame.buf);
    bitstream_.insert(bitstream_.end(), buf, buf + pkt->data.frame.sz);
  }

  void DecompressedFrameHook(const aom_image_t &img,
                             aom_codec_pts_t /*pts*/) override {
    ++decoded_frames_;
    if (start_lossless_) return;
    // The passed-in pts reflects the lagged input cursor, so use the display
    // pts recorded in FramePktHook() for the emitted packet.
    const unsigned int frame = static_cast<unsigned int>(last_frame_pts_);
    ASSERT_NO_FATAL_FAILURE(
        ExpectTemporalFilterFrameEq(img, frame, 8, pattern_));
  }

  void RunToggle(TemporalFilterPattern pattern) {
    pattern_ = pattern;
    toggle_at_frame1_ = true;
    LosslessTemporalFilterVideoSource toggled_video(8, pattern_);
    ASSERT_NO_FATAL_FAILURE(RunLoop(&toggled_video));
    EXPECT_EQ(decoded_frames_, kTemporalFilterNumFrames);
    const std::vector<uint8_t> toggled_bitstream = bitstream_;

    if (encoding_mode_ == ::libaom_test::kOnePassGood) {
      // In 1-pass mode (lag=25 > 17 frames), no frame is coded before frame 1,
      // so the toggled encode must match an encode configured with the target
      // lossless mode from frame 0 bit-for-bit.
      toggle_at_frame1_ = false;
      LosslessTemporalFilterVideoSource ref_video(8, pattern_);
      ASSERT_NO_FATAL_FAILURE(RunLoop(&ref_video));
      EXPECT_EQ(decoded_frames_, kTemporalFilterNumFrames);
      EXPECT_EQ(toggled_bitstream, bitstream_);
    }
  }

 private:
  libaom_test::TestMode encoding_mode_;
  bool start_lossless_;
  bool toggle_at_frame1_;
  TemporalFilterPattern pattern_;
  aom_codec_pts_t last_frame_pts_;
  unsigned int decoded_frames_;
  std::vector<uint8_t> bitstream_;
};

TEST_P(LosslessTemporalFilterToggleTest, InternalArfToggle) {
  RunToggle(TemporalFilterPattern::kInternalArf);
}

TEST_P(LosslessTemporalFilterToggleTest, ArfOverlayToggle) {
  RunToggle(TemporalFilterPattern::kArfOverlay);
}

AV1_INSTANTIATE_TEST_SUITE(LosslessTemporalFilterToggleTest,
                           ::testing::Values(::libaom_test::kOnePassGood,
                                             ::libaom_test::kTwoPassGood),
                           ::testing::Bool());
#endif  // !CONFIG_REALTIME_ONLY
}  // namespace
