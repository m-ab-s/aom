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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "config/aom_config.h"
#include "aom/aom_codec.h"
#include "aom/aom_decoder.h"
#include "aom/aom_encoder.h"
#include "aom/aom_image.h"
#include "aom/aomcx.h"
#include "aom/aomdx.h"
#include "av1/common/enums.h"
#include "gtest/gtest.h"
#include "test/codec_factory.h"
#include "test/encode_test_driver.h"
#include "test/md5_helper.h"
#include "test/util.h"
#include "test/video_source.h"
#include "test/y4m_video_source.h"
#include "test/yuv_video_source.h"
#include "av1/encoder/enc_enums.h"
#include "av1/encoder/firstpass.h"
#if CONFIG_MULTITHREAD && !CONFIG_REALTIME_ONLY
#include "av1/encoder/encoder.h"
#include "av1/encoder/ethread.h"
#endif  // CONFIG_MULTITHREAD && !CONFIG_REALTIME_ONLY

namespace {
const unsigned int kCqLevel = 18;

#if !CONFIG_REALTIME_ONLY
const size_t kFirstPassStatsSz = sizeof(FIRSTPASS_STATS);
class AVxFirstPassEncoderThreadTest
    : public ::libaom_test::CodecTestWith4Params<libaom_test::TestMode, int,
                                                 int, int>,
      public ::libaom_test::EncoderTest {
 protected:
  AVxFirstPassEncoderThreadTest()
      : EncoderTest(GET_PARAM(0)), encoder_initialized_(false),
        encoding_mode_(GET_PARAM(1)), set_cpu_used_(GET_PARAM(2)),
        tile_rows_(GET_PARAM(3)), tile_cols_(GET_PARAM(4)) {
    init_flags_ = AOM_CODEC_USE_PSNR;

    row_mt_ = 1;
    firstpass_stats_.buf = nullptr;
    firstpass_stats_.sz = 0;
  }
  ~AVxFirstPassEncoderThreadTest() override { free(firstpass_stats_.buf); }

  void SetUp() override {
    InitializeConfig(encoding_mode_);

    cfg_.g_lag_in_frames = 35;
    cfg_.rc_end_usage = AOM_VBR;
    cfg_.rc_2pass_vbr_minsection_pct = 5;
    cfg_.rc_2pass_vbr_maxsection_pct = 2000;
    cfg_.rc_max_quantizer = 56;
    cfg_.rc_min_quantizer = 0;
  }

  void BeginPassHook(unsigned int /*pass*/) override {
    encoder_initialized_ = false;
    abort_ = false;
  }

  void EndPassHook() override {
    // For first pass stats test, only run first pass encoder.
    if (cfg_.g_pass == AOM_RC_FIRST_PASS) abort_ = true;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource * /*video*/,
                          ::libaom_test::Encoder *encoder) override {
    if (!encoder_initialized_) {
      // Encode in 2-pass mode.
      SetTileSize(encoder);
      encoder->Control(AV1E_SET_ROW_MT, row_mt_);
      encoder->Control(AOME_SET_CPUUSED, set_cpu_used_);
      encoder->Control(AOME_SET_ENABLEAUTOALTREF, 1);
      encoder->Control(AOME_SET_ARNR_MAXFRAMES, 7);
      encoder->Control(AOME_SET_ARNR_STRENGTH, 5);
      encoder->Control(AV1E_SET_FRAME_PARALLEL_DECODING, 0);

      encoder_initialized_ = true;
    }
  }

  virtual void SetTileSize(libaom_test::Encoder *encoder) {
    encoder->Control(AV1E_SET_TILE_COLUMNS, tile_cols_);
    encoder->Control(AV1E_SET_TILE_ROWS, tile_rows_);
  }

  void StatsPktHook(const aom_codec_cx_pkt_t *pkt) override {
    const uint8_t *const pkt_buf =
        reinterpret_cast<uint8_t *>(pkt->data.twopass_stats.buf);
    const size_t pkt_size = pkt->data.twopass_stats.sz;

    // First pass stats size equals sizeof(FIRSTPASS_STATS)
    EXPECT_EQ(pkt_size, kFirstPassStatsSz)
        << "Error: First pass stats size doesn't equal kFirstPassStatsSz";

    firstpass_stats_.buf =
        realloc(firstpass_stats_.buf, firstpass_stats_.sz + pkt_size);
    ASSERT_NE(firstpass_stats_.buf, nullptr);
    memcpy((uint8_t *)firstpass_stats_.buf + firstpass_stats_.sz, pkt_buf,
           pkt_size);
    firstpass_stats_.sz += pkt_size;
  }

  void DoTest();

  bool encoder_initialized_;
  ::libaom_test::TestMode encoding_mode_;
  int set_cpu_used_;
  int tile_rows_;
  int tile_cols_;
  int row_mt_;
  aom_fixed_buf_t firstpass_stats_;
};

static void compare_fp_stats_md5(aom_fixed_buf_t *fp_stats) {
  // fp_stats consists of 2 set of first pass encoding stats. These 2 set of
  // stats are compared to check if the stats match.
  uint8_t *stats1 = reinterpret_cast<uint8_t *>(fp_stats->buf);
  uint8_t *stats2 = stats1 + fp_stats->sz / 2;
  ::libaom_test::MD5 md5_row_mt_0, md5_row_mt_1;

  md5_row_mt_0.Add(stats1, fp_stats->sz / 2);
  const char *md5_row_mt_0_str = md5_row_mt_0.Get();

  md5_row_mt_1.Add(stats2, fp_stats->sz / 2);
  const char *md5_row_mt_1_str = md5_row_mt_1.Get();

  // Check md5 match.
  ASSERT_STREQ(md5_row_mt_0_str, md5_row_mt_1_str)
      << "MD5 checksums don't match";
}

void AVxFirstPassEncoderThreadTest::DoTest() {
  ::libaom_test::Y4mVideoSource video("niklas_1280_720_30.y4m", 0, 60);
  aom_fixed_buf_t firstpass_stats;
  size_t single_run_sz;

  cfg_.rc_target_bitrate = 1000;

  // 5 encodes will be run:
  // 1. row_mt_=0 and threads=1
  // 2. row_mt_=1 and threads=1
  // 3. row_mt_=1 and threads=2
  // 4. row_mt_=1 and threads=4
  // 5. row_mt_=1 and threads=8

  // 4 comparisons will be made:
  // 1. Between run 1 and run 2.
  // 2. Between run 2 and run 3.
  // 3. Between run 3 and run 4.
  // 4. Between run 4 and run 5.

  // Test row_mt_: 0 vs 1 at single thread case(threads = 1)
  cfg_.g_threads = 1;

  row_mt_ = 0;
  init_flags_ = AOM_CODEC_USE_PSNR;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  row_mt_ = 1;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  firstpass_stats.buf = firstpass_stats_.buf;
  firstpass_stats.sz = firstpass_stats_.sz;
  single_run_sz = firstpass_stats_.sz / 2;

  // Compare to check if using or not using row-mt are bit exact.
  // Comparison 1 (between row_mt_=0 and row_mt_=1).
  ASSERT_NO_FATAL_FAILURE(compare_fp_stats_md5(&firstpass_stats));

  // Test single thread vs multiple threads
  row_mt_ = 1;

  cfg_.g_threads = 2;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  // offset to the 2nd and 3rd run.
  firstpass_stats.buf = reinterpret_cast<void *>(
      reinterpret_cast<uint8_t *>(firstpass_stats_.buf) + single_run_sz);

  // Compare to check if single-thread and multi-thread stats are bit exact.
  // Comparison 2 (between threads=1 and threads=2).
  ASSERT_NO_FATAL_FAILURE(compare_fp_stats_md5(&firstpass_stats));

  cfg_.g_threads = 4;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  // offset to the 3rd and 4th run
  firstpass_stats.buf = reinterpret_cast<void *>(
      reinterpret_cast<uint8_t *>(firstpass_stats_.buf) + single_run_sz * 2);

  // Comparison 3 (between threads=2 and threads=4).
  ASSERT_NO_FATAL_FAILURE(compare_fp_stats_md5(&firstpass_stats));

  cfg_.g_threads = 8;
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));

  // offset to the 4th and 5th run.
  firstpass_stats.buf = reinterpret_cast<void *>(
      reinterpret_cast<uint8_t *>(firstpass_stats_.buf) + single_run_sz * 3);

  // Comparison 4 (between threads=4 and threads=8).
  compare_fp_stats_md5(&firstpass_stats);
}

TEST_P(AVxFirstPassEncoderThreadTest, FirstPassStatsTest) { DoTest(); }

using AVxFirstPassEncoderThreadTestLarge = AVxFirstPassEncoderThreadTest;

TEST_P(AVxFirstPassEncoderThreadTestLarge, FirstPassStatsTest) { DoTest(); }

#endif  // !CONFIG_REALTIME_ONLY

class AVxEncoderThreadTest
    : public ::libaom_test::CodecTestWith5Params<libaom_test::TestMode, int,
                                                 int, int, int>,
      public ::libaom_test::EncoderTest {
 protected:
  AVxEncoderThreadTest()
      : EncoderTest(GET_PARAM(0)), encoder_initialized_(false),
        encoding_mode_(GET_PARAM(1)), set_cpu_used_(GET_PARAM(2)),
        tile_cols_(GET_PARAM(3)), tile_rows_(GET_PARAM(4)),
        row_mt_(GET_PARAM(5)), frame_limit_(26) {
    init_flags_ = AOM_CODEC_USE_PSNR;
    aom_codec_dec_cfg_t cfg = aom_codec_dec_cfg_t();
    cfg.w = 1280;
    cfg.h = 720;
    cfg.allow_lowbitdepth = 1;
    decoder_ = codec_->CreateDecoder(cfg, 0);
    if (decoder_->IsAV1()) {
      decoder_->Control(AV1_SET_DECODE_TILE_ROW, -1);
      decoder_->Control(AV1_SET_DECODE_TILE_COL, -1);
    }

    size_enc_.clear();
    md5_dec_.clear();
    md5_enc_.clear();
  }
  ~AVxEncoderThreadTest() override { delete decoder_; }

  void SetUp() override {
    InitializeConfig(encoding_mode_);

    if (encoding_mode_ == ::libaom_test::kOnePassGood ||
        encoding_mode_ == ::libaom_test::kTwoPassGood) {
      cfg_.g_lag_in_frames = 6;
      cfg_.rc_2pass_vbr_minsection_pct = 5;
      cfg_.rc_2pass_vbr_maxsection_pct = 2000;
    } else if (encoding_mode_ == ::libaom_test::kRealTime) {
      cfg_.g_error_resilient = 1;
    }
    cfg_.rc_max_quantizer = 56;
    cfg_.rc_min_quantizer = 0;
  }

  void BeginPassHook(unsigned int /*pass*/) override {
    encoder_initialized_ = false;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource * /*video*/,
                          ::libaom_test::Encoder *encoder) override {
    if (!encoder_initialized_) {
      SetTileSize(encoder);
      encoder->Control(AOME_SET_CPUUSED, set_cpu_used_);
      encoder->Control(AV1E_SET_ROW_MT, row_mt_);
      if (encoding_mode_ == ::libaom_test::kOnePassGood ||
          encoding_mode_ == ::libaom_test::kTwoPassGood) {
        encoder->Control(AOME_SET_ENABLEAUTOALTREF, 1);
        encoder->Control(AOME_SET_ARNR_MAXFRAMES, 5);
        encoder->Control(AOME_SET_ARNR_STRENGTH, 5);
        encoder->Control(AV1E_SET_FRAME_PARALLEL_DECODING, 0);
        encoder->Control(AV1E_SET_MAX_GF_INTERVAL, 4);
        // In row_mt_=0 case, the output of single thread (1 thread) will be
        // compared with multi thread (4 thread) output (as per line no:340).
        // Currently, Loop restoration stage is conditionally disabled for speed
        // 5, 6 when num_workers > 1. Due to this, the match between single
        // thread and multi thread output can not be achieved. Hence, testing
        // this case alone with LR disabled.
        // TODO(aomedia:3446): Remove the constraint on this test case once Loop
        // restoration state is same in both single and multi thread path.
        if (set_cpu_used_ >= 5 && row_mt_ == 0)
          encoder->Control(AV1E_SET_ENABLE_RESTORATION, 0);
      } else if (encoding_mode_ == ::libaom_test::kRealTime) {
        encoder->Control(AOME_SET_ENABLEAUTOALTREF, 0);
        encoder->Control(AV1E_SET_AQ_MODE, 3);
        encoder->Control(AV1E_SET_COEFF_COST_UPD_FREQ, 2);
        encoder->Control(AV1E_SET_MODE_COST_UPD_FREQ, 2);
        encoder->Control(AV1E_SET_MV_COST_UPD_FREQ, 3);
        encoder->Control(AV1E_SET_DV_COST_UPD_FREQ, 3);
      } else {
        encoder->Control(AOME_SET_CQ_LEVEL, kCqLevel);
      }
      encoder_initialized_ = true;
    }
  }

  virtual void SetTileSize(libaom_test::Encoder *encoder) {
    encoder->Control(AV1E_SET_TILE_COLUMNS, tile_cols_);
    encoder->Control(AV1E_SET_TILE_ROWS, tile_rows_);
  }

  void FramePktHook(const aom_codec_cx_pkt_t *pkt) override {
    size_enc_.push_back(pkt->data.frame.sz);

    ::libaom_test::MD5 md5_enc;
    md5_enc.Add(reinterpret_cast<uint8_t *>(pkt->data.frame.buf),
                pkt->data.frame.sz);
    md5_enc_.push_back(md5_enc.Get());

    const aom_codec_err_t res = decoder_->DecodeFrame(
        reinterpret_cast<uint8_t *>(pkt->data.frame.buf), pkt->data.frame.sz);
    if (res != AOM_CODEC_OK) {
      abort_ = true;
      ASSERT_EQ(AOM_CODEC_OK, res);
    }
    const aom_image_t *img = decoder_->GetDxData().Next();

    if (img) {
      ::libaom_test::MD5 md5_res;
      md5_res.Add(img);
      md5_dec_.push_back(md5_res.Get());
    }
  }

  void DoTest() {
    ::libaom_test::YUVVideoSource video("niklas_640_480_30.yuv",
                                        AOM_IMG_FMT_I420, 640, 480, 30, 1, 15,
                                        frame_limit_);
    cfg_.rc_target_bitrate = 1000;

    if (row_mt_ == 0) {
      // Encode using single thread.
      cfg_.g_threads = 1;
      init_flags_ = AOM_CODEC_USE_PSNR;
      ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      std::vector<size_t> single_thr_size_enc;
      std::vector<std::string> single_thr_md5_enc;
      std::vector<std::string> single_thr_md5_dec;
      single_thr_size_enc = size_enc_;
      single_thr_md5_enc = md5_enc_;
      single_thr_md5_dec = md5_dec_;
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();

      // Encode using multiple threads.
      cfg_.g_threads = 4;
      ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      std::vector<size_t> multi_thr_size_enc;
      std::vector<std::string> multi_thr_md5_enc;
      std::vector<std::string> multi_thr_md5_dec;
      multi_thr_size_enc = size_enc_;
      multi_thr_md5_enc = md5_enc_;
      multi_thr_md5_dec = md5_dec_;
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();

      // Check that the vectors are equal.
      ASSERT_EQ(single_thr_size_enc, multi_thr_size_enc);
      ASSERT_EQ(single_thr_md5_enc, multi_thr_md5_enc);
      ASSERT_EQ(single_thr_md5_dec, multi_thr_md5_dec);

      DoTestMaxThreads(&video, single_thr_size_enc, single_thr_md5_enc,
                       single_thr_md5_dec);
    } else if (row_mt_ == 1) {
      // Encode using multiple threads row-mt enabled.
      cfg_.g_threads = 2;
      ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      std::vector<size_t> multi_thr2_row_mt_size_enc;
      std::vector<std::string> multi_thr2_row_mt_md5_enc;
      std::vector<std::string> multi_thr2_row_mt_md5_dec;
      multi_thr2_row_mt_size_enc = size_enc_;
      multi_thr2_row_mt_md5_enc = md5_enc_;
      multi_thr2_row_mt_md5_dec = md5_dec_;
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();

      // Disable threads=3 test for now to reduce the time so that the nightly
      // test would not time out.
      // cfg_.g_threads = 3;
      // ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      // std::vector<size_t> multi_thr3_row_mt_size_enc;
      // std::vector<std::string> multi_thr3_row_mt_md5_enc;
      // std::vector<std::string> multi_thr3_row_mt_md5_dec;
      // multi_thr3_row_mt_size_enc = size_enc_;
      // multi_thr3_row_mt_md5_enc = md5_enc_;
      // multi_thr3_row_mt_md5_dec = md5_dec_;
      // size_enc_.clear();
      // md5_enc_.clear();
      // md5_dec_.clear();
      // Check that the vectors are equal.
      // ASSERT_EQ(multi_thr3_row_mt_size_enc, multi_thr2_row_mt_size_enc);
      // ASSERT_EQ(multi_thr3_row_mt_md5_enc, multi_thr2_row_mt_md5_enc);
      // ASSERT_EQ(multi_thr3_row_mt_md5_dec, multi_thr2_row_mt_md5_dec);

      cfg_.g_threads = 4;
      ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
      std::vector<size_t> multi_thr4_row_mt_size_enc;
      std::vector<std::string> multi_thr4_row_mt_md5_enc;
      std::vector<std::string> multi_thr4_row_mt_md5_dec;
      multi_thr4_row_mt_size_enc = size_enc_;
      multi_thr4_row_mt_md5_enc = md5_enc_;
      multi_thr4_row_mt_md5_dec = md5_dec_;
      size_enc_.clear();
      md5_enc_.clear();
      md5_dec_.clear();

      // Check that the vectors are equal.
      ASSERT_EQ(multi_thr4_row_mt_size_enc, multi_thr2_row_mt_size_enc);
      ASSERT_EQ(multi_thr4_row_mt_md5_enc, multi_thr2_row_mt_md5_enc);
      ASSERT_EQ(multi_thr4_row_mt_md5_dec, multi_thr2_row_mt_md5_dec);

      DoTestMaxThreads(&video, multi_thr2_row_mt_size_enc,
                       multi_thr2_row_mt_md5_enc, multi_thr2_row_mt_md5_dec);
    }
  }

  virtual void DoTestMaxThreads(::libaom_test::YUVVideoSource *video,
                                const std::vector<size_t> ref_size_enc,
                                const std::vector<std::string> ref_md5_enc,
                                const std::vector<std::string> ref_md5_dec) {
    cfg_.g_threads = MAX_NUM_THREADS;
    ASSERT_NO_FATAL_FAILURE(RunLoop(video));
    std::vector<size_t> multi_thr_max_row_mt_size_enc;
    std::vector<std::string> multi_thr_max_row_mt_md5_enc;
    std::vector<std::string> multi_thr_max_row_mt_md5_dec;
    multi_thr_max_row_mt_size_enc = size_enc_;
    multi_thr_max_row_mt_md5_enc = md5_enc_;
    multi_thr_max_row_mt_md5_dec = md5_dec_;
    size_enc_.clear();
    md5_enc_.clear();
    md5_dec_.clear();

    // Check that the vectors are equal.
    ASSERT_EQ(ref_size_enc, multi_thr_max_row_mt_size_enc);
    ASSERT_EQ(ref_md5_enc, multi_thr_max_row_mt_md5_enc);
    ASSERT_EQ(ref_md5_dec, multi_thr_max_row_mt_md5_dec);
  }

  bool encoder_initialized_;
  ::libaom_test::TestMode encoding_mode_;
  int set_cpu_used_;
  int tile_cols_;
  int tile_rows_;
  int row_mt_;
  int frame_limit_;
  ::libaom_test::Decoder *decoder_;
  std::vector<size_t> size_enc_;
  std::vector<std::string> md5_enc_;
  std::vector<std::string> md5_dec_;
};

class AVxEncoderThreadRTTest : public AVxEncoderThreadTest {};

TEST_P(AVxEncoderThreadRTTest, EncoderResultTest) {
  cfg_.large_scale_tile = 0;
  decoder_->Control(AV1_SET_TILE_MODE, 0);
  DoTest();
}

// For real time mode, test speed 5, 6, 7, 8, 9, 10.
AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadRTTest,
                           ::testing::Values(::libaom_test::kRealTime),
                           ::testing::Values(5, 6, 7, 8, 9, 10),
                           ::testing::Values(0, 2), ::testing::Values(0, 2),
                           ::testing::Values(0, 1));

// Codes a key frame with IntraBC and then screen content in motion, with two
// tile rows so that several threads code the inter frames at once. The output
// must not depend on the number of threads.
class AVxEncoderThreadRTIntraBCTest
    : public ::libaom_test::CodecTestWithParam<int>,
      public ::libaom_test::EncoderTest {
 protected:
  static const int kFrames = 10;

  AVxEncoderThreadRTIntraBCTest()
      : EncoderTest(GET_PARAM(0)), cpu_used_(GET_PARAM(1)) {}
  ~AVxEncoderThreadRTIntraBCTest() override = default;

  void SetUp() override {
    InitializeConfig(::libaom_test::kRealTime);
    cfg_.g_lag_in_frames = 0;
    cfg_.rc_end_usage = AOM_CBR;
    cfg_.rc_target_bitrate = 1000;
    cfg_.kf_max_dist = 90000;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() != 0) return;
    encoder->Control(AOME_SET_CPUUSED, cpu_used_);
    encoder->Control(AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN);
    encoder->Control(AV1E_SET_ENABLE_INTRABC, 1);
    encoder->Control(AV1E_SET_AQ_MODE, 0);
    encoder->Control(AV1E_SET_ROW_MT, 1);
    encoder->Control(AV1E_SET_TILE_COLUMNS, 1);
    encoder->Control(AV1E_SET_TILE_ROWS, 1);
    // Costs updated per superblock differ between one thread and row mt.
    encoder->Control(AV1E_SET_COEFF_COST_UPD_FREQ, 3);
    encoder->Control(AV1E_SET_MODE_COST_UPD_FREQ, 3);
    encoder->Control(AV1E_SET_MV_COST_UPD_FREQ, 3);
  }

  void FramePktHook(const aom_codec_cx_pkt_t *pkt) override {
    ::libaom_test::MD5 md5;
    md5.Add(static_cast<const uint8_t *>(pkt->data.frame.buf),
            pkt->data.frame.sz);
    md5_.push_back(md5.Get());
  }

  std::vector<std::string> Encode(int threads) {
    cfg_.g_threads = threads;
    md5_.clear();
    ::libaom_test::Y4mVideoSource video("screendata.y4m", 0, kFrames);
    EXPECT_NO_FATAL_FAILURE(RunLoop(&video));
    return md5_;
  }

  int cpu_used_;
  std::vector<std::string> md5_;
};

TEST_P(AVxEncoderThreadRTIntraBCTest, SameOutput) {
  const std::vector<std::string> ref = Encode(1);
  ASSERT_EQ(ref.size(), static_cast<size_t>(kFrames));
  EXPECT_EQ(ref, Encode(2));
  EXPECT_EQ(ref, Encode(4));
}

AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadRTIntraBCTest,
                           ::testing::Range(7, 12));

// Switches between one thread and row mt on every frame.
class AVxEncoderThreadRTSwitchTest
    : public ::libaom_test::CodecTestWithParam<int>,
      public ::libaom_test::EncoderTest {
 protected:
  AVxEncoderThreadRTSwitchTest()
      : EncoderTest(GET_PARAM(0)), cpu_used_(GET_PARAM(1)) {}
  ~AVxEncoderThreadRTSwitchTest() override = default;

  void SetUp() override {
    InitializeConfig(::libaom_test::kRealTime);
    cfg_.g_w = 640;
    cfg_.g_h = 480;
    cfg_.g_lag_in_frames = 0;
    cfg_.g_threads = 4;
    cfg_.rc_target_bitrate = 1000;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->img() == nullptr) return;

    if (video->frame() == 0) {
      encoder->Control(AOME_SET_CPUUSED, cpu_used_);
      encoder->Control(AV1E_SET_ROW_MT, 1);
      return;
    }
    cfg_.g_threads = (video->frame() % 2) ? 1 : 4;
    encoder->Config(&cfg_);
  }

  int cpu_used_;
};

TEST_P(AVxEncoderThreadRTSwitchTest, EncoderDecoderMatch) {
  ::libaom_test::YUVVideoSource video("niklas_640_480_30.yuv", AOM_IMG_FMT_I420,
                                      640, 480, 30, 1, 0, 10);
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
}

AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadRTSwitchTest,
                           ::testing::Values(5, 7, 10));

// Without error resilience the segment map may be coded with temporal
// prediction, which is chosen from costs gathered over all tiles.
class AVxEncoderThreadRTSegTest : public AVxEncoderThreadTest {
 protected:
  void SetUp() override {
    AVxEncoderThreadTest::SetUp();
    cfg_.g_error_resilient = 0;
  }
};

TEST_P(AVxEncoderThreadRTSegTest, SameOutputForAnyThreadCount) {
  ::libaom_test::YUVVideoSource video("niklas_640_480_30.yuv", AOM_IMG_FMT_I420,
                                      640, 480, 30, 1, 0, 30);
  cfg_.rc_target_bitrate = 1000;

  std::vector<std::string> ref_md5_enc;
  for (const unsigned int threads : { 1, 2, 4 }) {
    cfg_.g_threads = threads;
    size_enc_.clear();
    md5_enc_.clear();
    md5_dec_.clear();
    ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
    if (threads == 1) {
      ref_md5_enc = md5_enc_;
    } else {
      ASSERT_EQ(ref_md5_enc, md5_enc_) << "threads " << threads;
    }
  }
}

AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadRTSegTest,
                           ::testing::Values(::libaom_test::kRealTime),
                           ::testing::Values(7, 9), ::testing::Values(1),
                           ::testing::Values(1), ::testing::Values(0, 1));

// Per superblock cost updates must give the same output for any thread count.
class AVxEncoderThreadRTCostUpdTest : public AVxEncoderThreadTest {
 protected:
  AVxEncoderThreadRTCostUpdTest() { frame_limit_ = 60; }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    const bool first_frame = !encoder_initialized_;
    AVxEncoderThreadTest::PreEncodeFrameHook(video, encoder);
    if (first_frame) {
      encoder->Control(AV1E_SET_COEFF_COST_UPD_FREQ, 0);
      encoder->Control(AV1E_SET_MODE_COST_UPD_FREQ, 0);
      encoder->Control(AV1E_SET_MV_COST_UPD_FREQ, 0);
      encoder->Control(AV1E_SET_CDF_UPDATE_MODE, 2);
    }
  }
};

TEST_P(AVxEncoderThreadRTCostUpdTest, EncoderResultTest) {
  cfg_.large_scale_tile = 0;
  decoder_->Control(AV1_SET_TILE_MODE, 0);
  DoTest();
}

AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadRTCostUpdTest,
                           ::testing::Values(::libaom_test::kRealTime),
                           ::testing::Values(7, 10), ::testing::Values(0, 1),
                           ::testing::Values(0, 1), ::testing::Values(1));

struct ScopedCostUpdImage {
  aom_image_t *img = nullptr;
  ScopedCostUpdImage() = default;
  ScopedCostUpdImage(const ScopedCostUpdImage &) = delete;
  ScopedCostUpdImage &operator=(const ScopedCostUpdImage &) = delete;
  ~ScopedCostUpdImage() {
    if (img != nullptr) aom_img_free(img);
  }
};

struct ScopedCostUpdCodec {
  aom_codec_ctx_t ctx = {};
  bool initialized = false;
  ScopedCostUpdCodec() = default;
  ScopedCostUpdCodec(const ScopedCostUpdCodec &) = delete;
  ScopedCostUpdCodec &operator=(const ScopedCostUpdCodec &) = delete;
  ~ScopedCostUpdCodec() {
    if (initialized) {
      EXPECT_EQ(aom_codec_destroy(&ctx), AOM_CODEC_OK);
    }
  }
};

void FillCostUpdPatternImage8(aom_image_t *img, int frame_idx) {
  for (int plane = AOM_PLANE_Y; plane <= AOM_PLANE_V; ++plane) {
    const int w = aom_img_plane_width(img, plane);
    const int h = aom_img_plane_height(img, plane);
    const int stride = img->stride[plane];
    uint8_t *const buf = img->planes[plane];
    const int tile_shift = (plane == AOM_PLANE_Y) ? 7 : 6;
    for (int r = 0; r < h; ++r) {
      for (int c = 0; c < w; ++c) {
        const uint64_t raw = static_cast<uint64_t>(r) * 73856093ULL ^
                             static_cast<uint64_t>(c) * 19349663ULL ^
                             static_cast<uint64_t>(frame_idx) * 83492791ULL ^
                             static_cast<uint64_t>(plane) * 2654435761ULL;
        const uint64_t mixed =
            ((raw ^ (raw >> 16)) & 0xffffffffULL) * 0x85ebca6bULL;
        const int tile_x = c >> tile_shift;
        // Alternate noisy and smooth tile columns so Worker 0 ends on a
        // different cost distribution than 1T's last tile.
        buf[r * stride + c] =
            (tile_x & 1)
                ? static_cast<uint8_t>((mixed >> 16) & 0xffu)
                : static_cast<uint8_t>((r * 3 + c + frame_idx * 17) & 0xffu);
      }
    }
  }
}

constexpr unsigned int kCostUpdSb = 0u;
constexpr unsigned int kCostUpdSbRow = 1u;
constexpr unsigned int kCostUpdTile = 2u;
constexpr unsigned int kCostUpdOff = 3u;

struct CostUpdFrameResult {
  std::string md5;
  aom_codec_frame_flags_t flags = 0;

  bool operator==(const CostUpdFrameResult &other) const {
    return md5 == other.md5 && flags == other.flags;
  }
};

struct CostUpdTestConfig {
  unsigned int usage = AOM_USAGE_REALTIME;
  int cpu_used = 7;
  int num_frames = 6;
  int off_start_frame = 3;
  bool disable_restoration = false;
};

void EncodeCostUpdFrameCollect(aom_codec_ctx_t *enc, const aom_image_t *img,
                               int64_t pts, aom_enc_frame_flags_t flags,
                               std::vector<CostUpdFrameResult> *results) {
  ASSERT_EQ(aom_codec_encode(enc, img, pts, 1, flags), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  const aom_codec_cx_pkt_t *pkt = nullptr;
  while ((pkt = aom_codec_get_cx_data(enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      ::libaom_test::MD5 md5;
      md5.Add(static_cast<const uint8_t *>(pkt->data.frame.buf),
              pkt->data.frame.sz);
      results->push_back({ md5.Get(), pkt->data.frame.flags });
    }
  }
}

template <typename PerFrameFn>
void EncodeCostUpdSequence(const CostUpdTestConfig &test_cfg,
                           unsigned int threads, unsigned int row_mt,
                           PerFrameFn &&per_frame_fn,
                           std::vector<CostUpdFrameResult> *results) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, test_cfg.usage),
            AOM_CODEC_OK);
  cfg.g_w = 512;
  cfg.g_h = 256;
  cfg.g_threads = threads;
  cfg.g_lag_in_frames = 0;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.g_error_resilient = 0;
  cfg.rc_end_usage = AOM_Q;

  ScopedCostUpdImage scoped_img;
  scoped_img.img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 512, 256, 1);
  ASSERT_NE(scoped_img.img, nullptr);

  ScopedCostUpdCodec enc;
  ASSERT_EQ(aom_codec_enc_init(&enc.ctx, iface, &cfg, 0), AOM_CODEC_OK);
  enc.initialized = true;
  ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ROW_MT, row_mt), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CPUUSED, test_cfg.cpu_used),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CQ_LEVEL, 32u), AOM_CODEC_OK);
  if (test_cfg.disable_restoration) {
    // Match AVxEncoderThreadTest (aomedia:3446): at speed >= 5, loop
    // restoration depends on num_workers > 1 unless disabled.
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_RESTORATION, 0u),
              AOM_CODEC_OK);
  }
  ASSERT_EQ(
      aom_codec_control(&enc.ctx, AV1E_SET_SUPERBLOCK_SIZE,
                        static_cast<unsigned int>(AOM_SUPERBLOCK_SIZE_64X64)),
      AOM_CODEC_OK);
  // Log2 tile counts: 2x1 -> 4x2 = 8 tiles for 4 workers.
  ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_COLUMNS, 2u),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_ROWS, 1u), AOM_CODEC_OK);

  for (int f = 0; f < test_cfg.num_frames; ++f) {
    const unsigned int freq =
        (f < test_cfg.off_start_frame) ? kCostUpdSb : kCostUpdOff;
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_COEFF_COST_UPD_FREQ, freq),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_MODE_COST_UPD_FREQ, freq),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_MV_COST_UPD_FREQ, freq),
              AOM_CODEC_OK);
    aom_enc_frame_flags_t flags = 0;
    ASSERT_NO_FATAL_FAILURE(per_frame_fn(&enc.ctx, f, &flags));
    FillCostUpdPatternImage8(scoped_img.img, f);
    ASSERT_NO_FATAL_FAILURE(
        EncodeCostUpdFrameCollect(&enc.ctx, scoped_img.img, f, flags, results));
  }
  ASSERT_NO_FATAL_FAILURE(
      EncodeCostUpdFrameCollect(&enc.ctx, nullptr, 0, 0, results));
}

template <typename PerFrameFn, typename VerifyFramesFn>
void VerifyCostUpdOffDeterminism(const CostUpdTestConfig &test_cfg,
                                 PerFrameFn &&per_frame_fn,
                                 VerifyFramesFn &&verify_frames_fn) {
  for (unsigned int row_mt : { 0u, 1u }) {
    // row_mt_enabled (row-MT CDF averaging and speed-feature overrides) only
    // activates when threads > 1, so compare 1T vs 4T for row_mt=0 and
    // 2T vs 4T for row_mt=1.
    const unsigned int ref_threads = (row_mt == 1u) ? 2u : 1u;
    std::vector<CostUpdFrameResult> ref;
    ASSERT_NO_FATAL_FAILURE(EncodeCostUpdSequence(test_cfg, ref_threads, row_mt,
                                                  per_frame_fn, &ref));
    ASSERT_EQ(ref.size(), static_cast<size_t>(test_cfg.num_frames));
    ASSERT_NO_FATAL_FAILURE(verify_frames_fn(ref));
    // Repeat 4T runs because row_mt=1 divergence depends on worker scheduling.
    for (int run = 0; run < 2; ++run) {
      std::vector<CostUpdFrameResult> results_4t;
      ASSERT_NO_FATAL_FAILURE(EncodeCostUpdSequence(test_cfg, 4u, row_mt,
                                                    per_frame_fn, &results_4t));
      EXPECT_EQ(ref, results_4t) << "row_mt=" << row_mt << " run=" << run;
    }
  }
}

TEST(AVxEncoderThreadCostUpdTest, CostUpdOffTransitionDeterminism) {
  const CostUpdTestConfig test_cfg;
  VerifyCostUpdOffDeterminism(
      test_cfg, [](aom_codec_ctx_t *, int, aom_enc_frame_flags_t *) {},
      [](const std::vector<CostUpdFrameResult> &) {});
}

TEST(AVxEncoderThreadCostUpdTest, IntraOnlyModeCostUpdOffDeterminism) {
  CostUpdTestConfig test_cfg;
  test_cfg.cpu_used = 6;
  test_cfg.num_frames = 7;
  // Frames 1-2 (COST_UPD_SB) dirty inter mode cost tables; frame 3 encodes an
  // INTRA_ONLY_FRAME under COST_UPD_OFF without resetting frame_number, so
  // !frame_is_intra_only(cm) must preserve COST_TABLE_DIRTY_MODE for frame 4.
  VerifyCostUpdOffDeterminism(
      test_cfg,
      [](aom_codec_ctx_t *enc, int f, aom_enc_frame_flags_t *flags) {
        aom_svc_ref_frame_config_t ref_cfg = {};
        ref_cfg.refresh[0] = 1;
        if (f != 0 && f != 3) {
          ref_cfg.reference[0] = 1;
        }
        ASSERT_EQ(
            aom_codec_control(enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
            AOM_CODEC_OK);
        if (f == 0) *flags = AOM_EFLAG_FORCE_KF;
      },
      [](const std::vector<CostUpdFrameResult> &frames) {
        EXPECT_NE(frames[3].flags & AOM_FRAME_IS_INTRAONLY, 0u);
        EXPECT_EQ(frames[3].flags & AOM_FRAME_IS_KEY, 0u);
        EXPECT_EQ(frames[4].flags & (AOM_FRAME_IS_KEY | AOM_FRAME_IS_INTRAONLY),
                  0u);
      });
}

struct CostUpdFrameFreqs {
  unsigned int coeff;
  unsigned int mode;
  unsigned int mv;
  unsigned int dv;
};

struct LightConePoolTestConfig {
  unsigned int usage = AOM_USAGE_REALTIME;
  int cpu_used = 7;
  int width = 768;
  int height = 192;
  int tile_cols_log2 = 0;
  int tile_rows_log2 = 0;
  bool enable_restoration = false;
  bool enable_intrabc = false;
  bool match_row_mt_0 = false;
  bool all_keyframes = false;
  CostUpdFrameFreqs freqs[5] = {};
};

LightConePoolTestConfig MakeUniformLightConeCfg(unsigned int usage,
                                                int cpu_used, int width,
                                                int height,
                                                const unsigned int freqs[5]) {
  LightConePoolTestConfig cfg;
  cfg.usage = usage;
  cfg.cpu_used = cpu_used;
  cfg.width = width;
  cfg.height = height;
  for (int f = 0; f < 5; ++f) {
    cfg.freqs[f] = { freqs[f], freqs[f], freqs[f], freqs[f] };
  }
  return cfg;
}

void EncodeLightConePoolSequence(const LightConePoolTestConfig &test_cfg,
                                 unsigned int threads, unsigned int row_mt,
                                 std::vector<CostUpdFrameResult> *results) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  const int num_frames = 5;
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, test_cfg.usage),
            AOM_CODEC_OK);
  cfg.g_w = test_cfg.width;
  cfg.g_h = test_cfg.height;
  cfg.g_threads = threads;
  cfg.g_lag_in_frames = 0;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.rc_end_usage = AOM_Q;

  ScopedCostUpdImage scoped_img;
  scoped_img.img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, test_cfg.width,
                                 test_cfg.height, 1);
  ASSERT_NE(scoped_img.img, nullptr);

  ScopedCostUpdCodec enc;
  ASSERT_EQ(aom_codec_enc_init(&enc.ctx, iface, &cfg, 0), AOM_CODEC_OK);
  enc.initialized = true;
  ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ROW_MT, row_mt), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CPUUSED, test_cfg.cpu_used),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CQ_LEVEL, 32u), AOM_CODEC_OK);
  if (test_cfg.usage != AOM_USAGE_REALTIME) {
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_RESTORATION,
                                test_cfg.enable_restoration ? 1u : 0u),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_INTRABC,
                                test_cfg.enable_intrabc ? 1 : 0),
              AOM_CODEC_OK);
    if (test_cfg.enable_intrabc) {
      ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TUNE_CONTENT,
                                  static_cast<int>(AOM_CONTENT_SCREEN)),
                AOM_CODEC_OK);
    }
  }
  ASSERT_EQ(
      aom_codec_control(&enc.ctx, AV1E_SET_SUPERBLOCK_SIZE,
                        static_cast<unsigned int>(AOM_SUPERBLOCK_SIZE_64X64)),
      AOM_CODEC_OK);
  ASSERT_EQ(
      aom_codec_control(&enc.ctx, AV1E_SET_TILE_COLUMNS,
                        static_cast<unsigned int>(test_cfg.tile_cols_log2)),
      AOM_CODEC_OK);
  ASSERT_EQ(
      aom_codec_control(&enc.ctx, AV1E_SET_TILE_ROWS,
                        static_cast<unsigned int>(test_cfg.tile_rows_log2)),
      AOM_CODEC_OK);

  for (int f = 0; f < num_frames; ++f) {
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_COEFF_COST_UPD_FREQ,
                                test_cfg.freqs[f].coeff),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_MODE_COST_UPD_FREQ,
                                test_cfg.freqs[f].mode),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_MV_COST_UPD_FREQ,
                                test_cfg.freqs[f].mv),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_DV_COST_UPD_FREQ,
                                test_cfg.freqs[f].dv),
              AOM_CODEC_OK);
    const aom_enc_frame_flags_t flags =
        (test_cfg.all_keyframes || f == 2) ? AOM_EFLAG_FORCE_KF : 0;
    FillCostUpdPatternImage8(scoped_img.img, f);
    ASSERT_NO_FATAL_FAILURE(
        EncodeCostUpdFrameCollect(&enc.ctx, scoped_img.img, f, flags, results));
  }
  ASSERT_NO_FATAL_FAILURE(
      EncodeCostUpdFrameCollect(&enc.ctx, nullptr, 0, 0, results));
}

// Covers multi-threaded determinism (2T vs 4T) and row_ctx_pool bounds across
// mode/geometry transitions, plus row_mt=0 parity where outputs are equivalent
// (NONE frames and single-SB-column tiles; multi-column SBROW parity is
// established by paired bit-exact encode checks).
void VerifyRowMtLightConePool(const LightConePoolTestConfig &test_cfg) {
  std::vector<CostUpdFrameResult> ref_2t;
  ASSERT_NO_FATAL_FAILURE(
      EncodeLightConePoolSequence(test_cfg, 2u, 1u, &ref_2t));
  ASSERT_EQ(ref_2t.size(), 5u);

  if (test_cfg.match_row_mt_0) {
    std::vector<CostUpdFrameResult> ref_1t_rmt0;
    ASSERT_NO_FATAL_FAILURE(
        EncodeLightConePoolSequence(test_cfg, 1u, 0u, &ref_1t_rmt0));
    ASSERT_EQ(ref_1t_rmt0.size(), 5u);
    EXPECT_EQ(ref_1t_rmt0, ref_2t)
        << "row_mt=0 (1T) vs row_mt=1 (2T) mismatch usage=" << test_cfg.usage
        << " " << test_cfg.width << "x" << test_cfg.height;
  }

  for (int run = 0; run < 2; ++run) {
    std::vector<CostUpdFrameResult> run_4t;
    ASSERT_NO_FATAL_FAILURE(
        EncodeLightConePoolSequence(test_cfg, 4u, 1u, &run_4t));
    EXPECT_EQ(ref_2t, run_4t)
        << "usage=" << test_cfg.usage << " " << test_cfg.width << "x"
        << test_cfg.height << " run=" << run;
  }
}

TEST(AVxEncoderThreadCostUpdTest, RowMtLightConePoolRealtime) {
  // Transitions across SBROW <-> NONE <-> FULL <-> NONE -> SBROW.
  const unsigned int kMixFreqs[5] = { kCostUpdSbRow, kCostUpdTile, kCostUpdSb,
                                      kCostUpdOff, kCostUpdSbRow };
  const unsigned int kNoneFreqs[5] = { kCostUpdTile, kCostUpdOff, kCostUpdTile,
                                       kCostUpdOff, kCostUpdTile };
  // Transitions across SBROW <-> NONE <-> FULL <-> NONE -> SBROW on non-64-
  // aligned dimensions (exercising av1_get_sb_rows_in_tile() rounding,
  // sb_rows_below > 0 bounds, and light-cone max_cols > max_rows shrinkage).
  const LightConePoolTestConfig mix_cfg =
      MakeUniformLightConeCfg(AOM_USAGE_REALTIME, 7, 770, 194, kMixFreqs);
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(mix_cfg));

  // Single-SB-column tiles (sb_cols_in_tile == 1 -> 1x4 SBs/tile) match
  // single-threaded row_mt=0.
  LightConePoolTestConfig one_col_cfg =
      MakeUniformLightConeCfg(AOM_USAGE_REALTIME, 7, 256, 256, kMixFreqs);
  one_col_cfg.tile_cols_log2 = 2;
  one_col_cfg.match_row_mt_0 = true;
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(one_col_cfg));

  // Multi-column NONE frames also match single-threaded row_mt=0.
  LightConePoolTestConfig none_cfg =
      MakeUniformLightConeCfg(AOM_USAGE_REALTIME, 7, 768, 192, kNoneFreqs);
  none_cfg.match_row_mt_0 = true;
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(none_cfg));

  // RT intra-only keyframes with MV=SB keep delay_wait_for_top_right_sb() == 0
  // (allow_update_cdf == 1) while av1_get_cdf_update_dep() returns NONE.
  LightConePoolTestConfig intra_mv_sb_none_cfg;
  intra_mv_sb_none_cfg.usage = AOM_USAGE_REALTIME;
  intra_mv_sb_none_cfg.cpu_used = 7;
  intra_mv_sb_none_cfg.width = 256;
  intra_mv_sb_none_cfg.height = 192;
  intra_mv_sb_none_cfg.match_row_mt_0 = true;
  intra_mv_sb_none_cfg.all_keyframes = true;
  for (int f = 0; f < 5; ++f) {
    intra_mv_sb_none_cfg.freqs[f] = { kCostUpdTile, kCostUpdTile, kCostUpdSb,
                                      kCostUpdTile };
  }
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(intra_mv_sb_none_cfg));
}

#if !CONFIG_REALTIME_ONLY

TEST(AVxEncoderThreadCostUpdTest, GoodModeCostUpdOffAcrossKeyframeDeterminism) {
  CostUpdTestConfig test_cfg;
  test_cfg.usage = AOM_USAGE_GOOD_QUALITY;
  test_cfg.cpu_used = 6;
  test_cfg.num_frames = 8;
  test_cfg.off_start_frame = 5;
  test_cfg.disable_restoration = true;
  // Cross a keyframe at frame 2, dirty cost tables per-SB-row / SB-row-set on
  // inter frames 3-4 (frame_number 1-2), then switch to COST_UPD_OFF on frames
  // 5-7 (frame_number 3-5, where frame_number & 7 != 1).
  VerifyCostUpdOffDeterminism(
      test_cfg,
      [](aom_codec_ctx_t *, int f, aom_enc_frame_flags_t *flags) {
        if (f == 2) *flags = AOM_EFLAG_FORCE_KF;
      },
      [](const std::vector<CostUpdFrameResult> &frames) {
        EXPECT_NE(frames[2].flags & AOM_FRAME_IS_KEY, 0u);
        EXPECT_EQ(frames[5].flags & (AOM_FRAME_IS_KEY | AOM_FRAME_IS_INTRAONLY),
                  0u);
      });
}

// Excluded under Valgrind because multi-frame GOOD/ALL_INTRA MT encodes take
// ~8.5s natively (several minutes under Valgrind); RT checks remain active.
#if !defined(AOM_VALGRIND_BUILD)
TEST(AVxEncoderThreadCostUpdTest, RowMtLightConePoolGoodAndAllIntra) {
  const unsigned int kMixFreqs[5] = { kCostUpdSbRow, kCostUpdTile, kCostUpdSb,
                                      kCostUpdOff, kCostUpdSbRow };
  const unsigned int kNoneFreqs[5] = { kCostUpdTile, kCostUpdOff, kCostUpdTile,
                                       kCostUpdOff, kCostUpdTile };
  // Non-64-aligned dimensions exercise av1_get_sb_rows_in_tile() rounding and
  // bottom-edge sb_rows_below > 0 bounds across SBROW <-> NONE <-> FULL.
  LightConePoolTestConfig good_mix =
      MakeUniformLightConeCfg(AOM_USAGE_GOOD_QUALITY, 4, 770, 194, kMixFreqs);
  good_mix.enable_restoration = true;
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(good_mix));

  // Verify loop-restoration td->tctx seeding when row_ctx == NULL under NONE.
  LightConePoolTestConfig good_none =
      MakeUniformLightConeCfg(AOM_USAGE_GOOD_QUALITY, 4, 768, 192, kNoneFreqs);
  good_none.enable_restoration = true;
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(good_none));

  // Asymmetric frequencies exercising || intra_only (MV=SB on KF f=0,2),
  // || no_intrabc (DV=SB on KF f=0,2 with intrabc=false and inter f=1,4),
  // and FULL fallback (f=3: MV=SB, DV=TILE).
  LightConePoolTestConfig good_asym;
  good_asym.usage = AOM_USAGE_GOOD_QUALITY;
  good_asym.cpu_used = 2;
  good_asym.width = 256;
  good_asym.height = 128;
  good_asym.enable_restoration = true;
  good_asym.freqs[0] = { kCostUpdTile, kCostUpdTile, kCostUpdSb, kCostUpdSb };
  good_asym.freqs[1] = { kCostUpdSbRow, kCostUpdTile, kCostUpdSbRow,
                         kCostUpdSb };
  good_asym.freqs[2] = { kCostUpdSbRow, kCostUpdSbRow, kCostUpdSb, kCostUpdSb };
  good_asym.freqs[3] = { kCostUpdTile, kCostUpdTile, kCostUpdSb, kCostUpdTile };
  good_asym.freqs[4] = { kCostUpdOff, kCostUpdTile, kCostUpdTile, kCostUpdSb };
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(good_asym));

  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(
      MakeUniformLightConeCfg(AOM_USAGE_ALL_INTRA, 6, 768, 192, kMixFreqs)));

  // Asymmetric COEFF/MODE + intra MV=SB (DV is fixed to OFF in ALL_INTRA).
  LightConePoolTestConfig ai_asym;
  ai_asym.usage = AOM_USAGE_ALL_INTRA;
  ai_asym.cpu_used = 6;
  ai_asym.width = 768;
  ai_asym.height = 192;
  ai_asym.freqs[0] = { kCostUpdTile, kCostUpdTile, kCostUpdSb, kCostUpdSb };
  ai_asym.freqs[1] = { kCostUpdSbRow, kCostUpdSbRow, kCostUpdSb, kCostUpdSb };
  ai_asym.freqs[2] = { kCostUpdTile, kCostUpdOff, kCostUpdSb, kCostUpdSb };
  ai_asym.freqs[3] = { kCostUpdOff, kCostUpdTile, kCostUpdSb, kCostUpdSb };
  ai_asym.freqs[4] = { kCostUpdSbRow, kCostUpdTile, kCostUpdSb, kCostUpdSb };
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(ai_asym));

  LightConePoolTestConfig ai_intrabc =
      MakeUniformLightConeCfg(AOM_USAGE_ALL_INTRA, 6, 256, 256, kMixFreqs);
  ai_intrabc.tile_cols_log2 = 1;
  ai_intrabc.tile_rows_log2 = 1;
  ai_intrabc.enable_intrabc = true;
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(ai_intrabc));

  LightConePoolTestConfig ai_one_col =
      MakeUniformLightConeCfg(AOM_USAGE_ALL_INTRA, 6, 256, 64, kMixFreqs);
  ai_one_col.tile_cols_log2 = 2;
  ai_one_col.match_row_mt_0 = true;
  ASSERT_NO_FATAL_FAILURE(VerifyRowMtLightConePool(ai_one_col));
}
#endif  // !defined(AOM_VALGRIND_BUILD)

// The AVxEncoderThreadTestLarge takes up ~14% of total run-time of the
// Valgrind long tests. Exclude it; the smaller tests are still run.
#if !defined(AOM_VALGRIND_BUILD)
class AVxEncoderThreadTestLarge : public AVxEncoderThreadTest {};

TEST_P(AVxEncoderThreadTestLarge, EncoderResultTest) {
  cfg_.large_scale_tile = 0;
  decoder_->Control(AV1_SET_TILE_MODE, 0);
  DoTest();
}

// Test cpu_used 0, 1, 3 and 5.
AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadTestLarge,
                           ::testing::Values(::libaom_test::kTwoPassGood,
                                             ::libaom_test::kOnePassGood),
                           ::testing::Values(0, 1, 3, 5),
                           ::testing::Values(1, 6), ::testing::Values(1, 6),
                           ::testing::Values(0, 1));
#endif  // !defined(AOM_VALGRIND_BUILD)

TEST_P(AVxEncoderThreadTest, EncoderResultTest) {
  cfg_.large_scale_tile = 0;
  decoder_->Control(AV1_SET_TILE_MODE, 0);
  DoTest();
}

class AVxEncoderThreadAllIntraTest : public AVxEncoderThreadTest {};

TEST_P(AVxEncoderThreadAllIntraTest, EncoderResultTest) {
  cfg_.large_scale_tile = 0;
  decoder_->Control(AV1_SET_TILE_MODE, 0);
  DoTest();
}

class AVxEncoderThreadAllIntraTestLarge : public AVxEncoderThreadTest {};

TEST_P(AVxEncoderThreadAllIntraTestLarge, EncoderResultTest) {
  cfg_.large_scale_tile = 0;
  decoder_->Control(AV1_SET_TILE_MODE, 0);
  DoTest();
}

// first pass stats test
AV1_INSTANTIATE_TEST_SUITE(AVxFirstPassEncoderThreadTest,
                           ::testing::Values(::libaom_test::kTwoPassGood),
                           ::testing::Values(4), ::testing::Range(0, 2),
                           ::testing::Range(1, 3));

AV1_INSTANTIATE_TEST_SUITE(AVxFirstPassEncoderThreadTestLarge,
                           ::testing::Values(::libaom_test::kTwoPassGood),
                           ::testing::Values(0, 2), ::testing::Range(0, 2),
                           ::testing::Range(1, 3));

// Only test cpu_used 2 here.
AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadTest,
                           ::testing::Values(::libaom_test::kTwoPassGood),
                           ::testing::Values(2), ::testing::Values(0, 2),
                           ::testing::Values(0, 2), ::testing::Values(0, 1));

// For all intra mode, test speed 0, 2, 4, 6, 8.
// Only test cpu_used 6 here.
AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadAllIntraTest,
                           ::testing::Values(::libaom_test::kAllIntra),
                           ::testing::Values(6), ::testing::Values(0, 2),
                           ::testing::Values(0, 2), ::testing::Values(0, 1));

// Test cpu_used 0, 2, 4 and 8.
AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadAllIntraTestLarge,
                           ::testing::Values(::libaom_test::kAllIntra),
                           ::testing::Values(0, 2, 4, 8),
                           ::testing::Values(1, 6), ::testing::Values(1, 6),
                           ::testing::Values(0, 1));

// Synthetic video source with spatially non-uniform complexity across tiles
// and superblocks (first two frames identical, followed by distinct frames) to
// verify all-intra deltaq-mode=3 does not leak stale per-MB state across
// frames.
class AllIntraDeltaq3VideoSource : public ::libaom_test::DummyVideoSource {
 protected:
  void FillFrame() override {
    ASSERT_NE(img_, nullptr);
    const int seed = (frame_ < 2) ? 0 : static_cast<int>(frame_) - 1;
    for (int plane = 0; plane < 3; ++plane) {
      const int w = aom_img_plane_width(img_, plane);
      const int h = aom_img_plane_height(img_, plane);
      const int stride = img_->stride[plane];
      uint8_t *buf = img_->planes[plane];
      for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
          const int grad = (r * 5 + c * 9 + seed * 29) & 0xff;
          const bool textured = (r >= h / 2) || (c >= w / 2 && r >= h / 4);
          const int tex =
              textured ? (((r ^ (c * 3)) * (13 + seed * 7)) & 0xff) : 0;
          buf[r * stride + c] = static_cast<uint8_t>((grad + tex) >> 1);
        }
      }
    }
  }
};

// Regression test for aomedia:589732275: multi-frame all-intra encoding with
// deltaq-mode=3, multiple tile columns, and row-mt must produce deterministic
// output without leaking stale tile bounds across frames.
class AVxEncoderThreadAllIntraDeltaq3Test
    : public ::libaom_test::CodecTestWithParam<libaom_test::TestMode>,
      public ::libaom_test::EncoderTest {
 protected:
  static constexpr int kWidth = 386;
  static constexpr int kHeight = 258;
  static constexpr int kFrames = 5;

  AVxEncoderThreadAllIntraDeltaq3Test()
      : EncoderTest(GET_PARAM(0)), row_mt_(1) {}
  ~AVxEncoderThreadAllIntraDeltaq3Test() override = default;

  void SetUp() override {
    InitializeConfig(GET_PARAM(1));
    cfg_.rc_end_usage = AOM_Q;
    cfg_.g_lag_in_frames = 0;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() != 0) return;
    encoder->Control(AOME_SET_CPUUSED, 7);
    encoder->Control(AOME_SET_CQ_LEVEL, 29);
    encoder->Control(AV1E_SET_DELTAQ_MODE, 3);
    encoder->Control(AV1E_SET_TILE_COLUMNS, 2);
    encoder->Control(AV1E_SET_ROW_MT, row_mt_);
  }

  void FramePktHook(const aom_codec_cx_pkt_t *pkt) override {
    ::libaom_test::MD5 md5;
    md5.Add(static_cast<const uint8_t *>(pkt->data.frame.buf),
            pkt->data.frame.sz);
    md5_.push_back(md5.Get());
  }

  std::vector<std::string> Encode(int threads) {
    cfg_.g_threads = threads;
    md5_.clear();
    AllIntraDeltaq3VideoSource video;
    video.SetSize(kWidth, kHeight);
    video.set_limit(kFrames);
    EXPECT_NO_FATAL_FAILURE(RunLoop(&video));
    return md5_;
  }

  int row_mt_;
  std::vector<std::string> md5_;
};

TEST_P(AVxEncoderThreadAllIntraDeltaq3Test, SameOutputAcrossThreads) {
  row_mt_ = 0;
  const std::vector<std::string> ref = Encode(1);
  ASSERT_EQ(ref.size(), static_cast<size_t>(kFrames));
  // Every all-intra frame is an independent keyframe, so identical input
  // frames 0 and 1 must produce byte-identical packets.
  EXPECT_EQ(ref[0], ref[1]);
  EXPECT_EQ(ref, Encode(2));
  EXPECT_EQ(ref, Encode(4));
}

TEST_P(AVxEncoderThreadAllIntraDeltaq3Test, DeterministicRowMT) {
  row_mt_ = 1;
  const std::vector<std::string> ref1 = Encode(1);
  ASSERT_EQ(ref1.size(), static_cast<size_t>(kFrames));
  EXPECT_EQ(ref1[0], ref1[1]);

  const std::vector<std::string> ref2 = Encode(2);
  ASSERT_EQ(ref2.size(), static_cast<size_t>(kFrames));
  EXPECT_EQ(ref2[0], ref2[1]);
  EXPECT_EQ(ref2, Encode(4));
  for (int run = 0; run < 2; ++run) {
    EXPECT_EQ(ref2, Encode(2));
  }
}

AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadAllIntraDeltaq3Test,
                           ::testing::Values(::libaom_test::kAllIntra));

#if CONFIG_AV1_HIGHBITDEPTH
// Regression test: HBD --sharpness=3 inter encodes must not reuse a stale
// per-bsize sub_block_energy_diff cache across blocks.
TEST(AVxEncoderThreadHighbdSharpness3Test, HighbdSharpness3Determinism) {
  struct ScopedHbdImage {
    aom_image_t *img = nullptr;
    ScopedHbdImage() = default;
    ScopedHbdImage(const ScopedHbdImage &) = delete;
    ScopedHbdImage &operator=(const ScopedHbdImage &) = delete;
    ~ScopedHbdImage() {
      if (img != nullptr) aom_img_free(img);
    }
  };
  struct ScopedHbdCodec {
    aom_codec_ctx_t ctx = {};
    bool initialized = false;
    ScopedHbdCodec() = default;
    ScopedHbdCodec(const ScopedHbdCodec &) = delete;
    ScopedHbdCodec &operator=(const ScopedHbdCodec &) = delete;
    ~ScopedHbdCodec() {
      if (initialized) {
        EXPECT_EQ(aom_codec_destroy(&ctx), AOM_CODEC_OK);
      }
    }
  };

  constexpr int kWidth = 512;
  constexpr int kHeight = 256;
  constexpr int kFrames = 4;

  auto encode_hbd = [&](unsigned int threads, unsigned int row_mt,
                        std::vector<std::string> *md5s) {
    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
              AOM_CODEC_OK);
    cfg.g_w = kWidth;
    cfg.g_h = kHeight;
    cfg.g_threads = threads;
    cfg.g_lag_in_frames = 0;
    cfg.g_pass = AOM_RC_ONE_PASS;
    cfg.g_bit_depth = AOM_BITS_10;
    cfg.g_input_bit_depth = 10;
    cfg.g_profile = 0;
    cfg.rc_end_usage = AOM_Q;

    ScopedHbdImage scoped_img;
    scoped_img.img =
        aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, kWidth, kHeight, 32);
    ASSERT_NE(scoped_img.img, nullptr);

    ScopedHbdCodec enc;
    ASSERT_EQ(
        aom_codec_enc_init(&enc.ctx, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
        AOM_CODEC_OK);
    enc.initialized = true;
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ROW_MT, row_mt),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CPUUSED, 4), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CQ_LEVEL, 44u),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_SHARPNESS, 3u),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_RESTORATION, 0u),
              AOM_CODEC_OK);
    ASSERT_EQ(
        aom_codec_control(&enc.ctx, AV1E_SET_SUPERBLOCK_SIZE,
                          static_cast<unsigned int>(AOM_SUPERBLOCK_SIZE_64X64)),
        AOM_CODEC_OK);
    // Log2 tile counts: 2x1 -> 4x2 = 8 tiles of 128x128 (2x2 SBs each).
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_COLUMNS, 2u),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_ROWS, 1u),
              AOM_CODEC_OK);

    auto collect = [&](const aom_image_t *frame, int64_t pts) {
      ASSERT_EQ(aom_codec_encode(&enc.ctx, frame, pts, 1, 0), AOM_CODEC_OK);
      aom_codec_iter_t iter = nullptr;
      const aom_codec_cx_pkt_t *pkt = nullptr;
      while ((pkt = aom_codec_get_cx_data(&enc.ctx, &iter)) != nullptr) {
        if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
          ::libaom_test::MD5 md5;
          md5.Add(static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz);
          md5s->push_back(md5.Get());
        }
      }
    };

    for (int f = 0; f < kFrames; ++f) {
      for (int plane = AOM_PLANE_Y; plane <= AOM_PLANE_V; ++plane) {
        const int w = aom_img_plane_width(scoped_img.img, plane);
        const int h = aom_img_plane_height(scoped_img.img, plane);
        const int stride = scoped_img.img->stride[plane] / 2;
        uint16_t *const buf =
            reinterpret_cast<uint16_t *>(scoped_img.img->planes[plane]);
        for (int r = 0; r < h; ++r) {
          for (int c = 0; c < w; ++c) {
            uint16_t val = 512;
            if (plane == AOM_PLANE_Y) {
              // Flat even tile cols leave sub_block_energy_diff == 0 at
              // BLOCK_64X64; odd tile cols alternate 16-row flat and textured
              // bands so stale cache hits change 1T vs MT / MT vs MT decisions.
              const int tile_col = c >> 7;
              if ((tile_col & 1) == 0) {
                val = static_cast<uint16_t>(500 + f * 40);
              } else if ((r & 16) == 0) {
                val = static_cast<uint16_t>(480 + f * 40);
              } else {
                const int checker = ((r & 1) ^ (c & 1));
                val = static_cast<uint16_t>((f > 0) ? (checker ? 860 : 160)
                                                    : (checker ? 900 : 120));
              }
            }
            buf[r * stride + c] = val;
          }
        }
      }
      ASSERT_NO_FATAL_FAILURE(collect(scoped_img.img, f));
    }
    ASSERT_NO_FATAL_FAILURE(collect(nullptr, 0));
  };

  for (unsigned int row_mt = 0; row_mt <= 1; ++row_mt) {
    // row_mt=1 enables row-MT CDF averaging only when threads > 1, so compare
    // 2T vs 4T.
    const unsigned int ref_threads = row_mt ? 2u : 1u;
    std::vector<std::string> ref;
    ASSERT_NO_FATAL_FAILURE(encode_hbd(ref_threads, row_mt, &ref));
    ASSERT_EQ(ref.size(), static_cast<size_t>(kFrames));
    std::vector<std::string> md5s_4t;
    ASSERT_NO_FATAL_FAILURE(encode_hbd(4u, row_mt, &md5s_4t));
    EXPECT_EQ(ref, md5s_4t) << "row_mt=" << row_mt;
  }
}
#endif  // CONFIG_AV1_HIGHBITDEPTH
#endif  // !CONFIG_REALTIME_ONLY

class AVxEncoderThreadLSTest : public AVxEncoderThreadTest {
  void SetTileSize(libaom_test::Encoder *encoder) override {
    encoder->Control(AV1E_SET_TILE_COLUMNS, tile_cols_);
    encoder->Control(AV1E_SET_TILE_ROWS, tile_rows_);
  }

  void DoTestMaxThreads(::libaom_test::YUVVideoSource *video,
                        const std::vector<size_t> ref_size_enc,
                        const std::vector<std::string> ref_md5_enc,
                        const std::vector<std::string> ref_md5_dec) override {
    (void)video;
    (void)ref_size_enc;
    (void)ref_md5_enc;
    (void)ref_md5_dec;
  }
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AVxEncoderThreadLSTest);

TEST_P(AVxEncoderThreadLSTest, EncoderResultTest) {
  cfg_.large_scale_tile = 1;
  decoder_->Control(AV1_SET_TILE_MODE, 1);
  decoder_->Control(AV1D_EXT_TILE_DEBUG, 1);
  DoTest();
}

// AVxEncoderThreadLSTestLarge takes up about 2% of total run-time of
// the Valgrind long tests. Since we already run AVxEncoderThreadLSTest,
// skip this one for Valgrind.
#if !CONFIG_REALTIME_ONLY && !defined(AOM_VALGRIND_BUILD)
class AVxEncoderThreadLSTestLarge : public AVxEncoderThreadLSTest {};

TEST_P(AVxEncoderThreadLSTestLarge, EncoderResultTest) {
  cfg_.large_scale_tile = 1;
  decoder_->Control(AV1_SET_TILE_MODE, 1);
  decoder_->Control(AV1D_EXT_TILE_DEBUG, 1);
  DoTest();
}

AV1_INSTANTIATE_TEST_SUITE(AVxEncoderThreadLSTestLarge,
                           ::testing::Values(::libaom_test::kTwoPassGood,
                                             ::libaom_test::kOnePassGood),
                           ::testing::Values(1, 3), ::testing::Values(0, 6),
                           ::testing::Values(0, 6), ::testing::Values(1));
#endif  // !CONFIG_REALTIME_ONLY && !defined(AOM_VALGRIND_BUILD)

using ScopedAomImage = std::unique_ptr<aom_image_t, decltype(&aom_img_free)>;

struct ScopedAomCodec {
  aom_codec_ctx_t ctx = {};
  bool initialized = false;
  ScopedAomCodec() = default;
  ScopedAomCodec(const ScopedAomCodec &) = delete;
  ScopedAomCodec &operator=(const ScopedAomCodec &) = delete;
  ~ScopedAomCodec() {
    if (initialized) {
      EXPECT_EQ(aom_codec_destroy(&ctx), AOM_CODEC_OK);
    }
  }
};

#if CONFIG_MULTITHREAD && !CONFIG_REALTIME_ONLY
void FillPatternImage8(aom_image_t *img, int frame_idx) {
  for (int plane = AOM_PLANE_Y; plane <= AOM_PLANE_V; ++plane) {
    const int w = aom_img_plane_width(img, plane);
    const int h = aom_img_plane_height(img, plane);
    const int stride = img->stride[plane];
    uint8_t *const buf = img->planes[plane];
    for (int r = 0; r < h; ++r) {
      for (int c = 0; c < w; ++c) {
        buf[r * stride + c] =
            static_cast<uint8_t>((r * 7 + c * 11 + frame_idx * 29) & 0xff);
      }
    }
  }
}
#endif  // CONFIG_MULTITHREAD && !CONFIG_REALTIME_ONLY

void EncodeFrameCollectPackets(aom_codec_ctx_t *enc, const aom_image_t *img,
                               int64_t pts, aom_enc_frame_flags_t flags,
                               std::vector<std::vector<uint8_t>> *packets) {
  ASSERT_EQ(aom_codec_encode(enc, img, pts, 1, flags), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  const aom_codec_cx_pkt_t *pkt = nullptr;
  while ((pkt = aom_codec_get_cx_data(enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      const uint8_t *const data =
          static_cast<const uint8_t *>(pkt->data.frame.buf);
      packets->emplace_back(data, data + pkt->data.frame.sz);
    }
  }
}

void FlushEncoderCollectPackets(aom_codec_ctx_t *enc,
                                std::vector<std::vector<uint8_t>> *packets) {
  EncodeFrameCollectPackets(enc, nullptr, 0, 0, packets);
}

#if CONFIG_MULTITHREAD && !CONFIG_REALTIME_ONLY
TEST(EncodeRowMt0Test, TileReallocWithRestorationDeterminism) {
  auto encode_stages = [](int threads,
                          std::vector<std::vector<uint8_t>> *packets) {
    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
              AOM_CODEC_OK);
    cfg.g_w = 512;
    cfg.g_h = 256;
    cfg.g_forced_max_frame_width = 512;
    cfg.g_forced_max_frame_height = 256;
    cfg.g_threads = threads;
    cfg.g_lag_in_frames = 0;
    cfg.g_pass = AOM_RC_ONE_PASS;
    cfg.rc_end_usage = AOM_Q;

    ScopedAomImage img_512(
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 512, 256, 1), &aom_img_free);
    ScopedAomImage img_256(
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 256, 128, 1), &aom_img_free);
    ASSERT_NE(img_512, nullptr);
    ASSERT_NE(img_256, nullptr);

    ScopedAomCodec enc;
    ASSERT_EQ(aom_codec_enc_init(&enc.ctx, iface, &cfg, 0), AOM_CODEC_OK);
    enc.initialized = true;
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ROW_MT, 0u), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CPUUSED, 4), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CQ_LEVEL, 32u),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_RESTORATION, 1u),
              AOM_CODEC_OK);
    ASSERT_EQ(
        aom_codec_control(&enc.ctx, AV1E_SET_SUPERBLOCK_SIZE,
                          static_cast<unsigned int>(AOM_SUPERBLOCK_SIZE_64X64)),
        AOM_CODEC_OK);

    struct Stage {
      int w;
      int h;
      unsigned int tile_cols_log2;
      unsigned int tile_rows_log2;
      aom_image_t *img;
    };
    const Stage stages[] = {
      { 512, 256, 2u, 1u, img_512.get() },
      { 512, 256, 1u, 2u, img_512.get() },
      { 256, 128, 1u, 1u, img_256.get() },
      { 512, 256, 3u, 2u, img_512.get() },
    };

    int64_t pts = 0;
    for (int s = 0; s < 4; ++s) {
      cfg.g_w = stages[s].w;
      cfg.g_h = stages[s].h;
      ASSERT_EQ(aom_codec_enc_config_set(&enc.ctx, &cfg), AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_COLUMNS,
                                  stages[s].tile_cols_log2),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_ROWS,
                                  stages[s].tile_rows_log2),
                AOM_CODEC_OK);
      for (int f = 0; f < 4; ++f) {
        FillPatternImage8(stages[s].img, static_cast<int>(pts));
        ASSERT_NO_FATAL_FAILURE(EncodeFrameCollectPackets(
            &enc.ctx, stages[s].img, pts++, 0, packets));
      }
    }
    ASSERT_NO_FATAL_FAILURE(FlushEncoderCollectPackets(&enc.ctx, packets));
  };

  std::vector<std::vector<uint8_t>> packets_1t;
  std::vector<std::vector<uint8_t>> packets_4t;
  ASSERT_NO_FATAL_FAILURE(encode_stages(1, &packets_1t));
  ASSERT_NO_FATAL_FAILURE(encode_stages(4, &packets_4t));
  ASSERT_EQ(packets_1t.size(), 16u);
  EXPECT_EQ(packets_1t, packets_4t);

  ScopedAomCodec dec;
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.threads = 1;
  dec_cfg.allow_lowbitdepth = !FORCE_HIGHBITDEPTH_DECODING;
  ASSERT_EQ(aom_codec_dec_init(&dec.ctx, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  dec.initialized = true;
  int decoded_frames = 0;
  for (const auto &pkt : packets_4t) {
    ASSERT_EQ(aom_codec_decode(&dec.ctx, pkt.data(), pkt.size(), nullptr),
              AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_frame(&dec.ctx, &iter) != nullptr) {
      ++decoded_frames;
    }
  }
  EXPECT_EQ(decoded_frames, 16);
}
#endif  // CONFIG_MULTITHREAD && !CONFIG_REALTIME_ONLY

TEST(EncodeRowMt0Test, ExceedMaxTilesMultiFrame) {
  static_assert(32 * 32 > MAX_TILES, "");
  auto encode_exceed_max_tiles =
      [](unsigned int threads, std::vector<std::vector<uint8_t>> *packets) {
        aom_codec_iface_t *const iface = aom_codec_av1_cx();
        aom_codec_enc_cfg_t cfg;
        ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
                  AOM_CODEC_OK);
        cfg.g_w = 2048;
        cfg.g_h = 2048;
        cfg.g_threads = threads;
        cfg.g_lag_in_frames = 0;
        cfg.rc_end_usage = AOM_Q;

        ScopedAomImage img(
            aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 2048, 2048, 1),
            &aom_img_free);
        ASSERT_NE(img, nullptr);
        // Constant mid-grey keeps frame_abs_sum_level == 0 so bitstream packing
        // stays single-threaded (isolating tile encoding for > MAX_TILES).
        for (int plane = AOM_PLANE_Y; plane <= AOM_PLANE_V; ++plane) {
          const int h = aom_img_plane_height(img.get(), plane);
          const int w = aom_img_plane_width(img.get(), plane);
          for (int r = 0; r < h; ++r) {
            std::memset(img->planes[plane] + r * img->stride[plane], 128,
                        static_cast<size_t>(w));
          }
        }

        ScopedAomCodec enc;
        ASSERT_EQ(aom_codec_enc_init(&enc.ctx, iface, &cfg, 0), AOM_CODEC_OK);
        enc.initialized = true;
        ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ROW_MT, 0u),
                  AOM_CODEC_OK);
        ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CPUUSED, 8),
                  AOM_CODEC_OK);
        ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CQ_LEVEL, 63u),
                  AOM_CODEC_OK);
        ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_RESTORATION, 0u),
                  AOM_CODEC_OK);
        ASSERT_EQ(aom_codec_control(
                      &enc.ctx, AV1E_SET_SUPERBLOCK_SIZE,
                      static_cast<unsigned int>(AOM_SUPERBLOCK_SIZE_64X64)),
                  AOM_CODEC_OK);
        // 32 x 32 = 1024 tiles (> MAX_TILES = 512).
        ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_COLUMNS, 5u),
                  AOM_CODEC_OK);
        ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_ROWS, 5u),
                  AOM_CODEC_OK);

        for (int f = 0; f < 3; ++f) {
          ASSERT_NO_FATAL_FAILURE(
              EncodeFrameCollectPackets(&enc.ctx, img.get(), f, 0, packets));
        }
        ASSERT_NO_FATAL_FAILURE(FlushEncoderCollectPackets(&enc.ctx, packets));
      };

  std::vector<std::vector<uint8_t>> packets_1t;
  std::vector<std::vector<uint8_t>> packets_2t;
  ASSERT_NO_FATAL_FAILURE(encode_exceed_max_tiles(1u, &packets_1t));
  ASSERT_NO_FATAL_FAILURE(encode_exceed_max_tiles(2u, &packets_2t));
  ASSERT_EQ(packets_1t.size(), 3u);
  EXPECT_EQ(packets_1t, packets_2t);

  ScopedAomCodec dec;
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.threads = 1;
  dec_cfg.allow_lowbitdepth = !FORCE_HIGHBITDEPTH_DECODING;
  ASSERT_EQ(aom_codec_dec_init(&dec.ctx, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  dec.initialized = true;
  int decoded_frames = 0;
  for (const auto &pkt : packets_2t) {
    ASSERT_EQ(aom_codec_decode(&dec.ctx, pkt.data(), pkt.size(), nullptr),
              AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_frame(&dec.ctx, &iter) != nullptr) {
      aom_tile_info tile_info = {};
      ASSERT_EQ(aom_codec_control(&dec.ctx, AOMD_GET_TILE_INFO, &tile_info),
                AOM_CODEC_OK);
      EXPECT_EQ(tile_info.tile_columns, 32);
      EXPECT_EQ(tile_info.tile_rows, 32);
      ++decoded_frames;
    }
  }
  EXPECT_EQ(decoded_frames, 3);
}

#if CONFIG_MULTITHREAD && !CONFIG_REALTIME_ONLY
TEST(EncodeRowMt0Test, TplZeroCostPreservesPrevLevelFallback) {
  auto ppi = std::make_unique<AV1_PRIMARY>();
  auto cpi = std::make_unique<AV1_COMP>();
  cpi->ppi = ppi.get();

  AV1_COMMON *const cm = &cpi->common;
  cm->current_frame.frame_type = INTER_FRAME;
  cm->tiles.rows = 2;
  cm->tiles.cols = 2;
  cm->mi_params.mi_rows = 32;
  cm->mi_params.mi_cols = 32;
  cm->superres_scale_denominator = SCALE_NUMERATOR;
  cm->superres_upscaled_width = 128;

  std::vector<TileDataEnc> tiles(4);
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      TileInfo *const ti = &tiles[r * 2 + c].tile_info;
      ti->tile_row = r;
      ti->tile_col = c;
      ti->mi_row_start = r * 16;
      ti->mi_row_end = (r + 1) * 16;
      ti->mi_col_start = c * 16;
      ti->mi_col_end = (c + 1) * 16;
    }
  }
  cpi->tile_data = tiles.data();

  cpi->gf_frame_index = 1;
  ppi->tpl_data.ready = 1;
  ppi->tpl_data.tpl_stats_block_mis_log2 = 2;
  ppi->tpl_data.tpl_frame = ppi->tpl_data.tpl_stats_buffer;
  TplDepFrame *const tpl_frame = &ppi->tpl_data.tpl_frame[cpi->gf_frame_index];
  tpl_frame->is_valid = 1;
  tpl_frame->stride = 8;
  tpl_frame->width = 8;
  tpl_frame->height = 8;
  std::vector<TplDepStats> tpl_stats(64);
  tpl_frame->tpl_stats_ptr = tpl_stats.data();

  AV1EncRowMultiThreadInfo enc_row_mt = {};
  const uint64_t prev_levels[4] = { 10, 500, 200, 300 };

  // When TPL total_cost == 0, fallback to prev_levels must be preserved.
  av1_init_tile_encode_order(cpi.get(), &enc_row_mt, prev_levels, 4);
  EXPECT_EQ(enc_row_mt.tile_order[0], 1);
  EXPECT_EQ(enc_row_mt.tile_order[1], 3);
  EXPECT_EQ(enc_row_mt.tile_order[2], 2);
  EXPECT_EQ(enc_row_mt.tile_order[3], 0);

  // When TPL has positive inter_cost on tile 2, TPL order takes precedence.
  tpl_stats[4 * tpl_frame->stride + 0].inter_cost = 1000;
  av1_init_tile_encode_order(cpi.get(), &enc_row_mt, prev_levels, 4);
  EXPECT_EQ(enc_row_mt.tile_order[0], 2);
  EXPECT_EQ(enc_row_mt.tile_order[1], 0);
  EXPECT_EQ(enc_row_mt.tile_order[2], 1);
  EXPECT_EQ(enc_row_mt.tile_order[3], 3);
}

#if CONFIG_QUANT_MATRIX && !defined(AOM_VALGRIND_BUILD)
// Regression test: av1_frame_init_quantizer() must populate per-segment
// qmatrix pointers for all active segments so variance AQ (--aq-mode=1) with
// --enable-qm=1 produces deterministic bitstreams across thread counts for
// both row-mt=0 and row-mt=1. Excluded from Valgrind builds due to run-time.
TEST(AVxEncoderThreadQMatrixTest, VarianceAqDeterminism) {
  constexpr int kWidth = 512;
  constexpr int kHeight = 256;
  constexpr int kFrames = 6;

  std::vector<ScopedAomImage> frames;
  frames.reserve(kFrames);
  for (int f = 0; f < kFrames; ++f) {
    frames.emplace_back(
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1),
        &aom_img_free);
    ScopedAomImage &img = frames.back();
    ASSERT_NE(img, nullptr);
    for (int plane = AOM_PLANE_Y; plane <= AOM_PLANE_V; ++plane) {
      const int w = aom_img_plane_width(img.get(), plane);
      const int h = aom_img_plane_height(img.get(), plane);
      const int stride = img->stride[plane];
      uint8_t *const buf = img->planes[plane];
      for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
          int val;
          if (plane == AOM_PLANE_Y) {
            // Mix smooth and textured 64x64 superblocks across tiles so
            // variance AQ selects different segments across blocks and tiles.
            const int sb_idx = ((r >> 6) * 5 + (c >> 6) + f * 3) & 7;
            const int base = 80 + ((r * 3 + c * 5 + f * 17) & 63);
            const int noise =
                (((r * 13 + c * 7 + f * 19) ^ (r >> 1) ^ (c >> 2)) & 7) - 3;
            const int delta = (sb_idx == 0) ? 0 : (noise * sb_idx);
            val = base + delta;
          } else {
            val = 110 + ((r + c + f) & 31);
          }
          buf[r * stride + c] = static_cast<uint8_t>(val & 0xff);
        }
      }
    }
  }

  auto encode_qm_vaq = [&](unsigned int threads, unsigned int row_mt,
                           std::vector<std::vector<uint8_t>> *packets) {
    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
              AOM_CODEC_OK);
    cfg.g_w = kWidth;
    cfg.g_h = kHeight;
    cfg.g_threads = threads;
    cfg.g_lag_in_frames = 8;
    cfg.g_pass = AOM_RC_ONE_PASS;
    cfg.rc_end_usage = AOM_Q;

    ScopedAomCodec enc;
    ASSERT_EQ(aom_codec_enc_init(&enc.ctx, iface, &cfg, 0), AOM_CODEC_OK);
    enc.initialized = true;
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ROW_MT, row_mt),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CPUUSED, 5), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AOME_SET_CQ_LEVEL, 40u),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_QM, 1u),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_AQ_MODE, 1u), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_TILE_COLUMNS, 2u),
              AOM_CODEC_OK);
    ASSERT_EQ(
        aom_codec_control(&enc.ctx, AV1E_SET_SUPERBLOCK_SIZE,
                          static_cast<unsigned int>(AOM_SUPERBLOCK_SIZE_64X64)),
        AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_RESTORATION, 0u),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc.ctx, AV1E_SET_ENABLE_TPL_MODEL, 0),
              AOM_CODEC_OK);

    for (int f = 0; f < kFrames; ++f) {
      ASSERT_NO_FATAL_FAILURE(
          EncodeFrameCollectPackets(&enc.ctx, frames[f].get(), f, 0, packets));
    }
    bool got_data = false;
    do {
      const size_t prev_size = packets->size();
      ASSERT_NO_FATAL_FAILURE(FlushEncoderCollectPackets(&enc.ctx, packets));
      got_data = packets->size() > prev_size;
    } while (got_data);
  };

  auto packets_to_md5s = [](const std::vector<std::vector<uint8_t>> &packets) {
    std::vector<std::string> md5s;
    md5s.reserve(packets.size());
    for (const auto &pkt : packets) {
      ::libaom_test::MD5 md5;
      md5.Add(pkt.data(), pkt.size());
      md5s.push_back(md5.Get());
    }
    return md5s;
  };

  std::vector<std::vector<uint8_t>> packets_rmt0_1t;
  std::vector<std::vector<uint8_t>> packets_rmt0_2t;
  std::vector<std::vector<uint8_t>> packets_rmt0_4t;
  ASSERT_NO_FATAL_FAILURE(encode_qm_vaq(1u, 0u, &packets_rmt0_1t));
  ASSERT_NO_FATAL_FAILURE(encode_qm_vaq(2u, 0u, &packets_rmt0_2t));
  ASSERT_NO_FATAL_FAILURE(encode_qm_vaq(4u, 0u, &packets_rmt0_4t));
  ASSERT_EQ(packets_rmt0_1t.size(), static_cast<size_t>(kFrames));
  const std::vector<std::string> md5_rmt0_1t = packets_to_md5s(packets_rmt0_1t);
  EXPECT_EQ(md5_rmt0_1t, packets_to_md5s(packets_rmt0_2t));
  EXPECT_EQ(md5_rmt0_1t, packets_to_md5s(packets_rmt0_4t));

  // row_mt=1 enables row-MT CDF averaging only when threads > 1, so compare
  // 2T vs 4T. Repeat 4T to catch worker-scheduling-dependent leaks.
  std::vector<std::vector<uint8_t>> packets_rmt1_2t;
  ASSERT_NO_FATAL_FAILURE(encode_qm_vaq(2u, 1u, &packets_rmt1_2t));
  ASSERT_EQ(packets_rmt1_2t.size(), static_cast<size_t>(kFrames));
  const std::vector<std::string> md5_rmt1_2t = packets_to_md5s(packets_rmt1_2t);
  for (int run = 0; run < 2; ++run) {
    std::vector<std::vector<uint8_t>> packets_rmt1_4t;
    ASSERT_NO_FATAL_FAILURE(encode_qm_vaq(4u, 1u, &packets_rmt1_4t));
    EXPECT_EQ(md5_rmt1_2t, packets_to_md5s(packets_rmt1_4t));
  }

  ScopedAomCodec dec;
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.threads = 1;
  dec_cfg.allow_lowbitdepth = !FORCE_HIGHBITDEPTH_DECODING;
  ASSERT_EQ(aom_codec_dec_init(&dec.ctx, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  dec.initialized = true;
  int decoded_frames = 0;
  for (const auto &pkt : packets_rmt0_4t) {
    ASSERT_EQ(aom_codec_decode(&dec.ctx, pkt.data(), pkt.size(), nullptr),
              AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_frame(&dec.ctx, &iter) != nullptr) {
      ++decoded_frames;
    }
  }
  EXPECT_EQ(decoded_frames, kFrames);
}
#endif  // CONFIG_QUANT_MATRIX && !defined(AOM_VALGRIND_BUILD)
#endif  // CONFIG_MULTITHREAD && !CONFIG_REALTIME_ONLY
}  // namespace
