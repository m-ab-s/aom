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

#include <climits>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "aom/aomcx.h"
#include "aom/aom_encoder.h"

#include "test/codec_factory.h"
#include "test/encode_test_driver.h"
#include "test/i420_video_source.h"
#include "test/md5_helper.h"
#include "test/util.h"

namespace {

enum { kSkip = 0, kDeltaQ = 1, kDeltaLF = 2, kReference = 3, kDeltaQMixed = 4 };

// Params: test mode, speed, aq_mode and screen_content mode.
class ROIMapTest
    : public ::libaom_test::CodecTestWith4Params<libaom_test::TestMode, int,
                                                 int, int>,
      public ::libaom_test::EncoderTest {
 protected:
  static const int kWidth = 640;
  static const int kHeight = 480;

  ROIMapTest() : EncoderTest(GET_PARAM(0)) {}
  ~ROIMapTest() override = default;

  void SetUp() override {
    InitializeConfig(GET_PARAM(1));
    cpu_used_ = GET_PARAM(2);
    aq_mode_ = GET_PARAM(3);
    screen_mode_ = GET_PARAM(4);
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() == 0) {
      encoder->Control(AOME_SET_CPUUSED, cpu_used_);
      encoder->Control(AV1E_SET_ALLOW_WARPED_MOTION, 0);
      encoder->Control(AV1E_SET_ENABLE_GLOBAL_MOTION, 0);
      encoder->Control(AV1E_SET_ENABLE_OBMC, 0);
      encoder->Control(AV1E_SET_ENABLE_TPL_MODEL, 0);
      encoder->Control(AV1E_SET_DELTAQ_MODE, 0);
      encoder->Control(AV1E_SET_DELTALF_MODE, 0);
      encoder->Control(AV1E_SET_AQ_MODE, aq_mode_ ? 3 : 0);
      encoder->Control(AV1E_SET_TUNE_CONTENT, screen_mode_);
      if (screen_mode_) encoder->Control(AV1E_SET_ENABLE_PALETTE, 1);
      aom_roi_map_t roi = aom_roi_map_t();
      const int block_size = 4;
      roi.rows = (kHeight + block_size - 1) / block_size;
      roi.cols = (kWidth + block_size - 1) / block_size;
      memset(&roi.skip, 0, sizeof(roi.skip));
      memset(&roi.delta_q, 0, sizeof(roi.delta_q));
      memset(&roi.delta_lf, 0, sizeof(roi.delta_lf));
      memset(roi.ref_frame, -1, sizeof(roi.ref_frame));
      // Set ROI map to be 1 (segment #1) in middle squere of image,
      // 0 elsewhere.
      roi.enabled = 1;
      roi.roi_map =
          (uint8_t *)calloc(roi.rows * roi.cols, sizeof(*roi.roi_map));
      for (unsigned int i = 0; i < roi.rows; ++i) {
        for (unsigned int j = 0; j < roi.cols; ++j) {
          const int idx = i * roi.cols + j;
          if (i > roi.rows / 4 && i < (3 * roi.rows) / 4 && j > roi.cols / 4 &&
              j < (3 * roi.cols) / 4)
            roi.roi_map[idx] = 1;
          else if (roi_feature_ == kDeltaQMixed && i < roi.rows / 4)
            roi.roi_map[idx] = 2;
          else
            roi.roi_map[idx] = 0;
        }
      }
      // Set the ROI feature, on segment #1.
      if (roi_feature_ == kSkip)
        roi.skip[1] = 1;
      else if (roi_feature_ == kDeltaQ)
        roi.delta_q[1] = -40;
      else if (roi_feature_ == kReference)
        roi.ref_frame[1] = 4;  // GOLDEN_FRAME;
      else if (roi_feature_ == kDeltaQMixed) {
        // Segment 2 must not end up lossless after segment 1 raised the q.
        roi.delta_q[1] = 10;
        roi.delta_q[2] = -63;
      }
      encoder->Control(AOME_SET_ROI_MAP, &roi);
      free(roi.roi_map);
    }
  }

  void ROISkipTest() {
    cfg_.g_lag_in_frames = 0;
    cfg_.rc_target_bitrate = 400;
    cfg_.rc_resize_mode = 0;
    cfg_.g_pass = AOM_RC_ONE_PASS;
    cfg_.rc_end_usage = AOM_CBR;
    cfg_.kf_max_dist = 90000;
    cfg_.rc_min_quantizer = 0;
    cfg_.rc_max_quantizer = 52;
    roi_feature_ = kSkip;
    ::libaom_test::I420VideoSource video("niklas_640_480_30.yuv", 640, 480, 30,
                                         1, 0, 400);

    ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  }

  void ROIDeltaQTest() {
    cfg_.g_lag_in_frames = 0;
    cfg_.rc_target_bitrate = 400;
    cfg_.rc_resize_mode = 0;
    cfg_.g_pass = AOM_RC_ONE_PASS;
    cfg_.rc_end_usage = AOM_CBR;
    cfg_.kf_max_dist = 90000;
    cfg_.rc_min_quantizer = 0;
    cfg_.rc_max_quantizer = 40;
    roi_feature_ = kDeltaQ;
    ::libaom_test::I420VideoSource video("niklas_640_480_30.yuv", 640, 480, 30,
                                         1, 0, 400);

    ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  }

  void ROIDeltaQMixedTest() {
    cfg_.g_lag_in_frames = 0;
    cfg_.rc_target_bitrate = 400;
    cfg_.rc_resize_mode = 0;
    cfg_.g_pass = AOM_RC_ONE_PASS;
    cfg_.rc_end_usage = AOM_CBR;
    cfg_.kf_max_dist = 90000;
    cfg_.rc_min_quantizer = 0;
    cfg_.rc_max_quantizer = 40;
    roi_feature_ = kDeltaQMixed;
    ::libaom_test::I420VideoSource video("niklas_640_480_30.yuv", 640, 480, 30,
                                         1, 0, 30);

    ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  }

  void ROIReferenceTest() {
    cfg_.g_lag_in_frames = 0;
    cfg_.rc_target_bitrate = 400;
    cfg_.rc_resize_mode = 0;
    cfg_.g_pass = AOM_RC_ONE_PASS;
    cfg_.rc_end_usage = AOM_CBR;
    cfg_.kf_max_dist = 90000;
    cfg_.rc_min_quantizer = 0;
    cfg_.rc_max_quantizer = 52;
    roi_feature_ = kReference;
    ::libaom_test::I420VideoSource video("niklas_640_480_30.yuv", 640, 480, 30,
                                         1, 0, 400);

    ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
  }

  int cpu_used_;
  int aq_mode_;
  int screen_mode_;

 private:
  int roi_feature_;
};

TEST_P(ROIMapTest, ROISkip) { ROISkipTest(); }

TEST_P(ROIMapTest, ROIDeltaQ) { ROIDeltaQTest(); }

TEST_P(ROIMapTest, ROIReference) { ROIReferenceTest(); }

TEST_P(ROIMapTest, ROIDeltaQMixed) { ROIDeltaQMixedTest(); }

AV1_INSTANTIATE_TEST_SUITE(ROIMapTest,
                           ::testing::Values(::libaom_test::kRealTime),
                           ::testing::Range(7, 12), ::testing::Values(0, 1),
                           ::testing::Values(0, 1));

// Codes the top left 32x32 of every 64x64 and skips the rest, so every
// superblock has a skipped segment and is coded without the variance
// partitioning. The output must not depend on the number of threads.
class ROIMapThreadTest : public ::libaom_test::CodecTestWithParam<int>,
                         public ::libaom_test::EncoderTest {
 protected:
  static const int kWidth = 640;
  static const int kHeight = 480;

  ROIMapThreadTest() : EncoderTest(GET_PARAM(0)), cpu_used_(GET_PARAM(1)) {}
  ~ROIMapThreadTest() override = default;

  void SetUp() override {
    InitializeConfig(::libaom_test::kRealTime);
    cfg_.g_lag_in_frames = 0;
    cfg_.rc_end_usage = AOM_CBR;
    cfg_.rc_target_bitrate = 4000;
    cfg_.kf_max_dist = 90000;
    cfg_.rc_min_quantizer = 0;
    cfg_.rc_max_quantizer = 52;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() != 0) return;
    encoder->Control(AOME_SET_CPUUSED, cpu_used_);
    encoder->Control(AV1E_SET_AQ_MODE, 0);
    encoder->Control(AV1E_SET_ROW_MT, 1);
    encoder->Control(AV1E_SET_TILE_COLUMNS, 1);
    // Costs updated per superblock differ between one thread and row mt.
    encoder->Control(AV1E_SET_COEFF_COST_UPD_FREQ, 3);
    encoder->Control(AV1E_SET_MODE_COST_UPD_FREQ, 3);
    encoder->Control(AV1E_SET_MV_COST_UPD_FREQ, 3);
    aom_roi_map_t roi = aom_roi_map_t();
    roi.rows = (kHeight + 3) / 4;
    roi.cols = (kWidth + 3) / 4;
    std::vector<uint8_t> map(roi.rows * roi.cols);
    for (unsigned int i = 0; i < roi.rows; ++i) {
      for (unsigned int j = 0; j < roi.cols; ++j) {
        map[i * roi.cols + j] = (i & 15) < 8 && (j & 15) < 8;
      }
    }
    roi.enabled = 1;
    roi.roi_map = map.data();
    memset(roi.ref_frame, -1, sizeof(roi.ref_frame));
    roi.skip[0] = 1;
    // Segment 1 needs a feature to stay a separate segment.
    roi.delta_q[1] = 8;
    encoder->Control(AOME_SET_ROI_MAP, &roi);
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
    ::libaom_test::I420VideoSource video("niklas_640_480_30.yuv", kWidth,
                                         kHeight, 30, 1, 0, 30);
    EXPECT_NO_FATAL_FAILURE(RunLoop(&video));
    return md5_;
  }

  int cpu_used_;
  std::vector<std::string> md5_;
};

TEST_P(ROIMapThreadTest, SameOutput) {
  const std::vector<std::string> ref = Encode(1);
  ASSERT_EQ(ref.size(), 30u);
  EXPECT_EQ(ref, Encode(2));
  EXPECT_EQ(ref, Encode(4));
}

AV1_INSTANTIATE_TEST_SUITE(ROIMapThreadTest, ::testing::Values(9));

// If an ROI map was set for a smaller frame size, a later frame size increase
// through aom_codec_enc_config_set() must not read past the end of the map.
// With a forced maximum frame size the increase happens after a frame has been
// encoded; without one it has to happen before the first frame, while the
// sequence header can still change.
void RunROIMapUpscaleTest(bool forced_max) {
  constexpr unsigned int kWidth = 320;
  constexpr unsigned int kHeight = 180;
  constexpr unsigned int kNewWidth = 1280;
  constexpr unsigned int kNewHeight = 720;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(AOM_CODEC_OK,
            aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME));
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  if (forced_max) {
    cfg.g_forced_max_frame_width = kNewWidth;
    cfg.g_forced_max_frame_height = kNewHeight;
  }
  aom_codec_ctx_t enc;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_init(&enc, iface, &cfg, 0));
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_control(&enc, AOME_SET_CPUUSED, 9));

  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kNewWidth, kNewHeight, 1);
  ASSERT_NE(image, nullptr);
  memset(image->img_data, 128, image->sz);
  ASSERT_EQ(aom_img_set_rect(image, 0, 0, kWidth, kHeight, 0), 0);
  aom_codec_pts_t pts = 0;
  if (forced_max) {
    ASSERT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, image, pts++, 1, 0));
  }

  // The map dimensions must match the frame size in 4x4 units, with the frame
  // height and width aligned to a multiple of 8.
  aom_roi_map_t roi = aom_roi_map_t();
  roi.rows = ((kHeight + 7) & ~7u) / 4;
  roi.cols = ((kWidth + 7) & ~7u) / 4;
  std::vector<uint8_t> map(roi.rows * roi.cols, 1);
  roi.enabled = 1;
  roi.roi_map = map.data();
  roi.delta_q[1] = -20;
  memset(roi.ref_frame, -1, sizeof(roi.ref_frame));
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_control(&enc, AOME_SET_ROI_MAP, &roi));
  if (forced_max) {
    ASSERT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, image, pts++, 1, 0));
  }

  cfg.g_w = kNewWidth;
  cfg.g_h = kNewHeight;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_config_set(&enc, &cfg));
  ASSERT_EQ(aom_img_set_rect(image, 0, 0, kNewWidth, kNewHeight, 0), 0);
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, image, pts++, 1, 0));
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, image, pts++, 1, 0));

  ASSERT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, nullptr, 0, 0, 0));
  aom_img_free(image);
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_destroy(&enc));
}

TEST(ROIMapUpscaleTest, WithForcedMaxFrameSize) { RunROIMapUpscaleTest(true); }

TEST(ROIMapUpscaleTest, WithoutForcedMaxFrameSize) {
  RunROIMapUpscaleTest(false);
}

void FillTexturedI420(aom_image_t *img, int seed) {
  for (int p = 0; p < 3; ++p) {
    const unsigned int w = p ? (img->d_w + 1) / 2 : img->d_w;
    const unsigned int h = p ? (img->d_h + 1) / 2 : img->d_h;
    for (unsigned int r = 0; r < h; ++r) {
      uint8_t *const row = img->planes[p] + r * img->stride[p];
      for (unsigned int c = 0; c < w; ++c) {
        row[c] = static_cast<uint8_t>(
            ((r * 13 + c * 7 + seed * 29 + (r ^ c) * 3) & 0x7f) + 64);
      }
    }
  }
}

std::vector<uint8_t> EncodeOneFrame(aom_codec_ctx_t *enc, aom_image_t *img,
                                    aom_codec_pts_t pts,
                                    aom_enc_frame_flags_t flags = 0) {
  std::vector<uint8_t> bytes;
  EXPECT_EQ(aom_codec_encode(enc, img, pts, 1, flags), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  const aom_codec_cx_pkt_t *pkt = nullptr;
  while ((pkt = aom_codec_get_cx_data(enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      const uint8_t *const buf =
          static_cast<const uint8_t *>(pkt->data.frame.buf);
      bytes.insert(bytes.end(), buf, buf + pkt->data.frame.sz);
    }
  }
  return bytes;
}

aom_roi_map_t MakeDeltaQRoi(unsigned int width, unsigned int height,
                            int delta_q1, std::vector<uint8_t> *map) {
  aom_roi_map_t roi = {};
  roi.rows = ((height + 7) & ~7u) / 4;
  roi.cols = ((width + 7) & ~7u) / 4;
  map->assign(roi.rows * roi.cols, 0);
  for (unsigned int r = 0; r < roi.rows; ++r) {
    for (unsigned int c = 0; c < roi.cols; ++c) {
      if (r >= roi.rows / 4 && r < (3 * roi.rows) / 4 && c >= roi.cols / 4 &&
          c < (3 * roi.cols) / 4) {
        (*map)[r * roi.cols + c] = 1;
      }
    }
  }
  roi.enabled = 1;
  roi.roi_map = map->data();
  roi.delta_q[1] = delta_q1;
  for (int i = 0; i < AOM_MAX_SEGMENTS; ++i) roi.ref_frame[i] = -1;
  return roi;
}

void InitTwoSpatialLayerRealtimeAomQ(unsigned int width, unsigned int height,
                                     aom_codec_ctx_t *enc) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = width;
  cfg.g_h = height;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_min_quantizer = 1;
  cfg.rc_max_quantizer = 63;
  cfg.use_fixed_qp_offsets = 2;
  ASSERT_EQ(aom_codec_enc_init(enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CQ_LEVEL, 45), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_NUMBER_SPATIAL_LAYERS, 2),
            AOM_CODEC_OK);

  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 2;
  svc_params.number_temporal_layers = 1;
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 2;
  svc_params.scaling_factor_num[1] = 1;
  svc_params.scaling_factor_den[1] = 1;
  for (int i = 0; i < 2; ++i) {
    svc_params.min_quantizers[i] = 1;
    svc_params.max_quantizers[i] = 63;
    svc_params.layer_target_bitrate[i] = 500 * (i + 1);
  }
  svc_params.framerate_factor[0] = 1;
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);
}

// Reproduces b/594708662: AOME_SET_ROI_MAP must accept per-spatial-layer ROI
// dimensions ahead of encoding each spatial layer.
TEST(ROIMapSvcTest, MultiSpatialLayerAppliesPerLayerRoi) {
  constexpr unsigned int kS1W = 640;
  constexpr unsigned int kS1H = 360;
  constexpr unsigned int kS0W = 320;
  constexpr unsigned int kS0H = 180;

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kS1W, kS1H, 1), &aom_img_free);
  ASSERT_NE(img, nullptr);

  aom_codec_ctx_t enc_roi;
  aom_codec_ctx_t enc_base;
  ASSERT_NO_FATAL_FAILURE(
      InitTwoSpatialLayerRealtimeAomQ(kS1W, kS1H, &enc_roi));
  ASSERT_NO_FATAL_FAILURE(
      InitTwoSpatialLayerRealtimeAomQ(kS1W, kS1H, &enc_base));

  std::vector<uint8_t> map_s0;
  std::vector<uint8_t> map_s1;
  aom_roi_map_t roi_s0 = MakeDeltaQRoi(kS0W, kS0H, -25, &map_s0);
  aom_roi_map_t roi_s1 = MakeDeltaQRoi(kS1W, kS1H, -25, &map_s1);

  for (int f = 0; f < 3; ++f) {
    FillTexturedI420(img.get(), f);
    for (int sl = 0; sl < 2; ++sl) {
      aom_svc_layer_id_t layer_id = { sl, 0 };
      ASSERT_EQ(aom_codec_control(&enc_roi, AV1E_SET_SVC_LAYER_ID, &layer_id),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc_base, AV1E_SET_SVC_LAYER_ID, &layer_id),
                AOM_CODEC_OK);

      aom_roi_map_t *const layer_roi = (sl == 0) ? &roi_s0 : &roi_s1;
      ASSERT_EQ(aom_codec_control(&enc_roi, AOME_SET_ROI_MAP, layer_roi),
                AOM_CODEC_OK);

      const std::vector<uint8_t> pkt_roi =
          EncodeOneFrame(&enc_roi, img.get(), f);
      const std::vector<uint8_t> pkt_base =
          EncodeOneFrame(&enc_base, img.get(), f);
      EXPECT_FALSE(pkt_roi.empty());
      EXPECT_GT(pkt_roi.size(), pkt_base.size())
          << "frame " << f << " sl " << sl;
    }
  }

  ASSERT_EQ(aom_codec_destroy(&enc_roi), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_base), AOM_CODEC_OK);
}

// Reproduces b/594708662: enabling ROI and immediately disabling it before
// encoding via a null map with zero dimensions must match the baseline encoder
// byte-for-byte across spatial layers.
TEST(ROIMapSvcTest, MultiSpatialLayerDisableBeforeEncodeMatchesBaseline) {
  constexpr unsigned int kS1W = 640;
  constexpr unsigned int kS1H = 360;
  constexpr unsigned int kS0W = 320;
  constexpr unsigned int kS0H = 180;

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kS1W, kS1H, 1), &aom_img_free);
  ASSERT_NE(img, nullptr);

  aom_codec_ctx_t enc_disabled;
  aom_codec_ctx_t enc_base;
  ASSERT_NO_FATAL_FAILURE(
      InitTwoSpatialLayerRealtimeAomQ(kS1W, kS1H, &enc_disabled));
  ASSERT_NO_FATAL_FAILURE(
      InitTwoSpatialLayerRealtimeAomQ(kS1W, kS1H, &enc_base));

  std::vector<uint8_t> map_s0;
  std::vector<uint8_t> map_s1;
  aom_roi_map_t roi_s0 = MakeDeltaQRoi(kS0W, kS0H, -25, &map_s0);
  aom_roi_map_t roi_s1 = MakeDeltaQRoi(kS1W, kS1H, -25, &map_s1);
  aom_roi_map_t roi_off = {};

  for (int f = 0; f < 3; ++f) {
    FillTexturedI420(img.get(), f);
    for (int sl = 0; sl < 2; ++sl) {
      aom_svc_layer_id_t layer_id = { sl, 0 };
      ASSERT_EQ(
          aom_codec_control(&enc_disabled, AV1E_SET_SVC_LAYER_ID, &layer_id),
          AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc_base, AV1E_SET_SVC_LAYER_ID, &layer_id),
                AOM_CODEC_OK);

      aom_roi_map_t *const layer_roi = (sl == 0) ? &roi_s0 : &roi_s1;
      ASSERT_EQ(aom_codec_control(&enc_disabled, AOME_SET_ROI_MAP, layer_roi),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc_disabled, AOME_SET_ROI_MAP, &roi_off),
                AOM_CODEC_OK);

      EXPECT_EQ(EncodeOneFrame(&enc_disabled, img.get(), f),
                EncodeOneFrame(&enc_base, img.get(), f))
          << "frame " << f << " sl " << sl;
    }
  }

  ASSERT_EQ(aom_codec_destroy(&enc_disabled), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_base), AOM_CODEC_OK);
}

TEST(ROIMapSvcTest, SetRoiBeforeConfigResizeAppliesToResizedFrame) {
  constexpr unsigned int kSmallW = 320;
  constexpr unsigned int kSmallH = 180;
  constexpr unsigned int kLargeW = 640;
  constexpr unsigned int kLargeH = 360;

  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kSmallW;
  cfg.g_h = kSmallH;
  cfg.g_forced_max_frame_width = kLargeW;
  cfg.g_forced_max_frame_height = kLargeH;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_min_quantizer = 1;
  cfg.rc_max_quantizer = 63;
  cfg.use_fixed_qp_offsets = 2;

  aom_codec_ctx_t enc_roi;
  aom_codec_ctx_t enc_base;
  ASSERT_EQ(aom_codec_enc_init(&enc_roi, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_enc_init(&enc_base, iface, &cfg, 0), AOM_CODEC_OK);
  for (aom_codec_ctx_t *enc : { &enc_roi, &enc_base }) {
    ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AOME_SET_CQ_LEVEL, 45), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
  }

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kLargeW, kLargeH, 1),
      &aom_img_free);
  ASSERT_NE(img, nullptr);
  ASSERT_EQ(aom_img_set_rect(img.get(), 0, 0, kSmallW, kSmallH, 0), 0);
  FillTexturedI420(img.get(), 0);
  EXPECT_FALSE(EncodeOneFrame(&enc_roi, img.get(), 0).empty());
  EXPECT_FALSE(EncodeOneFrame(&enc_base, img.get(), 0).empty());

  // Configure ROI map for the upcoming resized dimensions before updating
  // config or encoding at the new size.
  std::vector<uint8_t> map_large;
  aom_roi_map_t roi_large = MakeDeltaQRoi(kLargeW, kLargeH, -25, &map_large);
  ASSERT_EQ(aom_codec_control(&enc_roi, AOME_SET_ROI_MAP, &roi_large),
            AOM_CODEC_OK);

  cfg.g_w = kLargeW;
  cfg.g_h = kLargeH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc_roi, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_enc_config_set(&enc_base, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_img_set_rect(img.get(), 0, 0, kLargeW, kLargeH, 0), 0);
  FillTexturedI420(img.get(), 1);
  const std::vector<uint8_t> pkt_roi = EncodeOneFrame(&enc_roi, img.get(), 1);
  const std::vector<uint8_t> pkt_base = EncodeOneFrame(&enc_base, img.get(), 1);
  EXPECT_GT(pkt_roi.size(), pkt_base.size());

  ASSERT_EQ(aom_codec_destroy(&enc_roi), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_base), AOM_CODEC_OK);
}

void InitRealtimeAomQ(unsigned int width, unsigned int height,
                      unsigned int aq_mode, aom_codec_ctx_t *enc) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = width;
  cfg.g_h = height;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_min_quantizer = 1;
  cfg.rc_max_quantizer = 63;
  cfg.use_fixed_qp_offsets = 2;
  ASSERT_EQ(aom_codec_enc_init(enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CQ_LEVEL, 48), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_AQ_MODE, aq_mode), AOM_CODEC_OK);
}

enum class RoiDisableMethod { kNullMap, kInactiveFeatures };

std::string RoiDisableMethodName(
    const ::testing::TestParamInfo<RoiDisableMethod> &param_info) {
  switch (param_info.param) {
    case RoiDisableMethod::kNullMap: return "NullMap";
    case RoiDisableMethod::kInactiveFeatures: return "InactiveFeatures";
  }
  return "Unknown";
}

aom_roi_map_t MakeDisableRoi(RoiDisableMethod method, uint8_t *dummy_map) {
  aom_roi_map_t roi = {};
  if (method == RoiDisableMethod::kNullMap) return roi;
  roi.roi_map = dummy_map;
  roi.rows = 1;
  roi.cols = 1;
  for (int i = 0; i < AOM_MAX_SEGMENTS; ++i) roi.ref_frame[i] = -1;
  return roi;
}

// Marks the left half inactive (0) and the right half active (1).
aom_active_map_t MakeHalfActiveMap(unsigned int width, unsigned int height,
                                   std::vector<uint8_t> *buf) {
  const unsigned int mb_rows = (height + 15) / 16;
  const unsigned int mb_cols = (width + 15) / 16;
  buf->assign(static_cast<size_t>(mb_rows) * mb_cols, 1);
  for (unsigned int r = 0; r < mb_rows; ++r) {
    for (unsigned int c = 0; c < mb_cols / 2; ++c) {
      (*buf)[r * mb_cols + c] = 0;
    }
  }
  return aom_active_map_t{ buf->data(), mb_rows, mb_cols };
}

std::vector<uint8_t> EncodeWithSlot(aom_codec_ctx_t *enc, aom_image_t *img,
                                    aom_codec_pts_t pts, int ref_slot,
                                    int refresh_slot, bool is_key = false) {
  aom_svc_ref_frame_config_t ref_cfg = {};
  for (int &idx : ref_cfg.ref_idx) idx = ref_slot;
  if (!is_key) ref_cfg.reference[0] = 1;  // LAST
  ref_cfg.refresh[refresh_slot] = 1;
  EXPECT_EQ(aom_codec_control(enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
            AOM_CODEC_OK);
  return EncodeOneFrame(enc, img, pts, is_key ? AOM_EFLAG_FORCE_KF : 0);
}

class ROIMapDisableAfterActiveTest
    : public ::testing::TestWithParam<RoiDisableMethod> {
 protected:
  void TearDown() override {
    if (enc_roi_init_) {
      EXPECT_EQ(aom_codec_destroy(&enc_roi_), AOM_CODEC_OK);
    }
    if (enc_base_init_) {
      EXPECT_EQ(aom_codec_destroy(&enc_base_), AOM_CODEC_OK);
    }
  }

  // Encodes frame 0 into slot 0, frame 1 with active ROI into slot 1 (so
  // av1_apply_roi_map() sets cm->seg.enabled, roi->delta_qp_enabled, and
  // roi->reference_enabled), disables ROI via GetParam(), and encodes frame 2
  // referencing the untouched slot 0.
  void RunActiveRoiThenDisable(unsigned int aq_mode,
                               std::vector<uint8_t> *pkt_roi_1,
                               std::vector<uint8_t> *pkt_roi_2,
                               std::vector<uint8_t> *pkt_base_2 = nullptr) {
    constexpr unsigned int kW = 320;
    constexpr unsigned int kH = 192;

    std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kW, kH, 1), &aom_img_free);
    ASSERT_NE(img, nullptr);

    ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, aq_mode, &enc_roi_));
    enc_roi_init_ = true;
    ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, aq_mode, &enc_base_));
    enc_base_init_ = true;

    FillTexturedI420(img.get(), 0);
    ASSERT_EQ(EncodeWithSlot(&enc_roi_, img.get(), 0, 0, 0, /*is_key=*/true),
              EncodeWithSlot(&enc_base_, img.get(), 0, 0, 0, /*is_key=*/true));

    std::vector<uint8_t> roi_map;
    aom_roi_map_t roi_on = MakeDeltaQRoi(kW, kH, -30, &roi_map);
    roi_on.delta_q[0] = -25;
    roi_on.ref_frame[1] = 1;  // LAST_FRAME
    FillTexturedI420(img.get(), 1);
    ASSERT_EQ(aom_codec_control(&enc_roi_, AOME_SET_ROI_MAP, &roi_on),
              AOM_CODEC_OK);
    *pkt_roi_1 = EncodeWithSlot(&enc_roi_, img.get(), 1, 0, 1);
    const std::vector<uint8_t> pkt_base_1 =
        EncodeWithSlot(&enc_base_, img.get(), 1, 0, 1);
    ASSERT_GT(pkt_roi_1->size(), pkt_base_1.size());

    uint8_t dummy_seg = 0;
    aom_roi_map_t roi_off = MakeDisableRoi(GetParam(), &dummy_seg);
    ASSERT_EQ(aom_codec_control(&enc_roi_, AOME_SET_ROI_MAP, &roi_off),
              AOM_CODEC_OK);

    FillTexturedI420(img.get(), 2);
    *pkt_roi_2 = EncodeWithSlot(&enc_roi_, img.get(), 2, 0, 2);
    if (pkt_base_2 != nullptr) {
      *pkt_base_2 = EncodeWithSlot(&enc_base_, img.get(), 2, 0, 2);
    }
  }

 private:
  aom_codec_ctx_t enc_roi_ = {};
  aom_codec_ctx_t enc_base_ = {};
  bool enc_roi_init_ = false;
  bool enc_base_init_ = false;
};

TEST_P(ROIMapDisableAfterActiveTest, MatchesBaselineWithoutAq) {
  std::vector<uint8_t> pkt_roi_1;
  std::vector<uint8_t> pkt_roi_2;
  std::vector<uint8_t> pkt_base_2;
  ASSERT_NO_FATAL_FAILURE(RunActiveRoiThenDisable(/*aq_mode=*/0, &pkt_roi_1,
                                                  &pkt_roi_2, &pkt_base_2));
  EXPECT_EQ(pkt_roi_2, pkt_base_2);
}

// With CYCLIC_REFRESH_AQ, disabling ROI after an active ROI frame must drop
// frame 2 back below the ROI-boosted size.
TEST_P(ROIMapDisableAfterActiveTest, ClearsRoiWithCyclicRefresh) {
  std::vector<uint8_t> pkt_roi_1;
  std::vector<uint8_t> pkt_roi_2;
  ASSERT_NO_FATAL_FAILURE(
      RunActiveRoiThenDisable(/*aq_mode=*/3, &pkt_roi_1, &pkt_roi_2));
  EXPECT_FALSE(pkt_roi_2.empty());
  EXPECT_LT(pkt_roi_2.size(), pkt_roi_1.size());
}

INSTANTIATE_TEST_SUITE_P(All, ROIMapDisableAfterActiveTest,
                         ::testing::Values(RoiDisableMethod::kNullMap,
                                           RoiDisableMethod::kInactiveFeatures),
                         RoiDisableMethodName);

enum class PriorRoiState { kAlreadyDisabled, kPendingEnable };

class ROIMapDisablePreservesActiveMapTest
    : public ::testing::TestWithParam<PriorRoiState> {};

// Disabling ROI while active_map is already active (after active_map.update
// resets to 0) must keep active_map enabled on the next frame without
// re-sending it.
TEST_P(ROIMapDisablePreservesActiveMapTest, KeepsActiveMapEnabled) {
  constexpr unsigned int kW = 320;
  constexpr unsigned int kH = 192;

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kW, kH, 1), &aom_img_free);
  ASSERT_NE(img, nullptr);

  std::vector<uint8_t> am_buf;
  aom_active_map_t active_map = MakeHalfActiveMap(kW, kH, &am_buf);

  aom_codec_ctx_t enc_test;
  aom_codec_ctx_t enc_ref;
  aom_codec_ctx_t enc_no_am;
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, 0, &enc_test));
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, 0, &enc_ref));
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, 0, &enc_no_am));

  FillTexturedI420(img.get(), 0);
  ASSERT_FALSE(EncodeOneFrame(&enc_test, img.get(), 0).empty());
  ASSERT_FALSE(EncodeOneFrame(&enc_ref, img.get(), 0).empty());
  ASSERT_FALSE(EncodeOneFrame(&enc_no_am, img.get(), 0).empty());

  ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ACTIVEMAP, &active_map),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc_ref, AOME_SET_ACTIVEMAP, &active_map),
            AOM_CODEC_OK);
  FillTexturedI420(img.get(), 1);
  ASSERT_EQ(EncodeOneFrame(&enc_test, img.get(), 1),
            EncodeOneFrame(&enc_ref, img.get(), 1));
  ASSERT_FALSE(EncodeOneFrame(&enc_no_am, img.get(), 1).empty());

  std::vector<uint8_t> roi_map;
  if (GetParam() == PriorRoiState::kPendingEnable) {
    aom_roi_map_t roi_on = MakeDeltaQRoi(kW, kH, -30, &roi_map);
    ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ROI_MAP, &roi_on),
              AOM_CODEC_OK);
  }
  aom_roi_map_t roi_null = {};
  ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ROI_MAP, &roi_null),
            AOM_CODEC_OK);

  FillTexturedI420(img.get(), 2);
  const std::vector<uint8_t> pkt_test = EncodeOneFrame(&enc_test, img.get(), 2);
  const std::vector<uint8_t> pkt_ref = EncodeOneFrame(&enc_ref, img.get(), 2);
  const std::vector<uint8_t> pkt_no_am =
      EncodeOneFrame(&enc_no_am, img.get(), 2);
  EXPECT_EQ(pkt_test, pkt_ref);
  EXPECT_LT(pkt_test.size(), pkt_no_am.size());

  ASSERT_EQ(aom_codec_destroy(&enc_test), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_ref), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_no_am), AOM_CODEC_OK);
}

INSTANTIATE_TEST_SUITE_P(
    All, ROIMapDisablePreservesActiveMapTest,
    ::testing::Values(PriorRoiState::kAlreadyDisabled,
                      PriorRoiState::kPendingEnable),
    [](const ::testing::TestParamInfo<PriorRoiState> &param_info) {
      switch (param_info.param) {
        case PriorRoiState::kAlreadyDisabled: return "AlreadyDisabled";
        case PriorRoiState::kPendingEnable: return "PendingEnable";
      }
      return "Unknown";
    });

enum class RoiActiveMapOrder {
  kDisableRoiThenEnableActiveMap,
  kEnableActiveMapThenDisableRoi,
};

class ROIMapDisableWithActiveMapTest
    : public ::testing::TestWithParam<RoiActiveMapOrder> {};

// After encoding with ROI features on segment 0 (AM_SEGMENT_ID_ACTIVE),
// disabling ROI and enabling active_map must not leave stale ROI segment
// features active on the next frame, regardless of call order.
TEST_P(ROIMapDisableWithActiveMapTest, ClearsStaleSegmentFeatures) {
  constexpr unsigned int kW = 320;
  constexpr unsigned int kH = 192;

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kW, kH, 1), &aom_img_free);
  ASSERT_NE(img, nullptr);

  std::vector<uint8_t> am_buf;
  aom_active_map_t active_map = MakeHalfActiveMap(kW, kH, &am_buf);
  std::vector<uint8_t> seg0_map;
  aom_roi_map_t roi_seg0 = MakeDeltaQRoi(kW, kH, -30, &seg0_map);
  roi_seg0.delta_q[0] = -35;
  aom_roi_map_t roi_null = {};

  aom_codec_ctx_t enc_test;
  aom_codec_ctx_t enc_ref;
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, 0, &enc_test));
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, 0, &enc_ref));

  FillTexturedI420(img.get(), 0);
  ASSERT_EQ(EncodeWithSlot(&enc_test, img.get(), 0, 0, 0, /*is_key=*/true),
            EncodeWithSlot(&enc_ref, img.get(), 0, 0, 0, /*is_key=*/true));

  FillTexturedI420(img.get(), 1);
  ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ROI_MAP, &roi_seg0),
            AOM_CODEC_OK);
  const std::vector<uint8_t> pkt_test_1 =
      EncodeWithSlot(&enc_test, img.get(), 1, 0, 1);
  const std::vector<uint8_t> pkt_ref_1 =
      EncodeWithSlot(&enc_ref, img.get(), 1, 0, 1);
  ASSERT_GT(pkt_test_1.size(), pkt_ref_1.size());

  if (GetParam() == RoiActiveMapOrder::kDisableRoiThenEnableActiveMap) {
    ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ROI_MAP, &roi_null),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ACTIVEMAP, &active_map),
              AOM_CODEC_OK);
  } else {
    ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ACTIVEMAP, &active_map),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ROI_MAP, &roi_null),
              AOM_CODEC_OK);
  }
  ASSERT_EQ(aom_codec_control(&enc_ref, AOME_SET_ACTIVEMAP, &active_map),
            AOM_CODEC_OK);

  FillTexturedI420(img.get(), 2);
  EXPECT_EQ(EncodeWithSlot(&enc_test, img.get(), 2, 0, 2),
            EncodeWithSlot(&enc_ref, img.get(), 2, 0, 2));

  ASSERT_EQ(aom_codec_destroy(&enc_test), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_ref), AOM_CODEC_OK);
}

INSTANTIATE_TEST_SUITE_P(
    All, ROIMapDisableWithActiveMapTest,
    ::testing::Values(RoiActiveMapOrder::kDisableRoiThenEnableActiveMap,
                      RoiActiveMapOrder::kEnableActiveMapThenDisableRoi),
    [](const ::testing::TestParamInfo<RoiActiveMapOrder> &param_info) {
      switch (param_info.param) {
        case RoiActiveMapOrder::kDisableRoiThenEnableActiveMap:
          return "DisableRoiThenEnableActiveMap";
        case RoiActiveMapOrder::kEnableActiveMapThenDisableRoi:
          return "EnableActiveMapThenDisableRoi";
      }
      return "Unknown";
    });

// Setting a pending active_map and cancelling it with active_map == nullptr
// leaves active_map.enabled set while clearing active_map.update and
// percent_blocks_inactive to 0. Disabling ROI afterward must still clear the
// applied ROI segmentation state.
TEST(ROIMapSvcTest, DisableAfterCancelledPendingActiveMapClearsRoi) {
  constexpr unsigned int kW = 320;
  constexpr unsigned int kH = 192;

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kW, kH, 1), &aom_img_free);
  ASSERT_NE(img, nullptr);

  aom_codec_ctx_t enc_test;
  aom_codec_ctx_t enc_ref;
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, 0, &enc_test));
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQ(kW, kH, 0, &enc_ref));

  FillTexturedI420(img.get(), 0);
  ASSERT_EQ(EncodeWithSlot(&enc_test, img.get(), 0, 0, 0, /*is_key=*/true),
            EncodeWithSlot(&enc_ref, img.get(), 0, 0, 0, /*is_key=*/true));

  std::vector<uint8_t> seg0_map;
  aom_roi_map_t roi_seg0 = MakeDeltaQRoi(kW, kH, -30, &seg0_map);
  roi_seg0.delta_q[0] = -35;
  FillTexturedI420(img.get(), 1);
  ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ROI_MAP, &roi_seg0),
            AOM_CODEC_OK);
  const std::vector<uint8_t> pkt_test_1 =
      EncodeWithSlot(&enc_test, img.get(), 1, 0, 1);
  const std::vector<uint8_t> pkt_ref_1 =
      EncodeWithSlot(&enc_ref, img.get(), 1, 0, 1);
  ASSERT_GT(pkt_test_1.size(), pkt_ref_1.size());

  std::vector<uint8_t> am_buf;
  aom_active_map_t active_map = MakeHalfActiveMap(kW, kH, &am_buf);
  aom_active_map_t cancel_map = { nullptr, active_map.rows, active_map.cols };
  aom_roi_map_t roi_null = {};
  ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ACTIVEMAP, &active_map),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ACTIVEMAP, &cancel_map),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc_test, AOME_SET_ROI_MAP, &roi_null),
            AOM_CODEC_OK);

  FillTexturedI420(img.get(), 2);
  EXPECT_EQ(EncodeWithSlot(&enc_test, img.get(), 2, 0, 2),
            EncodeWithSlot(&enc_ref, img.get(), 2, 0, 2));

  ASSERT_EQ(aom_codec_destroy(&enc_test), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_ref), AOM_CODEC_OK);
}

class ROIMapValidationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
              AOM_CODEC_OK);
    cfg.g_w = 320;
    cfg.g_h = 180;
    cfg.g_lag_in_frames = 0;

    ASSERT_EQ(aom_codec_enc_init(&enc_, iface, &cfg, 0), AOM_CODEC_OK);
    initialized_ = true;
    ASSERT_EQ(aom_codec_control(&enc_, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
    valid_roi_ = MakeDeltaQRoi(cfg.g_w, cfg.g_h, -20, &valid_map_);
  }

  void TearDown() override {
    if (initialized_) {
      EXPECT_EQ(aom_codec_destroy(&enc_), AOM_CODEC_OK);
    }
  }

  aom_codec_ctx_t enc_ = {};
  bool initialized_ = false;
  std::vector<uint8_t> valid_map_;
  aom_roi_map_t valid_roi_ = {};
};

TEST_F(ROIMapValidationTest, AcceptsValidMap) {
  EXPECT_EQ(aom_codec_control(&enc_, AOME_SET_ROI_MAP, &valid_roi_),
            AOM_CODEC_OK);
}

TEST_F(ROIMapValidationTest, AcceptsDisableWithNullMap) {
  ASSERT_EQ(aom_codec_control(&enc_, AOME_SET_ROI_MAP, &valid_roi_),
            AOM_CODEC_OK);
  aom_roi_map_t roi_off = MakeDisableRoi(RoiDisableMethod::kNullMap, nullptr);
  EXPECT_EQ(aom_codec_control(&enc_, AOME_SET_ROI_MAP, &roi_off), AOM_CODEC_OK);
}

TEST_F(ROIMapValidationTest, AcceptsDisableWithInactiveFeatures) {
  ASSERT_EQ(aom_codec_control(&enc_, AOME_SET_ROI_MAP, &valid_roi_),
            AOM_CODEC_OK);
  aom_roi_map_t roi_off =
      MakeDisableRoi(RoiDisableMethod::kInactiveFeatures, valid_map_.data());
  EXPECT_EQ(aom_codec_control(&enc_, AOME_SET_ROI_MAP, &roi_off), AOM_CODEC_OK);
}

struct InvalidRoiDimensions {
  const char *name;
  unsigned int rows;
  unsigned int cols;
};

constexpr InvalidRoiDimensions kInvalidRoiDimensions[] = {
  { "ZeroRows", 0, 80 },
  { "ZeroCols", 46, 0 },
  // Odd dimensions can never match mi_rows/mi_cols (aligned to 8 pixels).
  { "OddRows", 45, 80 },
  { "OddCols", 46, 79 },
  // Dimensions exceeding AV1's max (65536 / 4) or 2^30 pixel area cap must
  // fail. (16384 * 4 - 7) * (4100 * 4 - 7) = 65529 * 16393 > 2^30.
  { "RowsExceedMax", 65536 / 4 + 2, 2 },
  { "ColsExceedMax", 2, 65536 / 4 + 2 },
  { "RowsNearUintMax", UINT_MAX - 1, 2 },
  { "AreaExceedsMax", 65536 / 4, 4100 },
};

class ROIMapInvalidDimensionsTest
    : public ROIMapValidationTest,
      public ::testing::WithParamInterface<InvalidRoiDimensions> {};

TEST_P(ROIMapInvalidDimensionsTest, RejectsInvalidDimensions) {
  aom_roi_map_t bad_roi = valid_roi_;
  bad_roi.rows = GetParam().rows;
  bad_roi.cols = GetParam().cols;
  EXPECT_EQ(aom_codec_control(&enc_, AOME_SET_ROI_MAP, &bad_roi),
            AOM_CODEC_INVALID_PARAM);
}

INSTANTIATE_TEST_SUITE_P(
    All, ROIMapInvalidDimensionsTest,
    ::testing::ValuesIn(kInvalidRoiDimensions),
    [](const ::testing::TestParamInfo<InvalidRoiDimensions> &param_info) {
      return std::string(param_info.param.name);
    });

enum class SegmentIdPosition { kFirst, kLast };

class ROIMapInvalidSegmentIdTest
    : public ROIMapValidationTest,
      public ::testing::WithParamInterface<SegmentIdPosition> {};

TEST_P(ROIMapInvalidSegmentIdTest, RejectsOutOfRangeSegmentId) {
  std::vector<uint8_t> bad_map = valid_map_;
  if (GetParam() == SegmentIdPosition::kFirst) {
    bad_map.front() = AOM_MAX_SEGMENTS;
  } else {
    bad_map.back() = AOM_MAX_SEGMENTS;
  }
  aom_roi_map_t bad_roi = valid_roi_;
  bad_roi.roi_map = bad_map.data();
  EXPECT_EQ(aom_codec_control(&enc_, AOME_SET_ROI_MAP, &bad_roi),
            AOM_CODEC_INVALID_PARAM);
}

INSTANTIATE_TEST_SUITE_P(
    All, ROIMapInvalidSegmentIdTest,
    ::testing::Values(SegmentIdPosition::kFirst, SegmentIdPosition::kLast),
    [](const ::testing::TestParamInfo<SegmentIdPosition> &param_info) {
      switch (param_info.param) {
        case SegmentIdPosition::kFirst: return "First";
        case SegmentIdPosition::kLast: return "Last";
      }
      return "Unknown";
    });

}  // namespace
