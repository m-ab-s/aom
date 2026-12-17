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
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"

#include "aom/aomcx.h"
#include "aom/aom_encoder.h"
#include "aom/aom_image.h"
#if CONFIG_AV1_DECODER
#include "aom/aom_decoder.h"
#include "aom/aomdx.h"
#endif
#include "aom_mem/aom_mem.h"

#include "test/acm_random.h"
#include "test/codec_factory.h"
#include "test/encode_test_driver.h"
#include "test/md5_helper.h"
#include "test/util.h"
#include "test/video_source.h"

namespace {

#if CONFIG_REALTIME_ONLY
const unsigned int kUsage = AOM_USAGE_REALTIME;
#else
const unsigned int kUsage = AOM_USAGE_GOOD_QUALITY;
#endif

static void *Memset16(void *dest, int val, size_t length) {
  uint16_t *dest16 = (uint16_t *)dest;
  for (size_t i = 0; i < length; ++i) *dest16++ = val;
  return dest;
}

static void FillImage(aom_image_t *img, uint8_t val) {
  for (int p = 0; p < 3; ++p) {
    uint8_t *buf = img->planes[p];
    const int h = p == 0 ? (int)img->h : (int)((img->h + 1) / 2);
    const int w = p == 0 ? (int)img->w : (int)((img->w + 1) / 2);
    for (int r = 0; r < h; ++r) {
      memset(buf, val, w);
      buf += img->stride[p];
    }
  }
}

static void FillImageRandom(aom_image_t *img) {
  ::libaom_test::ACMRandom rnd;
  rnd.Reset(::libaom_test::ACMRandom::DeterministicSeed());
  for (int p = 0; p < 3; ++p) {
    uint8_t *buf = img->planes[p];
    const int h = p == 0 ? (int)img->h : (int)((img->h + 1) / 2);
    const int w = p == 0 ? (int)img->w : (int)((img->w + 1) / 2);
    for (int r = 0; r < h; ++r) {
      for (int c = 0; c < w; ++c) {
        buf[c] = rnd.Rand8();
      }
      buf += img->stride[p];
    }
  }
}

static void SetSvc(aom_codec_ctx_t *codec, int num_sl, const int *num,
                   const int *den, const int *bitrates) {
  aom_svc_params_t sp = {};
  sp.number_spatial_layers = num_sl;
  sp.number_temporal_layers = 1;
  sp.framerate_factor[0] = 1;
  for (int i = 0; i < num_sl; ++i) {
    sp.scaling_factor_num[i] = num[i];
    sp.scaling_factor_den[i] = den[i];
    sp.max_quantizers[i] = 56;
    sp.min_quantizers[i] = 2;
    sp.layer_target_bitrate[i] = bitrates[i];
  }
  ASSERT_EQ(aom_codec_control(codec, AV1E_SET_SVC_PARAMS, &sp), AOM_CODEC_OK);
}

static void EncodeOne(aom_codec_ctx_t *codec, aom_image_t *img,
                      aom_codec_pts_t pts, aom_enc_frame_flags_t flags = 0) {
  ASSERT_EQ(aom_codec_encode(codec, img, pts, 1, flags), AOM_CODEC_OK);
  aom_codec_iter_t iter = NULL;
  while (aom_codec_get_cx_data(codec, &iter) != NULL) {
  }
}

TEST(EncodeAPI, InvalidParams) {
  uint8_t buf[1] = { 0 };
  aom_image_t img;
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  EXPECT_EQ(&img, aom_img_wrap(&img, AOM_IMG_FMT_I420, 1, 1, 1, buf));

  EXPECT_EQ(AOM_CODEC_INVALID_PARAM,
            aom_codec_enc_init(nullptr, nullptr, nullptr, 0));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM,
            aom_codec_enc_init(&enc, nullptr, nullptr, 0));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM,
            aom_codec_encode(nullptr, nullptr, 0, 0, 0));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_encode(nullptr, &img, 0, 0, 0));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_destroy(nullptr));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM,
            aom_codec_enc_config_default(nullptr, nullptr, 0));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM,
            aom_codec_enc_config_default(nullptr, &cfg, 0));
  EXPECT_NE(aom_codec_error(nullptr), nullptr);

  aom_codec_iface_t *iface = aom_codec_av1_cx();
  SCOPED_TRACE(aom_codec_iface_name(iface));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM,
            aom_codec_enc_init(nullptr, iface, nullptr, 0));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM,
            aom_codec_enc_init(&enc, iface, nullptr, 0));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM,
            aom_codec_enc_config_default(iface, &cfg, 3));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, kUsage));
  cfg.g_w = 1 << 16;
  cfg.g_h = (1 << 14) + 1;
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, kUsage));
  cfg.g_w = (1 << 14) + 1;
  cfg.g_h = 1 << 16;
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, kUsage));
  cfg.g_forced_max_frame_width = 1 << 16;
  cfg.g_forced_max_frame_height = (1 << 14) + 1;
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, kUsage));
  cfg.g_forced_max_frame_width = (1 << 14) + 1;
  cfg.g_forced_max_frame_height = 1 << 16;
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, kUsage));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(nullptr, aom_codec_get_global_headers(nullptr));

  aom_fixed_buf_t *glob_headers = aom_codec_get_global_headers(&enc);
  EXPECT_NE(glob_headers->buf, nullptr);
  if (glob_headers) {
    free(glob_headers->buf);
    free(glob_headers);
  }
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, nullptr, 0, 0, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_destroy(&enc));
}

TEST(EncodeAPI, InvalidSvcParams) {
  uint8_t buf[6] = { 0 };
  aom_image_t img;
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  EXPECT_EQ(&img, aom_img_wrap(&img, AOM_IMG_FMT_I420, 1, 1, 1, buf));

  aom_codec_iface_t *iface = aom_codec_av1_cx();
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME));
  cfg.g_w = 1;
  cfg.g_h = 1;
  EXPECT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_encode(&enc, &img, 0, 1, 0), AOM_CODEC_OK);

  EXPECT_EQ(aom_codec_control(&enc, AOME_SET_NUMBER_SPATIAL_LAYERS, -1),
            AOM_CODEC_INVALID_PARAM);
  EXPECT_EQ(aom_codec_control(&enc, AOME_SET_NUMBER_SPATIAL_LAYERS,
                              AOM_MAX_SS_LAYERS + 1),
            AOM_CODEC_INVALID_PARAM);

  aom_svc_params_t svc_params = {};
  svc_params.framerate_factor[0] = 2;
  svc_params.framerate_factor[1] = 1;
  svc_params.layer_target_bitrate[0] = 60 * cfg.rc_target_bitrate / 100;
  svc_params.layer_target_bitrate[1] = cfg.rc_target_bitrate;
  // Check scale factors.
  for (int i = 0; i < AOM_MAX_SS_LAYERS; i++) {
    svc_params.scaling_factor_num[i] = 1;
    svc_params.scaling_factor_den[i] = 1;
  }
  svc_params.number_spatial_layers = 2;
  svc_params.number_temporal_layers = 1;
  // Set invalid factors.
  svc_params.scaling_factor_num[0] = 2;
  svc_params.scaling_factor_den[0] = 1;
  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_INVALID_PARAM);
  // Set valid factors.
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 2;
  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 1;
  for (const bool use_flexible_mode : { false, true }) {
    if (use_flexible_mode) {
      aom_svc_ref_frame_config_t ref_frame_config = {};
      ref_frame_config.refresh[0] = 1;
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG,
                                  &ref_frame_config),
                AOM_CODEC_OK);
    }

    const int max_valid_num_spatial = use_flexible_mode ? AOM_MAX_SS_LAYERS : 3;
    const int max_valid_num_temporal =
        use_flexible_mode ? AOM_MAX_TS_LAYERS : 3;
    for (int num_spatial = AOM_MAX_SS_LAYERS;
         num_spatial <= AOM_MAX_SS_LAYERS + 1; ++num_spatial) {
      for (int num_temporal = AOM_MAX_TS_LAYERS;
           num_temporal <= AOM_MAX_TS_LAYERS + 1; ++num_temporal) {
        svc_params.number_spatial_layers = num_spatial;
        svc_params.number_temporal_layers = num_temporal;
        if (num_spatial > 0 && num_spatial <= AOM_MAX_SS_LAYERS &&
            num_temporal > 0 && num_temporal <= AOM_MAX_TS_LAYERS) {
          EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
                    AOM_CODEC_OK)
              << "num_spatial: " << num_spatial
              << " num_temporal: " << num_temporal
              << " use_flexible_mode: " << use_flexible_mode;
        } else {
          EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
                    AOM_CODEC_INVALID_PARAM)
              << "num_spatial: " << num_spatial
              << " num_temporal: " << num_temporal
              << " use_flexible_mode: " << use_flexible_mode;
        }
        if (use_flexible_mode || (num_spatial <= max_valid_num_spatial &&
                                  num_temporal <= max_valid_num_temporal)) {
          EXPECT_EQ(aom_codec_encode(&enc, &img, 0, 1, 0), AOM_CODEC_OK);
        } else {
          EXPECT_EQ(aom_codec_encode(&enc, &img, 0, 1, 0),
                    AOM_CODEC_INVALID_PARAM);
        }
      }
    }
  }

  EXPECT_EQ(aom_codec_encode(&enc, &img, 0, 1, 0), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Bug: 538651949.
TEST(EncodeAPI, SvcFixBypass) {
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_svc_layer_id_t layer_id = { 3, 0 };
  aom_svc_params_t svc_params = {};

  EXPECT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);
  cfg.g_w = 320;
  cfg.g_h = 240;
  cfg.g_threads = 1;
  cfg.g_lag_in_frames = 0;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  // Set number of spatial layers to 4 via control SET_NUMBER_SPATIAL_LAYERS.
  EXPECT_EQ(aom_codec_control(&enc, AOME_SET_NUMBER_SPATIAL_LAYERS, 4),
            AOM_CODEC_OK);

  // Set the active spatial layer id to 3. This is expected to fail since
  // cpi->svc.number_spatial_layers is still 1 (default).
  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_INVALID_PARAM);

  // Set SVC params to 2x2 layer config, via AV1E_SET_SVC_PARAMS. This sets
  // all svc layer parameters, allocates for the layer context, and sets use_svc
  // = 1.
  svc_params.number_spatial_layers = 2;
  svc_params.number_temporal_layers = 2;
  for (int i = 0; i < AOM_MAX_LAYERS; i++) {
    svc_params.max_quantizers[i] = 52;
    svc_params.min_quantizers[i] = 10;
    svc_params.layer_target_bitrate[i] = 100;
  }
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 2;
  svc_params.scaling_factor_num[1] = 1;
  svc_params.scaling_factor_den[1] = 1;
  svc_params.framerate_factor[0] = 2;
  svc_params.framerate_factor[1] = 1;

  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);

  // Now try setting number of spatial layers to 3 using the control
  // SET_NUMBER_SPATIAL_LAYERS. This is expected to fail because SVC was
  // configured via AV1E_SET_SVC_PARAMS, so use_svc = 1.
  EXPECT_EQ(aom_codec_control(&enc, AOME_SET_NUMBER_SPATIAL_LAYERS, 3),
            AOM_CODEC_INVALID_PARAM);

  EXPECT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, InvalidControlId) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, kUsage));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(AOM_CODEC_ERROR, aom_codec_control(&enc, -1, 0));
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_control(&enc, 0, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_destroy(&enc));
}

TEST(EncodeAPI, InvalidUVStrides) {
  static constexpr std::array<aom_img_fmt_t, 9> kAv1ImageFormats = {
    AOM_IMG_FMT_YV12,   AOM_IMG_FMT_I420,   AOM_IMG_FMT_I422,
    AOM_IMG_FMT_I444,   AOM_IMG_FMT_NV12,   AOM_IMG_FMT_I42016,
    AOM_IMG_FMT_YV1216, AOM_IMG_FMT_I42216, AOM_IMG_FMT_I44416
  };
  struct UVStride {
    int u_stride;
    int v_stride;
  };
  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  static constexpr std::array<UVStride, 4> kUVStrides = {
    UVStride{ kWidth, kWidth - 1 }, UVStride{ kWidth, kWidth + 1 },
    UVStride{ kWidth - 1, kWidth }, UVStride{ kWidth + 1, kWidth }
  };
  aom_image_t img;
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;
  // Allocate a buffer large enough for a non-subsampled, high bitdepth image.
  auto buf = std::make_unique<uint8_t[]>(kWidth * kHeight * 3 * 2);

  ASSERT_EQ(aom_codec_enc_config_default(aom_codec_av1_cx(), &cfg,
                                         /*usage=*/AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  for (const auto img_fmt : kAv1ImageFormats) {
    const bool high_bit_depth =
        (img_fmt & AOM_IMG_FMT_HIGHBITDEPTH) == AOM_IMG_FMT_HIGHBITDEPTH;
    if (high_bit_depth && !(aom_codec_get_caps(aom_codec_av1_cx()) &
                            AOM_CODEC_CAP_HIGHBITDEPTH)) {
      break;
    }
    ASSERT_EQ(aom_img_wrap(&img, img_fmt, kWidth, kHeight, /*stride_align=*/1,
                           buf.get()),
              &img)
        << "Unable to wrap aom_image for format: " << img_fmt;
    const bool is_444 = (img.x_chroma_shift == 0 && img.y_chroma_shift == 0);
    const bool is_422 = (img.x_chroma_shift == 1 && img.y_chroma_shift == 0);
    // 4:4:4 is allowed in profile 1, 4:2:2 in profile 2.
    cfg.g_profile = is_444 + 2 * is_422;
    cfg.g_w = kWidth;
    cfg.g_h = kHeight;
    cfg.g_bit_depth = high_bit_depth ? AOM_BITS_10 : AOM_BITS_8;
    // Monochrome is not allowed in profile 1.
    const unsigned int max_monochrome = (cfg.g_profile == 1) ? 0u : 1u;
    for (cfg.monochrome = 0; cfg.monochrome <= max_monochrome;
         ++cfg.monochrome) {
      ASSERT_EQ(
          aom_codec_enc_init(&enc, aom_codec_av1_cx(), &cfg,
                             high_bit_depth ? AOM_CODEC_USE_HIGHBITDEPTH : 0),
          AOM_CODEC_OK)
          << " high_bit_depth: " << high_bit_depth;

      for (const auto uv_stride : kUVStrides) {
        const UVStride orig = { img.stride[AOM_PLANE_U],
                                img.stride[AOM_PLANE_V] };
        img.stride[AOM_PLANE_U] = uv_stride.u_stride;
        img.stride[AOM_PLANE_V] =
            (img_fmt == AOM_IMG_FMT_NV12) ? 0 : uv_stride.v_stride;
        img.monochrome = cfg.monochrome;
        // Monochrome should ignore the U and V planes and NV12 only sets one
        // stride value, they should always succeed.
        const aom_codec_err_t expected_err =
            (cfg.monochrome || img_fmt == AOM_IMG_FMT_NV12)
                ? AOM_CODEC_OK
                : AOM_CODEC_INVALID_PARAM;
        EXPECT_EQ(aom_codec_encode(&enc, &img, /*pts=*/0, /*duration=*/1,
                                   /*flags=*/0),
                  expected_err)
            << "Error: " << aom_codec_error_detail(&enc)
            << ", format: " << img_fmt << ", U stride: " << uv_stride.u_stride
            << ", V stride: " << uv_stride.v_stride;

        // Ensure the encoder can recover when given valid strides.
        img.stride[AOM_PLANE_U] = orig.u_stride;
        img.stride[AOM_PLANE_V] = orig.v_stride;
        EXPECT_EQ(aom_codec_encode(&enc, &img, /*pts=*/0, /*duration=*/1,
                                   /*flags=*/0),
                  AOM_CODEC_OK)
            << "Error: " << aom_codec_error_detail(&enc)
            << ", format: " << img_fmt << ", U stride: " << orig.u_stride
            << ", V stride: " << orig.v_stride;
      }

      EXPECT_EQ(
          aom_codec_encode(&enc, /*img=*/nullptr, /*pts=*/0, /*duration=*/0,
                           /*flags=*/0),
          AOM_CODEC_OK);
      EXPECT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
    }
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
TEST(EncodeAPI, InvalidInputRange) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(aom_codec_av1_cx(), &cfg,
                                         /*usage=*/AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> image(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, cfg.g_w, cfg.g_h, 0),
      &aom_img_free);
  aom_image_t *img = image.get();
  ASSERT_NE(img, nullptr);

  for (const auto bitdepth : { AOM_BITS_8, AOM_BITS_10, AOM_BITS_12 }) {
    cfg.g_profile = (bitdepth == AOM_BITS_12) ? 2 : 0;
    cfg.g_bit_depth = bitdepth;

    // A value that's slightly over the max is used to ensure when the range is
    // not checked an encode won't produce any integer overflows. Values
    // outside of the valid range are not supported, so overflows will be
    // ignored in that case.
    const int val = 1 << bitdepth;
    for (const int plane : { AOM_PLANE_Y, AOM_PLANE_U, AOM_PLANE_V }) {
      const int width = aom_img_plane_width(img, plane);
      const int height = aom_img_plane_height(img, plane);
      uint8_t *p = img->planes[plane];
      for (int y = 0; y < height; ++y) {
        aom_memset16(p, val, width);
        p += img->stride[plane];
      }
    }

    for (cfg.monochrome = 0; cfg.monochrome <= 1; ++cfg.monochrome) {
      aom_codec_ctx_t enc;
      ASSERT_EQ(aom_codec_enc_init(&enc, aom_codec_av1_cx(), &cfg,
                                   AOM_CODEC_USE_HIGHBITDEPTH),
                AOM_CODEC_OK);

      for (int check_input_range = 0; check_input_range <= 1;
           ++check_input_range) {
        uint8_t *u = img->planes[AOM_PLANE_U];
        uint8_t *v = img->planes[AOM_PLANE_V];
        // Applications may not set img->monochrome. Leave it set to 0, but
        // clear the planes to ensure the encoder properly ignores their
        // values.
        if (cfg.monochrome) {
          img->planes[AOM_PLANE_U] = img->planes[AOM_PLANE_V] = nullptr;
        }

        EXPECT_EQ(aom_codec_control(&enc, AOME_SET_VALIDATE_HBD_INPUT,
                                    check_input_range),
                  AOM_CODEC_OK);

        EXPECT_EQ(aom_codec_encode(&enc, img, /*pts=*/0, /*duration=*/1,
                                   /*flags=*/0),
                  check_input_range ? AOM_CODEC_INVALID_PARAM : AOM_CODEC_OK)
            << "Error: " << aom_codec_error_detail(&enc)
            << ", bitdepth: " << bitdepth << ", monochrome: " << img->monochrome
            << ", check_input_range: " << check_input_range;

        img->planes[AOM_PLANE_U] = u;
        img->planes[AOM_PLANE_V] = v;
      }

      EXPECT_EQ(
          aom_codec_encode(&enc, /*img=*/nullptr, /*pts=*/0, /*duration=*/0,
                           /*flags=*/0),
          AOM_CODEC_OK);
      EXPECT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
    }
  }
}

// A high bitdepth image with a negative stride (for example after
// aom_img_flip()) must pass the input range check row by row.
TEST(EncodeAPI, ValidateHbdInputFlippedImage) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 48;
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(aom_codec_av1_cx(), &cfg,
                                         AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_bit_depth = AOM_BITS_10;
  cfg.g_input_bit_depth = 10;

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> image(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, kWidth, kHeight, 0),
      &aom_img_free);
  aom_image_t *img = image.get();
  ASSERT_NE(img, nullptr);
  for (const int plane : { AOM_PLANE_Y, AOM_PLANE_U, AOM_PLANE_V }) {
    uint8_t *p = img->planes[plane];
    for (int y = 0; y < aom_img_plane_height(img, plane); ++y) {
      aom_memset16(p, 512, aom_img_plane_width(img, plane));
      p += img->stride[plane];
    }
  }
  img->bit_depth = 10;
  aom_img_flip(img);
  ASSERT_LT(img->stride[AOM_PLANE_Y], 0);

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, aom_codec_av1_cx(), &cfg,
                               AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_encode(&enc, img, /*pts=*/0, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_OK)
      << aom_codec_error_detail(&enc);

  // An out of range value in the last row of the flipped image is found.
  uint16_t *last_row = reinterpret_cast<uint16_t *>(
      img->planes[AOM_PLANE_Y] +
      static_cast<ptrdiff_t>(kHeight - 1) * img->stride[AOM_PLANE_Y]);
  last_row[kWidth - 1] = 1 << 10;
  EXPECT_EQ(aom_codec_encode(&enc, img, /*pts=*/1, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_INVALID_PARAM);
  EXPECT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

void EncodeSetSFrameOnFirstFrame(aom_img_fmt fmt, aom_codec_flags_t flag) {
  constexpr int kWidth = 2;
  constexpr int kHeight = 128;
  unsigned char kBuffer[kWidth * kHeight * 3] = { 0 };
  aom_image_t img;
  ASSERT_EQ(aom_img_wrap(&img, fmt, kWidth, kHeight, 1, kBuffer), &img);

  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, flag), AOM_CODEC_OK);
  // One of these aom_codec_encode() calls should fail.
  if (aom_codec_encode(&enc, &img, 0, 1, AOM_EFLAG_SET_S_FRAME) ==
      AOM_CODEC_OK) {
    EXPECT_NE(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
  }
  EXPECT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, SetSFrameOnFirstFrame) {
  EncodeSetSFrameOnFirstFrame(AOM_IMG_FMT_I420, 0);
}

#if CONFIG_AV1_HIGHBITDEPTH
TEST(EncodeAPI, SetSFrameOnFirstFrameHighbd) {
  EncodeSetSFrameOnFirstFrame(AOM_IMG_FMT_I42016, AOM_CODEC_USE_HIGHBITDEPTH);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

// A frame that fails to encode must not block the frames after it. An S-frame
// as the first frame fails since there are no reference frames yet. A forced
// key frame after it, and the frames after that, must encode. The encoder only
// drops a failed frame in one pass mode without lag, so lag is 0 here.
void EncodeAfterFailedFrame(unsigned int usage) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  ASSERT_NE(img, nullptr);
  memset(img->img_data, 128, img->sz);

  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, usage), AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED,
                              usage == AOM_USAGE_REALTIME ? 9 : 6),
            AOM_CODEC_OK);

  EXPECT_NE(aom_codec_encode(&enc, img, 0, 1, AOM_EFLAG_SET_S_FRAME),
            AOM_CODEC_OK);
  for (int i = 1; i < 4; ++i) {
    const aom_enc_frame_flags_t flags = i == 1 ? AOM_EFLAG_FORCE_KF : 0;
    ASSERT_EQ(aom_codec_encode(&enc, img, i, 1, flags), AOM_CODEC_OK)
        << "frame " << i << ": " << aom_codec_error_detail(&enc);
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter);
    ASSERT_NE(pkt, nullptr);
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
    if (i == 1) {
      EXPECT_NE(pkt->data.frame.flags & AOM_FRAME_IS_KEY, 0u);
    }
  }

  ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, EncodeAfterFailedFrameRealtime) {
  EncodeAfterFailedFrame(AOM_USAGE_REALTIME);
}

#if !CONFIG_REALTIME_ONLY
TEST(EncodeAPI, EncodeAfterFailedFrameGoodQuality) {
  EncodeAfterFailedFrame(AOM_USAGE_GOOD_QUALITY);
}
#endif  // !CONFIG_REALTIME_ONLY

TEST(EncodeAPI, MonochromeInProfiles) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, kUsage));
  cfg.g_w = 128;
  cfg.g_h = 128;
  cfg.monochrome = 1;
  aom_codec_ctx_t enc;

  // Test Profile 0
  cfg.g_profile = 0;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_destroy(&enc));

  // Test Profile 1
  cfg.g_profile = 1;
  ASSERT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_enc_init(&enc, iface, &cfg, 0));

  // Test Profile 3
  cfg.g_profile = 2;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_destroy(&enc));
}

TEST(EncodeAPI, LowBDEncoderLowBDImage) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 0);
  ASSERT_NE(image, nullptr);

  // Set the image to two colors so that av1_set_screen_content_options() will
  // call av1_get_perpixel_variance().
  int luma_value = 0;
  for (unsigned int i = 0; i < image->d_h; ++i) {
    memset(image->planes[0] + i * image->stride[0], luma_value, image->d_w);
    luma_value = 255 - luma_value;
  }
  unsigned int uv_h = (image->d_h + 1) / 2;
  unsigned int uv_w = (image->d_w + 1) / 2;
  for (unsigned int i = 0; i < uv_h; ++i) {
    memset(image->planes[1] + i * image->stride[1], 128, uv_w);
    memset(image->planes[2] + i * image->stride[2], 128, uv_w);
  }

  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_OK);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, HighBDEncoderHighBDImage) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);

  aom_codec_ctx_t enc;
  aom_codec_err_t init_status =
      aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH);
#if !CONFIG_AV1_HIGHBITDEPTH
  ASSERT_EQ(init_status, AOM_CODEC_INCAPABLE);
#else
  ASSERT_EQ(init_status, AOM_CODEC_OK);

  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, cfg.g_w, cfg.g_h, 0);
  ASSERT_NE(image, nullptr);

  // Set the image to two colors so that av1_set_screen_content_options() will
  // call av1_get_perpixel_variance().
  int luma_value = 0;
  for (unsigned int i = 0; i < image->d_h; ++i) {
    Memset16(image->planes[0] + i * image->stride[0], luma_value, image->d_w);
    luma_value = 255 - luma_value;
  }
  unsigned int uv_h = (image->d_h + 1) / 2;
  unsigned int uv_w = (image->d_w + 1) / 2;
  for (unsigned int i = 0; i < uv_h; ++i) {
    Memset16(image->planes[1] + i * image->stride[1], 128, uv_w);
    Memset16(image->planes[2] + i * image->stride[2], 128, uv_w);
  }

  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_OK);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
#endif
}

TEST(EncodeAPI, HighBDEncoderLowBDImage) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);

  aom_codec_ctx_t enc;
  aom_codec_err_t init_status =
      aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH);
#if !CONFIG_AV1_HIGHBITDEPTH
  ASSERT_EQ(init_status, AOM_CODEC_INCAPABLE);
#else
  ASSERT_EQ(init_status, AOM_CODEC_OK);

  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 0);
  ASSERT_NE(image, nullptr);

  // Set the image to two colors so that av1_set_screen_content_options() will
  // call av1_get_perpixel_variance().
  int luma_value = 0;
  for (unsigned int i = 0; i < image->d_h; ++i) {
    memset(image->planes[0] + i * image->stride[0], luma_value, image->d_w);
    luma_value = 255 - luma_value;
  }
  unsigned int uv_h = (image->d_h + 1) / 2;
  unsigned int uv_w = (image->d_w + 1) / 2;
  for (unsigned int i = 0; i < uv_h; ++i) {
    memset(image->planes[1] + i * image->stride[1], 128, uv_w);
    memset(image->planes[2] + i * image->stride[2], 128, uv_w);
  }

  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_INVALID_PARAM);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
#endif
}

TEST(EncodeAPI, LowBDEncoderHighBDImage) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, cfg.g_w, cfg.g_h, 0);
  ASSERT_NE(image, nullptr);

  // Set the image to two colors so that av1_set_screen_content_options() will
  // call av1_get_perpixel_variance().
  int luma_value = 0;
  for (unsigned int i = 0; i < image->d_h; ++i) {
    Memset16(image->planes[0] + i * image->stride[0], luma_value, image->d_w);
    luma_value = 255 - luma_value;
  }
  unsigned int uv_h = (image->d_h + 1) / 2;
  unsigned int uv_w = (image->d_w + 1) / 2;
  for (unsigned int i = 0; i < uv_h; ++i) {
    Memset16(image->planes[1] + i * image->stride[1], 128, uv_w);
    Memset16(image->planes[2] + i * image->stride[2], 128, uv_w);
  }

  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_INVALID_PARAM);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Encodes three frames with the realtime encoder. The first frame is random
// binary noise of 0 and the maximum value, and each following frame is the
// inverse of the previous one, so the variance of the inter prediction residue
// of large blocks is close to its maximum.
void EncodeInvertedBinaryNoise(aom_bit_depth_t bit_depth, unsigned int size,
                               aom_superblock_size_t sb_size) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = size;
  cfg.g_h = size;
  cfg.g_bit_depth = bit_depth;
  cfg.g_input_bit_depth = bit_depth;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;

  const bool high_bit_depth = bit_depth > AOM_BITS_8;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg,
                               high_bit_depth ? AOM_CODEC_USE_HIGHBITDEPTH : 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SUPERBLOCK_SIZE, sb_size),
            AOM_CODEC_OK);

  aom_image_t *image = aom_img_alloc(
      nullptr, high_bit_depth ? AOM_IMG_FMT_I42016 : AOM_IMG_FMT_I420, size,
      size, 1);
  ASSERT_NE(image, nullptr);
  const int max_value = (1 << bit_depth) - 1;
  const unsigned int uv_size = (size + 1) / 2;
  for (int plane = 1; plane < 3; ++plane) {
    for (unsigned int i = 0; i < uv_size; ++i) {
      uint8_t *row = image->planes[plane] + i * image->stride[plane];
      if (high_bit_depth) {
        Memset16(row, (max_value + 1) / 2, uv_size);
      } else {
        memset(row, (max_value + 1) / 2, uv_size);
      }
    }
  }

  ::libaom_test::ACMRandom rnd;
  rnd.Reset(::libaom_test::ACMRandom::DeterministicSeed());
  for (int frame = 0; frame < 3; ++frame) {
    for (unsigned int i = 0; i < size; ++i) {
      uint8_t *row = image->planes[0] + i * image->stride[0];
      for (unsigned int j = 0; j < size; ++j) {
        if (high_bit_depth) {
          uint16_t *row16 = reinterpret_cast<uint16_t *>(row);
          row16[j] =
              frame == 0 ? (rnd.Rand8() & 1) * max_value : max_value - row16[j];
        } else {
          row[j] =
              frame == 0 ? (rnd.Rand8() & 1) * max_value : max_value - row[j];
        }
      }
    }
    ASSERT_EQ(aom_codec_encode(&enc, image, frame, 1, 0), AOM_CODEC_OK);
  }
  ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// The 64x64 full pixel motion search variance in combined_motion_search() used
// to overflow when multiplied by 40.
TEST(EncodeAPI, NonrdPickModeLargeFullPixelVariance) {
  EncodeInvertedBinaryNoise(AOM_BITS_8, 64, AOM_SUPERBLOCK_SIZE_64X64);
}

#if CONFIG_AV1_HIGHBITDEPTH
// The 128x128 variance in calculate_tx_size() used to overflow when multiplied
// by the transform size multiplier.
TEST(EncodeAPI, NonrdPickModeLargeTxSizeVariance) {
  EncodeInvertedBinaryNoise(AOM_BITS_10, 128, AOM_SUPERBLOCK_SIZE_128X128);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

#if CONFIG_AV1_HIGHBITDEPTH
// Encodes frames of random 8-bit noise with the realtime encoder at 8-bit
// depth, using high bitdepth frame buffers. If |halve_size_at_frame| is
// positive, the frame size is halved from that frame on.
void Encode8BitNoiseHighbdBuffers(unsigned int width, unsigned int height,
                                  int speed, aom_tune_content content,
                                  int frames, int halve_size_at_frame = 0) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = width;
  cfg.g_h = height;
  cfg.g_forced_max_frame_width = width;
  cfg.g_forced_max_frame_height = height;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, content),
            AOM_CODEC_OK);

  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, width, height, 1);
  ASSERT_NE(image, nullptr);
  const unsigned int uv_h = (height + 1) / 2;
  const unsigned int uv_w = (width + 1) / 2;
  for (unsigned int i = 0; i < uv_h; ++i) {
    Memset16(image->planes[1] + i * image->stride[1], 128, uv_w);
    Memset16(image->planes[2] + i * image->stride[2], 128, uv_w);
  }

  ::libaom_test::ACMRandom rnd;
  rnd.Reset(::libaom_test::ACMRandom::DeterministicSeed());
  for (int frame = 0; frame < frames; ++frame) {
    if (halve_size_at_frame > 0 && frame == halve_size_at_frame) {
      cfg.g_w = width / 2;
      cfg.g_h = height / 2;
      ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
      image->d_w = cfg.g_w;
      image->d_h = cfg.g_h;
    }
    for (unsigned int i = 0; i < image->d_h; ++i) {
      uint16_t *row =
          reinterpret_cast<uint16_t *>(image->planes[0] + i * image->stride[0]);
      for (unsigned int j = 0; j < image->d_w; ++j) row[j] = rnd.Rand8();
    }
    ASSERT_EQ(aom_codec_encode(&enc, image, frame, 1, 0), AOM_CODEC_OK);
  }
  ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// The following tests encode 8-bit video in high bitdepth frame buffers. Code
// that chose low bitdepth functions by bit depth instead of by frame buffer
// type used to access the high bitdepth buffers as low bitdepth ones.

// av1_int_pro_motion_estimation(), called by search_new_mv() for GOLDEN_FRAME.
TEST(EncodeAPI, IntProMotionEstimation8BitHighbdBuffers) {
  Encode8BitNoiseHighbdBuffers(64, 64, 9, AOM_CONTENT_DEFAULT, 3);
}

// Prediction reuse in av1_nonrd_pick_inter_mode_sb(), which is enabled for
// screen content.
TEST(EncodeAPI, ReuseInterPred8BitHighbdBuffers) {
  Encode8BitNoiseHighbdBuffers(64, 64, 9, AOM_CONTENT_SCREEN, 2);
}

// The optimized scaler, used to scale the source and the references.
TEST(EncodeAPI, OptimizedScaler8BitHighbdBuffers) {
  Encode8BitNoiseHighbdBuffers(128, 128, 7, AOM_CONTENT_DEFAULT, 3,
                               /*halve_size_at_frame=*/2);
}

// estimate_scroll_motion(), which is used for high motion screen content.
// The estimation code only runs for input at least 720p large.
TEST(EncodeAPI, ScrollMotionEstimation8BitHighbdBuffers) {
  Encode8BitNoiseHighbdBuffers(1280, 720, 11, AOM_CONTENT_SCREEN, 16);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

aom_image_t *CreateGrayImage(aom_img_fmt_t fmt, unsigned int w,
                             unsigned int h) {
  aom_image_t *const image = aom_img_alloc(nullptr, fmt, w, h, 1);
  if (!image) return image;

  for (unsigned int i = 0; i < image->d_h; ++i) {
    memset(image->planes[0] + i * image->stride[0], 128, image->d_w);
  }
  const unsigned int uv_h = (image->d_h + 1) / 2;
  const unsigned int uv_w = (image->d_w + 1) / 2;
  for (unsigned int i = 0; i < uv_h; ++i) {
    memset(image->planes[1] + i * image->stride[1], 128, uv_w);
    memset(image->planes[2] + i * image->stride[2], 128, uv_w);
  }
  return image;
}

TEST(EncodeAPI, Buganizer310548198) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  const unsigned int usage = AOM_USAGE_REALTIME;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, usage), AOM_CODEC_OK);
  cfg.g_w = 1;
  cfg.g_h = 444;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.g_lag_in_frames = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  const int speed = 6;
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);

  const aom_enc_frame_flags_t flags = 0;
  int frame_index = 0;

  // Encode a frame.
  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);
  ASSERT_EQ(aom_codec_encode(&enc, image, frame_index, 1, flags), AOM_CODEC_OK);
  frame_index++;
  const aom_codec_cx_pkt_t *pkt;
  aom_codec_iter_t iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
  }
  aom_img_free(image);

  cfg.g_w = 1;
  cfg.g_h = 254;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK)
      << aom_codec_error_detail(&enc);

  cfg.g_w = 1;
  cfg.g_h = 154;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK)
      << aom_codec_error_detail(&enc);

  // Encode a frame.
  image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_EQ(aom_codec_encode(&enc, image, frame_index, 1, flags), AOM_CODEC_OK);
  frame_index++;
  iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
  }
  aom_img_free(image);

  // Flush the encoder.
  bool got_data;
  do {
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
    got_data = false;
    iter = nullptr;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
      got_data = true;
    }
  } while (got_data);

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if !CONFIG_REALTIME_ONLY
// Test for OSS-Fuzz Issue 559019046. The bug triggers when we increase the
// number of tiles after encoding a non-intra frame and then encode a key frame.
// Based on Yuan Tong's example in
// https://github.com/AOMediaCodec/libavif/pull/1069#discussion_r4090282167:
//   magick -size 128x1024 xc:gray -alpha set -channel A -evaluate set 60%
//       +channel flat.png
//   avifenc -s 6 -j 8 -k 2 flat.png flat.png --tilerowslog2:u 2 flat.png
//       -o flat.avif
TEST(EncodeAPI, Issue559019046) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  const unsigned int usage = AOM_USAGE_GOOD_QUALITY;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, usage), AOM_CODEC_OK);
  cfg.g_threads = 8;
  cfg.g_w = 128;
  cfg.g_h = 1024;
  cfg.g_lag_in_frames = 0;
  cfg.kf_max_dist = 2;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  const int speed = 6;
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);

  const aom_enc_frame_flags_t flags = 0;
  int frame_index = 0;

  // Encode a key frame.
  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);
  ASSERT_EQ(aom_codec_encode(&enc, image, frame_index, 1, flags), AOM_CODEC_OK);
  frame_index++;
  const aom_codec_cx_pkt_t *pkt;
  aom_codec_iter_t iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
    ASSERT_EQ(pkt->data.frame.flags & AOM_FRAME_IS_KEY, AOM_FRAME_IS_KEY);
  }

  // Encode a non-intra frame.
  ASSERT_EQ(aom_codec_encode(&enc, image, frame_index, 1, flags), AOM_CODEC_OK);
  frame_index++;
  iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
    ASSERT_EQ(
        pkt->data.frame.flags & (AOM_FRAME_IS_KEY | AOM_FRAME_IS_INTRAONLY), 0);
  }

  // Increase the number of tiles.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_ROWS, 2), AOM_CODEC_OK);

  // Encode a key frame.
  ASSERT_EQ(aom_codec_encode(&enc, image, frame_index, 1, flags), AOM_CODEC_OK);
  frame_index++;
  iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
    ASSERT_EQ(pkt->data.frame.flags & AOM_FRAME_IS_KEY, AOM_FRAME_IS_KEY);
  }
  aom_img_free(image);

  // Flush the encoder.
  bool got_data;
  do {
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
    got_data = false;
    iter = nullptr;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
      got_data = true;
    }
  } while (got_data);

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // !CONFIG_REALTIME_ONLY

// Emulates the WebCodecs VideoEncoder interface.
class AV1Encoder {
 public:
  explicit AV1Encoder(int speed) : speed_(speed) {}
  ~AV1Encoder();

  void Configure(unsigned int threads, unsigned int width, unsigned int height,
                 aom_rc_mode end_usage, unsigned int usage);
  void Encode(bool key_frame);

  aom_codec_ctx_t *GetCodecCtx() { return &enc_; }

 private:
  // Flushes the encoder. Should be called after all the Encode() calls.
  void Flush();

  const int speed_;
  bool initialized_ = false;
  aom_codec_enc_cfg_t cfg_;
  aom_codec_ctx_t enc_;
  int frame_index_ = 0;
};

AV1Encoder::~AV1Encoder() {
  if (initialized_) {
    Flush();
    EXPECT_EQ(aom_codec_destroy(&enc_), AOM_CODEC_OK);
  }
}

void AV1Encoder::Configure(unsigned int threads, unsigned int width,
                           unsigned int height, aom_rc_mode end_usage,
                           unsigned int usage) {
  if (!initialized_) {
    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg_, usage), AOM_CODEC_OK);
    cfg_.g_threads = threads;
    cfg_.g_w = width;
    cfg_.g_h = height;
    cfg_.g_forced_max_frame_width = cfg_.g_w;
    cfg_.g_forced_max_frame_height = cfg_.g_h;
    cfg_.g_timebase.num = 1;
    cfg_.g_timebase.den = 1000 * 1000;  // microseconds
    cfg_.g_pass = AOM_RC_ONE_PASS;
    cfg_.g_lag_in_frames = 0;
    cfg_.rc_end_usage = end_usage;
    cfg_.rc_min_quantizer = 2;
    cfg_.rc_max_quantizer = 58;
    ASSERT_EQ(aom_codec_enc_init(&enc_, iface, &cfg_, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc_, AOME_SET_CPUUSED, speed_), AOM_CODEC_OK);

    const int log2_threads =
        (cfg_.g_threads == 0) ? 0 : static_cast<int>(std::log2(cfg_.g_threads));
    int tile_columns_log2 = 0;
    int tile_rows_log2 = 0;
    switch (log2_threads) {
      case 4:
        tile_columns_log2 = 2;
        tile_rows_log2 = 2;
        break;
      case 3:
        tile_columns_log2 = 2;
        tile_rows_log2 = 1;
        break;
      case 2:
        tile_columns_log2 = 1;
        tile_rows_log2 = 1;
        break;
      default: tile_columns_log2 = log2_threads;
    }
    ASSERT_EQ(
        aom_codec_control(&enc_, AV1E_SET_TILE_COLUMNS, tile_columns_log2),
        AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc_, AV1E_SET_TILE_ROWS, tile_rows_log2),
              AOM_CODEC_OK);

    initialized_ = true;
    return;
  }

  ASSERT_EQ(usage, cfg_.g_usage);
  cfg_.g_threads = threads;
  cfg_.g_w = width;
  cfg_.g_h = height;
  cfg_.rc_end_usage = end_usage;
  ASSERT_EQ(aom_codec_enc_config_set(&enc_, &cfg_), AOM_CODEC_OK)
      << aom_codec_error_detail(&enc_);
}

void AV1Encoder::Encode(bool key_frame) {
  assert(initialized_);
  // TODO(wtc): Support high bit depths and other YUV formats.
  aom_image_t *const image =
      CreateGrayImage(AOM_IMG_FMT_I420, cfg_.g_w, cfg_.g_h);
  ASSERT_NE(image, nullptr);
  const aom_enc_frame_flags_t flags = key_frame ? AOM_EFLAG_FORCE_KF : 0;
  ASSERT_EQ(aom_codec_encode(&enc_, image, frame_index_, 1, flags),
            AOM_CODEC_OK);
  frame_index_++;
  const aom_codec_cx_pkt_t *pkt;
  aom_codec_iter_t iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc_, &iter)) != nullptr) {
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
    if (key_frame) {
      ASSERT_EQ(pkt->data.frame.flags & AOM_FRAME_IS_KEY, AOM_FRAME_IS_KEY);
    }
  }
  aom_img_free(image);
}

void AV1Encoder::Flush() {
  bool got_data;
  do {
    ASSERT_EQ(aom_codec_encode(&enc_, nullptr, 0, 0, 0), AOM_CODEC_OK);
    got_data = false;
    const aom_codec_cx_pkt_t *pkt;
    aom_codec_iter_t iter = nullptr;
    while ((pkt = aom_codec_get_cx_data(&enc_, &iter)) != nullptr) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
      got_data = true;
    }
  } while (got_data);
}

TEST(EncodeAPI, Buganizer314858909) {
  AV1Encoder encoder(7);

  encoder.Configure(6, 1582, 750, AOM_CBR, AOM_USAGE_REALTIME);

  // Encode a frame.
  encoder.Encode(false);

  encoder.Configure(0, 1582, 23, AOM_CBR, AOM_USAGE_REALTIME);

  // Encode a frame..
  encoder.Encode(false);

  encoder.Configure(16, 1542, 363, AOM_CBR, AOM_USAGE_REALTIME);

  // Encode a frame..
  encoder.Encode(false);
}

// Run this test to reproduce the bug in fuzz test: ASSERT: cpi->rec_sse !=
// UINT64_MAX in av1_rc_bits_per_mb.
TEST(EncodeAPI, Buganizer310766628) {
  AV1Encoder encoder(7);

  encoder.Configure(16, 759, 383, AOM_CBR, AOM_USAGE_REALTIME);

  // Encode a frame.
  encoder.Encode(false);

  encoder.Configure(2, 759, 383, AOM_VBR, AOM_USAGE_REALTIME);

  // Encode a frame. This will trigger the assertion failure.
  encoder.Encode(false);
}

// This test covers a possible use case where the change of frame sizes and
// thread numbers happens before and after the first frame coding.
TEST(EncodeAPI, Buganizer310455204) {
  AV1Encoder encoder(7);

  encoder.Configure(0, 1915, 503, AOM_VBR, AOM_USAGE_REALTIME);

  encoder.Configure(4, 1, 1, AOM_VBR, AOM_USAGE_REALTIME);

  encoder.Configure(6, 559, 503, AOM_CBR, AOM_USAGE_REALTIME);

  // Encode a frame.
  encoder.Encode(false);

  // Increase the number of threads.
  encoder.Configure(16, 1915, 503, AOM_CBR, AOM_USAGE_REALTIME);

  // Encode a frame.
  encoder.Encode(false);
}

// Run this test to reproduce the bug in fuzz test: Float-cast-overflow in
// av1_rc_bits_per_mb.
TEST(EncodeAPI, Buganizer310457427) {
  AV1Encoder encoder(7);

  encoder.Configure(12, 896, 1076, AOM_CBR, AOM_USAGE_REALTIME);

  encoder.Configure(6, 609, 1076, AOM_VBR, AOM_USAGE_REALTIME);

  // Encode a frame.
  encoder.Encode(false);

  // Encode a frame. This will trigger the float-cast-overflow bug which was
  // caused by division by zero.
  encoder.Encode(false);
}

TEST(EncodeAPI, PtsSmallerThanInitialPts) {
  // Initialize libaom encoder.
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 1280;
  cfg.g_h = 720;
  cfg.rc_target_bitrate = 1000;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  // Create input image.
  aom_image_t *const image =
      CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  // Encode frame.
  ASSERT_EQ(aom_codec_encode(&enc, image, 12, 1, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, image, 13, 1, 0), AOM_CODEC_OK);
  // pts (10) is smaller than the initial pts (12).
  ASSERT_EQ(aom_codec_encode(&enc, image, 10, 1, 0), AOM_CODEC_INVALID_PARAM);

  // Free resources.
  aom_img_free(image);
  aom_codec_destroy(&enc);
}

TEST(EncodeAPI, PtsOrDurationTooBig) {
  // Initialize libaom encoder.
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 1280;
  cfg.g_h = 720;
  cfg.rc_target_bitrate = 1000;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  // Create input image.
  aom_image_t *const image =
      CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  // Encode frame.
  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_OK);
  // pts, when converted to ticks, is too big.
  ASSERT_EQ(aom_codec_encode(&enc, image, INT64_MAX / 1000000 + 1, 1, 0),
            AOM_CODEC_INVALID_PARAM);
#if ULONG_MAX > INT64_MAX
  // duration is too big.
  ASSERT_EQ(aom_codec_encode(&enc, image, 0, (1ul << 63), 0),
            AOM_CODEC_INVALID_PARAM);
  // pts + duration is too big.
  ASSERT_EQ(aom_codec_encode(&enc, image, 1, INT64_MAX, 0),
            AOM_CODEC_INVALID_PARAM);
#endif
  // pts + duration, when converted to ticks, is too big.
#if ULONG_MAX > INT64_MAX
  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 0x1c0a0a1a3232, 0),
            AOM_CODEC_INVALID_PARAM);
#endif
  ASSERT_EQ(aom_codec_encode(&enc, image, INT64_MAX / 1000000, 1, 0),
            AOM_CODEC_INVALID_PARAM);

  // Free resources.
  aom_img_free(image);
  aom_codec_destroy(&enc);
}

// Reproduces https://crbug.com/339877165.
TEST(EncodeAPI, Buganizer339877165) {
  // Initialize libaom encoder.
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 2560;
  cfg.g_h = 1600;
  cfg.rc_target_bitrate = 231;
  cfg.rc_end_usage = AOM_CBR;
  cfg.g_threads = 8;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  // From libaom_av1_encoder.cc in WebRTC.
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 11), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_CDEF, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_TPL_MODEL, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_DELTAQ_MODE, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_MAX_INTRA_BITRATE_PCT, 300),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_COEFF_COST_UPD_FREQ, 3),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MODE_COST_UPD_FREQ, 3),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MV_COST_UPD_FREQ, 3),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_PALETTE, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_ROWS, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, 2), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_OBMC, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_NOISE_SENSITIVITY, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_WARPED_MOTION, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_GLOBAL_MOTION, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_REF_FRAME_MVS, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SUPERBLOCK_SIZE,
                              AOM_SUPERBLOCK_SIZE_DYNAMIC),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_CFL_INTRA, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_SMOOTH_INTRA, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ANGLE_DELTA, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_FILTER_INTRA, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_INTRA_DEFAULT_TX_ONLY, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_DISABLE_TRELLIS_QUANT, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_DIST_WTD_COMP, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_DIFF_WTD_COMP, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_DUAL_FILTER, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTERINTRA_COMP, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTERINTRA_WEDGE, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTRA_EDGE_FILTER, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTRABC, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_MASKED_COMP, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_PAETH_INTRA, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_QM, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_RECT_PARTITIONS, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_RESTORATION, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_SMOOTH_INTERINTRA, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_TX64, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MAX_REFERENCE_FRAMES, 3),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);

  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 2;
  svc_params.number_temporal_layers = 1;
  svc_params.max_quantizers[0] = svc_params.max_quantizers[1] = 56;
  svc_params.min_quantizers[0] = svc_params.min_quantizers[1] = 10;
  svc_params.scaling_factor_num[0] = svc_params.scaling_factor_num[1] = 1;
  svc_params.scaling_factor_den[0] = 2;
  svc_params.scaling_factor_den[1] = 1;
  svc_params.layer_target_bitrate[0] = cfg.rc_target_bitrate;
  svc_params.framerate_factor[0] = 1;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);

  aom_svc_layer_id_t layer_id = {};
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);

  aom_svc_ref_frame_config_t ref_frame_config = {};
  ref_frame_config.refresh[0] = 1;
  ASSERT_EQ(
      aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_frame_config),
      AOM_CODEC_OK);

  // Create input image.
  aom_image_t *const image =
      CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  // Encode layer 0.
  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_OK);

  layer_id.spatial_layer_id = 1;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);

  ref_frame_config.refresh[0] = 0;
  ASSERT_EQ(
      aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_frame_config),
      AOM_CODEC_OK);

  // Encode layer 1.
  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_OK);

  // Free resources.
  aom_img_free(image);
  aom_codec_destroy(&enc);
}

// A key frame restarts the encoded frame count. The high motion screen flag
// must then wait for a run of high motion frames after the key frame.
TEST(EncodeAPI, HighMotionScreenFlagAfterKeyFrame) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 1280;
  cfg.g_h = 720;
  cfg.g_lag_in_frames = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 11), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);

  aom_image_t *const image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(image, nullptr);
  ::libaom_test::ACMRandom rnd(::libaom_test::ACMRandom::DeterministicSeed());
  constexpr int kKeyFrame = 5;
  for (int i = 0; i <= kKeyFrame + 1; ++i) {
    // Frame 2 repeats frame 1, so it has a low source sad.
    if (i != 2) {
      for (int p = 0; p < 3; ++p) {
        const int w = p ? (cfg.g_w + 1) / 2 : cfg.g_w;
        const int h = p ? (cfg.g_h + 1) / 2 : cfg.g_h;
        for (int r = 0; r < h; ++r) {
          uint8_t *const row = image->planes[p] + r * image->stride[p];
          for (int c = 0; c < w; ++c) row[c] = rnd.Rand8();
        }
      }
    }
    ASSERT_EQ(aom_codec_encode(&enc, image, i, 1,
                               i == kKeyFrame ? AOM_EFLAG_FORCE_KF : 0),
              AOM_CODEC_OK);
    int high_motion = -1;
    ASSERT_EQ(aom_codec_control(&enc, AV1E_GET_HIGH_MOTION_CONTENT_SCREEN_RTC,
                                &high_motion),
              AOM_CODEC_OK);
    if (i >= kKeyFrame) {
      EXPECT_EQ(high_motion, 0) << "frame " << i;
    }
  }

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, AomediaIssue3509VbrMinSection2Percent) {
  // Initialize libaom encoder.
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 1920;
  cfg.g_h = 1080;
  cfg.rc_target_bitrate = 1000000;
  // Set this to more than 1 percent to cause a signed integer overflow in the
  // multiplication rc->avg_frame_bandwidth * oxcf->rc_cfg.vbrmin_section in
  // av1_rc_update_framerate() if the multiplication is done in the `int` type.
  cfg.rc_2pass_vbr_minsection_pct = 2;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  // Create input image.
  aom_image_t *const image =
      CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  // Encode frame.
  // `duration` can go as high as 300, but the UBSan error is gone if
  // `duration` is 301 or higher.
  ASSERT_EQ(aom_codec_encode(&enc, image, 0, /*duration=*/300, 0),
            AOM_CODEC_OK);

  // Free resources.
  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, AomediaIssue3509VbrMinSection101Percent) {
  // Initialize libaom encoder.
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 1920;
  cfg.g_h = 1080;
  cfg.rc_target_bitrate = 1000000;
  // Set this to more than 100 percent to cause an error when vbr_min_bits is
  // cast to `int` in av1_rc_update_framerate() if vbr_min_bits is not clamped
  // to INT_MAX.
  cfg.rc_2pass_vbr_minsection_pct = 101;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  // Create input image.
  aom_image_t *const image =
      CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  // Encode frame.
  // `duration` can go as high as 300, but the UBSan error is gone if
  // `duration` is 301 or higher.
  ASSERT_EQ(aom_codec_encode(&enc, image, 0, /*duration=*/300, 0),
            AOM_CODEC_OK);

  // Free resources.
  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if !CONFIG_REALTIME_ONLY
// Encodes a few frames at the maximum target bitrate and one frame per second.
// The average per-frame bit budget is 2000000000 bits, which is greater than
// INT_MAX / 2 and causes signed integer overflows in the rate control if the
// calculations are done in the `int` type.
TEST(EncodeAPI, MaxBitrateOneFramePerSecond) {
  // Encode all frames as key frames first, then a key frame followed by inter
  // frames. The two cases take different paths in the rate control.
  for (const unsigned int kf_max_dist : { 0u, 9999u }) {
    SCOPED_TRACE(kf_max_dist);
    // Initialize libaom encoder.
    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    aom_codec_ctx_t enc;
    aom_codec_enc_cfg_t cfg;

    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
              AOM_CODEC_OK);

    cfg.g_w = 64;
    cfg.g_h = 64;
    cfg.g_timebase.num = 1;
    cfg.g_timebase.den = 1;
    cfg.rc_target_bitrate = 2000000;
    cfg.kf_max_dist = kf_max_dist;

    ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 5), AOM_CODEC_OK);

    // Create input image.
    aom_image_t *const image =
        CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
    ASSERT_NE(image, nullptr);

    // Encode frames.
    for (int i = 0; i < 4; ++i) {
      ASSERT_EQ(aom_codec_encode(&enc, image, i, /*duration=*/1, 0),
                AOM_CODEC_OK);
      aom_codec_iter_t iter = nullptr;
      while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
        // Ignore the output.
      }
    }

    // Flush the encoder.
    bool got_data;
    do {
      ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
      got_data = false;
      aom_codec_iter_t iter = nullptr;
      while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
        got_data = true;
      }
    } while (got_data);

    // Free resources.
    aom_img_free(image);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }
}
#endif  // !CONFIG_REALTIME_ONLY

TEST(EncodeAPI, Buganizer392929025) {
  // Initialize libaom encoder.
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 16;
  cfg.g_h = 16;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MATRIX_COEFFICIENTS,
                              AOM_CICP_MC_IDENTITY),
            AOM_CODEC_OK);

  // Create input image.
  aom_image_t *const image =
      CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  // Encode frame.
  // AOM_CICP_MC_IDENTITY requires subsampling to be 0.
  EXPECT_EQ(
      aom_codec_encode(&enc, image, /*pts=*/0, /*duration=*/1, /*flags=*/0),
      AOM_CODEC_INVALID_PARAM);

  // Attempt to reconfigure with non-zero subsampling.
  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_CHROMA_SUBSAMPLING_X, 1),
            AOM_CODEC_INVALID_PARAM);
  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_CHROMA_SUBSAMPLING_Y, 1),
            AOM_CODEC_INVALID_PARAM);

  // Free resources.
  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

void ReproBuganizer487259772(const bool row_mt, int initial_threads = 2) {
  AV1Encoder encoder(7);

  encoder.Configure(initial_threads, 800, 600, AOM_VBR, AOM_USAGE_REALTIME);
  // This is not exposed by the WebCodecs interface. It's set to 1 in Chrome's
  // implementation.
  ASSERT_EQ(aom_codec_control(encoder.GetCodecCtx(), AV1E_SET_ROW_MT, row_mt),
            AOM_CODEC_OK);
  encoder.Encode(false);
  encoder.Encode(false);
  encoder.Encode(false);

  encoder.Configure(1, 352, 288, AOM_VBR, AOM_USAGE_REALTIME);
  encoder.Encode(false);
  encoder.Encode(false);
  encoder.Encode(false);
  encoder.Encode(false);

  encoder.Configure(1, 48, 480, AOM_VBR, AOM_USAGE_REALTIME);
  encoder.Encode(false);
  encoder.Encode(true);
  encoder.Encode(false);

  encoder.Configure(1, 8, 8, AOM_VBR, AOM_USAGE_REALTIME);
  encoder.Encode(false);
  encoder.Encode(false);

  encoder.Configure(1, 24, 24, AOM_VBR, AOM_USAGE_REALTIME);
  encoder.Encode(false);
  encoder.Encode(false);

  encoder.Configure(1, 97, 53, AOM_VBR, AOM_USAGE_REALTIME);
  encoder.Encode(false);
  encoder.Encode(false);

  encoder.Configure(1, 32, 320, AOM_VBR, AOM_USAGE_REALTIME);
  encoder.Encode(false);
  encoder.Encode(false);
}

TEST(EncodeAPI, Buganizer487259772NoThreads) {
  ReproBuganizer487259772(/*row_mt=*/false, /*initial_threads=*/1);
}

// TODO: bug 487259772 - Enable this test after assertion/crash (NULL mbmi) in
// av1_loopfilter is fixed.
TEST(EncodeAPI, DISABLED_Buganizer487259772NoRowMT) {
  ReproBuganizer487259772(/*row_mt=*/false);
}

TEST(EncodeAPI, Buganizer487259772RowMT) {
  ReproBuganizer487259772(/*row_mt=*/true);
}

// Reproduces b/584727137: data race in encode_nonrd_sb() when initializing
// cdef_strength for 128x128 superblocks after reconfiguring to a smaller
// frame size with multi-threading.
TEST(EncodeAPI, Buganizer584727137) {
  AV1Encoder encoder(11);
  encoder.Configure(10, 721, 877, AOM_VBR, AOM_USAGE_REALTIME);
  encoder.Encode(true);
  encoder.Configure(6, 721, 603, AOM_CBR, AOM_USAGE_REALTIME);
  encoder.Encode(false);
  encoder.Configure(8, 436, 687, AOM_VBR, AOM_USAGE_REALTIME);
  encoder.Encode(false);
}

class EncodeAPIParameterized
    : public testing::TestWithParam<std::tuple<
          /*usage=*/unsigned int, /*speed=*/int, /*aq_mode=*/unsigned int>> {};

// Encodes two frames at a given usage, speed, and aq_mode setting.
// Reproduces b/303023614
TEST_P(EncodeAPIParameterized, HighBDEncoderHighBDFrames) {
  const unsigned int usage = std::get<0>(GetParam());
  int speed = std::get<1>(GetParam());

  if (speed == 10 && usage != AOM_USAGE_REALTIME) {
    speed = 9;  // 10 is only allowed in AOM_USAGE_REALTIME
  }

  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, usage), AOM_CODEC_OK);
  cfg.g_w = 500;
  cfg.g_h = 400;

  aom_codec_ctx_t enc;
  aom_codec_err_t init_status =
      aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH);
#if !CONFIG_AV1_HIGHBITDEPTH
  ASSERT_EQ(init_status, AOM_CODEC_INCAPABLE);
#else
  ASSERT_EQ(init_status, AOM_CODEC_OK);

  const unsigned int aq_mode = std::get<2>(GetParam());

  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, aq_mode), AOM_CODEC_OK);

  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, cfg.g_w, cfg.g_h, 0);
  ASSERT_NE(image, nullptr);

  for (unsigned int i = 0; i < image->d_h; ++i) {
    Memset16(image->planes[0] + i * image->stride[0], 128, image->d_w);
  }
  unsigned int uv_h = (image->d_h + 1) / 2;
  unsigned int uv_w = (image->d_w + 1) / 2;
  for (unsigned int i = 0; i < uv_h; ++i) {
    Memset16(image->planes[1] + i * image->stride[1], 128, uv_w);
    Memset16(image->planes[2] + i * image->stride[2], 128, uv_w);
  }

  // Encode two frames.
  ASSERT_EQ(
      aom_codec_encode(&enc, image, /*pts=*/0, /*duration=*/1, /*flags=*/0),
      AOM_CODEC_OK);
  ASSERT_EQ(
      aom_codec_encode(&enc, image, /*pts=*/1, /*duration=*/1, /*flags=*/0),
      AOM_CODEC_OK);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
#endif
}

const unsigned int kUsages[] = {
  AOM_USAGE_REALTIME,
#if !CONFIG_REALTIME_ONLY
  AOM_USAGE_GOOD_QUALITY,
  AOM_USAGE_ALL_INTRA,
#endif
};

INSTANTIATE_TEST_SUITE_P(All, EncodeAPIParameterized,
                         testing::Combine(
                             /*usage=*/testing::ValuesIn(kUsages),
                             /*speed=*/testing::Values(6, 7, 10),
                             /*aq_mode=*/testing::Values(0, 1, 2, 3)));

// Triggers the IntraBC motion search by using screen content tools to encode a
// key frame.
// Note: The speed must be low enough to run the IntraBC pixel search.
void IntraBCFrameSizeIncreaseTest(unsigned int usage, int speed) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, usage), AOM_CODEC_OK);
  cfg.g_w = 64;
  cfg.g_h = 16;
  cfg.g_forced_max_frame_width = 64;
  cfg.g_forced_max_frame_height = 64;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);

  aom_image_t *img_small = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 64, 16, 1);
  ASSERT_NE(img_small, nullptr);
  FillImageRandom(img_small);
  aom_image_t *img_large = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 64, 64, 1);
  ASSERT_NE(img_large, nullptr);
  FillImageRandom(img_large);

  EncodeOne(&enc, img_small, 0);

  // Only the height grows, so the reconstructed frame keeps its stride
  // (SS_CFG_SRC) while the current lookahead source buffer is reallocated in
  // av1_lookahead_push() with AOM_BORDER_IN_PIXELS (160) instead of
  // oxcf->border_in_pixels (96), changing its stride (SS_CFG_LOOKAHEAD).
  // Furthermore, for GOOD_QUALITY and REALTIME modes (even with
  // lag_in_frames = 0), the lookahead ring buffer has 2 slots (max_pre_frames =
  // 1): frame 0 was placed in buf[0], so frame 1 is placed in buf[1] while
  // buf[0] retains the old stride.
  cfg.g_h = 64;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, img_large, 1, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);
  bool got_key_frame = false;
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT &&
        (pkt->data.frame.flags & AOM_FRAME_IS_KEY)) {
      got_key_frame = true;
    }
  }
  EXPECT_TRUE(got_key_frame);

  aom_img_free(img_small);
  aom_img_free(img_large);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if !CONFIG_REALTIME_ONLY
TEST(EncodeAPI, IntraBCFrameSizeIncreaseGoodQuality) {
  IntraBCFrameSizeIncreaseTest(AOM_USAGE_GOOD_QUALITY, 2);
}

TEST(EncodeAPI, IntraBCFrameSizeIncreaseAllIntra) {
  IntraBCFrameSizeIncreaseTest(AOM_USAGE_ALL_INTRA, 5);
}

// With resize and superres, a render size equal to the resized frame size
// must not make the encoder compare the full size source with the smaller
// upscaled frame.
TEST(EncodeAPI, SuperresResizeWithRenderSize) {
  constexpr int kWidth = 224;
  constexpr int kHeight = 224;
  // 224 * 8 / 14 = 128.
  constexpr int kResizedSize = 128;
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(aom_codec_av1_cx(), &cfg,
                                         AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_resize_mode = 1;  // RESIZE_FIXED
  cfg.rc_resize_denominator = 14;
  cfg.rc_resize_kf_denominator = 14;
  cfg.rc_superres_mode = AOM_SUPERRES_FIXED;
  cfg.rc_superres_denominator = 9;
  cfg.rc_superres_kf_denominator = 9;

  aom_codec_ctx_t enc;
  ASSERT_EQ(
      aom_codec_enc_init(&enc, aom_codec_av1_cx(), &cfg, AOM_CODEC_USE_PSNR),
      AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 6), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, 40), AOM_CODEC_OK);
  int render_size[2] = { kResizedSize, kResizedSize };
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_RENDER_SIZE, render_size),
            AOM_CODEC_OK);

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> image(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32),
      &aom_img_free);
  aom_image_t *img = image.get();
  ASSERT_NE(img, nullptr);
  for (int frame = 0; frame < 2; ++frame) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        img->planes[AOM_PLANE_Y][y * img->stride[AOM_PLANE_Y] + x] =
            static_cast<uint8_t>((x * 7 + y * 3 + frame * 5) ^ (x * y));
      }
    }
    for (const int plane : { AOM_PLANE_U, AOM_PLANE_V }) {
      for (int y = 0; y < aom_img_plane_height(img, plane); ++y) {
        memset(img->planes[plane] + y * img->stride[plane], 128 + frame,
               aom_img_plane_width(img, plane));
      }
    }
    ASSERT_EQ(aom_codec_encode(&enc, img, frame, /*duration=*/1, /*flags=*/0),
              AOM_CODEC_OK)
        << aom_codec_error_detail(&enc);
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
    }
  }
  EXPECT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // !CONFIG_REALTIME_ONLY

TEST(EncodeAPI, IntraBCFrameSizeIncreaseRealtime) {
  IntraBCFrameSizeIncreaseTest(AOM_USAGE_REALTIME, 7);
}

// Encodes a narrow key frame after a wide one with screen content tools in
// realtime mode. The source buffer of the narrow frame has a smaller stride
// than the buffer of the wide frame, so the IntraBC motion search must not use
// search sites built for the wider stride. The assertion in
// av1_full_pixel_search() checks that the strides match.
TEST(EncodeAPI, IntraBCFrameSizeDecreaseRealtime) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 1024;
  cfg.g_h = 512;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 7), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);

  aom_image_t *img_wide =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 1024, 512, 1);
  ASSERT_NE(img_wide, nullptr);
  FillImageRandom(img_wide);
  aom_image_t *img_narrow =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 32, 512, 1);
  ASSERT_NE(img_narrow, nullptr);
  FillImageRandom(img_narrow);

  EncodeOne(&enc, img_wide, 0);

  cfg.g_w = 32;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, img_narrow, 1, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
  }

  aom_img_free(img_wide);
  aom_img_free(img_narrow);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Sets the scale mode before the first frame and again before the second one
// in realtime screen mode. The first frame is coded with the frame border of
// an encoder that doesn't resize, and the second call makes the encoder use
// the larger resize border. The screen motion search in variance based
// partitioning reads up to that border around the reference, so the
// reference must get the larger border too.
TEST(EncodeAPI, ScaleModeBeforeFirstFrameScreen) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 640;
  cfg.g_h = 360;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);

  aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 640, 360, 1);
  ASSERT_NE(img, nullptr);
  aom_scaling_mode_t mode = { AOME_ONETWO, AOME_ONETWO };

  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_SCALEMODE, &mode), AOM_CODEC_OK);
  FillImage(img, 128);
  EncodeOne(&enc, img, 0);

  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_SCALEMODE, &mode), AOM_CODEC_OK);
  FillImageRandom(img);
  EncodeOne(&enc, img, 1);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if CONFIG_AV1_DECODER
// Draws a text like screen texture moved left by offset_x pixels.
void FillPannedScreen(aom_image_t *img, int offset_x) {
  for (int plane = 0; plane < 3; ++plane) {
    const int ss = plane ? 1 : 0;
    const int w = static_cast<int>(img->d_w + ss) >> ss;
    const int h = static_cast<int>(img->d_h + ss) >> ss;
    for (int y = 0; y < h; ++y) {
      uint8_t *row = img->planes[plane] + y * img->stride[plane];
      for (int x = 0; x < w; ++x) {
        const int px = (x << ss) + offset_x;
        const int py = y << ss;
        const uint32_t cell = static_cast<uint32_t>(px >> 4) * 73856093u ^
                              static_cast<uint32_t>(py >> 4) * 19349663u;
        const int bg = 40 + static_cast<int>(cell % 160);
        const bool glyph = (px * 7 + py * 3) % 11 < 3 && ((px ^ py) & 4);
        const int v = glyph ? 255 - bg : bg;
        row[x] = plane ? static_cast<uint8_t>(128 + ((v - 128) >> 2))
                       : static_cast<uint8_t>(v);
      }
    }
  }
}

// Encodes an IntraBC key frame with 2 threads, then pans the content so the
// inter frames predict from past the frame edge. The loop filters are off on
// IntraBC frames, so the encoder must still extend the key frame borders for
// its reconstruction to match the decoder.
TEST(EncodeAPI, IntraBCMultiThreadBorderExtension) {
  constexpr int kWidth = 320;
  constexpr int kHeight = 192;
  constexpr int kFrames = 5;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 2;
  cfg.rc_min_quantizer = 8;
  cfg.rc_max_quantizer = 40;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 11), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTRABC, 1), AOM_CODEC_OK);

  // Decode to 8-bit buffers like the encoder reconstruction, even when
  // FORCE_HIGHBITDEPTH_DECODING is on.
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  ASSERT_NE(img, nullptr);
  for (int i = 0; i < kFrames; ++i) {
    FillPannedScreen(img, i * 3);
    ASSERT_EQ(aom_codec_encode(&enc, img, i, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
      if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
      ASSERT_EQ(aom_codec_decode(
                    &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                    pkt->data.frame.sz, nullptr),
                AOM_CODEC_OK);
      aom_codec_iter_t dec_iter = nullptr;
      const aom_image_t *decoded = aom_codec_get_frame(&dec, &dec_iter);
      ASSERT_NE(decoded, nullptr);
      aom_image_t recon;
      ASSERT_EQ(aom_codec_control(&enc, AV1_GET_NEW_FRAME_IMAGE, &recon),
                AOM_CODEC_OK);
      ::libaom_test::MD5 recon_md5;
      recon_md5.Add(&recon);
      ::libaom_test::MD5 decoded_md5;
      decoded_md5.Add(decoded);
      EXPECT_STREQ(recon_md5.Get(), decoded_md5.Get()) << "frame " << i;
    }
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Encodes a key frame with screen content tools in realtime mode. A 64x64 patch
// of two color noise at (src_x, src_y) is copied to (dst_x, dst_y), so the
// IntraBC hash search finds a match that far away. A DV of 2048 pixels or more
// can't be coded, so the decoder must still accept the frame.
void IntraBCFarCopyTest(int width, int height, int src_x, int src_y, int dst_x,
                        int dst_y) {
  constexpr int kPatchSize = 64;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = width;
  cfg.g_h = height;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_min_quantizer = 10;
  cfg.rc_max_quantizer = 10;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 11), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTRABC, 1), AOM_CODEC_OK);

  aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, width, height, 1);
  ASSERT_NE(img, nullptr);
  memset(img->planes[0], 128, img->stride[0] * height);
  memset(img->planes[1], 128, img->stride[1] * ((height + 1) / 2));
  memset(img->planes[2], 128, img->stride[2] * ((height + 1) / 2));
  ::libaom_test::ACMRandom rnd;
  rnd.Reset(::libaom_test::ACMRandom::DeterministicSeed());
  for (int r = 0; r < kPatchSize; ++r) {
    uint8_t *src = img->planes[0] + (src_y + r) * img->stride[0] + src_x;
    uint8_t *dst = img->planes[0] + (dst_y + r) * img->stride[0] + dst_x;
    for (int c = 0; c < kPatchSize; ++c) {
      src[c] = (rnd.Rand8() & 1) ? 16 : 235;
    }
    memcpy(dst, src, kPatchSize);
  }

  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, img, 0, 1, 0), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    EXPECT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK)
        << aom_codec_error_detail(&dec);
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// The match is 2048 pixels to the left.
TEST(EncodeAPI, IntraBCFarCopyLeftRealtime) {
  IntraBCFarCopyTest(2112, 64, 0, 0, 2048, 0);
}

// The match is 2048 pixels above.
TEST(EncodeAPI, IntraBCFarCopyAboveRealtime) {
  IntraBCFarCopyTest(64, 2112, 0, 0, 0, 2048);
}

// The match is 2056 pixels to the right and 512 pixels above. The difference
// from the reference DV is past the end of the DV cost table, which ASan
// reports as a heap buffer overflow.
TEST(EncodeAPI, IntraBCFarCopyAboveRightRealtime) {
  IntraBCFarCopyTest(2120, 576, 2056, 0, 0, 512);
}

// Encodes a static screen and then forces a key frame. The bottom half has the
// luma of the top half but another color, so the IntraBC blocks there must
// code their chroma residual. The skipped blocks of the inter frames before
// the key frame must not make them skip it.
TEST(EncodeAPI, IntraBCKeyFrameCodesChroma) {
  constexpr int kWidth = 256;
  constexpr int kHeight = 256;
  constexpr int kFrames = 4;
  constexpr int kKeyFrame = 3;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_min_quantizer = 20;
  cfg.rc_max_quantizer = 20;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 11), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTRABC, 1), AOM_CODEC_OK);

  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  ASSERT_NE(img, nullptr);
  ::libaom_test::ACMRandom rnd(::libaom_test::ACMRandom::DeterministicSeed());
  for (int r = 0; r < kHeight / 2; ++r) {
    uint8_t *top = img->planes[0] + r * img->stride[0];
    for (int c = 0; c < kWidth; ++c) {
      top[c] = (rnd.Rand8() & 1) ? 16 : 235;
    }
    memcpy(top + (kHeight / 2) * img->stride[0], top, kWidth);
  }
  for (int plane = 1; plane < 3; ++plane) {
    for (int r = 0; r < kHeight / 2; ++r) {
      uint8_t *row = img->planes[plane] + r * img->stride[plane];
      const uint8_t bottom_color = plane == 1 ? 64 : 192;
      memset(row, r < kHeight / 4 ? 128 : bottom_color, kWidth / 2);
    }
  }

  for (int i = 0; i < kFrames; ++i) {
    const aom_enc_frame_flags_t flags = i == kKeyFrame ? AOM_EFLAG_FORCE_KF : 0;
    ASSERT_EQ(aom_codec_encode(&enc, img, i, 1, flags), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
      if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
      ASSERT_EQ(aom_codec_decode(
                    &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                    pkt->data.frame.sz, nullptr),
                AOM_CODEC_OK);
      aom_codec_iter_t dec_iter = nullptr;
      const aom_image_t *decoded = aom_codec_get_frame(&dec, &dec_iter);
      ASSERT_NE(decoded, nullptr);
      ASSERT_EQ(decoded->fmt, AOM_IMG_FMT_I420);
      for (int plane = 1; plane < 3; ++plane) {
        int64_t sse = 0;
        for (int r = 0; r < kHeight / 2; ++r) {
          const uint8_t *src = img->planes[plane] + r * img->stride[plane];
          const uint8_t *out =
              decoded->planes[plane] + r * decoded->stride[plane];
          for (int c = 0; c < kWidth / 2; ++c) {
            const int diff = src[c] - out[c];
            sse += diff * diff;
          }
        }
        EXPECT_LT(sse, kWidth * kHeight / 4 * 16)
            << "frame " << i << " plane " << plane;
      }
    }
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Fills the luma with a static text like pattern and the chroma with gray.
void FillStaticScreen(aom_image_t *img) {
  for (unsigned int y = 0; y < img->d_h; ++y) {
    uint8_t *row = img->planes[0] + y * img->stride[0];
    for (unsigned int x = 0; x < img->d_w; ++x) {
      row[x] = ((x * 7 + y * 3) % 11 < 3 && ((x ^ y) & 4)) ? 32 : 224;
    }
  }
  const unsigned int uv_w = (img->d_w + 1) >> 1;
  const unsigned int uv_h = (img->d_h + 1) >> 1;
  for (int plane = 1; plane < 3; ++plane) {
    for (unsigned int y = 0; y < uv_h; ++y) {
      memset(img->planes[plane] + y * img->stride[plane], 128, uv_w);
    }
  }
}

// Encodes a static screen in realtime mode. In the second frame new luma in
// the left half of the first superblock hides the color change of an 8x8
// chroma area in its static right half from the superblock chroma check. The
// block there keeps zero motion and the same luma, and its decoded chroma
// must still follow the source. With hold_last the second frame does not
// refresh LAST and a third frame repeats its source.
void TestChromaOnlyChange(bool hold_last) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 128;
  // Chroma position and size of the area that changes color.
  constexpr int kPatchX = 20;
  constexpr int kPatchY = 8;
  constexpr int kPatchSize = 8;
  constexpr int kPatchU = 192;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_min_quantizer = 20;
  cfg.rc_max_quantizer = 20;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 11), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  // Decode to 8 bit buffers even when FORCE_HIGHBITDEPTH_DECODING is on.
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  ASSERT_NE(img, nullptr);
  FillStaticScreen(img);
  ::libaom_test::ACMRandom rnd(::libaom_test::ACMRandom::DeterministicSeed());
  const int num_frames = hold_last ? 3 : 2;
  for (int frame = 0; frame < num_frames; ++frame) {
    if (frame == 1) {
      for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 32; ++x) {
          img->planes[0][y * img->stride[0] + x] = rnd.Rand8();
        }
      }
      for (int y = kPatchY; y < kPatchY + kPatchSize; ++y) {
        memset(img->planes[1] + y * img->stride[1] + kPatchX, kPatchU,
               kPatchSize);
      }
    }
    if (hold_last) {
      aom_svc_ref_frame_config_t ref_frame_config = {};
      ref_frame_config.reference[0] = 1;
      ref_frame_config.refresh[0] = frame != 1;
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG,
                                  &ref_frame_config),
                AOM_CODEC_OK);
    }
    ASSERT_EQ(aom_codec_encode(&enc, img, frame, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
      if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
      ASSERT_EQ(aom_codec_decode(
                    &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                    pkt->data.frame.sz, nullptr),
                AOM_CODEC_OK);
      aom_codec_iter_t dec_iter = nullptr;
      const aom_image_t *decoded = aom_codec_get_frame(&dec, &dec_iter);
      ASSERT_NE(decoded, nullptr);
      if (frame == 0) continue;
      int sse = 0;
      for (int y = kPatchY; y < kPatchY + kPatchSize; ++y) {
        const uint8_t *row = decoded->planes[1] + y * decoded->stride[1];
        for (int x = kPatchX; x < kPatchX + kPatchSize; ++x) {
          const int diff = row[x] - kPatchU;
          sse += diff * diff;
        }
      }
      // 30 dB or better. The old color gives about 12 dB.
      EXPECT_LT(sse, 65 * kPatchSize * kPatchSize);
    }
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, ChromaOnlyChangeRealtime) { TestChromaOnlyChange(false); }

TEST(EncodeAPI, ChromaOnlyChangeHoldLastRealtime) {
  TestChromaOnlyChange(true);
}

// Returns 0 or 1, the same for the same seed and 2x2 cell.
int TextNoise(int seed, int r, int c) {
  // 64 bit math, since the integer sanitizer reports unsigned wraparound.
  uint64_t h = (static_cast<uint64_t>(seed) * 2654435761u ^
                static_cast<uint64_t>(r / 2) * 40503u ^
                static_cast<uint64_t>(c / 2) * 2246822519u) &
               0xffffffffu;
  h ^= h >> 13;
  h = (h * 0x5bd1e995u) & 0xffffffffu;
  h ^= h >> 15;
  return h & 1;
}

// Fills a 4:2:0 frame with two level text on colored 8x8 cells, moved up by
// `offset` rows. A chroma sample is the mean of its 2x2 luma positions, so an
// odd offset moves the chroma by half a pel.
void FillColoredText(aom_image_t *img, int offset) {
  for (unsigned int y = 0; y < img->d_h; ++y) {
    uint8_t *row = img->planes[0] + y * img->stride[0];
    for (unsigned int x = 0; x < img->d_w; ++x) {
      row[x] = TextNoise(7, y + offset, x) ? 220 : 40;
    }
  }
  for (unsigned int y = 0; y < (img->d_h + 1) >> 1; ++y) {
    uint8_t *u = img->planes[1] + y * img->stride[1];
    uint8_t *v = img->planes[2] + y * img->stride[2];
    for (unsigned int x = 0; x < (img->d_w + 1) >> 1; ++x) {
      int cells = 0;
      for (int i = 0; i < 4; ++i) {
        cells += TextNoise(11, (2 * y + (i >> 1) + offset) / 8,
                           (2 * x + (i & 1)) / 8);
      }
      u[x] = (cells * 90 + (4 - cells) * 160 + 2) / 4;
      v[x] = (cells * 170 + (4 - cells) * 100 + 2) / 4;
    }
  }
}

// Scrolls colored text up in realtime mode, by 8 rows and by 5 rows, which
// puts the chroma at half pel. In the second frame an 8x8 chroma area of the
// moved text also changes its color a little. The blocks there move and skip,
// and their decoded chroma must still follow the source.
TEST(EncodeAPI, ChromaChangeInMovedBlockRealtime) {
  constexpr int kSize = 128;
  // Chroma position and size of the area that changes color.
  constexpr int kPatchX = 40;
  constexpr int kPatchY = 8;
  constexpr int kPatchSize = 8;
  constexpr int kPatchDelta = 12;
  for (const int scroll : { 8, 5 }) {
    for (int speed = 7; speed <= 11; ++speed) {
      SCOPED_TRACE(testing::Message()
                   << "scroll " << scroll << ", speed " << speed);
      aom_codec_iface_t *iface = aom_codec_av1_cx();
      aom_codec_enc_cfg_t cfg;
      ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
                AOM_CODEC_OK);
      cfg.g_w = kSize;
      cfg.g_h = kSize;
      cfg.g_lag_in_frames = 0;
      cfg.g_threads = 1;
      cfg.rc_min_quantizer = 20;
      cfg.rc_max_quantizer = 20;

      aom_codec_ctx_t enc;
      ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
      ASSERT_EQ(
          aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
          AOM_CODEC_OK);
      // Decode to 8 bit buffers even when FORCE_HIGHBITDEPTH_DECODING is on.
      aom_codec_dec_cfg_t dec_cfg = {};
      dec_cfg.allow_lowbitdepth = 1;
      aom_codec_ctx_t dec;
      ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
                AOM_CODEC_OK);

      aom_image_t *img =
          aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kSize, kSize, 1);
      ASSERT_NE(img, nullptr);
      for (int frame = 0; frame < 2; ++frame) {
        FillColoredText(img, frame * scroll);
        if (frame == 1) {
          for (int y = kPatchY; y < kPatchY + kPatchSize; ++y) {
            uint8_t *row = img->planes[1] + y * img->stride[1] + kPatchX;
            for (int x = 0; x < kPatchSize; ++x) row[x] += kPatchDelta;
          }
        }
        ASSERT_EQ(aom_codec_encode(&enc, img, frame, 1, 0), AOM_CODEC_OK);
        aom_codec_iter_t iter = nullptr;
        while (const aom_codec_cx_pkt_t *pkt =
                   aom_codec_get_cx_data(&enc, &iter)) {
          if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
          ASSERT_EQ(aom_codec_decode(
                        &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                        pkt->data.frame.sz, nullptr),
                    AOM_CODEC_OK);
          aom_codec_iter_t dec_iter = nullptr;
          const aom_image_t *decoded = aom_codec_get_frame(&dec, &dec_iter);
          ASSERT_NE(decoded, nullptr);
          if (frame == 0) continue;
          int sse = 0;
          for (int y = kPatchY; y < kPatchY + kPatchSize; ++y) {
            const uint8_t *src = img->planes[1] + y * img->stride[1];
            const uint8_t *out = decoded->planes[1] + y * decoded->stride[1];
            for (int x = kPatchX; x < kPatchX + kPatchSize; ++x) {
              const int diff = out[x] - src[x];
              sse += diff * diff;
            }
          }
          // 30 dB or better. The old color gives about 27 dB.
          EXPECT_LT(sse, 65 * kPatchSize * kPatchSize);
        }
      }

      aom_img_free(img);
      ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
    }
  }
}

// Encodes a static screen in realtime mode whose height, or width, leaves 5
// chroma rows, or columns, in the last 8x8 chroma area. In the second frame 4
// of them change color in a block that keeps zero motion and the same luma.
// The rows past the frame edge must not hide that change, so the decoded
// chroma must follow the source.
TEST(EncodeAPI, ChromaChangeAtFrameEdgeRealtime) {
  constexpr int kSize = 128;
  // 53 chroma rows, the last 8x8 area holds 5 of them.
  constexpr int kEdgeSize = 106;
  // Chroma position of the change across and along the edge.
  constexpr int kPatchStart = 48;
  constexpr int kPatchRows = 4;
  constexpr int kPatchOffset = 20;
  constexpr int kPatchLength = 8;
  constexpr int kPatchU = 140;
  for (const bool right_edge : { false, true }) {
    for (int speed = 7; speed <= 11; ++speed) {
      SCOPED_TRACE(testing::Message() << (right_edge ? "right" : "bottom")
                                      << " edge, speed " << speed);
      const int width = right_edge ? kEdgeSize : kSize;
      const int height = right_edge ? kSize : kEdgeSize;
      aom_codec_iface_t *iface = aom_codec_av1_cx();
      aom_codec_enc_cfg_t cfg;
      ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
                AOM_CODEC_OK);
      cfg.g_w = width;
      cfg.g_h = height;
      cfg.g_lag_in_frames = 0;
      cfg.g_threads = 1;
      cfg.rc_min_quantizer = 20;
      cfg.rc_max_quantizer = 20;

      aom_codec_ctx_t enc;
      ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
      ASSERT_EQ(
          aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
          AOM_CODEC_OK);
      // Decode to 8 bit buffers even when FORCE_HIGHBITDEPTH_DECODING is on.
      aom_codec_dec_cfg_t dec_cfg = {};
      dec_cfg.allow_lowbitdepth = 1;
      aom_codec_ctx_t dec;
      ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
                AOM_CODEC_OK);

      aom_image_t *img =
          aom_img_alloc(nullptr, AOM_IMG_FMT_I420, width, height, 1);
      ASSERT_NE(img, nullptr);
      FillStaticScreen(img);
      ::libaom_test::ACMRandom rnd(
          ::libaom_test::ACMRandom::DeterministicSeed());
      bool checked = false;
      for (int frame = 0; frame < 2; ++frame) {
        if (frame == 1) {
          // New luma in the other half of the edge superblock hides the
          // change from the superblock chroma check.
          for (int i = 64; i < kEdgeSize; ++i) {
            for (int j = 0; j < 32; ++j) {
              const int y = right_edge ? j : i;
              const int x = right_edge ? i : j;
              img->planes[0][y * img->stride[0] + x] = rnd.Rand8();
            }
          }
          for (int i = kPatchStart; i < kPatchStart + kPatchRows; ++i) {
            for (int j = kPatchOffset; j < kPatchOffset + kPatchLength; ++j) {
              const int y = right_edge ? j : i;
              const int x = right_edge ? i : j;
              img->planes[1][y * img->stride[1] + x] = kPatchU;
            }
          }
        }
        ASSERT_EQ(aom_codec_encode(&enc, img, frame, 1, 0), AOM_CODEC_OK);
        aom_codec_iter_t iter = nullptr;
        while (const aom_codec_cx_pkt_t *pkt =
                   aom_codec_get_cx_data(&enc, &iter)) {
          if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
          ASSERT_EQ(aom_codec_decode(
                        &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                        pkt->data.frame.sz, nullptr),
                    AOM_CODEC_OK);
          aom_codec_iter_t dec_iter = nullptr;
          const aom_image_t *decoded = aom_codec_get_frame(&dec, &dec_iter);
          ASSERT_NE(decoded, nullptr);
          if (frame == 0) continue;
          int sse = 0;
          for (int i = kPatchStart; i < kPatchStart + kPatchRows; ++i) {
            for (int j = kPatchOffset; j < kPatchOffset + kPatchLength; ++j) {
              const int y = right_edge ? j : i;
              const int x = right_edge ? i : j;
              const int diff = decoded->planes[1][y * decoded->stride[1] + x] -
                               img->planes[1][y * img->stride[1] + x];
              sse += diff * diff;
            }
          }
          // 30 dB or better. The old color gives about 26 dB.
          EXPECT_LT(sse, 65 * kPatchRows * kPatchLength);
          checked = true;
        }
      }
      EXPECT_TRUE(checked);

      aom_img_free(img);
      ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
    }
  }
}

// Superblock size, which is also the frame width. Then the frame height, the
// chroma position and size of a dot, and the quantizer.
struct ChromaDotCase {
  int sb_size;
  int height;
  int x;
  int y;
  int size;
  int q;
};

// Codes a flat screen of one superblock width in realtime mode. In the second
// frame a chroma dot appears and the luma changes to the given level. Checks
// that the decoded dot keeps its color.
void CodeChromaDot(const ChromaDotCase &dot, int bit_depth, int luma,
                   int speed) {
  // Color change of the dot.
  constexpr int kDotDelta = 30;
  const int width = dot.sb_size;
  const int shift = bit_depth - 8;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = width;
  cfg.g_h = dot.height;
  cfg.g_bit_depth = static_cast<aom_bit_depth_t>(bit_depth);
  cfg.g_input_bit_depth = bit_depth;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_min_quantizer = dot.q;
  cfg.rc_max_quantizer = dot.q;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg,
                               shift ? AOM_CODEC_USE_HIGHBITDEPTH : 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SUPERBLOCK_SIZE,
                              dot.sb_size == 128 ? AOM_SUPERBLOCK_SIZE_128X128
                                                 : AOM_SUPERBLOCK_SIZE_64X64),
            AOM_CODEC_OK);
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, shift ? AOM_IMG_FMT_I42016 : AOM_IMG_FMT_I420,
                    width, dot.height, 1);
  ASSERT_NE(img, nullptr);
  // Sets count samples of a row to an 8 bit level.
  const auto fill = [&](int plane, int y, int x, int count, int value) {
    uint8_t *row = img->planes[plane] + y * img->stride[plane];
    if (shift == 0) {
      memset(row + x, value, count);
      return;
    }
    uint16_t *row16 = reinterpret_cast<uint16_t *>(row);
    for (int i = x; i < x + count; ++i) {
      row16[i] = static_cast<uint16_t>(value << shift);
    }
  };
  // The decoder may return 16 bit buffers for an 8 bit stream.
  const auto sample = [](const aom_image_t *image, int plane, int x, int y) {
    const uint8_t *row = image->planes[plane] + y * image->stride[plane];
    if (image->fmt & AOM_IMG_FMT_HIGHBITDEPTH) {
      return static_cast<int>(reinterpret_cast<const uint16_t *>(row)[x]);
    }
    return static_cast<int>(row[x]);
  };
  for (int frame = 0; frame < 2; ++frame) {
    for (int y = 0; y < dot.height; ++y) {
      fill(0, y, 0, width, frame ? luma : 128);
    }
    for (int plane = 1; plane < 3; ++plane) {
      for (int y = 0; y < dot.height / 2; ++y) {
        fill(plane, y, 0, width / 2, 128);
        if (frame == 1 && y >= dot.y && y < dot.y + dot.size) {
          fill(plane, y, dot.x, dot.size,
               plane == 1 ? 128 + kDotDelta : 128 - kDotDelta);
        }
      }
    }
    ASSERT_EQ(aom_codec_encode(&enc, img, frame, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
      if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
      ASSERT_EQ(aom_codec_decode(
                    &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                    pkt->data.frame.sz, nullptr),
                AOM_CODEC_OK);
      aom_codec_iter_t dec_iter = nullptr;
      const aom_image_t *decoded = aom_codec_get_frame(&dec, &dec_iter);
      ASSERT_NE(decoded, nullptr);
      if (frame == 0) continue;
      for (int plane = 1; plane < 3; ++plane) {
        int sse = 0;
        for (int y = dot.y; y < dot.y + dot.size; ++y) {
          for (int x = dot.x; x < dot.x + dot.size; ++x) {
            const int diff =
                sample(decoded, plane, x, y) - sample(img, plane, x, y);
            sse += diff * diff;
          }
        }
        // 30 dB or better in 8 bit scale. A lost dot gives 19 to 28 dB.
        EXPECT_LT(sse, (65 * dot.size * dot.size) << (2 * shift))
            << "plane " << plane;
      }
    }
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// The luma stays flat, so the block stays as large as the superblock, and its
// 32x32 chroma transforms must not lose a chroma dot. A smaller dot must not be
// lost in the 16x16 chroma transform of the 32x32 block it ends up in either.
// With the same luma the block is coded inter, with a new luma level intra. In
// the 64x48 frame the dot is in a quarter that crosses the bottom edge, and
// only the inter block is coded, since the intra one keeps the dot anyway. In
// the 128x128 frame the dot is in the last quarter of the superblock. 10 bit
// codes the 64x64 frame only.
TEST(EncodeAPI, ChromaDotInFlatBlockRealtime) {
  constexpr ChromaDotCase kDots[] = {
    { 64, 64, 8, 8, 4, 20 },     { 64, 64, 4, 4, 2, 18 },
    { 64, 48, 8, 18, 4, 20 },    { 64, 48, 4, 18, 2, 18 },
    { 128, 128, 40, 40, 4, 20 }, { 128, 128, 36, 36, 2, 18 },
  };
#if CONFIG_AV1_HIGHBITDEPTH
  constexpr int kBitDepths[] = { 8, 10 };
#else
  constexpr int kBitDepths[] = { 8 };
#endif
  for (const int bit_depth : kBitDepths) {
    for (const ChromaDotCase &dot : kDots) {
      if (bit_depth > 8 && dot.height != 64) continue;
      for (const int luma : { 128, 60 }) {
        if (luma != 128 && dot.height == 48) continue;
        for (const int speed : { 7, 9, 11 }) {
          SCOPED_TRACE(testing::Message()
                       << "bit depth " << bit_depth << ", superblock "
                       << dot.sb_size << ", height " << dot.height
                       << ", dot size " << dot.size << ", luma " << luma
                       << ", speed " << speed);
          CodeChromaDot(dot, bit_depth, luma, speed);
        }
      }
    }
  }
}
#endif  // CONFIG_AV1_DECODER

#if !CONFIG_REALTIME_ONLY
// Tests that search_site_cfg[SS_CFG_LOOKAHEAD] in init_motion_estimation() is
// updated using the current frame's unscaled_source->y_stride rather than
// lookahead->buf[0].img.y_stride. In TPL's motion_estimation() (tpl_model.c),
// when the reference buffer is an unscaled lookahead source buffer whose stride
// differs from the reconstructed frame stride (SS_CFG_SRC), it directly selects
// search_site_cfg[SS_CFG_LOOKAHEAD] and asserts that search_site_cfg->stride ==
// ref_stride (without calling av1_get_search_site_config()).
TEST(EncodeAPI, TplSubsamplingChangeGoodQuality) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.g_lag_in_frames = 4;
  cfg.g_threads = 1;
  cfg.monochrome = 1;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 5), AOM_CODEC_OK);
  // Disable temporal filtering so init_gop_frames_for_tpl() uses the lookahead
  // buffers (&buf->img, y_stride = 384) directly as tpl_frame->gf_picture
  // rather than replacing them with tf_buf (y_stride = 256 == SS_CFG_SRC).
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_ARNR_MAXFRAMES, 0), AOM_CODEC_OK);

  aom_image_t *img_420 = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 64, 64, 1);
  ASSERT_NE(img_420, nullptr);
  FillImageRandom(img_420);
  aom_image_t *img_444 = aom_img_alloc(nullptr, AOM_IMG_FMT_I444, 64, 64, 1);
  ASSERT_NE(img_444, nullptr);
  FillImageRandom(img_444);

  // Frame 0 (I420) goes into lookahead->buf[0] with border_in_pixels = 96
  // (y_stride = 256), and is then flushed.
  ASSERT_EQ(aom_codec_encode(&enc, img_420, 0, 1, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
  {
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
    }
  }

  // Frames 1..4 (I444) go into lookahead->buf[1..4]. Because monochrome = 1,
  // changing subsampling from I420 to I444 is valid across frames and triggers
  // new_dimensions in av1_lookahead_push(), reallocating buf[1..4] with
  // AOM_BORDER_IN_PIXELS = 160 (y_stride = 384) while buf[0] keeps
  // y_stride = 256.
  // Because av1_tpl_setup_stats() runs before av1_encode() updates
  // cpi->unscaled_source, frame 1 is encoded first (as a 1-frame GOP) to update
  // cpi->unscaled_source to buf[1] (y_stride = 384). Forcing a key frame on
  // frame 2 starts a new GOP at frame 2 so init_motion_estimation() and TPL run
  // on frames 2..4 (in slots buf[2..4]).
  ASSERT_EQ(aom_codec_encode(&enc, img_444, 1, 1, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, img_444, 2, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, img_444, 3, 1, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, img_444, 4, 1, 0), AOM_CODEC_OK);
  // Each flush (nullptr) call drains 1 frame from the lookahead buffer, so 4
  // calls are needed for frames 1..4.
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
    }
  }

  aom_img_free(img_420);
  aom_img_free(img_444);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, AllIntraMode) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_destroy(&enc));

  // Set g_lag_in_frames to a nonzero value. This should cause
  // aom_codec_enc_init() to fail.
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA));
  cfg.g_lag_in_frames = 1;
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_enc_init(&enc, iface, &cfg, 0));

  // Set kf_max_dist to a nonzero value. This should cause aom_codec_enc_init()
  // to fail.
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA));
  cfg.kf_max_dist = 1;
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_enc_init(&enc, iface, &cfg, 0));
}

TEST(EncodeAPI, AllIntraAndUsePsnr) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
            AOM_CODEC_OK);

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_PSNR),
            AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_OK);
  const aom_codec_cx_pkt_t *pkt;
  aom_codec_iter_t iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_PSNR_PKT);
    }
  }

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, AllIntraAndTuneIq) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
            AOM_CODEC_OK);

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_TUNING, AOM_TUNE_SSIMULACRA2),
            AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, 0), AOM_CODEC_OK);
  const aom_codec_cx_pkt_t *pkt;
  aom_codec_iter_t iter = nullptr;
  pkt = aom_codec_get_cx_data(&enc, &iter);
  ASSERT_NE(pkt, nullptr);
  ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
  pkt = aom_codec_get_cx_data(&enc, &iter);
  ASSERT_EQ(pkt, nullptr);

  // Flush the encoder.
  ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
  iter = nullptr;
  pkt = aom_codec_get_cx_data(&enc, &iter);
  ASSERT_EQ(pkt, nullptr);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// A test that reproduces bug aomedia:3534.
TEST(EncodeAPI, AllIntraAndNoRefLast) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
            AOM_CODEC_OK);

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, AOM_EFLAG_NO_REF_LAST),
            AOM_CODEC_OK);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Fills |img| (8-bit 4:2:0) with frame |frame_index| of a video that zooms in
// on a fixed picture of random 3x3 blocks: frame i shows the picture magnified
// by a factor of (32 + i) / 32, with the top-left corner fixed. Global motion
// can model the zoom between frames.
void FillZoomingFrame(aom_image_t *img, int frame_index) {
  // Small blocks give global motion estimation plenty of corners to track.
  constexpr int kBlockSize = 3;
  const int w = static_cast<int>(img->d_w);
  const int h = static_cast<int>(img->d_h);
  const int blocks_w = (w + kBlockSize - 1) / kBlockSize;
  const int blocks_h = (h + kBlockSize - 1) / kBlockSize;
  // One random value per block. ACMRandom uses a fixed seed, so every frame
  // gets the same picture.
  ::libaom_test::ACMRandom rnd;
  std::vector<uint8_t> blocks(blocks_w * blocks_h);
  for (uint8_t &block : blocks) block = rnd.Rand8();

  const int magnification = 32 + frame_index;  // In units of 1/32.
  for (int r = 0; r < h; ++r) {
    uint8_t *const row =
        img->planes[AOM_PLANE_Y] + r * img->stride[AOM_PLANE_Y];
    for (int c = 0; c < w; ++c) {
      // Pixel (c, r) of the frame shows pixel (x, y) of the picture.
      const int x = c * 32 / magnification;
      const int y = r * 32 / magnification;
      row[c] = blocks[(y / kBlockSize) * blocks_w + x / kBlockSize];
    }
  }
  const int uv_w = (w + 1) / 2;
  const int uv_h = (h + 1) / 2;
  for (int r = 0; r < uv_h; ++r) {
    memset(img->planes[AOM_PLANE_U] + r * img->stride[AOM_PLANE_U], 128, uv_w);
    memset(img->planes[AOM_PLANE_V] + r * img->stride[AOM_PLANE_V], 128, uv_w);
  }
}

// Encodes 5 frames of zooming content in good-quality mode with no lag and
// stores the compressed data in |data|. Before frame i is encoded,
// AV1E_SET_ENABLE_GLOBAL_MOTION is set to each value in
// enable_global_motion[i], in order. If |large_scale_tile_on_first_frame| is
// true, large_scale_tile is set to 1 for the first frame and to 0 after it.
void EncodeZoomingFrames(
    const std::vector<std::vector<int>> &enable_global_motion,
    std::vector<uint8_t> *data, bool large_scale_tile_on_first_frame = false) {
  constexpr int kNumFrames = 5;
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_w = 128;
  cfg.g_h = 128;
  cfg.g_lag_in_frames = 0;
  cfg.large_scale_tile = large_scale_tile_on_first_frame;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 5), AOM_CODEC_OK);

  aom_image_t *const image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(image, nullptr);
  data->clear();
  for (int i = 0; i < kNumFrames; ++i) {
    if (i == 1 && large_scale_tile_on_first_frame) {
      cfg.large_scale_tile = 0;
      ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
    }
    if (i < static_cast<int>(enable_global_motion.size())) {
      for (const int enable : enable_global_motion[i]) {
        ASSERT_EQ(
            aom_codec_control(&enc, AV1E_SET_ENABLE_GLOBAL_MOTION, enable),
            AOM_CODEC_OK);
      }
    }
    FillZoomingFrame(image, i);
    ASSERT_EQ(aom_codec_encode(&enc, image, i, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
      const uint8_t *const buf =
          static_cast<const uint8_t *>(pkt->data.frame.buf);
      data->insert(data->end(), buf, buf + pkt->data.frame.sz);
    }
  }
  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Global motion needs an image pyramid in every source and reference frame
// buffer, but pyramids are only allocated while global motion is enabled. So
// global motion can only be enabled before the first frame is passed to
// aom_codec_encode(); later requests to enable it are ignored. Such requests
// used to cause an assertion failure in av1_encode_frame() in debug builds and
// a crash in global motion search in release builds.
//
// The tests below compare the output of encoders that make the same sequence
// of control calls, so that the only difference is the global motion setting.

TEST(EncodeAPI, EnableGlobalMotionBeforeFirstFrame) {
  std::vector<uint8_t> on, off_on, off;
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames({ { 1, 1 } }, &on));
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames({ { 0, 1 } }, &off_on));
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames({ { 0, 0 } }, &off));
  // Global motion makes a difference for this content.
  EXPECT_NE(on, off);
  // Global motion can be enabled (again) before the first frame.
  EXPECT_EQ(off_on, on);
}

TEST(EncodeAPI, EnableGlobalMotionAfterFirstFrame) {
  std::vector<uint8_t> off, off_on;
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames({ { 0 }, { 0 } }, &off));
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames({ { 0 }, { 1 } }, &off_on));
  // The request to enable global motion after the first frame is ignored.
  EXPECT_EQ(off_on, off);
}

TEST(EncodeAPI, DisableGlobalMotionAfterFirstFrame) {
  std::vector<uint8_t> off, on_off;
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames({ { 0 }, { 0 } }, &off));
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames({ { 1 }, { 0 } }, &on_off));
  // Global motion can be disabled after the first frame. The first frame is a
  // key frame, which does not use global motion, so this is equivalent to
  // disabling global motion before the first frame.
  EXPECT_EQ(on_off, off);

  std::vector<uint8_t> on_off_off, on_off_on;
  ASSERT_NO_FATAL_FAILURE(
      EncodeZoomingFrames({ { 1 }, { 0 }, { 0 } }, &on_off_off));
  ASSERT_NO_FATAL_FAILURE(
      EncodeZoomingFrames({ { 1 }, { 0 }, { 1 } }, &on_off_on));
  // Once disabled, global motion cannot be enabled again.
  EXPECT_EQ(on_off_on, on_off_off);
}

// large_scale_tile = 1 forces global motion off, so setting large_scale_tile to
// 0 after the first frame implicitly requests global motion to be enabled. That
// request is ignored, too.
TEST(EncodeAPI, DisableLargeScaleTileAfterFirstFrame) {
  std::vector<uint8_t> on, off;
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames(
      { { 1 } }, &on, /*large_scale_tile_on_first_frame=*/true));
  ASSERT_NO_FATAL_FAILURE(EncodeZoomingFrames(
      { { 0 } }, &off, /*large_scale_tile_on_first_frame=*/true));
  EXPECT_EQ(on, off);
}
#endif  // !CONFIG_REALTIME_ONLY

TEST(EncodeAPI, PerFramePsnr) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  ASSERT_EQ(cfg.g_lag_in_frames, 0);

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  aom_enc_frame_flags_t psnr_flags = AOM_EFLAG_CALCULATE_PSNR;
  ASSERT_EQ(
      aom_codec_encode(&enc, image, /*pts=*/0, /*duration=*/1, psnr_flags),
      AOM_CODEC_OK);

  const aom_codec_cx_pkt_t *pkt;
  aom_codec_iter_t iter = nullptr;
  bool had_psnr = false;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_PSNR_PKT);
      had_psnr = true;
    }
  }
  EXPECT_TRUE(had_psnr);

  aom_enc_frame_flags_t no_psnr_flags = 0;
  ASSERT_EQ(
      aom_codec_encode(&enc, image, /*pts=*/1, /*duration=*/1, no_psnr_flags),
      AOM_CODEC_OK);

  iter = nullptr;
  had_psnr = false;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_PSNR_PKT);
      had_psnr = true;
    }
  }
#if CONFIG_INTERNAL_STATS
  // CONFIG_INTERNAL_STATS unconditionally generates PSNR.
  EXPECT_TRUE(had_psnr);
#else
  EXPECT_FALSE(had_psnr);
#endif  // CONFIG_INTERNAL_STATS

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if CONFIG_AV1_DECODER
using PsnrPkt = decltype(aom_codec_cx_pkt_t().data.psnr);

// Computes 8-bit I420 PSNR stats (total/Y/U/V) between two images of identical
// dimensions, matching the layout of aom_codec_cx_pkt_t::data.psnr.
PsnrPkt ComputeI420Psnr(const aom_image_t *img1, const aom_image_t *img2) {
  assert(img1->fmt == AOM_IMG_FMT_I420 && img2->fmt == AOM_IMG_FMT_I420);
  assert(img1->d_w == img2->d_w && img1->d_h == img2->d_h);

  PsnrPkt stats = {};
  for (int plane = 0; plane < 3; ++plane) {
    const int ss = plane ? 1 : 0;
    const unsigned int w = (img1->d_w + ss) >> ss;
    const unsigned int h = (img1->d_h + ss) >> ss;
    stats.samples[plane + 1] = w * h;
    stats.samples[0] += stats.samples[plane + 1];
    for (unsigned int y = 0; y < h; ++y) {
      const uint8_t *row1 = img1->planes[plane] + y * img1->stride[plane];
      const uint8_t *row2 = img2->planes[plane] + y * img2->stride[plane];
      for (unsigned int x = 0; x < w; ++x) {
        const int diff = static_cast<int>(row1[x]) - static_cast<int>(row2[x]);
        stats.sse[plane + 1] += static_cast<uint64_t>(diff * diff);
      }
    }
    stats.sse[0] += stats.sse[plane + 1];
  }
  constexpr double kMaxPsnr = 100.0;
  constexpr double kPeak = 255.0;
  for (int c = 0; c < 4; ++c) {
    if (stats.sse[c] == 0) {
      stats.psnr[c] = kMaxPsnr;
    } else {
      const double psnr = 10.0 * std::log10(stats.samples[c] * kPeak * kPeak /
                                            static_cast<double>(stats.sse[c]));
      stats.psnr[c] = std::min(psnr, kMaxPsnr);
    }
  }
  return stats;
}

TEST(EncodeAPI, PerFramePsnrNonRefTemporalLayer) {
  constexpr int kWidth = 320;
  constexpr int kHeight = 192;
  constexpr int kFrames = 4;
  aom_codec_iface_t *iface = aom_codec_av1_cx();

  struct TestConfig {
    int speed;
    int threads;
  };
  // Cover both realtime pick modes, CDEF pick methods, and loop-filter paths:
  // - speed 6, 1 thread: RD pick mode with search-based CDEF
  //   (CDEF_FAST_SEARCH_LVL4) and post-encode loopfilter_frame() in encoder.c.
  // - speed 10, 2 threads: non-RD pick mode with quantizer-based CDEF
  //   (CDEF_PICK_FROM_Q) and row-MT pipelined loop filtering
  //   (lpf_pipeline_mt_init()) in ethread.c.
  constexpr TestConfig kConfigs[] = {
    { /*speed=*/6, /*threads=*/1 },
    { /*speed=*/10, /*threads=*/2 },
  };

  for (const TestConfig &test_cfg : kConfigs) {
    SCOPED_TRACE(::testing::Message() << "speed=" << test_cfg.speed
                                      << " threads=" << test_cfg.threads);
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
              AOM_CODEC_OK);
    cfg.g_w = kWidth;
    cfg.g_h = kHeight;
    cfg.g_lag_in_frames = 0;
    cfg.g_threads = test_cfg.threads;
    cfg.rc_target_bitrate = 300;
    cfg.rc_end_usage = AOM_CBR;

    aom_codec_ctx_t enc;
    ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, test_cfg.speed),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, 1), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_CDEF, 1), AOM_CODEC_OK);

    aom_svc_params_t svc_params = {};
    svc_params.number_spatial_layers = 1;
    svc_params.number_temporal_layers = 2;
    svc_params.max_quantizers[0] = 56;
    svc_params.min_quantizers[0] = 10;
    svc_params.max_quantizers[1] = 56;
    svc_params.min_quantizers[1] = 10;
    svc_params.scaling_factor_num[0] = 1;
    svc_params.scaling_factor_den[0] = 1;
    svc_params.layer_target_bitrate[0] = cfg.rc_target_bitrate * 2 / 3;
    svc_params.layer_target_bitrate[1] = cfg.rc_target_bitrate;
    svc_params.framerate_factor[0] = 2;
    svc_params.framerate_factor[1] = 1;
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
              AOM_CODEC_OK);

    aom_codec_dec_cfg_t dec_cfg = {};
    dec_cfg.allow_lowbitdepth = 1;
    aom_codec_ctx_t dec;
    ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
              AOM_CODEC_OK);

    aom_image_t *img =
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
    ASSERT_NE(img, nullptr);

    for (int i = 0; i < kFrames; ++i) {
      FillPannedScreen(img, i * 5);

      aom_svc_layer_id_t layer_id = {};
      layer_id.spatial_layer_id = 0;
      layer_id.temporal_layer_id = i % 2;
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
                AOM_CODEC_OK);

      aom_svc_ref_frame_config_t ref_frame_config = {};
      // Odd frames (TL1) do not refresh any reference slot -> non-reference.
      ref_frame_config.refresh[0] = (i % 2 == 0) ? 1 : 0;
      ref_frame_config.reference[0] = 1;
      ref_frame_config.ref_idx[0] = 0;
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG,
                                  &ref_frame_config),
                AOM_CODEC_OK);

      ASSERT_EQ(aom_codec_encode(&enc, img, i, 1, AOM_EFLAG_CALCULATE_PSNR),
                AOM_CODEC_OK);

      const aom_image_t *decoded = nullptr;
      bool had_psnr = false;
      PsnrPkt psnr_pkt = {};
      aom_codec_iter_t iter = nullptr;
      while (const aom_codec_cx_pkt_t *pkt =
                 aom_codec_get_cx_data(&enc, &iter)) {
        if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
          ASSERT_EQ(aom_codec_decode(
                        &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                        pkt->data.frame.sz, nullptr),
                    AOM_CODEC_OK);
          aom_codec_iter_t dec_iter = nullptr;
          decoded = aom_codec_get_frame(&dec, &dec_iter);
        } else if (pkt->kind == AOM_CODEC_PSNR_PKT) {
          had_psnr = true;
          psnr_pkt = pkt->data.psnr;
        }
      }
      ASSERT_NE(decoded, nullptr);
      ASSERT_TRUE(had_psnr);

      const PsnrPkt expected = ComputeI420Psnr(img, decoded);
      for (int c = 0; c < 4; ++c) {
        EXPECT_EQ(psnr_pkt.samples[c], expected.samples[c])
            << "frame " << i << " component " << c;
        EXPECT_EQ(psnr_pkt.sse[c], expected.sse[c])
            << "frame " << i << " component " << c;
        EXPECT_NEAR(psnr_pkt.psnr[c], expected.psnr[c], 1e-6)
            << "frame " << i << " component " << c;
      }
    }

    aom_img_free(img);
    ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }
}
#endif  // CONFIG_AV1_DECODER

#if !CONFIG_REALTIME_ONLY
TEST(EncodeAPI, PerFramePsnrGoodQualityZeroLagInFrames) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  ASSERT_NE(cfg.g_lag_in_frames, 0);
  cfg.g_lag_in_frames = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  aom_enc_frame_flags_t psnr_flags = AOM_EFLAG_CALCULATE_PSNR;
  ASSERT_EQ(
      aom_codec_encode(&enc, image, /*pts=*/0, /*duration=*/1, psnr_flags),
      AOM_CODEC_OK);
  const aom_codec_cx_pkt_t *pkt;
  aom_codec_iter_t iter = nullptr;
  bool had_psnr = false;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_PSNR_PKT);
      had_psnr = true;
    }
  }
  EXPECT_TRUE(had_psnr);

  aom_enc_frame_flags_t no_psnr_flags = 0;
  ASSERT_EQ(
      aom_codec_encode(&enc, image, /*pts=*/1, /*duration=*/1, no_psnr_flags),
      AOM_CODEC_OK);
  iter = nullptr;
  had_psnr = false;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_PSNR_PKT);
      had_psnr = true;
    }
  }
#if CONFIG_INTERNAL_STATS
  // CONFIG_INTERNAL_STATS unconditionally generates PSNR.
  EXPECT_TRUE(had_psnr);
#else
  EXPECT_FALSE(had_psnr);
#endif  // CONFIG_INTERNAL_STATS
  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, PerFramePsnrNotSupportedWithLagInFrames) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  ASSERT_NE(cfg.g_lag_in_frames, 0);

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  aom_enc_frame_flags_t psnr_flags = AOM_EFLAG_CALCULATE_PSNR;
  ASSERT_EQ(
      aom_codec_encode(&enc, image, /*pts=*/0, /*duration=*/1, psnr_flags),
      AOM_CODEC_INCAPABLE);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // !CONFIG_REALTIME_ONLY

TEST(EncodeAPI, FreezeInternalState) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);
  cfg.g_w = 176;
  cfg.g_h = 144;
  cfg.rc_target_bitrate = 200;
  cfg.g_lag_in_frames = 0;  // Needed for single frame updates

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_PSNR),
            AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  // Encode Frame A (Keyframe)
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/0, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);

  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
    // Drain packets
  }

  std::vector<uint8_t> bitstream1;
  bool psnr1 = false;

  // Encode Frame B with freeze flag
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/1, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_FREEZE_INTERNAL_STATE |
                                 AOM_EFLAG_CALCULATE_PSNR),
            AOM_CODEC_OK);
  iter = nullptr;
  const aom_codec_cx_pkt_t *pkt;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      bitstream1.assign((uint8_t *)pkt->data.frame.buf,
                        (uint8_t *)pkt->data.frame.buf + pkt->data.frame.sz);
    } else if (pkt->kind == AOM_CODEC_PSNR_PKT) {
      psnr1 = true;
    }
  }
  EXPECT_TRUE(psnr1);
  EXPECT_FALSE(bitstream1.empty());

  std::vector<uint8_t> bitstream2;
  bool psnr2 = false;

  // Encode Frame B again without freeze flag
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/1, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_CALCULATE_PSNR),
            AOM_CODEC_OK);
  iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      bitstream2.assign((uint8_t *)pkt->data.frame.buf,
                        (uint8_t *)pkt->data.frame.buf + pkt->data.frame.sz);
    } else if (pkt->kind == AOM_CODEC_PSNR_PKT) {
      psnr2 = true;
    }
  }
  EXPECT_TRUE(psnr2);
  EXPECT_FALSE(bitstream2.empty());

  // Bitstreams should be identical
  EXPECT_EQ(bitstream1, bitstream2);

  // Encode one more frame for good measure.
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/2, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_OK);
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
    // Drain packets
  }

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, FreezeInternalStateSVC) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 176;
  cfg.g_h = 144;
  cfg.rc_target_bitrate = 300;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_PSNR),
            AOM_CODEC_OK);

  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 7), AOM_CODEC_OK);

  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 3;
  svc_params.number_temporal_layers = 1;
  for (int i = 0; i < 3; ++i) {
    svc_params.max_quantizers[i] = 56;
    svc_params.min_quantizers[i] = 10;
  }
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 4;
  svc_params.scaling_factor_num[1] = 1;
  svc_params.scaling_factor_den[1] = 2;
  svc_params.scaling_factor_num[2] = 1;
  svc_params.scaling_factor_den[2] = 1;
  svc_params.layer_target_bitrate[0] = cfg.rc_target_bitrate / 4;
  svc_params.layer_target_bitrate[1] = cfg.rc_target_bitrate / 2;
  svc_params.layer_target_bitrate[2] = cfg.rc_target_bitrate;
  svc_params.framerate_factor[0] = 1;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  aom_svc_layer_id_t layer_id = {};
  aom_svc_ref_frame_config_t ref_frame_config = {};

  // Encode SL0 - Keyframe
  layer_id.spatial_layer_id = 0;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/0, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);

  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
  }  // Drain

  // Encode SL1 - Delta Frame with Freeze
  layer_id.spatial_layer_id = 1;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  ref_frame_config.refresh[0] = 1;
  ref_frame_config.reference[0] = 1;
  ref_frame_config.ref_idx[0] = 0;
  ASSERT_EQ(
      aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_frame_config),
      AOM_CODEC_OK);

  std::vector<uint8_t> bitstream1;
  bool psnr1 = false;
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/1, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_FREEZE_INTERNAL_STATE |
                                 AOM_EFLAG_CALCULATE_PSNR),
            AOM_CODEC_OK);
  iter = nullptr;
  const aom_codec_cx_pkt_t *pkt;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      bitstream1.assign((uint8_t *)pkt->data.frame.buf,
                        (uint8_t *)pkt->data.frame.buf + pkt->data.frame.sz);
    } else if (pkt->kind == AOM_CODEC_PSNR_PKT) {
      psnr1 = true;
    }
  }
  EXPECT_TRUE(psnr1);
  EXPECT_FALSE(bitstream1.empty());

  // Encode SL1 - Delta Frame again without Freeze
  std::vector<uint8_t> bitstream2;
  bool psnr2 = false;
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/1, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_CALCULATE_PSNR),
            AOM_CODEC_OK);
  iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      bitstream2.assign((uint8_t *)pkt->data.frame.buf,
                        (uint8_t *)pkt->data.frame.buf + pkt->data.frame.sz);
    } else if (pkt->kind == AOM_CODEC_PSNR_PKT) {
      psnr2 = true;
    }
  }
  EXPECT_TRUE(psnr2);
  EXPECT_FALSE(bitstream2.empty());

  EXPECT_EQ(bitstream1, bitstream2);

  // Encode one more frame for good measure.
  layer_id.spatial_layer_id = 0;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  ref_frame_config.refresh[0] = 1;
  ref_frame_config.reference[0] = 1;
  ref_frame_config.ref_idx[0] = 0;
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/2, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_OK);
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
    // Drain packets
  }

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Regression test for b/596461545: stale svc->skip_mvsearch_* when cpu-used
// transitions from non-RD (>= 7) to RD (<= 6) on spatial SVC.
// av1_scale_references() must still scale lower-resolution spatial references
// on the RD path so motion search does not read out of bounds.
TEST(EncodeAPI, SvcSpeedChangeIssue596461545) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  const unsigned int kWidth = 640;
  const unsigned int kHeight = 360;
  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, /*align=*/1);
  ASSERT_NE(image, nullptr);
  FillImageRandom(image);

  auto run_encode = [&](aom_codec_ctx_t *enc, int sid, int tid,
                        const aom_svc_ref_frame_config_t &ref_cfg, int speed,
                        aom_codec_pts_t pts, aom_enc_frame_flags_t flags) {
    aom_svc_layer_id_t layer_id = {};
    layer_id.spatial_layer_id = sid;
    layer_id.temporal_layer_id = tid;
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_encode(enc, image, pts, /*duration=*/3000, flags),
              AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_cx_data(enc, &iter) != nullptr) {
    }
  };

  auto init_l2t2 = [&](aom_codec_ctx_t *enc) {
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
              AOM_CODEC_OK);
    cfg.g_w = kWidth;
    cfg.g_h = kHeight;
    cfg.g_threads = 4;
    cfg.g_timebase.num = 1;
    cfg.g_timebase.den = 90000;
    cfg.rc_target_bitrate = 600;
    cfg.g_lag_in_frames = 0;
    cfg.rc_end_usage = AOM_CBR;
    cfg.kf_mode = AOM_KF_DISABLED;
    cfg.rc_min_quantizer = 10;
    cfg.rc_max_quantizer = 56;
    ASSERT_EQ(aom_codec_enc_init(enc, iface, &cfg, AOM_CODEC_USE_PSNR),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_ROW_MT, 1), AOM_CODEC_OK);

    aom_svc_params_t svc_params = {};
    svc_params.number_spatial_layers = 2;
    svc_params.number_temporal_layers = 2;
    for (int i = 0; i < 4; ++i) {
      svc_params.min_quantizers[i] = 10;
      svc_params.max_quantizers[i] = 56;
    }
    svc_params.framerate_factor[0] = 2;
    svc_params.framerate_factor[1] = 1;
    svc_params.scaling_factor_num[0] = 1;
    svc_params.scaling_factor_den[0] = 2;
    svc_params.scaling_factor_num[1] = 1;
    svc_params.scaling_factor_den[1] = 1;
    svc_params.layer_target_bitrate[0] = 120;
    svc_params.layer_target_bitrate[1] = 200;
    svc_params.layer_target_bitrate[2] = 240;
    svc_params.layer_target_bitrate[3] = 400;
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_SVC_PARAMS, &svc_params),
              AOM_CODEC_OK);
  };

  aom_svc_ref_frame_config_t ref_s0_kf = {};
  ref_s0_kf.refresh[0] = 1;

  aom_svc_ref_frame_config_t ref_s1_from_s0 = {};
  ref_s1_from_s0.ref_idx[0] = 0;
  ref_s1_from_s0.reference[0] = 1;
  ref_s1_from_s0.ref_idx[3] = 1;
  ref_s1_from_s0.refresh[1] = 1;

  // Frozen speed-7 probe followed by speed-6 encode on S1.
  {
    aom_codec_ctx_t enc;
    ASSERT_NO_FATAL_FAILURE(init_l2t2(&enc));
    ASSERT_NO_FATAL_FAILURE(run_encode(&enc, 0, 0, ref_s0_kf, /*speed=*/5,
                                       /*pts=*/0, AOM_EFLAG_FORCE_KF));
    ASSERT_NO_FATAL_FAILURE(
        run_encode(&enc, 1, 0, ref_s1_from_s0, /*speed=*/7, /*pts=*/0,
                   AOM_EFLAG_FREEZE_INTERNAL_STATE | AOM_EFLAG_CALCULATE_PSNR));
    ASSERT_NO_FATAL_FAILURE(run_encode(&enc, 1, 0, ref_s1_from_s0, /*speed=*/6,
                                       /*pts=*/0, AOM_EFLAG_CALCULATE_PSNR));
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }

  // Cross-layer speed change without freeze (S0 @ speed 7, S1 @ speed 6).
  {
    aom_codec_ctx_t enc;
    ASSERT_NO_FATAL_FAILURE(init_l2t2(&enc));
    ASSERT_NO_FATAL_FAILURE(run_encode(&enc, 0, 0, ref_s0_kf, /*speed=*/7,
                                       /*pts=*/0, AOM_EFLAG_FORCE_KF));
    ASSERT_NO_FATAL_FAILURE(
        run_encode(&enc, 1, 0, ref_s1_from_s0, /*speed=*/6, /*pts=*/0, 0));
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }

  aom_img_free(image);
}

TEST(EncodeAPI, FreezeInternalStateTemporalLayers) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 176;
  cfg.g_h = 144;
  cfg.rc_target_bitrate = 300;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_PSNR),
            AOM_CODEC_OK);

  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 7), AOM_CODEC_OK);

  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 1;
  svc_params.number_temporal_layers = 2;
  svc_params.max_quantizers[0] = 56;
  svc_params.min_quantizers[0] = 10;
  svc_params.max_quantizers[1] = 56;
  svc_params.min_quantizers[1] = 10;
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 1;
  svc_params.layer_target_bitrate[0] = cfg.rc_target_bitrate * 2 / 3;
  svc_params.layer_target_bitrate[1] = cfg.rc_target_bitrate;
  svc_params.framerate_factor[0] = 1;
  svc_params.framerate_factor[1] = 2;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  aom_svc_layer_id_t layer_id = {};
  aom_svc_ref_frame_config_t ref_frame_config = {};

  // Encode a Keyframe.
  layer_id.spatial_layer_id = 0;
  layer_id.temporal_layer_id = 0;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/0, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);

  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
  }  // Drain

  // Encode a TL1 - Delta Frame
  layer_id.temporal_layer_id = 1;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  ref_frame_config.refresh[0] = 0;
  ref_frame_config.reference[0] = 1;
  ref_frame_config.ref_idx[0] = 0;
  ASSERT_EQ(
      aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_frame_config),
      AOM_CODEC_OK);

  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/1, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_OK);

  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
  }  // Drain

  // Encode a TL0 - Delta Frame, with frozen state.
  layer_id.temporal_layer_id = 0;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  ref_frame_config.refresh[0] = 1;
  ref_frame_config.reference[0] = 1;
  ref_frame_config.ref_idx[0] = 0;

  std::vector<uint8_t> bitstream1;
  bool psnr1 = false;
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/2, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_FREEZE_INTERNAL_STATE |
                                 AOM_EFLAG_CALCULATE_PSNR),
            AOM_CODEC_OK);
  iter = nullptr;
  const aom_codec_cx_pkt_t *pkt;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      bitstream1.assign((uint8_t *)pkt->data.frame.buf,
                        (uint8_t *)pkt->data.frame.buf + pkt->data.frame.sz);
    } else if (pkt->kind == AOM_CODEC_PSNR_PKT) {
      psnr1 = true;
    }
  }
  EXPECT_TRUE(psnr1);
  EXPECT_FALSE(bitstream1.empty());

  // Encode TL1 - Delta Frame again without frozen state.
  std::vector<uint8_t> bitstream2;
  bool psnr2 = false;
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/2, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_CALCULATE_PSNR),
            AOM_CODEC_OK);
  iter = nullptr;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      bitstream2.assign((uint8_t *)pkt->data.frame.buf,
                        (uint8_t *)pkt->data.frame.buf + pkt->data.frame.sz);
    } else if (pkt->kind == AOM_CODEC_PSNR_PKT) {
      psnr2 = true;
    }
  }
  EXPECT_TRUE(psnr2);
  EXPECT_FALSE(bitstream2.empty());

  EXPECT_EQ(bitstream1, bitstream2);

  // Encode one more frame for good measure.
  layer_id.temporal_layer_id = 1;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  ref_frame_config.refresh[0] = 0;
  ref_frame_config.reference[0] = 1;
  ref_frame_config.ref_idx[0] = 0;
  ASSERT_EQ(aom_codec_encode(&enc, image, /*pts=*/3, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_OK);
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
    // Drain packets
  }

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, FreezeInternalStateNotAllowedWithNonZeroLag) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);
  cfg.g_w = 176;
  cfg.g_h = 144;
  cfg.rc_target_bitrate = 200;
  cfg.g_lag_in_frames =
      1;  // Not supported with AOM_EFLAG_FREEZE_INTERNAL_STATE.

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *image = CreateGrayImage(AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h);
  ASSERT_NE(image, nullptr);

  ASSERT_EQ(aom_codec_encode(
                &enc, image, /*pts=*/0, /*duration=*/1,
                /*flags=*/AOM_EFLAG_FREEZE_INTERNAL_STATE | AOM_EFLAG_FORCE_KF),
            AOM_CODEC_INCAPABLE);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if !CONFIG_REALTIME_ONLY
// This test is based on the issue:449376308. The segfault in
// av1_update_layer_context_change_config() is triggered
// by doing svc with nonzero lag_in_frames and good_quality usage.
// Note good_quality mode is needed because for realtime mode lag_in_frames
// is forced to 0 in set_encoder_config() .
TEST(EncodeAPI, Issue449376308) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_w = 320;
  cfg.g_h = 240;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 30;
  cfg.rc_target_bitrate = 1000;
  cfg.g_lag_in_frames = 25;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  // AV1E_SET_SVC_PARAMS
  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 3;
  svc_params.number_temporal_layers = 2;
  for (int i = 0; i < AOM_MAX_LAYERS; i++) {
    svc_params.max_quantizers[i] = 30;
    svc_params.min_quantizers[i] = 0;
    svc_params.layer_target_bitrate[i] = 1000;
  }
  for (int i = 0; i < AOM_MAX_SS_LAYERS; i++) {
    svc_params.scaling_factor_num[i] = 1;
    svc_params.scaling_factor_den[i] = 1;
  }
  for (int i = 0; i < AOM_MAX_TS_LAYERS; i++) {
    svc_params.framerate_factor[i] = 1;
  }
  // set_svc_params should fail since lag_in_frames > 0.
  EXPECT_NE(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif

// This test is based on the issue:449341177. The issue occurs in the
// codec_destroy after invalid params (quantizer out of range) are passed
// to the set_svc_params control. The issue can occur for realtime mode
// with lag_in_frames = 0.
TEST(EncodeAPI, Issue449341177) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 320;
  cfg.g_h = 240;
  cfg.rc_target_bitrate = 500;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 30;
  cfg.rc_end_usage = AOM_CBR;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  // AV1E_SET_SVC_PARAMS
  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 3;
  svc_params.number_temporal_layers = 2;
  for (int i = 0; i < AOM_MAX_LAYERS; i++) {
    // Set quantizer out of range.
    svc_params.max_quantizers[i] = 80;
    svc_params.min_quantizers[i] = 0;
    svc_params.layer_target_bitrate[i] = 1000;
  }
  for (int i = 0; i < AOM_MAX_SS_LAYERS; i++) {
    svc_params.scaling_factor_num[i] = 1;
    svc_params.scaling_factor_den[i] = 1;
  }
  for (int i = 0; i < AOM_MAX_TS_LAYERS; i++) {
    svc_params.framerate_factor[i] = 1;
  }
  // set_svc_params should fail because svc_params.max_quantizer[i] is set out
  // of range.
  EXPECT_NE(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// This test is based on the issue:471095598. For profile 2 444 12 bit,
// assert is triggered on first frame in intra_mode_search.c, the function
// av1_count_colors_highbd, for good quality mode.
// Disabled until the assert issue is fixed.
TEST(EncodeAPI, DISABLED_Issue471095598) {
  aom_codec_iface_t *encoder_iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(
      aom_codec_enc_config_default(encoder_iface, &cfg, AOM_USAGE_GOOD_QUALITY),
      AOM_CODEC_OK);
  cfg.g_profile = 2;
  cfg.g_bit_depth = AOM_BITS_12;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t encoder;
  ASSERT_EQ(aom_codec_enc_init(&encoder, encoder_iface, &cfg,
                               AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  aom_image_t *img = CreateGrayImage(AOM_IMG_FMT_I44416, cfg.g_w, cfg.g_h);
  ASSERT_EQ(aom_codec_encode(&encoder, img, 0, 1, 0), AOM_CODEC_OK);
  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&encoder), AOM_CODEC_OK);
}

#if !CONFIG_REALTIME_ONLY
class GetGopInfoTest : public ::libaom_test::EncoderTest,
                       public ::testing::Test {
 protected:
  GetGopInfoTest() : EncoderTest(&::libaom_test::kAV1) {}
  ~GetGopInfoTest() override = default;

  void SetUp() override {
    InitializeConfig(::libaom_test::kTwoPassGood);
    cfg_.g_w = 176;
    cfg_.g_h = 144;
    cfg_.rc_target_bitrate = 200;
    cfg_.g_lag_in_frames = 25;
    cfg_.g_limit = kFrameLimit;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource *video,
                          ::libaom_test::Encoder *encoder) override {
    if (video->frame() == 0) {
      encoder->Control(AOME_SET_CPUUSED, 3);
    }
  }

  void PostEncodeFrameHook(::libaom_test::Encoder *encoder) override {
    if (cfg_.g_pass == AOM_RC_FIRST_PASS) return;
    encoder->Control(AV1E_GET_GOP_INFO, &gop_info_);
  }

  void FramePktHook(const aom_codec_cx_pkt_t * /*pkt*/) override {
    // This is verified here (not in PostEncodeFrameHook) because
    // PostEncodeFrameHook is also called when encoder is reading frames into
    // lookahead buffer, when GOP structure hasn't been determined.
    ASSERT_GT(gop_info_.gop_size, 0);
  }

  aom_gop_info_t gop_info_;
  static constexpr int kFrameLimit = 10;
};

TEST_F(GetGopInfoTest, GetGopInfo) {
  ::libaom_test::RandomVideoSource video;
  video.SetSize(cfg_.g_w, cfg_.g_h);
  video.set_limit(kFrameLimit);
  ASSERT_NO_FATAL_FAILURE(RunLoop(&video));
}
#endif  // !CONFIG_REALTIME_ONLY

TEST(EncodeAPI, SizeAlignOverflow) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 16;
  cfg.g_h = 16;
  cfg.g_threads = 1;
  cfg.g_lag_in_frames = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  // Bug aomdiea:480978101: size_align=32 causes w,h=32 while d_w,d_h=16
  // This mismatch causes buffer overflow in av1_copy_and_extend_frame()
  // if the fix is not present.
  aom_image_t *img =
      aom_img_alloc_with_border(NULL, AOM_IMG_FMT_NV12, /*d_w=*/16, /*d_h=*/16,
                                /*align=*/32,
                                /*size_align=*/32,
                                /*border=*/15);
  ASSERT_NE(img, nullptr);
  memset(img->img_data, 128, img->sz);

  // Should not crash with heap-buffer-overflow
  EXPECT_EQ(aom_codec_encode(&enc, img, /*pts=*/0, /*duration=*/1, /*flags=*/0),
            AOM_CODEC_OK);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, DynamicSvcAq0Issue499606109) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  // Init at 1920x1080.
  cfg.g_w = 1920;
  cfg.g_h = 1080;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 30;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_target_bitrate = 2000;
  cfg.g_lag_in_frames = 0;
  cfg.g_error_resilient = 1;
  cfg.g_threads = 1;
  cfg.kf_max_dist = 3000;
  cfg.kf_min_dist = 3000;
  cfg.rc_dropframe_thresh = 30;

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(
      aom_codec_control(&codec, AV1E_SET_MAX_CONSEC_FRAME_DROP_MS_CBR, 34),
      AOM_CODEC_OK);

  // Phase 0: shrink to 640x360, 2 SLs. Frame 0 allocates
  // source_last_TL0 at 640x360 (small buffer).
  cfg.g_w = 640;
  cfg.g_h = 360;
  cfg.rc_target_bitrate = 500;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);
  {
    const int num[] = { 1, 1 }, den[] = { 1, 1 }, br[] = { 200, 300 };
    SetSvc(&codec, 2, num, den, br);
  }
  aom_codec_pts_t pts = 0;
  aom_image_t *raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 640, 360, 1);
  ASSERT_NE(raw, nullptr);
  for (int f = 0; f < 3; ++f) {
    for (int sl = 0; sl < 2; ++sl) {
      aom_svc_layer_id_t lid = { sl, 0 };
      ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &lid),
                AOM_CODEC_OK);
      FillImage(raw, static_cast<uint8_t>(128 + f));
      EncodeOne(&codec, raw, pts++);
    }
  }
  aom_img_free(raw);

  // Phase 1: grow to 1920x1080, 3 SLs. SL2 encoding sets
  // mi_cols_full_resoln = 480, mi_rows_full_resoln = 270.
  cfg.g_w = 1920;
  cfg.g_h = 1080;
  cfg.rc_target_bitrate = 2000;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);
  {
    const int num[] = { 1, 2, 1 }, den[] = { 3, 3, 1 },
              br[] = { 200, 500, 1300 };
    SetSvc(&codec, 3, num, den, br);
  }
  raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 1920, 1080, 1);
  ASSERT_NE(raw, nullptr);
  for (int f = 0; f < 3; ++f) {
    for (int sl = 0; sl < 3; ++sl) {
      aom_svc_layer_id_t lid = { sl, 0 };
      ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &lid),
                AOM_CODEC_OK);
      FillImage(raw, static_cast<uint8_t>(64 + f));
      EncodeOne(&codec, raw, pts++);
    }
  }
  aom_img_free(raw);

  // Phase 2: back to 640x360, 2 SLs. Encode SL0 only with mi_cols
  // stays stale. Very low SL0 bitrate forces a frame drop.
  // After the drop, next SL0 gets last_source = source_last_TL0
  // (640x360 small buffer). SAD loop overruns it with OOB. */
  cfg.g_w = 640;
  cfg.g_h = 360;
  cfg.rc_target_bitrate = 500;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);
  {
    const int num[] = { 1, 1 }, den[] = { 1, 1 }, br[] = { 1, 499 };
    SetSvc(&codec, 2, num, den, br);
  }
  raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 640, 360, 1);
  ASSERT_NE(raw, nullptr);
  for (int f = 0; f < 20; ++f) {
    aom_svc_layer_id_t lid = { 0, 0 };
    ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &lid),
              AOM_CODEC_OK);
    FillImage(raw, static_cast<uint8_t>((f % 2 == 0) ? 16 : 235));
    EncodeOne(&codec, raw, pts++);
  }

  aom_img_free(raw);
  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

TEST(EncodeAPI, DynamicSvcAq3Issue499606109) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  // Init at 1920x1080.
  cfg.g_w = 1920;
  cfg.g_h = 1080;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 30;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_target_bitrate = 2000;
  cfg.g_lag_in_frames = 0;
  cfg.g_error_resilient = 1;
  cfg.g_threads = 1;
  cfg.kf_max_dist = 3000;
  cfg.kf_min_dist = 3000;
  cfg.rc_dropframe_thresh = 30;

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(
      aom_codec_control(&codec, AV1E_SET_MAX_CONSEC_FRAME_DROP_MS_CBR, 34),
      AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);

  // Phase 0: shrink to 640x360, 2 SLs. Frame 0 allocates
  // source_last_TL0 at 640x360 (small buffer).
  cfg.g_w = 640;
  cfg.g_h = 360;
  cfg.rc_target_bitrate = 500;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);
  {
    const int num[] = { 1, 1 }, den[] = { 1, 1 }, br[] = { 200, 300 };
    SetSvc(&codec, 2, num, den, br);
  }
  aom_codec_pts_t pts = 0;
  aom_image_t *raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 640, 360, 1);
  ASSERT_NE(raw, nullptr);
  for (int f = 0; f < 3; ++f) {
    for (int sl = 0; sl < 2; ++sl) {
      aom_svc_layer_id_t lid = { sl, 0 };
      ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &lid),
                AOM_CODEC_OK);
      FillImage(raw, static_cast<uint8_t>(128 + f));
      EncodeOne(&codec, raw, pts++);
    }
  }
  aom_img_free(raw);

  // Phase 1: grow to 1920x1080, 3 SLs. SL2 encoding sets
  // mi_cols_full_resoln = 480, mi_rows_full_resoln = 270.
  cfg.g_w = 1920;
  cfg.g_h = 1080;
  cfg.rc_target_bitrate = 2000;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);
  {
    const int num[] = { 1, 2, 1 }, den[] = { 3, 3, 1 },
              br[] = { 200, 500, 1300 };
    SetSvc(&codec, 3, num, den, br);
  }
  raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 1920, 1080, 1);
  ASSERT_NE(raw, nullptr);
  for (int f = 0; f < 3; ++f) {
    for (int sl = 0; sl < 3; ++sl) {
      aom_svc_layer_id_t lid = { sl, 0 };
      ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &lid),
                AOM_CODEC_OK);
      FillImage(raw, static_cast<uint8_t>(64 + f));
      EncodeOne(&codec, raw, pts++);
    }
  }
  aom_img_free(raw);

  // Phase 2: back to 640x360, 2 SLs. Encode SL0 only with mi_cols
  // stays stale. Very low SL0 bitrate forces a frame drop.
  // After the drop, next SL0 gets last_source = source_last_TL0
  // (640x360 small buffer). SAD loop overruns it with OOB. */
  cfg.g_w = 640;
  cfg.g_h = 360;
  cfg.rc_target_bitrate = 500;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);
  {
    const int num[] = { 1, 1 }, den[] = { 1, 1 }, br[] = { 1, 499 };
    SetSvc(&codec, 2, num, den, br);
  }
  raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 640, 360, 1);
  ASSERT_NE(raw, nullptr);
  for (int f = 0; f < 20; ++f) {
    aom_svc_layer_id_t lid = { 0, 0 };
    ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &lid),
              AOM_CODEC_OK);
    FillImage(raw, static_cast<uint8_t>((f % 2 == 0) ? 16 : 235));
    EncodeOne(&codec, raw, pts++);
  }

  aom_img_free(raw);
  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

TEST(EncodeAPI, DynamicSvcTemporalIssue502735235) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  // Init at 256x512.
  cfg.g_w = 256;
  cfg.g_h = 512;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 30;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_target_bitrate = 1000;
  cfg.g_lag_in_frames = 0;

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  // AV1E_SET_SVC_PARAMS
  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 1;
  svc_params.number_temporal_layers = 2;
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 1;
  svc_params.framerate_factor[0] = 2;
  svc_params.framerate_factor[1] = 1;
  svc_params.max_quantizers[0] = 56;
  svc_params.min_quantizers[0] = 10;
  svc_params.max_quantizers[1] = 56;
  svc_params.min_quantizers[1] = 10;
  svc_params.layer_target_bitrate[0] = cfg.rc_target_bitrate * 60 / 100;
  svc_params.layer_target_bitrate[1] = cfg.rc_target_bitrate;
  EXPECT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);

  // Encode at 256x512. TL0.
  aom_svc_layer_id_t layer_id = {};
  layer_id.spatial_layer_id = 0;
  layer_id.temporal_layer_id = 0;
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  aom_image_t *raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 256, 512, 1);
  ASSERT_NE(raw, nullptr);
  FillImage(raw, 128);
  ASSERT_EQ(aom_codec_encode(&codec, raw, /*pts=*/0, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_OK);
  aom_img_free(raw);

  // Encode at 256x64 TL1, twice, set keyframe on first one, delta
  // on second.
  cfg.g_w = 256;
  cfg.g_h = 64;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);
  layer_id.spatial_layer_id = 0;
  layer_id.temporal_layer_id = 1;
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 256, 64, 1);
  ASSERT_NE(raw, nullptr);
  FillImage(raw, 128);
  ASSERT_EQ(aom_codec_encode(&codec, raw, /*pts=*/1, /*duration=*/1,
                             /*flags=*/AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&codec, raw, /*pts=*/2, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_OK);
  aom_img_free(raw);

  // Encode TL0 back at original resolution 256x512.
  cfg.g_w = 256;
  cfg.g_h = 512;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);
  layer_id.spatial_layer_id = 0;
  layer_id.temporal_layer_id = 0;
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 256, 512, 1);
  ASSERT_NE(raw, nullptr);
  FillImage(raw, 128);
  ASSERT_EQ(aom_codec_encode(&codec, raw, /*pts=*/3, /*duration=*/1,
                             /*flags=*/0),
            AOM_CODEC_OK);
  aom_img_free(raw);

  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

TEST(EncodeAPI, Buganizer503197490) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 640;
  cfg.g_h = 360;
  cfg.g_timebase.num = 570;
  cfg.g_timebase.den = 30;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_target_bitrate = 1728882;  // 1728882000 bits/s

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

#if !CONFIG_REALTIME_ONLY
TEST(EncodeAPI, Buganizer504317456) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);

  cfg.g_w = 640;
  cfg.g_h = 360;
  cfg.g_lag_in_frames = 1;
  cfg.g_error_resilient = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 640, 360, 1);
  FillImage(img, 128);
  ASSERT_NE(img, nullptr);

  struct Frame {
    int64_t pts;
    unsigned long duration;
    aom_enc_frame_flags_t flags;
  } frames[] = { { 0, 2, 0 },
                 { 1075, 9, AOM_EFLAG_NO_UPD_LAST | AOM_EFLAG_NO_UPD_GF },
                 { 2099, 6, AOM_EFLAG_FORCE_KF },
                 { 3035, 5, AOM_EFLAG_NO_UPD_LAST | AOM_EFLAG_FORCE_KF } };

  for (const auto &f : frames) {
    ASSERT_EQ(aom_codec_encode(&enc, img, f.pts, f.duration, f.flags),
              AOM_CODEC_OK);
  }

  // Add 10+ additional frames to extend overflow and cause crash on destruction
  for (int i = 0; i < 15; ++i) {
    int64_t pts = 4000 + i * 100;
    aom_enc_frame_flags_t flags = (i % 3 == 0) ? AOM_EFLAG_FORCE_KF : 0;
    ASSERT_EQ(aom_codec_encode(&enc, img, pts, 5, flags), AOM_CODEC_OK);
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Turning resize mode off mid-stream shrinks the frame border, so the new
// frames have a smaller stride than the reference frames coded before the
// change. The first pass (LAP) must use each reference frame's own stride, and
// TPL must skip references whose dimensions differ from the current frame and
// handle same-size references whose border/stride changed mid-stream.
TEST(EncodeAPI, ResizeModeOffMidStreamChangesBorder) {
  auto run_resize_case = [](unsigned int width, unsigned int height,
                            int cpu_used, unsigned int lag_in_frames,
                            int num_frames, unsigned int init_resize_mode,
                            int toggle_on_frame, int toggle_off_frame) {
    aom_codec_iface_t *iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
              AOM_CODEC_OK);
    cfg.g_w = width;
    cfg.g_h = height;
    cfg.g_lag_in_frames = lag_in_frames;
    cfg.g_threads = 1;
    cfg.rc_end_usage = AOM_Q;
    cfg.rc_resize_mode = init_resize_mode;
    if (init_resize_mode != 0) {
      cfg.rc_resize_denominator = 16;
      cfg.rc_resize_kf_denominator = 16;
    }
    aom_codec_ctx_t enc;
    ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, cpu_used),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, 40), AOM_CODEC_OK);

    std::vector<unsigned char> buf(cfg.g_w * cfg.g_h * 3 / 2);
    aom_image_t img;
    ASSERT_EQ(&img, aom_img_wrap(&img, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1,
                                 buf.data()));
    int frames_out = 0;
    auto drain_packets = [&]() {
      aom_codec_iter_t iter = nullptr;
      const aom_codec_cx_pkt_t *pkt;
      while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
        if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) ++frames_out;
      }
    };
    for (int f = 0; f < num_frames; ++f) {
      aom_enc_frame_flags_t flags = 0;
      if (f == toggle_on_frame) {
        cfg.rc_resize_mode = 1;  // RESIZE_FIXED
        cfg.rc_resize_denominator = 16;
        cfg.rc_resize_kf_denominator = 8;
        ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
        flags = AOM_EFLAG_FORCE_KF;
      } else if (f == toggle_off_frame) {
        cfg.rc_resize_mode = 0;  // RESIZE_NONE
        ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
      }
      // A moving pattern, so that the motion searches look around.
      for (unsigned int y = 0; y < cfg.g_h; ++y) {
        for (unsigned int x = 0; x < cfg.g_w; ++x) {
          buf[y * cfg.g_w + x] =
              static_cast<unsigned char>(((x + 2 * f) * 7) ^ ((y + f) * 13));
        }
      }
      memset(buf.data() + cfg.g_w * cfg.g_h, 128,
             buf.size() - cfg.g_w * cfg.g_h);
      ASSERT_EQ(aom_codec_encode(&enc, &img, f, 1, flags), AOM_CODEC_OK);
      drain_packets();
    }
    for (;;) {
      ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
      const int prev = frames_out;
      drain_packets();
      if (frames_out == prev) break;
    }
    EXPECT_EQ(frames_out, num_frames);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  };

  // 1. Turning resize off mid-stream: tests first-pass per-ref stride handling.
  run_resize_case(/*width=*/128, /*height=*/96, /*cpu_used=*/6,
                  /*lag_in_frames=*/19, /*num_frames=*/45,
                  /*init_resize_mode=*/1, /*toggle_on_frame=*/-1,
                  /*toggle_off_frame=*/22);
  // 2. Tall frame turning resize off: exercises TPL skipping half-resolution
  // references where y_height + border < cm->height.
  run_resize_case(/*width=*/16, /*height=*/2400, /*cpu_used=*/6,
                  /*lag_in_frames=*/6, /*num_frames=*/20,
                  /*init_resize_mode=*/1, /*toggle_on_frame=*/-1,
                  /*toggle_off_frame=*/8);
  // 3. Same-size border toggle (0 -> 1 with full-res KF -> 0): exercises TPL
  // av1_get_search_site_config() when a same-size ref's stride matches neither
  // SS_CFG_SRC nor SS_CFG_LOOKAHEAD.
  run_resize_case(/*width=*/64, /*height=*/64, /*cpu_used=*/6,
                  /*lag_in_frames=*/6, /*num_frames=*/24,
                  /*init_resize_mode=*/0, /*toggle_on_frame=*/8,
                  /*toggle_off_frame=*/16);
}
#endif  // !CONFIG_REALTIME_ONLY

// With internal resizing the reference frames are smaller than the configured
// frame size, so a configured-size image does not match them and must be
// rejected by AV1_SET_REFERENCE and AV1_COPY_REFERENCE.
TEST(EncodeAPI, SetReferenceRejectsMismatchedSize) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 1280;
  cfg.g_h = 720;
  cfg.g_lag_in_frames = 0;
  cfg.rc_resize_mode = 1;  // RESIZE_FIXED
  cfg.rc_resize_denominator = 16;
  cfg.rc_resize_kf_denominator = 16;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(img, nullptr);
  FillImage(img, 128);
  ASSERT_EQ(aom_codec_encode(&enc, img, 0, 1, 0), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
  }

  av1_ref_frame_t ref;
  ref.idx = 0;
  ref.use_external_ref = 0;
  ref.img = *img;
  EXPECT_EQ(aom_codec_control(&enc, AV1_SET_REFERENCE, &ref), AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&enc, AV1_COPY_REFERENCE, &ref), AOM_CODEC_ERROR);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// AV1_COPY_REFERENCE copies into the caller's image, which has no border
// around its planes even when its stride is larger than its width.
TEST(EncodeAPI, CopyReferenceToImageWithWideStride) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 1288;
  cfg.g_h = 720;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  // A stride alignment of 64 gives a stride of 1344 for a width of 1288.
  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 64);
  ASSERT_NE(img, nullptr);
  FillImage(img, 128);
  ASSERT_EQ(aom_codec_encode(&enc, img, 0, 1, 0), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
  }

  av1_ref_frame_t ref;
  ref.idx = 0;
  ref.use_external_ref = 0;
  ref.img = *img;
  EXPECT_EQ(aom_codec_control(&enc, AV1_COPY_REFERENCE, &ref), AOM_CODEC_OK);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if CONFIG_AV1_DECODER
// Decoder AV1_COPY_REFERENCE must not extend borders past a small allocated
// border, must copy the active pixels accurately, and must reject non-planar
// formats such as NV12.
TEST(EncodeAPI, DecoderCopyReferenceBorderAndPixels) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *src =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32);
  ASSERT_NE(src, nullptr);
  for (int p = 0; p < 3; ++p) {
    const int h = p == 0 ? kHeight : kHeight / 2;
    const int w = p == 0 ? kWidth : kWidth / 2;
    for (int r = 0; r < h; ++r) {
      uint8_t *row = src->planes[p] + r * src->stride[p];
      for (int c = 0; c < w; ++c) {
        row[c] = static_cast<uint8_t>((r * 7 + c * 13 + p * 41) & 0xff);
      }
    }
  }
  ASSERT_EQ(aom_codec_encode(&enc, src, 0, 1, 0), AOM_CODEC_OK);

  // Decode to 8-bit buffers even when FORCE_HIGHBITDEPTH_DECODING is on.
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
  }
  aom_codec_iter_t dec_iter = nullptr;
  ASSERT_NE(aom_codec_get_frame(&dec, &dec_iter), nullptr);

  // Stride alignment 32 with border 1 produces stride 96, which would trick
  // stride-only border estimation into extending 16 pixels past the 1-pixel
  // border.
  aom_image_t *dst = aom_img_alloc_with_border(nullptr, AOM_IMG_FMT_I420,
                                               kWidth, kHeight, 32, 1, 1);
  ASSERT_NE(dst, nullptr);
  av1_ref_frame_t ref = {};
  ref.idx = 0;
  ref.img = *dst;
  ASSERT_EQ(aom_codec_control(&dec, AV1_COPY_REFERENCE, &ref), AOM_CODEC_OK);

  av1_ref_frame_t expected_ref = {};
  expected_ref.idx = 0;
  ASSERT_EQ(aom_codec_control(&dec, AV1_GET_REFERENCE, &expected_ref),
            AOM_CODEC_OK);
  for (int p = 0; p < 3; ++p) {
    const int h = p == 0 ? kHeight : kHeight / 2;
    const int w = p == 0 ? kWidth : kWidth / 2;
    for (int r = 0; r < h; ++r) {
      EXPECT_EQ(
          memcmp(dst->planes[p] + r * dst->stride[p],
                 expected_ref.img.planes[p] + r * expected_ref.img.stride[p],
                 w),
          0)
          << "Mismatch on plane " << p << " row " << r;
    }
  }

  // Non-planar NV12 has NULL V plane and must be rejected.
  aom_image_t *nv12 =
      aom_img_alloc(nullptr, AOM_IMG_FMT_NV12, kWidth, kHeight, 32);
  ASSERT_NE(nv12, nullptr);
  av1_ref_frame_t nv12_ref = {};
  nv12_ref.idx = 0;
  nv12_ref.img = *nv12;
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_REFERENCE, &nv12_ref),
            AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &nv12_ref),
            AOM_CODEC_ERROR);

  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  aom_img_free(nv12);
  aom_img_free(dst);
  aom_img_free(src);
}

TEST(EncodeAPI, CopyReferenceRejectsMismatchedUVStrides) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *src =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 128);
  ASSERT_NE(src, nullptr);
  FillImage(src, 128);
  ASSERT_EQ(aom_codec_encode(&enc, src, 0, 1, 0), AOM_CODEC_OK);

  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
  }
  aom_codec_iter_t dec_iter = nullptr;
  ASSERT_NE(aom_codec_get_frame(&dec, &dec_iter), nullptr);

  // Plane U has stride 64, while plane V only has space for stride 32.
  std::vector<uint8_t> small_v((kHeight / 2) * (kWidth / 2), 96);
  av1_ref_frame_t bad_uv = {};
  bad_uv.idx = 0;
  bad_uv.img = *src;
  bad_uv.img.planes[AOM_PLANE_V] = small_v.data();
  bad_uv.img.stride[AOM_PLANE_V] = kWidth / 2;
  ASSERT_LT(bad_uv.img.stride[AOM_PLANE_V], bad_uv.img.stride[AOM_PLANE_U]);

  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_REFERENCE, &bad_uv),
            AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &bad_uv),
            AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&enc, AV1_COPY_REFERENCE, &bad_uv),
            AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&enc, AV1_SET_REFERENCE, &bad_uv),
            AOM_CODEC_ERROR);

  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  aom_img_free(src);
}

TEST(EncodeAPI, ReferenceControlsRejectInvalidChromaShift) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *src =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32);
  ASSERT_NE(src, nullptr);
  FillImage(src, 128);
  ASSERT_EQ(aom_codec_encode(&enc, src, 0, 1, 0), AOM_CODEC_OK);

  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
  }
  aom_codec_iter_t dec_iter = nullptr;
  ASSERT_NE(aom_codec_get_frame(&dec, &dec_iter), nullptr);

  av1_ref_frame_t bad_shift = {};
  bad_shift.idx = 0;
  bad_shift.img = *src;
  bad_shift.img.x_chroma_shift = 32;
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_REFERENCE, &bad_shift),
            AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &bad_shift),
            AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_NEW_FRAME_IMAGE, &bad_shift.img),
            AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_encode(&enc, &bad_shift.img, 1, 1, 0),
            AOM_CODEC_INVALID_PARAM);

  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  aom_img_free(src);
}

TEST(EncodeAPI, MonochromeYOnlyReferenceAndCopyNewFrame) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  constexpr int kBorder = 64;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.monochrome = 1;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *src =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32);
  ASSERT_NE(src, nullptr);
  FillImage(src, 111);
  ASSERT_EQ(aom_codec_encode(&enc, src, 0, 1, 0), AOM_CODEC_OK);

  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
  }
  aom_codec_iter_t dec_iter = nullptr;
  ASSERT_NE(aom_codec_get_frame(&dec, &dec_iter), nullptr);

  constexpr int kStride = kWidth + 2 * kBorder;
  std::vector<uint8_t> y_buf((kHeight + 2 * kBorder) * kStride, 0);
  aom_image_t y_only = {};
  y_only.fmt = AOM_IMG_FMT_I420;
  y_only.bit_depth = 8;
  y_only.monochrome = 1;
  y_only.w = kWidth;
  y_only.h = kHeight;
  y_only.d_w = kWidth;
  y_only.d_h = kHeight;
  y_only.x_chroma_shift = 1;
  y_only.y_chroma_shift = 1;
  y_only.img_data = y_buf.data();
  y_only.sz = y_buf.size();
  y_only.planes[AOM_PLANE_Y] = y_buf.data() + kBorder * kStride + kBorder;
  y_only.stride[AOM_PLANE_Y] = kStride;

  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_NEW_FRAME_IMAGE, &y_only),
            AOM_CODEC_OK);

  av1_ref_frame_t ref = {};
  ref.idx = 0;
  ref.img = y_only;
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_REFERENCE, &ref), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &ref), AOM_CODEC_OK);
  ref.use_external_ref = 1;
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &ref), AOM_CODEC_OK);

  av1_ref_frame_t got_ref = {};
  got_ref.idx = 0;
  ASSERT_EQ(aom_codec_control(&dec, AV1_GET_REFERENCE, &got_ref), AOM_CODEC_OK);
  EXPECT_EQ(got_ref.img.planes[AOM_PLANE_Y], y_only.planes[AOM_PLANE_Y]);
  EXPECT_NE(got_ref.img.planes[AOM_PLANE_U], nullptr);
  EXPECT_NE(got_ref.img.planes[AOM_PLANE_V], nullptr);

  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  aom_img_free(src);
}

// AV1_COPY_NEW_FRAME_IMAGE and external AV1_SET_REFERENCE must verify that the
// destination image actually has enough allocated border memory, rather than
// inferring the border from stride alone.
TEST(EncodeAPI, CopyNewFrameImageRejectsInsufficientBorder) {
  auto check_planes_equal = [](const aom_image_t &a, const aom_image_t &b,
                               int width, int height) {
    for (int p = 0; p < 3; ++p) {
      const int h = p == 0 ? height : height / 2;
      const int w = p == 0 ? width : width / 2;
      for (int r = 0; r < h; ++r) {
        EXPECT_EQ(memcmp(a.planes[p] + r * a.stride[p],
                         b.planes[p] + r * b.stride[p], w),
                  0)
            << "Mismatch on plane " << p << " row " << r;
      }
    }
  };

  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *src =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32);
  ASSERT_NE(src, nullptr);
  for (int p = 0; p < 3; ++p) {
    const int h = p == 0 ? kHeight : kHeight / 2;
    const int w = p == 0 ? kWidth : kWidth / 2;
    for (int r = 0; r < h; ++r) {
      uint8_t *row = src->planes[p] + r * src->stride[p];
      for (int c = 0; c < w; ++c) {
        row[c] = static_cast<uint8_t>((r * 5 + c * 11 + p * 29) & 0xff);
      }
    }
  }
  ASSERT_EQ(aom_codec_encode(&enc, src, 0, 1, 0), AOM_CODEC_OK);

  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
  }
  aom_codec_iter_t dec_iter = nullptr;
  ASSERT_NE(aom_codec_get_frame(&dec, &dec_iter), nullptr);

  // Border 49 with stride align 32 gives stride 192 (matching border 64), but
  // only 49 pixels of actual border.
  aom_image_t *short_dec_img = aom_img_alloc_with_border(
      nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32, 8, 49);
  ASSERT_NE(short_dec_img, nullptr);
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_NEW_FRAME_IMAGE, short_dec_img),
            AOM_CODEC_ERROR);
  av1_ref_frame_t short_ext_ref = {};
  short_ext_ref.idx = 0;
  short_ext_ref.use_external_ref = 1;
  short_ext_ref.img = *short_dec_img;
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &short_ext_ref),
            AOM_CODEC_ERROR);

  // Matching decoder border (64) must succeed and copy pixels accurately.
  aom_image_t *valid_dec_img = aom_img_alloc_with_border(
      nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32, 8, 64);
  ASSERT_NE(valid_dec_img, nullptr);
  ASSERT_EQ(aom_codec_control(&dec, AV1_COPY_NEW_FRAME_IMAGE, valid_dec_img),
            AOM_CODEC_OK);
  aom_image_t dec_new = {};
  ASSERT_EQ(aom_codec_control(&dec, AV1_GET_NEW_FRAME_IMAGE, &dec_new),
            AOM_CODEC_OK);
  check_planes_equal(*valid_dec_img, dec_new, kWidth, kHeight);
  av1_ref_frame_t valid_ext_ref = {};
  valid_ext_ref.idx = 0;
  valid_ext_ref.use_external_ref = 1;
  valid_ext_ref.img = *valid_dec_img;
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &valid_ext_ref),
            AOM_CODEC_OK);

  // Encoder AV1_COPY_NEW_FRAME_IMAGE: border (enc_border - 15) has the same
  // 32-byte-aligned stride as enc_border, so it must be rejected.
  aom_image_t enc_new = {};
  ASSERT_EQ(aom_codec_control(&enc, AV1_GET_NEW_FRAME_IMAGE, &enc_new),
            AOM_CODEC_OK);
  const int enc_border = (enc_new.stride[AOM_PLANE_Y] - kWidth) / 2;
  ASSERT_GE(enc_border, 32);
  aom_image_t *short_enc_img = aom_img_alloc_with_border(
      nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32, 8, enc_border - 15);
  ASSERT_NE(short_enc_img, nullptr);
  EXPECT_EQ(aom_codec_control(&enc, AV1_COPY_NEW_FRAME_IMAGE, short_enc_img),
            AOM_CODEC_ERROR);

  aom_image_t *valid_enc_img = aom_img_alloc_with_border(
      nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32, 8, enc_border);
  ASSERT_NE(valid_enc_img, nullptr);
  ASSERT_EQ(aom_codec_control(&enc, AV1_COPY_NEW_FRAME_IMAGE, valid_enc_img),
            AOM_CODEC_OK);
  check_planes_equal(*valid_enc_img, enc_new, kWidth, kHeight);

  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  aom_img_free(valid_enc_img);
  aom_img_free(short_enc_img);
  aom_img_free(valid_dec_img);
  aom_img_free(short_dec_img);
  aom_img_free(src);

  // An image with border 0 whose stride alignment matches the bordered frame
  // stride (128 + 2*64 = 256) must also be rejected.
  constexpr int kWideW = 128;
  constexpr int kWideH = 128;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWideW;
  cfg.g_h = kWideH;
  cfg.g_lag_in_frames = 0;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *wide_img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWideW, kWideH, 256);
  ASSERT_NE(wide_img, nullptr);
  FillImage(wide_img, 128);
  ASSERT_EQ(aom_codec_encode(&enc, wide_img, 0, 1, 0), AOM_CODEC_OK);

  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);
  iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
  }
  dec_iter = nullptr;
  ASSERT_NE(aom_codec_get_frame(&dec, &dec_iter), nullptr);
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_NEW_FRAME_IMAGE, wide_img),
            AOM_CODEC_ERROR);

  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  aom_img_free(wide_img);
}
#endif  // CONFIG_AV1_DECODER

#if CONFIG_AV1_DECODER && CONFIG_AV1_HIGHBITDEPTH
// The bit depth of the decoder's reference frames comes from the stream, so
// AV1_COPY_REFERENCE and AV1_SET_REFERENCE must reject an 8-bit image when the
// stream is 10-bit.
TEST(EncodeAPI, DecoderCopyReferenceRejectsBitDepthMismatch) {
  constexpr int kWidth = 320;
  constexpr int kHeight = 192;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.g_bit_depth = AOM_BITS_10;
  cfg.g_input_bit_depth = 10;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *img16 =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, kWidth, kHeight, 32);
  ASSERT_NE(img16, nullptr);
  for (int p = 0; p < 3; ++p) {
    const int h = p == 0 ? kHeight : kHeight / 2;
    const int w = p == 0 ? kWidth : kWidth / 2;
    for (int r = 0; r < h; ++r) {
      uint16_t *row =
          reinterpret_cast<uint16_t *>(img16->planes[p] + r * img16->stride[p]);
      for (int c = 0; c < w; ++c) row[c] = 512;
    }
  }
  ASSERT_EQ(aom_codec_encode(&enc, img16, 0, 1, 0), AOM_CODEC_OK);

  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
  }
  aom_codec_iter_t dec_iter = nullptr;
  ASSERT_NE(aom_codec_get_frame(&dec, &dec_iter), nullptr);

  aom_image_t *img8 =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32);
  ASSERT_NE(img8, nullptr);
  av1_ref_frame_t ref;
  ref.idx = 0;
  ref.use_external_ref = 0;
  ref.img = *img8;
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_REFERENCE, &ref), AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &ref), AOM_CODEC_ERROR);

  aom_img_free(img8);
  aom_img_free(img16);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, ReferenceControlsRejectMisalignedHbd) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 64;
  constexpr int kBorder = 64;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.g_bit_depth = AOM_BITS_10;
  cfg.g_input_bit_depth = 10;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *valid_hbd = aom_img_alloc_with_border(
      nullptr, AOM_IMG_FMT_I42016, kWidth, kHeight, 32, 8, kBorder);
  ASSERT_NE(valid_hbd, nullptr);
  valid_hbd->bit_depth = 10;
  for (int p = 0; p < 3; ++p) {
    const int h = p == 0 ? kHeight : kHeight / 2;
    const int w = p == 0 ? kWidth : kWidth / 2;
    for (int r = 0; r < h; ++r) {
      uint16_t *row = reinterpret_cast<uint16_t *>(valid_hbd->planes[p] +
                                                   r * valid_hbd->stride[p]);
      for (int c = 0; c < w; ++c) row[c] = 512;
    }
  }
  ASSERT_EQ(aom_codec_encode(&enc, valid_hbd, 0, 1, 0), AOM_CODEC_OK);

  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
    if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
  }
  aom_codec_iter_t dec_iter = nullptr;
  ASSERT_NE(aom_codec_get_frame(&dec, &dec_iter), nullptr);

  // Relocate the bordered HBD image to an odd base address preceded by a canary
  // byte (0xab); truncating bit 0 would write into odd_base[-1].
  std::vector<uint8_t> odd_storage(valid_hbd->sz + 3, 0xab);
  uint8_t *odd_base =
      odd_storage.data() +
      ((reinterpret_cast<uintptr_t>(odd_storage.data()) & 1) ? 2 : 1);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(odd_base) & 1u, 1u);
  aom_image_t misaligned = *valid_hbd;
  misaligned.img_data = odd_base;
  for (int p = 0; p < 3; ++p) {
    misaligned.planes[p] =
        odd_base + (valid_hbd->planes[p] - valid_hbd->img_data);
  }

  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_NEW_FRAME_IMAGE, &misaligned),
            AOM_CODEC_ERROR);
  EXPECT_EQ(odd_base[-1], 0xab);

  std::fill(odd_storage.begin(), odd_storage.end(), 0xab);
  av1_ref_frame_t ref = {};
  ref.idx = 0;
  ref.img = misaligned;
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_REFERENCE, &ref), AOM_CODEC_ERROR);
  EXPECT_EQ(misaligned.planes[AOM_PLANE_Y][-1], 0xab);
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &ref), AOM_CODEC_ERROR);
  ref.use_external_ref = 1;
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &ref), AOM_CODEC_ERROR);

  // Also reject odd byte strides on HBD images.
  av1_ref_frame_t odd_stride = {};
  odd_stride.idx = 0;
  odd_stride.img = *valid_hbd;
  odd_stride.img.stride[AOM_PLANE_Y] += 1;
  EXPECT_EQ(aom_codec_control(&dec, AV1_COPY_REFERENCE, &odd_stride),
            AOM_CODEC_ERROR);
  EXPECT_EQ(aom_codec_control(&dec, AV1_SET_REFERENCE, &odd_stride),
            AOM_CODEC_ERROR);

  aom_img_free(valid_hbd);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // CONFIG_AV1_DECODER && CONFIG_AV1_HIGHBITDEPTH

// Test for issue: 505976409.
TEST(EncodeAPI, SvcSourceLastTL0Uninitialized) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.rc_end_usage = AOM_CBR;
  cfg.g_lag_in_frames = 0;
  cfg.rc_target_bitrate = 400;

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);

  aom_svc_params_t svc = {};
  svc.number_spatial_layers = 1;
  svc.number_temporal_layers = 2;
  svc.scaling_factor_num[0] = 1;
  svc.scaling_factor_den[0] = 4;
  for (int i = 0; i < 32; ++i) svc.layer_target_bitrate[i] = 200;
  for (int i = 0; i < 8; ++i) svc.framerate_factor[i] = 1;
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_PARAMS, &svc), AOM_CODEC_OK);

  aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 64, 64, 1);
  ASSERT_NE(img, nullptr);
  FillImage(img, 128);

  // Frame 0: TL1 (Starts with non-zero temporal layer).
  aom_svc_layer_id_t layer_id = { 0, 1 };
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);

  aom_svc_ref_frame_config_t ref_cfg = {};
  for (int r = 0; r < 7; ++r) {
    ref_cfg.reference[r] = 1;
    ref_cfg.ref_idx[r] = 7;
  }
  ref_cfg.refresh[2] = 1;
  ref_cfg.refresh[6] = 1;
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
            AOM_CODEC_OK);

  ASSERT_EQ(aom_codec_encode(&codec, img, 0, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);

  // Frame 1: TL0.
  layer_id.temporal_layer_id = 0;
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&codec, img, 1, 1, 0), AOM_CODEC_OK);

  // Frame 2: TL1 (Triggers use of source_last_TL0).
  layer_id.temporal_layer_id = 1;
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);
  // This frame used to crash or hang before the fix.
  ASSERT_EQ(aom_codec_encode(&codec, img, 2, 1, 0), AOM_CODEC_OK);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

TEST(EncodeAPI, Buganizer503810640) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 176;
  cfg.g_h = 144;

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_DENOISE_NOISE_LEVEL, 29),
            AOM_CODEC_OK);

  aom_image_t *raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 176, 144, 1);
  ASSERT_NE(raw, nullptr);

  FillImage(raw, 128);
  ::libaom_test::ACMRandom rnd;
  rnd.Reset(::libaom_test::ACMRandom::DeterministicSeed());
  for (int y = 0; y < 144; ++y) {
    for (int x = 0; x < 176; ++x) {
      raw->planes[AOM_PLANE_Y][y * raw->stride[AOM_PLANE_Y] + x] = rnd.Rand8();
    }
  }

  ASSERT_EQ(aom_codec_encode(&codec, raw, 0, 1, 0), AOM_CODEC_OK);

  aom_img_free(raw);
  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

TEST(EncodeAPI, Buganizer503810640V2) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 437;
  cfg.g_h = 1121;

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_DENOISE_NOISE_LEVEL, 29),
            AOM_CODEC_OK);

  aom_image_t *raw = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 437, 1121, 1);
  ASSERT_NE(raw, nullptr);

  FillImageRandom(raw);

  ASSERT_EQ(aom_codec_encode(&codec, raw, 0, 1, 0), AOM_CODEC_OK);

  aom_img_free(raw);
  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

#if !CONFIG_REALTIME_ONLY
TEST(EncodeAPI, Buganizer558434716) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);

  cfg.g_w = 128;
  cfg.g_h = 96;
  cfg.g_forced_max_frame_width = 1920;
  cfg.g_forced_max_frame_height = 1080;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  aom_image_t *img_small = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 128, 96, 1);
  ASSERT_NE(img_small, nullptr);
  FillImage(img_small, 128);

  aom_image_t *img_large =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 320, 240, 1);
  ASSERT_NE(img_large, nullptr);
  FillImage(img_large, 128);

  // Frame 0 at 128x96
  ASSERT_EQ(aom_codec_encode(&enc, img_small, 0, 1, 0), AOM_CODEC_OK);

  // Switch to larger resolution
  cfg.g_w = 320;
  cfg.g_h = 240;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);

  // Frame 1 at 320x240
  ASSERT_EQ(aom_codec_encode(&enc, img_large, 1, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);

  // Switch back to smaller resolution
  cfg.g_w = 128;
  cfg.g_h = 96;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);

  // Frame 2 at 128x96 (keyframe)
  ASSERT_EQ(aom_codec_encode(&enc, img_small, 2, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);

  // Frames 3+ at 128x96 (interframes referencing frame 2)
  for (int i = 3; i < 8; ++i) {
    ASSERT_EQ(aom_codec_encode(&enc, img_small, i, 1, 0), AOM_CODEC_OK);
  }

  aom_img_free(img_small);
  aom_img_free(img_large);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, PerceptualAIDynamicResolutionChange) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
            AOM_CODEC_OK);

  cfg.g_w = 17;
  cfg.g_h = 1;
  cfg.g_forced_max_frame_width = 320;
  cfg.g_forced_max_frame_height = 240;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_DELTAQ_MODE, 3), AOM_CODEC_OK);

  aom_image_t *img_small = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 17, 1, 1);
  ASSERT_NE(img_small, nullptr);
  FillImage(img_small, 128);

  aom_image_t *img_large =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 320, 240, 1);
  ASSERT_NE(img_large, nullptr);
  FillImage(img_large, 128);

  // Frame 0 at 17x1
  ASSERT_EQ(aom_codec_encode(&enc, img_small, 0, 1, 0), AOM_CODEC_OK);

  // Switch to larger resolution
  cfg.g_w = 320;
  cfg.g_h = 240;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);

  // Frame 1 at 320x240
  ASSERT_EQ(aom_codec_encode(&enc, img_large, 1, 1, 0), AOM_CODEC_OK);

  // Switch back to 17x1
  cfg.g_w = 17;
  cfg.g_h = 1;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);

  // Frame 2 at 17x1
  ASSERT_EQ(aom_codec_encode(&enc, img_small, 2, 1, 0), AOM_CODEC_OK);

  aom_img_free(img_small);
  aom_img_free(img_large);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Test for OSS-Fuzz Issue 559079132: Integer-overflow in
// av1_caq_select_segment. When COMPLEXITY_AQ (aq_mode 2) is enabled with a high
// target bitrate, sb64_target_rate is large, causing signed integer overflow
// when multiplying sb64_target_rate * xmis * ymis in 32-bit arithmetic and when
// casting target_rate to int.
TEST(EncodeAPI, Issue559079132) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);

  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 1;
  cfg.rc_target_bitrate = 2000000;
  cfg.rc_end_usage = AOM_CBR;
  cfg.g_lag_in_frames = 0;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 2), AOM_CODEC_OK);

  aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 64, 64, 1);
  ASSERT_NE(img, nullptr);
  FillImageRandom(img);

  EncodeOne(&enc, img, 0);

  // Flush encoder.
  ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // !CONFIG_REALTIME_ONLY

// Tests for OSS-Fuzz Issues 558463888, 559075253, 559225640:
// When dynamically reducing threads with multiple tiles and row_mt=0, the
// primary worker pool size (mt_info->num_workers) remains at the higher
// capacity allocated previously while the module workers for the encode stage
// (mt_info->num_mod_workers[MOD_ENC]) is reduced. If encode_frame_internal()
// uses mt_info->num_workers instead of mt_info->num_mod_workers[MOD_ENC], it
// can erroneously call av1_encode_tiles_mt() or stride with the wrong worker
// count, causing tiles to be skipped and leading to a crash in bitstream
// packing.
void TestDynamicThreadReductionWithTiles(int tile_rows, int tile_columns,
                                         int init_threads, int max_threads) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 256;
  cfg.g_h = 256;
  // Allow dynamic resolution changes up to 512x512.
  cfg.g_forced_max_frame_width = 512;
  cfg.g_forced_max_frame_height = 512;
  cfg.g_threads = init_threads;
  cfg.g_lag_in_frames = 0;
  cfg.g_error_resilient = 1;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);

  // Disable row-mt and configure tiling.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 7), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_ROWS, tile_rows),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, tile_columns),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_ENABLEAUTOALTREF, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);

  aom_image_t *img_256 = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 256, 256, 1);
  ASSERT_NE(img_256, nullptr);
  FillImageRandom(img_256);

  aom_image_t *img_512 = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 512, 512, 1);
  ASSERT_NE(img_512, nullptr);
  FillImageRandom(img_512);

  // Frame 0: Encode at 256x256 with init_threads.
  EncodeOne(&enc, img_256, 0);

  // Frame 1: Switch to 512x512 with max_threads. This allocates max_threads
  // workers in the primary worker pool (mt_info->num_workers = max_threads).
  cfg.g_w = 512;
  cfg.g_h = 512;
  cfg.g_threads = max_threads;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  EncodeOne(&enc, img_512, 1);

  // Frame 2: Switch back to 256x256 with init_threads. The worker pool retains
  // mt_info->num_workers = max_threads, but mt_info->num_mod_workers[MOD_ENC]
  // is init_threads. This verifies that tile encoding properly handles the
  // reduced worker count without skipping tiles.
  cfg.g_w = 256;
  cfg.g_h = 256;
  cfg.g_threads = init_threads;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  EncodeOne(&enc, img_256, 2);

  // Flush encoder.
  ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
  }

  aom_img_free(img_256);
  aom_img_free(img_512);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, Issue558463888) {
  TestDynamicThreadReductionWithTiles(/*tile_rows=*/1, /*tile_columns=*/0,
                                      /*init_threads=*/1, /*max_threads=*/2);
}

TEST(EncodeAPI, Issue559075253) {
  TestDynamicThreadReductionWithTiles(/*tile_rows=*/1, /*tile_columns=*/1,
                                      /*init_threads=*/2, /*max_threads=*/4);
}

TEST(EncodeAPI, Issue559225640) {
  TestDynamicThreadReductionWithTiles(/*tile_rows=*/0, /*tile_columns=*/1,
                                      /*init_threads=*/1, /*max_threads=*/4);
}

#if !CONFIG_REALTIME_ONLY
TEST(EncodeAPI, Buganizer558446054) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
            AOM_CODEC_OK);

  cfg.g_w = 65;
  cfg.g_h = 33;
  cfg.g_threads = 0;
  cfg.g_lag_in_frames = 0;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.rc_end_usage = AOM_Q;

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AOME_SET_CPUUSED, 1), AOM_CODEC_OK);

  aom_image_t raw;
  ASSERT_NE(aom_img_alloc(&raw, AOM_IMG_FMT_I420, 65, 33, 1), nullptr);
  FillImageRandom(&raw);

  ASSERT_EQ(aom_codec_encode(&codec, &raw, 0, 1, 0), AOM_CODEC_OK);

  aom_img_free(&raw);
  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

TEST(EncodeAPI, Buganizer558463892_558589747) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
            AOM_CODEC_OK);

  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.g_forced_max_frame_width = 1024;
  cfg.g_forced_max_frame_height = 1024;
  cfg.g_threads = 0;
  cfg.g_lag_in_frames = 0;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.rc_end_usage = AOM_Q;

  aom_codec_ctx_t codec;
  ASSERT_EQ(aom_codec_enc_init(&codec, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AV1E_SET_DELTAQ_MODE, 3), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&codec, AOME_SET_CPUUSED, 0), AOM_CODEC_OK);

  // Encode frame 0 at 64x64
  aom_image_t raw;
  ASSERT_NE(aom_img_alloc(&raw, AOM_IMG_FMT_I420, 64, 64, 1), nullptr);
  FillImageRandom(&raw);
  ASSERT_EQ(aom_codec_encode(&codec, &raw, 0, 1, 0), AOM_CODEC_OK);
  aom_img_free(&raw);

  // Change resolution to 256x256 mid-stream
  cfg.g_w = 256;
  cfg.g_h = 256;
  ASSERT_EQ(aom_codec_enc_config_set(&codec, &cfg), AOM_CODEC_OK);

  // Encode frame 1 at 256x256
  ASSERT_NE(aom_img_alloc(&raw, AOM_IMG_FMT_I420, 256, 256, 1), nullptr);
  FillImageRandom(&raw);
  ASSERT_EQ(aom_codec_encode(&codec, &raw, 1, 1, 0), AOM_CODEC_OK);
  aom_img_free(&raw);

  ASSERT_EQ(aom_codec_destroy(&codec), AOM_CODEC_OK);
}

// Regression test for b/565488030: Heap-buffer-overflow in
// save_deblock_boundary_lines when Frame 0 is coded losslessly (q = 0, setting
// cm->features.all_lossless = 1) or with large_scale_tile = 1 at a small
// resolution and Frame 1 increases the resolution via
// aom_codec_enc_config_set() with large_scale_tile = 0 and lossy coding (q > 0,
// cm->features.all_lossless = 0) with loop restoration enabled.
TEST(EncodeAPI, Buganizer565488030) {
  for (unsigned int threads : { 1u, 4u }) {
    for (unsigned int large_scale_tile : { 0u, 1u }) {
      aom_codec_iface_t *const iface = aom_codec_av1_cx();
      aom_codec_enc_cfg_t cfg;
      ASSERT_EQ(
          aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
          AOM_CODEC_OK);

      cfg.g_w = 4;
      cfg.g_h = 4;
      cfg.g_forced_max_frame_width = 256;
      cfg.g_forced_max_frame_height = 256;
      cfg.g_threads = threads;
      cfg.g_lag_in_frames = 0;
      cfg.large_scale_tile = large_scale_tile;
      cfg.rc_end_usage = AOM_CBR;
      cfg.rc_target_bitrate = 3999;
      cfg.rc_min_quantizer = 0;
      cfg.rc_max_quantizer = 63;

      aom_codec_ctx_t enc;
      ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 4), AOM_CODEC_OK);
      // large_scale_tile = 1 implicitly disables global motion, so switching
      // it to 0 below would turn global motion on mid-stream. The reference
      // frames coded before that have no image pyramid, which trips
      // assert(buf->buf.y_pyramid) in av1_encode_frame(). That is a separate
      // issue, so keep global motion off to focus on loop restoration.
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_GLOBAL_MOTION, 0),
                AOM_CODEC_OK);

      aom_image_t *img_small =
          aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 4, 4, 16);
      ASSERT_NE(img_small, nullptr);
      FillImage(img_small, 128);

      // Frame 0: 4x4 at high CBR bitrate picks q = 0 (all_lossless = 1).
      EncodeOne(&enc, img_small, 0);
      aom_img_free(img_small);

      // Frame 1: Reconfigure to 256x256 with large_scale_tile = 0 (picks q > 0,
      // all_lossless = 0).
      cfg.g_w = 256;
      cfg.g_h = 256;
      cfg.large_scale_tile = 0;
      ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);

      aom_image_t *img_large =
          aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 256, 256, 16);
      ASSERT_NE(img_large, nullptr);
      FillImage(img_large, 128);

      EncodeOne(&enc, img_large, 1);
      aom_img_free(img_large);

      // Flush encoder.
      ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
      aom_codec_iter_t iter = nullptr;
      while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
      }

      ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
    }
  }
}

// Regression test for b/580372713: Heap-buffer-overflow in av1_is_integer_mv()
// when resolution increases mid-stream on an inter frame with screen content
// tools enabled.
TEST(EncodeAPI, Buganizer580372713) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);

  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.g_forced_max_frame_width = 800;
  cfg.g_forced_max_frame_height = 800;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 6), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);

  aom_image_t *img_small = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 64, 64, 1);
  ASSERT_NE(img_small, nullptr);
  FillImage(img_small, 128);

  aom_image_t *img_large = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 64, 768, 1);
  ASSERT_NE(img_large, nullptr);
  FillImage(img_large, 128);

  // Frame 0 at 64x64.
  EncodeOne(&enc, img_small, 0);

  // Increase resolution to 64x768 on an inter frame so cpi->source (64x768) is
  // larger than cpi->unscaled_last_source (64x64).
  cfg.g_w = 64;
  cfg.g_h = 768;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  EncodeOne(&enc, img_large, 1);

  aom_img_free(img_small);
  aom_img_free(img_large);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Regression test for b/585490691: When opposite temporal motion vectors
// project to a compound ref_mv_stack with |stack[0] - stack[1]| > MV_MAX and
// ref_mv_count == 2 (ref_set == 1 for NEAR_NEWMV / NEW_NEARMV), bypassing
// ref_mv_idx_early_breakout() entered handle_newmv() with single_newmv_valid
// == 0 and build_cur_mv()'s off-by-one stack index caused av1_mv_bit_cost() to
// read out of bounds past MvCosts::nmv_cost_hp_alloc.
TEST(EncodeAPI, NearNewmvFarProjectedRefMv) {
  constexpr int kWidth = 2304;
  constexpr int kHeight = 24;
  constexpr int kTexWidth = 1024;
  constexpr int kGfLen = 28;
  constexpr int kStripStart = 1024;
  constexpr int kStripEnd = 1280;
  constexpr int kShift = 42;

  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.rc_end_usage = AOM_Q;
  cfg.g_lag_in_frames = 35;
  cfg.g_threads = 1;
  cfg.kf_min_dist = 100;
  cfg.kf_max_dist = 100;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, 24), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_SHARPNESS, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_ENABLEAUTOALTREF, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MIN_GF_INTERVAL, kGfLen),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MAX_GF_INTERVAL, kGfLen),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_GF_MAX_PYRAMID_HEIGHT, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MIN_PARTITION_SIZE, 8),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MAX_PARTITION_SIZE, 8),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_TPL_MODEL, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_REF_FRAME_MVS, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ALLOW_REF_FRAME_MVS, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ORDER_HINT, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_GLOBAL_MOTION, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_WARPED_MOTION, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_OBMC, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_RESTORATION, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_CDEF, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_DIFF_WTD_COMP, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_DIST_WTD_COMP, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTERINTRA_COMP, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ONESIDED_COMP, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_DUAL_FILTER, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_TX64, 0), AOM_CODEC_OK);

  std::vector<uint8_t> tex(kHeight * kTexWidth);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kTexWidth; ++x) {
      const double v = 128.0 + 30.0 * std::sin(x * 0.031 + y * 0.13) +
                       16.0 * std::cos(x * 0.097 - y * 0.21) +
                       10.0 * std::sin(x * 0.37 + y * 0.41);
      tex[y * kTexWidth + x] = static_cast<uint8_t>(v);
    }
  }

  auto copy_strip = [&](aom_image_t *img, int y0, int y1, int shift_x, int x0,
                        int x1) {
    for (int y = y0; y < y1; ++y) {
      uint8_t *row = img->planes[AOM_PLANE_Y] + y * img->stride[AOM_PLANE_Y];
      for (int x = x0; x < x1; ++x) {
        int sx = (x - shift_x) % kTexWidth;
        if (sx < 0) sx += kTexWidth;
        row[x] = tex[y * kTexWidth + sx];
      }
    }
  };

#if CONFIG_AV1_DECODER
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
#endif
  auto drain = [&]() {
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
#if CONFIG_AV1_DECODER
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        ASSERT_EQ(aom_codec_decode(
                      &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                      pkt->data.frame.sz, nullptr),
                  AOM_CODEC_OK);
      }
#endif
    }
  };

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 16);
  ASSERT_NE(img, nullptr);

  for (int f = 0; f <= kGfLen; ++f) {
    FillImage(img, 128);
    if (f == 1) {
      copy_strip(img, 0, kHeight, 0, kStripStart - 64, kStripEnd + 64);
    } else if (f == 2 || f == 3) {
      // Opposite horizontal shifts in neighboring 8px bands so frame 3
      // projects opposite high-magnitude MVs onto ALTREF (frame kGfLen).
      copy_strip(img, 0, 8, kShift, kStripStart, kStripEnd);
      copy_strip(img, 8, kHeight, -kShift, kStripStart, kStripEnd);
    } else if (f == kGfLen) {
      for (int y = 0; y < kHeight; ++y) {
        memset(img->planes[AOM_PLANE_Y] + y * img->stride[AOM_PLANE_Y], 200,
               kWidth);
      }
    }
    ASSERT_EQ(aom_codec_encode(&enc, img, f, 1, 0), AOM_CODEC_OK);
    ASSERT_NO_FATAL_FAILURE(drain());
  }

  // Flush through frame 3 (plus keyframe and ALTREF) to hit the projected
  // compound ref_mv_stack on frame 3 without encoding all remaining flat
  // frames.
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
    ASSERT_NO_FATAL_FAILURE(drain());
  }

  aom_img_free(img);
#if CONFIG_AV1_DECODER
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
#endif
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // !CONFIG_REALTIME_ONLY

// Regression test for b/568565869: Undefined left-shift overflow of
// this_rdc->rate in av1_block_yrd() when encoding a large partition in
// realtime lossless mode.
TEST(EncodeAPI, NonrdBlockYrdRateOverflow) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  cfg.g_w = 128;
  cfg.g_h = 128;
  cfg.g_lag_in_frames = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_LOSSLESS, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SUPERBLOCK_SIZE,
                              AOM_SUPERBLOCK_SIZE_128X128),
            AOM_CODEC_OK);

  aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 128, 128, 16);
  ASSERT_NE(img, nullptr);
  FillImage(img, 0);
  EncodeOne(&enc, img, 0);

  // Use a 253/255 checkerboard in Frame 1 against all-zero Frame 0:
  // - The residual variance around the mean (254) is tiny (1), so
  //   variance-based partitioning does not split and evaluates a large
  //   partition.
  // - The large DC residual (~254) combined with non-zero AC (ncoeffs > 1)
  //   causes aom_satd_lp(low_qcoeff) in av1_block_yrd() to accumulate a rate
  //   above INT_MAX >> 11, which would overflow 32-bit int when shifted left
  //   by 2 + AV1_PROB_COST_SHIFT (11).
  for (int r = 0; r < 128; ++r) {
    for (int c = 0; c < 128; ++c) {
      img->planes[AOM_PLANE_Y][r * img->stride[AOM_PLANE_Y] + c] =
          ((r ^ c) & 1) ? 255 : 253;
    }
  }
  EncodeOne(&enc, img, 1);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Realtime with lag_in_frames > 0 runs the temporal filter on the lookahead
// frames, whose border is smaller than the encoder's: its motion search must
// stay within it.
TEST(EncodeAPI, RealtimeLagTemporalFilterBorder) {
  constexpr int kWidth = 320;
  constexpr int kHeight = 240;
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 48;
  cfg.rc_end_usage = AOM_VBR;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 7), AOM_CODEC_OK);
  // Use internal ARFs, which are temporally filtered.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_GF_MIN_PYRAMID_HEIGHT, 3),
            AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32);
  ASSERT_NE(img, nullptr);
  // A static textured picture, so that the ARFs are kept.
  for (int plane = 0; plane < 3; ++plane) {
    const int w = plane ? (kWidth + 1) >> 1 : kWidth;
    const int h = plane ? (kHeight + 1) >> 1 : kHeight;
    for (int r = 0; r < h; ++r) {
      for (int c = 0; c < w; ++c) {
        const uint64_t v =
            static_cast<uint64_t>((c * 7) ^ (r * 13)) * 2654435761u;
        img->planes[plane][r * img->stride[plane] + c] =
            static_cast<unsigned char>(v >> 24);
      }
    }
  }
  for (int i = 0; i < 70; ++i) {
    ASSERT_EQ(aom_codec_encode(&enc, img, i, 1, 0), AOM_CODEC_OK);
  }
  // Flush.
  bool got_data;
  do {
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
    got_data = false;
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_cx_data(&enc, &iter) != nullptr) got_data = true;
  } while (got_data);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Regression test for webrtc:496266459: Enabling compound prediction via
// AV1E_SET_SVC_REF_FRAME_COMP_PRED must not affect encoding of frames that do
// not have any active compound reference pair (e.g., single-reference delta
// frames referencing only LAST_FRAME).
TEST(EncodeAPI, SvcCompPredDoesNotAffectSingleRefFrames) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 320;
  cfg.g_h = 240;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_Q;

  aom_codec_ctx_t enc_no_comp;
  aom_codec_ctx_t enc_with_comp;
  ASSERT_EQ(aom_codec_enc_init(&enc_no_comp, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_enc_init(&enc_with_comp, iface, &cfg, 0), AOM_CODEC_OK);

  for (aom_codec_ctx_t *enc : { &enc_no_comp, &enc_with_comp }) {
    ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AOME_SET_CQ_LEVEL, 40), AOM_CODEC_OK);
  }

  // Enable compound prediction for all three compound reference pairs
  // (GOLDEN_LAST, LAST2_LAST, ALTREF_LAST) on the second encoder.
  aom_svc_ref_frame_comp_pred_t comp_pred = {};
  comp_pred.use_comp_pred[0] = 1;
  comp_pred.use_comp_pred[1] = 1;
  comp_pred.use_comp_pred[2] = 1;
  ASSERT_EQ(aom_codec_control(&enc_with_comp, AV1E_SET_SVC_REF_FRAME_COMP_PRED,
                              &comp_pred),
            AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(img, nullptr);

  constexpr int kNumFrames = 10;
  for (int frame = 0; frame < kNumFrames; ++frame) {
    SCOPED_TRACE(frame);
    // Fill moving textured pattern.
    for (unsigned int r = 0; r < img->d_h; ++r) {
      for (unsigned int c = 0; c < img->d_w; ++c) {
        const int texture = (((r + frame) / 8 + (c + 2 * frame) / 8) & 1) * 32;
        img->planes[AOM_PLANE_Y][r * img->stride[AOM_PLANE_Y] + c] =
            static_cast<uint8_t>((r + 2 * c + 3 * frame + texture) & 0xff);
      }
    }
    for (int plane = AOM_PLANE_U; plane <= AOM_PLANE_V; ++plane) {
      const unsigned int h =
          (img->d_h + img->y_chroma_shift) >> img->y_chroma_shift;
      for (unsigned int r = 0; r < h; ++r) {
        memset(img->planes[plane] + r * img->stride[plane], 128,
               (img->d_w + img->x_chroma_shift) >> img->x_chroma_shift);
      }
    }

    // Frame 0 refreshes slot 0; delta frames reference only LAST_FRAME (slot 0)
    // with all other reference[i] = 0, and refresh slot 0.
    aom_svc_ref_frame_config_t ref_cfg = {};
    ref_cfg.ref_idx[0] = 0;  // LAST_FRAME -> slot 0.
    ref_cfg.reference[0] = frame > 0;
    ref_cfg.refresh[0] = 1;

    for (aom_codec_ctx_t *enc : { &enc_no_comp, &enc_with_comp }) {
      ASSERT_EQ(aom_codec_control(enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_encode(enc, img, frame, 1, 0), AOM_CODEC_OK);
    }

    aom_codec_iter_t iter_no_comp = nullptr;
    aom_codec_iter_t iter_with_comp = nullptr;
    const aom_codec_cx_pkt_t *pkt_no_comp =
        aom_codec_get_cx_data(&enc_no_comp, &iter_no_comp);
    const aom_codec_cx_pkt_t *pkt_with_comp =
        aom_codec_get_cx_data(&enc_with_comp, &iter_with_comp);
    ASSERT_NE(pkt_no_comp, nullptr);
    ASSERT_NE(pkt_with_comp, nullptr);
    ASSERT_EQ(pkt_no_comp->kind, AOM_CODEC_CX_FRAME_PKT);
    ASSERT_EQ(pkt_with_comp->kind, AOM_CODEC_CX_FRAME_PKT);
    // If use_comp_ref_nonrd is left enabled when no compound reference pair is
    // active, single-reference frames switch reference mode
    // (REFERENCE_MODE_SELECT) and interpolation filter (SWITCHABLE) signaling
    // and mode search, altering both packet sizes and bitstream bytes. Verify
    // that the output frames remain bit-exact (same size and identical bytes)
    // as when compound prediction is disabled.
    EXPECT_EQ(pkt_with_comp->data.frame.sz, pkt_no_comp->data.frame.sz);
    if (pkt_with_comp->data.frame.sz == pkt_no_comp->data.frame.sz) {
      EXPECT_EQ(memcmp(pkt_with_comp->data.frame.buf,
                       pkt_no_comp->data.frame.buf, pkt_no_comp->data.frame.sz),
                0);
    }
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc_with_comp), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_no_comp), AOM_CODEC_OK);
}

// Regression test for b/567944558: Out-of-bounds read in setup_planes when
// encoding with manual reference buffer control (AV1E_SET_SVC_REF_FRAME_CONFIG)
// after a resolution change, when LAST_FRAME is not referenced and GOLDEN_FRAME
// and ALTREF_FRAME have equal SADs.
TEST(EncodeAPI, Buganizer567944558) {
  for (int cpu_used : { 7, 9 }) {
    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
              AOM_CODEC_OK);

    cfg.g_w = 320;
    cfg.g_h = 240;
    cfg.g_lag_in_frames = 0;
    cfg.rc_end_usage = AOM_VBR;
    cfg.rc_target_bitrate = 500;

    aom_codec_ctx_t enc;
    ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, cpu_used),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, 1), AOM_CODEC_OK);

    aom_svc_params_t svc_params = {};
    svc_params.number_spatial_layers = 1;
    svc_params.number_temporal_layers = 1;
    svc_params.scaling_factor_num[0] = 1;
    svc_params.scaling_factor_den[0] = 1;
    svc_params.layer_target_bitrate[0] = cfg.rc_target_bitrate;
    svc_params.max_quantizers[0] = 56;
    svc_params.min_quantizers[0] = 10;
    svc_params.framerate_factor[0] = 1;
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
              AOM_CODEC_OK);

    auto set_ref_config = [&](bool ref_last, bool ref_golden, bool ref_altref,
                              int update_slot) {
      aom_svc_ref_frame_config_t ref_frame_config = {};
      ref_frame_config.ref_idx[0] = 0;  // LAST_FRAME -> slot 0
      ref_frame_config.ref_idx[3] = 1;  // GOLDEN_FRAME -> slot 1
      ref_frame_config.ref_idx[6] = 2;  // ALTREF_FRAME -> slot 2
      if (update_slot >= 0) {
        ref_frame_config.refresh[update_slot] = 1;
      }
      ref_frame_config.reference[0] = ref_last ? 1 : 0;
      ref_frame_config.reference[3] = ref_golden ? 1 : 0;
      ref_frame_config.reference[6] = ref_altref ? 1 : 0;
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG,
                                  &ref_frame_config),
                AOM_CODEC_OK);
    };

    aom_image_t *img_large =
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 320, 240, 1);
    ASSERT_NE(img_large, nullptr);
    FillImageRandom(img_large);

    // Frame 0: Keyframe at 320x240.
    set_ref_config(/*ref_last=*/false, /*ref_golden=*/false,
                   /*ref_altref=*/false, /*update_slot=*/0);
    ASSERT_EQ(aom_codec_encode(&enc, img_large, 0, 1, AOM_EFLAG_FORCE_KF),
              AOM_CODEC_OK);

    // Frame 1: Delta frame at 320x240 referencing LAST and updating slot 0.
    FillImageRandom(img_large);
    set_ref_config(/*ref_last=*/true, /*ref_golden=*/false,
                   /*ref_altref=*/false, /*update_slot=*/0);
    ASSERT_EQ(aom_codec_encode(&enc, img_large, 1, 1, 0), AOM_CODEC_OK);

    // Reconfigure down to 42x19.
    cfg.g_w = 42;
    cfg.g_h = 19;
    ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
              AOM_CODEC_OK);

    aom_image_t *img_small =
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 42, 19, 1);
    ASSERT_NE(img_small, nullptr);
    FillImageRandom(img_small);

    // Frame 2: Keyframe at 42x19 (refreshes all slots with the same frame,
    // leaving INVALID_MV in mi_alloc).
    set_ref_config(/*ref_last=*/false, /*ref_golden=*/false,
                   /*ref_altref=*/false, /*update_slot=*/0);
    ASSERT_EQ(aom_codec_encode(&enc, img_small, 2, 1, AOM_EFLAG_FORCE_KF),
              AOM_CODEC_OK);

    // Frame 3: Delta frame at 42x19 referencing GOLDEN and ALTREF (without
    // LAST). GOLDEN and ALTREF hold the same frame so their SADs tie.
    FillImageRandom(img_small);
    set_ref_config(/*ref_last=*/false, /*ref_golden=*/true, /*ref_altref=*/true,
                   /*update_slot=*/0);
    ASSERT_EQ(aom_codec_encode(&enc, img_small, 3, 1, 0), AOM_CODEC_OK);

    aom_img_free(img_small);
    aom_img_free(img_large);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
// Fills a 10 bit `img` with a smooth background that pans left by `step`
// pixels per frame. Noise patches left of `patch_width` stay in place and
// switch between two patterns every frame.
static void FillPanWithFlickerPatches(aom_image_t *img, int frame, int step,
                                      int patch_width) {
  for (int r = 0; r < static_cast<int>(img->d_h); ++r) {
    uint16_t *const row = reinterpret_cast<uint16_t *>(
        img->planes[AOM_PLANE_Y] + r * img->stride[AOM_PLANE_Y]);
    for (int c = 0; c < static_cast<int>(img->d_w); ++c) {
      const int x = c + frame * step;
      int val = 200 + 2 * std::abs((x + 3 * r) % 336 - 168) +
                2 * std::abs(r % 96 - 48);
      if (c < patch_width && (c / 64) % 2 == 0 && (r / 64) % 2 == 1) {
        const uint32_t key =
            static_cast<uint32_t>((r * img->d_w + c) * 2 + (frame & 1));
        val = static_cast<int>(
            static_cast<uint32_t>(uint64_t{ key } * 2654435761u) >> 22);
      }
      row[c] = static_cast<uint16_t>(val);
    }
  }
  for (int plane = AOM_PLANE_U; plane <= AOM_PLANE_V; ++plane) {
    const int h = (img->d_h + img->y_chroma_shift) >> img->y_chroma_shift;
    const int w = (img->d_w + img->x_chroma_shift) >> img->x_chroma_shift;
    for (int r = 0; r < h; ++r) {
      uint16_t *const row = reinterpret_cast<uint16_t *>(
          img->planes[plane] + r * img->stride[plane]);
      for (int c = 0; c < w; ++c) row[c] = 512;
    }
  }
}

// GOLDEN stays at frame 0 while the background pans, so the projected
// GOLDEN ref MV on the patches goes past 1023 pixels. The zero MV from the
// high bitdepth int pro search must still be clamped to the search range
// around that ref MV before the subpel search.
TEST(EncodeAPI, HighbdFarGoldenRefMv) {
  constexpr int kWidth = 1280;
  constexpr int kHeight = 256;
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_bit_depth = AOM_BITS_10;
  cfg.g_input_bit_depth = 10;
  cfg.g_threads = 1;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_target_bitrate = 1500;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
  // The GOLDEN ref MV comes from the projected motion field. Realtime only
  // builds turn these tools off by default.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ORDER_HINT, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_REF_FRAME_MVS, 1),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ALLOW_REF_FRAME_MVS, 1),
            AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, kWidth, kHeight, 32);
  ASSERT_NE(img, nullptr);

  for (int frame = 0; frame < 60; ++frame) {
    FillPanWithFlickerPatches(img, frame, /*step=*/48,
                              /*patch_width=*/kWidth - 1088);
    // LAST is refreshed every frame. GOLDEN keeps frame 0 and ALTREF keeps
    // frame 1, so the LAST motion field is projected onto GOLDEN.
    aom_svc_ref_frame_config_t ref_frame_config = {};
    ref_frame_config.ref_idx[3] = 1;
    ref_frame_config.ref_idx[6] = 2;
    ref_frame_config.reference[0] = 1;
    ref_frame_config.reference[3] = frame > 0;
    ref_frame_config.refresh[0] = 1;
    ref_frame_config.refresh[1] = frame == 0;
    ref_frame_config.refresh[2] = frame == 1;
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG,
                                &ref_frame_config),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_encode(&enc, img, frame, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (aom_codec_get_cx_data(&enc, &iter) != nullptr) {
    }
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

// Fills `img` with deterministic content that changes from frame to frame, so
// that inter prediction and rate control have something to work with.
static void FillMovingPattern(aom_image_t *img, int frame) {
  for (unsigned int r = 0; r < img->d_h; ++r) {
    for (unsigned int c = 0; c < img->d_w; ++c) {
      const int texture = (((r + frame) / 8 + (c + 2 * frame) / 8) & 1) * 32;
      img->planes[AOM_PLANE_Y][r * img->stride[AOM_PLANE_Y] + c] =
          static_cast<uint8_t>((r + 2 * c + 3 * frame + texture) & 0xff);
    }
  }
  for (int plane = AOM_PLANE_U; plane <= AOM_PLANE_V; ++plane) {
    const unsigned int h =
        (img->d_h + img->y_chroma_shift) >> img->y_chroma_shift;
    for (unsigned int r = 0; r < h; ++r) {
      memset(img->planes[plane] + r * img->stride[plane], 128,
             (img->d_w + img->x_chroma_shift) >> img->x_chroma_shift);
    }
  }
}

#if CONFIG_AV1_DECODER
// AV1E_SET_SVC_REF_FRAME_CONFIG: the refresh[] flags are indexed by buffer
// slot, and a frame may refresh a slot that none of the seven ref_idx[] entries
// point to. A typical example is a "ping-pong" buffer structure, where each
// frame predicts from one slot (the only reference in use) and stores its
// reconstruction in another slot, which it does not reference.
//
// Such refreshes used to be dropped: the slot was left out of
// refresh_frame_flags, so it silently kept its old content. This test checks,
// on the decoder side, which slots each frame refreshes.
TEST(EncodeAPI, SvcRefFrameConfigRefreshesSlotNotInRefIdx) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.g_lag_in_frames = 0;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(img, nullptr);

  // Frame 0 is a key frame, which refreshes all slots. Frame n > 0 predicts
  // from slot n - 1 and refreshes slot n. All seven ref_idx[] entries point
  // to the predicted slot, so the refreshed slot is not among them.
  for (int frame = 0; frame < 4; ++frame) {
    SCOPED_TRACE(frame);
    aom_svc_ref_frame_config_t ref_cfg = {};
    if (frame > 0) {
      for (int i = 0; i < 7; ++i) ref_cfg.ref_idx[i] = frame - 1;
      ref_cfg.reference[0] = 1;  // LAST.
    }
    ref_cfg.refresh[frame] = 1;
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
              AOM_CODEC_OK);
    FillMovingPattern(img, frame);
    ASSERT_EQ(aom_codec_encode(&enc, img, frame, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter);
    ASSERT_NE(pkt, nullptr);
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
    ASSERT_EQ(aom_codec_decode(
                  &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                  pkt->data.frame.sz, nullptr),
              AOM_CODEC_OK);
    int ref_updates = 0;
    ASSERT_EQ(aom_codec_control(&dec, AOMD_GET_LAST_REF_UPDATES, &ref_updates),
              AOM_CODEC_OK);
    EXPECT_EQ(ref_updates, frame == 0 ? 0xff : 1 << frame);
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // CONFIG_AV1_DECODER

// AV1E_SET_SVC_REF_FRAME_CONFIG: the encoder keeps track of when each buffer
// slot was last refreshed. Among other things, this is used to detect recovery
// frames with RPS (reference picture selection): if a frame's closest
// reference is several frames old, but the previous frame did predict from its
// predecessor, the frame is encoded at a lower QP (see
// set_flag_rps_bias_recovery_frame()).
//
// This bookkeeping used to only be done for refreshed slots that one of the
// ref_idx[] entries points to. This test runs two encoders with the same RPS
// structure: frame n is stored in slot n % 6 and predicts from frame n - 1,
// except for every 8th frame, which predicts from frame n - 5. LAST is the
// only reference in use. The encoders only differ in where the unused
// references point:
//  - "Aliased": the refreshed slot is aliased as LAST2, and the other unused
//    references point to the predicted slot.
//  - "Not aliased": all seven ref_idx[] entries point to the predicted slot,
//    so the refreshed slot is not among them.
// Both encoders must produce frames with identical QPs and sizes.
TEST(EncodeAPI, SvcRefFrameConfigTracksRefreshOfSlotNotInRefIdx) {
  constexpr int kNumFrames = 20;
  constexpr int kNumSlots = 6;
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 320;
  cfg.g_h = 240;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_target_bitrate = 300;

  aom_codec_ctx_t enc_aliased;
  aom_codec_ctx_t enc_not_aliased;
  ASSERT_EQ(aom_codec_enc_init(&enc_aliased, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_enc_init(&enc_not_aliased, iface, &cfg, 0), AOM_CODEC_OK);
  for (aom_codec_ctx_t *enc : { &enc_aliased, &enc_not_aliased }) {
    ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
    // Order hints are off, as is common for RTC. This also ensures that the
    // two encoders' frame headers have the same size.
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
              AOM_CODEC_OK);
  }
  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(img, nullptr);

  for (int frame = 0; frame < kNumFrames; ++frame) {
    SCOPED_TRACE(frame);
    const int refreshed_slot = frame % kNumSlots;
    int predicted_slot = 0;
    if (frame > 0) {
      const int predicted_frame = frame % 8 == 0 ? frame - 5 : frame - 1;
      predicted_slot = predicted_frame % kNumSlots;
    }
    aom_svc_ref_frame_config_t not_aliased_cfg = {};
    for (int i = 0; i < 7; ++i) not_aliased_cfg.ref_idx[i] = predicted_slot;
    not_aliased_cfg.reference[0] = frame > 0;  // LAST.
    not_aliased_cfg.refresh[refreshed_slot] = 1;
    aom_svc_ref_frame_config_t aliased_cfg = not_aliased_cfg;
    aliased_cfg.ref_idx[1] = refreshed_slot;  // LAST2.

    FillMovingPattern(img, frame);
    int qp[2];
    size_t size[2];
    for (int i = 0; i < 2; ++i) {
      aom_codec_ctx_t *enc = i == 0 ? &enc_aliased : &enc_not_aliased;
      ASSERT_EQ(aom_codec_control(enc, AV1E_SET_SVC_REF_FRAME_CONFIG,
                                  i == 0 ? &aliased_cfg : &not_aliased_cfg),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_encode(enc, img, frame, 1, 0), AOM_CODEC_OK);
      aom_codec_iter_t iter = nullptr;
      const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(enc, &iter);
      ASSERT_NE(pkt, nullptr);
      ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
      size[i] = pkt->data.frame.sz;
      ASSERT_EQ(aom_codec_control(enc, AOME_GET_LAST_QUANTIZER, &qp[i]),
                AOM_CODEC_OK);
    }
    EXPECT_EQ(qp[0], qp[1]);
    EXPECT_EQ(size[0], size[1]);
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc_aliased), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_not_aliased), AOM_CODEC_OK);
}

// AV1E_SET_SVC_REF_FRAME_CONFIG: the ref_idx[] entries of references whose
// reference[] flag is 0 are don't-cares, and must not affect the encoding.
//
// This test runs two encoders with the same prediction structure (every frame
// predicts from the previous frame's reconstruction, using LAST only) that
// only differ in which buffer slots they use:
//  - "In place": every frame predicts from slot 0 and refreshes slot 0. The six
//    unused references also point to slot 0, which is what a zero-initialized
//    config gives (libaom's fixed SVC mode does the same for base layer frames
//    on the lowest spatial layer).
//  - "Ping-pong": frames alternate between predicting from slot 0 and
//    refreshing slot 1, and vice versa. The refreshed slot is aliased as LAST2
//    (like libaom's internal single layer RTC structure does) and the other
//    unused references point to the predicted slot.
// Both encoders must produce frames with identical QPs and sizes.
//
// Previously, the in-place encoder treated every frame as a golden and altref
// update, because the unused GOLDEN/BWDREF/ALTREF aliases pointed to the
// refreshed slot. How that affected the encoding depends on the rate control
// mode, see the tests below.
static void SvcRefFrameConfigUnusedAliasesTest(aom_rc_mode rc_mode) {
  constexpr int kNumFrames = 20;
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 320;
  cfg.g_h = 240;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = rc_mode;
  cfg.rc_target_bitrate = 300;

  aom_codec_ctx_t enc_in_place;
  aom_codec_ctx_t enc_ping_pong;
  ASSERT_EQ(aom_codec_enc_init(&enc_in_place, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_enc_init(&enc_ping_pong, iface, &cfg, 0), AOM_CODEC_OK);
  for (aom_codec_ctx_t *enc : { &enc_in_place, &enc_ping_pong }) {
    ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(enc, AOME_SET_CQ_LEVEL, 40), AOM_CODEC_OK);
    // Order hints are off, as is common for RTC. This also ensures that the
    // two encoders' frame headers have the same size.
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
              AOM_CODEC_OK);
  }
  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(img, nullptr);

  for (int frame = 0; frame < kNumFrames; ++frame) {
    SCOPED_TRACE(frame);
    aom_svc_ref_frame_config_t in_place_cfg = {};
    in_place_cfg.reference[0] = frame > 0;  // LAST.
    in_place_cfg.refresh[0] = 1;

    aom_svc_ref_frame_config_t ping_pong_cfg = {};
    const int predicted_slot = (frame + 1) % 2;
    const int refreshed_slot = frame % 2;
    for (int i = 0; i < 7; ++i) ping_pong_cfg.ref_idx[i] = predicted_slot;
    ping_pong_cfg.ref_idx[1] = refreshed_slot;  // LAST2.
    ping_pong_cfg.reference[0] = frame > 0;     // LAST.
    ping_pong_cfg.refresh[refreshed_slot] = 1;

    FillMovingPattern(img, frame);
    int qp[2];
    size_t size[2];
    for (int i = 0; i < 2; ++i) {
      aom_codec_ctx_t *enc = i == 0 ? &enc_in_place : &enc_ping_pong;
      ASSERT_EQ(aom_codec_control(enc, AV1E_SET_SVC_REF_FRAME_CONFIG,
                                  i == 0 ? &in_place_cfg : &ping_pong_cfg),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_encode(enc, img, frame, 1, 0), AOM_CODEC_OK);
      aom_codec_iter_t iter = nullptr;
      const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(enc, &iter);
      ASSERT_NE(pkt, nullptr);
      ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
      size[i] = pkt->data.frame.sz;
      ASSERT_EQ(aom_codec_control(enc, AOME_GET_LAST_QUANTIZER, &qp[i]),
                AOM_CODEC_OK);
    }
    EXPECT_EQ(qp[0], qp[1]);
    EXPECT_EQ(size[0], size[1]);
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc_in_place), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_ping_pong), AOM_CODEC_OK);
}

// In single layer CBR mode, among other things, the average inter frame QP is
// not updated on golden and altref updates.
TEST(EncodeAPI, SvcRefFrameConfigUnusedAliasesDoNotAffectEncodingInCbrMode) {
  SvcRefFrameConfigUnusedAliasesTest(AOM_CBR);
}

// In AOM_Q mode, golden and altref updates are encoded at a lower QP than the
// configured cq-level.
TEST(EncodeAPI, SvcRefFrameConfigUnusedAliasesDoNotAffectEncodingInQMode) {
  SvcRefFrameConfigUnusedAliasesTest(AOM_Q);
}

#if CONFIG_AV1_DECODER
// Encodes the next frame from `enc`, and decodes it with `dec`. Returns the
// decoder's status, and the size of the decoded frame in `decoded_w` and
// `decoded_h`.
static aom_codec_err_t EncodeAndDecodeFrame(
    aom_codec_ctx_t *enc, aom_codec_ctx_t *dec, const aom_image_t *img,
    aom_codec_pts_t pts, unsigned int *decoded_w, unsigned int *decoded_h) {
  *decoded_w = 0;
  *decoded_h = 0;
  EXPECT_EQ(aom_codec_encode(enc, img, pts, 1, 0), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(enc, &iter);
  EXPECT_NE(pkt, nullptr);
  if (pkt == nullptr) return AOM_CODEC_ERROR;
  EXPECT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
  const aom_codec_err_t status =
      aom_codec_decode(dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                       pkt->data.frame.sz, nullptr);
  if (status != AOM_CODEC_OK) return status;
  aom_codec_iter_t dec_iter = nullptr;
  const aom_image_t *decoded = aom_codec_get_frame(dec, &dec_iter);
  if (decoded != nullptr) {
    *decoded_w = decoded->d_w;
    *decoded_h = decoded->d_h;
  }
  return status;
}

// AV1E_SET_SVC_REF_FRAME_CONFIG: the ref_idx[] entries of references whose
// reference[] flag is 0 are don't-cares, even if they point to a slot that is
// not a valid reference for the current frame. The frame header signals all
// seven references though, and decoders (libaom, dav1d) reject a frame if any
// of them is more than 2x larger, or more than 16x smaller, than the frame.
//
// This test encodes two spatial layers, with the lower layer at 1/4 of the
// resolution of the upper layer. Each layer predicts from its own previous
// frame (LAST): slot 0 for the lower layer and slot 1 for the upper layer. The
// upper layer also predicts from the lower layer's frame (GOLDEN, slot 0). All
// unused references point to slot 1, which for the lower layer is a 4x larger
// frame from the upper layer, and so an invalid reference.
//
// Order hints are off, as is common for RTC. With order hints, unused
// references also affect the decoding process, so the encoder leaves them as
// configured, and the application must make sure that they are valid.
TEST(EncodeAPI, SvcRefFrameConfigUnusedRefIdxMayPointToInvalidReference) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 320;
  cfg.g_h = 240;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_target_bitrate = 400;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 2;
  svc_params.number_temporal_layers = 1;
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 4;
  svc_params.scaling_factor_num[1] = 1;
  svc_params.scaling_factor_den[1] = 1;
  svc_params.layer_target_bitrate[0] = 100;
  svc_params.layer_target_bitrate[1] = 300;
  svc_params.framerate_factor[0] = 1;
  for (int sl = 0; sl < 2; ++sl) {
    svc_params.min_quantizers[sl] = 0;
    svc_params.max_quantizers[sl] = 56;
  }
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(img, nullptr);

  for (int frame = 0; frame < 3; ++frame) {
    FillMovingPattern(img, frame);
    for (int sl = 0; sl < 2; ++sl) {
      SCOPED_TRACE(testing::Message() << "frame " << frame << ", layer " << sl);
      aom_svc_layer_id_t layer_id = {};
      layer_id.spatial_layer_id = sl;
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
                AOM_CODEC_OK);
      aom_svc_ref_frame_config_t ref_cfg = {};
      for (int i = 0; i < 7; ++i) ref_cfg.ref_idx[i] = 1;
      ref_cfg.ref_idx[0] = sl;  // LAST.
      ref_cfg.reference[0] = 1;
      if (sl == 1) {
        ref_cfg.ref_idx[3] = 0;  // GOLDEN.
        ref_cfg.reference[3] = 1;
      }
      ref_cfg.refresh[sl] = 1;
      ASSERT_EQ(
          aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
          AOM_CODEC_OK);
      unsigned int decoded_w;
      unsigned int decoded_h;
      EXPECT_EQ(
          EncodeAndDecodeFrame(&enc, &dec, img, frame, &decoded_w, &decoded_h),
          AOM_CODEC_OK)
          << aom_codec_error_detail(&dec);
    }
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Like the test above, but with a single layer that changes resolution. When
// a frame's size differs from the maximum size, the frame header may signal
// that it has the same size as one of its seven references. This must take
// the references that are actually signaled into account.
//
// The frames are 320x240, 160x120, 320x240 and 160x120. The last frame
// predicts from the 320x240 frame (LAST), and its unused references point to
// the slot holding the first 160x120 frame.
TEST(EncodeAPI, SvcRefFrameConfigUnusedRefIdxWithResolutionChange) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 320;
  cfg.g_h = 240;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_target_bitrate = 300;
  // Allows changing the resolution without key frames.
  cfg.g_forced_max_frame_width = 320;
  cfg.g_forced_max_frame_height = 240;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 9), AOM_CODEC_OK);
  // Order hints are off, as is common for RTC.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);

  struct FrameConfig {
    unsigned int width;
    unsigned int height;
    int predicted_slot;
    int refreshed_slot;
    int unused_slot;
  };
  // Frame 0 is a key frame, which refreshes all slots.
  constexpr FrameConfig kFrames[] = { { 320, 240, 0, 0, 0 },
                                      { 160, 120, 0, 1, 0 },
                                      { 320, 240, 1, 0, 1 },
                                      { 160, 120, 0, 2, 1 } };
  for (int frame = 0; frame < 4; ++frame) {
    SCOPED_TRACE(frame);
    const FrameConfig &config = kFrames[frame];
    cfg.g_w = config.width;
    cfg.g_h = config.height;
    ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
    aom_svc_ref_frame_config_t ref_cfg = {};
    for (int i = 0; i < 7; ++i) ref_cfg.ref_idx[i] = config.unused_slot;
    ref_cfg.ref_idx[0] = config.predicted_slot;  // LAST.
    ref_cfg.reference[0] = frame > 0;
    ref_cfg.refresh[config.refreshed_slot] = 1;
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
              AOM_CODEC_OK);
    aom_image_t *img =
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
    ASSERT_NE(img, nullptr);
    FillMovingPattern(img, frame);
    unsigned int decoded_w;
    unsigned int decoded_h;
    EXPECT_EQ(
        EncodeAndDecodeFrame(&enc, &dec, img, frame, &decoded_w, &decoded_h),
        AOM_CODEC_OK)
        << aom_codec_error_detail(&dec);
    EXPECT_EQ(decoded_w, config.width);
    EXPECT_EQ(decoded_h, config.height);
    // Only frame 0 is a key frame.
    int ref_updates = 0;
    ASSERT_EQ(aom_codec_control(&dec, AOMD_GET_LAST_REF_UPDATES, &ref_updates),
              AOM_CODEC_OK);
    EXPECT_EQ(ref_updates, frame == 0 ? 0xff : 1 << config.refreshed_slot);
    aom_img_free(img);
  }

  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // CONFIG_AV1_DECODER

#if CONFIG_AV1_DECODER
// Two level noise that is the same for the same seed and position.
static uint8_t NoisePixel(int seed, int r, int c) {
  // 64 bit math, since the integer sanitizer reports unsigned wraparound.
  uint64_t h = (static_cast<uint64_t>(seed) * 2654435761u ^
                static_cast<uint64_t>(r / 2) * 40503u ^
                static_cast<uint64_t>(c / 2) * 2246822519u) &
               0xffffffffu;
  h ^= h >> 13;
  h = (h * 0x5bd1e995u) & 0xffffffffu;
  h ^= h >> 15;
  return (h & 1) ? 220 : 40;
}

// Fills a 64x64 frame. Frame 0 becomes GOLDEN and frame 1 LAST. In frame 2
// the text in the left half has moved up by 8 rows since frame 1 and has a
// new color, which GOLDEN has at the same place.
static void FillMovedTextNewColor(aom_image_t *img, int frame) {
  constexpr int kShift = 8;
  constexpr int kText = 7;
  const int background = frame == 1 ? 2 : 1;
  for (int r = 0; r < 64; ++r) {
    uint8_t *const row = img->planes[AOM_PLANE_Y] + r * img->stride[0];
    for (int c = 0; c < 64; ++c) {
      uint8_t v = NoisePixel(background, r, c);
      if (c < 32) {
        if (frame == 0 && r < 32) v = NoisePixel(3, r, c);
        if (frame == 1 && r >= kShift && r < 32 + kShift) {
          v = NoisePixel(kText, r - kShift, c);
        }
        if (frame == 2 && r < 32) v = NoisePixel(kText, r, c);
      }
      row[c] = v;
    }
  }
  for (int plane = AOM_PLANE_U; plane <= AOM_PLANE_V; ++plane) {
    const uint8_t old_color = plane == AOM_PLANE_U ? 100 : 150;
    const uint8_t new_color = plane == AOM_PLANE_U ? 150 : 100;
    for (int r = 0; r < aom_img_plane_height(img, plane); ++r) {
      uint8_t *const row = img->planes[plane] + r * img->stride[plane];
      const int luma_r = r << img->y_chroma_shift;
      for (int c = 0; c < aom_img_plane_width(img, plane); ++c) {
        uint8_t v = 128;
        if ((c << img->x_chroma_shift) < 32) {
          if (frame == 0 && luma_r < 32 + 2 * kShift) v = new_color;
          if (frame == 1 && luma_r >= kShift && luma_r < 32 + kShift) {
            v = old_color;
          }
          if (frame == 2 && luma_r < 32) v = new_color;
        }
        row[c] = v;
      }
    }
  }
}

// LAST is the best reference for the moved text. The identity transform test
// must measure the chroma of LAST, not of the reference searched last.
TEST(EncodeAPI, ScreenIdtxChromaOfBestReference) {
  for (const bool is_444 : { false, true }) {
    for (int speed = 7; speed <= 11; ++speed) {
      SCOPED_TRACE(testing::Message()
                   << (is_444 ? "4:4:4" : "4:2:0") << ", speed " << speed);
      aom_codec_iface_t *const iface = aom_codec_av1_cx();
      aom_codec_enc_cfg_t cfg;
      ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
                AOM_CODEC_OK);
      cfg.g_w = 64;
      cfg.g_h = 64;
      cfg.g_profile = is_444 ? 1 : 0;
      cfg.g_lag_in_frames = 0;
      cfg.rc_end_usage = AOM_CBR;
      cfg.rc_target_bitrate = 1000;
      aom_codec_ctx_t enc;
      ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
      ASSERT_EQ(
          aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
          AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
      // The identity transform test needs the inter prediction kept.
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_WARPED_MOTION, 0),
                AOM_CODEC_OK);
      // Decode to 8 bit buffers even when FORCE_HIGHBITDEPTH_DECODING is on.
      aom_codec_dec_cfg_t dec_cfg = {};
      dec_cfg.allow_lowbitdepth = 1;
      aom_codec_ctx_t dec;
      ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
                AOM_CODEC_OK);
      aom_image_t *img =
          aom_img_alloc(nullptr, is_444 ? AOM_IMG_FMT_I444 : AOM_IMG_FMT_I420,
                        cfg.g_w, cfg.g_h, 1);
      ASSERT_NE(img, nullptr);

      int max_diff = 0;
      for (int frame = 0; frame < 3; ++frame) {
        FillMovedTextNewColor(img, frame);
        ASSERT_EQ(aom_codec_encode(&enc, img, frame, 1, 0), AOM_CODEC_OK);
        aom_codec_iter_t iter = nullptr;
        const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter);
        ASSERT_NE(pkt, nullptr);
        ASSERT_EQ(aom_codec_decode(
                      &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                      pkt->data.frame.sz, nullptr),
                  AOM_CODEC_OK);
        aom_codec_iter_t dec_iter = nullptr;
        const aom_image_t *decoded = aom_codec_get_frame(&dec, &dec_iter);
        ASSERT_NE(decoded, nullptr);
        if (frame < 2) continue;
        for (int plane = AOM_PLANE_U; plane <= AOM_PLANE_V; ++plane) {
          for (int r = 0; r < aom_img_plane_height(img, plane); ++r) {
            const uint8_t *const src =
                img->planes[plane] + r * img->stride[plane];
            const uint8_t *const out =
                decoded->planes[plane] + r * decoded->stride[plane];
            for (int c = 0; c < aom_img_plane_width(img, plane); ++c) {
              const int diff = std::abs(src[c] - out[c]);
              if (diff > max_diff) max_diff = diff;
            }
          }
        }
      }
      // The new color is 50 away from the old one.
      EXPECT_LT(max_diff, 25);

      aom_img_free(img);
      ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
    }
  }
}
#endif  // CONFIG_AV1_DECODER

// Verify that when handle_inter_mode_nonrd() reuses the superblock motion
// vector (x->sb_me_mv, searched relative to zero) for NEWMV on screen content,
// the vector is clamped to the valid subpel range relative to the block's
// reference MV predictor (ref_mv) so that |mv - ref_mv| does not exceed MV_MAX.
TEST(EncodeAPI, NonrdSbMeForcedNewmvRange) {
  // At >= 4K resolution (width * height >= 3840 * 2160),
  // do_int_pro_motion_estimation() doubles the screen-content search window
  // from 512 to 1024 full-pel pixels ([-1024, +1023] relative to (0, 0)).
  // Use a portrait 2160x3840 frame so +/-1023 pixel vertical displacements
  // stay well within the frame height.
  constexpr int kWidth = 2160;
  constexpr int kHeight = 3840;
  constexpr int kActiveW = 128;
  constexpr int kActiveH = 2312;

  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_min_quantizer = 1;
  cfg.rc_max_quantizer = 1;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 7), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_QUANTIZER_ONE_PASS, 1),
            AOM_CODEC_OK);

  aom_image_t *img0 =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  aom_image_t *img1 =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  ASSERT_NE(img0, nullptr);
  ASSERT_NE(img1, nullptr);
  FillImage(img0, 128);
  FillImage(img1, 128);

  // Fill a 128-px wide strip (one superblock column) of the keyframe (img0)
  // with random luma values so that displaced copies in img1 have a unique
  // zero-SAD match and a large zero-MV SAD.
  ::libaom_test::ACMRandom rnd(::libaom_test::ACMRandom::DeterministicSeed());
  for (int y = 0; y < kActiveH; ++y) {
    uint8_t *const row0 = img0->planes[AOM_PLANE_Y] + y * img0->stride[0];
    for (int x = 0; x < kActiveW; ++x) {
      row0[x] = rnd.Rand8();
    }
  }

  // Construct three vertically adjacent superblock regions in img1 (delta
  // frame) to produce an unrepresentable MV difference if x->sb_me_mv is not
  // clamped relative to ref_mv:
  //
  // 1. y in [0, 1152): copied from img0 at y + 1023 (dy = +1023 px).
  //    do_int_pro_motion_estimation() searches [-1024, +1023] relative to
  //    (0, 0), finds the exact match, and sets x->sb_me_mv = (+8184, 0)
  //    (+1023 px in 1/8-pel units).
  //
  // 2. y in [1152, 1280): copied from img0 at y + 1031 (dy = +1031 px).
  //    Because +1031 px is outside int_pro's [-1024, +1023] window around
  //    (0, 0), x->sb_me_block is not set. Instead, normal NEWMV motion search
  //    (search_new_mv()) starts from the top neighbor's predictor
  //    ref_mv = (+8184, 0) (+1023 px) and steps +8 px to find the exact match
  //    at mv = (+8248, 0) (+1031 px).
  //
  // 3. y in [1280, 1408): copied from img0 at y - 1023 (dy = -1023 px).
  //    At y >= 1280, -1023 px upward is inside img0, so int_pro ME finds the
  //    exact match relative to (0, 0) and sets x->sb_me_block = 1 with
  //    x->sb_me_mv = (-8184, 0) (-1023 px). However, this superblock's coding
  //    predictor from its top neighbor (region 2) is ref_mv = (+8248, 0)
  //    (+1031 px). Without clamping x->sb_me_mv relative to ref_mv in
  //    handle_inter_mode_nonrd(), NEWMV encodes the difference:
  //      mv_diff.row = -8184 - 8248 = -16432 (-2054 px)
  //    which exceeds MV_MAX (16383, +/-2047.875 px) and triggers
  //    Assertion `c <= MV_CLASS_10' failed in av1_get_mv_class().
  for (int y = 0; y < 1408; ++y) {
    const int dy = (y < 1152) ? 1023 : (y < 1280) ? 1031 : -1023;
    memcpy(img1->planes[AOM_PLANE_Y] + y * img1->stride[0],
           img0->planes[AOM_PLANE_Y] + (y + dy) * img0->stride[0], kActiveW);
  }

  ASSERT_EQ(aom_codec_encode(&enc, img0, 0, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, img1, 1, 1, 0), AOM_CODEC_OK);

  aom_img_free(img1);
  aom_img_free(img0);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if CONFIG_AV1_HIGHBITDEPTH
// A test that reproduces issues.oss-fuzz.com/issues/572842743: signed integer
// overflow in fill_variance_tree_leaves().
TEST(EncodeAPI, Avg16x16IntegerOverflow) {
  // clang-format off
  // YUV 4:2:0
  // Layer 0: 16x1
  // Y height is padded to the even number 2. There is an unused last row,
  // set to 0.
  constexpr unsigned short kBuffer0[16 * 2 + 8 * 1 + 8 * 1] = {
    // Y plane
    667, 1, 2591, 1134, 725, 1, 0, 4095, 4095, 0, 0, 2417, 2721, 1, 1, 4095,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // U plane
    3238, 0, 1548, 4095, 4095, 0, 3545, 4095,
    // V plane
    3859, 413, 4095, 1, 3692, 3398, 0, 1,
  };
  // Layer 1: 2x1
  // Y height is padded to the even number 2. There is an unused last row,
  // set to 0.
  constexpr unsigned short kBuffer1[2 * 2 + 1 * 1 + 1 * 1] = {
    // Y plane
    2293, 1918,
    0, 0,
    // U plane
    0,
    // V plane
    71,
  };
  // Layer 2: 2x2
  constexpr unsigned short kBuffer2[2 * 2 + 1 * 1 + 1 * 1] = {
    // Y plane
    1, 4095,
    1, 4095,
    // U plane
    1,
    // V plane
    0,
  };
  // Layer 3: 18x28
  constexpr unsigned short kBuffer3[18 * 28 + 9 * 14 + 9 * 14] = {
    // Y plane
    3318, 1, 4095, 1, 0, 1, 4095, 1, 2987, 4095, 1993, 0, 0, 1, 0, 0, 0, 4095,
    4095, 4095, 1, 3467, 2171, 3082, 1, 4095, 0, 0, 0, 2776, 1, 4095, 4095, 947, 0, 4095,
    382, 0, 0, 4095, 1, 4095, 4095, 4095, 1, 4095, 0, 4095, 1603, 0, 1547, 1123, 1, 2206,
    1, 4095, 3963, 1440, 0, 1, 4095, 1, 2179, 3181, 4095, 1708, 4095, 0, 3401, 0, 4095, 0,
    805, 0, 0, 2330, 2496, 1, 1, 0, 4095, 1, 1, 4095, 1, 4095, 2606, 1675, 0, 1858,
    0, 2061, 0, 3599, 0, 0, 4095, 3121, 1, 4095, 1, 0, 1, 3253, 638, 4095, 2792, 1,
    0, 4095, 4095, 1, 1, 1709, 1, 4095, 4095, 1, 4095, 4095, 1, 4095, 1926, 0, 0, 4063,
    2893, 4095, 0, 4095, 4095, 0, 3581, 4095, 0, 4095, 0, 0, 340, 0, 3213, 4095, 0, 788,
    1, 0, 0, 1, 2601, 4095, 1, 0, 2577, 4095, 0, 0, 1891, 3700, 0, 1427, 1, 4095,
    47, 4095, 4095, 3451, 4095, 1, 0, 4095, 0, 4095, 4095, 4095, 1, 1, 1, 4095, 0, 0,
    1, 0, 1, 0, 3737, 1, 1280, 0, 1, 4095, 0, 2845, 1, 2079, 3417, 4095, 1972, 4095,
    1, 1, 4095, 4095, 0, 4075, 1, 3985, 0, 4095, 3462, 2080, 1, 0, 0, 0, 1, 1,
    482, 4095, 0, 2107, 4095, 2548, 1, 4095, 1226, 3702, 2396, 4095, 4095, 1, 0, 1, 3669, 1,
    2368, 2328, 0, 4095, 1, 0, 4095, 4095, 0, 0, 0, 4095, 4095, 2099, 0, 1649, 85, 4095,
    1, 3100, 4095, 0, 4095, 0, 1, 4095, 0, 4095, 0, 0, 1, 1, 4095, 1064, 4095, 0,
    1, 4095, 1, 3493, 650, 1, 0, 0, 1255, 2397, 0, 0, 1, 0, 0, 1, 3374, 65,
    1, 1, 0, 4095, 845, 0, 0, 0, 1, 4095, 1, 4095, 0, 808, 1, 4095, 4095, 2222,
    2031, 143, 1, 578, 1, 4095, 0, 340, 4095, 0, 4095, 1, 1, 0, 1470, 0, 4095, 0,
    1, 1746, 0, 1, 1, 1, 1, 1306, 4095, 0, 0, 3963, 4095, 4095, 1, 447, 0, 0,
    1, 1, 4095, 0, 4095, 4095, 3247, 4095, 1, 3663, 1, 4095, 4095, 0, 1592, 1, 142, 0,
    1, 4095, 4095, 1, 0, 4095, 450, 1, 1, 0, 4095, 1517, 1, 1, 3380, 1, 0, 2773,
    4095, 1434, 1, 0, 1, 0, 4095, 1, 1286, 4095, 3051, 3618, 361, 4095, 0, 4095, 1470, 0,
    0, 1, 0, 0, 3354, 1, 0, 4095, 2693, 1, 4095, 0, 0, 2809, 1, 845, 0, 2463,
    4095, 3093, 4095, 1, 1, 4095, 1485, 1, 0, 1, 1839, 0, 0, 1, 1, 2195, 1, 4095,
    4095, 528, 4095, 0, 228, 4095, 1, 4, 0, 4095, 1, 1, 2550, 1, 0, 1, 1, 0,
    1, 4095, 0, 4095, 3309, 2151, 0, 0, 1, 1, 1538, 1, 1, 1, 0, 4095, 1, 1,
    0, 4095, 1919, 1, 1, 4095, 1, 0, 3499, 4095, 4095, 4095, 1, 0, 768, 0, 1836, 1,
    1001, 2602, 3353, 1, 1007, 4095, 1298, 2329, 1, 1, 4095, 0, 3714, 0, 0, 1, 0, 0,
    // U plane
    4095, 1, 1, 1, 1753, 1, 1, 4095, 1,
    4024, 1, 0, 1, 1, 4095, 4095, 4095, 1,
    1721, 3999, 1, 2306, 1, 4095, 852, 4095, 2860,
    0, 4095, 1, 0, 2168, 1, 0, 1, 4095,
    0, 0, 1050, 0, 1, 1, 1, 4095, 589,
    4095, 1, 0, 0, 1427, 2419, 309, 4095, 1,
    1, 1, 4095, 1, 0, 0, 4095, 2111, 1,
    4095, 1, 710, 2455, 1363, 1, 1, 0, 1,
    4095, 4052, 2456, 4095, 1, 4095, 4095, 3442, 2167,
    0, 0, 1, 4095, 0, 2405, 0, 2904, 3209,
    1043, 1, 2524, 4095, 1495, 0, 4095, 4095, 1,
    0, 85, 4095, 3958, 1, 0, 4095, 3844, 0,
    4095, 2945, 2169, 3612, 4095, 4095, 301, 0, 3483,
    2516, 0, 2902, 4095, 1, 4095, 0, 1, 2402,
    // V plane
    1, 1, 0, 1652, 0, 0, 3167, 4095, 1,
    1, 4095, 0, 4095, 1, 434, 1103, 4095, 0,
    907, 1, 0, 4095, 0, 0, 0, 0, 1,
    4095, 4095, 1, 2003, 1, 1082, 1, 1, 4095,
    1113, 0, 1659, 0, 0, 1002, 0, 0, 3990,
    0, 1, 0, 1, 2948, 0, 1489, 4095, 4095,
    1, 4095, 1, 1, 1, 2093, 2901, 4095, 3901,
    1, 4009, 4095, 576, 0, 4095, 0, 2648, 1,
    4095, 3527, 4095, 4095, 2285, 1, 0, 0, 1,
    1259, 2927, 0, 0, 3691, 4095, 0, 4095, 0,
    2735, 4095, 937, 4095, 1013, 1, 1, 4095, 1,
    4095, 1575, 0, 1, 0, 4095, 0, 4095, 2377,
    2204, 4095, 2193, 0, 0, 4066, 4095, 0, 2220,
    1, 3545, 1, 1, 0, 1170, 4095, 3778, 4095,
  };
  // clang-format on

  aom_image_t img;
  EXPECT_EQ(&img, aom_img_wrap(&img, AOM_IMG_FMT_I42016, 16, 1, 1,
                               reinterpret_cast<unsigned char *>(
                                   const_cast<unsigned short *>(kBuffer0))));

  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME));
  cfg.rc_end_usage = AOM_CBR;
  cfg.g_profile = 2;
  cfg.g_bit_depth = AOM_BITS_12;
  cfg.g_input_bit_depth = 12;
  cfg.g_w = 16;
  cfg.g_h = 1;
  cfg.g_forced_max_frame_width = 18;
  cfg.g_forced_max_frame_height = 28;
  cfg.g_limit = 4;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 40;
  cfg.rc_min_quantizer = 57;
  cfg.rc_max_quantizer = 63;
  aom_codec_ctx_t enc;
  ASSERT_EQ(AOM_CODEC_OK,
            aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_control(&enc, AV1E_SET_TILE_ROWS, 5));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, 2));
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_control(&enc, AOME_SET_NUMBER_SPATIAL_LAYERS, 4));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_control(&enc, AOME_SET_CPUUSED, 9));
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_control(&enc, AV1E_SET_COLOR_RANGE, AOM_CR_FULL_RANGE));
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_control(&enc, AOME_SET_TUNING, AOM_TUNE_IQ));
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_control(&enc, AV1E_SET_ENABLE_RESTORATION, 0));

  // Encode frame
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_control(&enc, AOME_SET_SPATIAL_LAYER_ID, 0));
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, &img, 0, 1, 0));
  aom_codec_iter_t iter = nullptr;
  const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter);
  ASSERT_NE(pkt, nullptr);
  EXPECT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
  pkt = aom_codec_get_cx_data(&enc, &iter);
  ASSERT_EQ(pkt, nullptr);

  // Encode frame
  EXPECT_EQ(&img, aom_img_wrap(&img, AOM_IMG_FMT_I42016, 2, 1, 1,
                               reinterpret_cast<unsigned char *>(
                                   const_cast<unsigned short *>(kBuffer1))));
  cfg.g_w = 2;
  cfg.g_h = 1;
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_set(&enc, &cfg));
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_control(&enc, AOME_SET_SPATIAL_LAYER_ID, 1));
  aom_enc_frame_flags_t encode_flags =
      AOM_EFLAG_NO_REF_GF | AOM_EFLAG_NO_REF_ARF | AOM_EFLAG_NO_REF_BWD |
      AOM_EFLAG_NO_REF_ARF2 | AOM_EFLAG_NO_UPD_GF | AOM_EFLAG_NO_UPD_ARF;
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, &img, 0, 1, encode_flags));
  iter = nullptr;
  pkt = aom_codec_get_cx_data(&enc, &iter);
  ASSERT_NE(pkt, nullptr);
  EXPECT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
  pkt = aom_codec_get_cx_data(&enc, &iter);
  EXPECT_EQ(pkt, nullptr);

  // Encode frame
  EXPECT_EQ(&img, aom_img_wrap(&img, AOM_IMG_FMT_I42016, 2, 2, 1,
                               reinterpret_cast<unsigned char *>(
                                   const_cast<unsigned short *>(kBuffer2))));
  cfg.g_w = 2;
  cfg.g_h = 2;
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_set(&enc, &cfg));
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_control(&enc, AOME_SET_SPATIAL_LAYER_ID, 2));
  encode_flags = AOM_EFLAG_NO_REF_GF | AOM_EFLAG_NO_REF_ARF |
                 AOM_EFLAG_NO_REF_BWD | AOM_EFLAG_NO_REF_ARF2 |
                 AOM_EFLAG_NO_UPD_GF | AOM_EFLAG_NO_UPD_ARF;
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, &img, 0, 1, encode_flags));
  iter = nullptr;
  pkt = aom_codec_get_cx_data(&enc, &iter);
  ASSERT_NE(pkt, nullptr);
  EXPECT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
  pkt = aom_codec_get_cx_data(&enc, &iter);
  EXPECT_EQ(pkt, nullptr);

  // Encode frame
  EXPECT_EQ(&img, aom_img_wrap(&img, AOM_IMG_FMT_I42016, 18, 28, 1,
                               reinterpret_cast<unsigned char *>(
                                   const_cast<unsigned short *>(kBuffer3))));
  cfg.g_w = 18;
  cfg.g_h = 28;
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_enc_config_set(&enc, &cfg));
  EXPECT_EQ(AOM_CODEC_OK,
            aom_codec_control(&enc, AOME_SET_SPATIAL_LAYER_ID, 3));
  encode_flags = AOM_EFLAG_NO_REF_GF | AOM_EFLAG_NO_REF_ARF |
                 AOM_EFLAG_NO_REF_BWD | AOM_EFLAG_NO_REF_ARF2 |
                 AOM_EFLAG_NO_UPD_GF | AOM_EFLAG_NO_UPD_ARF;
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, &img, 0, 1, encode_flags));
  iter = nullptr;
  pkt = aom_codec_get_cx_data(&enc, &iter);
  ASSERT_NE(pkt, nullptr);
  EXPECT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
  pkt = aom_codec_get_cx_data(&enc, &iter);
  EXPECT_EQ(pkt, nullptr);

  // Flush encoder
  EXPECT_EQ(AOM_CODEC_OK, aom_codec_encode(&enc, nullptr, 0, 1, 0));
  iter = nullptr;
  pkt = aom_codec_get_cx_data(&enc, &iter);
  EXPECT_EQ(pkt, nullptr);

  EXPECT_EQ(AOM_CODEC_OK, aom_codec_destroy(&enc));
}

// Verifies that validate_img() rejects high bit-depth images whose plane
// pointers or byte strides are not 2-byte aligned.
// Bug: 578678096
TEST(EncodeAPI, HighbdMisalignedPlanesAndStrides) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;

  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);

  const unsigned int kWidth = 64;
  const unsigned int kHeight = 64;
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_bit_depth = AOM_BITS_10;
  cfg.g_input_bit_depth = 10;
  cfg.g_lag_in_frames = 0;

  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 6), AOM_CODEC_OK);

  std::vector<uint16_t> buf(kWidth * kHeight * 3, 0);
  uint8_t *const base = reinterpret_cast<uint8_t *>(buf.data());

  aom_image_t img;
  memset(&img, 0, sizeof(img));
  ASSERT_EQ(aom_img_wrap(&img, AOM_IMG_FMT_I42016, kWidth, kHeight, 2, base),
            &img);
  uint8_t *const orig_planes[3] = { img.planes[AOM_PLANE_Y],
                                    img.planes[AOM_PLANE_U],
                                    img.planes[AOM_PLANE_V] };
  const int orig_strides[3] = { img.stride[AOM_PLANE_Y],
                                img.stride[AOM_PLANE_U],
                                img.stride[AOM_PLANE_V] };
  auto reset_valid_img = [&]() {
    for (int plane = 0; plane < 3; ++plane) {
      img.planes[plane] = orig_planes[plane];
      img.stride[plane] = orig_strides[plane];
    }
  };

  // 1. Odd plane pointers on Y, U, or V must be rejected.
  for (int plane = 0; plane < 3; ++plane) {
    reset_valid_img();
    img.planes[plane] += 1;
    EXPECT_EQ(
        aom_codec_encode(&enc, &img, /*pts=*/0, /*duration=*/1, /*flags=*/0),
        AOM_CODEC_INVALID_PARAM);
  }

  // 2. Odd byte strides on Y or U/V must be rejected.
  reset_valid_img();
  img.stride[AOM_PLANE_Y] += 1;
  EXPECT_EQ(
      aom_codec_encode(&enc, &img, /*pts=*/0, /*duration=*/1, /*flags=*/0),
      AOM_CODEC_INVALID_PARAM);

  reset_valid_img();
  img.stride[AOM_PLANE_U] += 1;
  img.stride[AOM_PLANE_V] += 1;
  EXPECT_EQ(
      aom_codec_encode(&enc, &img, /*pts=*/0, /*duration=*/1, /*flags=*/0),
      AOM_CODEC_INVALID_PARAM);

  // 3. Valid 2-byte aligned planes and strides succeed.
  reset_valid_img();
  EXPECT_EQ(
      aom_codec_encode(&enc, &img, /*pts=*/0, /*duration=*/1, /*flags=*/0),
      AOM_CODEC_OK);

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// A test that reproduces b/580524406: signed integer overflow when computing
// (9 * avg_64x64) in av1_choose_var_based_partitioning().
TEST(EncodeAPI, Avg64x64IntegerOverflow) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_threads = 16;
  cfg.g_profile = 2;
  cfg.g_w = 729;
  cfg.g_h = 806;
  cfg.g_forced_max_frame_width = cfg.g_w;
  cfg.g_forced_max_frame_height = cfg.g_h;
  cfg.g_bit_depth = AOM_BITS_12;
  cfg.g_input_bit_depth = 12;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 1000 * 1000;  // microseconds
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_CBR;
  cfg.rc_min_quantizer = 2;
  cfg.rc_max_quantizer = 58;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 7), AOM_CODEC_OK);

  // Encode a gray 12-bit 4:2:0 key frame.
  aom_image_t *const image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(image, nullptr);
  const uint16_t kGray = 1 << 11;
  for (int plane = 0; plane < 3; ++plane) {
    const unsigned int w = aom_img_plane_width(image, plane);
    const unsigned int h = aom_img_plane_height(image, plane);
    for (unsigned int i = 0; i < h; ++i) {
      uint16_t *const row = reinterpret_cast<uint16_t *>(
          image->planes[plane] + i * image->stride[plane]);
      for (unsigned int j = 0; j < w; ++j) row[j] = kGray;
    }
  }
  ASSERT_EQ(aom_codec_encode(&enc, image, 0, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  const aom_codec_cx_pkt_t *pkt;
  while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
    ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
    ASSERT_EQ(pkt->data.frame.flags & AOM_FRAME_IS_KEY, AOM_FRAME_IS_KEY);
  }
  aom_img_free(image);

  // Flush the encoder.
  bool got_data;
  do {
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
    got_data = false;
    iter = nullptr;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      ASSERT_EQ(pkt->kind, AOM_CODEC_CX_FRAME_PKT);
      got_data = true;
    }
  } while (got_data);

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Reproduces signed integer overflow in av1_choose_var_based_partitioning()
// when 12-bit inter-frame variance in get_variance() exceeds INT_MAX and wraps
// negative, causing max_var_64x64 - min_var_64x64 to overflow int.
TEST(EncodeAPI, VarBasedPart12BitVarianceOverflow) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_profile = 2;
  cfg.g_w = 128;
  cfg.g_h = 128;
  cfg.g_bit_depth = AOM_BITS_12;
  cfg.g_input_bit_depth = 12;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_min_quantizer = 2;
  cfg.rc_max_quantizer = 2;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, 2), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SUPERBLOCK_SIZE,
                              AOM_SUPERBLOCK_SIZE_128X128),
            AOM_CODEC_OK);

  aom_image_t *const img0 =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, cfg.g_w, cfg.g_h, 1);
  aom_image_t *const img1 =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I42016, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(img0, nullptr);
  ASSERT_NE(img1, nullptr);

  // Fill chroma planes with mid-gray.
  for (int plane = 1; plane < 3; ++plane) {
    const unsigned int w = aom_img_plane_width(img0, plane);
    const unsigned int h = aom_img_plane_height(img0, plane);
    for (unsigned int y = 0; y < h; ++y) {
      uint16_t *const row0 = reinterpret_cast<uint16_t *>(
          img0->planes[plane] + y * img0->stride[plane]);
      uint16_t *const row1 = reinterpret_cast<uint16_t *>(
          img1->planes[plane] + y * img1->stride[plane]);
      for (unsigned int x = 0; x < w; ++x) {
        row0[x] = 2048;
        row1[x] = 2048;
      }
    }
  }

  // Construct a 32x32 checkerboard in the top two 64x64 blocks so that every
  // 16x16 and 32x32 sub-block has zero variance (keeping force_split[0] ==
  // PART_EVAL_ALL), while the 64x64 inter-frame residual is +/-2890 in the
  // left block (variance ~ 2.138e9 < INT_MAX) and +/-2910 in the right block
  // (variance ~ 2.168e9 > INT_MAX, wrapping to ~ -2.127e9 without clamping).
  for (unsigned int y = 0; y < cfg.g_h; ++y) {
    uint16_t *const row0 = reinterpret_cast<uint16_t *>(
        img0->planes[AOM_PLANE_Y] + y * img0->stride[AOM_PLANE_Y]);
    uint16_t *const row1 = reinterpret_cast<uint16_t *>(
        img1->planes[AOM_PLANE_Y] + y * img1->stride[AOM_PLANE_Y]);
    for (unsigned int x = 0; x < cfg.g_w; ++x) {
      if (y < 64) {
        const bool high = (((x >> 5) ^ (y >> 5)) & 1) != 0;
        const uint16_t delta = (x < 64) ? 2890 : 2910;
        row0[x] = high ? 4095 : 0;
        row1[x] = high ? static_cast<uint16_t>(4095 - delta) : delta;
      } else {
        row0[x] = 0;
        row1[x] = 0;
      }
    }
  }

  ASSERT_EQ(aom_codec_encode(&enc, img0, 0, 1, AOM_EFLAG_FORCE_KF),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, img1, 1, 1, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);

  aom_img_free(img1);
  aom_img_free(img0);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if !CONFIG_REALTIME_ONLY
// Regression test for b/585314885: Signed 32-bit arithmetic right shift in
// selfguided CalcAB() for 12-bit bright flat regions corrupted flt0/flt1 and
// caused a 64-bit signed integer overflow in get_proj_subspace().
TEST(EncodeAPI, Highbd12BitSelfguidedOverflow) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_profile = 2;
  cfg.g_w = 247;
  cfg.g_h = 1;
  cfg.g_bit_depth = AOM_BITS_12;
  cfg.g_input_bit_depth = 12;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_Q;

  aom_codec_ctx_t enc_ctx;
  ASSERT_EQ(
      aom_codec_enc_init(&enc_ctx, iface, &cfg, AOM_CODEC_USE_HIGHBITDEPTH),
      AOM_CODEC_OK);
  struct CodecDeleter {
    void operator()(aom_codec_ctx_t *c) const { aom_codec_destroy(c); }
  };
  std::unique_ptr<aom_codec_ctx_t, CodecDeleter> enc(&enc_ctx);
  ASSERT_EQ(aom_codec_control(enc.get(), AOME_SET_CPUUSED, 4), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc.get(), AOME_SET_CQ_LEVEL, 32), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc.get(), AV1E_SET_ENABLE_RESTORATION, 1),
            AOM_CODEC_OK);

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> image(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I44416, cfg.g_w, cfg.g_h, 1),
      &aom_img_free);
  ASSERT_NE(image.get(), nullptr);
  for (int plane = 0; plane < 3; ++plane) {
    const int w = aom_img_plane_width(image.get(), plane);
    const int h = aom_img_plane_height(image.get(), plane);
    for (int i = 0; i < h; ++i) {
      Memset16(image->planes[plane] + i * image->stride[plane], 2313,
               static_cast<size_t>(w));
    }
  }
  Memset16(image->planes[AOM_PLANE_Y], 1086, 1);
  Memset16(image->planes[AOM_PLANE_Y] + sizeof(uint16_t), 0, 1);

  ASSERT_NO_FATAL_FAILURE(EncodeOne(enc.get(), image.get(), 0));
  image.reset();

  ASSERT_EQ(aom_codec_encode(enc.get(), nullptr, 0, 0, 0), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  while (aom_codec_get_cx_data(enc.get(), &iter) != nullptr) {
  }

  ASSERT_EQ(aom_codec_destroy(enc.release()), AOM_CODEC_OK);
}
#endif  // !CONFIG_REALTIME_ONLY
#endif  // CONFIG_AV1_HIGHBITDEPTH

static void InitRealtimeCbrCyclicRefreshEncoder(unsigned int width,
                                                unsigned int height,
                                                aom_codec_enc_cfg_t *cfg,
                                                aom_codec_ctx_t *enc) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  ASSERT_EQ(aom_codec_enc_config_default(iface, cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg->g_w = width;
  cfg->g_h = height;
  cfg->g_lag_in_frames = 0;
  cfg->rc_end_usage = AOM_CBR;
  cfg->rc_target_bitrate = 500;
  cfg->rc_min_quantizer = 20;
  cfg->rc_max_quantizer = 56;

  ASSERT_EQ(aom_codec_enc_init(enc, iface, cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
}

static void EncodeSuperframe(aom_codec_ctx_t *enc, aom_image_t *img,
                             aom_codec_pts_t pts, int num_sl,
                             aom_enc_frame_flags_t sl0_flags = 0) {
  for (int sl = 0; sl < num_sl; ++sl) {
    aom_svc_layer_id_t layer_id = {};
    layer_id.spatial_layer_id = sl;
    ASSERT_EQ(aom_codec_control(enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
              AOM_CODEC_OK);
    ASSERT_NO_FATAL_FAILURE(EncodeOne(enc, img, pts, sl == 0 ? sl0_flags : 0));
  }
}

// Reproduces b/588097961: heap buffer overflow on cyclic_refresh->map when
// downscaling with CYCLIC_REFRESH_AQ enabled, disabling AQ, upscaling back
// within the previously allocated dimensions, and re-enabling
// CYCLIC_REFRESH_AQ.
TEST(EncodeAPI, CyclicRefreshMapResizeWithAqModeToggle) {
  constexpr unsigned int kLargeW = 640;
  constexpr unsigned int kLargeH = 480;
  constexpr unsigned int kSmallW = 320;
  constexpr unsigned int kSmallH = 240;

  aom_codec_enc_cfg_t cfg;
  aom_codec_ctx_t enc;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeCbrCyclicRefreshEncoder(kLargeW, kLargeH, &cfg, &enc));

  aom_image_t *const large_img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kLargeW, kLargeH, 1);
  aom_image_t *const small_img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kSmallW, kSmallH, 1);
  ASSERT_NE(large_img, nullptr);
  ASSERT_NE(small_img, nullptr);

  int64_t pts = 0;
  // Encode at initial large size with cyclic refresh enabled.
  for (int i = 0; i < 3; ++i) {
    FillImage(large_img, static_cast<uint8_t>(64 + i));
    ASSERT_NO_FATAL_FAILURE(EncodeOne(&enc, large_img, pts++));
  }

  // Downscale while cyclic refresh is enabled.
  cfg.g_w = kSmallW;
  cfg.g_h = kSmallH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  for (int i = 0; i < 2; ++i) {
    FillImage(small_img, static_cast<uint8_t>(80 + i));
    ASSERT_NO_FATAL_FAILURE(EncodeOne(&enc, small_img, pts++));
  }

  // Disable AQ, upscale back to original size, then re-enable cyclic refresh.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
  cfg.g_w = kLargeW;
  cfg.g_h = kLargeH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);

  // Encode enough frames at the larger resolution to run cyclic refresh across
  // the entire frame.
  for (int i = 0; i < 12; ++i) {
    FillImage(large_img, static_cast<uint8_t>(96 + (i % 4)));
    ASSERT_NO_FATAL_FAILURE(EncodeOne(&enc, large_img, pts++));
  }

  aom_img_free(small_img);
  aom_img_free(large_img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Reproduces b/588097961 for spatial SVC: layer context cyclic refresh maps
// (lc->map) must remain large enough when resizing with AV1E_SET_AQ_MODE
// toggled off and back on, both when growing beyond initial dimensions and
// when shrinking and growing back.
TEST(EncodeAPI, SvcCyclicRefreshMapResizeWithAqModeToggle) {
  constexpr unsigned int kSmallW = 320;
  constexpr unsigned int kSmallH = 240;
  constexpr unsigned int kLargeW = 640;
  constexpr unsigned int kLargeH = 480;

  aom_codec_enc_cfg_t cfg;
  aom_codec_ctx_t enc;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeCbrCyclicRefreshEncoder(kSmallW, kSmallH, &cfg, &enc));

  const int num[] = { 1, 1 };
  const int den[] = { 2, 1 };
  const int bitrates[] = { 150, 350 };
  ASSERT_NO_FATAL_FAILURE(SetSvc(&enc, 2, num, den, bitrates));

  aom_image_t *const small_img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kSmallW, kSmallH, 1);
  aom_image_t *const large_img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kLargeW, kLargeH, 1);
  ASSERT_NE(small_img, nullptr);
  ASSERT_NE(large_img, nullptr);

  int64_t pts = 0;
  // Start at 320x240 with cyclic refresh enabled.
  for (int i = 0; i < 3; ++i) {
    FillImage(small_img, static_cast<uint8_t>(64 + i));
    ASSERT_NO_FATAL_FAILURE(EncodeSuperframe(&enc, small_img, pts++, 2));
  }

  // Disable AQ, grow beyond initial dimensions to 640x480, re-enable AQ.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
  cfg.g_w = kLargeW;
  cfg.g_h = kLargeH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
  for (int i = 0; i < 12; ++i) {
    FillImage(large_img, static_cast<uint8_t>(80 + (i % 4)));
    ASSERT_NO_FATAL_FAILURE(EncodeSuperframe(&enc, large_img, pts++, 2));
  }

  // Downscale while cyclic refresh is enabled, then disable AQ, upscale back
  // to 640x480, and re-enable AQ.
  cfg.g_w = kSmallW;
  cfg.g_h = kSmallH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  for (int i = 0; i < 2; ++i) {
    FillImage(small_img, static_cast<uint8_t>(96 + i));
    ASSERT_NO_FATAL_FAILURE(EncodeSuperframe(&enc, small_img, pts++, 2));
  }
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
  cfg.g_w = kLargeW;
  cfg.g_h = kLargeH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
  for (int i = 0; i < 12; ++i) {
    FillImage(large_img, static_cast<uint8_t>(112 + (i % 4)));
    ASSERT_NO_FATAL_FAILURE(EncodeSuperframe(&enc, large_img, pts++, 2));
  }

  aom_img_free(large_img);
  aom_img_free(small_img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Reproduces b/588097961: in spatial SVC, a keyframe after frame 0 swaps
// cr->map and lc[0]->map three times (restore -> reset_temporal_layers restore
// -> save). If lc[0]->map was sized smaller than data_alloc_width/height, that
// exchange leaves cpi->cyclic_refresh->map undersized on a subsequent upscale
// within data_alloc_width/height.
TEST(EncodeAPI, SvcCyclicRefreshMapKeyframeSwapAfterDownscale) {
  constexpr unsigned int kSmallW = 320;
  constexpr unsigned int kSmallH = 240;
  constexpr unsigned int kLargeW = 640;
  constexpr unsigned int kLargeH = 480;

  aom_codec_enc_cfg_t cfg;
  aom_codec_ctx_t enc;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeCbrCyclicRefreshEncoder(kSmallW, kSmallH, &cfg, &enc));

  // Use 1:1 scaling for both spatial layers (quality layers) so lc[0] keeps
  // 1/1 scaling after switching back to 1SL (ctrl_set_svc_params() only
  // updates layer_context[] when spatial_layers > 1 || temporal_layers > 1).
  const int num[] = { 1, 1 };
  const int den[] = { 1, 1 };
  const int bitrates[] = { 150, 350 };
  ASSERT_NO_FATAL_FAILURE(SetSvc(&enc, 2, num, den, bitrates));

  aom_image_t *const small_img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kSmallW, kSmallH, 1);
  aom_image_t *const large_img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kLargeW, kLargeH, 1);
  ASSERT_NE(small_img, nullptr);
  ASSERT_NE(large_img, nullptr);

  int64_t pts = 0;
  // Encode initial superframes at 320x240 so frame_number > 0.
  for (int i = 0; i < 2; ++i) {
    FillImage(small_img, static_cast<uint8_t>(64 + i));
    ASSERT_NO_FATAL_FAILURE(EncodeSuperframe(&enc, small_img, pts++, 2));
  }

  // Disable AQ, grow data_alloc to 640x480, then downscale back to 320x240
  // while AQ is still disabled.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
  cfg.g_w = kLargeW;
  cfg.g_h = kLargeH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  cfg.g_w = kSmallW;
  cfg.g_h = kSmallH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);

  // Re-enable AQ at 320x240 and force a keyframe (frame_number > 0) so
  // av1_svc_reset_temporal_layers() swaps cr->map and lc[0]->map.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
  FillImage(small_img, 80);
  ASSERT_NO_FATAL_FAILURE(
      EncodeSuperframe(&enc, small_img, pts++, 2, AOM_EFLAG_FORCE_KF));

  // Disable AQ across the upscale back to 640x480 (within
  // data_alloc_width/height), then re-enable AQ and switch back to 1SL so the
  // test also reproduces an undersized cr->map overflow against main while
  // exercising the keyframe swap path.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);
  cfg.g_w = kLargeW;
  cfg.g_h = kLargeH;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
  const int num1[] = { 1 };
  const int den1[] = { 1 };
  const int bitrates1[] = { 500 };
  ASSERT_NO_FATAL_FAILURE(SetSvc(&enc, 1, num1, den1, bitrates1));
  for (int i = 0; i < 12; ++i) {
    FillImageRandom(large_img);
    ASSERT_NO_FATAL_FAILURE(EncodeOne(&enc, large_img, pts++));
    const aom_image_t *const preview = aom_codec_get_preview_frame(&enc);
    ASSERT_NE(preview, nullptr);
    ASSERT_EQ(preview->d_w, kLargeW);
    ASSERT_EQ(preview->d_h, kLargeH);
  }

  aom_img_free(large_img);
  aom_img_free(small_img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

struct EncodedFrame {
  std::vector<uint8_t> bytes;
  aom_codec_frame_flags_t flags = 0;
};

static EncodedFrame EncodeFrame(aom_codec_ctx_t *codec, aom_image_t *img,
                                aom_codec_pts_t pts,
                                aom_enc_frame_flags_t flags = 0) {
  EncodedFrame out;
  EXPECT_EQ(aom_codec_encode(codec, img, pts, 1, flags), AOM_CODEC_OK);
  aom_codec_iter_t iter = nullptr;
  const aom_codec_cx_pkt_t *pkt = nullptr;
  while ((pkt = aom_codec_get_cx_data(codec, &iter)) != nullptr) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      const uint8_t *const buf =
          static_cast<const uint8_t *>(pkt->data.frame.buf);
      out.bytes.insert(out.bytes.end(), buf, buf + pkt->data.frame.sz);
      out.flags |= pkt->data.frame.flags;
    }
  }
  return out;
}

static void InitRealtimeAomQCyclicRefreshEncoder(unsigned int width,
                                                 unsigned int height,
                                                 unsigned int aq_mode,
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
  cfg.rc_min_quantizer = 10;
  cfg.rc_max_quantizer = 60;
  cfg.use_fixed_qp_offsets = 2;
  ASSERT_EQ(aom_codec_enc_init(enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CQ_LEVEL, 45), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_AQ_MODE, aq_mode), AOM_CODEC_OK);
}

template <typename BeforeFrameFn>
static void ExpectCyclicRefreshSkippedOnNonRef(
    bool set_two_spatial_layers, aom_enc_frame_flags_t nonref_flags,
    BeforeFrameFn before_frame) {
  constexpr unsigned int kWidth = 256;
  constexpr unsigned int kHeight = 256;

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1),
      &aom_img_free);
  ASSERT_NE(img, nullptr);
  FillImageRandom(img.get());

  aom_codec_ctx_t enc_aq3;
  aom_codec_ctx_t enc_aq0;
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQCyclicRefreshEncoder(
      kWidth, kHeight, /*aq_mode=*/3, &enc_aq3));
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQCyclicRefreshEncoder(
      kWidth, kHeight, /*aq_mode=*/0, &enc_aq0));
  if (set_two_spatial_layers) {
    EXPECT_EQ(aom_codec_control(&enc_aq3, AOME_SET_NUMBER_SPATIAL_LAYERS, 2),
              AOM_CODEC_OK);
    EXPECT_EQ(aom_codec_control(&enc_aq0, AOME_SET_NUMBER_SPATIAL_LAYERS, 2),
              AOM_CODEC_OK);
  }

  ASSERT_NO_FATAL_FAILURE(before_frame(&enc_aq3, &enc_aq0, 0));
  const EncodedFrame kf_aq3 =
      EncodeFrame(&enc_aq3, img.get(), 0, AOM_EFLAG_FORCE_KF);
  const EncodedFrame kf_aq0 =
      EncodeFrame(&enc_aq0, img.get(), 0, AOM_EFLAG_FORCE_KF);
  EXPECT_FALSE(kf_aq3.bytes.empty());
  EXPECT_EQ(kf_aq3.bytes, kf_aq0.bytes);

  // Non-reference delta frame must skip cyclic refresh and match aq_mode=0.
  ASSERT_NO_FATAL_FAILURE(before_frame(&enc_aq3, &enc_aq0, 1));
  const EncodedFrame nonref_aq3 =
      EncodeFrame(&enc_aq3, img.get(), 1, nonref_flags);
  const EncodedFrame nonref_aq0 =
      EncodeFrame(&enc_aq0, img.get(), 1, nonref_flags);
  EXPECT_NE(nonref_aq3.flags & AOM_FRAME_IS_DROPPABLE, 0u);
  EXPECT_EQ(nonref_aq3.bytes, nonref_aq0.bytes);

  // Stored reference delta frame must activate cyclic refresh and spend extra
  // bits relative to aq_mode=0 refreshing background blocks.
  ASSERT_NO_FATAL_FAILURE(before_frame(&enc_aq3, &enc_aq0, 2));
  const EncodedFrame ref_aq3 = EncodeFrame(&enc_aq3, img.get(), 2);
  const EncodedFrame ref_aq0 = EncodeFrame(&enc_aq0, img.get(), 2);
  EXPECT_EQ(ref_aq3.flags & AOM_FRAME_IS_DROPPABLE, 0u);
  EXPECT_GT(ref_aq3.bytes.size(), ref_aq0.bytes.size());

  EXPECT_EQ(aom_codec_destroy(&enc_aq3), AOM_CODEC_OK);
  EXPECT_EQ(aom_codec_destroy(&enc_aq0), AOM_CODEC_OK);
}

// Reproduces b/588096335: non-reference frames at temporal_layer_id == 0 via
// AV1E_SET_SVC_REF_FRAME_CONFIG (no refresh[] slot set) must match aq_mode=0,
// while the subsequent stored reference frame enables cyclic refresh.
TEST(EncodeAPI, CyclicRefreshSkippedOnSvcRefFrameConfigNonRef) {
  auto before_frame = [](aom_codec_ctx_t *enc_aq3, aom_codec_ctx_t *enc_aq0,
                         int frame_idx) {
    aom_svc_ref_frame_config_t ref_cfg = {};
    if (frame_idx == 0) {
      ref_cfg.refresh[0] = 1;
    } else if (frame_idx == 1) {
      ref_cfg.reference[0] = 1;
      ref_cfg.ref_idx[0] = 0;
    } else {
      ref_cfg.reference[0] = 1;
      ref_cfg.ref_idx[0] = 0;
      ref_cfg.refresh[0] = 1;
    }
    ASSERT_EQ(
        aom_codec_control(enc_aq3, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
        AOM_CODEC_OK);
    ASSERT_EQ(
        aom_codec_control(enc_aq0, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
        AOM_CODEC_OK);
  };
  ExpectCyclicRefreshSkippedOnNonRef(/*set_two_spatial_layers=*/false,
                                     /*nonref_flags=*/0, before_frame);
}

// Reproduces b/588096335: AOM_EFLAG_NO_UPD_* flags inhibiting all reference
// updates must skip cyclic refresh, while the subsequent stored reference frame
// enables cyclic refresh.
TEST(EncodeAPI, CyclicRefreshSkippedOnNoUpdateFlagsNonRef) {
  const aom_enc_frame_flags_t no_upd_flags =
      AOM_EFLAG_NO_UPD_LAST | AOM_EFLAG_NO_UPD_GF | AOM_EFLAG_NO_UPD_ARF;
  auto no_op = [](aom_codec_ctx_t *, aom_codec_ctx_t *, int) {};
  // Use 2 spatial layers so internal single-layer ref config does not
  // overwrite ext_flags.
  ExpectCyclicRefreshSkippedOnNonRef(/*set_two_spatial_layers=*/true,
                                     no_upd_flags, no_op);
}

static void InitRealtimeAomQEncoder(unsigned int width, unsigned int height,
                                    unsigned int target_bitrate,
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
  cfg.rc_target_bitrate = target_bitrate;
  cfg.rc_min_quantizer = 10;
  cfg.rc_max_quantizer = 60;
  cfg.use_fixed_qp_offsets = 2;
  ASSERT_EQ(aom_codec_enc_init(enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CQ_LEVEL, 45), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
}

static void EncodeConstantQualitySequence(
    unsigned int width, unsigned int height, unsigned int target_bitrate,
    std::vector<std::vector<uint8_t>> *packets) {
  packets->clear();
  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, width, height, 1),
      &aom_img_free);
  ASSERT_NE(img, nullptr);
  FillImageRandom(img.get());

  aom_codec_ctx_t enc;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeAomQEncoder(width, height, target_bitrate, &enc));

  for (int i = 0; i < 6; ++i) {
    const aom_enc_frame_flags_t flags = (i == 0) ? AOM_EFLAG_FORCE_KF : 0;
    EncodedFrame frame = EncodeFrame(&enc, img.get(), i, flags);
    EXPECT_FALSE(frame.bytes.empty());
    packets->push_back(std::move(frame.bytes));
  }

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

static void ExpectConstantQualityIgnoresTargetBitrate(unsigned int width,
                                                      unsigned int height) {
  std::vector<std::vector<uint8_t>> bitrate_0;
  std::vector<std::vector<uint8_t>> bitrate_1;
  std::vector<std::vector<uint8_t>> bitrate_default;
  std::vector<std::vector<uint8_t>> bitrate_high;
  ASSERT_NO_FATAL_FAILURE(
      EncodeConstantQualitySequence(width, height, 0, &bitrate_0));
  ASSERT_NO_FATAL_FAILURE(
      EncodeConstantQualitySequence(width, height, 1, &bitrate_1));
  ASSERT_NO_FATAL_FAILURE(
      EncodeConstantQualitySequence(width, height, 256, &bitrate_default));
  ASSERT_NO_FATAL_FAILURE(
      EncodeConstantQualitySequence(width, height, 50000, &bitrate_high));

  for (size_t i = 0; i < bitrate_high.size(); ++i) {
    EXPECT_EQ(bitrate_0[i], bitrate_high[i]) << "frame " << i;
    EXPECT_EQ(bitrate_1[i], bitrate_high[i]) << "frame " << i;
    EXPECT_EQ(bitrate_default[i], bitrate_high[i]) << "frame " << i;
  }
}

// Reproduces b/588102265: in AOM_Q (constant quality) mode at >= 640x360 and
// speed >= 8 with cyclic refresh AQ, rc_target_bitrate does not control rate
// control and must not alter or disable CR_SEGMENT_ID_BOOST2.
TEST(EncodeAPI, CyclicRefreshConstantQualityIgnoresTargetBitrate) {
  ExpectConstantQualityIgnoresTargetBitrate(640, 360);
}

// Reproduces b/588102265 at <= 352x288: AOM_Q must ignore unused
// rc_target_bitrate when configuring low-resolution cyclic refresh parameters.
TEST(EncodeAPI, CyclicRefreshConstantQualityLowResIgnoresTargetBitrate) {
  ExpectConstantQualityIgnoresTargetBitrate(256, 256);
}

#if CONFIG_AV1_DECODER
// Encodes a static screen in realtime mode, then fades a small flat area a
// few levels per frame. Each frame changes less than one level per 64x64
// block on average, and the decoded area must still follow the source.
void EncodeSlowFadeOnStaticScreen(int lag_in_frames, int speed) {
  constexpr int kWidth = 640;
  constexpr int kHeight = 384;
  // The zero motion skip of static superblocks starts 30 frames after the
  // key frame.
  constexpr int kStaticFrames = 40;
  constexpr int kFadeFrames = 30;
  constexpr int kFrames = kStaticFrames + kFadeFrames;
  constexpr int kAreaX = 200;
  constexpr int kAreaY = 136;
  constexpr int kAreaSize = 4;
  constexpr int kAreaStart = 64;
  constexpr int kFadeStep = 3;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = lag_in_frames;
  cfg.g_threads = 1;
  cfg.rc_min_quantizer = 20;
  cfg.rc_max_quantizer = 20;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  // Decode to 8 bit buffers even when FORCE_HIGHBITDEPTH_DECODING is on.
  aom_codec_dec_cfg_t dec_cfg = {};
  dec_cfg.allow_lowbitdepth = 1;
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
            AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  ASSERT_NE(img, nullptr);
  for (int y = 0; y < kHeight; ++y) {
    uint8_t *row = img->planes[0] + y * img->stride[0];
    for (int x = 0; x < kWidth; ++x) {
      row[x] = ((x * 7 + y * 3) % 11 < 3 && ((x ^ y) & 4)) ? 32 : 224;
    }
  }
  for (int plane = 1; plane < 3; ++plane) {
    for (int y = 0; y < kHeight / 2; ++y) {
      memset(img->planes[plane] + y * img->stride[plane], 128, kWidth / 2);
    }
  }

  int area_values[kFrames];
  int decoded_frames = 0;
  int sse = 0;
  // The calls after the last frame flush the lookahead.
  for (int frame = 0; frame < kFrames + lag_in_frames; ++frame) {
    aom_image_t *input = nullptr;
    if (frame < kFrames) {
      const int fade_steps =
          frame < kStaticFrames ? 0 : frame - kStaticFrames + 1;
      area_values[frame] = kAreaStart + fade_steps * kFadeStep;
      for (int y = kAreaY; y < kAreaY + kAreaSize; ++y) {
        memset(img->planes[0] + y * img->stride[0] + kAreaX, area_values[frame],
               kAreaSize);
      }
      input = img;
    }
    ASSERT_EQ(aom_codec_encode(&enc, input, frame, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
      if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
      ASSERT_EQ(aom_codec_decode(
                    &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                    pkt->data.frame.sz, nullptr),
                AOM_CODEC_OK);
      aom_codec_iter_t dec_iter = nullptr;
      const aom_image_t *decoded = aom_codec_get_frame(&dec, &dec_iter);
      ASSERT_NE(decoded, nullptr);
      ASSERT_LT(decoded_frames, kFrames);
      const int area_value = area_values[decoded_frames++];
      sse = 0;
      for (int y = kAreaY; y < kAreaY + kAreaSize; ++y) {
        const uint8_t *row = decoded->planes[0] + y * decoded->stride[0];
        for (int x = kAreaX; x < kAreaX + kAreaSize; ++x) {
          const int diff = row[x] - area_value;
          sse += diff * diff;
        }
      }
    }
  }
  EXPECT_EQ(decoded_frames, kFrames);
  // The area ends 90 levels above where it started. Without a coded update
  // the error stays near that.
  EXPECT_LT(sse, 100 * kAreaSize * kAreaSize);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, SlowFadeOnStaticScreenRealtime) {
  for (int lag_in_frames = 0; lag_in_frames <= 1; ++lag_in_frames) {
    for (int speed = 9; speed <= 11; ++speed) {
      SCOPED_TRACE(testing::Message()
                   << "lag_in_frames " << lag_in_frames << ", speed " << speed);
      EncodeSlowFadeOnStaticScreen(lag_in_frames, speed);
    }
  }
}
#endif  // CONFIG_AV1_DECODER

// A key frame whose luma is a block of noise repeated over the frame. IntraBC
// can copy every block from the one above it. The chroma is flat.
class RepeatedNoiseVideoSource : public ::libaom_test::DummyVideoSource {
 public:
  RepeatedNoiseVideoSource(int width, int height) {
    SetSize(width, height);
    set_limit(1);
  }

 protected:
  void FillFrame() override {
    constexpr int kBlockSize = 64;
    ::libaom_test::ACMRandom rnd(::libaom_test::ACMRandom::DeterministicSeed());
    uint8_t noise[kBlockSize * kBlockSize];
    for (uint8_t &value : noise) value = rnd.Rand8();
    for (unsigned int row = 0; row < height_; ++row) {
      uint8_t *line = img_->planes[0] + row * img_->stride[0];
      for (unsigned int col = 0; col < width_; ++col) {
        line[col] = noise[(row % kBlockSize) * kBlockSize + col % kBlockSize];
      }
    }
    for (int plane = 1; plane < 3; ++plane) {
      memset(img_->planes[plane], 128,
             img_->stride[plane] * ((height_ + 1) / 2));
    }
  }
};

struct IntraBCTilesParams {
  int tile_cols_log2;
  int tile_rows_log2;
  int threads;
  int row_mt;
};

std::ostream &operator<<(std::ostream &os, const IntraBCTilesParams &params) {
  return os << params.tile_cols_log2 << "x" << params.tile_rows_log2
            << " log2 tiles, " << params.threads << " threads, row_mt "
            << params.row_mt;
}

// Encodes a realtime key frame of repeated noise with IntraBC on and off. The
// frame has 256x256 pixels per tile. The encoder and the decoder must agree on
// the frame.
class IntraBCTilesTest : public ::libaom_test::EncoderTest,
                         public ::testing::TestWithParam<IntraBCTilesParams> {
 protected:
  IntraBCTilesTest() : EncoderTest(&::libaom_test::kAV1) {}
  ~IntraBCTilesTest() override = default;

  void SetUp() override {
    InitializeConfig(::libaom_test::kRealTime);
    cfg_.g_threads = GetParam().threads;
    cfg_.rc_min_quantizer = 10;
    cfg_.rc_max_quantizer = 10;
  }

  void PreEncodeFrameHook(::libaom_test::VideoSource * /*video*/,
                          ::libaom_test::Encoder *encoder) override {
    encoder->Control(AOME_SET_CPUUSED, 11);
    encoder->Control(AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN);
    encoder->Control(AV1E_SET_ENABLE_INTRABC, enable_intrabc_);
    encoder->Control(AV1E_SET_TILE_COLUMNS, GetParam().tile_cols_log2);
    encoder->Control(AV1E_SET_TILE_ROWS, GetParam().tile_rows_log2);
    encoder->Control(AV1E_SET_ROW_MT, GetParam().row_mt);
    // Realtime mode uses 128x128 superblocks when both sides of the frame are
    // over 720, and with those IntraBC finds far fewer copies in 256x256 tiles.
    encoder->Control(AV1E_SET_SUPERBLOCK_SIZE, AOM_SUPERBLOCK_SIZE_64X64);
  }

  void FramePktHook(const aom_codec_cx_pkt_t *pkt) override {
    frame_size_ = pkt->data.frame.sz;
  }

  // Returns the size of the encoded key frame.
  size_t EncodeKeyFrame(int enable_intrabc) {
    RepeatedNoiseVideoSource video(256 << GetParam().tile_cols_log2,
                                   256 << GetParam().tile_rows_log2);
    enable_intrabc_ = enable_intrabc;
    frame_size_ = 0;
    EXPECT_NO_FATAL_FAILURE(RunLoop(&video));
    return frame_size_;
  }

  int enable_intrabc_ = 0;
  size_t frame_size_ = 0;
};

// A block can only copy from its own tile, so every tile has to find the
// copies of its own blocks. Most of each tile is a copy of the blocks above.
TEST_P(IntraBCTilesTest, CopiesInsideTiles) {
  const size_t size_without_intrabc = EncodeKeyFrame(0);
  const size_t size_with_intrabc = EncodeKeyFrame(1);
  ASSERT_GT(size_without_intrabc, 0u);
  EXPECT_LT(size_with_intrabc * 2, size_without_intrabc);
}

const IntraBCTilesParams kIntraBCTilesParams[] = {
  { 0, 0, 1, 0 },  // One tile.
  { 1, 1, 1, 0 },  // Four tiles on one thread.
  { 1, 0, 2, 1 },  // Two tiles on two threads.
  { 1, 1, 4, 1 },  // Four tiles on four threads, as in a typical RTC setup.
  { 1, 1, 4, 0 },  // Tile threads without row mt.
  { 2, 1, 2, 1 },  // Eight tiles on two threads.
  { 3, 2, 4, 1 },  // 32 tiles, two per table.
  { 3, 3, 4, 1 },  // 64 tiles, four per table.
};

INSTANTIATE_TEST_SUITE_P(AV1, IntraBCTilesTest,
                         ::testing::ValuesIn(kIntraBCTilesParams));

// With kf_max_dist 0 every frame is a key frame, and the encoder does not
// allocate what only inter frames use, so aom_codec_enc_config_set() must
// reject a nonzero kf_max_dist, whether kf_max_dist was 0 at init or was set
// to 0 later. Otherwise the first inter frame reads the missing motion vector
// costs (real-time), simple motion search tree (good quality) or past source
// frame (good quality with lag_in_frames > 0), or copies the missing motion
// vector costs to the worker threads (g_threads > 1).
void ConfigSetKeyFrameDistanceFromZeroTest(unsigned int usage, int speed,
                                           unsigned int threads,
                                           unsigned int lag_in_frames) {
  for (const unsigned int initial_kf_max_dist : { 0u, 30u }) {
    SCOPED_TRACE(initial_kf_max_dist);
    aom_codec_iface_t *iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, usage), AOM_CODEC_OK);
    cfg.g_w = 176;
    cfg.g_h = 144;
    cfg.g_threads = threads;
    cfg.g_lag_in_frames = lag_in_frames;
    cfg.kf_max_dist = initial_kf_max_dist;
    aom_codec_ctx_t enc;
    ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);

    aom_image_t *img =
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
    ASSERT_NE(img, nullptr);
    int pts = 0;
    for (; pts < 2; ++pts) {
      FillImageRandom(img);
      ASSERT_EQ(aom_codec_encode(&enc, img, pts, 1, 0), AOM_CODEC_OK);
    }
    if (cfg.kf_max_dist != 0) {
      cfg.kf_max_dist = 0;
      ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
      FillImageRandom(img);
      ASSERT_EQ(aom_codec_encode(&enc, img, pts++, 1, 0), AOM_CODEC_OK);
    }

    cfg.kf_max_dist = 30;
    EXPECT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_INVALID_PARAM);
    for (const int end = pts + 4; pts < end; ++pts) {
      FillImageRandom(img);
      ASSERT_EQ(aom_codec_encode(&enc, img, pts, 1, 0), AOM_CODEC_OK);
    }
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 1, 0), AOM_CODEC_OK);
    aom_img_free(img);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }
}

// The frame height leaves a row of 16x8 blocks at the bottom edge, where
// palette picks a 16x8 transform and IntraBC finds copies.
TEST(EncodeAPI, IntraBCRectBlockAtFrameEdgeRealtime) {
  constexpr int kWidth = 320;
  constexpr int kHeight = 72;
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.rc_end_usage = AOM_Q;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, 40), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTRABC, 1), AOM_CODEC_OK);

  aom_image_t *img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  ASSERT_NE(img, nullptr);
  for (int y = 0; y < kHeight; ++y) {
    uint8_t *row = img->planes[0] + y * img->stride[0];
    for (int x = 0; x < kWidth; ++x) {
      // A checkerboard under a ramp that repeats every 16 columns.
      row[x] = (((x ^ y) & 1) ? 80 : 176) + (x % 16) / 2 - 4;
    }
  }
  for (int plane = 1; plane < 3; ++plane) {
    for (int y = 0; y < kHeight / 2; ++y) {
      memset(img->planes[plane] + y * img->stride[plane], 128, kWidth / 2);
    }
  }

  ASSERT_EQ(aom_codec_encode(&enc, img, 0, 1, 0), AOM_CODEC_OK);

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, ConfigSetKeyFrameDistanceFromZeroRealtime) {
  for (const int speed : { 7, 10 }) {
    SCOPED_TRACE(speed);
    ConfigSetKeyFrameDistanceFromZeroTest(AOM_USAGE_REALTIME, speed,
                                          /*threads=*/1, /*lag_in_frames=*/0);
  }
}

TEST(EncodeAPI, ConfigSetKeyFrameDistanceFromZeroRealtimeMultiThread) {
  ConfigSetKeyFrameDistanceFromZeroTest(AOM_USAGE_REALTIME, /*speed=*/7,
                                        /*threads=*/4, /*lag_in_frames=*/0);
}

#if !CONFIG_REALTIME_ONLY
TEST(EncodeAPI, ConfigSetKeyFrameDistanceFromZeroGoodQuality) {
  for (const unsigned int lag_in_frames : { 0u, 10u }) {
    SCOPED_TRACE(lag_in_frames);
    ConfigSetKeyFrameDistanceFromZeroTest(AOM_USAGE_GOOD_QUALITY, /*speed=*/6,
                                          /*threads=*/1, lag_in_frames);
  }
}

TEST(EncodeAPI, ConfigSetKeyFrameDistanceFromZeroGoodQualityMultiThread) {
  ConfigSetKeyFrameDistanceFromZeroTest(AOM_USAGE_GOOD_QUALITY, /*speed=*/6,
                                        /*threads=*/4, /*lag_in_frames=*/0);
}
#endif  // !CONFIG_REALTIME_ONLY

TEST(EncodeAPI, ConfigSetAllKeyFramesAndLargerSize) {
  // Growing the frame size reallocates the compressor data and frees the
  // motion vector costs and the simple-motion-search tree; reconfiguring to all
  // key frames (kf_max_dist 0) means the costs are not reallocated. A later
  // frame, on the main thread and on worker threads, must not use the freed
  // buffers.
  for (const unsigned int threads : { 1u, 4u }) {
    SCOPED_TRACE(threads);
    aom_codec_iface_t *iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, kUsage), AOM_CODEC_OK);
    cfg.g_w = 16;
    cfg.g_h = 16;
    cfg.g_lag_in_frames = 0;
    cfg.g_threads = threads;
    aom_codec_ctx_t enc;
    ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 6), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, 1), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, 1), AOM_CODEC_OK);

    aom_image_t *img =
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
    ASSERT_NE(img, nullptr);
    FillImageRandom(img);
    ASSERT_EQ(aom_codec_encode(&enc, img, 0, 1, 0), AOM_CODEC_OK)
        << aom_codec_error_detail(&enc);
    aom_img_free(img);

    cfg.g_w = 320;
    cfg.g_h = 240;
    cfg.kf_max_dist = 0;
    ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK)
        << aom_codec_error_detail(&enc);
    img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
    ASSERT_NE(img, nullptr);
    FillImageRandom(img);
    EXPECT_EQ(aom_codec_encode(&enc, img, 1, 1, 0), AOM_CODEC_OK)
        << aom_codec_error_detail(&enc);
    aom_img_free(img);
    EXPECT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK)
        << aom_codec_error_detail(&enc);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }
}

#if !CONFIG_REALTIME_ONLY
// Regression test for bug 589789465: exercise temporal filtering on high-
// contrast screen content when cur_frame_force_integer_mv is active (where
// sub-block TF motion search is skipped while allow_me_for_sub_blks is true).
TEST(EncodeAPI, ScreenContentForceIntegerMvTemporalFilter) {
  constexpr int kWidth = 258;
  constexpr int kHeight = 146;
  constexpr int kFrames = 30;

  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 30;
  cfg.g_pass = AOM_RC_ONE_PASS;

  aom_codec_ctx_t enc_ctx;
  ASSERT_EQ(aom_codec_enc_init(&enc_ctx, iface, &cfg, 0), AOM_CODEC_OK);
  struct CodecDeleter {
    void operator()(aom_codec_ctx_t *c) const { aom_codec_destroy(c); }
  };
  std::unique_ptr<aom_codec_ctx_t, CodecDeleter> enc(&enc_ctx);
  ASSERT_EQ(aom_codec_control(enc.get(), AOME_SET_CPUUSED, 5), AOM_CODEC_OK);

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 16),
      &aom_img_free);
  ASSERT_NE(img.get(), nullptr);
  // Static SMPTE-like color bars with a ramp and contrast step trigger screen-
  // content integer MVs on the first GF group and sub-block temporal filtering
  // on the following group.
  static constexpr uint8_t kBarY[7] = { 180, 168, 145, 133, 63, 51, 28 };
  static constexpr uint8_t kBarU[7] = { 128, 44, 147, 63, 193, 109, 212 };
  static constexpr uint8_t kBarV[7] = { 128, 136, 44, 52, 204, 212, 120 };
  for (int r = 0; r < kHeight; ++r) {
    uint8_t *row = img->planes[0] + r * img->stride[0];
    for (int c = 0; c < kWidth; ++c) {
      if (r >= 96 && r < 112) {
        row[c] = (c < 60) ? ((c < 32) ? 219 : 44)
                          : static_cast<uint8_t>(((c - 60) * 255) / 198);
      } else if (r >= 112) {
        row[c] = (c >= 74 && c < 130) ? 235 : 16;
      } else {
        row[c] = kBarY[(c * 7) / kWidth];
      }
    }
  }
  const int uv_h = aom_img_plane_height(img.get(), 1);
  const int uv_w = aom_img_plane_width(img.get(), 1);
  for (int r = 0; r < uv_h; ++r) {
    uint8_t *u_row = img->planes[1] + r * img->stride[1];
    uint8_t *v_row = img->planes[2] + r * img->stride[2];
    const bool bottom = r >= (uv_h * 3) / 4;
    for (int c = 0; c < uv_w; ++c) {
      const int idx = bottom ? 0 : ((c * 7) / uv_w);
      u_row[c] = kBarU[idx];
      v_row[c] = kBarV[idx];
    }
  }

  int encoded_frames = 0;
  for (int f = 0; f < kFrames; ++f) {
    ASSERT_EQ(aom_codec_encode(enc.get(), img.get(), f, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt =
               aom_codec_get_cx_data(enc.get(), &iter)) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) ++encoded_frames;
    }
  }
  img.reset();
  bool got_pkts = false;
  do {
    got_pkts = false;
    ASSERT_EQ(aom_codec_encode(enc.get(), nullptr, -1, 0, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt =
               aom_codec_get_cx_data(enc.get(), &iter)) {
      got_pkts = true;
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) ++encoded_frames;
    }
  } while (got_pkts);
  EXPECT_EQ(encoded_frames, kFrames);
  ASSERT_EQ(aom_codec_destroy(enc.release()), AOM_CODEC_OK);
}

// Regression test for b/591907115: one-pass good-quality encoding with small
// kf_max_dist and large g_lag_in_frames used to trigger the LAP stats buffer
// full path in update_firstpass_stats(), which subtracted the LAP stage's NULL
// twopass_frame.stats_in pointer and either segfaulted or returned
// AOM_CODEC_MEM_ERROR.
TEST(EncodeAPI, LapStatsBufferFull) {
  struct Config {
    unsigned int kf_max_dist;
    unsigned int lag_in_frames;  // 0 means keep default (35).
    int num_frames;
    int speed;  // -1 means keep default.
  };
  const Config configs[] = {
    { /*kf_max_dist=*/0, /*lag_in_frames=*/0, /*num_frames=*/40, /*speed=*/-1 },
    { /*kf_max_dist=*/1, /*lag_in_frames=*/0, /*num_frames=*/40, /*speed=*/6 },
    { /*kf_max_dist=*/2, /*lag_in_frames=*/0, /*num_frames=*/40, /*speed=*/6 },
    { /*kf_max_dist=*/15, /*lag_in_frames=*/48, /*num_frames=*/55,
      /*speed=*/6 },
  };

  for (const auto &c : configs) {
    SCOPED_TRACE(testing::Message() << "kf_max_dist=" << c.kf_max_dist
                                    << " lag_in_frames=" << c.lag_in_frames);
    aom_codec_iface_t *iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
              AOM_CODEC_OK);
    cfg.g_w = 64;
    cfg.g_h = 64;
    cfg.kf_max_dist = c.kf_max_dist;
    if (c.lag_in_frames > 0) {
      cfg.g_lag_in_frames = c.lag_in_frames;
    }

    aom_codec_ctx_t enc;
    ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
    if (c.speed >= 0) {
      ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, c.speed),
                AOM_CODEC_OK);
    }

    aom_image_t *image =
        aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
    ASSERT_NE(image, nullptr);
    FillImage(image, 128);

    int frames_out = 0;
    auto drain_packets = [&]() {
      aom_codec_iter_t iter = nullptr;
      const aom_codec_cx_pkt_t *pkt;
      while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
        if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
          ++frames_out;
        }
      }
    };

    for (int i = 0; i < c.num_frames; ++i) {
      SCOPED_TRACE(i);
      ASSERT_EQ(aom_codec_encode(&enc, image, i, 1, 0), AOM_CODEC_OK)
          << aom_codec_error_detail(&enc);
      drain_packets();
    }

    // Flush remaining frames.
    for (;;) {
      ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 1, 0), AOM_CODEC_OK)
          << aom_codec_error_detail(&enc);
      const int prev = frames_out;
      drain_packets();
      if (frames_out == prev) break;
    }
    EXPECT_EQ(frames_out, c.num_frames);

    aom_img_free(image);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }
}

// External refresh flags (AOM_EFLAG_NO_UPD_LAST | AOM_EFLAG_NO_UPD_GF)
// overwrite gf_group->update_type on visible frames. In LAP mode,
// av1_twopass_postencode_update() must still consume the frame's first-pass
// stats entry so repeated frames do not leak and overflow the stats buffer.
TEST(EncodeAPI, LapNoUpdateFlagsStatsLeak) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.g_lag_in_frames = 1;
  cfg.g_error_resilient = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 6), AOM_CODEC_OK);

  aom_image_t *image =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, cfg.g_w, cfg.g_h, 1);
  ASSERT_NE(image, nullptr);
  FillImage(image, 128);

  constexpr int kNumFrames = 25;
  int frames_out = 0;
  auto drain_packets = [&]() {
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        ++frames_out;
      }
    }
  };

  for (int i = 0; i < kNumFrames; ++i) {
    SCOPED_TRACE(i);
    const aom_enc_frame_flags_t flags =
        (i == 0) ? 0 : (AOM_EFLAG_NO_UPD_LAST | AOM_EFLAG_NO_UPD_GF);
    ASSERT_EQ(aom_codec_encode(&enc, image, i, 1, flags), AOM_CODEC_OK)
        << aom_codec_error_detail(&enc);
    drain_packets();
  }
  for (;;) {
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 1, 0), AOM_CODEC_OK)
        << aom_codec_error_detail(&enc);
    const int prev = frames_out;
    drain_packets();
    if (frames_out == prev) break;
  }
  EXPECT_EQ(frames_out, kNumFrames);

  aom_img_free(image);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // !CONFIG_REALTIME_ONLY

// Moves the content by `shift` pixels so that the encoder runs motion search.
void FillMovingBlocks(aom_image_t *img, int shift) {
  for (unsigned int r = 0; r < img->d_h; ++r) {
    for (unsigned int c = 0; c < img->d_w; ++c) {
      img->planes[0][r * img->stride[0] + c] =
          static_cast<uint8_t>(((c + shift) / 8 + r / 8) * 29);
    }
  }
}

// kf_max_dist 0 skips the inter frame buffers, so every frame has to be a key
// frame even when automatic key frames are disabled.
TEST(EncodeAPI, KfMaxDistZeroKfDisabled) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 64;
  cfg.g_h = 64;
  cfg.kf_mode = AOM_KF_DISABLED;
  cfg.kf_max_dist = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);

  aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 64, 64, 1);
  ASSERT_NE(img, nullptr);
  FillImageRandom(img);
  for (int i = 0; i < 3; ++i) {
    FillMovingBlocks(img, 4 * i);
    EncodeOne(&enc, img, i);
  }

  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// The upper spatial layers have no inter frame buffers with kf_max_dist 0
// either, so they have to be key frames too.
TEST(EncodeAPI, KfMaxDistZeroSpatialSvc) {
  for (int speed : { 5, 6, 10 }) {
    SCOPED_TRACE(speed);
    aom_codec_iface_t *iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
              AOM_CODEC_OK);
    cfg.g_w = 128;
    cfg.g_h = 128;
    cfg.rc_end_usage = AOM_CBR;
    cfg.rc_target_bitrate = 300;
    cfg.kf_max_dist = 0;

    aom_codec_ctx_t enc;
    ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
    const int num[] = { 1, 1 };
    const int den[] = { 2, 1 };
    const int bitrates[] = { 100, 300 };
    SetSvc(&enc, 2, num, den, bitrates);

    aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 128, 128, 1);
    ASSERT_NE(img, nullptr);
    FillImage(img, 128);
    for (int i = 0; i < 3; ++i) {
      FillMovingBlocks(img, 4 * i);
      for (int sl = 0; sl < 2; ++sl) {
        aom_svc_layer_id_t layer_id = { sl, 0 };
        ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
                  AOM_CODEC_OK);
        EncodeOne(&enc, img, i);
      }
    }

    aom_img_free(img);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
  }
}

// Regression test for multi-threaded bitstream packing when num_tiles exceeds
// MAX_TILES (512) and when num_tg exceeds MAX_TILES or num_tiles.
TEST(EncodeAPI, LargeTileCountMultiThread) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = 1600;
  cfg.g_h = 1600;
  cfg.g_threads = 8;
  cfg.rc_end_usage = AOM_Q;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, 30), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SUPERBLOCK_SIZE,
                              AOM_SUPERBLOCK_SIZE_64X64),
            AOM_CODEC_OK);

#if CONFIG_AV1_DECODER
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
#endif

  aom_image_t *img = aom_img_alloc(nullptr, AOM_IMG_FMT_I420, 1600, 1600, 1);
  ASSERT_NE(img, nullptr);
  FillImageRandom(img);

  // First encode with a smaller tile count to exercise buffer growth later.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_ROWS, 2), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, 2), AOM_CODEC_OK);
  EncodeOne(&enc, img, 0, AOM_EFLAG_FORCE_KF);

  // Now switch to 25x25 = 625 tiles (> MAX_TILES = 512) and test single TG,
  // non-dividing num_tg > 512, and num_tg > num_tiles.
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_ROWS, 6), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, 6), AOM_CODEC_OK);

  const struct {
    unsigned int num_tg;
    int expected_tg;
  } kCases[] = { { 1, 1 }, { 600, 313 }, { 700, 625 } };

  aom_codec_pts_t pts = 1;
  for (const auto &c : kCases) {
    SCOPED_TRACE(c.num_tg);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_NUM_TG, c.num_tg), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_encode(&enc, img, pts++, 1, AOM_EFLAG_FORCE_KF),
              AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt = nullptr;
    bool got_frame = false;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        got_frame = true;
#if CONFIG_AV1_DECODER
        ASSERT_EQ(aom_codec_decode(
                      &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                      pkt->data.frame.sz, nullptr),
                  AOM_CODEC_OK);
        aom_tile_info tile_info;
        ASSERT_EQ(aom_codec_control(&dec, AOMD_GET_TILE_INFO, &tile_info),
                  AOM_CODEC_OK);
        // For uniform spacing, AOMD_GET_TILE_INFO reports 1 << log2_{rows,cols}
        // (1 << 5 = 32 for 25 64x64 SBs per dimension; actual grid is 25x25 =
        // 625 tiles).
        EXPECT_EQ(tile_info.tile_rows, 32);
        EXPECT_EQ(tile_info.tile_columns, 32);
        EXPECT_EQ(tile_info.num_tile_groups, c.expected_tg);
#endif
      }
    }
    ASSERT_TRUE(got_frame);
  }

  // Lower g_threads to 1 before destroy to verify MT buffers are still freed.
  cfg.g_threads = 1;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);

#if CONFIG_AV1_DECODER
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
#endif
  aom_img_free(img);
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

struct RefFlagsFrame {
  int temporal_layer_id;
  aom_enc_frame_flags_t flags;
  // Luma of a flat frame, or -1 for moving blocks.
  int luma;
  bool half_size = false;
};

constexpr aom_enc_frame_flags_t kNoRefLastGf =
    AOM_EFLAG_NO_REF_LAST | AOM_EFLAG_NO_REF_GF;
constexpr aom_enc_frame_flags_t kNoRefLastGfArf =
    kNoRefLastGf | AOM_EFLAG_NO_REF_ARF;

// Codes the frames with 2 temporal layers. Each one has to give a packet that
// decodes, and is Intra-only if its flags leave no reference.
void EncodeWithRefFlags(const std::vector<RefFlagsFrame> &frames,
                        int speed = 10) {
  aom_codec_enc_cfg_t cfg;
  aom_codec_ctx_t enc;
  constexpr unsigned int kWidth = 320;
  constexpr unsigned int kHeight = 240;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeCbrCyclicRefreshEncoder(kWidth, kHeight, &cfg, &enc));
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, speed), AOM_CODEC_OK);
  // Lets screen content skip non reference frames on a slide change.
  cfg.rc_dropframe_thresh = 1;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  aom_svc_params_t svc_params = {};
  svc_params.number_spatial_layers = 1;
  svc_params.number_temporal_layers = 2;
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 1;
  for (int i = 0; i < 2; ++i) {
    svc_params.max_quantizers[i] = 56;
    svc_params.min_quantizers[i] = 2;
    svc_params.framerate_factor[i] = 2 - i;
    svc_params.layer_target_bitrate[i] = 250 * (i + 1);
  }
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc_params),
            AOM_CODEC_OK);
#if CONFIG_AV1_DECODER
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
#endif

  aom_image_t *const img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 32);
  ASSERT_NE(img, nullptr);
  FillImage(img, 128);
  int frame_index = 0;
  for (const RefFlagsFrame &frame : frames) {
    SCOPED_TRACE(frame_index);
    if (frame.half_size) {
      cfg.g_w = kWidth / 2;
      cfg.g_h = kHeight / 2;
      ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
      ASSERT_EQ(aom_img_set_rect(img, 0, 0, cfg.g_w, cfg.g_h, 0), 0);
    }
    if (frame.luma < 0) {
      FillMovingBlocks(img, 8 * frame_index);
    } else {
      memset(img->planes[0], frame.luma, img->stride[0] * kHeight);
    }
    aom_svc_layer_id_t layer_id = {};
    layer_id.temporal_layer_id = frame.temporal_layer_id;
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_encode(&enc, img, frame_index++, 1, frame.flags),
              AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt;
    int num_packets = 0;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      if (pkt->kind != AOM_CODEC_CX_FRAME_PKT) continue;
      ++num_packets;
      const bool is_key = (pkt->data.frame.flags & AOM_FRAME_IS_KEY) != 0;
      const bool is_intra =
          (pkt->data.frame.flags & AOM_FRAME_IS_INTRAONLY) != 0;
      EXPECT_EQ(is_intra && !is_key, frame.flags == kNoRefLastGfArf);
#if CONFIG_AV1_DECODER
      ASSERT_EQ(aom_codec_decode(
                    &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                    pkt->data.frame.sz, nullptr),
                AOM_CODEC_OK);
#endif
    }
    ASSERT_EQ(num_packets, 1);
  }
  aom_img_free(img);
#if CONFIG_AV1_DECODER
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
#endif
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, NoRefLastWithTemporalLayers) {
  // The encoder sets up the references of the layers itself only when the flags
  // of a frame are 0. Cover both cases.
  for (const aom_enc_frame_flags_t first_flags :
       { aom_enc_frame_flags_t{ AOM_EFLAG_NO_REF_LAST2 },
         aom_enc_frame_flags_t{ 0 } }) {
    SCOPED_TRACE(first_flags);
    ASSERT_NO_FATAL_FAILURE(
        EncodeWithRefFlags({ { 0, first_flags, -1 },
                             { 0, AOM_EFLAG_NO_REF_LAST, -1 },
                             { 0, kNoRefLastGf, -1 },
                             { 0, kNoRefLastGfArf, -1 } }));
  }
}

// Speed 6 uses the RD pickmode, with the same three references.
TEST(EncodeAPI, NoRefLastGfArfSpeed6) {
  ASSERT_NO_FATAL_FAILURE(EncodeWithRefFlags(
      { { 0, 0, -1 }, { 1, 0, -1 }, { 0, kNoRefLastGfArf, -1 } }, /*speed=*/6));
}

// GOLDEN and ALTREF have the old size and are dropped, so this inter frame has
// no reference left.
TEST(EncodeAPI, NoRefLastOnResize) {
  ASSERT_NO_FATAL_FAILURE(EncodeWithRefFlags(
      { { 0, 0, -1 },
        { 1, 0, -1 },
        { 0, AOM_EFLAG_NO_REF_LAST, -1, /*half_size=*/true } }));
}

TEST(EncodeAPI, NoRefLastOnSlideChange) {
  for (const aom_enc_frame_flags_t flags :
       { aom_enc_frame_flags_t{ AOM_EFLAG_NO_REF_LAST }, kNoRefLastGfArf }) {
    SCOPED_TRACE(flags);
    ASSERT_NO_FATAL_FAILURE(EncodeWithRefFlags({ { 0, 0, 0 },
                                                 { 1, 0, 0 },
                                                 { 0, 0, 0 },
                                                 { 1, 0, 0 },
                                                 { 1, flags, 255 } }));
  }
}

#if !CONFIG_MULTITHREAD
TEST(EncodeAPI, ClampThreadsWhenSingleThreaded) {
  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_config_default(iface, &cfg, kUsage));
  cfg.g_threads = 4;

  aom_codec_ctx_t enc;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_init(&enc, iface, &cfg, 0));
  EXPECT_EQ(enc.config.enc->g_threads, 1u);

  // Also verify aom_codec_enc_config_set() clamps g_threads to 1.
  cfg.g_threads = 2;
  ASSERT_EQ(AOM_CODEC_OK, aom_codec_enc_config_set(&enc, &cfg));
  EXPECT_EQ(enc.config.enc->g_threads, 1u);

  // Values above MAX_NUM_THREADS are still rejected.
  cfg.g_threads = 65;
  EXPECT_EQ(AOM_CODEC_INVALID_PARAM, aom_codec_enc_config_set(&enc, &cfg));

  EXPECT_EQ(AOM_CODEC_OK, aom_codec_destroy(&enc));
}
#endif  // !CONFIG_MULTITHREAD

static void InitRealtimeAomQCqQindexEncoder(
    unsigned int width, unsigned int height, unsigned int aq_mode,
    aom_codec_ctx_t *enc, aom_codec_enc_cfg_t *cfg_out = nullptr) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = width;
  cfg.g_h = height;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_min_quantizer = 0;
  cfg.rc_max_quantizer = 63;
  cfg.use_fixed_qp_offsets = 2;
  if (cfg_out != nullptr) *cfg_out = cfg;
  ASSERT_EQ(aom_codec_enc_init(enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(enc, AV1E_SET_AQ_MODE, aq_mode), AOM_CODEC_OK);
}

static void FillMovingPatternImage(aom_image_t *img, unsigned int frame) {
  for (int p = 0; p < 3; ++p) {
    uint8_t *buf = img->planes[p];
    const unsigned int h = p == 0 ? img->d_h : (img->d_h + 1) / 2;
    const unsigned int w = p == 0 ? img->d_w : (img->d_w + 1) / 2;
    for (unsigned int r = 0; r < h; ++r) {
      for (unsigned int c = 0; c < w; ++c) {
        buf[c] = static_cast<uint8_t>(((c + frame * 7u) * 3u + r * 5u) & 0xffu);
      }
      buf += img->stride[p];
    }
  }
}

static EncodedFrame EncodeSpatialLayerFrame(aom_codec_ctx_t *enc,
                                            aom_image_t *img, int sl,
                                            unsigned int frame_idx,
                                            aom_codec_pts_t pts) {
  aom_svc_layer_id_t layer_id = {};
  layer_id.spatial_layer_id = sl;
  layer_id.temporal_layer_id = 0;
  EXPECT_EQ(aom_codec_control(enc, AV1E_SET_SVC_LAYER_ID, &layer_id),
            AOM_CODEC_OK);

  aom_svc_ref_frame_config_t ref_cfg = {};
  if (frame_idx == 0) {
    if (sl == 0) {
      ref_cfg.refresh[0] = 1;
    } else {
      ref_cfg.reference[0] = 1;
      ref_cfg.ref_idx[0] = 0;
      ref_cfg.refresh[1] = 1;
    }
  } else {
    ref_cfg.reference[0] = 1;
    ref_cfg.ref_idx[0] = sl;
    if (sl == 1) {
      ref_cfg.reference[1] = 1;
      ref_cfg.ref_idx[1] = 0;
    }
    ref_cfg.refresh[sl] = 1;
  }
  EXPECT_EQ(aom_codec_control(enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg),
            AOM_CODEC_OK);
  return EncodeFrame(enc, img, pts);
}

TEST(EncodeAPI, SetCqQindexValidatesRange) {
  aom_codec_ctx_t enc;
  ASSERT_NO_FATAL_FAILURE(InitRealtimeAomQCqQindexEncoder(64, 64, 0, &enc));

  for (unsigned int qindex : { 0u, 1u, 129u, 255u }) {
    SCOPED_TRACE(qindex);
    EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, qindex),
              AOM_CODEC_OK);
  }
  for (unsigned int bad_qindex : { 256u, UINT_MAX }) {
    SCOPED_TRACE(bad_qindex);
    EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, bad_qindex),
              AOM_CODEC_INVALID_PARAM);
    EXPECT_NE(aom_codec_error_detail(&enc), nullptr);
  }

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, SetCqQindexAppliesExactBitstreamQindex) {
  constexpr unsigned int kWidth = 128;
  constexpr unsigned int kHeight = 128;
  aom_codec_ctx_t enc;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeAomQCqQindexEncoder(kWidth, kHeight, 0, &enc));

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1),
      &aom_img_free);
  ASSERT_NE(img.get(), nullptr);
  FillImageRandom(img.get());

  size_t size_q1 = 0;
  size_t size_q130 = 0;
  size_t size_q255 = 0;
  aom_codec_pts_t pts = 0;
  for (unsigned int qindex : { 0u, 1u, 129u, 130u, 131u, 254u, 255u }) {
    SCOPED_TRACE(qindex);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, qindex),
              AOM_CODEC_OK);
    const EncodedFrame pkt =
        EncodeFrame(&enc, img.get(), pts++, AOM_EFLAG_FORCE_KF);
    ASSERT_FALSE(pkt.bytes.empty());
    int last_q = -1;
    ASSERT_EQ(aom_codec_control(&enc, AOME_GET_LAST_QUANTIZER, &last_q),
              AOM_CODEC_OK);
    EXPECT_EQ(last_q, static_cast<int>(qindex));
    if (qindex == 1u) size_q1 = pkt.bytes.size();
    if (qindex == 130u) size_q130 = pkt.bytes.size();
    if (qindex == 255u) size_q255 = pkt.bytes.size();
  }
  EXPECT_GT(size_q1, size_q130);
  EXPECT_GT(size_q130, size_q255);

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, SetCqQindexLastCallWinsWithCqLevel) {
  constexpr unsigned int kWidth = 128;
  constexpr unsigned int kHeight = 128;
  aom_codec_ctx_t enc;
  aom_codec_enc_cfg_t cfg;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeAomQCqQindexEncoder(kWidth, kHeight, 0, &enc, &cfg));

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1),
      &aom_img_free);
  ASSERT_NE(img.get(), nullptr);
  FillImageRandom(img.get());

  auto encode_and_get_q = [&](aom_codec_pts_t pts) {
    const EncodedFrame pkt = EncodeFrame(&enc, img.get(), pts);
    EXPECT_FALSE(pkt.bytes.empty());
    int last_q = -1;
    EXPECT_EQ(aom_codec_control(&enc, AOME_GET_LAST_QUANTIZER, &last_q),
              AOM_CODEC_OK);
    return last_q;
  };

  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, 131u), AOM_CODEC_OK);
  EXPECT_EQ(encode_and_get_q(0), 131);

  EXPECT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, 256u),
            AOM_CODEC_INVALID_PARAM);
  EXPECT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, 64u),
            AOM_CODEC_INVALID_PARAM);
  EXPECT_EQ(encode_and_get_q(1), 131);

  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, 20u), AOM_CODEC_OK);
  EXPECT_EQ(encode_and_get_q(2), 80);

  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, 81u), AOM_CODEC_OK);
  EXPECT_EQ(encode_and_get_q(3), 81);

  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  EXPECT_EQ(encode_and_get_q(4), 81);

  ASSERT_EQ(aom_codec_set_option(&enc, "cq-level", "15"), AOM_CODEC_OK);
  EXPECT_EQ(encode_and_get_q(5), 60);

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

TEST(EncodeAPI, SetCqQindexAppliesPerSpatialLayerInSvc) {
  constexpr unsigned int kWidth = 640;
  constexpr unsigned int kHeight = 360;
  constexpr int kNumSl = 2;
  const int num[kNumSl] = { 1, 1 };
  const int den[kNumSl] = { 2, 1 };
  const int bitrates[kNumSl] = { 0, 0 };

  aom_codec_ctx_t enc_a;
  aom_codec_ctx_t enc_b;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeAomQCqQindexEncoder(kWidth, kHeight, 3, &enc_a));
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeAomQCqQindexEncoder(kWidth, kHeight, 3, &enc_b));
  ASSERT_NO_FATAL_FAILURE(SetSvc(&enc_a, kNumSl, num, den, bitrates));
  ASSERT_NO_FATAL_FAILURE(SetSvc(&enc_b, kNumSl, num, den, bitrates));

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1),
      &aom_img_free);
  ASSERT_NE(img.get(), nullptr);

  aom_codec_pts_t pts = 0;
  for (unsigned int frame = 0; frame < 4; ++frame) {
    FillMovingPatternImage(img.get(), frame);
    for (int sl = 0; sl < kNumSl; ++sl) {
      const unsigned int q_a = (sl == 0) ? 129u : 173u;
      const unsigned int q_b = (sl == 0) ? 173u : 129u;
      ASSERT_EQ(aom_codec_control(&enc_a, AV1E_SET_CQ_QINDEX, q_a),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc_b, AV1E_SET_CQ_QINDEX, q_b),
                AOM_CODEC_OK);
      const EncodedFrame pkt_a =
          EncodeSpatialLayerFrame(&enc_a, img.get(), sl, frame, pts);
      const EncodedFrame pkt_b =
          EncodeSpatialLayerFrame(&enc_b, img.get(), sl, frame, pts);
      ++pts;
      ASSERT_FALSE(pkt_a.bytes.empty());
      ASSERT_FALSE(pkt_b.bytes.empty());
      int last_qa = -1;
      int last_qb = -1;
      ASSERT_EQ(aom_codec_control(&enc_a, AOME_GET_LAST_QUANTIZER, &last_qa),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_control(&enc_b, AOME_GET_LAST_QUANTIZER, &last_qb),
                AOM_CODEC_OK);
      EXPECT_EQ(last_qa, static_cast<int>(q_a));
      EXPECT_EQ(last_qb, static_cast<int>(q_b));
    }
  }

  ASSERT_EQ(aom_codec_destroy(&enc_a), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_b), AOM_CODEC_OK);
}

TEST(EncodeAPI, SetCqQindexBetweenSpatialLayersMatchesUnchanged) {
  constexpr unsigned int kWidth = 640;
  constexpr unsigned int kHeight = 360;
  constexpr int kNumSl = 2;
  constexpr unsigned int kCqQindex = 160u;
  const int num[kNumSl] = { 1, 1 };
  const int den[kNumSl] = { 2, 1 };
  const int bitrates[kNumSl] = { 0, 0 };

  aom_codec_ctx_t enc_baseline;
  aom_codec_ctx_t enc_reapplied;
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeAomQCqQindexEncoder(kWidth, kHeight, 3, &enc_baseline));
  ASSERT_NO_FATAL_FAILURE(
      InitRealtimeAomQCqQindexEncoder(kWidth, kHeight, 3, &enc_reapplied));
  ASSERT_NO_FATAL_FAILURE(SetSvc(&enc_baseline, kNumSl, num, den, bitrates));
  ASSERT_NO_FATAL_FAILURE(SetSvc(&enc_reapplied, kNumSl, num, den, bitrates));
  ASSERT_EQ(aom_codec_control(&enc_baseline, AV1E_SET_CQ_QINDEX, kCqQindex),
            AOM_CODEC_OK);

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1),
      &aom_img_free);
  ASSERT_NE(img.get(), nullptr);

  aom_codec_pts_t pts = 0;
  for (unsigned int frame = 0; frame < 8; ++frame) {
    FillMovingPatternImage(img.get(), frame);
    for (int sl = 0; sl < kNumSl; ++sl) {
      SCOPED_TRACE(::testing::Message() << "frame=" << frame << " sl=" << sl);
      ASSERT_EQ(
          aom_codec_control(&enc_reapplied, AV1E_SET_CQ_QINDEX, kCqQindex),
          AOM_CODEC_OK);
      const EncodedFrame base_pkt =
          EncodeSpatialLayerFrame(&enc_baseline, img.get(), sl, frame, pts);
      const EncodedFrame reapplied_pkt =
          EncodeSpatialLayerFrame(&enc_reapplied, img.get(), sl, frame, pts);
      ++pts;
      ASSERT_FALSE(base_pkt.bytes.empty());
      EXPECT_EQ(reapplied_pkt.bytes, base_pkt.bytes);
    }
  }

  ASSERT_EQ(aom_codec_destroy(&enc_baseline), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_destroy(&enc_reapplied), AOM_CODEC_OK);
}

TEST(EncodeAPI, SetCqQindexDefaultFixedQpOffsets) {
  constexpr unsigned int kWidth = 128;
  constexpr unsigned int kHeight = 128;
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_lag_in_frames = 0;
  cfg.g_threads = 1;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_min_quantizer = 10;
  cfg.rc_max_quantizer = 50;
  cfg.use_fixed_qp_offsets = 0;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 10), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 0), AOM_CODEC_OK);

  std::unique_ptr<aom_image_t, decltype(&aom_img_free)> img(
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1),
      &aom_img_free);
  ASSERT_NE(img.get(), nullptr);

  auto encode_and_get_q = [&](unsigned int frame) {
    FillMovingPatternImage(img.get(), frame);
    const EncodedFrame pkt = EncodeFrame(&enc, img.get(), frame);
    EXPECT_FALSE(pkt.bytes.empty());
    int last_q = -1;
    EXPECT_EQ(aom_codec_control(&enc, AOME_GET_LAST_QUANTIZER, &last_q),
              AOM_CODEC_OK);
    return last_q;
  };

  // With use_fixed_qp_offsets == 0 in AOM_Q, av1_rc_pick_q_and_bounds() runs
  // rc_pick_q_and_bounds_q_mode(): keyframes and golden/altref frames may be
  // boosted lower than cq_qindex, while leaf inter frames use the exact qindex,
  // clamped to the qindex range mapped from [rc_min_quantizer,
  // rc_max_quantizer].
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, 131u), AOM_CODEC_OK);
  const int q_kf = encode_and_get_q(0);
  EXPECT_GE(q_kf, 40);
  EXPECT_LT(q_kf, 131);
  EXPECT_EQ(encode_and_get_q(1), 131);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, 133u), AOM_CODEC_OK);
  EXPECT_EQ(encode_and_get_q(2), 133);

  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, 250u), AOM_CODEC_OK);
  EXPECT_EQ(encode_and_get_q(3), 200);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_CQ_QINDEX, 10u), AOM_CODEC_OK);
  EXPECT_EQ(encode_and_get_q(4), 40);

  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

// Regression test for b/598057091: on a 2-spatial-layer L2T1_KEY screen-content
// stream at speed 8, a 64x64 top strip with variance between 50 and 100 causes
// all inter modes to be skipped on S1 key superframes. Intra fallback must
// evaluate at least DC_PRED instead of committing an uninitialized stack MV.
TEST(EncodeAPI, SvcScreenIntraFallbackIssue598057091) {
  constexpr int kWidth = 720;
  constexpr int kHeight = 1280;
  constexpr int kStrip = 64;
  constexpr int kScroll = 256;
  constexpr int kCell = 4;

  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME),
            AOM_CODEC_OK);
  cfg.g_w = kWidth;
  cfg.g_h = kHeight;
  cfg.g_threads = 4;
  cfg.g_timebase.num = 1;
  cfg.g_timebase.den = 90000;
  cfg.rc_target_bitrate = 1000;
  cfg.rc_end_usage = AOM_CBR;
  cfg.g_pass = AOM_RC_ONE_PASS;
  cfg.g_lag_in_frames = 0;
  cfg.kf_mode = AOM_KF_DISABLED;
  cfg.rc_min_quantizer = 10;
  cfg.rc_max_quantizer = 63;

  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 8), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TUNE_CONTENT, AOM_CONTENT_SCREEN),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AQ_MODE, 3), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_CDEF, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_PALETTE, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_AUTO_TILES, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_ORDER_HINT, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_REF_FRAME_MVS, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_GLOBAL_MOTION, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_WARPED_MOTION, 0),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_OBMC, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ENABLE_INTRABC, 0), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_COEFF_COST_UPD_FREQ, 3),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MODE_COST_UPD_FREQ, 3),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MV_COST_UPD_FREQ, 3),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MAX_REFERENCE_FRAMES, 3),
            AOM_CODEC_OK);

  aom_svc_params_t svc = {};
  svc.number_spatial_layers = 2;
  svc.number_temporal_layers = 1;
  svc.scaling_factor_num[0] = 1;
  svc.scaling_factor_den[0] = 2;
  svc.scaling_factor_num[1] = 1;
  svc.scaling_factor_den[1] = 1;
  svc.layer_target_bitrate[0] = 300;
  svc.layer_target_bitrate[1] = 1000;
  svc.framerate_factor[0] = 1;
  svc.min_quantizers[0] = svc.min_quantizers[1] = 10;
  svc.max_quantizers[0] = svc.max_quantizers[1] = 63;
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_PARAMS, &svc), AOM_CODEC_OK);

#if CONFIG_AV1_DECODER
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), nullptr, 0),
            AOM_CODEC_OK);
#endif

  aom_image_t *const img =
      aom_img_alloc(nullptr, AOM_IMG_FMT_I420, kWidth, kHeight, 1);
  ASSERT_NE(img, nullptr);
  memset(img->planes[AOM_PLANE_U], 128,
         static_cast<size_t>(img->stride[AOM_PLANE_U]) * (kHeight / 2));
  memset(img->planes[AOM_PLANE_V], 128,
         static_cast<size_t>(img->stride[AOM_PLANE_V]) * (kHeight / 2));

  auto encode_layer = [&](int frame, int sl, int ref_slot, int refresh_slot,
                          aom_enc_frame_flags_t flags) {
    aom_svc_layer_id_t id = { sl, 0 };
    aom_svc_ref_frame_config_t rc = {};
    if (ref_slot >= 0) {
      rc.ref_idx[0] = ref_slot;
      rc.reference[0] = 1;
    }
    rc.refresh[refresh_slot] = 1;
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_LAYER_ID, &id),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SVC_REF_FRAME_CONFIG, &rc),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_encode(&enc, img, frame * 3000, 3000, flags),
              AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
#if CONFIG_AV1_DECODER
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        ASSERT_EQ(aom_codec_decode(
                      &dec, static_cast<const uint8_t *>(pkt->data.frame.buf),
                      pkt->data.frame.sz, nullptr),
                  AOM_CODEC_OK);
      }
#else
      (void)pkt;
#endif
    }
  };

  for (int f = 0; f < 6; ++f) {
    for (int y = 0; y < kHeight; ++y) {
      uint8_t *const row = img->planes[AOM_PLANE_Y] + y * img->stride[0];
      for (int x = 0; x < kWidth; ++x) {
        if (y < kStrip) {
          // Four flat 32x32 quadrants per 64x64 SB (luma variance 81).
          row[x] = (((x & 63) < 32) != ((y & 63) < 32)) ? 101 : 119;
        } else {
          // Textured cells scrolling down by kScroll pixels per frame.
          // Uses uint64_t intermediates masked to 32 bits to avoid unsigned
          // overflow under -fsanitize=integer.
          const int yy = y - kStrip - f * kScroll + (1 << 24);
          const uint64_t hx = static_cast<uint64_t>(x / kCell) * 2654435761ull;
          const uint64_t hy = static_cast<uint64_t>(yy / kCell) * 40503ull;
          uint32_t h = static_cast<uint32_t>((hx ^ hy) & 0xffffffffu);
          h ^= h >> 13;
          h = static_cast<uint32_t>((static_cast<uint64_t>(h) * 0x5bd1e995ull) &
                                    0xffffffffu);
          h ^= h >> 15;
          row[x] = static_cast<uint8_t>(40 + (h >> 7) % 176);
        }
      }
    }
    // Alternate key superframes (S1 predicts from S0) and delta superframes.
    if ((f & 1) == 0) {
      ASSERT_NO_FATAL_FAILURE(encode_layer(f, 0, -1, 0, AOM_EFLAG_FORCE_KF));
      ASSERT_NO_FATAL_FAILURE(encode_layer(f, 1, 0, 1, 0));
    } else {
      ASSERT_NO_FATAL_FAILURE(encode_layer(f, 0, 0, 0, 0));
      ASSERT_NO_FATAL_FAILURE(encode_layer(f, 1, 1, 1, 0));
    }
  }

  aom_img_free(img);
#if CONFIG_AV1_DECODER
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
#endif
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

}  // namespace
