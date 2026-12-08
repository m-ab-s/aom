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

#ifndef AOM_AV1_COMMON_RECONINTRA_H_
#define AOM_AV1_COMMON_RECONINTRA_H_

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "config/aom_config.h"

#include "aom/aom_integer.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/blockd.h"

#ifdef __cplusplus
extern "C" {
#endif

void av1_init_intra_predictors(void);
void av1_predict_intra_block_facade(const AV1_COMMON *cm, MACROBLOCKD *xd,
                                    int plane, int blk_col, int blk_row,
                                    TX_SIZE tx_size);
void av1_predict_intra_block(const MACROBLOCKD *xd, BLOCK_SIZE sb_size,
                             int enable_intra_edge_filter, int wpx, int hpx,
                             TX_SIZE tx_size, PREDICTION_MODE mode,
                             int angle_delta, int use_palette,
                             FILTER_INTRA_MODE filter_intra_mode,
                             const uint8_t *ref, int ref_stride, uint8_t *dst,
                             int dst_stride, int col_off, int row_off,
                             int plane);

// Mapping of interintra to intra mode for use in the intra component
static const PREDICTION_MODE interintra_to_intra_mode[INTERINTRA_MODES] = {
  DC_PRED, V_PRED, H_PRED, SMOOTH_PRED
};

// Mapping of intra mode to the interintra mode
static const INTERINTRA_MODE intra_to_interintra_mode[INTRA_MODES] = {
  II_DC_PRED, II_V_PRED, II_H_PRED, II_V_PRED,      II_SMOOTH_PRED, II_V_PRED,
  II_H_PRED,  II_H_PRED, II_V_PRED, II_SMOOTH_PRED, II_SMOOTH_PRED
};

#define FILTER_INTRA_SCALE_BITS 4

static inline int av1_is_directional_mode(PREDICTION_MODE mode) {
  return mode >= V_PRED && mode <= D67_PRED;
}

static inline int av1_is_diagonal_mode(PREDICTION_MODE mode) {
  return mode >= D45_PRED && mode <= D67_PRED;
}

static inline int av1_use_angle_delta(BLOCK_SIZE bsize) {
  return bsize >= BLOCK_8X8;
}

static inline int av1_allow_intrabc(const AV1_COMMON *const cm) {
  return frame_is_intra_only(cm) && cm->features.allow_screen_content_tools &&
         cm->features.allow_intrabc;
}

static inline int av1_filter_intra_allowed_bsize(const AV1_COMMON *const cm,
                                                 BLOCK_SIZE bs) {
  if (!cm->seq_params->enable_filter_intra || bs == BLOCK_INVALID) return 0;

  return block_size_wide[bs] <= 32 && block_size_high[bs] <= 32;
}

static inline int av1_filter_intra_allowed(const AV1_COMMON *const cm,
                                           const MB_MODE_INFO *mbmi) {
  return mbmi->mode == DC_PRED &&
         mbmi->palette_mode_info.palette_size[0] == 0 &&
         av1_filter_intra_allowed_bsize(cm, mbmi->bsize);
}

extern const int8_t av1_filter_intra_taps[FILTER_INTRA_MODES][8][8];

static const int16_t dr_intra_derivative[90] = {
  // More evenly spread out angles and limited to 10-bit
  // Values that are 0 will never be used
  //                    Approx angle
  0,    0, 0,        //
  1023, 0, 0,        // 3, ...
  547,  0, 0,        // 6, ...
  372,  0, 0, 0, 0,  // 9, ...
  273,  0, 0,        // 14, ...
  215,  0, 0,        // 17, ...
  178,  0, 0,        // 20, ...
  151,  0, 0,        // 23, ... (113 & 203 are base angles)
  132,  0, 0,        // 26, ...
  116,  0, 0,        // 29, ...
  102,  0, 0, 0,     // 32, ...
  90,   0, 0,        // 36, ...
  80,   0, 0,        // 39, ...
  71,   0, 0,        // 42, ...
  64,   0, 0,        // 45, ... (45 & 135 are base angles)
  57,   0, 0,        // 48, ...
  51,   0, 0,        // 51, ...
  45,   0, 0, 0,     // 54, ...
  40,   0, 0,        // 58, ...
  35,   0, 0,        // 61, ...
  31,   0, 0,        // 64, ...
  27,   0, 0,        // 67, ... (67 & 157 are base angles)
  23,   0, 0,        // 70, ...
  19,   0, 0,        // 73, ...
  15,   0, 0, 0, 0,  // 76, ...
  11,   0, 0,        // 81, ...
  7,    0, 0,        // 84, ...
  3,    0, 0,        // 87, ...
};

// Get the shift (up-scaled by 256) in X w.r.t a unit change in Y.
// If angle > 0 && angle < 90, dx = -((int)(256 / t));
// If angle > 90 && angle < 180, dx = (int)(256 / t);
// If angle > 180 && angle < 270, dx = 1;
static inline int av1_get_dx(int angle) {
  if (angle > 0 && angle < 90) {
    return dr_intra_derivative[angle];
  } else if (angle > 90 && angle < 180) {
    return dr_intra_derivative[180 - angle];
  } else {
    // In this case, we are not really going to use dx. We may return any value.
    return 1;
  }
}

// Get the shift (up-scaled by 256) in Y w.r.t a unit change in X.
// If angle > 0 && angle < 90, dy = 1;
// If angle > 90 && angle < 180, dy = (int)(256 * t);
// If angle > 180 && angle < 270, dy = -((int)(256 * t));
static inline int av1_get_dy(int angle) {
  if (angle > 90 && angle < 180) {
    return dr_intra_derivative[angle - 90];
  } else if (angle > 180 && angle < 270) {
    return dr_intra_derivative[270 - angle];
  } else {
    // In this case, we are not really going to use dy. We may return any value.
    return 1;
  }
}

static inline int av1_use_intra_edge_upsample(int bs0, int bs1, int delta,
                                              int type) {
  const int d = abs(delta);
  const int blk_wh = bs0 + bs1;
  if (d == 0 || d >= 40) return 0;
  return type ? (blk_wh <= 8) : (blk_wh <= 16);
}
static AOM_FORCE_INLINE uint32_t av1_sum_left_col_lbd(const uint8_t *left_ref,
                                                      ptrdiff_t ref_stride,
                                                      int txhpx) {
  assert(txhpx >= 4 && (txhpx & 3) == 0);
  const ptrdiff_t s2 = ref_stride * 2;
  const ptrdiff_t s3 = ref_stride * 3;
  const ptrdiff_t s4 = ref_stride * 4;
  uint32_t sum0 = (uint32_t)left_ref[0] + (uint32_t)left_ref[ref_stride];
  uint32_t sum1 = (uint32_t)left_ref[s2] + (uint32_t)left_ref[s3];
  while ((txhpx -= 4) != 0) {
    left_ref += s4;
    sum0 += (uint32_t)left_ref[0] + (uint32_t)left_ref[ref_stride];
    sum1 += (uint32_t)left_ref[s2] + (uint32_t)left_ref[s3];
  }
  return sum0 + sum1;
}

static AOM_FORCE_INLINE void av1_fill_block_lbd(uint8_t *dst,
                                                ptrdiff_t dst_stride,
                                                uint8_t val, int txwpx,
                                                int txhpx) {
  assert(txhpx >= 4);
  if (txwpx == 4) {
    assert((txhpx & 3) == 0);
    const uint32_t v = (uint32_t)val * 0x01010101u;
    // Avoid GCC over-unrolling the 4-row fill loop.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      memcpy(dst, &v, 4);
      memcpy(dst + dst_stride, &v, 4);
      dst += dst_stride * 2;
      memcpy(dst, &v, 4);
      memcpy(dst + dst_stride, &v, 4);
      dst += dst_stride * 2;
      txhpx -= 4;
    } while (txhpx != 0);
  } else if (txwpx == 8) {
    assert((txhpx & 3) == 0);
    const uint64_t v = (uint64_t)val * 0x0101010101010101ULL;
    // Avoid GCC over-unrolling the 4-row fill loop.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      memcpy(dst, &v, 8);
      memcpy(dst + dst_stride, &v, 8);
      dst += dst_stride * 2;
      memcpy(dst, &v, 8);
      memcpy(dst + dst_stride, &v, 8);
      dst += dst_stride * 2;
      txhpx -= 4;
    } while (txhpx != 0);
  } else if (txwpx == 16) {
    do {
      memset(dst, val, 16);
      dst += dst_stride;
    } while (--txhpx != 0);
  } else if (txwpx == 32) {
    do {
      memset(dst, val, 32);
      dst += dst_stride;
    } while (--txhpx != 0);
  } else {
    assert(txwpx == 64);
    do {
      memset(dst, val, 64);
      dst += dst_stride;
    } while (--txhpx != 0);
  }
}

static AOM_FORCE_INLINE uint8_t av1_dc_val_from_sums_lbd(
    TX_SIZE tx_size, int txwpx, int txhpx, uint32_t sum_top, uint32_t sum_left,
    int n_top_px, int n_left_px) {
  assert((unsigned int)tx_size < TX_SIZES_ALL);
  if (n_top_px > 0 && n_left_px > 0) {
    // Reciprocal multiplication tables to divide by (txwpx + txhpx) for square,
    // 1:2 / 2:1, and 1:4 / 4:1 transform blocks.
    static const uint8_t dc_shift1_tab[TX_SIZES_ALL] = {
      2, 3, 4, 5, 6,  // 4x4, 8x8, 16x16, 32x32, 64x64
      2, 2, 3, 3, 4, 4,
      5, 5,             // 4x8, 8x4, 8x16, 16x8, 16x32, 32x16, 32x64, 64x32
      2, 2, 3, 3, 4, 4  // 4x16, 16x4, 8x32, 32x8, 16x64, 64x16
    };
    static const uint16_t dc_mult_tab[TX_SIZES_ALL] = {
      0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x5556, 0x5556,
      0x5556, 0x5556, 0x5556, 0x5556, 0x5556, 0x5556, 0x3334,
      0x3334, 0x3334, 0x3334, 0x3334, 0x3334
    };
    const uint32_t total =
        sum_top + sum_left + (uint32_t)((txwpx + txhpx) >> 1);
    return (
        uint8_t)(((total >> dc_shift1_tab[tx_size]) * dc_mult_tab[tx_size]) >>
                 16);
  } else if (n_top_px > 0) {
    const int log2_w = tx_size_wide_log2[tx_size];
    return (uint8_t)((sum_top + (uint32_t)(txwpx >> 1)) >> log2_w);
  } else if (n_left_px > 0) {
    const int log2_h = tx_size_high_log2[tx_size];
    return (uint8_t)((sum_left + (uint32_t)(txhpx >> 1)) >> log2_h);
  }
  return 128;
}

#if CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY
uint8_t av1_compute_dc_val_cfl_lbd(const MACROBLOCKD *xd, int plane,
                                   TX_SIZE tx_size);
#endif  // CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // AOM_AV1_COMMON_RECONINTRA_H_
