/*
 * Copyright (c) 2020, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <assert.h>
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "config/av1_rtcd.h"
#include "aom_dsp/mathutils.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/temporal_filter.h"

#define SSE_STRIDE BW

static AOM_FORCE_INLINE void get_squared_error_avx2(
    const uint16_t *frame1, const unsigned int stride, const uint16_t *frame2,
    const unsigned int stride2, const int block_width, const int block_height,
    uint32_t *frame_sse, const unsigned int sse_stride) {
  assert((uintptr_t)frame_sse % 32 == 0);
  assert(sse_stride % 8 == 0);
  assert(block_width >= 16 && block_width % 16 == 0);
  const uint16_t *src1 = frame1;
  const uint16_t *src2 = frame2;
  for (int i = 0; i < block_height; i++) {
    for (int j = 0; j < block_width; j += 16) {
      const __m256i v_src1 = _mm256_loadu_si256((const __m256i *)(src1 + j));
      const __m256i v_src2 = _mm256_loadu_si256((const __m256i *)(src2 + j));
      const __m256i v_diff = _mm256_sub_epi16(v_src1, v_src2);
      const __m256i v_mullo = _mm256_mullo_epi16(v_diff, v_diff);
      const __m256i v_mulhi = _mm256_mulhi_epi16(v_diff, v_diff);

      const __m256i v_lo = _mm256_unpacklo_epi16(v_mullo, v_mulhi);
      const __m256i v_hi = _mm256_unpackhi_epi16(v_mullo, v_mulhi);
      const __m256i diff_lo =
          _mm256_inserti128_si256(v_lo, _mm256_extracti128_si256(v_hi, 0), 1);
      const __m256i diff_hi =
          _mm256_inserti128_si256(v_hi, _mm256_extracti128_si256(v_lo, 1), 0);

      _mm256_store_si256((__m256i *)(frame_sse + j), diff_lo);
      _mm256_store_si256((__m256i *)(frame_sse + j + 8), diff_hi);
    }
    src1 += stride;
    src2 += stride2;
    frame_sse += sse_stride;
  }
}

static AOM_FORCE_INLINE void highbd_apply_temporal_filter(
    const uint16_t *frame1, const unsigned int stride, const uint16_t *frame2,
    const unsigned int stride2, const int block_width, const int block_height,
    const int *subblock_mses, unsigned int *accumulator, uint16_t *count,
    uint32_t *frame_sse, const uint32_t *luma_sse_sum, int bd,
    const double inv_num_ref_pixels, const double decay_factor,
    const double inv_factor, const double weight_factor, const double *d_factor,
    int tf_wgt_calc_lvl) {
  assert(((block_width == 64) || (block_width == 32)) &&
         ((block_height == 64) || (block_height == 32)));
  assert(block_width <= BW);
  assert(luma_sse_sum == NULL || (uintptr_t)luma_sse_sum % 32 == 0);

  get_squared_error_avx2(frame1, stride, frame2, stride2, block_width,
                         block_height, frame_sse, SSE_STRIDE);

  // Single-row 5-tap vertical box sum with 2-pixel left/right border padding.
  // vbase[-2..block_width+1] holds 5-row sums (max 5 * 4095^2 = 83,845,125)
  // with 2-px edge replication; the +8 offset keeps vbase 32-byte aligned.
  DECLARE_ALIGNED(32, uint32_t, vert5[BW + 16]);
  uint32_t *const vbase = vert5 + 8;
  const uint32_t *const row0 = frame_sse;
  const uint32_t *const row1 = frame_sse + SSE_STRIDE;
  const uint32_t *const row2 = frame_sse + 2 * SSE_STRIDE;
  // Rows -2 and -1 replicate row 0, so row 0 starts at 3 * row0 + row1 + row2.
  for (int j = 0; j < block_width; j += 8) {
    const __m256i r0 = _mm256_load_si256((const __m256i *)(row0 + j));
    const __m256i r1 = _mm256_load_si256((const __m256i *)(row1 + j));
    const __m256i r2 = _mm256_load_si256((const __m256i *)(row2 + j));
    const __m256i r0_x3 = _mm256_add_epi32(_mm256_slli_epi32(r0, 1), r0);
    const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(r0_x3, r1), r2);
    _mm256_store_si256((__m256i *)(vbase + j), sum);
  }
  vbase[-2] = vbase[-1] = vbase[0];
  vbase[block_width] = vbase[block_width + 1] = vbase[block_width - 1];

  double subblock_mses_scaled[NUM_16X16];
  double d_factor_decayed[NUM_16X16];
  for (int idx = 0; idx < NUM_16X16; idx++) {
    subblock_mses_scaled[idx] = subblock_mses[idx] * inv_factor;
    d_factor_decayed[idx] = d_factor[idx] * decay_factor;
  }

  const int half_h = block_height >> 1;
  const int quarter_h = block_height >> 2;
  const int half_w = block_width >> 1;
  const int quarter_w = block_width >> 2;
  assert(bd >= 8 && bd <= 12);
  const int shift = (bd - 8) * 2;
  const __m128i v_shift = _mm_cvtsi32_si128(shift);

  for (int i = 0; i < block_height; i++) {
    // 16x16 subblock index uses Z-order: 32x32 quadrant * 4 + 16x16 subblock.
    const int y_subblock =
        ((i >= half_h) << 3) + (((i & (half_h - 1)) >= quarter_h) << 1);
    const uint32_t *const luma_sse_sum_temp =
        (luma_sse_sum != NULL) ? (luma_sse_sum + i * BW) : NULL;
    for (int j = 0; j < block_width; j += 8) {
      const __m256i v_m2 = _mm256_loadu_si256((const __m256i *)(vbase + j - 2));
      const __m256i v_m1 = _mm256_loadu_si256((const __m256i *)(vbase + j - 1));
      const __m256i v_0 = _mm256_load_si256((const __m256i *)(vbase + j));
      const __m256i v_p1 = _mm256_loadu_si256((const __m256i *)(vbase + j + 1));
      const __m256i v_p2 = _mm256_loadu_si256((const __m256i *)(vbase + j + 2));
      const __m256i sum01 = _mm256_add_epi32(v_m2, v_m1);
      const __m256i sum23 = _mm256_add_epi32(v_0, v_p1);
      // 5-tap horizontal sum over vbase[j-2..j+2]; max 25 * 4095^2 =
      // 419,225,625.
      const __m256i acc_sse =
          _mm256_add_epi32(_mm256_add_epi32(sum01, sum23), v_p2);

      // luma_sse_sum_temp is NULL on Y plane; chroma adds 1-4 luma samples
      // (total diff_sse <= 29 * 4095^2 = 486,301,725 < INT32_MAX).
      __m256i diff_sse_vec =
          (luma_sse_sum_temp != NULL)
              ? _mm256_add_epi32(
                    acc_sse,
                    _mm256_load_si256((const __m256i *)(luma_sse_sum_temp + j)))
              : acc_sse;

      // Scale down the difference for high bit depth input (shift == 0 is a
      // branchless no-op for 8-bit internal).
      diff_sse_vec = _mm256_srl_epi32(diff_sse_vec, v_shift);
      DECLARE_ALIGNED(32, uint32_t, diff_sse_arr[8]);
      _mm256_store_si256((__m256i *)diff_sse_arr, diff_sse_vec);

      const int x_subblock =
          ((j >= half_w) << 2) + ((j & (half_w - 1)) >= quarter_w);
      const int subblock_idx = y_subblock + x_subblock;
      const double blk_error = subblock_mses_scaled[subblock_idx];
      const double d_factor_val = d_factor_decayed[subblock_idx];
      const int dst_offset = i * block_width + j;
      const int src2_offset = i * stride2 + j;

      if (tf_wgt_calc_lvl == 0) {
        for (int k = 0; k < 8; k++) {
          const double window_error = diff_sse_arr[k] * inv_num_ref_pixels;
          const double combined_error =
              weight_factor * window_error + blk_error;
          double scaled_error = combined_error * d_factor_val;
          scaled_error = AOMMIN(scaled_error, 7);
          const int weight = (int)(exp(-scaled_error) * TF_WEIGHT_SCALE);
          count[dst_offset + k] += weight;
          accumulator[dst_offset + k] += weight * frame2[src2_offset + k];
        }
      } else {
        for (int k = 0; k < 8; k++) {
          const double window_error = diff_sse_arr[k] * inv_num_ref_pixels;
          const double combined_error =
              weight_factor * window_error + blk_error;
          double scaled_error = combined_error * d_factor_val;
          scaled_error = AOMMIN(scaled_error, 7);
          const float fweight =
              approx_exp((float)-scaled_error) * TF_WEIGHT_SCALE;
          const int weight = iroundpf(fweight);
          count[dst_offset + k] += weight;
          accumulator[dst_offset + k] += weight * frame2[src2_offset + k];
        }
      }
    }
    if (i + 1 < block_height) {
      // Slide vert5 to row i+1 via cur - row(clip(i-2)) + row(clip(i+3)).
      const int out_row = (i >= 2) ? (i - 2) : 0;
      const int in_row = (i + 3 < block_height) ? (i + 3) : (block_height - 1);
      const uint32_t *const out_ptr = frame_sse + out_row * SSE_STRIDE;
      const uint32_t *const in_ptr = frame_sse + in_row * SSE_STRIDE;
      for (int j = 0; j < block_width; j += 8) {
        const __m256i cur = _mm256_load_si256((const __m256i *)(vbase + j));
        const __m256i out_v = _mm256_load_si256((const __m256i *)(out_ptr + j));
        const __m256i in_v = _mm256_load_si256((const __m256i *)(in_ptr + j));
        _mm256_store_si256(
            (__m256i *)(vbase + j),
            _mm256_add_epi32(_mm256_sub_epi32(cur, out_v), in_v));
      }
      vbase[-2] = vbase[-1] = vbase[0];
      vbase[block_width] = vbase[block_width + 1] = vbase[block_width - 1];
    }
  }
}

void av1_highbd_apply_temporal_filter_avx2(
    const YV12_BUFFER_CONFIG *frame_to_filter, const MACROBLOCKD *mbd,
    const BLOCK_SIZE block_size, const int mb_row, const int mb_col,
    const int num_planes, const double *noise_levels, const MV *subblock_mvs,
    const int *subblock_mses, const int q_factor, const int filter_strength,
    int tf_wgt_calc_lvl, const uint8_t *pred, uint32_t *accum,
    uint16_t *count) {
  const int is_high_bitdepth = frame_to_filter->flags & YV12_FLAG_HIGHBITDEPTH;
  assert(block_size == BLOCK_64X64 && "Only support 64x64  block with avx2!");
  assert(TF_WINDOW_LENGTH == 5 && "Only support window length 5 with avx2!");
  assert(num_planes >= 1 && num_planes <= MAX_MB_PLANE);
  (void)is_high_bitdepth;

  const int mb_height = block_size_high[block_size];
  const int mb_width = block_size_wide[block_size];
  const int frame_height = frame_to_filter->y_crop_height;
  const int frame_width = frame_to_filter->y_crop_width;
  const int min_frame_size = AOMMIN(frame_height, frame_width);
  // Variables to simplify combined error calculation.
  const double inv_factor = 1.0 / ((TF_WINDOW_BLOCK_BALANCE_WEIGHT + 1) *
                                   TF_SEARCH_ERROR_NORM_WEIGHT);
  const double weight_factor =
      (double)TF_WINDOW_BLOCK_BALANCE_WEIGHT * inv_factor;
  // Adjust filtering based on q.
  // Larger q -> stronger filtering -> larger weight.
  // Smaller q -> weaker filtering -> smaller weight.
  double q_decay = pow((double)q_factor / TF_Q_DECAY_THRESHOLD, 2);
  q_decay = CLIP(q_decay, 1e-5, 1);
  if (q_factor >= TF_QINDEX_CUTOFF) {
    // Max q_factor is 255, therefore the upper bound of q_decay is 8.
    // We do not need a clip here.
    q_decay = 0.5 * pow((double)q_factor / 64, 2);
  }
  // Smaller strength -> smaller filtering weight.
  double s_decay = pow((double)filter_strength / TF_STRENGTH_THRESHOLD, 2);
  s_decay = CLIP(s_decay, 1e-5, 1);
  double d_factor[NUM_16X16] = { 0 };
  uint32_t *frame_sse =
      (uint32_t *)aom_memalign(32, sizeof(frame_sse[0]) * SSE_STRIDE * BH);
  uint32_t *luma_sse_sum =
      (uint32_t *)aom_memalign(32, sizeof(luma_sse_sum[0]) * BW * BH);
  uint16_t *pred1 = CONVERT_TO_SHORTPTR(pred);

  double distance_threshold = min_frame_size * TF_SEARCH_DISTANCE_THRESHOLD;
  distance_threshold = AOMMAX(distance_threshold, 1);
  for (int subblock_idx = 0; subblock_idx < NUM_16X16; subblock_idx++) {
    // Larger motion vector -> smaller filtering weight.
    const MV mv = subblock_mvs[subblock_idx];
    const double distance = sqrt(pow(mv.row, 2) + pow(mv.col, 2));
    d_factor[subblock_idx] = distance / distance_threshold;
    d_factor[subblock_idx] = AOMMAX(d_factor[subblock_idx], 1);
  }

  // Handle planes in sequence.
  int plane_offset = 0;
  for (int plane = 0; plane < num_planes; ++plane) {
    const uint32_t plane_h = mb_height >> mbd->plane[plane].subsampling_y;
    const uint32_t plane_w = mb_width >> mbd->plane[plane].subsampling_x;
    const uint32_t frame_stride = frame_to_filter->strides[plane == 0 ? 0 : 1];
    const int frame_offset = mb_row * plane_h * frame_stride + mb_col * plane_w;

    const uint16_t *ref =
        CONVERT_TO_SHORTPTR(frame_to_filter->buffers[plane]) + frame_offset;
    const int ss_x_shift =
        mbd->plane[plane].subsampling_x - mbd->plane[AOM_PLANE_Y].subsampling_x;
    const int ss_y_shift =
        mbd->plane[plane].subsampling_y - mbd->plane[AOM_PLANE_Y].subsampling_y;
    const int num_ref_pixels = TF_WINDOW_LENGTH * TF_WINDOW_LENGTH +
                               ((plane) ? (1 << (ss_x_shift + ss_y_shift)) : 0);
    const double inv_num_ref_pixels = 1.0 / num_ref_pixels;
    // Larger noise -> larger filtering weight.
    const double n_decay = 0.5 + log(2 * noise_levels[plane] + 5.0);
    // Decay factors for non-local mean approach.
    const double decay_factor = 1 / (n_decay * q_decay * s_decay);

    // Filter U-plane and V-plane using Y-plane. This is because motion
    // search is only done on Y-plane, so the information from Y-plane
    // will be more accurate. The luma sse sum is reused in both chroma
    // planes.
    if (plane == AOM_PLANE_U) {
      if (ss_x_shift == 1 && ss_y_shift == 1) {
        assert(plane_w % 8 == 0);
        for (unsigned int i = 0; i < plane_h; i++) {
          const uint32_t *src_0 = &frame_sse[2 * i * SSE_STRIDE];
          const uint32_t *src_1 = &frame_sse[(2 * i + 1) * SSE_STRIDE];
          for (unsigned int j = 0; j < plane_w; j += 8) {
            const __m256i reg0_lo =
                _mm256_load_si256((const __m256i *)(src_0 + 2 * j));
            const __m256i reg1_lo =
                _mm256_load_si256((const __m256i *)(src_1 + 2 * j));
            const __m256i reg0_hi =
                _mm256_load_si256((const __m256i *)(src_0 + 2 * j + 8));
            const __m256i reg1_hi =
                _mm256_load_si256((const __m256i *)(src_1 + 2 * j + 8));

            const __m256i reg_0 = _mm256_add_epi32(reg0_lo, reg1_lo);
            const __m256i reg_1 = _mm256_add_epi32(reg0_hi, reg1_hi);
            __m256i res = _mm256_hadd_epi32(reg_0, reg_1);
            res = _mm256_permute4x64_epi64(res, 0xD8);
            _mm256_store_si256((__m256i *)&luma_sse_sum[i * BW + j], res);
          }
        }
      } else {
        for (unsigned int i = 0; i < plane_h; i++) {
          for (unsigned int j = 0; j < plane_w; j++) {
            uint32_t sum = 0;
            for (int ii = 0; ii < (1 << ss_y_shift); ++ii) {
              for (int jj = 0; jj < (1 << ss_x_shift); ++jj) {
                const int yy = (i << ss_y_shift) + ii;  // Y-coord on Y-plane.
                const int xx = (j << ss_x_shift) + jj;  // X-coord on Y-plane.
                sum += frame_sse[yy * SSE_STRIDE + xx];
              }
            }
            luma_sse_sum[i * BW + j] = sum;
          }
        }
      }
    }

    const uint32_t *const plane_luma_sse =
        (plane == AOM_PLANE_Y) ? NULL : luma_sse_sum;
    // Pass literal tf_wgt_calc_lvl so each force-inlined copy constant-folds
    // the weight-calculation branch.
    if (tf_wgt_calc_lvl == 0) {
      highbd_apply_temporal_filter(
          ref, frame_stride, pred1 + plane_offset, plane_w, plane_w, plane_h,
          subblock_mses, accum + plane_offset, count + plane_offset, frame_sse,
          plane_luma_sse, mbd->bd, inv_num_ref_pixels, decay_factor, inv_factor,
          weight_factor, d_factor, 0);
    } else {
      highbd_apply_temporal_filter(
          ref, frame_stride, pred1 + plane_offset, plane_w, plane_w, plane_h,
          subblock_mses, accum + plane_offset, count + plane_offset, frame_sse,
          plane_luma_sse, mbd->bd, inv_num_ref_pixels, decay_factor, inv_factor,
          weight_factor, d_factor, 1);
    }
    plane_offset += plane_h * plane_w;
  }
  aom_free(frame_sse);
  aom_free(luma_sse_sum);
}
