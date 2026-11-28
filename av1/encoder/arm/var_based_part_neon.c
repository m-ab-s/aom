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

#include <arm_neon.h>
#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/arm/sum_neon.h"
#include "av1/encoder/encoder.h"

static inline void vbp_fill_variance(uint32_t s2, int32_t s, int c,
                                     VPartVar *v) {
  v->sum_square_error = s2;
  v->sum_error = s;
  v->log2_count = c;
}

static inline void vbp_get_variance(VPartVar *v) {
  const uint32_t square_sum_error =
      (uint32_t)(((int64_t)v->sum_error * v->sum_error) >> v->log2_count);
  const int64_t variance =
      (int64_t)256 * (v->sum_square_error - square_sum_error) >> v->log2_count;
  v->variance = (variance > INT_MAX) ? INT_MAX : (int)variance;
}

#if AOM_ARCH_AARCH64
static inline uint16x8_t sum_4x4_band4_neon(const uint8_t *p,
                                            ptrdiff_t stride) {
  const uint8_t *const p2 = p + 2 * stride;
  const uint8x16_t r0 = vld1q_u8(p);
  const uint8x16_t r1 = vld1q_u8(p + stride);
  const uint8x16_t r2 = vld1q_u8(p2);
  const uint8x16_t r3 = vld1q_u8(p2 + stride);
  const uint16x8_t s01 = vpadalq_u8(vpaddlq_u8(r0), r1);
  const uint16x8_t s23 = vpadalq_u8(vpaddlq_u8(r2), r3);
  return vaddq_u16(s01, s23);
}

#if !defined(__AARCH64EB__)
// Packs two {sum_square_error, sum_error} lanes (low/high 64 bits of
// sse_sum_pair) with {log2_count, variance=0} in c_vec to store two VPartVars.
static inline void store_vpvar_pair_neon(VPartVar *dst0, VPartVar *dst1,
                                         uint32x4_t sse_sum_pair,
                                         uint64x2_t c_vec) {
  static_assert(sizeof(*dst0) == sizeof(uint64x2_t),
                "VPartVar size must match 128-bit NEON vector");
  static_assert(offsetof(VPartVar, sum_square_error) == 0,
                "sum_square_error offset changed");
  static_assert(offsetof(VPartVar, sum_error) == 4, "sum_error offset changed");
  static_assert(offsetof(VPartVar, log2_count) == 8,
                "log2_count offset changed");
  static_assert(offsetof(VPartVar, variance) == 12, "variance offset changed");
  static_assert(sizeof(((VPartVar *)0)->log2_count) == sizeof(uint32_t),
                "log2_count width changed");
  static_assert(sizeof(((VPartVar *)0)->variance) == sizeof(uint32_t),
                "variance width changed");
  const uint64x2_t p64 = vreinterpretq_u64_u32(sse_sum_pair);
  const uint64x2_t v0 = vzip1q_u64(p64, c_vec);
  const uint64x2_t v1 = vzip2q_u64(p64, c_vec);
  memcpy(dst0, &v0, sizeof(*dst0));
  memcpy(dst1, &v1, sizeof(*dst1));
}
#endif  // !defined(__AARCH64EB__)
#else
static inline uint16x4_t sum_4x4_band4_neon(const uint8_t *p,
                                            ptrdiff_t stride) {
  const uint8x16_t r0 = vld1q_u8(p);
  const uint8x16_t r1 = vld1q_u8(p + stride);
  const uint8x16_t r2 = vld1q_u8(p + 2 * stride);
  const uint8x16_t r3 = vld1q_u8(p + 3 * stride);
  const uint16x8_t s01 = vpadalq_u8(vpaddlq_u8(r0), r1);
  const uint16x8_t s23 = vpadalq_u8(vpaddlq_u8(r2), r3);
  const uint16x8_t s = vaddq_u16(s01, s23);
  return vpadd_u16(vget_low_u16(s), vget_high_u16(s));
}
#endif  // AOM_ARCH_AARCH64

static inline void vbp_16x16_band_diffs_neon(const uint8_t *src_buf,
                                             ptrdiff_t stride,
                                             int16x8_t *diff_01,
                                             int16x8_t *diff_23) {
#if AOM_ARCH_AARCH64
  const uint8_t *p = src_buf;
  const uint16x8_t b0 = sum_4x4_band4_neon(p, stride);
  p += 4 * stride;
  const uint16x8_t b1 = sum_4x4_band4_neon(p, stride);
  p += 4 * stride;
  const uint16x8_t b2 = sum_4x4_band4_neon(p, stride);
  p += 4 * stride;
  const uint16x8_t b3 = sum_4x4_band4_neon(p, stride);
  const uint16x8_t sum_01 = vpaddq_u16(b0, b1);
  const uint16x8_t sum_23 = vpaddq_u16(b2, b3);
#else
  const uint16x8_t sum_01 =
      vcombine_u16(sum_4x4_band4_neon(src_buf, stride),
                   sum_4x4_band4_neon(src_buf + 4 * stride, stride));
  const uint16x8_t sum_23 =
      vcombine_u16(sum_4x4_band4_neon(src_buf + 8 * stride, stride),
                   sum_4x4_band4_neon(src_buf + 12 * stride, stride));
#endif
  // Lane order for two 4-row bands packed into one int16x8_t (row-major):
  //   diff_01 = [b00, b01, b02, b03,  b10, b11, b12, b13]
  // where b0* (rows 0-3) is in the low 64 bits and b1* (rows 4-7) is in the
  // high 64 bits (per half: cols 0-7 in lanes 0..1, cols 8-15 in lanes 2..3).
  const int16x8_t v_128 = vdupq_n_s16(128);
  *diff_01 = vsubq_s16(vreinterpretq_s16_u16(vrshrq_n_u16(sum_01, 4)), v_128);
  *diff_23 = vsubq_s16(vreinterpretq_s16_u16(vrshrq_n_u16(sum_23, 4)), v_128);
}

void av1_vbp_fill_variance_16x16_4x4avg_neon(const uint8_t *src_buf,
                                             int src_stride, VP16x16 *vst) {
  int16x8_t diff_01, diff_23;
  vbp_16x16_band_diffs_neon(src_buf, src_stride, &diff_01, &diff_23);

  const int32x4_t sse0 =
      vmull_s16(vget_low_s16(diff_01), vget_low_s16(diff_01));
  const int32x4_t sse2 =
      vmull_s16(vget_low_s16(diff_23), vget_low_s16(diff_23));
#if AOM_ARCH_AARCH64
  const int32x4_t sse1 = vmull_high_s16(diff_01, diff_01);
  const int32x4_t sse3 = vmull_high_s16(diff_23, diff_23);
#else
  const int32x4_t sse1 =
      vmull_s16(vget_high_s16(diff_01), vget_high_s16(diff_01));
  const int32x4_t sse3 =
      vmull_s16(vget_high_s16(diff_23), vget_high_s16(diff_23));
#endif

  const uint32x4_t u_sse0 = vreinterpretq_u32_s32(sse0);
  const uint32x4_t u_sse1 = vreinterpretq_u32_s32(sse1);
  const uint32x4_t u_sse2 = vreinterpretq_u32_s32(sse2);
  const uint32x4_t u_sse3 = vreinterpretq_u32_s32(sse3);

  // Reduce 4x4 leaves directly to 8x8 none and 16x16 horz/vert/none in NEON
  // (4x4 leaves and 8x8 horz/vert are unused by keyframe VBP).
  // sum_8x8 / sse_8x8 lanes correspond to 8x8 quadrants [TL, TR, BL, BR].
  const int16x4_t col_01 =
      vadd_s16(vget_low_s16(diff_01), vget_high_s16(diff_01));
  const int16x4_t col_23 =
      vadd_s16(vget_low_s16(diff_23), vget_high_s16(diff_23));
  const int32x4_t sum_8x8_s32 = vmovl_s16(vpadd_s16(col_01, col_23));
  const uint32x4_t sse_01 = vaddq_u32(u_sse0, u_sse1);
  const uint32x4_t sse_23 = vaddq_u32(u_sse2, u_sse3);
#if AOM_ARCH_AARCH64
  const uint32x4_t sse_8x8 = vpaddq_u32(sse_01, sse_23);
#else
  const uint32x4_t sse_8x8 =
      vcombine_u32(vpadd_u32(vget_low_u32(sse_01), vget_high_u32(sse_01)),
                   vpadd_u32(vget_low_u32(sse_23), vget_high_u32(sse_23)));
#endif

  const uint32x2_t horz_sse =
      vpadd_u32(vget_low_u32(sse_8x8), vget_high_u32(sse_8x8));
  const uint32x2_t vert_sse =
      vadd_u32(vget_low_u32(sse_8x8), vget_high_u32(sse_8x8));

  const int32x2_t horz_sum =
      vpadd_s32(vget_low_s32(sum_8x8_s32), vget_high_s32(sum_8x8_s32));
  const int32x2_t vert_sum =
      vadd_s32(vget_low_s32(sum_8x8_s32), vget_high_s32(sum_8x8_s32));

#if AOM_ARCH_AARCH64 && !defined(__AARCH64EB__)
  // c2/c3 encode {log2_count, variance = 0} via 64-bit broadcasts.
  const uint64x2_t c2 = vdupq_n_u64(2);
  const uint32x4_t p8_01 =
      vzip1q_u32(sse_8x8, vreinterpretq_u32_s32(sum_8x8_s32));
  const uint32x4_t p8_23 =
      vzip2q_u32(sse_8x8, vreinterpretq_u32_s32(sum_8x8_s32));
  store_vpvar_pair_neon(&vst->split[0].part_variances.none,
                        &vst->split[1].part_variances.none, p8_01, c2);
  store_vpvar_pair_neon(&vst->split[2].part_variances.none,
                        &vst->split[3].part_variances.none, p8_23, c2);

  const uint32x4_t hv_sse = vcombine_u32(horz_sse, vert_sse);
  const int32x4_t hv_sum = vcombine_s32(horz_sum, vert_sum);
  const uint64x2_t c3 = vdupq_n_u64(3);
  const uint32x4_t ph = vzip1q_u32(hv_sse, vreinterpretq_u32_s32(hv_sum));
  const uint32x4_t pv = vzip2q_u32(hv_sse, vreinterpretq_u32_s32(hv_sum));
  store_vpvar_pair_neon(&vst->part_variances.horz[0],
                        &vst->part_variances.horz[1], ph, c3);
  store_vpvar_pair_neon(&vst->part_variances.vert[0],
                        &vst->part_variances.vert[1], pv, c3);

  const uint32_t none_sse = vaddv_u32(vert_sse);
  const int32_t none_sum = vaddv_s32(vert_sum);
#else
  vbp_fill_variance(vgetq_lane_u32(sse_8x8, 0), vgetq_lane_s32(sum_8x8_s32, 0),
                    2, &vst->split[0].part_variances.none);
  vbp_fill_variance(vgetq_lane_u32(sse_8x8, 1), vgetq_lane_s32(sum_8x8_s32, 1),
                    2, &vst->split[1].part_variances.none);
  vbp_fill_variance(vgetq_lane_u32(sse_8x8, 2), vgetq_lane_s32(sum_8x8_s32, 2),
                    2, &vst->split[2].part_variances.none);
  vbp_fill_variance(vgetq_lane_u32(sse_8x8, 3), vgetq_lane_s32(sum_8x8_s32, 3),
                    2, &vst->split[3].part_variances.none);
  vbp_fill_variance(vget_lane_u32(horz_sse, 0), vget_lane_s32(horz_sum, 0), 3,
                    &vst->part_variances.horz[0]);
  vbp_fill_variance(vget_lane_u32(horz_sse, 1), vget_lane_s32(horz_sum, 1), 3,
                    &vst->part_variances.horz[1]);
  vbp_fill_variance(vget_lane_u32(vert_sse, 0), vget_lane_s32(vert_sum, 0), 3,
                    &vst->part_variances.vert[0]);
  vbp_fill_variance(vget_lane_u32(vert_sse, 1), vget_lane_s32(vert_sum, 1), 3,
                    &vst->part_variances.vert[1]);

  const uint32_t none_sse = vget_lane_u32(vpadd_u32(vert_sse, vert_sse), 0);
  const int32_t none_sum = vget_lane_s32(vpadd_s32(vert_sum, vert_sum), 0);
#endif
  vbp_fill_variance(none_sse, none_sum, 4, &vst->part_variances.none);
  vbp_get_variance(&vst->part_variances.none);
}

int av1_vbp_fill_variance_16x16_none_4x4avg_neon(const uint8_t *src_buf,
                                                 int src_stride, VP16x16 *vst) {
  int16x8_t diff_01, diff_23;
  vbp_16x16_band_diffs_neon(src_buf, src_stride, &diff_01, &diff_23);

  const int32x4_t sq0 = vmull_s16(vget_low_s16(diff_01), vget_low_s16(diff_01));
  const int32x4_t sq2 = vmull_s16(vget_low_s16(diff_23), vget_low_s16(diff_23));
#if AOM_ARCH_AARCH64
  const int32x4_t sq01 = vmlal_high_s16(sq0, diff_01, diff_01);
  const int32x4_t sq23 = vmlal_high_s16(sq2, diff_23, diff_23);
#else
  const int32x4_t sq01 =
      vmlal_s16(sq0, vget_high_s16(diff_01), vget_high_s16(diff_01));
  const int32x4_t sq23 =
      vmlal_s16(sq2, vget_high_s16(diff_23), vget_high_s16(diff_23));
#endif
  const uint32_t none_sse =
      (uint32_t)horizontal_add_s32x4(vaddq_s32(sq01, sq23));
  const int32_t none_sum = horizontal_add_s16x8(vaddq_s16(diff_01, diff_23));
  vbp_fill_variance(none_sse, none_sum, 4, &vst->part_variances.none);
  vbp_get_variance(&vst->part_variances.none);
  return vst->part_variances.none.variance;
}
