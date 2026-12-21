/*
 * Copyright (c) 2018, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include "av1/common/arm/av1_inv_txfm_neon.h"

#include <arm_neon.h>
#include <assert.h>
#include <stdbool.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/transpose_neon.h"
#include "av1/common/av1_inv_txfm1d_cfg.h"
#include "av1/common/av1_inv_txfm2d.h"
#include "av1/common/av1_txfm.h"
#include "av1/common/enums.h"
#include "av1/common/idct.h"

// 1D itx types
typedef enum ATTRIBUTE_PACKED {
  IDCT_1D,
  IADST_1D,
  IFLIPADST_1D = IADST_1D,
  IIDENTITY_1D,
  ITX_TYPES_1D,
} ITX_TYPE_1D;

static const ITX_TYPE_1D vitx_1d_tab[TX_TYPES] = {
  IDCT_1D,      IADST_1D,     IDCT_1D,      IADST_1D,
  IFLIPADST_1D, IDCT_1D,      IFLIPADST_1D, IADST_1D,
  IFLIPADST_1D, IIDENTITY_1D, IDCT_1D,      IIDENTITY_1D,
  IADST_1D,     IIDENTITY_1D, IFLIPADST_1D, IIDENTITY_1D,
};

static const ITX_TYPE_1D hitx_1d_tab[TX_TYPES] = {
  IDCT_1D,      IDCT_1D,      IADST_1D,     IADST_1D,
  IDCT_1D,      IFLIPADST_1D, IFLIPADST_1D, IFLIPADST_1D,
  IADST_1D,     IIDENTITY_1D, IIDENTITY_1D, IDCT_1D,
  IIDENTITY_1D, IADST_1D,     IIDENTITY_1D, IFLIPADST_1D,
};

static inline void lowbd_add_flip_buffer_8xn_neon(int16x8_t *in,
                                                  uint8_t *output, int stride,
                                                  int flipud,
                                                  const int height) {
  int j = flipud ? (height - 1) : 0;
  const int step = flipud ? -1 : 1;
  int16x8_t temp_output;
  for (int i = 0; i < height; ++i, j += step) {
    temp_output = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(output)));
    temp_output = vaddq_s16(temp_output, in[j]);
    vst1_u8(output, vqmovun_s16(temp_output));
    output += stride;
  }
}

static inline uint8x16_t lowbd_get_recon_16x16_neon(const uint8x16_t pred,
                                                    int16x8_t res0,
                                                    int16x8_t res1) {
  int16x8_t temp_output[2];
  uint8x16_t temp_output_8q;
  temp_output[0] = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(pred)));
  temp_output[0] = vaddq_s16(temp_output[0], res0);
  temp_output[1] = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(pred)));
  temp_output[1] = vaddq_s16(temp_output[1], res1);
  temp_output_8q =
      vcombine_u8(vqmovun_s16(temp_output[0]), vqmovun_s16(temp_output[1]));
  return temp_output_8q;
}

static inline void lowbd_add_flip_buffer_16xn_neon(int16x8_t *in,
                                                   uint8_t *output, int stride,
                                                   int flipud, int height) {
  uint8x16_t temp_output_8q;
  int j = flipud ? (height - 1) : 0;
  const int step = flipud ? -1 : 1;
  for (int i = 0; i < height; ++i, j += step) {
    temp_output_8q = vld1q_u8(output + i * stride);
    temp_output_8q =
        lowbd_get_recon_16x16_neon(temp_output_8q, in[j], in[j + height]);
    vst1q_u8((output + i * stride), temp_output_8q);
  }
}

static inline void btf_16_lane_0_1_neon(const int16x8_t in0,
                                        const int16x8_t in1, const int16x4_t c,
                                        int16x8_t *t0, int16x8_t *t1) {
  int32x4_t s0[2], s1[2];
  int16x4_t v0[2], v1[2];

  s0[0] = vmull_lane_s16(vget_low_s16(in0), c, 0);
  s0[1] = vmull_lane_s16(vget_high_s16(in0), c, 0);
  s1[0] = vmull_lane_s16(vget_low_s16(in0), c, 1);
  s1[1] = vmull_lane_s16(vget_high_s16(in0), c, 1);

  s0[0] = vmlal_lane_s16(s0[0], vget_low_s16(in1), c, 1);
  s0[1] = vmlal_lane_s16(s0[1], vget_high_s16(in1), c, 1);
  s1[0] = vmlsl_lane_s16(s1[0], vget_low_s16(in1), c, 0);
  s1[1] = vmlsl_lane_s16(s1[1], vget_high_s16(in1), c, 0);

  v0[0] = vrshrn_n_s32(s0[0], INV_COS_BIT);
  v0[1] = vrshrn_n_s32(s0[1], INV_COS_BIT);
  v1[0] = vrshrn_n_s32(s1[0], INV_COS_BIT);
  v1[1] = vrshrn_n_s32(s1[1], INV_COS_BIT);

  *t0 = vcombine_s16(v0[0], v0[1]);
  *t1 = vcombine_s16(v1[0], v1[1]);
}

static inline void btf_16_lane_1_0_neon(const int16x8_t in0,
                                        const int16x8_t in1, const int16x4_t c,
                                        int16x8_t *t0, int16x8_t *t1) {
  int32x4_t s0[2], s1[2];
  int16x4_t v0[2], v1[2];

  s0[0] = vmull_lane_s16(vget_low_s16(in0), c, 1);
  s0[1] = vmull_lane_s16(vget_high_s16(in0), c, 1);
  s1[0] = vmull_lane_s16(vget_low_s16(in0), c, 0);
  s1[1] = vmull_lane_s16(vget_high_s16(in0), c, 0);

  s0[0] = vmlal_lane_s16(s0[0], vget_low_s16(in1), c, 0);
  s0[1] = vmlal_lane_s16(s0[1], vget_high_s16(in1), c, 0);
  s1[0] = vmlsl_lane_s16(s1[0], vget_low_s16(in1), c, 1);
  s1[1] = vmlsl_lane_s16(s1[1], vget_high_s16(in1), c, 1);

  v0[0] = vrshrn_n_s32(s0[0], INV_COS_BIT);
  v0[1] = vrshrn_n_s32(s0[1], INV_COS_BIT);
  v1[0] = vrshrn_n_s32(s1[0], INV_COS_BIT);
  v1[1] = vrshrn_n_s32(s1[1], INV_COS_BIT);

  *t0 = vcombine_s16(v0[0], v0[1]);
  *t1 = vcombine_s16(v1[0], v1[1]);
}

static inline void btf_16_lane_2_3_neon(const int16x8_t in0,
                                        const int16x8_t in1, const int16x4_t c,
                                        int16x8_t *t0, int16x8_t *t1) {
  int32x4_t s0[2], s1[2];
  int16x4_t v0[2], v1[2];

  s0[0] = vmull_lane_s16(vget_low_s16(in0), c, 2);
  s0[1] = vmull_lane_s16(vget_high_s16(in0), c, 2);
  s1[0] = vmull_lane_s16(vget_low_s16(in0), c, 3);
  s1[1] = vmull_lane_s16(vget_high_s16(in0), c, 3);

  s0[0] = vmlal_lane_s16(s0[0], vget_low_s16(in1), c, 3);
  s0[1] = vmlal_lane_s16(s0[1], vget_high_s16(in1), c, 3);
  s1[0] = vmlsl_lane_s16(s1[0], vget_low_s16(in1), c, 2);
  s1[1] = vmlsl_lane_s16(s1[1], vget_high_s16(in1), c, 2);

  v0[0] = vrshrn_n_s32(s0[0], INV_COS_BIT);
  v0[1] = vrshrn_n_s32(s0[1], INV_COS_BIT);
  v1[0] = vrshrn_n_s32(s1[0], INV_COS_BIT);
  v1[1] = vrshrn_n_s32(s1[1], INV_COS_BIT);

  *t0 = vcombine_s16(v0[0], v0[1]);
  *t1 = vcombine_s16(v1[0], v1[1]);
}

static inline void btf_16_neon(const int16x8_t in0, int16_t coef1,
                               int16_t coef2, int16x8_t *t0, int16x8_t *t1) {
  int32x4_t s0_l, s0_h, s1_l, s1_h;
  int16x4_t v0[2], v1[2];

  s0_l = vmull_n_s16(vget_low_s16(in0), coef1);
  s0_h = vmull_n_s16(vget_high_s16(in0), coef1);
  s1_l = vmull_n_s16(vget_low_s16(in0), coef2);
  s1_h = vmull_n_s16(vget_high_s16(in0), coef2);

  v0[0] = vrshrn_n_s32(s0_l, INV_COS_BIT);
  v0[1] = vrshrn_n_s32(s0_h, INV_COS_BIT);
  v1[0] = vrshrn_n_s32(s1_l, INV_COS_BIT);
  v1[1] = vrshrn_n_s32(s1_h, INV_COS_BIT);

  *t0 = vcombine_s16(v0[0], v0[1]);
  *t1 = vcombine_s16(v1[0], v1[1]);
}

static inline void btf_16_lane_3_2_neon(const int16x8_t in0,
                                        const int16x8_t in1, const int16x4_t c,
                                        int16x8_t *t0, int16x8_t *t1) {
  int32x4_t s0[2], s1[2];
  int16x4_t v0[2], v1[2];

  s0[0] = vmull_lane_s16(vget_low_s16(in0), c, 3);
  s0[1] = vmull_lane_s16(vget_high_s16(in0), c, 3);
  s1[0] = vmull_lane_s16(vget_low_s16(in0), c, 2);
  s1[1] = vmull_lane_s16(vget_high_s16(in0), c, 2);

  s0[0] = vmlal_lane_s16(s0[0], vget_low_s16(in1), c, 2);
  s0[1] = vmlal_lane_s16(s0[1], vget_high_s16(in1), c, 2);
  s1[0] = vmlsl_lane_s16(s1[0], vget_low_s16(in1), c, 3);
  s1[1] = vmlsl_lane_s16(s1[1], vget_high_s16(in1), c, 3);

  v0[0] = vrshrn_n_s32(s0[0], INV_COS_BIT);
  v0[1] = vrshrn_n_s32(s0[1], INV_COS_BIT);
  v1[0] = vrshrn_n_s32(s1[0], INV_COS_BIT);
  v1[1] = vrshrn_n_s32(s1[1], INV_COS_BIT);

  *t0 = vcombine_s16(v0[0], v0[1]);
  *t1 = vcombine_s16(v1[0], v1[1]);
}

static inline void btf_16_half_pair_neon(int16x8_t x0, int16x8_t x1,
                                         int16x4_t c, int16x8_t *out0,
                                         int16x8_t *out1) {
  int32x4_t t0[2], t1[2];
  int16x4_t v0[2], v1[2];

  // Don't add/sub before multiply, which will overflow in iadst8.
  const int32x4_t x0_lo = vmull_lane_s16(vget_low_s16(x0), c, 0);
  const int32x4_t x0_hi = vmull_lane_s16(vget_high_s16(x0), c, 0);
  const int32x4_t x1_lo = vmull_lane_s16(vget_low_s16(x1), c, 0);
  const int32x4_t x1_hi = vmull_lane_s16(vget_high_s16(x1), c, 0);

  t0[0] = vaddq_s32(x0_lo, x1_lo);
  t0[1] = vaddq_s32(x0_hi, x1_hi);
  t1[0] = vsubq_s32(x0_lo, x1_lo);
  t1[1] = vsubq_s32(x0_hi, x1_hi);

  v0[0] = vrshrn_n_s32(t0[0], INV_COS_BIT);
  v0[1] = vrshrn_n_s32(t0[1], INV_COS_BIT);
  v1[0] = vrshrn_n_s32(t1[0], INV_COS_BIT);
  v1[1] = vrshrn_n_s32(t1[1], INV_COS_BIT);

  *out0 = vcombine_s16(v0[0], v0[1]);
  *out1 = vcombine_s16(v1[0], v1[1]);
}

static inline void btf_16_half_neon(int16x8_t *x, int16x4_t c) {
  btf_16_half_pair_neon(x[0], x[1], c, &x[0], &x[1]);
}

static inline int16x4_t set_s16x4_neon(const int16_t c0, const int16_t c1,
                                       const int16_t c2, const int16_t c3) {
  int16x4_t val = vdup_n_s16(c0);
  val = vset_lane_s16(c1, val, 1);
  val = vset_lane_s16(c2, val, 2);
  val = vset_lane_s16(c3, val, 3);
  return val;
}

static AOM_FORCE_INLINE void iadst8_neon_impl(int16x8_t *const in,
                                              int16x8_t *out, int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);

  const int16x4_t c0 = set_s16x4_neon((int16_t)cospi[4], (int16_t)cospi[60],
                                      (int16_t)cospi[20], (int16_t)cospi[44]);
  const int16x4_t c1 = set_s16x4_neon((int16_t)cospi[36], (int16_t)cospi[28],
                                      (int16_t)cospi[52], (int16_t)cospi[12]);
  const int16x4_t c2 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                      (int16_t)cospi[16], (int16_t)cospi[48]);

  int16x8_t x[8];
  int16x8_t s0, s1, s2, s3, s4, s5, s6, s7;

  // Stage 1
  x[0] = in[7];
  x[1] = in[0];
  x[2] = in[5];
  x[3] = in[2];
  x[4] = in[3];
  x[5] = in[4];
  x[6] = in[1];
  x[7] = in[6];

  // Stage 2
  btf_16_lane_0_1_neon(x[0], x[1], c0, &s0, &s1);
  btf_16_lane_2_3_neon(x[2], x[3], c0, &s2, &s3);
  btf_16_lane_0_1_neon(x[4], x[5], c1, &s4, &s5);
  btf_16_lane_2_3_neon(x[6], x[7], c1, &s6, &s7);

  // Stage 3
  x[0] = vqaddq_s16(s0, s4);
  x[1] = vqaddq_s16(s1, s5);
  x[2] = vqaddq_s16(s2, s6);
  x[3] = vqaddq_s16(s3, s7);
  x[4] = vqsubq_s16(s0, s4);
  x[5] = vqsubq_s16(s1, s5);
  x[6] = vqsubq_s16(s2, s6);
  x[7] = vqsubq_s16(s3, s7);

  // Stage 4
  s0 = x[0];
  s1 = x[1];
  s2 = x[2];
  s3 = x[3];
  btf_16_lane_2_3_neon(x[4], x[5], c2, &s4, &s5);
  btf_16_lane_3_2_neon(x[7], x[6], c2, &s7, &s6);

  // Stage 5
  x[0] = vqaddq_s16(s0, s2);
  x[1] = vqaddq_s16(s1, s3);
  x[2] = vqsubq_s16(s0, s2);
  x[3] = vqsubq_s16(s1, s3);
  x[4] = vqaddq_s16(s4, s6);
  x[5] = vqaddq_s16(s5, s7);
  x[6] = vqsubq_s16(s4, s6);
  x[7] = vqsubq_s16(s5, s7);

  // stage 6
  btf_16_half_neon(x + 2, c2);
  btf_16_half_neon(x + 6, c2);

  // Stage 7
  out[0] = x[0];
  out[1] = vqnegq_s16(x[4]);
  out[2] = x[6];
  out[3] = vqnegq_s16(x[2]);
  out[4] = x[3];
  out[5] = vqnegq_s16(x[7]);
  out[6] = x[5];
  out[7] = vqnegq_s16(x[1]);
}

static inline void iadst8_neon(int16x8_t *const in, int16x8_t *out,
                               int8_t cos_bit) {
  iadst8_neon_impl(in, out, cos_bit);
}

static AOM_FORCE_INLINE void iadst8_low1_neon_impl(int16x8_t *const in,
                                                   int16x8_t *out,
                                                   int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  const int16x4_t c2 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                      (int16_t)cospi[16], (int16_t)cospi[48]);

  int16x8_t x[8];
  int16x8_t s0, s1, s4, s5;

  // Stage 1
  x[1] = in[0];

  // Stage 2

  btf_16_neon(x[1], cospi[60], -cospi[4], &s0, &s1);

  // Stage 3
  x[0] = s0;
  x[1] = s1;
  x[4] = s0;
  x[5] = s1;

  // Stage 4
  s0 = x[0];
  s1 = x[1];
  btf_16_lane_2_3_neon(x[4], x[5], c2, &s4, &s5);

  // Stage 5
  x[0] = s0;
  x[1] = s1;
  x[2] = s0;
  x[3] = s1;
  x[4] = s4;
  x[5] = s5;
  x[6] = s4;
  x[7] = s5;

  // stage 6
  btf_16_half_neon(x + 2, c2);
  btf_16_half_neon(x + 6, c2);

  // Stage 7
  out[0] = x[0];
  out[1] = vqnegq_s16(x[4]);
  out[2] = x[6];
  out[3] = vqnegq_s16(x[2]);
  out[4] = x[3];
  out[5] = vqnegq_s16(x[7]);
  out[6] = x[5];
  out[7] = vqnegq_s16(x[1]);
}

static inline void iadst8_low1_neon(int16x8_t *const in, int16x8_t *out,
                                    int8_t cos_bit) {
  iadst8_low1_neon_impl(in, out, cos_bit);
}

static AOM_FORCE_INLINE void idct8_neon_impl(int16x8_t *in, int16x8_t *out,
                                             int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t step1[8], step2[8];
  const int16x4_t c0 = set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                                      (int16_t)cospi[40], (int16_t)cospi[24]);
  const int16x4_t c1 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                      (int16_t)cospi[16], (int16_t)cospi[48]);

  // stage 2
  btf_16_lane_0_1_neon(in[1], in[7], c0, &step1[7], &step1[4]);
  btf_16_lane_2_3_neon(in[5], in[3], c0, &step1[6], &step1[5]);

  // stage 3
  btf_16_lane_0_1_neon(in[0], in[4], c1, &step2[0], &step2[1]);
  btf_16_lane_2_3_neon(in[2], in[6], c1, &step2[3], &step2[2]);
  step2[4] = vqaddq_s16(step1[4], step1[5]);
  step2[5] = vqsubq_s16(step1[4], step1[5]);
  step2[6] = vqsubq_s16(step1[7], step1[6]);
  step2[7] = vqaddq_s16(step1[7], step1[6]);

  // stage 4
  step1[0] = vqaddq_s16(step2[0], step2[3]);
  step1[1] = vqaddq_s16(step2[1], step2[2]);
  step1[2] = vqsubq_s16(step2[1], step2[2]);
  step1[3] = vqsubq_s16(step2[0], step2[3]);
  btf_16_lane_0_1_neon(step2[6], step2[5], c1, &step1[6], &step1[5]);

  // stage 5
  out[0] = vqaddq_s16(step1[0], step2[7]);
  out[1] = vqaddq_s16(step1[1], step1[6]);
  out[2] = vqaddq_s16(step1[2], step1[5]);
  out[3] = vqaddq_s16(step1[3], step2[4]);
  out[4] = vqsubq_s16(step1[3], step2[4]);
  out[5] = vqsubq_s16(step1[2], step1[5]);
  out[6] = vqsubq_s16(step1[1], step1[6]);
  out[7] = vqsubq_s16(step1[0], step2[7]);
}

static inline void idct8_neon(int16x8_t *in, int16x8_t *out, int8_t cos_bit) {
  idct8_neon_impl(in, out, cos_bit);
}

static AOM_FORCE_INLINE void idct8_low1_neon_impl(int16x8_t *in, int16x8_t *out,
                                                  int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t step1;
  int32x4_t t32[2];

  // stage 1
  // stage 2
  // stage 3
  t32[0] = vmull_n_s16(vget_low_s16(in[0]), (int16_t)cospi[32]);
  t32[1] = vmull_n_s16(vget_high_s16(in[0]), (int16_t)cospi[32]);

  step1 = vcombine_s16(vrshrn_n_s32(t32[0], INV_COS_BIT),
                       vrshrn_n_s32(t32[1], INV_COS_BIT));

  // stage 4
  // stage 5
  out[0] = step1;
  out[1] = step1;
  out[2] = step1;
  out[3] = step1;
  out[4] = step1;
  out[5] = step1;
  out[6] = step1;
  out[7] = step1;
}

static inline void idct8_low1_neon(int16x8_t *in, int16x8_t *out,
                                   int8_t cos_bit) {
  idct8_low1_neon_impl(in, out, cos_bit);
}

static inline void round_shift_array_16_neon(int16x8_t *arr, int size,
                                             int bit) {
  assert(!(size % 4));
  if (!bit) return;
  const int16x8_t dup_bits_n_16x8 = vdupq_n_s16((int16_t)(-bit));
  for (int i = 0; i < size; i++) {
    arr[i] = vrshlq_s16(arr[i], dup_bits_n_16x8);
  }
}

static inline void flip_buf_ud_neon(int16x8_t *input, int size) {
  int16x8_t temp[8];
  for (int i = 0; i < size; ++i) {
    temp[i] = input[size - 1 - i];
  }
  for (int i = 0; i < size; ++i) {
    input[i] = temp[i];
  }
}

static inline void load_buffer_32bit_to_16bit_neon(const int32_t *input,
                                                   int stride,
                                                   int16x8_t *const a,
                                                   int out_size) {
  for (int i = 0; i < out_size; ++i) {
    a[i] = vcombine_s16(vmovn_s32(vld1q_s32(input)),
                        vmovn_s32(vld1q_s32(input + 4)));
    input += stride;
  }
}

static const int16_t sqrt_2_list[TX_SIZES] = { 5793, 2 * 4096, 2 * 5793,
                                               4 * 4096, 4 * 5793 };

static inline void identity_txfm_round_neon(int16x8_t *input, int16x8_t *output,
                                            int txw_idx, int8_t size, int bit) {
  const int32x4_t dup_bits_n_32x4 = vdupq_n_s32((int32_t)(-bit));
  int16x4_t scale = vdup_n_s16(sqrt_2_list[txw_idx]);
  int16x4_t low_i16, high_i16;
  int32x4_t low_i32, high_i32;
  for (int i = 0; i < size; i++) {
    int32x4_t temp_out_low = vmull_s16(vget_low_s16(input[i]), scale);
    int32x4_t temp_out_high = vmull_s16(vget_high_s16(input[i]), scale);
    low_i32 = vrshlq_s32(vrshrq_n_s32(temp_out_low, 12), dup_bits_n_32x4);
    high_i32 = vrshlq_s32(vrshrq_n_s32(temp_out_high, 12), dup_bits_n_32x4);
    low_i16 = vqmovn_s32(low_i32);
    high_i16 = vqmovn_s32(high_i32);
    output[i] = vcombine_s16(low_i16, high_i16);
  }
}

static inline void round_shift_for_rect(int16x8_t *input, int16x8_t *output,
                                        int size) {
  int32x4_t out_low, out_high;
  int16x4_t low, high;

  for (int z = 0; z < size; ++z) {
    out_low = vmull_n_s16(vget_low_s16(input[z]), (int16_t)NewInvSqrt2);
    out_high = vmull_n_s16(vget_high_s16(input[z]), (int16_t)NewInvSqrt2);

    low = vqrshrn_n_s32(out_low, (int32_t)NewSqrt2Bits);
    high = vqrshrn_n_s32(out_high, (int32_t)NewSqrt2Bits);

    output[z] = vcombine_s16(low, high);
  }
}

static inline void idct16_low1_neon(int16x8_t *in, int16x8_t *out,
                                    int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t step1;
  int32x4_t t32[2];

  // stage 4

  t32[0] = vmull_n_s16(vget_low_s16(in[0]), cospi[32]);
  t32[1] = vmull_n_s16(vget_high_s16(in[0]), cospi[32]);
  step1 = vcombine_s16(vrshrn_n_s32(t32[0], INV_COS_BIT),
                       vrshrn_n_s32(t32[1], INV_COS_BIT));

  // stage 6
  // stage 7
  out[0] = step1;
  out[1] = step1;
  out[2] = step1;
  out[3] = step1;
  out[4] = step1;
  out[5] = step1;
  out[6] = step1;
  out[7] = step1;
  out[8] = step1;
  out[9] = step1;
  out[10] = step1;
  out[11] = step1;
  out[12] = step1;
  out[13] = step1;
  out[14] = step1;
  out[15] = step1;
}

// Keep out-of-line so 16-pt butterflies are not duplicated across 1D/2D
// dispatchers and callers, avoiding code bloat and register spills.
static AOM_NOINLINE void idct16_neon(const int16x8_t *in, int16x8_t *out,
                                     int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t o[8];

  // Compute odd half (indices 8..15) through stage 6 first so live vector
  // state stays bounded without spilling.
  {
    int16x8_t t8, t9, t10, t11, t12, t13, t14, t15;
    {
      const int16x4_t c0 =
          set_s16x4_neon((int16_t)cospi[4], (int16_t)cospi[60],
                         (int16_t)cospi[36], (int16_t)cospi[28]);
      const int16x4_t c1 =
          set_s16x4_neon((int16_t)cospi[20], (int16_t)cospi[44],
                         (int16_t)cospi[52], (int16_t)cospi[12]);
      btf_16_lane_0_1_neon(in[1], in[15], c0, &t15, &t8);
      btf_16_lane_2_3_neon(in[9], in[7], c0, &t14, &t9);
      btf_16_lane_0_1_neon(in[5], in[11], c1, &t13, &t10);
      btf_16_lane_2_3_neon(in[13], in[3], c1, &t12, &t11);
    }

    int16x8_t s8 = vqaddq_s16(t8, t9);
    int16x8_t s9 = vqsubq_s16(t8, t9);
    int16x8_t s10 = vqsubq_s16(t11, t10);
    int16x8_t s11 = vqaddq_s16(t11, t10);
    int16x8_t s12 = vqaddq_s16(t12, t13);
    int16x8_t s13 = vqsubq_s16(t12, t13);
    int16x8_t s14 = vqsubq_s16(t15, t14);
    int16x8_t s15 = vqaddq_s16(t15, t14);

    const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    const int16x4_t c4 = vneg_s16(c3);
    btf_16_lane_2_3_neon(s14, s9, c3, &t14, &t9);
    btf_16_lane_3_2_neon(s10, s13, c4, &t10, &t13);

    s9 = vqaddq_s16(t9, t10);
    s10 = vqsubq_s16(t9, t10);
    t8 = vqaddq_s16(s8, s11);
    t11 = vqsubq_s16(s8, s11);
    t12 = vqsubq_s16(s15, s12);
    t15 = vqaddq_s16(s15, s12);
    s14 = vqaddq_s16(t14, t13);
    s13 = vqsubq_s16(t14, t13);

    o[0] = t8;
    o[1] = s9;
    btf_16_lane_0_1_neon(s13, s10, c3, &o[5], &o[2]);
    btf_16_lane_0_1_neon(t12, t11, c3, &o[4], &o[3]);
    o[6] = s14;
    o[7] = t15;
  }

  // Compute even half (indices 0..7) through stage 6, then combine into out.
  {
    const int16x8_t e0_in = in[0];
    const int16x8_t e1_in = in[8];
    const int16x8_t e2_in = in[4];
    const int16x8_t e3_in = in[12];
    int16x8_t s4, s5, s6, s7;
    {
      const int16x4_t c2 =
          set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                         (int16_t)cospi[40], (int16_t)cospi[24]);
      btf_16_lane_0_1_neon(in[2], in[14], c2, &s7, &s4);
      btf_16_lane_2_3_neon(in[10], in[6], c2, &s6, &s5);
    }

    const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    int16x8_t t0, t1, t2, t3;
    btf_16_lane_0_1_neon(e0_in, e1_in, c3, &t0, &t1);
    btf_16_lane_2_3_neon(e2_in, e3_in, c3, &t3, &t2);
    const int16x8_t t4 = vqaddq_s16(s4, s5);
    const int16x8_t t5 = vqsubq_s16(s4, s5);
    const int16x8_t t6 = vqsubq_s16(s7, s6);
    const int16x8_t t7 = vqaddq_s16(s7, s6);

    btf_16_lane_0_1_neon(t6, t5, c3, &s6, &s5);
    const int16x8_t s0 = vqaddq_s16(t0, t3);
    const int16x8_t s1 = vqaddq_s16(t1, t2);
    const int16x8_t s2 = vqsubq_s16(t1, t2);
    const int16x8_t s3 = vqsubq_s16(t0, t3);

    const int16x8_t e0 = vqaddq_s16(s0, t7);
    const int16x8_t e1 = vqaddq_s16(s1, s6);
    const int16x8_t e2 = vqaddq_s16(s2, s5);
    const int16x8_t e3 = vqaddq_s16(s3, t4);
    const int16x8_t e4 = vqsubq_s16(s3, t4);
    const int16x8_t e5 = vqsubq_s16(s2, s5);
    const int16x8_t e6 = vqsubq_s16(s1, s6);
    const int16x8_t e7 = vqsubq_s16(s0, t7);

    out[0] = vqaddq_s16(e0, o[7]);
    out[1] = vqaddq_s16(e1, o[6]);
    out[2] = vqaddq_s16(e2, o[5]);
    out[3] = vqaddq_s16(e3, o[4]);
    out[4] = vqaddq_s16(e4, o[3]);
    out[5] = vqaddq_s16(e5, o[2]);
    out[6] = vqaddq_s16(e6, o[1]);
    out[7] = vqaddq_s16(e7, o[0]);
    out[8] = vqsubq_s16(e7, o[0]);
    out[9] = vqsubq_s16(e6, o[1]);
    out[10] = vqsubq_s16(e5, o[2]);
    out[11] = vqsubq_s16(e4, o[3]);
    out[12] = vqsubq_s16(e3, o[4]);
    out[13] = vqsubq_s16(e2, o[5]);
    out[14] = vqsubq_s16(e1, o[6]);
    out[15] = vqsubq_s16(e0, o[7]);
  }
}

// Keep out-of-line so 16-pt butterflies are not duplicated across 1D/2D
// dispatchers and callers, avoiding code bloat and register spills.
static AOM_NOINLINE void idct16_low8_neon(const int16x8_t *in, int16x8_t *out,
                                          int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t o[8];

  // Odd half (indices 8..15) through stage 6.
  {
    int16x8_t t8, t9, t10, t11, t12, t13, t14, t15;
    btf_16_neon(in[1], (int16_t)cospi[60], (int16_t)cospi[4], &t8, &t15);
    btf_16_neon(in[7], (int16_t)(-cospi[36]), (int16_t)cospi[28], &t9, &t14);
    btf_16_neon(in[5], (int16_t)cospi[44], (int16_t)cospi[20], &t10, &t13);
    btf_16_neon(in[3], (int16_t)(-cospi[52]), (int16_t)cospi[12], &t11, &t12);

    int16x8_t s8 = vqaddq_s16(t8, t9);
    int16x8_t s9 = vqsubq_s16(t8, t9);
    int16x8_t s10 = vqsubq_s16(t11, t10);
    int16x8_t s11 = vqaddq_s16(t11, t10);
    int16x8_t s12 = vqaddq_s16(t12, t13);
    int16x8_t s13 = vqsubq_s16(t12, t13);
    int16x8_t s14 = vqsubq_s16(t15, t14);
    int16x8_t s15 = vqaddq_s16(t15, t14);

    const int16x4_t c0 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    const int16x4_t c1 = vneg_s16(c0);
    btf_16_lane_2_3_neon(s14, s9, c0, &t14, &t9);
    btf_16_lane_3_2_neon(s10, s13, c1, &t10, &t13);

    s9 = vqaddq_s16(t9, t10);
    s10 = vqsubq_s16(t9, t10);
    t8 = vqaddq_s16(s8, s11);
    t11 = vqsubq_s16(s8, s11);
    t12 = vqsubq_s16(s15, s12);
    t15 = vqaddq_s16(s15, s12);
    s14 = vqaddq_s16(t14, t13);
    s13 = vqsubq_s16(t14, t13);

    o[0] = t8;
    o[1] = s9;
    btf_16_lane_0_1_neon(s13, s10, c0, &o[5], &o[2]);
    btf_16_lane_0_1_neon(t12, t11, c0, &o[4], &o[3]);
    o[6] = s14;
    o[7] = t15;
  }

  // Even half (indices 0..7) through stage 6, then combine into out.
  {
    int16x8_t t0, t1, t2, t3, s4, s5, s6, s7;
    btf_16_neon(in[2], (int16_t)cospi[56], (int16_t)cospi[8], &s4, &s7);
    btf_16_neon(in[6], (int16_t)(-cospi[40]), (int16_t)cospi[24], &s5, &s6);
    btf_16_neon(in[0], (int16_t)cospi[32], (int16_t)cospi[32], &t0, &t1);
    btf_16_neon(in[4], (int16_t)cospi[48], (int16_t)cospi[16], &t2, &t3);

    const int16x8_t t4 = vqaddq_s16(s4, s5);
    const int16x8_t t5 = vqsubq_s16(s4, s5);
    const int16x8_t t6 = vqsubq_s16(s7, s6);
    const int16x8_t t7 = vqaddq_s16(s7, s6);

    const int16x4_t c0 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    btf_16_lane_0_1_neon(t6, t5, c0, &s6, &s5);
    const int16x8_t s0 = vqaddq_s16(t0, t3);
    const int16x8_t s1 = vqaddq_s16(t1, t2);
    const int16x8_t s2 = vqsubq_s16(t1, t2);
    const int16x8_t s3 = vqsubq_s16(t0, t3);

    const int16x8_t e0 = vqaddq_s16(s0, t7);
    const int16x8_t e1 = vqaddq_s16(s1, s6);
    const int16x8_t e2 = vqaddq_s16(s2, s5);
    const int16x8_t e3 = vqaddq_s16(s3, t4);
    const int16x8_t e4 = vqsubq_s16(s3, t4);
    const int16x8_t e5 = vqsubq_s16(s2, s5);
    const int16x8_t e6 = vqsubq_s16(s1, s6);
    const int16x8_t e7 = vqsubq_s16(s0, t7);

    out[0] = vqaddq_s16(e0, o[7]);
    out[1] = vqaddq_s16(e1, o[6]);
    out[2] = vqaddq_s16(e2, o[5]);
    out[3] = vqaddq_s16(e3, o[4]);
    out[4] = vqaddq_s16(e4, o[3]);
    out[5] = vqaddq_s16(e5, o[2]);
    out[6] = vqaddq_s16(e6, o[1]);
    out[7] = vqaddq_s16(e7, o[0]);
    out[8] = vqsubq_s16(e7, o[0]);
    out[9] = vqsubq_s16(e6, o[1]);
    out[10] = vqsubq_s16(e5, o[2]);
    out[11] = vqsubq_s16(e4, o[3]);
    out[12] = vqsubq_s16(e3, o[4]);
    out[13] = vqsubq_s16(e2, o[5]);
    out[14] = vqsubq_s16(e1, o[6]);
    out[15] = vqsubq_s16(e0, o[7]);
  }
}

// Shared stages 4..9 for 16-pt IADST (full and low8).
static AOM_FORCE_INLINE void iadst16_stage4_to_9_neon(const int16x8_t x[16],
                                                      int16x8_t *out,
                                                      const int32_t *cospi) {
  const int16x4_t c5 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                      (int16_t)cospi[16], (int16_t)cospi[48]);

  // Finish 0..7 independently (stages 4..9), freeing half the register file.
  {
    const int16x8_t t0 = vqaddq_s16(x[0], x[4]);
    const int16x8_t t1 = vqaddq_s16(x[1], x[5]);
    const int16x8_t t2 = vqaddq_s16(x[2], x[6]);
    const int16x8_t t3 = vqaddq_s16(x[3], x[7]);
    const int16x8_t t4 = vqsubq_s16(x[0], x[4]);
    const int16x8_t t5 = vqsubq_s16(x[1], x[5]);
    const int16x8_t t6 = vqsubq_s16(x[2], x[6]);
    const int16x8_t t7 = vqsubq_s16(x[3], x[7]);

    int16x8_t s4, s5, s6, s7;
    btf_16_lane_2_3_neon(t4, t5, c5, &s4, &s5);
    btf_16_lane_3_2_neon(t7, t6, c5, &s7, &s6);

    out[0] = vqaddq_s16(t0, t2);
    out[15] = vqnegq_s16(vqaddq_s16(t1, t3));
    const int16x8_t y2 = vqsubq_s16(t0, t2);
    const int16x8_t y3 = vqsubq_s16(t1, t3);
    out[3] = vqnegq_s16(vqaddq_s16(s4, s6));
    out[12] = vqaddq_s16(s5, s7);
    const int16x8_t y6 = vqsubq_s16(s4, s6);
    const int16x8_t y7 = vqsubq_s16(s5, s7);

    int16x8_t o4, o7, o8, o11;
    btf_16_half_pair_neon(y2, y3, c5, &o7, &o8);
    btf_16_half_pair_neon(y6, y7, c5, &o4, &o11);
    out[4] = o4;
    out[7] = vqnegq_s16(o7);
    out[8] = o8;
    out[11] = vqnegq_s16(o11);
  }

  // Finish 8..15 independently (stages 4..9).
  {
    int16x8_t s8, s9, s10, s11, s12, s13, s14, s15;
    {
      const int16x4_t c4 =
          set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                         (int16_t)cospi[40], (int16_t)cospi[24]);
      btf_16_lane_0_1_neon(x[8], x[9], c4, &s8, &s9);
      btf_16_lane_2_3_neon(x[10], x[11], c4, &s10, &s11);
      btf_16_lane_1_0_neon(x[13], x[12], c4, &s13, &s12);
      btf_16_lane_3_2_neon(x[15], x[14], c4, &s15, &s14);
    }

    const int16x8_t t8 = vqaddq_s16(s8, s12);
    const int16x8_t t9 = vqaddq_s16(s9, s13);
    const int16x8_t t10 = vqaddq_s16(s10, s14);
    const int16x8_t t11 = vqaddq_s16(s11, s15);
    const int16x8_t t12 = vqsubq_s16(s8, s12);
    const int16x8_t t13 = vqsubq_s16(s9, s13);
    const int16x8_t t14 = vqsubq_s16(s10, s14);
    const int16x8_t t15 = vqsubq_s16(s11, s15);

    btf_16_lane_2_3_neon(t12, t13, c5, &s12, &s13);
    btf_16_lane_3_2_neon(t15, t14, c5, &s15, &s14);

    out[1] = vqnegq_s16(vqaddq_s16(t8, t10));
    out[14] = vqaddq_s16(t9, t11);
    const int16x8_t y2 = vqsubq_s16(t8, t10);
    const int16x8_t y3 = vqsubq_s16(t9, t11);
    out[2] = vqaddq_s16(s12, s14);
    out[13] = vqnegq_s16(vqaddq_s16(s13, s15));
    const int16x8_t y6 = vqsubq_s16(s12, s14);
    const int16x8_t y7 = vqsubq_s16(s13, s15);

    int16x8_t o5, o6, o9, o10;
    btf_16_half_pair_neon(y2, y3, c5, &o6, &o9);
    btf_16_half_pair_neon(y6, y7, c5, &o5, &o10);
    out[5] = vqnegq_s16(o5);
    out[6] = o6;
    out[9] = vqnegq_s16(o9);
    out[10] = o10;
  }
}

// Keep out-of-line so 16-pt ADST butterflies are not duplicated across 1D/2D
// dispatchers and callers, avoiding code bloat and register spills.
static AOM_NOINLINE void iadst16_neon(const int16x8_t *in, int16x8_t *out,
                                      int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t x[16];

  // Scope Stage 2 cospi constants to pairs so c0..c3 are not simultaneously
  // live.
  {
    int16x8_t s0, s1, s8, s9;
    const int16x4_t c0 = set_s16x4_neon((int16_t)cospi[2], (int16_t)cospi[62],
                                        (int16_t)cospi[10], (int16_t)cospi[54]);
    const int16x4_t c2 = set_s16x4_neon((int16_t)cospi[34], (int16_t)cospi[30],
                                        (int16_t)cospi[42], (int16_t)cospi[22]);
    btf_16_lane_0_1_neon(in[15], in[0], c0, &s0, &s1);
    btf_16_lane_0_1_neon(in[7], in[8], c2, &s8, &s9);
    x[0] = vqaddq_s16(s0, s8);
    x[1] = vqaddq_s16(s1, s9);
    x[8] = vqsubq_s16(s0, s8);
    x[9] = vqsubq_s16(s1, s9);

    btf_16_lane_2_3_neon(in[13], in[2], c0, &s0, &s1);
    btf_16_lane_2_3_neon(in[5], in[10], c2, &s8, &s9);
    x[2] = vqaddq_s16(s0, s8);
    x[3] = vqaddq_s16(s1, s9);
    x[10] = vqsubq_s16(s0, s8);
    x[11] = vqsubq_s16(s1, s9);
  }
  {
    int16x8_t s4, s5, s12, s13;
    const int16x4_t c1 = set_s16x4_neon((int16_t)cospi[18], (int16_t)cospi[46],
                                        (int16_t)cospi[26], (int16_t)cospi[38]);
    const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[50], (int16_t)cospi[14],
                                        (int16_t)cospi[58], (int16_t)cospi[6]);
    btf_16_lane_0_1_neon(in[11], in[4], c1, &s4, &s5);
    btf_16_lane_0_1_neon(in[3], in[12], c3, &s12, &s13);
    x[4] = vqaddq_s16(s4, s12);
    x[5] = vqaddq_s16(s5, s13);
    x[12] = vqsubq_s16(s4, s12);
    x[13] = vqsubq_s16(s5, s13);

    btf_16_lane_2_3_neon(in[9], in[6], c1, &s4, &s5);
    btf_16_lane_2_3_neon(in[1], in[14], c3, &s12, &s13);
    x[6] = vqaddq_s16(s4, s12);
    x[7] = vqaddq_s16(s5, s13);
    x[14] = vqsubq_s16(s4, s12);
    x[15] = vqsubq_s16(s5, s13);
  }

  iadst16_stage4_to_9_neon(x, out, cospi);
}

static inline void iadst16_low1_neon(int16x8_t *const in, int16x8_t *out,
                                     int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  const int16x4_t c0 = set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                                      (int16_t)cospi[40], (int16_t)cospi[24]);
  const int16x4_t c1 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                      (int16_t)cospi[16], (int16_t)cospi[48]);

  int16x8_t x[16];
  int16x8_t t[10];
  int16x8_t s0, s1, s4, s5;
  int16x8_t s8, s9, s12, s13;

  // Stage 1
  x[1] = in[0];

  // Stage 2
  btf_16_neon(x[1], cospi[62], -cospi[2], &s0, &s1);

  // Stage 3
  x[0] = s0;
  x[1] = s1;
  x[8] = s0;
  x[9] = s1;

  // Stage 4
  t[0] = x[0];
  t[1] = x[1];
  btf_16_lane_0_1_neon(x[8], x[9], c0, &s8, &s9);

  // Stage 5
  x[0] = t[0];
  x[1] = t[1];
  x[4] = t[0];
  x[5] = t[1];
  x[8] = s8;
  x[9] = s9;
  x[12] = s8;
  x[13] = s9;

  // stage 6
  t[0] = x[0];
  t[1] = x[1];
  btf_16_lane_2_3_neon(x[4], x[5], c1, &s4, &s5);
  t[8] = x[8];
  t[9] = x[9];
  btf_16_lane_2_3_neon(x[12], x[13], c1, &s12, &s13);

  // Stage 7
  x[0] = t[0];
  x[1] = t[1];
  x[2] = t[0];
  x[3] = t[1];
  x[4] = s4;
  x[5] = s5;
  x[6] = s4;
  x[7] = s5;
  x[8] = t[8];
  x[9] = t[9];
  x[10] = t[8];
  x[11] = t[9];
  x[12] = s12;
  x[13] = s13;
  x[14] = s12;
  x[15] = s13;

  // Stage 8
  btf_16_half_neon(x + 2, c1);
  btf_16_half_neon(x + 6, c1);
  btf_16_half_neon(x + 10, c1);
  btf_16_half_neon(x + 14, c1);

  // Stage 9
  out[0] = x[0];
  out[1] = vqnegq_s16(x[8]);
  out[2] = x[12];
  out[3] = vqnegq_s16(x[4]);
  out[4] = x[6];
  out[5] = vqnegq_s16(x[14]);
  out[6] = x[10];
  out[7] = vqnegq_s16(x[2]);
  out[8] = x[3];
  out[9] = vqnegq_s16(x[11]);
  out[10] = x[15];
  out[11] = vqnegq_s16(x[7]);
  out[12] = x[5];
  out[13] = vqnegq_s16(x[13]);
  out[14] = x[9];
  out[15] = vqnegq_s16(x[1]);
}

// Keep out-of-line so 16-pt ADST butterflies are not duplicated across 1D/2D
// dispatchers and callers, avoiding code bloat and register spills.
static AOM_NOINLINE void iadst16_low8_neon(const int16x8_t *in, int16x8_t *out,
                                           int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t x[16];

  // Stage 1..3
  {
    int16x8_t s0, s1, s8, s9;
    btf_16_neon(in[0], (int16_t)cospi[62], (int16_t)(-cospi[2]), &s0, &s1);
    btf_16_neon(in[7], (int16_t)cospi[34], (int16_t)cospi[30], &s8, &s9);
    x[0] = vqaddq_s16(s0, s8);
    x[1] = vqaddq_s16(s1, s9);
    x[8] = vqsubq_s16(s0, s8);
    x[9] = vqsubq_s16(s1, s9);

    btf_16_neon(in[2], (int16_t)cospi[54], (int16_t)(-cospi[10]), &s0, &s1);
    btf_16_neon(in[5], (int16_t)cospi[42], (int16_t)cospi[22], &s8, &s9);
    x[2] = vqaddq_s16(s0, s8);
    x[3] = vqaddq_s16(s1, s9);
    x[10] = vqsubq_s16(s0, s8);
    x[11] = vqsubq_s16(s1, s9);
  }
  {
    int16x8_t s4, s5, s12, s13;
    btf_16_neon(in[4], (int16_t)cospi[46], (int16_t)(-cospi[18]), &s4, &s5);
    btf_16_neon(in[3], (int16_t)cospi[50], (int16_t)cospi[14], &s12, &s13);
    x[4] = vqaddq_s16(s4, s12);
    x[5] = vqaddq_s16(s5, s13);
    x[12] = vqsubq_s16(s4, s12);
    x[13] = vqsubq_s16(s5, s13);

    btf_16_neon(in[6], (int16_t)cospi[38], (int16_t)(-cospi[26]), &s4, &s5);
    btf_16_neon(in[1], (int16_t)cospi[58], (int16_t)cospi[6], &s12, &s13);
    x[6] = vqaddq_s16(s4, s12);
    x[7] = vqaddq_s16(s5, s13);
    x[14] = vqsubq_s16(s4, s12);
    x[15] = vqsubq_s16(s5, s13);
  }

  iadst16_stage4_to_9_neon(x, out, cospi);
}

static inline void idct32_odd_group1_stage3_to_6_neon(
    int16x8_t t16, int16x8_t t17, int16x8_t t18, int16x8_t t19, int16x8_t t28,
    int16x8_t t29, int16x8_t t30, int16x8_t t31, int16x8_t *out,
    const int32_t *cospi) {
  int16x8_t s16 = vqaddq_s16(t16, t17);
  int16x8_t s17 = vqsubq_s16(t16, t17);
  int16x8_t s18 = vqsubq_s16(t19, t18);
  int16x8_t s19 = vqaddq_s16(t19, t18);
  int16x8_t s28 = vqaddq_s16(t28, t29);
  int16x8_t s29 = vqsubq_s16(t28, t29);
  int16x8_t s30 = vqsubq_s16(t31, t30);
  int16x8_t s31 = vqaddq_s16(t31, t30);

  {
    const int16x4_t c6 = set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                                        (int16_t)cospi[40], (int16_t)cospi[24]);
    const int16x4_t c8 = vneg_s16(c6);
    btf_16_lane_0_1_neon(s30, s17, c6, &t30, &t17);
    btf_16_lane_1_0_neon(s18, s29, c8, &t18, &t29);
  }

  t16 = s16;
  t19 = s19;
  t28 = s28;
  t31 = s31;

  s16 = vqaddq_s16(t16, t19);
  s17 = vqaddq_s16(t17, t18);
  s18 = vqsubq_s16(t17, t18);
  s19 = vqsubq_s16(t16, t19);
  s28 = vqsubq_s16(t31, t28);
  s29 = vqsubq_s16(t30, t29);
  s30 = vqaddq_s16(t30, t29);
  s31 = vqaddq_s16(t31, t28);

  {
    const int16x4_t c7 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    btf_16_lane_2_3_neon(s29, s18, c7, &out[29], &out[18]);
    btf_16_lane_2_3_neon(s28, s19, c7, &out[28], &out[19]);
  }
  out[16] = s16;
  out[17] = s17;
  out[30] = s30;
  out[31] = s31;
}

static inline void idct32_odd_group2_stage3_to_6_neon(
    int16x8_t t20, int16x8_t t21, int16x8_t t22, int16x8_t t23, int16x8_t t24,
    int16x8_t t25, int16x8_t t26, int16x8_t t27, int16x8_t *out,
    const int32_t *cospi) {
  int16x8_t s20 = vqaddq_s16(t20, t21);
  int16x8_t s21 = vqsubq_s16(t20, t21);
  int16x8_t s22 = vqsubq_s16(t23, t22);
  int16x8_t s23 = vqaddq_s16(t23, t22);
  int16x8_t s24 = vqaddq_s16(t24, t25);
  int16x8_t s25 = vqsubq_s16(t24, t25);
  int16x8_t s26 = vqsubq_s16(t27, t26);
  int16x8_t s27 = vqaddq_s16(t27, t26);

  {
    const int16x4_t c6 = set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                                        (int16_t)cospi[40], (int16_t)cospi[24]);
    const int16x4_t c8 = vneg_s16(c6);
    btf_16_lane_2_3_neon(s26, s21, c6, &t26, &t21);
    btf_16_lane_3_2_neon(s22, s25, c8, &t22, &t25);
  }

  t20 = s20;
  t23 = s23;
  t24 = s24;
  t27 = s27;

  s20 = vqsubq_s16(t23, t20);
  s21 = vqsubq_s16(t22, t21);
  s22 = vqaddq_s16(t22, t21);
  s23 = vqaddq_s16(t23, t20);
  s24 = vqaddq_s16(t24, t27);
  s25 = vqaddq_s16(t25, t26);
  s26 = vqsubq_s16(t25, t26);
  s27 = vqsubq_s16(t24, t27);

  {
    const int16x4_t c7 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    const int16x4_t c9 = vneg_s16(c7);
    btf_16_lane_3_2_neon(s20, s27, c9, &out[20], &out[27]);
    btf_16_lane_3_2_neon(s21, s26, c9, &out[21], &out[26]);
  }
  out[22] = s22;
  out[23] = s23;
  out[24] = s24;
  out[25] = s25;
}

static inline void idct32_odd_stage7_to_8_neon(int16x8_t *out,
                                               const int32_t *cospi) {
  const int16x4_t c7 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                      (int16_t)cospi[16], (int16_t)cospi[48]);
  for (int k = 0; k < 4; ++k) {
    const int16x8_t a = out[16 + k];
    const int16x8_t b = out[23 - k];
    const int16x8_t c = out[24 + k];
    const int16x8_t d = out[31 - k];
    out[16 + k] = vqaddq_s16(a, b);
    const int16x8_t s_lo = vqsubq_s16(a, b);
    const int16x8_t s_hi = vqsubq_s16(d, c);
    out[31 - k] = vqaddq_s16(c, d);
    btf_16_lane_0_1_neon(s_hi, s_lo, c7, &out[24 + k], &out[23 - k]);
  }
}

// Keep out-of-line so 32-pt butterflies are not duplicated across 1D/2D
// dispatchers, avoiding code bloat and register spills.
static AOM_NOINLINE void idct32_neon(const int16x8_t *in, int16x8_t *out,
                                     int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t even[16];
  for (int i = 0; i < 16; ++i) {
    even[i] = in[2 * i];
  }
  // Group 1 writes out[16..19, 28..31], which aliases in[19] and in[29] when
  // in == out; preserve them before running Group 1.
  const int16x8_t in19 = in[19];
  const int16x8_t in29 = in[29];

  // Compute odd half (16..31) stages 2..6 in two 8-vector groups.
  {
    int16x8_t t16, t17, t18, t19, t28, t29, t30, t31;
    const int16x4_t c0 = set_s16x4_neon((int16_t)cospi[2], (int16_t)cospi[62],
                                        (int16_t)cospi[34], (int16_t)cospi[30]);
    const int16x4_t c1 = set_s16x4_neon((int16_t)cospi[18], (int16_t)cospi[46],
                                        (int16_t)cospi[50], (int16_t)cospi[14]);
    btf_16_lane_0_1_neon(in[1], in[31], c0, &t31, &t16);
    btf_16_lane_2_3_neon(in[17], in[15], c0, &t30, &t17);
    btf_16_lane_0_1_neon(in[9], in[23], c1, &t29, &t18);
    btf_16_lane_2_3_neon(in[25], in[7], c1, &t28, &t19);
    idct32_odd_group1_stage3_to_6_neon(t16, t17, t18, t19, t28, t29, t30, t31,
                                       out, cospi);
  }
  {
    int16x8_t t20, t21, t22, t23, t24, t25, t26, t27;
    const int16x4_t c2 = set_s16x4_neon((int16_t)cospi[10], (int16_t)cospi[54],
                                        (int16_t)cospi[42], (int16_t)cospi[22]);
    const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[26], (int16_t)cospi[38],
                                        (int16_t)cospi[58], (int16_t)cospi[6]);
    btf_16_lane_0_1_neon(in[5], in[27], c2, &t27, &t20);
    btf_16_lane_2_3_neon(in[21], in[11], c2, &t26, &t21);
    btf_16_lane_0_1_neon(in[13], in19, c3, &t25, &t22);
    btf_16_lane_2_3_neon(in29, in[3], c3, &t24, &t23);
    idct32_odd_group2_stage3_to_6_neon(t20, t21, t22, t23, t24, t25, t26, t27,
                                       out, cospi);
  }
  idct32_odd_stage7_to_8_neon(out, cospi);

  // Even half (0..15) stages 2..8 is bit-exact with idct16_neon on even[].
  idct16_neon(even, out, cos_bit);

  // Stage 9
  for (int k = 0; k < 16; ++k) {
    const int16x8_t a = out[k];
    const int16x8_t b = out[31 - k];
    out[k] = vqaddq_s16(a, b);
    out[31 - k] = vqsubq_s16(a, b);
  }
}

static inline void idct32_low1_neon(int16x8_t *in, int16x8_t *out,
                                    int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t step1;
  int32x4_t t32[2];

  // stage 1
  // stage 2
  // stage 3
  // stage 4
  // stage 5

  t32[0] = vmull_n_s16(vget_low_s16(in[0]), cospi[32]);
  t32[1] = vmull_n_s16(vget_high_s16(in[0]), cospi[32]);
  step1 = vcombine_s16(vrshrn_n_s32(t32[0], INV_COS_BIT),
                       vrshrn_n_s32(t32[1], INV_COS_BIT));

  // stage 6
  // stage 7
  // stage 8
  // stage 9

  out[0] = step1;
  out[1] = step1;
  out[2] = step1;
  out[3] = step1;
  out[4] = step1;
  out[5] = step1;
  out[6] = step1;
  out[7] = step1;
  out[8] = step1;
  out[9] = step1;
  out[10] = step1;
  out[11] = step1;
  out[12] = step1;
  out[13] = step1;
  out[14] = step1;
  out[15] = step1;
  out[16] = step1;
  out[17] = step1;
  out[18] = step1;
  out[19] = step1;
  out[20] = step1;
  out[21] = step1;
  out[22] = step1;
  out[23] = step1;
  out[24] = step1;
  out[25] = step1;
  out[26] = step1;
  out[27] = step1;
  out[28] = step1;
  out[29] = step1;
  out[30] = step1;
  out[31] = step1;
}

// Keep out-of-line so 32-pt low-8 butterflies are not duplicated across
// 1D/2D dispatchers and idct64_low16_neon.
static AOM_NOINLINE void idct32_low8_neon(const int16x8_t *in, int16x8_t *out,
                                          int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);

  // Odd half (16..31) stages 2..6 in two 4-input groups -> out[16..31].
  {
    int16x8_t t16, t19, t28, t31;
    btf_16_neon(in[1], (int16_t)cospi[62], (int16_t)cospi[2], &t16, &t31);
    btf_16_neon(in[7], (int16_t)(-cospi[50]), (int16_t)cospi[14], &t19, &t28);

    int16x8_t t17, t18, t29, t30;
    {
      const int16x4_t c0 =
          set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                         (int16_t)cospi[40], (int16_t)cospi[24]);
      const int16x4_t c2 = vneg_s16(c0);
      btf_16_lane_0_1_neon(t31, t16, c0, &t30, &t17);
      btf_16_lane_1_0_neon(t19, t28, c2, &t18, &t29);
    }

    const int16x8_t s16 = vqaddq_s16(t16, t19);
    const int16x8_t s17 = vqaddq_s16(t17, t18);
    const int16x8_t s18 = vqsubq_s16(t17, t18);
    const int16x8_t s19 = vqsubq_s16(t16, t19);
    const int16x8_t s28 = vqsubq_s16(t31, t28);
    const int16x8_t s29 = vqsubq_s16(t30, t29);
    const int16x8_t s30 = vqaddq_s16(t30, t29);
    const int16x8_t s31 = vqaddq_s16(t31, t28);

    {
      const int16x4_t c1 =
          set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                         (int16_t)cospi[16], (int16_t)cospi[48]);
      btf_16_lane_2_3_neon(s29, s18, c1, &out[29], &out[18]);
      btf_16_lane_2_3_neon(s28, s19, c1, &out[28], &out[19]);
    }
    out[16] = s16;
    out[17] = s17;
    out[30] = s30;
    out[31] = s31;
  }
  {
    int16x8_t t20, t23, t24, t27;
    btf_16_neon(in[5], (int16_t)cospi[54], (int16_t)cospi[10], &t20, &t27);
    btf_16_neon(in[3], (int16_t)(-cospi[58]), (int16_t)cospi[6], &t23, &t24);

    int16x8_t t21, t22, t25, t26;
    {
      const int16x4_t c0 =
          set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                         (int16_t)cospi[40], (int16_t)cospi[24]);
      const int16x4_t c2 = vneg_s16(c0);
      btf_16_lane_2_3_neon(t27, t20, c0, &t26, &t21);
      btf_16_lane_3_2_neon(t23, t24, c2, &t22, &t25);
    }

    const int16x8_t s20 = vqsubq_s16(t23, t20);
    const int16x8_t s21 = vqsubq_s16(t22, t21);
    const int16x8_t s22 = vqaddq_s16(t22, t21);
    const int16x8_t s23 = vqaddq_s16(t23, t20);
    const int16x8_t s24 = vqaddq_s16(t24, t27);
    const int16x8_t s25 = vqaddq_s16(t25, t26);
    const int16x8_t s26 = vqsubq_s16(t25, t26);
    const int16x8_t s27 = vqsubq_s16(t24, t27);

    {
      const int16x4_t c1 =
          set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                         (int16_t)cospi[16], (int16_t)cospi[48]);
      const int16x4_t c3 = vneg_s16(c1);
      btf_16_lane_3_2_neon(s20, s27, c3, &out[20], &out[27]);
      btf_16_lane_3_2_neon(s21, s26, c3, &out[21], &out[26]);
    }
    out[22] = s22;
    out[23] = s23;
    out[24] = s24;
    out[25] = s25;
  }
  idct32_odd_stage7_to_8_neon(out, cospi);

  // Even half: 8..15 first (leaves in[0..7] intact for in == out).
  {
    int16x8_t t8, t11, t12, t15;
    btf_16_neon(in[2], (int16_t)cospi[60], (int16_t)cospi[4], &t8, &t15);
    btf_16_neon(in[6], (int16_t)(-cospi[52]), (int16_t)cospi[12], &t11, &t12);

    const int16x4_t c1 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    const int16x4_t c3 = vneg_s16(c1);
    int16x8_t t9, t10, t13, t14;
    btf_16_lane_2_3_neon(t15, t8, c1, &t14, &t9);
    btf_16_lane_3_2_neon(t11, t12, c3, &t10, &t13);

    const int16x8_t s8 = vqaddq_s16(t8, t11);
    const int16x8_t s9 = vqaddq_s16(t9, t10);
    const int16x8_t s10 = vqsubq_s16(t9, t10);
    const int16x8_t s11 = vqsubq_s16(t8, t11);
    const int16x8_t s12 = vqsubq_s16(t15, t12);
    const int16x8_t s13 = vqsubq_s16(t14, t13);
    const int16x8_t s14 = vqaddq_s16(t14, t13);
    const int16x8_t s15 = vqaddq_s16(t15, t12);

    out[8] = s8;
    out[9] = s9;
    btf_16_lane_0_1_neon(s13, s10, c1, &out[13], &out[10]);
    btf_16_lane_0_1_neon(s12, s11, c1, &out[12], &out[11]);
    out[14] = s14;
    out[15] = s15;
  }

  // Even half 0..7 and stage 8 combine into out[0..15].
  {
    const int32x4_t d0 = vmull_n_s16(vget_low_s16(in[0]), (int16_t)cospi[32]);
    const int32x4_t d1 = vmull_n_s16(vget_high_s16(in[0]), (int16_t)cospi[32]);
    const int16x8_t dc = vcombine_s16(vrshrn_n_s32(d0, INV_COS_BIT),
                                      vrshrn_n_s32(d1, INV_COS_BIT));
    int16x8_t t4, t5, t6, t7;
    btf_16_neon(in[4], (int16_t)cospi[56], (int16_t)cospi[8], &t4, &t7);
    const int16x4_t c1 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    btf_16_lane_0_1_neon(t7, t4, c1, &t6, &t5);

    const int16x8_t e[8] = {
      vqaddq_s16(dc, t7), vqaddq_s16(dc, t6), vqaddq_s16(dc, t5),
      vqaddq_s16(dc, t4), vqsubq_s16(dc, t4), vqsubq_s16(dc, t5),
      vqsubq_s16(dc, t6), vqsubq_s16(dc, t7),
    };
    for (int k = 0; k < 8; ++k) {
      const int16x8_t o = out[15 - k];
      out[k] = vqaddq_s16(e[k], o);
      out[15 - k] = vqsubq_s16(e[k], o);
    }
  }

  // Stage 9
  for (int k = 0; k < 16; ++k) {
    const int16x8_t a = out[k];
    const int16x8_t b = out[31 - k];
    out[k] = vqaddq_s16(a, b);
    out[31 - k] = vqsubq_s16(a, b);
  }
}

// Keep out-of-line so 32-pt low-16 butterflies are not duplicated across
// 1D/2D dispatchers and idct64_low32_neon.
static AOM_NOINLINE void idct32_low16_neon(const int16x8_t *in, int16x8_t *out,
                                           int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t even[8];
  for (int i = 0; i < 8; ++i) {
    even[i] = in[2 * i];
  }

  // Odd half (16..31) stages 2..6 in two 4-input groups -> out[16..31].
  {
    int16x8_t t16, t17, t18, t19, t28, t29, t30, t31;
    btf_16_neon(in[1], (int16_t)cospi[62], (int16_t)cospi[2], &t16, &t31);
    btf_16_neon(in[15], (int16_t)(-cospi[34]), (int16_t)cospi[30], &t17, &t30);
    btf_16_neon(in[9], (int16_t)cospi[46], (int16_t)cospi[18], &t18, &t29);
    btf_16_neon(in[7], (int16_t)(-cospi[50]), (int16_t)cospi[14], &t19, &t28);
    idct32_odd_group1_stage3_to_6_neon(t16, t17, t18, t19, t28, t29, t30, t31,
                                       out, cospi);
  }
  {
    int16x8_t t20, t21, t22, t23, t24, t25, t26, t27;
    btf_16_neon(in[5], (int16_t)cospi[54], (int16_t)cospi[10], &t20, &t27);
    btf_16_neon(in[11], (int16_t)(-cospi[42]), (int16_t)cospi[22], &t21, &t26);
    btf_16_neon(in[13], (int16_t)cospi[38], (int16_t)cospi[26], &t22, &t25);
    btf_16_neon(in[3], (int16_t)(-cospi[58]), (int16_t)cospi[6], &t23, &t24);
    idct32_odd_group2_stage3_to_6_neon(t20, t21, t22, t23, t24, t25, t26, t27,
                                       out, cospi);
  }
  idct32_odd_stage7_to_8_neon(out, cospi);

  // Even half (0..15) stages 2..8 is bit-exact with idct16_low8_neon on even[].
  idct16_low8_neon(even, out, cos_bit);

  // Stage 9
  for (int k = 0; k < 16; ++k) {
    const int16x8_t a = out[k];
    const int16x8_t b = out[31 - k];
    out[k] = vqaddq_s16(a, b);
    out[31 - k] = vqsubq_s16(a, b);
  }
}

// Force-inline so the 16 vector arguments stay in registers without ABI stack
// spills and zero inputs in idct64_low16_neon constant-fold away.
static AOM_FORCE_INLINE void idct64_upper_outer_stage3_to_8_neon(
    int16x8_t t32, int16x8_t t33, int16x8_t t34, int16x8_t t35, int16x8_t t36,
    int16x8_t t37, int16x8_t t38, int16x8_t t39, int16x8_t t56, int16x8_t t57,
    int16x8_t t58, int16x8_t t59, int16x8_t t60, int16x8_t t61, int16x8_t t62,
    int16x8_t t63, int16x8_t *out, const int32_t *cospi) {
  int16x8_t s32 = vqaddq_s16(t32, t33);
  int16x8_t s33 = vqsubq_s16(t32, t33);
  int16x8_t s34 = vqsubq_s16(t35, t34);
  int16x8_t s35 = vqaddq_s16(t35, t34);
  int16x8_t s36 = vqaddq_s16(t36, t37);
  int16x8_t s37 = vqsubq_s16(t36, t37);
  int16x8_t s38 = vqsubq_s16(t39, t38);
  int16x8_t s39 = vqaddq_s16(t39, t38);
  int16x8_t s56 = vqaddq_s16(t56, t57);
  int16x8_t s57 = vqsubq_s16(t56, t57);
  int16x8_t s58 = vqsubq_s16(t59, t58);
  int16x8_t s59 = vqaddq_s16(t59, t58);
  int16x8_t s60 = vqaddq_s16(t60, t61);
  int16x8_t s61 = vqsubq_s16(t60, t61);
  int16x8_t s62 = vqsubq_s16(t63, t62);
  int16x8_t s63 = vqaddq_s16(t63, t62);

  {
    const int16x4_t c0 = set_s16x4_neon((int16_t)cospi[4], (int16_t)cospi[60],
                                        (int16_t)cospi[36], (int16_t)cospi[28]);
    const int16x4_t c4 = vneg_s16(c0);
    btf_16_lane_0_1_neon(s62, s33, c0, &t62, &t33);
    btf_16_lane_1_0_neon(s34, s61, c4, &t34, &t61);
    btf_16_lane_2_3_neon(s58, s37, c0, &t58, &t37);
    btf_16_lane_3_2_neon(s38, s57, c4, &t38, &t57);
  }
  t32 = s32;
  t35 = s35;
  t36 = s36;
  t39 = s39;
  t56 = s56;
  t59 = s59;
  t60 = s60;
  t63 = s63;

  s32 = vqaddq_s16(t32, t35);
  s33 = vqaddq_s16(t33, t34);
  s34 = vqsubq_s16(t33, t34);
  s35 = vqsubq_s16(t32, t35);
  s36 = vqsubq_s16(t39, t36);
  s37 = vqsubq_s16(t38, t37);
  s38 = vqaddq_s16(t38, t37);
  s39 = vqaddq_s16(t39, t36);
  s56 = vqaddq_s16(t56, t59);
  s57 = vqaddq_s16(t57, t58);
  s58 = vqsubq_s16(t57, t58);
  s59 = vqsubq_s16(t56, t59);
  s60 = vqsubq_s16(t63, t60);
  s61 = vqsubq_s16(t62, t61);
  s62 = vqaddq_s16(t62, t61);
  s63 = vqaddq_s16(t63, t60);

  {
    const int16x4_t c2 = set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                                        (int16_t)cospi[40], (int16_t)cospi[24]);
    const int16x4_t c6 = vneg_s16(c2);
    btf_16_lane_0_1_neon(s61, s34, c2, &t61, &t34);
    btf_16_lane_0_1_neon(s60, s35, c2, &t60, &t35);
    btf_16_lane_1_0_neon(s36, s59, c6, &t36, &t59);
    btf_16_lane_1_0_neon(s37, s58, c6, &t37, &t58);
  }
  t32 = s32;
  t33 = s33;
  t38 = s38;
  t39 = s39;
  t56 = s56;
  t57 = s57;
  t62 = s62;
  t63 = s63;

  s32 = vqaddq_s16(t32, t39);
  s33 = vqaddq_s16(t33, t38);
  s34 = vqaddq_s16(t34, t37);
  s35 = vqaddq_s16(t35, t36);
  s36 = vqsubq_s16(t35, t36);
  s37 = vqsubq_s16(t34, t37);
  s38 = vqsubq_s16(t33, t38);
  s39 = vqsubq_s16(t32, t39);
  s56 = vqsubq_s16(t63, t56);
  s57 = vqsubq_s16(t62, t57);
  s58 = vqsubq_s16(t61, t58);
  s59 = vqsubq_s16(t60, t59);
  s60 = vqaddq_s16(t59, t60);
  s61 = vqaddq_s16(t58, t61);
  s62 = vqaddq_s16(t57, t62);
  s63 = vqaddq_s16(t56, t63);

  {
    const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    btf_16_lane_2_3_neon(s59, s36, c3, &out[59], &out[36]);
    btf_16_lane_2_3_neon(s58, s37, c3, &out[58], &out[37]);
    btf_16_lane_2_3_neon(s57, s38, c3, &out[57], &out[38]);
    btf_16_lane_2_3_neon(s56, s39, c3, &out[56], &out[39]);
  }
  out[32] = s32;
  out[33] = s33;
  out[34] = s34;
  out[35] = s35;
  out[60] = s60;
  out[61] = s61;
  out[62] = s62;
  out[63] = s63;
}

static AOM_FORCE_INLINE void idct64_upper_inner_stage3_to_8_neon(
    int16x8_t t40, int16x8_t t41, int16x8_t t42, int16x8_t t43, int16x8_t t44,
    int16x8_t t45, int16x8_t t46, int16x8_t t47, int16x8_t t48, int16x8_t t49,
    int16x8_t t50, int16x8_t t51, int16x8_t t52, int16x8_t t53, int16x8_t t54,
    int16x8_t t55, int16x8_t *out, const int32_t *cospi) {
  int16x8_t s40 = vqaddq_s16(t40, t41);
  int16x8_t s41 = vqsubq_s16(t40, t41);
  int16x8_t s42 = vqsubq_s16(t43, t42);
  int16x8_t s43 = vqaddq_s16(t43, t42);
  int16x8_t s44 = vqaddq_s16(t44, t45);
  int16x8_t s45 = vqsubq_s16(t44, t45);
  int16x8_t s46 = vqsubq_s16(t47, t46);
  int16x8_t s47 = vqaddq_s16(t47, t46);
  int16x8_t s48 = vqaddq_s16(t48, t49);
  int16x8_t s49 = vqsubq_s16(t48, t49);
  int16x8_t s50 = vqsubq_s16(t51, t50);
  int16x8_t s51 = vqaddq_s16(t51, t50);
  int16x8_t s52 = vqaddq_s16(t52, t53);
  int16x8_t s53 = vqsubq_s16(t52, t53);
  int16x8_t s54 = vqsubq_s16(t55, t54);
  int16x8_t s55 = vqaddq_s16(t55, t54);

  {
    const int16x4_t c1 = set_s16x4_neon((int16_t)cospi[20], (int16_t)cospi[44],
                                        (int16_t)cospi[52], (int16_t)cospi[12]);
    const int16x4_t c5 = vneg_s16(c1);
    btf_16_lane_0_1_neon(s54, s41, c1, &t54, &t41);
    btf_16_lane_1_0_neon(s42, s53, c5, &t42, &t53);
    btf_16_lane_2_3_neon(s50, s45, c1, &t50, &t45);
    btf_16_lane_3_2_neon(s46, s49, c5, &t46, &t49);
  }
  t40 = s40;
  t43 = s43;
  t44 = s44;
  t47 = s47;
  t48 = s48;
  t51 = s51;
  t52 = s52;
  t55 = s55;

  s40 = vqaddq_s16(t40, t43);
  s41 = vqaddq_s16(t41, t42);
  s42 = vqsubq_s16(t41, t42);
  s43 = vqsubq_s16(t40, t43);
  s44 = vqsubq_s16(t47, t44);
  s45 = vqsubq_s16(t46, t45);
  s46 = vqaddq_s16(t46, t45);
  s47 = vqaddq_s16(t47, t44);
  s48 = vqaddq_s16(t48, t51);
  s49 = vqaddq_s16(t49, t50);
  s50 = vqsubq_s16(t49, t50);
  s51 = vqsubq_s16(t48, t51);
  s52 = vqsubq_s16(t55, t52);
  s53 = vqsubq_s16(t54, t53);
  s54 = vqaddq_s16(t54, t53);
  s55 = vqaddq_s16(t55, t52);

  {
    const int16x4_t c2 = set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                                        (int16_t)cospi[40], (int16_t)cospi[24]);
    const int16x4_t c6 = vneg_s16(c2);
    btf_16_lane_2_3_neon(s53, s42, c2, &t53, &t42);
    btf_16_lane_2_3_neon(s52, s43, c2, &t52, &t43);
    btf_16_lane_3_2_neon(s44, s51, c6, &t44, &t51);
    btf_16_lane_3_2_neon(s45, s50, c6, &t45, &t50);
  }
  t40 = s40;
  t41 = s41;
  t46 = s46;
  t47 = s47;
  t48 = s48;
  t49 = s49;
  t54 = s54;
  t55 = s55;

  s40 = vqsubq_s16(t47, t40);
  s41 = vqsubq_s16(t46, t41);
  s42 = vqsubq_s16(t45, t42);
  s43 = vqsubq_s16(t44, t43);
  s44 = vqaddq_s16(t43, t44);
  s45 = vqaddq_s16(t42, t45);
  s46 = vqaddq_s16(t41, t46);
  s47 = vqaddq_s16(t40, t47);
  s48 = vqaddq_s16(t48, t55);
  s49 = vqaddq_s16(t49, t54);
  s50 = vqaddq_s16(t50, t53);
  s51 = vqaddq_s16(t51, t52);
  s52 = vqsubq_s16(t51, t52);
  s53 = vqsubq_s16(t50, t53);
  s54 = vqsubq_s16(t49, t54);
  s55 = vqsubq_s16(t48, t55);

  {
    const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    const int16x4_t c7 = vneg_s16(c3);
    btf_16_lane_3_2_neon(s40, s55, c7, &out[40], &out[55]);
    btf_16_lane_3_2_neon(s41, s54, c7, &out[41], &out[54]);
    btf_16_lane_3_2_neon(s42, s53, c7, &out[42], &out[53]);
    btf_16_lane_3_2_neon(s43, s52, c7, &out[43], &out[52]);
  }
  out[44] = s44;
  out[45] = s45;
  out[46] = s46;
  out[47] = s47;
  out[48] = s48;
  out[49] = s49;
  out[50] = s50;
  out[51] = s51;
}

static inline void idct64_upper_stage9_10_neon(int16x8_t *out,
                                               const int32_t *cospi) {
  const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                      (int16_t)cospi[16], (int16_t)cospi[48]);
  for (int k = 0; k < 8; ++k) {
    const int16x8_t a0 = out[32 + k];
    const int16x8_t b0 = out[47 - k];
    const int16x8_t a1 = out[48 + k];
    const int16x8_t b1 = out[63 - k];
    out[32 + k] = vqaddq_s16(a0, b0);
    out[63 - k] = vqaddq_s16(a1, b1);
    const int16x8_t lo = vqsubq_s16(a0, b0);
    const int16x8_t hi = vqsubq_s16(b1, a1);
    btf_16_lane_0_1_neon(hi, lo, c3, &out[48 + k], &out[47 - k]);
  }
}

// Keep out-of-line so 64-pt low-32 butterflies are not duplicated across 1D/2D
// dispatchers, avoiding code bloat and register spills.
static AOM_NOINLINE void idct64_low32_neon(const int16x8_t *in, int16x8_t *out,
                                           int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t even[16];
  for (int i = 0; i < 16; ++i) {
    even[i] = in[2 * i];
  }

  // Upper half {32..39, 56..63} stages 2..8.
  {
    int16x8_t t32, t33, t34, t35, t36, t37, t38, t39;
    int16x8_t t56, t57, t58, t59, t60, t61, t62, t63;
    btf_16_neon(in[1], (int16_t)cospi[63], (int16_t)cospi[1], &t32, &t63);
    btf_16_neon(in[31], (int16_t)(-cospi[33]), (int16_t)cospi[31], &t33, &t62);
    btf_16_neon(in[17], (int16_t)cospi[47], (int16_t)cospi[17], &t34, &t61);
    btf_16_neon(in[15], (int16_t)(-cospi[49]), (int16_t)cospi[15], &t35, &t60);
    btf_16_neon(in[9], (int16_t)cospi[55], (int16_t)cospi[9], &t36, &t59);
    btf_16_neon(in[23], (int16_t)(-cospi[41]), (int16_t)cospi[23], &t37, &t58);
    btf_16_neon(in[25], (int16_t)cospi[39], (int16_t)cospi[25], &t38, &t57);
    btf_16_neon(in[7], (int16_t)(-cospi[57]), (int16_t)cospi[7], &t39, &t56);
    idct64_upper_outer_stage3_to_8_neon(t32, t33, t34, t35, t36, t37, t38, t39,
                                        t56, t57, t58, t59, t60, t61, t62, t63,
                                        out, cospi);
  }
  // Upper half {40..55} stages 2..8.
  {
    int16x8_t t40, t41, t42, t43, t44, t45, t46, t47;
    int16x8_t t48, t49, t50, t51, t52, t53, t54, t55;
    btf_16_neon(in[5], (int16_t)cospi[59], (int16_t)cospi[5], &t40, &t55);
    btf_16_neon(in[27], (int16_t)(-cospi[37]), (int16_t)cospi[27], &t41, &t54);
    btf_16_neon(in[21], (int16_t)cospi[43], (int16_t)cospi[21], &t42, &t53);
    btf_16_neon(in[11], (int16_t)(-cospi[53]), (int16_t)cospi[11], &t43, &t52);
    btf_16_neon(in[13], (int16_t)cospi[51], (int16_t)cospi[13], &t44, &t51);
    btf_16_neon(in[19], (int16_t)(-cospi[45]), (int16_t)cospi[19], &t45, &t50);
    btf_16_neon(in[29], (int16_t)cospi[35], (int16_t)cospi[29], &t46, &t49);
    btf_16_neon(in[3], (int16_t)(-cospi[61]), (int16_t)cospi[3], &t47, &t48);
    idct64_upper_inner_stage3_to_8_neon(t40, t41, t42, t43, t44, t45, t46, t47,
                                        t48, t49, t50, t51, t52, t53, t54, t55,
                                        out, cospi);
  }
  idct64_upper_stage9_10_neon(out, cospi);

  // Lower half (0..31) stages 2..10 is bit-exact with idct32_low16_neon(even).
  idct32_low16_neon(even, out, cos_bit);

  // Stage 11
  for (int k = 0; k < 32; ++k) {
    const int16x8_t a = out[k];
    const int16x8_t b = out[63 - k];
    out[k] = vqaddq_s16(a, b);
    out[63 - k] = vqsubq_s16(a, b);
  }
}

static inline void idct64_low1_neon(int16x8_t *input, int16x8_t *out,
                                    int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t step1;
  int32x4_t t32[2];

  // stage 1
  // stage 2
  // stage 3
  // stage 4
  // stage 5
  // stage 6

  t32[0] = vmull_n_s16(vget_low_s16(input[0]), cospi[32]);
  t32[1] = vmull_n_s16(vget_high_s16(input[0]), cospi[32]);

  step1 = vcombine_s16(vrshrn_n_s32(t32[0], INV_COS_BIT),
                       vrshrn_n_s32(t32[1], INV_COS_BIT));
  // stage 7
  // stage 8
  // stage 9
  // stage 10
  // stage 11
  out[0] = step1;
  out[1] = step1;
  out[2] = step1;
  out[3] = step1;
  out[4] = step1;
  out[5] = step1;
  out[6] = step1;
  out[7] = step1;
  out[8] = step1;
  out[9] = step1;
  out[10] = step1;
  out[11] = step1;
  out[12] = step1;
  out[13] = step1;
  out[14] = step1;
  out[15] = step1;
  out[16] = step1;
  out[17] = step1;
  out[18] = step1;
  out[19] = step1;
  out[20] = step1;
  out[21] = step1;
  out[22] = step1;
  out[23] = step1;
  out[24] = step1;
  out[25] = step1;
  out[26] = step1;
  out[27] = step1;
  out[28] = step1;
  out[29] = step1;
  out[30] = step1;
  out[31] = step1;
  out[32] = step1;
  out[33] = step1;
  out[34] = step1;
  out[35] = step1;
  out[36] = step1;
  out[37] = step1;
  out[38] = step1;
  out[39] = step1;
  out[40] = step1;
  out[41] = step1;
  out[42] = step1;
  out[43] = step1;
  out[44] = step1;
  out[45] = step1;
  out[46] = step1;
  out[47] = step1;
  out[48] = step1;
  out[49] = step1;
  out[50] = step1;
  out[51] = step1;
  out[52] = step1;
  out[53] = step1;
  out[54] = step1;
  out[55] = step1;
  out[56] = step1;
  out[57] = step1;
  out[58] = step1;
  out[59] = step1;
  out[60] = step1;
  out[61] = step1;
  out[62] = step1;
  out[63] = step1;
}

// Keep out-of-line so 64-pt low-8 butterflies are not duplicated across 1D/2D
// dispatchers, avoiding code bloat and register spills.
static AOM_NOINLINE void idct64_low8_neon(const int16x8_t *in, int16x8_t *out,
                                          int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);

  // Upper half {32..39, 56..63} stages 2..8 -> out[32..39, 56..63].
  {
    int16x8_t t32, t39, t56, t63;
    btf_16_neon(in[1], (int16_t)cospi[63], (int16_t)cospi[1], &t32, &t63);
    btf_16_neon(in[7], (int16_t)(-cospi[57]), (int16_t)cospi[7], &t39, &t56);

    int16x8_t t33, t38, t57, t62;
    {
      const int16x4_t c0 =
          set_s16x4_neon((int16_t)cospi[4], (int16_t)cospi[60],
                         (int16_t)cospi[36], (int16_t)cospi[28]);
      const int16x4_t c4 = vneg_s16(c0);
      btf_16_lane_0_1_neon(t63, t32, c0, &t62, &t33);
      btf_16_lane_3_2_neon(t39, t56, c4, &t38, &t57);
    }

    const int16x8_t s32 = t32;
    const int16x8_t s33 = t33;
    const int16x8_t s34 = t33;
    const int16x8_t s35 = t32;
    const int16x8_t s36 = t39;
    const int16x8_t s37 = t38;
    const int16x8_t s38 = t38;
    const int16x8_t s39 = t39;
    const int16x8_t s56 = t56;
    const int16x8_t s57 = t57;
    const int16x8_t s58 = t57;
    const int16x8_t s59 = t56;
    const int16x8_t s60 = t63;
    const int16x8_t s61 = t62;
    const int16x8_t s62 = t62;
    const int16x8_t s63 = t63;

    int16x8_t t34, t35, t36, t37, t58, t59, t60, t61;
    {
      const int16x4_t c2 =
          set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                         (int16_t)cospi[40], (int16_t)cospi[24]);
      const int16x4_t c5 = vneg_s16(c2);
      btf_16_lane_0_1_neon(s61, s34, c2, &t61, &t34);
      btf_16_lane_0_1_neon(s60, s35, c2, &t60, &t35);
      btf_16_lane_1_0_neon(s36, s59, c5, &t36, &t59);
      btf_16_lane_1_0_neon(s37, s58, c5, &t37, &t58);
    }

    const int16x8_t u32 = s32;
    const int16x8_t u33 = s33;
    const int16x8_t u38 = s38;
    const int16x8_t u39 = s39;
    const int16x8_t u56 = s56;
    const int16x8_t u57 = s57;
    const int16x8_t u62 = s62;
    const int16x8_t u63 = s63;

    const int16x8_t v32 = vqaddq_s16(u32, u39);
    const int16x8_t v33 = vqaddq_s16(u33, u38);
    const int16x8_t v34 = vqaddq_s16(t34, t37);
    const int16x8_t v35 = vqaddq_s16(t35, t36);
    const int16x8_t v36 = vqsubq_s16(t35, t36);
    const int16x8_t v37 = vqsubq_s16(t34, t37);
    const int16x8_t v38 = vqsubq_s16(u33, u38);
    const int16x8_t v39 = vqsubq_s16(u32, u39);
    const int16x8_t v56 = vqsubq_s16(u63, u56);
    const int16x8_t v57 = vqsubq_s16(u62, u57);
    const int16x8_t v58 = vqsubq_s16(t61, t58);
    const int16x8_t v59 = vqsubq_s16(t60, t59);
    const int16x8_t v60 = vqaddq_s16(t59, t60);
    const int16x8_t v61 = vqaddq_s16(t58, t61);
    const int16x8_t v62 = vqaddq_s16(u57, u62);
    const int16x8_t v63 = vqaddq_s16(u56, u63);

    {
      const int16x4_t c3 =
          set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                         (int16_t)cospi[16], (int16_t)cospi[48]);
      btf_16_lane_2_3_neon(v59, v36, c3, &out[59], &out[36]);
      btf_16_lane_2_3_neon(v58, v37, c3, &out[58], &out[37]);
      btf_16_lane_2_3_neon(v57, v38, c3, &out[57], &out[38]);
      btf_16_lane_2_3_neon(v56, v39, c3, &out[56], &out[39]);
    }
    out[32] = v32;
    out[33] = v33;
    out[34] = v34;
    out[35] = v35;
    out[60] = v60;
    out[61] = v61;
    out[62] = v62;
    out[63] = v63;
  }

  // Upper half {40..55} stages 2..8 -> out[40..55].
  {
    int16x8_t t40, t47, t48, t55;
    btf_16_neon(in[5], (int16_t)cospi[59], (int16_t)cospi[5], &t40, &t55);
    btf_16_neon(in[3], (int16_t)(-cospi[61]), (int16_t)cospi[3], &t47, &t48);

    int16x8_t t41, t46, t49, t54;
    {
      const int16x4_t c1 =
          set_s16x4_neon((int16_t)cospi[20], (int16_t)cospi[44],
                         (int16_t)cospi[52], (int16_t)cospi[12]);
      const int16x4_t c5 = vneg_s16(c1);
      btf_16_lane_0_1_neon(t55, t40, c1, &t54, &t41);
      btf_16_lane_3_2_neon(t47, t48, c5, &t46, &t49);
    }

    const int16x8_t s40 = t40;
    const int16x8_t s41 = t41;
    const int16x8_t s42 = t41;
    const int16x8_t s43 = t40;
    const int16x8_t s44 = t47;
    const int16x8_t s45 = t46;
    const int16x8_t s46 = t46;
    const int16x8_t s47 = t47;
    const int16x8_t s48 = t48;
    const int16x8_t s49 = t49;
    const int16x8_t s50 = t49;
    const int16x8_t s51 = t48;
    const int16x8_t s52 = t55;
    const int16x8_t s53 = t54;
    const int16x8_t s54 = t54;
    const int16x8_t s55 = t55;

    int16x8_t t42, t43, t44, t45, t50, t51, t52, t53;
    {
      const int16x4_t c2 =
          set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                         (int16_t)cospi[40], (int16_t)cospi[24]);
      const int16x4_t c5 = vneg_s16(c2);
      btf_16_lane_2_3_neon(s53, s42, c2, &t53, &t42);
      btf_16_lane_2_3_neon(s52, s43, c2, &t52, &t43);
      btf_16_lane_3_2_neon(s44, s51, c5, &t44, &t51);
      btf_16_lane_3_2_neon(s45, s50, c5, &t45, &t50);
    }

    const int16x8_t v40 = vqsubq_s16(s47, s40);
    const int16x8_t v41 = vqsubq_s16(s46, s41);
    const int16x8_t v42 = vqsubq_s16(t45, t42);
    const int16x8_t v43 = vqsubq_s16(t44, t43);
    const int16x8_t v44 = vqaddq_s16(t43, t44);
    const int16x8_t v45 = vqaddq_s16(t42, t45);
    const int16x8_t v46 = vqaddq_s16(s41, s46);
    const int16x8_t v47 = vqaddq_s16(s40, s47);
    const int16x8_t v48 = vqaddq_s16(s48, s55);
    const int16x8_t v49 = vqaddq_s16(s49, s54);
    const int16x8_t v50 = vqaddq_s16(t50, t53);
    const int16x8_t v51 = vqaddq_s16(t51, t52);
    const int16x8_t v52 = vqsubq_s16(t51, t52);
    const int16x8_t v53 = vqsubq_s16(t50, t53);
    const int16x8_t v54 = vqsubq_s16(s49, s54);
    const int16x8_t v55 = vqsubq_s16(s48, s55);

    {
      const int16x4_t c3 =
          set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                         (int16_t)cospi[16], (int16_t)cospi[48]);
      const int16x4_t c6 = vneg_s16(c3);
      btf_16_lane_3_2_neon(v40, v55, c6, &out[40], &out[55]);
      btf_16_lane_3_2_neon(v41, v54, c6, &out[41], &out[54]);
      btf_16_lane_3_2_neon(v42, v53, c6, &out[42], &out[53]);
      btf_16_lane_3_2_neon(v43, v52, c6, &out[43], &out[52]);
    }
    out[44] = v44;
    out[45] = v45;
    out[46] = v46;
    out[47] = v47;
    out[48] = v48;
    out[49] = v49;
    out[50] = v50;
    out[51] = v51;
  }
  idct64_upper_stage9_10_neon(out, cospi);

  // Lower half 16..31 stages 3..9 -> out[16..31] (in[0..7] untouched).
  {
    int16x8_t s16, s23, s24, s31;
    btf_16_neon(in[2], (int16_t)cospi[62], (int16_t)cospi[2], &s16, &s31);
    btf_16_neon(in[6], (int16_t)(-cospi[58]), (int16_t)cospi[6], &s23, &s24);

    int16x8_t t17, t22, t25, t30;
    {
      const int16x4_t c2 =
          set_s16x4_neon((int16_t)cospi[8], (int16_t)cospi[56],
                         (int16_t)cospi[40], (int16_t)cospi[24]);
      const int16x4_t c5 = vneg_s16(c2);
      btf_16_lane_0_1_neon(s31, s16, c2, &t30, &t17);
      btf_16_lane_3_2_neon(s23, s24, c5, &t22, &t25);
    }

    int16x8_t t18, t19, t20, t21, t26, t27, t28, t29;
    const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    const int16x4_t c6 = vneg_s16(c3);
    btf_16_lane_2_3_neon(t30, t17, c3, &t29, &t18);
    btf_16_lane_2_3_neon(s31, s16, c3, &t28, &t19);
    btf_16_lane_3_2_neon(s23, s24, c6, &t20, &t27);
    btf_16_lane_3_2_neon(t22, t25, c6, &t21, &t26);

    const int16x8_t u16 = vqaddq_s16(s16, s23);
    const int16x8_t u17 = vqaddq_s16(t17, t22);
    const int16x8_t u18 = vqaddq_s16(t18, t21);
    const int16x8_t u19 = vqaddq_s16(t19, t20);
    const int16x8_t u20 = vqsubq_s16(t19, t20);
    const int16x8_t u21 = vqsubq_s16(t18, t21);
    const int16x8_t u22 = vqsubq_s16(t17, t22);
    const int16x8_t u23 = vqsubq_s16(s16, s23);
    const int16x8_t u24 = vqsubq_s16(s31, s24);
    const int16x8_t u25 = vqsubq_s16(t30, t25);
    const int16x8_t u26 = vqsubq_s16(t29, t26);
    const int16x8_t u27 = vqsubq_s16(t28, t27);
    const int16x8_t u28 = vqaddq_s16(t28, t27);
    const int16x8_t u29 = vqaddq_s16(t29, t26);
    const int16x8_t u30 = vqaddq_s16(t30, t25);
    const int16x8_t u31 = vqaddq_s16(s31, s24);

    out[16] = u16;
    out[17] = u17;
    out[18] = u18;
    out[19] = u19;
    btf_16_lane_0_1_neon(u27, u20, c3, &out[27], &out[20]);
    btf_16_lane_0_1_neon(u26, u21, c3, &out[26], &out[21]);
    btf_16_lane_0_1_neon(u25, u22, c3, &out[25], &out[22]);
    btf_16_lane_0_1_neon(u24, u23, c3, &out[24], &out[23]);
    out[28] = u28;
    out[29] = u29;
    out[30] = u30;
    out[31] = u31;
  }

  // Lower half 0..15 stages 2..9 -> out[0..15].
  {
    int16x8_t s0, s1;
    btf_16_neon(in[0], (int16_t)cospi[32], (int16_t)cospi[32], &s0, &s1);
    int16x8_t s8, s15;
    btf_16_neon(in[4], (int16_t)cospi[60], (int16_t)cospi[4], &s8, &s15);

    const int16x4_t c3 = set_s16x4_neon((int16_t)cospi[32], (int16_t)cospi[32],
                                        (int16_t)cospi[16], (int16_t)cospi[48]);
    int16x8_t t9, t14;
    btf_16_lane_2_3_neon(s15, s8, c3, &t14, &t9);

    int16x8_t s10, s11, s12, s13;
    btf_16_lane_0_1_neon(t14, t9, c3, &s13, &s10);
    btf_16_lane_0_1_neon(s15, s8, c3, &s12, &s11);

    out[0] = vqaddq_s16(s0, s15);
    out[1] = vqaddq_s16(s1, t14);
    out[2] = vqaddq_s16(s1, s13);
    out[3] = vqaddq_s16(s0, s12);
    out[4] = vqaddq_s16(s0, s11);
    out[5] = vqaddq_s16(s1, s10);
    out[6] = vqaddq_s16(s1, t9);
    out[7] = vqaddq_s16(s0, s8);
    out[8] = vqsubq_s16(s0, s8);
    out[9] = vqsubq_s16(s1, t9);
    out[10] = vqsubq_s16(s1, s10);
    out[11] = vqsubq_s16(s0, s11);
    out[12] = vqsubq_s16(s0, s12);
    out[13] = vqsubq_s16(s1, s13);
    out[14] = vqsubq_s16(s1, t14);
    out[15] = vqsubq_s16(s0, s15);
  }

  // Stage 10 on 0..31
  for (int k = 0; k < 16; ++k) {
    const int16x8_t a = out[k];
    const int16x8_t b = out[31 - k];
    out[k] = vqaddq_s16(a, b);
    out[31 - k] = vqsubq_s16(a, b);
  }

  // Stage 11
  for (int k = 0; k < 32; ++k) {
    const int16x8_t a = out[k];
    const int16x8_t b = out[63 - k];
    out[k] = vqaddq_s16(a, b);
    out[63 - k] = vqsubq_s16(a, b);
  }
}

// Keep out-of-line so 64-pt low-16 butterflies are not duplicated across 1D/2D
// dispatchers, avoiding code bloat and register spills.
static AOM_NOINLINE void idct64_low16_neon(const int16x8_t *in, int16x8_t *out,
                                           int8_t cos_bit) {
  const int32_t *cospi = cospi_arr(cos_bit);
  int16x8_t even[8];
  for (int i = 0; i < 8; ++i) {
    even[i] = in[2 * i];
  }

  const int16x8_t zero = vdupq_n_s16(0);

  // Upper half {32..39, 56..63} stages 2..8 -> out[32..39, 56..63].
  {
    int16x8_t t32, t35, t36, t39, t56, t59, t60, t63;
    btf_16_neon(in[1], (int16_t)cospi[63], (int16_t)cospi[1], &t32, &t63);
    btf_16_neon(in[15], (int16_t)(-cospi[49]), (int16_t)cospi[15], &t35, &t60);
    btf_16_neon(in[9], (int16_t)cospi[55], (int16_t)cospi[9], &t36, &t59);
    btf_16_neon(in[7], (int16_t)(-cospi[57]), (int16_t)cospi[7], &t39, &t56);
    idct64_upper_outer_stage3_to_8_neon(t32, zero, zero, t35, t36, zero, zero,
                                        t39, t56, zero, zero, t59, t60, zero,
                                        zero, t63, out, cospi);
  }
  // Upper half {40..55} stages 2..8 -> out[40..55].
  {
    int16x8_t t40, t43, t44, t47, t48, t51, t52, t55;
    btf_16_neon(in[5], (int16_t)cospi[59], (int16_t)cospi[5], &t40, &t55);
    btf_16_neon(in[11], (int16_t)(-cospi[53]), (int16_t)cospi[11], &t43, &t52);
    btf_16_neon(in[13], (int16_t)cospi[51], (int16_t)cospi[13], &t44, &t51);
    btf_16_neon(in[3], (int16_t)(-cospi[61]), (int16_t)cospi[3], &t47, &t48);
    idct64_upper_inner_stage3_to_8_neon(t40, zero, zero, t43, t44, zero, zero,
                                        t47, t48, zero, zero, t51, t52, zero,
                                        zero, t55, out, cospi);
  }
  idct64_upper_stage9_10_neon(out, cospi);

  // Lower half (0..31) stages 2..10 is bit-exact with idct32_low8_neon(even).
  idct32_low8_neon(even, out, cos_bit);

  // Stage 11
  for (int k = 0; k < 32; ++k) {
    const int16x8_t a = out[k];
    const int16x8_t b = out[63 - k];
    out[k] = vqaddq_s16(a, b);
    out[63 - k] = vqsubq_s16(a, b);
  }
}

static AOM_FORCE_INLINE void lowbd_apply_idct_1d_le32_neon(int16x8_t *buf,
                                                           int size,
                                                           int fun_idx) {
  switch (size) {
    case 8:
      if (fun_idx == 0) {
        idct8_low1_neon(buf, buf, INV_COS_BIT);
      } else {
        idct8_neon(buf, buf, INV_COS_BIT);
      }
      break;
    case 16:
      if (fun_idx == 0) {
        idct16_low1_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 1) {
        idct16_low8_neon(buf, buf, INV_COS_BIT);
      } else {
        idct16_neon(buf, buf, INV_COS_BIT);
      }
      break;
    default:
      assert(size == 32);
      if (fun_idx == 0) {
        idct32_low1_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 1) {
        idct32_low8_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 2) {
        idct32_low16_neon(buf, buf, INV_COS_BIT);
      } else {
        idct32_neon(buf, buf, INV_COS_BIT);
      }
      break;
  }
}

static AOM_FORCE_INLINE void lowbd_apply_idct_1d_ge16_neon(int16x8_t *buf,
                                                           int size,
                                                           int fun_idx) {
  switch (size) {
    case 16:
      if (fun_idx == 0) {
        idct16_low1_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 1) {
        idct16_low8_neon(buf, buf, INV_COS_BIT);
      } else {
        idct16_neon(buf, buf, INV_COS_BIT);
      }
      break;
    case 32:
      if (fun_idx == 0) {
        idct32_low1_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 1) {
        idct32_low8_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 2) {
        idct32_low16_neon(buf, buf, INV_COS_BIT);
      } else {
        idct32_neon(buf, buf, INV_COS_BIT);
      }
      break;
    default:
      assert(size == 64);
      if (fun_idx == 0) {
        idct64_low1_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 1) {
        idct64_low8_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 2) {
        idct64_low16_neon(buf, buf, INV_COS_BIT);
      } else {
        idct64_low32_neon(buf, buf, INV_COS_BIT);
      }
      break;
  }
}

static AOM_FORCE_INLINE void lowbd_apply_txfm_1d_le16_neon(int16x8_t *buf,
                                                           int size,
                                                           ITX_TYPE_1D type,
                                                           int fun_idx) {
  assert(size == 8 || size == 16);
  if (size == 8) {
    if (type == IDCT_1D) {
      if (fun_idx == 0) {
        idct8_low1_neon(buf, buf, INV_COS_BIT);
      } else {
        idct8_neon(buf, buf, INV_COS_BIT);
      }
    } else {
      assert(type == IADST_1D);
      if (fun_idx == 0) {
        iadst8_low1_neon(buf, buf, INV_COS_BIT);
      } else {
        iadst8_neon(buf, buf, INV_COS_BIT);
      }
    }
  } else {
    if (type == IDCT_1D) {
      if (fun_idx == 0) {
        idct16_low1_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 1) {
        idct16_low8_neon(buf, buf, INV_COS_BIT);
      } else {
        idct16_neon(buf, buf, INV_COS_BIT);
      }
    } else {
      assert(type == IADST_1D);
      if (fun_idx == 0) {
        iadst16_low1_neon(buf, buf, INV_COS_BIT);
      } else if (fun_idx == 1) {
        iadst16_low8_neon(buf, buf, INV_COS_BIT);
      } else {
        iadst16_neon(buf, buf, INV_COS_BIT);
      }
    }
  }
}

// Keep out-of-line so the universe dispatcher does not allocate large scratch
// buffers across unrelated transform paths.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_idtx_neon(const int32_t *input,
                                                        uint8_t *output,
                                                        int stride,
                                                        TX_SIZE tx_size,
                                                        int eob) {
  int16x8_t cur_a[32];
  int16x8_t b[32 * 4];
  int eobx, eoby;
  get_eobx_eoby_scan_default(&eobx, &eoby, tx_size, eob);
  const int8_t *shift = av1_inv_txfm_shift_ls[tx_size];
  const int txw_idx = get_txw_idx(tx_size);
  const int txh_idx = get_txh_idx(tx_size);
  const int txfm_size_col = tx_size_wide[tx_size];
  const int txfm_size_row = tx_size_high[tx_size];
  const int rect_type = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
  const int buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
  const int buf_size_nonzero_h = buf_size_nonzero_h_div8 << 3;
  const int buf_size_nonzero_w = (eobx + 8) >> 3 << 3;
  const int buf_size_nonzero_w_div8 = buf_size_nonzero_w >> 3;
  const int input_stride = txfm_size_row;

  assert(buf_size_nonzero_w_div8 >= 1 && buf_size_nonzero_h_div8 >= 1);
  assert(buf_size_nonzero_w <= 32 && buf_size_nonzero_h <= 32);
  assert(buf_size_nonzero_w_div8 * buf_size_nonzero_h <= 128);

  int temp_b = 0;
  for (int i = 0; i < buf_size_nonzero_h_div8; ++i) {
    load_buffer_32bit_to_16bit_neon(input, input_stride, cur_a,
                                    buf_size_nonzero_w);
    input += 8;
    if (abs(rect_type) == 1) {
      round_shift_for_rect(cur_a, cur_a, buf_size_nonzero_w);
    }
    identity_txfm_round_neon(cur_a, cur_a, txw_idx, buf_size_nonzero_w,
                             -shift[0]);
    for (int j = 0; j < buf_size_nonzero_w_div8; ++j) {
      transpose_arrays_s16_8x8(&cur_a[j * 8],
                               &b[temp_b + buf_size_nonzero_h * j]);
    }
    temp_b += 8;
  }
  for (int j = 0; j < buf_size_nonzero_w_div8; ++j) {
    identity_txfm_round_neon(&b[j * buf_size_nonzero_h],
                             &b[j * buf_size_nonzero_h], txh_idx,
                             buf_size_nonzero_h, -shift[1]);
  }
  int col_strip = 0;
  for (; col_strip + 1 < buf_size_nonzero_w_div8; col_strip += 2) {
    lowbd_add_flip_buffer_16xn_neon(&b[col_strip * buf_size_nonzero_h],
                                    output + col_strip * 8, stride, 0,
                                    buf_size_nonzero_h);
  }
  if ((buf_size_nonzero_w_div8 & 1) != 0) {
    lowbd_add_flip_buffer_8xn_neon(&b[col_strip * buf_size_nonzero_h],
                                   output + col_strip * 8, stride, 0,
                                   buf_size_nonzero_h);
  }
}

// Keep out-of-line so the universe dispatcher does not allocate scratch buffers
// across unrelated transform paths.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_v_identity_neon(
    const int32_t *input, uint8_t *output, int stride, TX_TYPE tx_type,
    TX_SIZE tx_size, int eob) {
  int16x8_t cur_a[16];
  int16x8_t b[16 * 2];
  int eobx, eoby, ud_flip, lr_flip;
  get_eobx_eoby_scan_v_identity(&eobx, &eoby, tx_size, eob);
  const int8_t *shift = av1_inv_txfm_shift_ls[tx_size];
  const int txh_idx = get_txh_idx(tx_size);
  const int txfm_size_col = tx_size_wide[tx_size];
  const int txfm_size_row = tx_size_high[tx_size];
  const int rect_type = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
  const int buf_size_w_div8 = txfm_size_col >> 3;
  const int buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
  const int buf_size_nonzero_h = buf_size_nonzero_h_div8 << 3;
  const int buf_size_nonzero_w = (eobx + 8) >> 3 << 3;
  const int input_stride = txfm_size_row;
  const int fun_idx_x = lowbd_txfm_all_1d_zeros_idx[eobx];
  const ITX_TYPE_1D row_type = hitx_1d_tab[tx_type];
  int temp_b = 0;

  assert(buf_size_w_div8 >= 1 && buf_size_nonzero_h_div8 >= 1);
  assert((txfm_size_col * buf_size_nonzero_h) >> 3 <= 32);
  assert(txfm_size_col >= 8 && txfm_size_col <= 16);

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  assert(!ud_flip);
  (void)ud_flip;

  for (int i = 0; i < buf_size_nonzero_h_div8; ++i) {
    load_buffer_32bit_to_16bit_neon(input, input_stride, cur_a,
                                    buf_size_nonzero_w);
    input += 8;
    if (abs(rect_type) == 1) {
      round_shift_for_rect(cur_a, cur_a, buf_size_nonzero_w);
    }
    lowbd_apply_txfm_1d_le16_neon(cur_a, txfm_size_col, row_type, fun_idx_x);
    round_shift_array_16_neon(cur_a, txfm_size_col, -shift[0]);
    if (lr_flip == 1) {
      for (int j = 0; j < buf_size_w_div8; ++j) {
        flip_buf_ud_neon(&cur_a[j * 8], 8);
        transpose_arrays_s16_8x8(
            &cur_a[j * 8],
            &b[temp_b + buf_size_nonzero_h * (buf_size_w_div8 - 1 - j)]);
      }
    } else {
      for (int j = 0; j < buf_size_w_div8; ++j) {
        transpose_arrays_s16_8x8(&cur_a[j * 8],
                                 &b[temp_b + buf_size_nonzero_h * j]);
      }
    }
    temp_b += 8;
  }
  for (int j = 0; j < buf_size_w_div8; ++j) {
    identity_txfm_round_neon(&b[j * buf_size_nonzero_h],
                             &b[j * buf_size_nonzero_h], txh_idx,
                             buf_size_nonzero_h, -shift[1]);
  }
  if (txfm_size_col == 16) {
    lowbd_add_flip_buffer_16xn_neon(b, output, stride, 0, buf_size_nonzero_h);
  } else {
    lowbd_add_flip_buffer_8xn_neon(b, output, stride, 0, buf_size_nonzero_h);
  }
}

// Keep out-of-line so the universe dispatcher does not allocate scratch buffers
// across unrelated transform paths.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_h_identity_neon(
    const int32_t *input, uint8_t *output, int stride, TX_TYPE tx_type,
    TX_SIZE tx_size, int eob) {
  int16x8_t cur_a[16];
  int16x8_t b[16 * 2];
  int eobx, eoby, ud_flip, lr_flip;
  get_eobx_eoby_scan_h_identity(&eobx, &eoby, tx_size, eob);
  const int8_t *shift = av1_inv_txfm_shift_ls[tx_size];
  const int txw_idx = get_txw_idx(tx_size);
  const int txfm_size_col = tx_size_wide[tx_size];
  const int txfm_size_row = tx_size_high[tx_size];
  const int rect_type = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
  const int buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
  const int buf_size_nonzero_w = (eobx + 8) >> 3 << 3;
  const int buf_size_nonzero_w_div8 = buf_size_nonzero_w >> 3;
  const int input_stride = txfm_size_row;
  const int fun_idx_y = lowbd_txfm_all_1d_zeros_idx[eoby];
  const ITX_TYPE_1D col_type = vitx_1d_tab[tx_type];
  int temp_b = 0;

  assert(buf_size_nonzero_w_div8 >= 1 && buf_size_nonzero_h_div8 >= 1);
  assert((txfm_size_col * txfm_size_row) >> 3 <= 32);
  assert(txfm_size_col <= 16 && txfm_size_row <= 16);

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  assert(!lr_flip);
  (void)lr_flip;

  for (int i = 0; i < buf_size_nonzero_h_div8; ++i) {
    load_buffer_32bit_to_16bit_neon(input, input_stride, cur_a,
                                    buf_size_nonzero_w);
    input += 8;
    if (abs(rect_type) == 1) {
      round_shift_for_rect(cur_a, cur_a, buf_size_nonzero_w);
    }
    identity_txfm_round_neon(cur_a, cur_a, txw_idx, buf_size_nonzero_w,
                             -shift[0]);
    for (int j = 0; j < buf_size_nonzero_w_div8; ++j) {
      transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * j]);
    }
    temp_b += 8;
  }
  for (int j = 0; j < buf_size_nonzero_w_div8; ++j) {
    lowbd_apply_txfm_1d_le16_neon(&b[j * txfm_size_row], txfm_size_row,
                                  col_type, fun_idx_y);
    round_shift_array_16_neon(&b[j * txfm_size_row], txfm_size_row, -shift[1]);
  }
  if (buf_size_nonzero_w_div8 == 2) {
    lowbd_add_flip_buffer_16xn_neon(b, output, stride, ud_flip, txfm_size_row);
  } else {
    lowbd_add_flip_buffer_8xn_neon(b, output, stride, ud_flip, txfm_size_row);
  }
}

static inline void lowbd_add_flip_buffer_4xn_neon(const int16x8_t *in,
                                                  uint8_t *output, int stride,
                                                  int flipud, int height) {
  assert(height >= 2 && (height & 1) == 0);
  int j = flipud ? (height - 1) : 0;
  const int step = flipud ? -1 : 1;
  do {
    const uint8x8_t pred = load_u8_4x2(output, stride);
    const int16x8_t res =
        vcombine_s16(vget_low_s16(in[j]), vget_low_s16(in[j + step]));
    const int16x8_t sum =
        vqaddq_s16(vreinterpretq_s16_u16(vmovl_u8(pred)), res);
    store_u8x4_strided_x2(output, stride, vqmovun_s16(sum));
    output += 2 * stride;
    j += 2 * step;
    height -= 2;
  } while (height != 0);
}

static inline void lowbd_inv_txfm_dc_only_4xn_neon(uint8_t *output, int stride,
                                                   int32_t dc, int height) {
  assert(height >= 2 && (height & 1) == 0);
  const int16_t clamped_dc = (int16_t)clamp(dc, -255, 255);
  const int16x8_t dc_v = vdupq_n_s16(clamped_dc);
  do {
    const uint8x8_t pred = load_u8_4x2(output, stride);
    const int16x8_t sum =
        vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(pred)), dc_v);
    store_u8x4_strided_x2(output, stride, vqmovun_s16(sum));
    output += 2 * stride;
    height -= 2;
  } while (height != 0);
}

static AOM_FORCE_INLINE int16x8_t narrow_inv_txfm4_out_neon(int32x4_t lo,
                                                            int32x4_t hi,
                                                            int out_rshift,
                                                            int clamp_stage3) {
  if (out_rshift == 4) {
    // out_rshift == 4 is only used on column transforms feeding 8-bit [0, 255]
    // pixel reconstruction clipping, where any overflow past int16_t saturates
    // past +-2048 to 0 or 255 either way.
    return vcombine_s16(vqrshrn_n_s32(lo, 4), vqrshrn_n_s32(hi, 4));
  }
  if (out_rshift == 1) {
    if (clamp_stage3) {
      // av1_idct4() clamps stage 3 to [-32768, 32767] before shifting right
      // by out_rshift.
      const int16x8_t sat = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
      return vrshrq_n_s16(sat, 1);
    }
    return vcombine_s16(vqrshrn_n_s32(lo, 1), vqrshrn_n_s32(hi, 1));
  }
  assert(out_rshift == 0);
  return vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
}

static AOM_FORCE_INLINE void idct4_s16x8_neon(const int16x8_t *in,
                                              int16x8_t *out, int out_rshift) {
  const int32_t *cospi = cospi_arr(INV_COS_BIT);
  const int32x4_t x0_lo = vmovl_s16(vget_low_s16(in[0]));
  const int32x4_t x0_hi = vmovl_s16(vget_high_s16(in[0]));
  const int32x4_t x2_lo = vmovl_s16(vget_low_s16(in[2]));
  const int32x4_t x2_hi = vmovl_s16(vget_high_s16(in[2]));
  const int16x4_t x1_lo = vget_low_s16(in[1]);
  const int16x4_t x1_hi = vget_high_s16(in[1]);
  const int16x4_t x3_lo = vget_low_s16(in[3]);
  const int16x4_t x3_hi = vget_high_s16(in[3]);

  const int32x4_t s0_lo = vrshrq_n_s32(
      vmulq_n_s32(vaddq_s32(x0_lo, x2_lo), cospi[32]), INV_COS_BIT);
  const int32x4_t s0_hi = vrshrq_n_s32(
      vmulq_n_s32(vaddq_s32(x0_hi, x2_hi), cospi[32]), INV_COS_BIT);
  const int32x4_t s1_lo = vrshrq_n_s32(
      vmulq_n_s32(vsubq_s32(x0_lo, x2_lo), cospi[32]), INV_COS_BIT);
  const int32x4_t s1_hi = vrshrq_n_s32(
      vmulq_n_s32(vsubq_s32(x0_hi, x2_hi), cospi[32]), INV_COS_BIT);

  const int32x4_t s2_lo =
      vrshrq_n_s32(vmlsl_n_s16(vmull_n_s16(x1_lo, (int16_t)cospi[48]), x3_lo,
                               (int16_t)cospi[16]),
                   INV_COS_BIT);
  const int32x4_t s2_hi =
      vrshrq_n_s32(vmlsl_n_s16(vmull_n_s16(x1_hi, (int16_t)cospi[48]), x3_hi,
                               (int16_t)cospi[16]),
                   INV_COS_BIT);
  const int32x4_t s3_lo =
      vrshrq_n_s32(vmlal_n_s16(vmull_n_s16(x1_lo, (int16_t)cospi[16]), x3_lo,
                               (int16_t)cospi[48]),
                   INV_COS_BIT);
  const int32x4_t s3_hi =
      vrshrq_n_s32(vmlal_n_s16(vmull_n_s16(x1_hi, (int16_t)cospi[16]), x3_hi,
                               (int16_t)cospi[48]),
                   INV_COS_BIT);

  out[0] = narrow_inv_txfm4_out_neon(vaddq_s32(s0_lo, s3_lo),
                                     vaddq_s32(s0_hi, s3_hi), out_rshift, 1);
  out[1] = narrow_inv_txfm4_out_neon(vaddq_s32(s1_lo, s2_lo),
                                     vaddq_s32(s1_hi, s2_hi), out_rshift, 1);
  out[2] = narrow_inv_txfm4_out_neon(vsubq_s32(s1_lo, s2_lo),
                                     vsubq_s32(s1_hi, s2_hi), out_rshift, 1);
  out[3] = narrow_inv_txfm4_out_neon(vsubq_s32(s0_lo, s3_lo),
                                     vsubq_s32(s0_hi, s3_hi), out_rshift, 1);
}

static AOM_FORCE_INLINE void iadst4_s16x8_neon(const int16x8_t *in,
                                               int16x8_t *out, int out_rshift) {
  const int32_t *sinpi = sinpi_arr(INV_COS_BIT);
  const int16_t sin1 = (int16_t)sinpi[1];
  const int16_t sin2 = (int16_t)sinpi[2];
  const int16_t sin3 = (int16_t)sinpi[3];
  const int16_t sin4 = (int16_t)sinpi[4];

  const int16x4_t x0_lo = vget_low_s16(in[0]);
  const int16x4_t x0_hi = vget_high_s16(in[0]);
  const int16x4_t x1_lo = vget_low_s16(in[1]);
  const int16x4_t x1_hi = vget_high_s16(in[1]);
  const int16x4_t x2_lo = vget_low_s16(in[2]);
  const int16x4_t x2_hi = vget_high_s16(in[2]);
  const int16x4_t x3_lo = vget_low_s16(in[3]);
  const int16x4_t x3_hi = vget_high_s16(in[3]);

  int32x4_t s0_lo = vmull_n_s16(x0_lo, sin1);
  int32x4_t s0_hi = vmull_n_s16(x0_hi, sin1);
  s0_lo = vmlal_n_s16(s0_lo, x2_lo, sin4);
  s0_hi = vmlal_n_s16(s0_hi, x2_hi, sin4);
  s0_lo = vmlal_n_s16(s0_lo, x3_lo, sin2);
  s0_hi = vmlal_n_s16(s0_hi, x3_hi, sin2);

  int32x4_t s1_lo = vmull_n_s16(x0_lo, sin2);
  int32x4_t s1_hi = vmull_n_s16(x0_hi, sin2);
  s1_lo = vmlsl_n_s16(s1_lo, x2_lo, sin1);
  s1_hi = vmlsl_n_s16(s1_hi, x2_hi, sin1);
  s1_lo = vmlsl_n_s16(s1_lo, x3_lo, sin4);
  s1_hi = vmlsl_n_s16(s1_hi, x3_hi, sin4);

  const int32x4_t s3_lo = vmull_n_s16(x1_lo, sin3);
  const int32x4_t s3_hi = vmull_n_s16(x1_hi, sin3);
  const int32x4_t s7_lo = vaddw_s16(vsubl_s16(x0_lo, x2_lo), x3_lo);
  const int32x4_t s7_hi = vaddw_s16(vsubl_s16(x0_hi, x2_hi), x3_hi);
  const int32x4_t s2_lo = vmulq_n_s32(s7_lo, sinpi[3]);
  const int32x4_t s2_hi = vmulq_n_s32(s7_hi, sinpi[3]);

  const int32x4_t y0_lo = vrshrq_n_s32(vaddq_s32(s0_lo, s3_lo), INV_COS_BIT);
  const int32x4_t y0_hi = vrshrq_n_s32(vaddq_s32(s0_hi, s3_hi), INV_COS_BIT);
  const int32x4_t y1_lo = vrshrq_n_s32(vaddq_s32(s1_lo, s3_lo), INV_COS_BIT);
  const int32x4_t y1_hi = vrshrq_n_s32(vaddq_s32(s1_hi, s3_hi), INV_COS_BIT);
  const int32x4_t y2_lo = vrshrq_n_s32(s2_lo, INV_COS_BIT);
  const int32x4_t y2_hi = vrshrq_n_s32(s2_hi, INV_COS_BIT);
  const int32x4_t y3_lo =
      vrshrq_n_s32(vsubq_s32(vaddq_s32(s0_lo, s1_lo), s3_lo), INV_COS_BIT);
  const int32x4_t y3_hi =
      vrshrq_n_s32(vsubq_s32(vaddq_s32(s0_hi, s1_hi), s3_hi), INV_COS_BIT);

  out[0] = narrow_inv_txfm4_out_neon(y0_lo, y0_hi, out_rshift, 0);
  out[1] = narrow_inv_txfm4_out_neon(y1_lo, y1_hi, out_rshift, 0);
  out[2] = narrow_inv_txfm4_out_neon(y2_lo, y2_hi, out_rshift, 0);
  out[3] = narrow_inv_txfm4_out_neon(y3_lo, y3_hi, out_rshift, 0);
}

static AOM_FORCE_INLINE void apply_txfm4_s16x8_neon(int16x8_t *a,
                                                    ITX_TYPE_1D type,
                                                    int out_rshift) {
  switch (type) {
    case IDCT_1D: idct4_s16x8_neon(a, a, out_rshift); break;
    case IADST_1D: iadst4_s16x8_neon(a, a, out_rshift); break;
    default: identity_txfm_round_neon(a, a, 0, 4, out_rshift); break;
  }
}

static AOM_FORCE_INLINE int16x4_t narrow_inv_txfm4_s16x4_neon(int32x4_t v,
                                                              int out_rshift) {
  if (out_rshift == 4) {
    return vqrshrn_n_s32(v, 4);
  }
  assert(out_rshift == 0);
  return vqmovn_s32(v);
}

static AOM_FORCE_INLINE void idct4_s16x4_neon(const int16x4_t *in,
                                              int16x4_t *out, int out_rshift) {
  const int32_t *cospi = cospi_arr(INV_COS_BIT);
  const int16_t cospi32 = (int16_t)cospi[32];
  const int32x4_t p = vmull_n_s16(in[0], cospi32);

  const int32x4_t s0 =
      vrshrq_n_s32(vmlal_n_s16(p, in[2], cospi32), INV_COS_BIT);
  const int32x4_t s1 =
      vrshrq_n_s32(vmlsl_n_s16(p, in[2], cospi32), INV_COS_BIT);
  const int32x4_t s2 =
      vrshrq_n_s32(vmlsl_n_s16(vmull_n_s16(in[1], (int16_t)cospi[48]), in[3],
                               (int16_t)cospi[16]),
                   INV_COS_BIT);
  const int32x4_t s3 =
      vrshrq_n_s32(vmlal_n_s16(vmull_n_s16(in[1], (int16_t)cospi[16]), in[3],
                               (int16_t)cospi[48]),
                   INV_COS_BIT);

  out[0] = narrow_inv_txfm4_s16x4_neon(vaddq_s32(s0, s3), out_rshift);
  out[1] = narrow_inv_txfm4_s16x4_neon(vaddq_s32(s1, s2), out_rshift);
  out[2] = narrow_inv_txfm4_s16x4_neon(vsubq_s32(s1, s2), out_rshift);
  out[3] = narrow_inv_txfm4_s16x4_neon(vsubq_s32(s0, s3), out_rshift);
}

static AOM_FORCE_INLINE void iadst4_s16x4_neon(const int16x4_t *in,
                                               int16x4_t *out, int out_rshift) {
  const int32_t *sinpi = sinpi_arr(INV_COS_BIT);
  const int16_t sin1 = (int16_t)sinpi[1];
  const int16_t sin2 = (int16_t)sinpi[2];
  const int16_t sin3 = (int16_t)sinpi[3];
  const int16_t sin4 = (int16_t)sinpi[4];

  int32x4_t s0 = vmull_n_s16(in[0], sin1);
  s0 = vmlal_n_s16(s0, in[2], sin4);
  s0 = vmlal_n_s16(s0, in[3], sin2);

  int32x4_t s1 = vmull_n_s16(in[0], sin2);
  s1 = vmlsl_n_s16(s1, in[2], sin1);
  s1 = vmlsl_n_s16(s1, in[3], sin4);

  const int32x4_t s3 = vmull_n_s16(in[1], sin3);
  const int32x4_t s7 = vaddw_s16(vsubl_s16(in[0], in[2]), in[3]);
  const int32x4_t s2 = vmulq_n_s32(s7, sinpi[3]);

  const int32x4_t y0 = vrshrq_n_s32(vaddq_s32(s0, s3), INV_COS_BIT);
  const int32x4_t y1 = vrshrq_n_s32(vaddq_s32(s1, s3), INV_COS_BIT);
  const int32x4_t y2 = vrshrq_n_s32(s2, INV_COS_BIT);
  const int32x4_t y3 =
      vrshrq_n_s32(vsubq_s32(vaddq_s32(s0, s1), s3), INV_COS_BIT);

  out[0] = narrow_inv_txfm4_s16x4_neon(y0, out_rshift);
  out[1] = narrow_inv_txfm4_s16x4_neon(y1, out_rshift);
  out[2] = narrow_inv_txfm4_s16x4_neon(y2, out_rshift);
  out[3] = narrow_inv_txfm4_s16x4_neon(y3, out_rshift);
}

static AOM_FORCE_INLINE void identity_txfm4_s16x4_neon(const int16x4_t *in,
                                                       int16x4_t *out,
                                                       int out_rshift) {
  const int16_t scale = (int16_t)NewSqrt2;
  int i = 0;
  if (out_rshift == 4) {
    do {
      out[i] = vqrshrn_n_s32(vrshrq_n_s32(vmull_n_s16(in[i], scale), 12), 4);
    } while (++i != 4);
  } else {
    assert(out_rshift == 0);
    do {
      out[i] = vqrshrn_n_s32(vmull_n_s16(in[i], scale), 12);
    } while (++i != 4);
  }
}

static AOM_FORCE_INLINE void apply_txfm4_s16x4_neon(int16x4_t *a,
                                                    ITX_TYPE_1D type,
                                                    int out_rshift) {
  switch (type) {
    case IDCT_1D: idct4_s16x4_neon(a, a, out_rshift); break;
    case IADST_1D: iadst4_s16x4_neon(a, a, out_rshift); break;
    default:
      assert(type == IIDENTITY_1D);
      identity_txfm4_s16x4_neon(a, a, out_rshift);
      break;
  }
}

static AOM_FORCE_INLINE void flip_buf_4_neon(int16x4_t *a) {
  const int16x4_t t0 = a[0];
  const int16x4_t t1 = a[1];
  a[0] = a[3];
  a[1] = a[2];
  a[2] = t1;
  a[3] = t0;
}

static AOM_FORCE_INLINE void lowbd_add_buffer_4x4_neon(const int16x4_t *in,
                                                       uint8_t *output,
                                                       int stride) {
  const uint8x8_t pred01 = load_u8_4x2(output, stride);
  const int16x8_t res01 = vcombine_s16(in[0], in[1]);
  const int16x8_t sum01 =
      vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(pred01)), res01);
  store_u8x4_strided_x2(output, stride, vqmovun_s16(sum01));

  output += 2 * stride;
  const uint8x8_t pred23 = load_u8_4x2(output, stride);
  const int16x8_t res23 = vcombine_s16(in[2], in[3]);
  const int16x8_t sum23 =
      vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(pred23)), res23);
  store_u8x4_strided_x2(output, stride, vqmovun_s16(sum23));
}

static inline void lowbd_inv_txfm2d_add_4x4_neon(const int32_t *input,
                                                 uint8_t *output, int stride,
                                                 TX_TYPE tx_type, int eob) {
  if (eob == 1 && tx_type == DCT_DCT) {
    const int32_t *cospi = cospi_arr(INV_COS_BIT);
    int32_t dc = round_shift((int64_t)input[0] * cospi[32], INV_COS_BIT);
    dc = round_shift((int64_t)dc * cospi[32], INV_COS_BIT);
    dc = round_shift((int64_t)dc, 4);
    lowbd_inv_txfm_dc_only_4xn_neon(output, stride, dc, 4);
    return;
  }

  int16x4_t a[4];
  int i = 0;
  do {
    a[i] = vqmovn_s32(vld1q_s32(input + i * 4));
  } while (++i != 4);

  // Avoid get_flip_cfg and 1D transform switch dispatch for common 4x4 DCT.
  if (tx_type == DCT_DCT) {
    idct4_s16x4_neon(a, a, 0);
    transpose_elems_inplace_s16_4x4(&a[0], &a[1], &a[2], &a[3]);
    idct4_s16x4_neon(a, a, 4);
    lowbd_add_buffer_4x4_neon(a, output, stride);
    return;
  }

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  apply_txfm4_s16x4_neon(a, hitx_1d_tab[tx_type], 0);
  if (lr_flip) {
    flip_buf_4_neon(a);
  }
  transpose_elems_inplace_s16_4x4(&a[0], &a[1], &a[2], &a[3]);
  apply_txfm4_s16x4_neon(a, vitx_1d_tab[tx_type], 4);
  if (ud_flip) {
    flip_buf_4_neon(a);
  }
  lowbd_add_buffer_4x4_neon(a, output, stride);
}

static AOM_FORCE_INLINE void identity_txfm8_s16x8_neon(int16x8_t *b,
                                                       int out_rshift) {
  if (out_rshift == 4) {
    int i = 0;
    do {
      b[i] = vrshrq_n_s16(b[i], 3);
    } while (++i != 8);
  } else if (out_rshift == 0) {
    int i = 0;
    do {
      b[i] = vqaddq_s16(b[i], b[i]);
    } while (++i != 8);
  } else {
    assert(out_rshift == 1);
  }
}

static AOM_FORCE_INLINE void apply_txfm8_s16x8_neon(int16x8_t *b,
                                                    ITX_TYPE_1D type,
                                                    int out_rshift) {
  switch (type) {
    case IDCT_1D:
      idct8_neon_impl(b, b, INV_COS_BIT);
      round_shift_array_16_neon(b, 8, out_rshift);
      break;
    case IADST_1D:
      iadst8_neon_impl(b, b, INV_COS_BIT);
      round_shift_array_16_neon(b, 8, out_rshift);
      break;
    default:
      assert(type == IIDENTITY_1D);
      identity_txfm8_s16x8_neon(b, out_rshift);
      break;
  }
}

static AOM_FORCE_INLINE void apply_txfm8_low1_s16x8_neon(int16x8_t *b,
                                                         ITX_TYPE_1D type,
                                                         int out_rshift) {
  switch (type) {
    case IDCT_1D:
      idct8_low1_neon_impl(b, b, INV_COS_BIT);
      round_shift_array_16_neon(b, 8, out_rshift);
      break;
    case IADST_1D:
      iadst8_low1_neon_impl(b, b, INV_COS_BIT);
      round_shift_array_16_neon(b, 8, out_rshift);
      break;
    default:
      assert(type == IIDENTITY_1D);
      if (out_rshift == 4) {
        b[0] = vrshrq_n_s16(b[0], 3);
      } else {
        assert(out_rshift == 1);
      }
      break;
  }
}

static AOM_FORCE_INLINE void apply_txfm16_s16x8_neon(int16x8_t *b,
                                                     ITX_TYPE_1D type,
                                                     int out_rshift) {
  switch (type) {
    case IDCT_1D:
      idct16_neon(b, b, INV_COS_BIT);
      round_shift_array_16_neon(b, 16, out_rshift);
      break;
    case IADST_1D:
      iadst16_neon(b, b, INV_COS_BIT);
      round_shift_array_16_neon(b, 16, out_rshift);
      break;
    default: identity_txfm_round_neon(b, b, 2, 16, out_rshift); break;
  }
}

static AOM_FORCE_INLINE int32_t lowbd_dc_only_rect1_val(int32_t dc_in) {
  const int32_t *cospi = cospi_arr(INV_COS_BIT);
  int32_t dc = round_shift((int64_t)dc_in * NewInvSqrt2, NewSqrt2Bits);
  dc = round_shift((int64_t)dc * cospi[32], INV_COS_BIT);
  dc = round_shift((int64_t)dc * cospi[32], INV_COS_BIT);
  return round_shift((int64_t)dc, 4);
}

static AOM_FORCE_INLINE int32_t lowbd_dc_only_rect2_val(int32_t dc_in) {
  const int32_t *cospi = cospi_arr(INV_COS_BIT);
  int32_t dc = round_shift((int64_t)dc_in * cospi[32], INV_COS_BIT);
  dc = round_shift((int64_t)dc, 1);
  dc = round_shift((int64_t)dc * cospi[32], INV_COS_BIT);
  return round_shift((int64_t)dc, 4);
}

static AOM_FORCE_INLINE void lowbd_inv_txfm_dc_only_8x4_neon(uint8_t *output,
                                                             int stride,
                                                             int32_t dc) {
  const int16x8_t dc_v = vdupq_n_s16((int16_t)clamp(dc, -255, 255));
  int h = 4;
  do {
    const int16x8_t pred = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(output)));
    vst1_u8(output, vqmovun_s16(vaddq_s16(pred, dc_v)));
    output += stride;
  } while (--h != 0);
}

static AOM_FORCE_INLINE void lowbd_inv_txfm_dc_only_16x4_neon(uint8_t *output,
                                                              int stride,
                                                              int32_t dc) {
  const int16x8_t dc_v = vdupq_n_s16((int16_t)clamp(dc, -255, 255));
  int h = 4;
  do {
    const uint8x16_t pred = vld1q_u8(output);
    vst1q_u8(output, lowbd_get_recon_16x16_neon(pred, dc_v, dc_v));
    output += stride;
  } while (--h != 0);
}

// Keep out-of-line so large stack buffers do not force spills in the
// dispatcher / TX_4X4 fast path.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_4x8_neon(const int32_t *input,
                                                       uint8_t *output,
                                                       int stride,
                                                       TX_TYPE tx_type) {
  int16x8_t a[4];
  int16x4_t t[8];
  int16x8_t b[8];
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  load_buffer_32bit_to_16bit_neon(input, 8, a, 4);
  round_shift_for_rect(a, a, 4);
  apply_txfm4_s16x8_neon(a, hitx_1d_tab[tx_type], 0);
  if (lr_flip) {
    flip_buf_ud_neon(a, 4);
  }
  transpose_arrays_s16_8x4(a, t);
  for (int i = 0; i < 8; ++i) {
    b[i] = vcombine_s16(t[i], vdup_n_s16(0));
  }
  apply_txfm8_s16x8_neon(b, vitx_1d_tab[tx_type], 4);
  lowbd_add_flip_buffer_4xn_neon(b, output, stride, ud_flip, 8);
}

// Keep out-of-line so large stack buffers do not force spills in the
// dispatcher / TX_4X4 fast path.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_8x4_neon(const int32_t *input,
                                                       uint8_t *output,
                                                       int stride,
                                                       TX_TYPE tx_type) {
  int16x8_t a[8];
  int16x4_t row_in[8];
  int16x8_t b[4];
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  for (int c = 0; c < 8; ++c) {
    a[c] = vcombine_s16(vmovn_s32(vld1q_s32(input + c * 4)), vdup_n_s16(0));
  }
  round_shift_for_rect(a, a, 8);
  apply_txfm8_s16x8_neon(a, hitx_1d_tab[tx_type], 0);
  if (lr_flip) {
    for (int c = 0; c < 8; ++c) {
      row_in[c] = vget_low_s16(a[7 - c]);
    }
  } else {
    for (int c = 0; c < 8; ++c) {
      row_in[c] = vget_low_s16(a[c]);
    }
  }
  transpose_arrays_s16_4x8(row_in, b);
  apply_txfm4_s16x8_neon(b, vitx_1d_tab[tx_type], 4);
  lowbd_add_flip_buffer_8xn_neon(b, output, stride, ud_flip, 4);
}

// Keep out-of-line so large stack buffers do not force spills in the
// dispatcher / TX_4X4 fast path.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_4x16_neon(const int32_t *input,
                                                        uint8_t *output,
                                                        int stride,
                                                        TX_TYPE tx_type) {
  int16x8_t a0[4], a1[4];
  int16x4_t t[16];
  int16x8_t b[16];
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  load_buffer_32bit_to_16bit_neon(input, 16, a0, 4);
  load_buffer_32bit_to_16bit_neon(input + 8, 16, a1, 4);
  apply_txfm4_s16x8_neon(a0, hitx_1d_tab[tx_type], 1);
  apply_txfm4_s16x8_neon(a1, hitx_1d_tab[tx_type], 1);
  if (lr_flip) {
    flip_buf_ud_neon(a0, 4);
    flip_buf_ud_neon(a1, 4);
  }
  transpose_arrays_s16_8x4(a0, t);
  transpose_arrays_s16_8x4(a1, t + 8);
  for (int i = 0; i < 16; ++i) {
    b[i] = vcombine_s16(t[i], vdup_n_s16(0));
  }
  apply_txfm16_s16x8_neon(b, vitx_1d_tab[tx_type], 4);
  lowbd_add_flip_buffer_4xn_neon(b, output, stride, ud_flip, 16);
}

// Keep out-of-line so large stack buffers do not force spills in the
// dispatcher / TX_4X4 fast path.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_16x4_neon(const int32_t *input,
                                                        uint8_t *output,
                                                        int stride,
                                                        TX_TYPE tx_type) {
  int16x8_t a[16];
  int16x4_t row_lo[8], row_hi[8];
  int16x8_t b[8];
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  for (int c = 0; c < 16; ++c) {
    a[c] = vcombine_s16(vmovn_s32(vld1q_s32(input + c * 4)), vdup_n_s16(0));
  }
  apply_txfm16_s16x8_neon(a, hitx_1d_tab[tx_type], 1);
  if (lr_flip) {
    for (int c = 0; c < 8; ++c) {
      row_lo[c] = vget_low_s16(a[15 - c]);
      row_hi[c] = vget_low_s16(a[7 - c]);
    }
  } else {
    for (int c = 0; c < 8; ++c) {
      row_lo[c] = vget_low_s16(a[c]);
      row_hi[c] = vget_low_s16(a[c + 8]);
    }
  }
  transpose_arrays_s16_4x8(row_lo, b);
  transpose_arrays_s16_4x8(row_hi, b + 4);
  apply_txfm4_s16x8_neon(b, vitx_1d_tab[tx_type], 4);
  apply_txfm4_s16x8_neon(b + 4, vitx_1d_tab[tx_type], 4);
  lowbd_add_flip_buffer_16xn_neon(b, output, stride, ud_flip, 4);
}

// Keep out-of-line to isolate TX_8X8 register/stack footprint from TX_4X4.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_8x8_dct_neon(const int32_t *input,
                                                           uint8_t *output,
                                                           int stride) {
  int16x8_t a[8], b[8];
  load_buffer_32bit_to_16bit_neon(input, 8, a, 8);
  idct8_neon_impl(a, a, INV_COS_BIT);
  round_shift_array_16_neon(a, 8, 1);
  transpose_arrays_s16_8x8(a, b);
  idct8_neon_impl(b, b, INV_COS_BIT);
  round_shift_array_16_neon(b, 8, 4);
  lowbd_add_flip_buffer_8xn_neon(b, output, stride, 0, 8);
}

// Keep out-of-line to isolate non-DCT TX_8X8 paths from the common path.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_8x8_non_dct_neon(
    const int32_t *input, uint8_t *output, int stride, TX_TYPE tx_type,
    int eob) {
  int16x8_t a[8], b[8];
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  if (eob == 1) {
    a[0] = vsetq_lane_s16((int16_t)input[0], vdupq_n_s16(0), 0);
    if (hitx_1d_tab[tx_type] == IIDENTITY_1D) {
      int i = 1;
      do {
        a[i] = vdupq_n_s16(0);
      } while (++i != 8);
    }
    apply_txfm8_low1_s16x8_neon(a, hitx_1d_tab[tx_type], 1);
    if (lr_flip) {
      flip_buf_ud_neon(a, 8);
    }
    transpose_arrays_s16_8x8(a, b);
    if (vitx_1d_tab[tx_type] == IIDENTITY_1D) {
      assert(!ud_flip);
      b[0] = vrshrq_n_s16(b[0], 3);
      lowbd_add_flip_buffer_8xn_neon(b, output, stride, 0, 1);
      return;
    }
    apply_txfm8_low1_s16x8_neon(b, vitx_1d_tab[tx_type], 4);
    if (ud_flip) {
      flip_buf_ud_neon(b, 8);
    }
    lowbd_add_flip_buffer_8xn_neon(b, output, stride, 0, 8);
    return;
  }

  load_buffer_32bit_to_16bit_neon(input, 8, a, 8);
  apply_txfm8_s16x8_neon(a, hitx_1d_tab[tx_type], 1);
  if (lr_flip) {
    flip_buf_ud_neon(a, 8);
  }
  transpose_arrays_s16_8x8(a, b);
  apply_txfm8_s16x8_neon(b, vitx_1d_tab[tx_type], 4);
  if (ud_flip) {
    flip_buf_ud_neon(b, 8);
  }
  lowbd_add_flip_buffer_8xn_neon(b, output, stride, 0, 8);
}

// Keep small/medium (<= 16x16), 32-pt, and 64-pt paths in separate
// AOM_NOINLINE helpers so common 16x16/8x16/16x8 blocks do not pay a 9-16 KiB
// stack frame or page-probe cost.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_no_identity_16_neon(
    const int32_t *input, uint8_t *output, int stride, TX_TYPE tx_type,
    TX_SIZE tx_size, int eob) {
  int16x8_t cur_a[16];
  int16x8_t b[32];
  int eobx, eoby, ud_flip, lr_flip;
  get_eobx_eoby_scan_default(&eobx, &eoby, tx_size, eob);
  const int8_t *shift = av1_inv_txfm_shift_ls[tx_size];
  const int txfm_size_col = tx_size_wide[tx_size];
  const int txfm_size_row = tx_size_high[tx_size];
  const int rect_type = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
  const int buf_size_w_div8 = txfm_size_col >> 3;
  const int buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
  const int buf_size_nonzero_w = (eobx + 8) >> 3 << 3;
  const int input_stride = txfm_size_row;
  const int fun_idx_x = lowbd_txfm_all_1d_zeros_idx[eobx];
  const int fun_idx_y = lowbd_txfm_all_1d_zeros_idx[eoby];
  int temp_b = 0;

  assert(buf_size_w_div8 >= 1 && buf_size_nonzero_h_div8 >= 1);
  assert(txfm_size_col <= 16 && txfm_size_row <= 16);
  assert(txfm_size_col >= 8 && txfm_size_row >= 8);

  if (tx_type == DCT_DCT) {
    for (int i = 0; i < buf_size_nonzero_h_div8; ++i) {
      load_buffer_32bit_to_16bit_neon(input, input_stride, cur_a,
                                      buf_size_nonzero_w);
      input += 8;
      if (abs(rect_type) == 1) {
        round_shift_for_rect(cur_a, cur_a, buf_size_nonzero_w);
      }
      lowbd_apply_txfm_1d_le16_neon(cur_a, txfm_size_col, IDCT_1D, fun_idx_x);
      round_shift_array_16_neon(cur_a, txfm_size_col, -shift[0]);
      for (int j = 0; j < buf_size_w_div8; ++j) {
        transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * j]);
      }
      temp_b += 8;
    }
    for (int j = 0; j < buf_size_w_div8; ++j) {
      lowbd_apply_txfm_1d_le16_neon(&b[j * txfm_size_row], txfm_size_row,
                                    IDCT_1D, fun_idx_y);
      round_shift_array_16_neon(&b[j * txfm_size_row], txfm_size_row,
                                -shift[1]);
    }
    if (txfm_size_col == 16) {
      lowbd_add_flip_buffer_16xn_neon(b, output, stride, 0, txfm_size_row);
    } else {
      lowbd_add_flip_buffer_8xn_neon(b, output, stride, 0, txfm_size_row);
    }
    return;
  }

  const ITX_TYPE_1D row_type = hitx_1d_tab[tx_type];
  const ITX_TYPE_1D col_type = vitx_1d_tab[tx_type];
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  for (int i = 0; i < buf_size_nonzero_h_div8; ++i) {
    load_buffer_32bit_to_16bit_neon(input, input_stride, cur_a,
                                    buf_size_nonzero_w);
    input += 8;
    if (abs(rect_type) == 1) {
      round_shift_for_rect(cur_a, cur_a, buf_size_nonzero_w);
    }
    lowbd_apply_txfm_1d_le16_neon(cur_a, txfm_size_col, row_type, fun_idx_x);
    round_shift_array_16_neon(cur_a, txfm_size_col, -shift[0]);
    if (lr_flip == 1) {
      for (int j = 0; j < buf_size_w_div8; ++j) {
        flip_buf_ud_neon(&cur_a[j * 8], 8);
        transpose_arrays_s16_8x8(
            &cur_a[j * 8],
            &b[temp_b + txfm_size_row * (buf_size_w_div8 - 1 - j)]);
      }
    } else {
      for (int j = 0; j < buf_size_w_div8; ++j) {
        transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * j]);
      }
    }
    temp_b += 8;
  }
  for (int j = 0; j < buf_size_w_div8; ++j) {
    lowbd_apply_txfm_1d_le16_neon(&b[j * txfm_size_row], txfm_size_row,
                                  col_type, fun_idx_y);
    round_shift_array_16_neon(&b[j * txfm_size_row], txfm_size_row, -shift[1]);
  }
  if (txfm_size_col == 16) {
    lowbd_add_flip_buffer_16xn_neon(b, output, stride, ud_flip, txfm_size_row);
  } else {
    lowbd_add_flip_buffer_8xn_neon(b, output, stride, ud_flip, txfm_size_row);
  }
}

// Shared DCT_DCT 2D driver for 32-pt and 64-pt blocks; compile-time is_64
// dead-strips unreachable 1D sizes while the AOM_NOINLINE wrappers below keep
// 2.5 KiB (32-pt) and 9.2 KiB (64-pt) stack frames isolated.
static AOM_FORCE_INLINE void lowbd_inv_txfm2d_add_no_identity_dct_neon(
    const int32_t *input, uint8_t *output, int stride, TX_TYPE tx_type,
    TX_SIZE tx_size, int eob, int16x8_t *cur_a, int16x8_t *b, bool is_64) {
  int eobx, eoby;
  assert(tx_type == DCT_DCT);
  (void)tx_type;
  get_eobx_eoby_scan_default(&eobx, &eoby, tx_size, eob);
  const int8_t *shift = av1_inv_txfm_shift_ls[tx_size];
  const int txfm_size_col = tx_size_wide[tx_size];
  const int txfm_size_row = tx_size_high[tx_size];
  const int rect_type = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
  const int buf_size_w_div8 = txfm_size_col >> 3;
  const int buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
  const int buf_size_nonzero_w = (eobx + 8) >> 3 << 3;
  const int input_stride = is_64 ? AOMMIN(32, txfm_size_row) : txfm_size_row;
  const int fun_idx_x = lowbd_txfm_all_1d_zeros_idx[eobx];
  const int fun_idx_y = lowbd_txfm_all_1d_zeros_idx[eoby];
  int temp_b = 0;

  assert(buf_size_w_div8 >= 1 && buf_size_nonzero_h_div8 >= 1);
  if (!is_64) {
    assert(txfm_size_col <= 32 && txfm_size_row <= 32);
  } else {
    assert(txfm_size_col >= 16 && txfm_size_row >= 16);
  }

  for (int i = 0; i < buf_size_nonzero_h_div8; ++i) {
    load_buffer_32bit_to_16bit_neon(input, input_stride, cur_a,
                                    buf_size_nonzero_w);
    input += 8;
    if (abs(rect_type) == 1) {
      round_shift_for_rect(cur_a, cur_a, buf_size_nonzero_w);
    }
    if (is_64) {
      lowbd_apply_idct_1d_ge16_neon(cur_a, txfm_size_col, fun_idx_x);
    } else {
      lowbd_apply_idct_1d_le32_neon(cur_a, txfm_size_col, fun_idx_x);
    }
    round_shift_array_16_neon(cur_a, txfm_size_col, -shift[0]);
    for (int j = 0; j < buf_size_w_div8; ++j) {
      transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * j]);
    }
    temp_b += 8;
  }
  for (int j = 0; j < buf_size_w_div8; ++j) {
    if (is_64) {
      lowbd_apply_idct_1d_ge16_neon(&b[j * txfm_size_row], txfm_size_row,
                                    fun_idx_y);
    } else {
      lowbd_apply_idct_1d_le32_neon(&b[j * txfm_size_row], txfm_size_row,
                                    fun_idx_y);
    }
    round_shift_array_16_neon(&b[j * txfm_size_row], txfm_size_row, -shift[1]);
  }
  if (is_64 || txfm_size_col >= 16) {
    for (int i = 0; i < (txfm_size_col >> 4); ++i) {
      lowbd_add_flip_buffer_16xn_neon(
          &b[i * txfm_size_row * 2], output + 16 * i, stride, 0, txfm_size_row);
    }
  } else {
    lowbd_add_flip_buffer_8xn_neon(b, output, stride, 0, txfm_size_row);
  }
}

// Keep 32-pt blocks out-of-line with a 2.5 KiB stack frame.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_no_identity_32_neon(
    const int32_t *input, uint8_t *output, int stride, TX_TYPE tx_type,
    TX_SIZE tx_size, int eob) {
  int16x8_t cur_a[32];
  int16x8_t b[128];
  lowbd_inv_txfm2d_add_no_identity_dct_neon(input, output, stride, tx_type,
                                            tx_size, eob, cur_a, b,
                                            /*is_64=*/false);
}

// Keep 64-pt blocks out-of-line so their 9.2 KiB stack frame stays isolated.
static AOM_NOINLINE void lowbd_inv_txfm2d_add_no_identity_64_neon(
    const int32_t *input, uint8_t *output, int stride, TX_TYPE tx_type,
    TX_SIZE tx_size, int eob) {
  int16x8_t cur_a[64];
  int16x8_t b[64 * 8];
  lowbd_inv_txfm2d_add_no_identity_dct_neon(input, output, stride, tx_type,
                                            tx_size, eob, cur_a, b,
                                            /*is_64=*/true);
}

static inline int16_t lowbd_inv_txfm_dc_coeff_neon(int32_t dc,
                                                   TX_SIZE tx_size) {
  const int8_t *shift = av1_inv_txfm_shift_ls[tx_size];
  const int txfm_size_col = tx_size_wide[tx_size];
  const int txfm_size_row = tx_size_high[tx_size];
  const int rect_type = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
  const int16_t cospi32 = (int16_t)cospi_arr(INV_COS_BIT)[32];
  int16x4_t v_dc = vdup_n_s16((int16_t)dc);
  if (abs(rect_type) == 1) {
    v_dc = vqrshrn_n_s32(vmull_n_s16(v_dc, (int16_t)NewInvSqrt2),
                         (int32_t)NewSqrt2Bits);
  }
  v_dc = vrshrn_n_s32(vmull_n_s16(v_dc, cospi32), INV_COS_BIT);
  int16x8_t v_dc8 = vcombine_s16(v_dc, v_dc);
  if (shift[0]) {
    v_dc8 = vrshlq_s16(v_dc8, vdupq_n_s16(shift[0]));
  }
  v_dc = vrshrn_n_s32(vmull_n_s16(vget_low_s16(v_dc8), cospi32), INV_COS_BIT);
  v_dc8 = vcombine_s16(v_dc, v_dc);
  if (shift[1]) {
    v_dc8 = vrshlq_s16(v_dc8, vdupq_n_s16(shift[1]));
  }
  return vgetq_lane_s16(v_dc8, 0);
}

static void lowbd_inv_txfm2d_add_dc_only_neon(int32_t dc, uint8_t *output,
                                              int stride, TX_SIZE tx_size) {
  const int16x8_t v_dc = vdupq_n_s16(lowbd_inv_txfm_dc_coeff_neon(dc, tx_size));
  const int width = tx_size_wide[tx_size];
  int height = tx_size_high[tx_size];
  assert(height >= 8 && (height & 7) == 0);
  if (width == 8) {
    do {
      const int16x8_t p = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(output)));
      vst1_u8(output, vqmovun_s16(vaddq_s16(p, v_dc)));
      output += stride;
    } while (--height != 0);
  } else {
    assert(width >= 16 && (width & 15) == 0);
    do {
      int c = 0;
      do {
        const uint8x16_t p = vld1q_u8(output + c);
        vst1q_u8(output + c, lowbd_get_recon_16x16_neon(p, v_dc, v_dc));
        c += 16;
      } while (c != width);
      output += stride;
    } while (--height != 0);
  }
}

// All six callees below are AOM_NOINLINE with isolated stack frames, so this
// dispatcher needs no stack arrays or AOM_NOINLINE trampoline of its own.
static void lowbd_inv_txfm2d_add_universe_neon(const int32_t *input,
                                               uint8_t *output, int stride,
                                               TX_TYPE tx_type, TX_SIZE tx_size,
                                               int eob) {
  switch (tx_type) {
    case IDTX:
      lowbd_inv_txfm2d_add_idtx_neon(input, output, stride, tx_size, eob);
      break;

    case H_DCT:
    case H_ADST:
    case H_FLIPADST:
      lowbd_inv_txfm2d_add_v_identity_neon(input, output, stride, tx_type,
                                           tx_size, eob);
      break;

    case V_DCT:
    case V_ADST:
    case V_FLIPADST:
      lowbd_inv_txfm2d_add_h_identity_neon(input, output, stride, tx_type,
                                           tx_size, eob);
      break;

    default: {
      const int max_dim = AOMMAX(tx_size_wide[tx_size], tx_size_high[tx_size]);
      if (max_dim <= 16) {
        lowbd_inv_txfm2d_add_no_identity_16_neon(input, output, stride, tx_type,
                                                 tx_size, eob);
      } else if (max_dim <= 32) {
        lowbd_inv_txfm2d_add_no_identity_32_neon(input, output, stride, tx_type,
                                                 tx_size, eob);
      } else {
        lowbd_inv_txfm2d_add_no_identity_64_neon(input, output, stride, tx_type,
                                                 tx_size, eob);
      }
      break;
    }
  }
}

void av1_lowbd_inv_txfm2d_add_neon(const int32_t *input, uint8_t *output,
                                   int stride, TX_TYPE tx_type, TX_SIZE tx_size,
                                   int eob) {
  switch (tx_size) {
    case TX_4X4:
      lowbd_inv_txfm2d_add_4x4_neon(input, output, stride, tx_type, eob);
      break;

    case TX_4X8:
      if (eob == 1 && tx_type == DCT_DCT) {
        lowbd_inv_txfm_dc_only_4xn_neon(output, stride,
                                        lowbd_dc_only_rect1_val(input[0]), 8);
      } else {
        lowbd_inv_txfm2d_add_4x8_neon(input, output, stride, tx_type);
      }
      break;

    case TX_8X4:
      if (eob == 1 && tx_type == DCT_DCT) {
        lowbd_inv_txfm_dc_only_8x4_neon(output, stride,
                                        lowbd_dc_only_rect1_val(input[0]));
      } else {
        lowbd_inv_txfm2d_add_8x4_neon(input, output, stride, tx_type);
      }
      break;

    case TX_4X16:
      if (eob == 1 && tx_type == DCT_DCT) {
        lowbd_inv_txfm_dc_only_4xn_neon(output, stride,
                                        lowbd_dc_only_rect2_val(input[0]), 16);
      } else {
        lowbd_inv_txfm2d_add_4x16_neon(input, output, stride, tx_type);
      }
      break;

    case TX_16X4:
      if (eob == 1 && tx_type == DCT_DCT) {
        lowbd_inv_txfm_dc_only_16x4_neon(output, stride,
                                         lowbd_dc_only_rect2_val(input[0]));
      } else {
        lowbd_inv_txfm2d_add_16x4_neon(input, output, stride, tx_type);
      }
      break;

    case TX_8X8:
      if (tx_type != DCT_DCT) {
        lowbd_inv_txfm2d_add_8x8_non_dct_neon(input, output, stride, tx_type,
                                              eob);
      } else if (eob == 1) {
        lowbd_inv_txfm2d_add_dc_only_neon(input[0], output, stride, tx_size);
      } else {
        lowbd_inv_txfm2d_add_8x8_dct_neon(input, output, stride);
      }
      break;

    default:
      if (eob == 1 && tx_type == DCT_DCT) {
        lowbd_inv_txfm2d_add_dc_only_neon(input[0], output, stride, tx_size);
      } else {
        lowbd_inv_txfm2d_add_universe_neon(input, output, stride, tx_type,
                                           tx_size, eob);
      }
      break;
  }
}
void av1_inv_txfm_add_neon(const tran_low_t *dqcoeff, uint8_t *dst, int stride,
                           const TxfmParam *txfm_param) {
  if (!txfm_param->lossless) {
    // TODO(bug 528050364): Remove the C fallback after issues with
    // arm-linux-gnueabi-gcc-14+ are addressed.
#if defined(__GNUC__) && __GNUC__ >= 14 && defined(__ARM_ARCH) && __ARM_ARCH < 7
    av1_inv_txfm_add_c(dqcoeff, dst, stride, txfm_param);
#else
    const TX_TYPE tx_type = txfm_param->tx_type;
    av1_lowbd_inv_txfm2d_add_neon(dqcoeff, dst, stride, tx_type,
                                  txfm_param->tx_size, txfm_param->eob);
#endif
  } else {
    av1_inv_txfm_add_c(dqcoeff, dst, stride, txfm_param);
  }
}
