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

#include <arm_neon.h>
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/transpose_neon.h"
#include "aom_dsp/txfm_common.h"
#include "aom_ports/mem.h"
#include "av1/common/av1_txfm.h"
#include "av1/encoder/av1_fwd_txfm1d_cfg.h"
#include "config/aom_config.h"
#include "config/av1_rtcd.h"
#include "shift_neon.h"
#include "txfm_neon.h"

#define TXFM_COS_BIT_MAX 13

// A note on butterfly helper naming:
//
// butterfly_[input_ty]_[acc_ty]_[input_num]_[weight_num]_[weight_neg]_neon
// e.g. butterfly_s32_s32_x4_0231_neon
//                |   |   |  ^ Weights are applied as indices 0, 2, 3, 1
//                |   |   |    (see more detail below)
//                |   |   ^ (int32)x4 input/output parameters
//                |   ^ 32-bit accumulators internally
//                ^ 32-bit input/output parameters
//
// Weights are stored as 4-tuples in Q2.13 format as (w0, 1-w0, -w0, w0-1) to
// avoid needing separate negation instructions. This is represented in the
// helper naming by referring to the lane index in the loaded tuple that each
// multiply is performed with:
//
//        in0  in1
//      /----------
// out0 |  w0   w1   ==>  out0 = in0 * w0 + in1 * w1
// out1 |  w2   w3   ==>  out1 = in0 * w2 + in1 * w3
//
// So for indices 0331 from the earlier example, we end up with:
//
//          in0       in1
//      /------------------
// out0 | (lane 0) (lane 2)   ==>  out0 = in0 *   w0   + in1 *  -w0
// out1 | (lane 3) (lane 1)   ==>  out1 = in0 * (w0-1) + in1 * (1-w0)

static AOM_FORCE_INLINE void butterfly_s32_s32_x4_0112_neon(
    const int16x4_t w0101_s16, const int32x4_t in0, const int32x4_t in1,
    int32x4_t *out0, int32x4_t *out1) {
  int32x4_t w0101 = vmovl_s16(w0101_s16);
  int32x4_t o0 = vmulq_lane_s32(in0, vget_low_s32(w0101), 0);
  o0 = vmlaq_lane_s32(o0, in1, vget_low_s32(w0101), 1);
  int32x4_t o1 = vmulq_lane_s32(in0, vget_low_s32(w0101), 1);
  o1 = vmlaq_lane_s32(o1, in1, vget_high_s32(w0101), 0);
  *out0 = vrshrq_n_s32(o0, TXFM_COS_BIT_MAX);
  *out1 = vrshrq_n_s32(o1, TXFM_COS_BIT_MAX);
}

// Single-output butterfly helpers used by 64-point DCTs to drop discarded
// high bands.
static AOM_FORCE_INLINE int32x4_t butterfly_s32_s32_x4_0112_out0_neon(
    const int16x4_t w0101_s16, const int32x4_t in0, const int32x4_t in1) {
  const int32x4_t w0101 = vmovl_s16(w0101_s16);
  int32x4_t o0 = vmulq_lane_s32(in0, vget_low_s32(w0101), 0);
  o0 = vmlaq_lane_s32(o0, in1, vget_low_s32(w0101), 1);
  return vrshrq_n_s32(o0, TXFM_COS_BIT_MAX);
}

static AOM_FORCE_INLINE int32x4_t butterfly_s32_s32_x4_1003_out1_neon(
    const int16x4_t w0101_s16, const int32x4_t in0, const int32x4_t in1) {
  const int32x4_t w0101 = vmovl_s16(w0101_s16);
  int32x4_t o1 = vmulq_lane_s32(in0, vget_low_s32(w0101), 0);
  o1 = vmlaq_lane_s32(o1, in1, vget_high_s32(w0101), 1);
  return vrshrq_n_s32(o1, TXFM_COS_BIT_MAX);
}

static AOM_FORCE_INLINE void butterfly_s32_s32_x4_0332_neon(
    const int16x4_t w0101_s16, const int32x4_t in0, const int32x4_t in1,
    int32x4_t *out0, int32x4_t *out1) {
  int32x4_t w0101 = vmovl_s16(w0101_s16);
  int32x4_t o0 = vmulq_lane_s32(in0, vget_low_s32(w0101), 0);
  o0 = vmlaq_lane_s32(o0, in1, vget_high_s32(w0101), 1);
  int32x4_t o1 = vmulq_lane_s32(in0, vget_high_s32(w0101), 1);
  o1 = vmlaq_lane_s32(o1, in1, vget_high_s32(w0101), 0);
  *out0 = vrshrq_n_s32(o0, TXFM_COS_BIT_MAX);
  *out1 = vrshrq_n_s32(o1, TXFM_COS_BIT_MAX);
}

static AOM_FORCE_INLINE void butterfly_s32_s32_x4_1003_neon(
    const int16x4_t w0101_s16, const int32x4_t in0, const int32x4_t in1,
    int32x4_t *out0, int32x4_t *out1) {
  int32x4_t w0101 = vmovl_s16(w0101_s16);
  int32x4_t o0 = vmulq_lane_s32(in0, vget_low_s32(w0101), 1);
  o0 = vmlaq_lane_s32(o0, in1, vget_low_s32(w0101), 0);
  int32x4_t o1 = vmulq_lane_s32(in0, vget_low_s32(w0101), 0);
  o1 = vmlaq_lane_s32(o1, in1, vget_high_s32(w0101), 1);
  *out0 = vrshrq_n_s32(o0, TXFM_COS_BIT_MAX);
  *out1 = vrshrq_n_s32(o1, TXFM_COS_BIT_MAX);
}

static AOM_FORCE_INLINE void butterfly_s32_s32_x4_1223_neon(
    const int16x4_t w0101_s16, const int32x4_t in0, const int32x4_t in1,
    int32x4_t *out0, int32x4_t *out1) {
  int32x4_t w0101 = vmovl_s16(w0101_s16);
  int32x4_t o0 = vmulq_lane_s32(in0, vget_low_s32(w0101), 1);
  o0 = vmlaq_lane_s32(o0, in1, vget_high_s32(w0101), 0);
  int32x4_t o1 = vmulq_lane_s32(in0, vget_high_s32(w0101), 0);
  o1 = vmlaq_lane_s32(o1, in1, vget_high_s32(w0101), 1);
  *out0 = vrshrq_n_s32(o0, TXFM_COS_BIT_MAX);
  *out1 = vrshrq_n_s32(o1, TXFM_COS_BIT_MAX);
}

#define butterfly_s16_s32_x4_neon(wvec, lane0, lane1, lane2, lane3, in0, in1, \
                                  out0, out1)                                 \
  do {                                                                        \
    int32x4_t u0 = vmull_lane_s16(in0, wvec, lane0);                          \
    u0 = vmlal_lane_s16(u0, in1, wvec, lane1);                                \
    int32x4_t v0 = vmull_lane_s16(in0, wvec, lane2);                          \
    v0 = vmlal_lane_s16(v0, in1, wvec, lane3);                                \
    *out0 = vqrshrn_n_s32(u0, TXFM_COS_BIT_MAX);                              \
    *out1 = vqrshrn_n_s32(v0, TXFM_COS_BIT_MAX);                              \
  } while (0)

static AOM_FORCE_INLINE void butterfly_s16_s32_x4_0112_neon(
    const int16x4_t w0101, const int16x4_t in0, const int16x4_t in1,
    int16x4_t *out0, int16x4_t *out1) {
  butterfly_s16_s32_x4_neon(w0101, 0, 1, 1, 2, in0, in1, out0, out1);
}

static AOM_FORCE_INLINE void butterfly_s16_s32_x4_0332_neon(
    const int16x4_t w0101, const int16x4_t in0, const int16x4_t in1,
    int16x4_t *out0, int16x4_t *out1) {
  butterfly_s16_s32_x4_neon(w0101, 0, 3, 3, 2, in0, in1, out0, out1);
}

static AOM_FORCE_INLINE void butterfly_s16_s32_x4_1003_neon(
    const int16x4_t w0101, const int16x4_t in0, const int16x4_t in1,
    int16x4_t *out0, int16x4_t *out1) {
  butterfly_s16_s32_x4_neon(w0101, 1, 0, 0, 3, in0, in1, out0, out1);
}

static AOM_FORCE_INLINE void butterfly_s16_s32_x4_1223_neon(
    const int16x4_t w0101, const int16x4_t in0, const int16x4_t in1,
    int16x4_t *out0, int16x4_t *out1) {
  butterfly_s16_s32_x4_neon(w0101, 1, 2, 2, 3, in0, in1, out0, out1);
}

#define butterfly_s16_s32_x8_neon(wvec, lane0, lane1, lane2, lane3, in0, in1, \
                                  out0, out1)                                 \
  do {                                                                        \
    int32x4_t u0 = vmull_lane_s16(vget_low_s16(in0), wvec, lane0);            \
    u0 = vmlal_lane_s16(u0, vget_low_s16(in1), wvec, lane1);                  \
    int32x4_t u1 = vmull_lane_s16(vget_high_s16(in0), wvec, lane0);           \
    u1 = vmlal_lane_s16(u1, vget_high_s16(in1), wvec, lane1);                 \
    int32x4_t v0 = vmull_lane_s16(vget_low_s16(in0), wvec, lane2);            \
    v0 = vmlal_lane_s16(v0, vget_low_s16(in1), wvec, lane3);                  \
    int32x4_t v1 = vmull_lane_s16(vget_high_s16(in0), wvec, lane2);           \
    v1 = vmlal_lane_s16(v1, vget_high_s16(in1), wvec, lane3);                 \
    const int16x4_t c0 = vrshrn_n_s32(u0, TXFM_COS_BIT_MAX);                  \
    const int16x4_t c1 = vrshrn_n_s32(u1, TXFM_COS_BIT_MAX);                  \
    const int16x4_t d0 = vrshrn_n_s32(v0, TXFM_COS_BIT_MAX);                  \
    const int16x4_t d1 = vrshrn_n_s32(v1, TXFM_COS_BIT_MAX);                  \
    *out0 = vcombine_s16(c0, c1);                                             \
    *out1 = vcombine_s16(d0, d1);                                             \
  } while (0)

static AOM_FORCE_INLINE void butterfly_s16_s32_x8_0112_neon(
    const int16x4_t w0101, const int16x8_t in0, const int16x8_t in1,
    int16x8_t *out0, int16x8_t *out1) {
  butterfly_s16_s32_x8_neon(w0101, 0, 1, 1, 2, in0, in1, out0, out1);
}

static AOM_FORCE_INLINE void butterfly_s16_s32_x8_0332_neon(
    const int16x4_t w0101, const int16x8_t in0, const int16x8_t in1,
    int16x8_t *out0, int16x8_t *out1) {
  butterfly_s16_s32_x8_neon(w0101, 0, 3, 3, 2, in0, in1, out0, out1);
}

static AOM_FORCE_INLINE void butterfly_s16_s32_x8_1003_neon(
    const int16x4_t w0101, const int16x8_t in0, const int16x8_t in1,
    int16x8_t *out0, int16x8_t *out1) {
  butterfly_s16_s32_x8_neon(w0101, 1, 0, 0, 3, in0, in1, out0, out1);
}

static AOM_FORCE_INLINE void butterfly_s16_s32_x8_1223_neon(
    const int16x4_t w0101, const int16x8_t in0, const int16x8_t in1,
    int16x8_t *out0, int16x8_t *out1) {
  butterfly_s16_s32_x8_neon(w0101, 1, 2, 2, 3, in0, in1, out0, out1);
}

// Single-output s16->s32 butterfly helpers matching the s32 variant above.
static AOM_FORCE_INLINE int16x8_t butterfly_s16_s32_x8_0112_out0_neon(
    const int16x4_t w0101, const int16x8_t in0, const int16x8_t in1) {
  int32x4_t u0 = vmull_lane_s16(vget_low_s16(in0), w0101, 0);
  u0 = vmlal_lane_s16(u0, vget_low_s16(in1), w0101, 1);
  int32x4_t u1 = vmull_lane_s16(vget_high_s16(in0), w0101, 0);
  u1 = vmlal_lane_s16(u1, vget_high_s16(in1), w0101, 1);
  return vcombine_s16(vrshrn_n_s32(u0, TXFM_COS_BIT_MAX),
                      vrshrn_n_s32(u1, TXFM_COS_BIT_MAX));
}

static AOM_FORCE_INLINE int16x8_t butterfly_s16_s32_x8_1003_out1_neon(
    const int16x4_t w0101, const int16x8_t in0, const int16x8_t in1) {
  int32x4_t v0 = vmull_lane_s16(vget_low_s16(in0), w0101, 0);
  v0 = vmlal_lane_s16(v0, vget_low_s16(in1), w0101, 3);
  int32x4_t v1 = vmull_lane_s16(vget_high_s16(in0), w0101, 0);
  v1 = vmlal_lane_s16(v1, vget_high_s16(in1), w0101, 3);
  return vcombine_s16(vrshrn_n_s32(v0, TXFM_COS_BIT_MAX),
                      vrshrn_n_s32(v1, TXFM_COS_BIT_MAX));
}

static AOM_FORCE_INLINE int16_t cospi32_x4_val(int cos_bit) {
  assert(cos_bit >= 10 && cos_bit <= TXFM_COS_BIT_MAX);
  const int16_t w4 =
      (int16_t)(cos_bit == TXFM_COS_BIT_MAX ? 5793 * 4 : 5792 * 4);
  assert(w4 == (int16_t)(cospi_arr_q13(cos_bit)[0] * 4));
  return w4;
}

#ifndef NDEBUG
static inline void assert_cospi32_x4_in_range(const int16x4_t in0,
                                              const int16x4_t in1) {
  const int16x4_t wrap =
      vorr_s16(veor_s16(vadd_s16(in0, in1), vqadd_s16(in0, in1)),
               veor_s16(vsub_s16(in0, in1), vqsub_s16(in0, in1)));
  assert(vget_lane_u64(vreinterpret_u64_s16(wrap), 0) == 0);
}

static inline void assert_cospi32_x8_in_range(const int16x8_t in0,
                                              const int16x8_t in1) {
  const int16x8_t wrap =
      vorrq_s16(veorq_s16(vaddq_s16(in0, in1), vqaddq_s16(in0, in1)),
                veorq_s16(vsubq_s16(in0, in1), vqsubq_s16(in0, in1)));
  const int16x4_t folded = vorr_s16(vget_low_s16(wrap), vget_high_s16(wrap));
  assert(vget_lane_u64(vreinterpret_u64_s16(folded), 0) == 0);
}
#else
#define assert_cospi32_x4_in_range(in0, in1) ((void)0)
#define assert_cospi32_x8_in_range(in0, in1) ((void)0)
#endif  // NDEBUG

// vqrdmulh(x, +/-4 * c) == vrshrn(x * (+/-c), 13) for every int16_t x, matching
// butterfly_s16_s32_*_{0112,0332} provided (in0 +/- in1) does not wrap int16_t.
// Inputs are 8-bit residuals (|x| <= 255); the tightest safe site is
// fdct8x32 column DC: 32 * (255 << 2) = 32640 <= INT16_MAX.
static AOM_FORCE_INLINE void butterfly_cospi32_x4_0112_neon(const int16x4_t vw4,
                                                            const int16x4_t in0,
                                                            const int16x4_t in1,
                                                            int16x4_t *out0,
                                                            int16x4_t *out1) {
  assert_cospi32_x4_in_range(in0, in1);
  *out0 = vqrdmulh_s16(vadd_s16(in0, in1), vw4);
  *out1 = vqrdmulh_s16(vsub_s16(in0, in1), vw4);
}

static AOM_FORCE_INLINE void butterfly_cospi32_x4_0332_neon(
    const int16x4_t vw4, const int16x4_t vnw4, const int16x4_t in0,
    const int16x4_t in1, int16x4_t *out0, int16x4_t *out1) {
  assert_cospi32_x4_in_range(in0, in1);
  *out0 = vqrdmulh_s16(vsub_s16(in0, in1), vw4);
  *out1 = vqrdmulh_s16(vadd_s16(in0, in1), vnw4);
}

static AOM_FORCE_INLINE void butterfly_cospi32_x8_0112_neon(const int16x8_t vw4,
                                                            const int16x8_t in0,
                                                            const int16x8_t in1,
                                                            int16x8_t *out0,
                                                            int16x8_t *out1) {
  assert_cospi32_x8_in_range(in0, in1);
  *out0 = vqrdmulhq_s16(vaddq_s16(in0, in1), vw4);
  *out1 = vqrdmulhq_s16(vsubq_s16(in0, in1), vw4);
}

static AOM_FORCE_INLINE void butterfly_cospi32_x8_0332_neon(
    const int16x8_t vw4, const int16x8_t vnw4, const int16x8_t in0,
    const int16x8_t in1, int16x8_t *out0, int16x8_t *out1) {
  assert_cospi32_x8_in_range(in0, in1);
  *out0 = vqrdmulhq_s16(vsubq_s16(in0, in1), vw4);
  *out1 = vqrdmulhq_s16(vaddq_s16(in0, in1), vnw4);
}

static AOM_FORCE_INLINE void flip_buf_4_neon(const int16x4_t *in,
                                             int16x4_t *out, int size) {
  for (int i = 0; i < size; ++i) {
    out[size - i - 1] = in[i];
  }
}

static AOM_FORCE_INLINE void flip_buf_8_neon(const int16x8_t *in,
                                             int16x8_t *out, int size) {
  for (int i = 0; i < size; ++i) {
    out[size - i - 1] = in[i];
  }
}

static AOM_FORCE_INLINE void flip_buf_4_inplace_neon(int16x4_t *buf, int size) {
  assert(size >= 2 && (size & 1) == 0);
  const int half = size >> 1;
  int i = 0;
  do {
    const int16x4_t tmp = buf[i];
    buf[i] = buf[size - 1 - i];
    buf[size - 1 - i] = tmp;
  } while (++i != half);
}

static AOM_FORCE_INLINE void flip_buf_8_inplace_neon(int16x8_t *buf, int size) {
  assert(size >= 2 && (size & 1) == 0);
  const int half = size >> 1;
  int i = 0;
  do {
    const int16x8_t tmp = buf[i];
    buf[i] = buf[size - 1 - i];
    buf[size - 1 - i] = tmp;
  } while (++i != half);
}

// Fuse 2-bit / 4-bit rounding shift with 8x8 transpose before 2D second pass.
static AOM_FORCE_INLINE void shift_right_2_round_transpose_8x8_neon(
    const int16x8_t *in, int16x8_t *out) {
  int16x8_t tmp[8];
  shift_right_2_round_s16_x8(in, tmp, 8);
  transpose_arrays_s16_8x8(tmp, out);
}

static AOM_FORCE_INLINE void shift_right_4_round_transpose_8x8_neon(
    const int16x8_t *in, int16x8_t *out) {
  int16x8_t tmp[8];
  shift_right_4_round_s16_x8(in, tmp, 8);
  transpose_arrays_s16_8x8(tmp, out);
}

static AOM_FORCE_INLINE void load_buffer_s16_x4(const int16_t *in,
                                                const int stride,
                                                int16x4_t *const out,
                                                const int out_size) {
  for (int i = 0; i < out_size; ++i) {
    out[i] = vld1_s16(in);
    in += stride;
  }
}

static AOM_FORCE_INLINE void load_buffer_s16_x8(const int16_t *in, int stride,
                                                int16x8_t *out, int out_size) {
  for (int i = 0; i < out_size; ++i) {
    out[i] = vld1q_s16(in + i * stride);
  }
}

static AOM_FORCE_INLINE void store_buffer_s16_x4(const int16x4_t *const in,
                                                 int32_t *const out,
                                                 const int stride,
                                                 const int out_size) {
  for (int i = 0; i < out_size; ++i) {
    vst1q_s32(out + i * stride, vmovl_s16(in[i]));
  }
}

static AOM_FORCE_INLINE void store_buffer_s16_x8(const int16x8_t *const in,
                                                 int32_t *const out,
                                                 const int stride,
                                                 const int out_size) {
  for (int i = 0; i < out_size; ++i) {
    vst1q_s32(out + i * stride + 0, vmovl_s16(vget_low_s16(in[i])));
    vst1q_s32(out + i * stride + 4, vmovl_s16(vget_high_s16(in[i])));
  }
}

// A note on naming:
//   round_shift_[sqrt2]_s16_s32_4x1_neon(...)
//                |      |   |     ^ 1 => a single vector
//                |      |   |       n => an array of vectors
//                |      |   |   ^ input/output vector element count
//                |      |   ^ output type
//                |      ^ input type
//                ^ multiplicand and shift identifier

static AOM_FORCE_INLINE int16x4_t
round_shift_sqrt2_s16_s16_4x1_neon(int16x4_t a) {
  return vqrshrn_n_s32(vmull_n_s16(a, NewSqrt2), NewSqrt2Bits);
}

static AOM_FORCE_INLINE int16x8_t
round_shift_sqrt2_s16_s16_8x1_neon(int16x8_t a) {
  return vcombine_s16(round_shift_sqrt2_s16_s16_4x1_neon(vget_low_s16(a)),
                      round_shift_sqrt2_s16_s16_4x1_neon(vget_high_s16(a)));
}

static AOM_FORCE_INLINE int16x4_t
round_shift_2sqrt2_s16_s16_4x1_neon(int16x4_t a) {
  return vqrshrn_n_s32(vmull_n_s16(a, 2 * NewSqrt2), NewSqrt2Bits);
}

static AOM_FORCE_INLINE int16x8_t
round_shift_2sqrt2_s16_s16_8x1_neon(int16x8_t a) {
  return vcombine_s16(round_shift_2sqrt2_s16_s16_4x1_neon(vget_low_s16(a)),
                      round_shift_2sqrt2_s16_s16_4x1_neon(vget_high_s16(a)));
}

static AOM_FORCE_INLINE int32x4_t
round_shift_sqrt2_s16_s32_4x1_neon(int16x4_t a) {
  return vrshrq_n_s32(vmull_n_s16(a, NewSqrt2), NewSqrt2Bits);
}

static AOM_FORCE_INLINE int32x4_t
round_shift_sqrt2_s32_s32_4x1_neon(int32x4_t a) {
  return vrshrq_n_s32(vmulq_n_s32(a, NewSqrt2), NewSqrt2Bits);
}

#define ROUND_SHIFT_SQRT_LOOP_HELPER(name, type0, type1, fn)                 \
  static AOM_FORCE_INLINE void name(const type0 *in, type1 *out, int size) { \
    for (int i = 0; i < size; ++i) {                                         \
      out[i] = fn(in[i]);                                                    \
    }                                                                        \
  }

ROUND_SHIFT_SQRT_LOOP_HELPER(round_shift_sqrt2_s16_s16_4xn_neon, int16x4_t,
                             int16x4_t, round_shift_sqrt2_s16_s16_4x1_neon)
ROUND_SHIFT_SQRT_LOOP_HELPER(round_shift_sqrt2_s16_s16_8xn_neon, int16x8_t,
                             int16x8_t, round_shift_sqrt2_s16_s16_8x1_neon)
ROUND_SHIFT_SQRT_LOOP_HELPER(round_shift_2sqrt2_s16_s16_4xn_neon, int16x4_t,
                             int16x4_t, round_shift_2sqrt2_s16_s16_4x1_neon)
ROUND_SHIFT_SQRT_LOOP_HELPER(round_shift_2sqrt2_s16_s16_8xn_neon, int16x8_t,
                             int16x8_t, round_shift_2sqrt2_s16_s16_8x1_neon)

static AOM_FORCE_INLINE void store_rect_buffer_s16_x4(const int16x4_t *const in,
                                                      int32_t *const out,
                                                      const int stride,
                                                      const int out_size) {
  for (int i = 0; i < out_size; ++i) {
    vst1q_s32(out + i * stride, round_shift_sqrt2_s16_s32_4x1_neon(in[i]));
  }
}

static AOM_FORCE_INLINE void store_rect_buffer_s16_x8(const int16x8_t *const in,
                                                      int32_t *const out,
                                                      const int stride,
                                                      const int out_size) {
  for (int i = 0; i < out_size; ++i) {
    vst1q_s32(out + i * stride + 0,
              round_shift_sqrt2_s16_s32_4x1_neon(vget_low_s16(in[i])));
    vst1q_s32(out + i * stride + 4,
              round_shift_sqrt2_s16_s32_4x1_neon(vget_high_s16(in[i])));
  }
}

static AOM_FORCE_INLINE void fadst4x4_neon(const int16x4_t *input,
                                           int16x4_t *output, int cos_bit) {
  int32x4_t u[6], v[6];
  const int16x4_t sinpi = vld1_s16(sinpi_arr_q13(cos_bit));
  const int16x4_t u01 = vqadd_s16(input[0], input[1]);

  v[5] = vmull_lane_s16(input[2], sinpi, 2);
  v[0] = vmull_lane_s16(input[1], sinpi, 1);
  v[0] = vmlal_lane_s16(v[0], input[0], sinpi, 0);
  v[1] = vmlal_lane_s16(v[5], input[3], sinpi, 3);
  v[2] = vmull_lane_s16(u01, sinpi, 2);
  v[3] = vmull_lane_s16(input[0], sinpi, 3);
  v[3] = vmlsl_lane_s16(v[3], input[1], sinpi, 0);
  v[4] = vmlsl_lane_s16(v[5], input[3], sinpi, 1);

  u[0] = vaddq_s32(v[0], v[1]);
  u[1] = vmlsl_lane_s16(v[2], input[3], sinpi, 2);
  u[2] = vsubq_s32(v[3], v[4]);
  u[3] = vsubq_s32(u[2], u[0]);
  u[3] = vmlaq_n_s32(u[3], v[5], 3);

  output[0] = vrshrn_n_s32(u[0], TXFM_COS_BIT_MAX);
  output[1] = vrshrn_n_s32(u[1], TXFM_COS_BIT_MAX);
  output[2] = vrshrn_n_s32(u[2], TXFM_COS_BIT_MAX);
  output[3] = vrshrn_n_s32(u[3], TXFM_COS_BIT_MAX);
}

static AOM_FORCE_INLINE void fadst4x8_neon(const int16x4_t *input,
                                           int16x4_t *output, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16_t w4 = cospi32_x4_val(cos_bit);
  const int16x4_t vw4 = vdup_n_s16(w4);
  const int16x4_t vnw4 = vdup_n_s16((int16_t)-w4);

  // stage 1-2
  int16x4_t x2[8];
  butterfly_cospi32_x4_0332_neon(vw4, vnw4, input[4], input[3], &x2[2], &x2[3]);
  butterfly_cospi32_x4_0112_neon(vw4, input[2], input[5], &x2[7], &x2[6]);

  // stage 3
  int16x4_t x3[8];
  x3[0] = vqadd_s16(input[0], x2[2]);
  x3[1] = vqsub_s16(x2[3], input[7]);
  x3[2] = vqsub_s16(input[0], x2[2]);
  x3[3] = vqadd_s16(input[7], x2[3]);
  x3[4] = vqsub_s16(x2[6], input[1]);
  x3[5] = vqadd_s16(input[6], x2[7]);
  x3[6] = vqadd_s16(input[1], x2[6]);
  x3[7] = vqsub_s16(input[6], x2[7]);

  // stage 4
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  int16x4_t x4[8];
  butterfly_s16_s32_x4_0112_neon(cospi16, x3[4], x3[5], &x4[4], &x4[5]);
  butterfly_s16_s32_x4_0112_neon(cospi16, x3[7], x3[6], &x4[6], &x4[7]);

  // stage 5
  int16x4_t x5[8];
  x5[0] = vqadd_s16(x3[0], x4[4]);
  x5[1] = vqadd_s16(x3[1], x4[5]);
  x5[2] = vqadd_s16(x3[2], x4[6]);
  x5[3] = vqsub_s16(x4[7], x3[3]);
  x5[4] = vqsub_s16(x3[0], x4[4]);
  x5[5] = vqsub_s16(x3[1], x4[5]);
  x5[6] = vqsub_s16(x3[2], x4[6]);
  x5[7] = vqadd_s16(x3[3], x4[7]);

  // stage 6-7
  const int16x8_t cospi4_12 = vld1q_s16(&cospi[4 * 4]);
  const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
  const int16x4_t cospi4 = vget_low_s16(cospi4_12);
  const int16x4_t cospi12 = vget_high_s16(cospi4_12);
  const int16x4_t cospi20 = vget_low_s16(cospi20_28);
  const int16x4_t cospi28 = vget_high_s16(cospi20_28);
  butterfly_s16_s32_x4_0112_neon(cospi4, x5[0], x5[1], &output[7], &output[0]);
  butterfly_s16_s32_x4_0112_neon(cospi20, x5[2], x5[3], &output[5], &output[2]);
  butterfly_s16_s32_x4_1003_neon(cospi28, x5[4], x5[5], &output[3], &output[4]);
  butterfly_s16_s32_x4_0112_neon(cospi12, x5[6], x5[7], &output[6], &output[1]);
}

static AOM_FORCE_INLINE void fadst8x4_neon(const int16x8_t *input,
                                           int16x8_t *output, int cos_bit) {
  int32x4_t u_lo[4], u_hi[4];
  const int16x4_t sinpi = vld1_s16(sinpi_arr_q13(cos_bit));
  const int16x8_t u01 = vqaddq_s16(input[0], input[1]);

  u_lo[0] = vmull_lane_s16(vget_low_s16(input[1]), sinpi, 1);
  u_hi[0] = vmull_lane_s16(vget_high_s16(input[1]), sinpi, 1);

  u_lo[0] = vmlal_lane_s16(u_lo[0], vget_low_s16(input[0]), sinpi, 0);
  u_hi[0] = vmlal_lane_s16(u_hi[0], vget_high_s16(input[0]), sinpi, 0);

  u_lo[0] = vmlal_lane_s16(u_lo[0], vget_low_s16(input[3]), sinpi, 3);
  u_hi[0] = vmlal_lane_s16(u_hi[0], vget_high_s16(input[3]), sinpi, 3);

  u_lo[0] = vmlal_lane_s16(u_lo[0], vget_low_s16(input[2]), sinpi, 2);
  u_hi[0] = vmlal_lane_s16(u_hi[0], vget_high_s16(input[2]), sinpi, 2);

  u_lo[1] = vmull_lane_s16(vget_low_s16(u01), sinpi, 2);
  u_hi[1] = vmull_lane_s16(vget_high_s16(u01), sinpi, 2);

  u_lo[2] = vmull_lane_s16(vget_low_s16(input[0]), sinpi, 3);
  u_hi[2] = vmull_lane_s16(vget_high_s16(input[0]), sinpi, 3);

  u_lo[2] = vmlsl_lane_s16(u_lo[2], vget_low_s16(input[1]), sinpi, 0);
  u_hi[2] = vmlsl_lane_s16(u_hi[2], vget_high_s16(input[1]), sinpi, 0);

  u_lo[2] = vmlal_lane_s16(u_lo[2], vget_low_s16(input[3]), sinpi, 1);
  u_hi[2] = vmlal_lane_s16(u_hi[2], vget_high_s16(input[3]), sinpi, 1);

  u_lo[2] = vmlsl_lane_s16(u_lo[2], vget_low_s16(input[2]), sinpi, 2);
  u_hi[2] = vmlsl_lane_s16(u_hi[2], vget_high_s16(input[2]), sinpi, 2);

  u_lo[1] = vmlsl_lane_s16(u_lo[1], vget_low_s16(input[3]), sinpi, 2);
  u_hi[1] = vmlsl_lane_s16(u_hi[1], vget_high_s16(input[3]), sinpi, 2);

  u_lo[3] = vsubq_s32(u_lo[2], u_lo[0]);
  u_hi[3] = vsubq_s32(u_hi[2], u_hi[0]);

  const int16x4_t sinpix3 = vmul_n_s16(sinpi, 3);
  u_lo[3] = vmlal_lane_s16(u_lo[3], vget_low_s16(input[2]), sinpix3, 2);
  u_hi[3] = vmlal_lane_s16(u_hi[3], vget_high_s16(input[2]), sinpix3, 2);

  output[0] = vcombine_s16(vrshrn_n_s32(u_lo[0], TXFM_COS_BIT_MAX),
                           vrshrn_n_s32(u_hi[0], TXFM_COS_BIT_MAX));
  output[1] = vcombine_s16(vrshrn_n_s32(u_lo[1], TXFM_COS_BIT_MAX),
                           vrshrn_n_s32(u_hi[1], TXFM_COS_BIT_MAX));
  output[2] = vcombine_s16(vrshrn_n_s32(u_lo[2], TXFM_COS_BIT_MAX),
                           vrshrn_n_s32(u_hi[2], TXFM_COS_BIT_MAX));
  output[3] = vcombine_s16(vrshrn_n_s32(u_lo[3], TXFM_COS_BIT_MAX),
                           vrshrn_n_s32(u_hi[3], TXFM_COS_BIT_MAX));
}

static AOM_FORCE_INLINE void fdct4x4_neon(const int16x4_t *input,
                                          int16x4_t *output, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  const int16x4_t vw4 = vdup_n_s16(cospi32_x4_val(cos_bit));

  int16x4_t in12a = vadd_s16(input[1], input[2]);
  int16x4_t in12s = vsub_s16(input[1], input[2]);
  int16x4_t in03a = vadd_s16(input[0], input[3]);
  int16x4_t in03s = vsub_s16(input[0], input[3]);

  int32x4_t u2 = vmull_lane_s16(in12s, cospi16, 1);
  u2 = vmlal_lane_s16(u2, in03s, cospi16, 0);
  int32x4_t u3 = vmull_lane_s16(in03s, cospi16, 1);
  u3 = vmlsl_lane_s16(u3, in12s, cospi16, 0);

  butterfly_cospi32_x4_0112_neon(vw4, in03a, in12a, &output[0], &output[2]);
  output[1] = vrshrn_n_s32(u2, TXFM_COS_BIT_MAX);
  output[3] = vrshrn_n_s32(u3, TXFM_COS_BIT_MAX);
}

// Butterfly pre-processing:
// e.g. n=4:
//   out[0] = in[0] + in[3]
//   out[1] = in[1] + in[2]
//   out[2] = in[1] - in[2]
//   out[3] = in[0] - in[3]

static AOM_FORCE_INLINE void butterfly_dct_pre_s16_x4(const int16x4_t *input,
                                                      int16x4_t *output,
                                                      int n) {
  for (int i = 0; i < n / 2; ++i) {
    output[i] = vqadd_s16(input[i], input[n - i - 1]);
  }
  for (int i = 0; i < n / 2; ++i) {
    output[n / 2 + i] = vqsub_s16(input[n / 2 - i - 1], input[n / 2 + i]);
  }
}

static AOM_FORCE_INLINE void butterfly_dct_pre_s16_x8(const int16x8_t *input,
                                                      int16x8_t *output,
                                                      int n) {
  for (int i = 0; i < n / 2; ++i) {
    output[i] = vqaddq_s16(input[i], input[n - i - 1]);
  }
  for (int i = 0; i < n / 2; ++i) {
    output[n / 2 + i] = vqsubq_s16(input[n / 2 - i - 1], input[n / 2 + i]);
  }
}

// Fuse strided load and stage-1 pre-butterfly into out[0..n-1].
static AOM_FORCE_INLINE void load_and_butterfly_dct_pre_s16_x8(
    const int16_t *in, int stride, int16x8_t *out, int n) {
  assert(n >= 2 && (n & 1) == 0);
  const int half = n >> 1;
  int i = 0;
  do {
    const int16x8_t a = vld1q_s16(in + (ptrdiff_t)i * stride);
    const int16x8_t b = vld1q_s16(in + (ptrdiff_t)(n - 1 - i) * stride);
    out[i] = vqaddq_s16(a, b);
    out[n - 1 - i] = vqsubq_s16(a, b);
  } while (++i != half);
}

// In-place butterfly pre/post steps to avoid separate stage buffer arrays.
static AOM_FORCE_INLINE void butterfly_dct_pre_inplace_s16_x8(int16x8_t *buf,
                                                              int n) {
  assert(n >= 2 && (n & 1) == 0);
  const int half = n >> 1;
  int i = 0;
  do {
    const int16x8_t a = buf[i];
    const int16x8_t b = buf[n - 1 - i];
    buf[i] = vqaddq_s16(a, b);
    buf[n - 1 - i] = vqsubq_s16(a, b);
  } while (++i != half);
}

static AOM_FORCE_INLINE void butterfly_dct_pre_inplace_s32_x4(int32x4_t *buf,
                                                              int n) {
  assert(n >= 2 && (n & 1) == 0);
  const int half = n >> 1;
  int i = 0;
  do {
    const int32x4_t a = buf[i];
    const int32x4_t b = buf[n - 1 - i];
    buf[i] = vqaddq_s32(a, b);
    buf[n - 1 - i] = vqsubq_s32(a, b);
  } while (++i != half);
}

// Equivalent to butterfly_dct_post(prev, cur, out, n) when buf[0..n/4) and
// buf[3n/4..n) hold the previous stage and buf[n/4..3n/4) holds the current
// stage.
static AOM_FORCE_INLINE void butterfly_dct_post_inplace_s16_x8(int16x8_t *buf,
                                                               int n) {
  assert(n >= 4 && (n & 3) == 0);
  const int quarter = n >> 2;
  int i = 0;
  do {
    const int16x8_t a = buf[i];
    const int16x8_t b = buf[(n >> 1) - 1 - i];
    buf[i] = vqaddq_s16(a, b);
    buf[(n >> 1) - 1 - i] = vqsubq_s16(a, b);
  } while (++i != quarter);
  i = 0;
  do {
    const int16x8_t c = buf[n - 1 - i];
    const int16x8_t d = buf[(n >> 1) + i];
    buf[(n >> 1) + i] = vqsubq_s16(c, d);
    buf[n - 1 - i] = vqaddq_s16(c, d);
  } while (++i != quarter);
}

static AOM_FORCE_INLINE void butterfly_dct_post_inplace_s32_x4(int32x4_t *buf,
                                                               int n) {
  assert(n >= 4 && (n & 3) == 0);
  const int quarter = n >> 2;
  int i = 0;
  do {
    const int32x4_t a = buf[i];
    const int32x4_t b = buf[(n >> 1) - 1 - i];
    buf[i] = vqaddq_s32(a, b);
    buf[(n >> 1) - 1 - i] = vqsubq_s32(a, b);
  } while (++i != quarter);
  i = 0;
  do {
    const int32x4_t c = buf[n - 1 - i];
    const int32x4_t d = buf[(n >> 1) + i];
    buf[(n >> 1) + i] = vqsubq_s32(c, d);
    buf[n - 1 - i] = vqaddq_s32(c, d);
  } while (++i != quarter);
}

// Butterfly post-processing:
// e.g. n=8:
//   out[0] = in0[0] + in1[3];
//   out[1] = in0[1] + in1[2];
//   out[2] = in0[1] - in1[2];
//   out[3] = in0[0] - in1[3];
//   out[4] = in0[7] - in1[4];
//   out[5] = in0[6] - in1[5];
//   out[6] = in0[6] + in1[5];
//   out[7] = in0[7] + in1[4];

static AOM_FORCE_INLINE void butterfly_dct_post_s16_x4(const int16x4_t *in0,
                                                       const int16x4_t *in1,
                                                       int16x4_t *output,
                                                       int n) {
  for (int i = 0; i < n / 4; ++i) {
    output[i] = vqadd_s16(in0[i], in1[n / 2 - i - 1]);
  }
  for (int i = 0; i < n / 4; ++i) {
    output[n / 4 + i] = vqsub_s16(in0[n / 4 - i - 1], in1[n / 4 + i]);
  }
  for (int i = 0; i < n / 4; ++i) {
    output[n / 2 + i] = vqsub_s16(in0[n - i - 1], in1[n / 2 + i]);
  }
  for (int i = 0; i < n / 4; ++i) {
    output[(3 * n) / 4 + i] =
        vqadd_s16(in0[(3 * n) / 4 + i], in1[(3 * n) / 4 - i - 1]);
  }
}

static AOM_FORCE_INLINE void butterfly_dct_post_s16_x8(const int16x8_t *in0,
                                                       const int16x8_t *in1,
                                                       int16x8_t *output,
                                                       int n) {
  for (int i = 0; i < n / 4; ++i) {
    output[i] = vqaddq_s16(in0[i], in1[n / 2 - i - 1]);
  }
  for (int i = 0; i < n / 4; ++i) {
    output[n / 4 + i] = vqsubq_s16(in0[n / 4 - i - 1], in1[n / 4 + i]);
  }
  for (int i = 0; i < n / 4; ++i) {
    output[n / 2 + i] = vqsubq_s16(in0[n - i - 1], in1[n / 2 + i]);
  }
  for (int i = 0; i < n / 4; ++i) {
    output[(3 * n) / 4 + i] =
        vqaddq_s16(in0[(3 * n) / 4 + i], in1[(3 * n) / 4 - i - 1]);
  }
}

static AOM_FORCE_INLINE void fdct8x4_neon(const int16x8_t *input,
                                          int16x8_t *output, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  const int16x8_t vw4 = vdupq_n_s16(cospi32_x4_val(cos_bit));

  // stage 1
  int16x8_t x1[4];
  butterfly_dct_pre_s16_x8(input, x1, 4);

  // stage 2
  int16x8_t x2[4];
  butterfly_cospi32_x8_0112_neon(vw4, x1[0], x1[1], &x2[0], &x2[1]);
  butterfly_s16_s32_x8_0112_neon(cospi16, x1[3], x1[2], &x2[2], &x2[3]);

  // stage 3
  output[0] = x2[0];
  output[1] = x2[2];
  output[2] = x2[1];
  output[3] = x2[3];
}

static AOM_FORCE_INLINE void fdct4x8_neon(const int16x4_t *input,
                                          int16x4_t *output, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x4_t vw4 = vdup_n_s16(cospi32_x4_val(cos_bit));

  // stage 1
  int16x4_t x1[8];
  butterfly_dct_pre_s16_x4(input, x1, 8);

  // stage 2
  int16x4_t x2[8];
  butterfly_dct_pre_s16_x4(x1, x2, 4);
  butterfly_cospi32_x4_0112_neon(vw4, x1[6], x1[5], &x2[6], &x2[5]);

  // stage 3
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  int16x4_t x3[8];
  butterfly_cospi32_x4_0112_neon(vw4, x2[0], x2[1], &output[0], &output[4]);
  butterfly_s16_s32_x4_0112_neon(cospi16, x2[3], x2[2], &output[2], &output[6]);
  butterfly_dct_post_s16_x4(x1 + 4, x2 + 4, x3 + 4, 4);

  // stage 4-5
  const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
  const int16x4_t cospi8 = vget_low_s16(cospi8_24);
  const int16x4_t cospi24 = vget_high_s16(cospi8_24);
  butterfly_s16_s32_x4_0112_neon(cospi8, x3[7], x3[4], &output[1], &output[7]);
  butterfly_s16_s32_x4_1003_neon(cospi24, x3[6], x3[5], &output[5], &output[3]);
}

static AOM_FORCE_INLINE void fdct8x8_impl_neon(const int16x8_t *input,
                                               int16x8_t *output, int cos_bit,
                                               int safe_s3_cospi32) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x8_t vw4 = vdupq_n_s16(cospi32_x4_val(cos_bit));

  // stage 1
  int16x8_t x1[8];
  butterfly_dct_pre_s16_x8(input, x1, 8);

  // stage 2
  int16x8_t x2[8];
  butterfly_dct_pre_s16_x8(x1, x2, 4);
  butterfly_cospi32_x8_0112_neon(vw4, x1[6], x1[5], &x2[6], &x2[5]);

  // stage 3
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  int16x8_t x3[8];
  if (safe_s3_cospi32) {
    butterfly_cospi32_x8_0112_neon(vw4, x2[0], x2[1], &output[0], &output[4]);
  } else {
    const int16x4_t cospi32 = vld1_s16(&cospi[4 * 0]);
    butterfly_s16_s32_x8_0112_neon(cospi32, x2[0], x2[1], &output[0],
                                   &output[4]);
  }
  butterfly_s16_s32_x8_0112_neon(cospi16, x2[3], x2[2], &output[2], &output[6]);
  butterfly_dct_post_s16_x8(x1 + 4, x2 + 4, x3 + 4, 4);

  // stage 4-5
  const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
  const int16x4_t cospi8 = vget_low_s16(cospi8_24);
  const int16x4_t cospi24 = vget_high_s16(cospi8_24);
  butterfly_s16_s32_x8_0112_neon(cospi8, x3[7], x3[4], &output[1], &output[7]);
  butterfly_s16_s32_x8_1003_neon(cospi24, x3[6], x3[5], &output[5], &output[3]);
}

static AOM_FORCE_INLINE void fdct8x8_neon(const int16x8_t *input,
                                          int16x8_t *output, int cos_bit) {
  fdct8x8_impl_neon(input, output, cos_bit, 0);
}

// Uses non-widening 16-bit vqrdmulh for the final cospi32 butterfly; callers
// must satisfy 8 * max|input| <= INT16_MAX so (in0 +/- in1) stays in int16_t
// (col passes: |input| <= 1020; TX_8X16 row rect: <= 2885).
static AOM_FORCE_INLINE void fdct8x8_safe_s16_neon(const int16x8_t *input,
                                                   int16x8_t *output,
                                                   int cos_bit) {
  fdct8x8_impl_neon(input, output, cos_bit, 1);
}

static AOM_FORCE_INLINE void fdct4x16_neon(const int16x4_t *input,
                                           int16x4_t *output, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x4_t vw4 = vdup_n_s16(cospi32_x4_val(cos_bit));

  // stage 1
  int16x4_t x1[16];
  butterfly_dct_pre_s16_x4(input, x1, 16);

  // stage 2
  int16x4_t x2[16];
  butterfly_dct_pre_s16_x4(x1, x2, 8);
  butterfly_cospi32_x4_0112_neon(vw4, x1[13], x1[10], &x2[13], &x2[10]);
  butterfly_cospi32_x4_0112_neon(vw4, x1[12], x1[11], &x2[12], &x2[11]);

  // stage 3
  int16x4_t x3[16];
  butterfly_dct_pre_s16_x4(x2, x3, 4);
  butterfly_cospi32_x4_0112_neon(vw4, x2[6], x2[5], &x3[6], &x3[5]);
  butterfly_dct_post_s16_x4(x1 + 8, x2 + 8, x3 + 8, 8);

  // stage 4
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  int16x4_t x4[16];
  butterfly_cospi32_x4_0112_neon(vw4, x3[0], x3[1], &output[0], &output[8]);
  butterfly_s16_s32_x4_0112_neon(cospi16, x3[3], x3[2], &output[4],
                                 &output[12]);
  butterfly_dct_post_s16_x4(x2 + 4, x3 + 4, x4 + 4, 4);
  butterfly_s16_s32_x4_0112_neon(cospi16, x3[14], x3[9], &x4[14], &x4[9]);
  butterfly_s16_s32_x4_1223_neon(cospi16, x3[13], x3[10], &x4[13], &x4[10]);

  // stage 5
  const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
  const int16x4_t cospi8 = vget_low_s16(cospi8_24);
  const int16x4_t cospi24 = vget_high_s16(cospi8_24);
  int16x4_t x5[16];
  butterfly_s16_s32_x4_0112_neon(cospi8, x4[7], x4[4], &output[2], &output[14]);
  butterfly_s16_s32_x4_1003_neon(cospi24, x4[6], x4[5], &output[10],
                                 &output[6]);
  butterfly_dct_post_s16_x4(x3 + 8, x4 + 8, x5 + 8, 4);
  butterfly_dct_post_s16_x4(x3 + 12, x4 + 12, x5 + 12, 4);

  // stage 6-7
  const int16x8_t cospi4_12 = vld1q_s16(&cospi[4 * 4]);
  const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
  const int16x4_t cospi4 = vget_low_s16(cospi4_12);
  const int16x4_t cospi12 = vget_high_s16(cospi4_12);
  const int16x4_t cospi20 = vget_low_s16(cospi20_28);
  const int16x4_t cospi28 = vget_high_s16(cospi20_28);
  butterfly_s16_s32_x4_0112_neon(cospi4, x5[15], x5[8], &output[1],
                                 &output[15]);
  butterfly_s16_s32_x4_1003_neon(cospi28, x5[14], x5[9], &output[9],
                                 &output[7]);
  butterfly_s16_s32_x4_0112_neon(cospi20, x5[13], x5[10], &output[5],
                                 &output[11]);
  butterfly_s16_s32_x4_1003_neon(cospi12, x5[12], x5[11], &output[13],
                                 &output[3]);
}

static AOM_FORCE_INLINE void fdct8x16_impl_neon(const int16x8_t *input,
                                                int16x8_t *output, int cos_bit,
                                                bool safe_s4_cospi32) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x8_t vw4 = vdupq_n_s16(cospi32_x4_val(cos_bit));

  // stage 1
  int16x8_t x[16];
  butterfly_dct_pre_s16_x8(input, x, 16);

  // stage 2
  butterfly_dct_pre_inplace_s16_x8(x, 8);
  butterfly_cospi32_x8_0112_neon(vw4, x[13], x[10], &x[13], &x[10]);
  butterfly_cospi32_x8_0112_neon(vw4, x[12], x[11], &x[12], &x[11]);

  // stage 3
  butterfly_dct_pre_inplace_s16_x8(x, 4);
  butterfly_cospi32_x8_0112_neon(vw4, x[6], x[5], &x[6], &x[5]);
  butterfly_dct_post_inplace_s16_x8(x + 8, 8);

  // stage 4
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  if (safe_s4_cospi32) {
    butterfly_cospi32_x8_0112_neon(vw4, x[0], x[1], &output[0], &output[8]);
  } else {
    const int16x4_t cospi32 = vld1_s16(&cospi[4 * 0]);
    butterfly_s16_s32_x8_0112_neon(cospi32, x[0], x[1], &output[0], &output[8]);
  }
  butterfly_s16_s32_x8_0112_neon(cospi16, x[3], x[2], &output[4], &output[12]);
  butterfly_dct_post_inplace_s16_x8(x + 4, 4);
  butterfly_s16_s32_x8_0112_neon(cospi16, x[14], x[9], &x[14], &x[9]);
  butterfly_s16_s32_x8_1223_neon(cospi16, x[13], x[10], &x[13], &x[10]);

  // stage 5
  const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi8_24), x[7], x[4],
                                 &output[2], &output[14]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi8_24), x[6], x[5],
                                 &output[10], &output[6]);
  butterfly_dct_post_inplace_s16_x8(x + 8, 4);
  butterfly_dct_post_inplace_s16_x8(x + 12, 4);

  // stage 6-7
  const int16x8_t cospi4_12 = vld1q_s16(&cospi[4 * 4]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi4_12), x[15], x[8],
                                 &output[1], &output[15]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi4_12), x[12], x[11],
                                 &output[13], &output[3]);
  const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi20_28), x[13], x[10],
                                 &output[5], &output[11]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi20_28), x[14], x[9],
                                 &output[9], &output[7]);
}

static AOM_FORCE_INLINE void fdct8x16_neon(const int16x8_t *input,
                                           int16x8_t *output, int cos_bit) {
  fdct8x16_impl_neon(input, output, cos_bit, /*safe_s4_cospi32=*/false);
}

// Uses non-widening 16-bit vqrdmulh for the final cospi32 butterfly; callers
// must satisfy 16 * max|input| <= INT16_MAX so (in0 +/- in1) stays in int16_t
// (col passes: 16 * 1020 = 16320; row passes reach sums up to 46160 and use
// widening fdct8x16_neon).
static AOM_FORCE_INLINE void fdct8x16_safe_s16_neon(const int16x8_t *input,
                                                    int16x8_t *output,
                                                    int cos_bit) {
  fdct8x16_impl_neon(input, output, cos_bit, /*safe_s4_cospi32=*/true);
}

// Shared 16-vector even core for 8x32 column/row transforms to halve live regs.
// Expects v[i] = in[i] + in[31 - i] for i in [0..15]; on return v[k] holds
// even output band 2 * bitrev4(k) (see STORE_FDCT32_SUBSET).
// safe_s5_cospi32 selects non-widening vqrdmulh for the stage-5 DC cospi32
// butterfly; callers must satisfy 32 * max|input| <= INT16_MAX (cols: 32 *
// 1020 = 32640 <= 32767; rows reach 46176 and must pass false).
static AOM_FORCE_INLINE void fdct8x32_even_core_neon(int16x8_t v[16],
                                                     int cos_bit,
                                                     bool safe_s5_cospi32) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x8_t vw4 = vdupq_n_s16(cospi32_x4_val(cos_bit));

  // stage 2
  butterfly_dct_pre_inplace_s16_x8(v, 16);

  // stage 3-6 on v[0..7]
  butterfly_dct_pre_inplace_s16_x8(v, 8);
  butterfly_dct_pre_inplace_s16_x8(v, 4);
  butterfly_cospi32_x8_0112_neon(vw4, v[6], v[5], &v[6], &v[5]);
  if (safe_s5_cospi32) {
    butterfly_cospi32_x8_0112_neon(vw4, v[0], v[1], &v[0], &v[1]);
  } else {
    const int16x4_t cospi32 = vld1_s16(&cospi[4 * 0]);
    butterfly_s16_s32_x8_0112_neon(cospi32, v[0], v[1], &v[0], &v[1]);
  }
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  butterfly_s16_s32_x8_0112_neon(cospi16, v[3], v[2], &v[2], &v[3]);
  butterfly_dct_post_inplace_s16_x8(v + 4, 4);
  const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi8_24), v[7], v[4], &v[4],
                                 &v[7]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi8_24), v[6], v[5], &v[5],
                                 &v[6]);

  // stage 3-7 on v[8..15]
  butterfly_cospi32_x8_0112_neon(vw4, v[13], v[10], &v[13], &v[10]);
  butterfly_cospi32_x8_0112_neon(vw4, v[12], v[11], &v[12], &v[11]);
  butterfly_dct_post_inplace_s16_x8(v + 8, 8);
  butterfly_s16_s32_x8_0112_neon(cospi16, v[14], v[9], &v[14], &v[9]);
  butterfly_s16_s32_x8_1223_neon(cospi16, v[13], v[10], &v[13], &v[10]);
  butterfly_dct_post_inplace_s16_x8(v + 8, 4);
  butterfly_dct_post_inplace_s16_x8(v + 12, 4);
  const int16x8_t cospi4_12 = vld1q_s16(&cospi[4 * 4]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi4_12), v[15], v[8], &v[8],
                                 &v[15]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi4_12), v[12], v[11], &v[11],
                                 &v[12]);
  const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi20_28), v[13], v[10], &v[10],
                                 &v[13]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi20_28), v[14], v[9], &v[9],
                                 &v[14]);
}

// Shared 16-vector odd core for 8x32 column/row transforms. Expects
// v[i] = in[15 - i] - in[16 + i] for i in [0..15]; on return v[k] holds odd
// output band 2 * bitrev4(k) + 1 (see STORE_FDCT32_SUBSET).
static AOM_FORCE_INLINE void fdct8x32_odd_core_neon(int16x8_t v[16],
                                                    int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x8_t vw4 = vdupq_n_s16(cospi32_x4_val(cos_bit));

  // stage 2
  butterfly_cospi32_x8_0112_neon(vw4, v[11], v[4], &v[11], &v[4]);
  butterfly_cospi32_x8_0112_neon(vw4, v[10], v[5], &v[10], &v[5]);
  butterfly_cospi32_x8_0112_neon(vw4, v[9], v[6], &v[9], &v[6]);
  butterfly_cospi32_x8_0112_neon(vw4, v[8], v[7], &v[8], &v[7]);

  // stage 3
  butterfly_dct_post_inplace_s16_x8(v, 16);

  // stage 4
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  butterfly_s16_s32_x8_0112_neon(cospi16, v[13], v[2], &v[13], &v[2]);
  butterfly_s16_s32_x8_0112_neon(cospi16, v[12], v[3], &v[12], &v[3]);
  butterfly_s16_s32_x8_1223_neon(cospi16, v[11], v[4], &v[11], &v[4]);
  butterfly_s16_s32_x8_1223_neon(cospi16, v[10], v[5], &v[10], &v[5]);

  // stage 5
  butterfly_dct_post_inplace_s16_x8(v, 8);
  butterfly_dct_post_inplace_s16_x8(v + 8, 8);

  // stage 6
  const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi8_24), v[14], v[1], &v[14],
                                 &v[1]);
  butterfly_s16_s32_x8_1223_neon(vget_low_s16(cospi8_24), v[13], v[2], &v[13],
                                 &v[2]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi8_24), v[10], v[5], &v[10],
                                 &v[5]);
  butterfly_s16_s32_x8_0332_neon(vget_high_s16(cospi8_24), v[9], v[6], &v[9],
                                 &v[6]);

  // stage 7
  butterfly_dct_post_inplace_s16_x8(v + 0, 4);
  butterfly_dct_post_inplace_s16_x8(v + 4, 4);
  butterfly_dct_post_inplace_s16_x8(v + 8, 4);
  butterfly_dct_post_inplace_s16_x8(v + 12, 4);
  const int16x8_t cospi2_6 = vld1q_s16(&cospi[4 * 8]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi2_6), v[15], v[0], &v[0],
                                 &v[15]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi2_6), v[8], v[7], &v[7],
                                 &v[8]);
  const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi10_14), v[11], v[4], &v[4],
                                 &v[11]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi10_14), v[12], v[3], &v[3],
                                 &v[12]);
  const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi18_22), v[13], v[2], &v[2],
                                 &v[13]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi18_22), v[10], v[5], &v[5],
                                 &v[10]);
  const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi26_30), v[9], v[6], &v[6],
                                 &v[9]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi26_30), v[14], v[1], &v[1],
                                 &v[14]);
}

// Marked AOM_NOINLINE to prevent 4x code duplication and register spills
// across 64-point 2D transforms (64x16, 16x64, 64x64, 32x64). Expects
// stage-1 butterfly_dct_pre already in x[0..63]; computes stages 2..11
// in-place and outputs low 32 bands in x[0..31].
static AOM_NOINLINE void fdct8x64_stages2_to_11_neon(int16x8_t *x,
                                                     const int16_t *cospi,
                                                     int16_t cospi32_x4) {
  const int16x8_t vw4 = vdupq_n_s16(cospi32_x4);

  // stage 2 (even half)
  butterfly_dct_pre_inplace_s16_x8(x, 32);

  // stages 3..8 on x[0..15]
  {
    int16x8_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = x[i];
    butterfly_dct_pre_inplace_s16_x8(v, 16);

    // v[0..7]: stages 4..7
    butterfly_dct_pre_inplace_s16_x8(v, 8);
    butterfly_dct_pre_inplace_s16_x8(v, 4);
    butterfly_cospi32_x8_0112_neon(vw4, v[6], v[5], &v[6], &v[5]);
    // Use widening cospi32 for DC so both col and 64x16 row passes (up to
    // 46144 > INT16_MAX) share a branchless path.
    const int16x4_t cospi32 = vld1_s16(&cospi[4 * 0]);
    v[0] = butterfly_s16_s32_x8_0112_out0_neon(cospi32, v[0], v[1]);
    const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
    v[2] = butterfly_s16_s32_x8_0112_out0_neon(cospi16, v[3], v[2]);
    butterfly_dct_post_inplace_s16_x8(v + 4, 4);
    const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
    v[4] = butterfly_s16_s32_x8_0112_out0_neon(vget_low_s16(cospi8_24), v[7],
                                               v[4]);
    v[6] = butterfly_s16_s32_x8_1003_out1_neon(vget_high_s16(cospi8_24), v[6],
                                               v[5]);
    x[0] = v[0];
    x[2] = v[2];
    x[4] = v[4];
    x[6] = v[6];

    // v[8..15]: stages 4..8
    butterfly_cospi32_x8_0112_neon(vw4, v[13], v[10], &v[13], &v[10]);
    butterfly_cospi32_x8_0112_neon(vw4, v[12], v[11], &v[12], &v[11]);
    butterfly_dct_post_inplace_s16_x8(v + 8, 8);
    butterfly_s16_s32_x8_0112_neon(cospi16, v[14], v[9], &v[14], &v[9]);
    butterfly_s16_s32_x8_1223_neon(cospi16, v[13], v[10], &v[13], &v[10]);
    butterfly_dct_post_inplace_s16_x8(v + 8, 4);
    butterfly_dct_post_inplace_s16_x8(v + 12, 4);
    const int16x8_t cospi4_12 = vld1q_s16(&cospi[4 * 4]);
    v[8] = butterfly_s16_s32_x8_0112_out0_neon(vget_low_s16(cospi4_12), v[15],
                                               v[8]);
    v[12] = butterfly_s16_s32_x8_1003_out1_neon(vget_high_s16(cospi4_12), v[12],
                                                v[11]);
    const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
    v[10] = butterfly_s16_s32_x8_0112_out0_neon(vget_low_s16(cospi20_28), v[13],
                                                v[10]);
    v[14] = butterfly_s16_s32_x8_1003_out1_neon(vget_high_s16(cospi20_28),
                                                v[14], v[9]);
    x[8] = v[8];
    x[10] = v[10];
    x[12] = v[12];
    x[14] = v[14];
  }

  // stages 3..9 on x[16..31]
  {
    int16x8_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = x[16 + i];
    butterfly_cospi32_x8_0112_neon(vw4, v[11], v[4], &v[11], &v[4]);
    butterfly_cospi32_x8_0112_neon(vw4, v[10], v[5], &v[10], &v[5]);
    butterfly_cospi32_x8_0112_neon(vw4, v[9], v[6], &v[9], &v[6]);
    butterfly_cospi32_x8_0112_neon(vw4, v[8], v[7], &v[8], &v[7]);
    butterfly_dct_post_inplace_s16_x8(v, 16);
    const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
    butterfly_s16_s32_x8_0112_neon(cospi16, v[13], v[2], &v[13], &v[2]);
    butterfly_s16_s32_x8_0112_neon(cospi16, v[12], v[3], &v[12], &v[3]);
    butterfly_s16_s32_x8_1223_neon(cospi16, v[11], v[4], &v[11], &v[4]);
    butterfly_s16_s32_x8_1223_neon(cospi16, v[10], v[5], &v[10], &v[5]);
    butterfly_dct_post_inplace_s16_x8(v, 8);
    butterfly_dct_post_inplace_s16_x8(v + 8, 8);
    const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
    butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi8_24), v[14], v[1], &v[14],
                                   &v[1]);
    butterfly_s16_s32_x8_1223_neon(vget_low_s16(cospi8_24), v[13], v[2], &v[13],
                                   &v[2]);
    butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi8_24), v[10], v[5],
                                   &v[10], &v[5]);
    butterfly_s16_s32_x8_0332_neon(vget_high_s16(cospi8_24), v[9], v[6], &v[9],
                                   &v[6]);
    butterfly_dct_post_inplace_s16_x8(v + 0, 4);
    butterfly_dct_post_inplace_s16_x8(v + 4, 4);
    butterfly_dct_post_inplace_s16_x8(v + 8, 4);
    butterfly_dct_post_inplace_s16_x8(v + 12, 4);
    const int16x8_t cospi2_6 = vld1q_s16(&cospi[4 * 8]);
    x[16] = butterfly_s16_s32_x8_0112_out0_neon(vget_low_s16(cospi2_6), v[15],
                                                v[0]);
    x[24] = butterfly_s16_s32_x8_1003_out1_neon(vget_high_s16(cospi2_6), v[8],
                                                v[7]);
    const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
    x[20] = butterfly_s16_s32_x8_0112_out0_neon(vget_low_s16(cospi10_14), v[11],
                                                v[4]);
    x[28] = butterfly_s16_s32_x8_1003_out1_neon(vget_high_s16(cospi10_14),
                                                v[12], v[3]);
    const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
    x[18] = butterfly_s16_s32_x8_0112_out0_neon(vget_low_s16(cospi18_22), v[13],
                                                v[2]);
    x[26] = butterfly_s16_s32_x8_1003_out1_neon(vget_high_s16(cospi18_22),
                                                v[10], v[5]);
    const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);
    x[22] = butterfly_s16_s32_x8_0112_out0_neon(vget_low_s16(cospi26_30), v[9],
                                                v[6]);
    x[30] = butterfly_s16_s32_x8_1003_out1_neon(vget_high_s16(cospi26_30),
                                                v[14], v[1]);
  }

  // stage 11 even-index bit-reversal swaps on x[0..30]
  {
    int16x8_t tmp = x[2];
    x[2] = x[16];
    x[16] = tmp;
    tmp = x[4];
    x[4] = x[8];
    x[8] = tmp;
    tmp = x[6];
    x[6] = x[24];
    x[24] = tmp;
    tmp = x[10];
    x[10] = x[20];
    x[20] = tmp;
    tmp = x[14];
    x[14] = x[28];
    x[28] = tmp;
    tmp = x[22];
    x[22] = x[26];
    x[26] = tmp;
  }

  // stages 2..5 on x[32..63] fused in closed 8-vector blocks.
  // Iteration k owns {32+k, 39-k, 40+k, 47-k, 48+k, 55-k, 56+k, 63-k}:
  // a = x[32..39], b = x[40..47], c = x[48..55], d = x[56..63].
  {
    const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
    for (int k = 0; k < 4; ++k) {
      int16x8_t a0 = x[32 + k], a1 = x[39 - k];
      int16x8_t b0 = x[40 + k], b1 = x[47 - k];
      int16x8_t c0 = x[48 + k], c1 = x[55 - k];
      int16x8_t d0 = x[56 + k], d1 = x[63 - k];
      butterfly_cospi32_x8_0112_neon(vw4, c1, b0, &c1, &b0);
      butterfly_cospi32_x8_0112_neon(vw4, c0, b1, &c0, &b1);
      int16x8_t t0 = vqaddq_s16(a0, b1);
      int16x8_t t1 = vqsubq_s16(a0, b1);
      a0 = t0;
      b1 = t1;
      t0 = vqaddq_s16(a1, b0);
      t1 = vqsubq_s16(a1, b0);
      a1 = t0;
      b0 = t1;
      t0 = vqsubq_s16(d1, c0);
      t1 = vqaddq_s16(d1, c0);
      c0 = t0;
      d1 = t1;
      t0 = vqsubq_s16(d0, c1);
      t1 = vqaddq_s16(d0, c1);
      c1 = t0;
      d0 = t1;
      butterfly_s16_s32_x8_0112_neon(cospi16, d0, a1, &d0, &a1);
      butterfly_s16_s32_x8_1223_neon(cospi16, c1, b0, &c1, &b0);
      x[32 + k] = vqaddq_s16(a0, a1);
      x[39 - k] = vqsubq_s16(a0, a1);
      x[40 + k] = vqsubq_s16(b1, b0);
      x[47 - k] = vqaddq_s16(b1, b0);
      x[48 + k] = vqaddq_s16(c0, c1);
      x[55 - k] = vqsubq_s16(c0, c1);
      x[56 + k] = vqsubq_s16(d1, d0);
      x[63 - k] = vqaddq_s16(d1, d0);
    }
  }

  // stages 6..10 half 1: x[32..39, 56..63]
  {
    int16x8_t v[16];
    for (int i = 0; i < 8; ++i) {
      v[i] = x[32 + i];
      v[8 + i] = x[56 + i];
    }
    const int16x4_t cospi8 = vld1_s16(&cospi[4 * 2]);
    butterfly_s16_s32_x8_0112_neon(cospi8, v[13], v[2], &v[13], &v[2]);
    butterfly_s16_s32_x8_0112_neon(cospi8, v[12], v[3], &v[12], &v[3]);
    butterfly_s16_s32_x8_1223_neon(cospi8, v[11], v[4], &v[11], &v[4]);
    butterfly_s16_s32_x8_1223_neon(cospi8, v[10], v[5], &v[10], &v[5]);
    butterfly_dct_post_inplace_s16_x8(v + 0, 8);
    butterfly_dct_post_inplace_s16_x8(v + 8, 8);
    const int16x4_t cospi4 = vld1_s16(&cospi[4 * 4]);
    butterfly_s16_s32_x8_0112_neon(cospi4, v[14], v[1], &v[14], &v[1]);
    butterfly_s16_s32_x8_1223_neon(cospi4, v[13], v[2], &v[13], &v[2]);
    const int16x4_t cospi28 = vld1_s16(&cospi[4 * 7]);
    butterfly_s16_s32_x8_1003_neon(cospi28, v[10], v[5], &v[10], &v[5]);
    butterfly_s16_s32_x8_0332_neon(cospi28, v[9], v[6], &v[9], &v[6]);
    butterfly_dct_post_inplace_s16_x8(v + 0, 4);
    butterfly_dct_post_inplace_s16_x8(v + 4, 4);
    butterfly_dct_post_inplace_s16_x8(v + 8, 4);
    butterfly_dct_post_inplace_s16_x8(v + 12, 4);
    x[1] = butterfly_s16_s32_x8_0112_out0_neon(vld1_s16(&cospi[4 * 16]), v[15],
                                               v[0]);
    x[31] = butterfly_s16_s32_x8_1003_out1_neon(vld1_s16(&cospi[4 * 31]), v[14],
                                                v[1]);
    x[17] = butterfly_s16_s32_x8_0112_out0_neon(vld1_s16(&cospi[4 * 24]), v[13],
                                                v[2]);
    x[15] = butterfly_s16_s32_x8_1003_out1_neon(vld1_s16(&cospi[4 * 23]), v[12],
                                                v[3]);
    x[9] = butterfly_s16_s32_x8_0112_out0_neon(vld1_s16(&cospi[4 * 20]), v[11],
                                               v[4]);
    x[23] = butterfly_s16_s32_x8_1003_out1_neon(vld1_s16(&cospi[4 * 27]), v[10],
                                                v[5]);
    x[25] = butterfly_s16_s32_x8_0112_out0_neon(vld1_s16(&cospi[4 * 28]), v[9],
                                                v[6]);
    x[7] = butterfly_s16_s32_x8_1003_out1_neon(vld1_s16(&cospi[4 * 19]), v[8],
                                               v[7]);
  }

  // stages 6..10 half 2: x[40..55]
  {
    int16x8_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = x[40 + i];
    const int16x4_t cospi24 = vld1_s16(&cospi[4 * 3]);
    butterfly_s16_s32_x8_1003_neon(cospi24, v[13], v[2], &v[13], &v[2]);
    butterfly_s16_s32_x8_1003_neon(cospi24, v[12], v[3], &v[12], &v[3]);
    butterfly_s16_s32_x8_0332_neon(cospi24, v[11], v[4], &v[11], &v[4]);
    butterfly_s16_s32_x8_0332_neon(cospi24, v[10], v[5], &v[10], &v[5]);
    butterfly_dct_post_inplace_s16_x8(v + 0, 8);
    butterfly_dct_post_inplace_s16_x8(v + 8, 8);
    const int16x4_t cospi20 = vld1_s16(&cospi[4 * 6]);
    butterfly_s16_s32_x8_0112_neon(cospi20, v[14], v[1], &v[14], &v[1]);
    butterfly_s16_s32_x8_1223_neon(cospi20, v[13], v[2], &v[13], &v[2]);
    const int16x4_t cospi12 = vld1_s16(&cospi[4 * 5]);
    butterfly_s16_s32_x8_1003_neon(cospi12, v[10], v[5], &v[10], &v[5]);
    butterfly_s16_s32_x8_0332_neon(cospi12, v[9], v[6], &v[9], &v[6]);
    butterfly_dct_post_inplace_s16_x8(v + 0, 4);
    butterfly_dct_post_inplace_s16_x8(v + 4, 4);
    butterfly_dct_post_inplace_s16_x8(v + 8, 4);
    butterfly_dct_post_inplace_s16_x8(v + 12, 4);
    x[5] = butterfly_s16_s32_x8_0112_out0_neon(vld1_s16(&cospi[4 * 18]), v[15],
                                               v[0]);
    x[27] = butterfly_s16_s32_x8_1003_out1_neon(vld1_s16(&cospi[4 * 29]), v[14],
                                                v[1]);
    x[21] = butterfly_s16_s32_x8_0112_out0_neon(vld1_s16(&cospi[4 * 26]), v[13],
                                                v[2]);
    x[11] = butterfly_s16_s32_x8_1003_out1_neon(vld1_s16(&cospi[4 * 21]), v[12],
                                                v[3]);
    x[13] = butterfly_s16_s32_x8_0112_out0_neon(vld1_s16(&cospi[4 * 22]), v[11],
                                                v[4]);
    x[19] = butterfly_s16_s32_x8_1003_out1_neon(vld1_s16(&cospi[4 * 25]), v[10],
                                                v[5]);
    x[29] = butterfly_s16_s32_x8_0112_out0_neon(vld1_s16(&cospi[4 * 30]), v[9],
                                                v[6]);
    x[3] = butterfly_s16_s32_x8_1003_out1_neon(vld1_s16(&cospi[4 * 17]), v[8],
                                               v[7]);
  }
}

static AOM_FORCE_INLINE void fadst8x8_neon(const int16x8_t *input,
                                           int16x8_t *output, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16_t w4 = cospi32_x4_val(cos_bit);
  const int16x8_t vw4 = vdupq_n_s16(w4);
  const int16x8_t vnw4 = vdupq_n_s16((int16_t)-w4);

  // stage 2
  int16x8_t x2[8];
  butterfly_cospi32_x8_0332_neon(vw4, vnw4, input[4], input[3], &x2[2], &x2[3]);
  butterfly_cospi32_x8_0112_neon(vw4, input[2], input[5], &x2[7], &x2[6]);

  // stage 3
  int16x8_t x3[8];
  x3[0] = vqaddq_s16(input[0], x2[2]);
  x3[1] = vqsubq_s16(x2[3], input[7]);
  x3[2] = vqsubq_s16(input[0], x2[2]);
  x3[3] = vqaddq_s16(input[7], x2[3]);
  x3[4] = vqsubq_s16(x2[6], input[1]);
  x3[5] = vqaddq_s16(input[6], x2[7]);
  x3[6] = vqaddq_s16(input[1], x2[6]);
  x3[7] = vqsubq_s16(input[6], x2[7]);

  // stage 4
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  butterfly_s16_s32_x8_0112_neon(cospi16, x3[4], x3[5], &x3[4], &x3[5]);
  butterfly_s16_s32_x8_0112_neon(cospi16, x3[7], x3[6], &x3[6], &x3[7]);

  // stage 5
  int16x8_t x5[8];
  x5[0] = vqaddq_s16(x3[0], x3[4]);
  x5[1] = vqaddq_s16(x3[1], x3[5]);
  x5[2] = vqaddq_s16(x3[2], x3[6]);
  x5[3] = vqsubq_s16(x3[7], x3[3]);
  x5[4] = vqsubq_s16(x3[0], x3[4]);
  x5[5] = vqsubq_s16(x3[1], x3[5]);
  x5[6] = vqsubq_s16(x3[2], x3[6]);
  x5[7] = vqaddq_s16(x3[3], x3[7]);

  // stage 6
  const int16x8_t cospi4_12 = vld1q_s16(&cospi[4 * 4]);
  const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
  const int16x4_t cospi4 = vget_low_s16(cospi4_12);
  const int16x4_t cospi12 = vget_high_s16(cospi4_12);
  const int16x4_t cospi20 = vget_low_s16(cospi20_28);
  const int16x4_t cospi28 = vget_high_s16(cospi20_28);
  butterfly_s16_s32_x8_0112_neon(cospi4, x5[0], x5[1], &output[7], &output[0]);
  butterfly_s16_s32_x8_0112_neon(cospi20, x5[2], x5[3], &output[5], &output[2]);
  butterfly_s16_s32_x8_1003_neon(cospi28, x5[4], x5[5], &output[3], &output[4]);
  butterfly_s16_s32_x8_0112_neon(cospi12, x5[6], x5[7], &output[6], &output[1]);
}

static AOM_FORCE_INLINE void fadst4x16_neon(const int16x4_t *input,
                                            int16x4_t *output, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16_t w4 = cospi32_x4_val(cos_bit);
  const int16x4_t vw4 = vdup_n_s16(w4);
  const int16x4_t vnw4 = vdup_n_s16((int16_t)-w4);

  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
  const int16x8_t cospi2_6 = vld1q_s16(&cospi[4 * 8]);
  const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
  const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
  const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);

  const int16x4_t cospi8 = vget_low_s16(cospi8_24);
  const int16x4_t cospi24 = vget_high_s16(cospi8_24);
  const int16x4_t cospi2 = vget_low_s16(cospi2_6);
  const int16x4_t cospi6 = vget_high_s16(cospi2_6);
  const int16x4_t cospi10 = vget_low_s16(cospi10_14);
  const int16x4_t cospi14 = vget_high_s16(cospi10_14);
  const int16x4_t cospi18 = vget_low_s16(cospi18_22);
  const int16x4_t cospi22 = vget_high_s16(cospi18_22);
  const int16x4_t cospi26 = vget_low_s16(cospi26_30);
  const int16x4_t cospi30 = vget_high_s16(cospi26_30);

  // stage 2
  int16x4_t x2[8];
  butterfly_cospi32_x4_0332_neon(vw4, vnw4, input[8], input[7], &x2[0], &x2[1]);
  butterfly_cospi32_x4_0112_neon(vw4, input[4], input[11], &x2[3], &x2[2]);
  butterfly_cospi32_x4_0112_neon(vw4, input[6], input[9], &x2[5], &x2[4]);
  butterfly_cospi32_x4_0332_neon(vw4, vnw4, input[10], input[5], &x2[6],
                                 &x2[7]);

  // stage 3
  int16x4_t x3[16];
  x3[0] = vqadd_s16(input[0], x2[0]);
  x3[1] = vqsub_s16(x2[1], input[15]);
  x3[2] = vqsub_s16(input[0], x2[0]);
  x3[3] = vqadd_s16(input[15], x2[1]);
  x3[4] = vqsub_s16(x2[2], input[3]);
  x3[5] = vqadd_s16(input[12], x2[3]);
  x3[6] = vqadd_s16(input[3], x2[2]);
  x3[7] = vqsub_s16(input[12], x2[3]);
  x3[8] = vqsub_s16(x2[4], input[1]);
  x3[9] = vqadd_s16(input[14], x2[5]);
  x3[10] = vqadd_s16(input[1], x2[4]);
  x3[11] = vqsub_s16(input[14], x2[5]);
  x3[12] = vqadd_s16(input[2], x2[6]);
  x3[13] = vqsub_s16(x2[7], input[13]);
  x3[14] = vqsub_s16(input[2], x2[6]);
  x3[15] = vqadd_s16(input[13], x2[7]);

  // stage 4
  butterfly_s16_s32_x4_0112_neon(cospi16, x3[4], x3[5], &x3[4], &x3[5]);
  butterfly_s16_s32_x4_0112_neon(cospi16, x3[7], x3[6], &x3[6], &x3[7]);
  butterfly_s16_s32_x4_0112_neon(cospi16, x3[12], x3[13], &x3[12], &x3[13]);
  butterfly_s16_s32_x4_0332_neon(cospi16, x3[14], x3[15], &x3[15], &x3[14]);

  // stage 5
  int16x4_t x5[16];
  x5[0] = vqadd_s16(x3[0], x3[4]);
  x5[1] = vqadd_s16(x3[1], x3[5]);
  x5[2] = vqadd_s16(x3[2], x3[6]);
  x5[3] = vqsub_s16(x3[7], x3[3]);
  x5[4] = vqsub_s16(x3[0], x3[4]);
  x5[5] = vqsub_s16(x3[1], x3[5]);
  x5[6] = vqsub_s16(x3[2], x3[6]);
  x5[7] = vqadd_s16(x3[3], x3[7]);
  x5[8] = vqadd_s16(x3[8], x3[12]);
  x5[9] = vqadd_s16(x3[9], x3[13]);
  x5[10] = vqsub_s16(x3[14], x3[10]);
  x5[11] = vqadd_s16(x3[11], x3[15]);
  x5[12] = vqsub_s16(x3[8], x3[12]);
  x5[13] = vqsub_s16(x3[9], x3[13]);
  x5[14] = vqadd_s16(x3[10], x3[14]);
  x5[15] = vqsub_s16(x3[11], x3[15]);

  // stage 6
  butterfly_s16_s32_x4_0112_neon(cospi8, x5[8], x5[9], &x5[8], &x5[9]);
  butterfly_s16_s32_x4_1003_neon(cospi24, x5[10], x5[11], &x5[10], &x5[11]);
  butterfly_s16_s32_x4_1003_neon(cospi8, x5[13], x5[12], &x5[13], &x5[12]);
  butterfly_s16_s32_x4_1003_neon(cospi24, x5[15], x5[14], &x5[14], &x5[15]);

  // stage 7
  int16x4_t x7[16];
  x7[0] = vqadd_s16(x5[0], x5[8]);
  x7[1] = vqadd_s16(x5[1], x5[9]);
  x7[2] = vqadd_s16(x5[2], x5[10]);
  x7[3] = vqadd_s16(x5[3], x5[11]);
  x7[4] = vqadd_s16(x5[4], x5[12]);
  x7[5] = vqadd_s16(x5[5], x5[13]);
  x7[6] = vqadd_s16(x5[6], x5[14]);
  x7[7] = vqsub_s16(x5[15], x5[7]);
  x7[8] = vqsub_s16(x5[0], x5[8]);
  x7[9] = vqsub_s16(x5[1], x5[9]);
  x7[10] = vqsub_s16(x5[2], x5[10]);
  x7[11] = vqsub_s16(x5[3], x5[11]);
  x7[12] = vqsub_s16(x5[4], x5[12]);
  x7[13] = vqsub_s16(x5[5], x5[13]);
  x7[14] = vqsub_s16(x5[6], x5[14]);
  x7[15] = vqadd_s16(x5[7], x5[15]);

  // stage 8
  butterfly_s16_s32_x4_0112_neon(cospi2, x7[0], x7[1], &output[15], &output[0]);
  butterfly_s16_s32_x4_0112_neon(cospi10, x7[2], x7[3], &output[13],
                                 &output[2]);
  butterfly_s16_s32_x4_0112_neon(cospi18, x7[4], x7[5], &output[11],
                                 &output[4]);
  butterfly_s16_s32_x4_0112_neon(cospi26, x7[6], x7[7], &output[9], &output[6]);
  butterfly_s16_s32_x4_1003_neon(cospi30, x7[8], x7[9], &output[7], &output[8]);
  butterfly_s16_s32_x4_1003_neon(cospi22, x7[10], x7[11], &output[5],
                                 &output[10]);
  butterfly_s16_s32_x4_1003_neon(cospi14, x7[12], x7[13], &output[3],
                                 &output[12]);
  butterfly_s16_s32_x4_0112_neon(cospi6, x7[14], x7[15], &output[14],
                                 &output[1]);
}

static AOM_FORCE_INLINE void fadst8x16_neon(const int16x8_t *input,
                                            int16x8_t *output, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16_t w4 = cospi32_x4_val(cos_bit);
  const int16x8_t vw4 = vdupq_n_s16(w4);
  const int16x8_t vnw4 = vdupq_n_s16((int16_t)-w4);

  // stage 2-3 into single working array x[16]
  int16x8_t x[16];
  {
    int16x8_t t0, t1;
    butterfly_cospi32_x8_0332_neon(vw4, vnw4, input[8], input[7], &t0, &t1);
    x[0] = vqaddq_s16(input[0], t0);
    x[1] = vqsubq_s16(t1, input[15]);
    x[2] = vqsubq_s16(input[0], t0);
    x[3] = vqaddq_s16(input[15], t1);

    butterfly_cospi32_x8_0112_neon(vw4, input[4], input[11], &t1, &t0);
    x[4] = vqsubq_s16(t0, input[3]);
    x[5] = vqaddq_s16(input[12], t1);
    x[6] = vqaddq_s16(input[3], t0);
    x[7] = vqsubq_s16(input[12], t1);

    butterfly_cospi32_x8_0112_neon(vw4, input[6], input[9], &t1, &t0);
    x[8] = vqsubq_s16(t0, input[1]);
    x[9] = vqaddq_s16(input[14], t1);
    x[10] = vqaddq_s16(input[1], t0);
    x[11] = vqsubq_s16(input[14], t1);

    butterfly_cospi32_x8_0332_neon(vw4, vnw4, input[10], input[5], &t0, &t1);
    x[12] = vqaddq_s16(input[2], t0);
    x[13] = vqsubq_s16(t1, input[13]);
    x[14] = vqsubq_s16(input[2], t0);
    x[15] = vqaddq_s16(input[13], t1);
  }

  // stage 4
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);
  butterfly_s16_s32_x8_0112_neon(cospi16, x[4], x[5], &x[4], &x[5]);
  butterfly_s16_s32_x8_0112_neon(cospi16, x[7], x[6], &x[6], &x[7]);
  butterfly_s16_s32_x8_0112_neon(cospi16, x[12], x[13], &x[12], &x[13]);
  butterfly_s16_s32_x8_0332_neon(cospi16, x[14], x[15], &x[15], &x[14]);

  // stage 5 (in-place)
  for (int i = 0; i < 3; ++i) {
    const int16x8_t a = x[i], b = x[i + 4];
    x[i] = vqaddq_s16(a, b);
    x[i + 4] = vqsubq_s16(a, b);
  }
  {
    const int16x8_t a = x[3], b = x[7];
    x[3] = vqsubq_s16(b, a);
    x[7] = vqaddq_s16(a, b);
  }
  for (int i = 8; i < 10; ++i) {
    const int16x8_t a = x[i], b = x[i + 4];
    x[i] = vqaddq_s16(a, b);
    x[i + 4] = vqsubq_s16(a, b);
  }
  {
    const int16x8_t a = x[10], b = x[14];
    x[10] = vqsubq_s16(b, a);
    x[14] = vqaddq_s16(a, b);
    const int16x8_t c = x[11], d = x[15];
    x[11] = vqaddq_s16(c, d);
    x[15] = vqsubq_s16(c, d);
  }

  // stage 6
  const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
  const int16x4_t cospi8 = vget_low_s16(cospi8_24);
  const int16x4_t cospi24 = vget_high_s16(cospi8_24);
  butterfly_s16_s32_x8_0112_neon(cospi8, x[8], x[9], &x[8], &x[9]);
  butterfly_s16_s32_x8_1003_neon(cospi24, x[10], x[11], &x[10], &x[11]);
  butterfly_s16_s32_x8_1003_neon(cospi8, x[13], x[12], &x[13], &x[12]);
  butterfly_s16_s32_x8_1003_neon(cospi24, x[15], x[14], &x[14], &x[15]);

  // stage 7 (in-place)
  for (int i = 0; i < 7; ++i) {
    const int16x8_t a = x[i], b = x[i + 8];
    x[i] = vqaddq_s16(a, b);
    x[i + 8] = vqsubq_s16(a, b);
  }
  {
    const int16x8_t a = x[7], b = x[15];
    x[7] = vqsubq_s16(b, a);
    x[15] = vqaddq_s16(a, b);
  }

  // stage 8 (one twiddle pair loaded at a time)
  const int16x8_t cospi2_6 = vld1q_s16(&cospi[4 * 8]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi2_6), x[0], x[1],
                                 &output[15], &output[0]);
  butterfly_s16_s32_x8_0112_neon(vget_high_s16(cospi2_6), x[14], x[15],
                                 &output[14], &output[1]);
  const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi10_14), x[2], x[3],
                                 &output[13], &output[2]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi10_14), x[12], x[13],
                                 &output[3], &output[12]);
  const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi18_22), x[4], x[5],
                                 &output[11], &output[4]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi18_22), x[10], x[11],
                                 &output[5], &output[10]);
  const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);
  butterfly_s16_s32_x8_0112_neon(vget_low_s16(cospi26_30), x[6], x[7],
                                 &output[9], &output[6]);
  butterfly_s16_s32_x8_1003_neon(vget_high_s16(cospi26_30), x[8], x[9],
                                 &output[7], &output[8]);
}

static AOM_FORCE_INLINE void fidentity4x4_neon(const int16x4_t *const input,
                                               int16x4_t *const output,
                                               const int cos_bit) {
  (void)cos_bit;
  round_shift_sqrt2_s16_s16_4xn_neon(input, output, 4);
}

static AOM_FORCE_INLINE void fidentity8x4_neon(const int16x8_t *const input,
                                               int16x8_t *const output,
                                               const int cos_bit) {
  (void)cos_bit;
  round_shift_sqrt2_s16_s16_8xn_neon(input, output, 4);
}

static AOM_FORCE_INLINE void fidentity4x8_neon(const int16x4_t *input,
                                               int16x4_t *output, int cos_bit) {
  (void)cos_bit;
  shift_left_1_s16_x4(input, output, 8);
}

static AOM_FORCE_INLINE void fidentity8x8_neon(const int16x8_t *input,
                                               int16x8_t *output, int cos_bit) {
  (void)cos_bit;
  shift_left_1_s16_x8(input, output, 8);
}

static AOM_FORCE_INLINE void fidentity4x16_neon(const int16x4_t *input,
                                                int16x4_t *output,
                                                int cos_bit) {
  (void)cos_bit;
  round_shift_2sqrt2_s16_s16_4xn_neon(input, output, 16);
}

static AOM_FORCE_INLINE void fidentity8x16_neon(const int16x8_t *input,
                                                int16x8_t *output,
                                                int cos_bit) {
  (void)cos_bit;
  round_shift_2sqrt2_s16_s16_8xn_neon(input, output, 16);
}

static AOM_FORCE_INLINE void fidentity8x32_neon(const int16x8_t *input,
                                                int16x8_t *output,
                                                int cos_bit) {
  (void)cos_bit;
  shift_left_2_s16_x8(input, output, 32);
}

#define TRANSFORM_COL_IMPL(name, tw, n)                                        \
  static AOM_FORCE_INLINE void name##_col_impl_neon(                           \
      const int16_t *input, int16x##tw##_t *output, int stride, int cos_bit) { \
    int16x##tw##_t buf0[n];                                                    \
    load_buffer_s16_x##tw(input, stride, buf0, n);                             \
    shift_left_2_s16_x##tw(buf0, buf0, n);                                     \
    name##_neon(buf0, output, cos_bit);                                        \
  }

#define TRANSFORM_COL(name, tw, n)                                          \
  TRANSFORM_COL_IMPL(name, tw, n)                                           \
  static void name##_col_neon(const int16_t *input, int16x##tw##_t *output, \
                              int stride, int cos_bit) {                    \
    name##_col_impl_neon(input, output, stride, cos_bit);                   \
  }

TRANSFORM_COL(fadst4x4, 4, 4)
TRANSFORM_COL_IMPL(fadst4x8, 4, 8)
TRANSFORM_COL_IMPL(fadst4x16, 4, 16)
TRANSFORM_COL_IMPL(fadst8x4, 8, 4)
TRANSFORM_COL_IMPL(fadst8x8, 8, 8)
TRANSFORM_COL(fadst8x16, 8, 16)
TRANSFORM_COL(fdct4x4, 4, 4)
TRANSFORM_COL_IMPL(fdct4x8, 4, 8)
TRANSFORM_COL_IMPL(fdct4x16, 4, 16)
TRANSFORM_COL_IMPL(fdct8x4, 8, 4)

static AOM_FORCE_INLINE void fdct8x8_col_impl_neon(const int16_t *input,
                                                   int16x8_t *output,
                                                   int stride, int cos_bit) {
  int16x8_t buf0[8];
  load_buffer_s16_x8(input, stride, buf0, 8);
  shift_left_2_s16_x8(buf0, buf0, 8);
  fdct8x8_safe_s16_neon(buf0, output, cos_bit);
}

static AOM_FORCE_INLINE void fdct8x16_col_impl_neon(const int16_t *input,
                                                    int16x8_t *output,
                                                    int stride, int cos_bit) {
  int16x8_t buf0[16];
  for (int i = 0; i < 16; ++i) {
    buf0[i] = vshlq_n_s16(vld1q_s16(input + (ptrdiff_t)i * stride), 2);
  }
  fdct8x16_safe_s16_neon(buf0, output, cos_bit);
}

static void fdct8x16_col_neon(const int16_t *input, int16x8_t *output,
                              int stride, int cos_bit) {
  fdct8x16_col_impl_neon(input, output, stride, cos_bit);
}

#define STORE_FDCT32_SUBSET(src, fn, base_idx) \
  do {                                         \
    fn((src)[0], (base_idx) + 0);              \
    fn((src)[1], (base_idx) + 16);             \
    fn((src)[2], (base_idx) + 8);              \
    fn((src)[3], (base_idx) + 24);             \
    fn((src)[4], (base_idx) + 4);              \
    fn((src)[5], (base_idx) + 20);             \
    fn((src)[6], (base_idx) + 12);             \
    fn((src)[7], (base_idx) + 28);             \
    fn((src)[8], (base_idx) + 2);              \
    fn((src)[9], (base_idx) + 18);             \
    fn((src)[10], (base_idx) + 10);            \
    fn((src)[11], (base_idx) + 26);            \
    fn((src)[12], (base_idx) + 6);             \
    fn((src)[13], (base_idx) + 22);            \
    fn((src)[14], (base_idx) + 14);            \
    fn((src)[15], (base_idx) + 30);            \
  } while (0)

// Column DC sum is 32 * (255 << 2) = 32640 <= INT16_MAX for 8-bit residuals.
// Marked AOM_NOINLINE to avoid inlining into 32-pt column callers (e.g.,
// lowbd_fwd_txfm2d_64x32_neon) where it bloats code size and spills vector
// registers.
static AOM_NOINLINE void fdct8x32_col_neon(const int16_t *input,
                                           int16x8_t *output, int stride,
                                           int cos_bit) {
  int16x8_t x_odd[16];
  int16x8_t v[16];
  for (int i = 0; i < 16; ++i) {
    const int16x8_t a =
        vshlq_n_s16(vld1q_s16(input + (ptrdiff_t)i * stride), 2);
    const int16x8_t b =
        vshlq_n_s16(vld1q_s16(input + (ptrdiff_t)(31 - i) * stride), 2);
    v[i] = vqaddq_s16(a, b);
    x_odd[15 - i] = vqsubq_s16(a, b);
  }
#define STORE_COL_OUT(val, idx) output[(idx)] = (val)
  fdct8x32_even_core_neon(v, cos_bit, /*safe_s5_cospi32=*/true);
  STORE_FDCT32_SUBSET(v, STORE_COL_OUT, 0);
  fdct8x32_odd_core_neon(x_odd, cos_bit);
  STORE_FDCT32_SUBSET(x_odd, STORE_COL_OUT, 1);
#undef STORE_COL_OUT
}
TRANSFORM_COL(fidentity4x4, 4, 4)
TRANSFORM_COL_IMPL(fidentity4x8, 4, 8)
TRANSFORM_COL_IMPL(fidentity4x16, 4, 16)
TRANSFORM_COL_IMPL(fidentity8x4, 8, 4)
TRANSFORM_COL_IMPL(fidentity8x8, 8, 8)
TRANSFORM_COL(fidentity8x16, 8, 16)
TRANSFORM_COL(fidentity8x32, 8, 32)

#define TRANSFORM_ROW_IMPL(name, tw, n)                                        \
  static AOM_FORCE_INLINE void name##_row_impl_neon(                           \
      const int16x##tw##_t *input, int32_t *output, int stride, int cos_bit) { \
    int16x##tw##_t buf0[n];                                                    \
    name##_neon(input, buf0, cos_bit);                                         \
    store_buffer_s16_x##tw(buf0, output, stride, n);                           \
  }

#define TRANSFORM_ROW(name, tw, n)                                          \
  TRANSFORM_ROW_IMPL(name, tw, n)                                           \
  static void name##_row_neon(const int16x##tw##_t *input, int32_t *output, \
                              int stride, int cos_bit) {                    \
    name##_row_impl_neon(input, output, stride, cos_bit);                   \
  }

#define TRANSFORM_ROW_RECT_IMPL(name, tw, n)                                   \
  static AOM_FORCE_INLINE void name##_row_rect_impl_neon(                      \
      const int16x##tw##_t *input, int32_t *output, int stride, int cos_bit) { \
    int16x##tw##_t buf0[n];                                                    \
    name##_neon(input, buf0, cos_bit);                                         \
    store_rect_buffer_s16_x##tw(buf0, output, stride, n);                      \
  }

#define TRANSFORM_ROW_RECT(name, tw, n)                                        \
  TRANSFORM_ROW_RECT_IMPL(name, tw, n)                                         \
  static void name##_row_rect_neon(const int16x##tw##_t *input,                \
                                   int32_t *output, int stride, int cos_bit) { \
    name##_row_rect_impl_neon(input, output, stride, cos_bit);                 \
  }

static void fdct8x32_row_neon(const int16x8_t *input, int32_t *output,
                              int stride, int cos_bit) {
  int16x8_t v[16];
  for (int i = 0; i < 16; ++i) {
    v[i] = vqaddq_s16(input[i], input[31 - i]);
  }
#define STORE_ROW_OUT(val, idx)                              \
  do {                                                       \
    int32_t *const dst = output + (ptrdiff_t)(idx) * stride; \
    vst1q_s32(dst + 0, vmovl_s16(vget_low_s16(val)));        \
    vst1q_s32(dst + 4, vmovl_s16(vget_high_s16(val)));       \
  } while (0)
  fdct8x32_even_core_neon(v, cos_bit, /*safe_s5_cospi32=*/false);
  STORE_FDCT32_SUBSET(v, STORE_ROW_OUT, 0);
  for (int i = 0; i < 16; ++i) {
    v[i] = vqsubq_s16(input[15 - i], input[16 + i]);
  }
  fdct8x32_odd_core_neon(v, cos_bit);
  STORE_FDCT32_SUBSET(v, STORE_ROW_OUT, 1);
#undef STORE_ROW_OUT
}

static void fidentity8x32_row_neon(const int16x8_t *input, int32_t *output,
                                   int stride, int cos_bit) {
  (void)cos_bit;
  for (int i = 0; i < 32; ++i) {
    const int16x8_t val = vshlq_n_s16(input[i], 2);
    int32_t *const dst = output + (ptrdiff_t)i * stride;
    vst1q_s32(dst + 0, vmovl_s16(vget_low_s16(val)));
    vst1q_s32(dst + 4, vmovl_s16(vget_high_s16(val)));
  }
}

TRANSFORM_ROW(fadst4x4, 4, 4)
TRANSFORM_ROW_IMPL(fadst4x16, 4, 16)
TRANSFORM_ROW_IMPL(fadst8x4, 8, 4)
TRANSFORM_ROW(fadst8x8, 8, 8)
TRANSFORM_ROW(fadst8x16, 8, 16)
TRANSFORM_ROW(fdct4x4, 4, 4)
TRANSFORM_ROW_IMPL(fdct4x16, 4, 16)
TRANSFORM_ROW_IMPL(fdct8x4, 8, 4)
TRANSFORM_ROW(fdct8x8, 8, 8)
TRANSFORM_ROW(fdct8x16, 8, 16)
TRANSFORM_ROW(fidentity4x4, 4, 4)
TRANSFORM_ROW_IMPL(fidentity4x16, 4, 16)
TRANSFORM_ROW_IMPL(fidentity8x4, 8, 4)
TRANSFORM_ROW(fidentity8x8, 8, 8)
TRANSFORM_ROW(fidentity8x16, 8, 16)

TRANSFORM_ROW_RECT_IMPL(fadst4x8, 4, 8)
TRANSFORM_ROW_RECT_IMPL(fadst8x4, 8, 4)
TRANSFORM_ROW_RECT_IMPL(fadst8x8, 8, 8)
TRANSFORM_ROW_RECT(fadst8x16, 8, 16)
TRANSFORM_ROW_RECT_IMPL(fdct4x8, 4, 8)
TRANSFORM_ROW_RECT_IMPL(fdct8x4, 8, 4)

// Used only for 8x16 rows (where col shift >> 2 keeps |input| <= 2885);
// 8x32 rows reach DC ~46160 and stay on widening fdct8x8_neon.
static AOM_FORCE_INLINE void fdct8x8_row_rect_impl_neon(const int16x8_t *input,
                                                        int32_t *output,
                                                        int stride,
                                                        int cos_bit) {
  int16x8_t buf0[8];
  fdct8x8_safe_s16_neon(input, buf0, cos_bit);
  store_rect_buffer_s16_x8(buf0, output, stride, 8);
}
TRANSFORM_ROW_RECT(fdct8x16, 8, 16)

static void fdct8x32_row_rect_neon(const int16x8_t *input, int32_t *output,
                                   int stride, int cos_bit) {
  int16x8_t v[16];
  for (int i = 0; i < 16; ++i) {
    v[i] = vqaddq_s16(input[i], input[31 - i]);
  }
#define STORE_ROW_RECT_OUT(val, idx)                                           \
  do {                                                                         \
    int32_t *const dst = output + (ptrdiff_t)(idx) * stride;                   \
    vst1q_s32(dst + 0, round_shift_sqrt2_s16_s32_4x1_neon(vget_low_s16(val))); \
    vst1q_s32(dst + 4,                                                         \
              round_shift_sqrt2_s16_s32_4x1_neon(vget_high_s16(val)));         \
  } while (0)
  fdct8x32_even_core_neon(v, cos_bit, /*safe_s5_cospi32=*/false);
  STORE_FDCT32_SUBSET(v, STORE_ROW_RECT_OUT, 0);
  for (int i = 0; i < 16; ++i) {
    v[i] = vqsubq_s16(input[15 - i], input[16 + i]);
  }
  fdct8x32_odd_core_neon(v, cos_bit);
  STORE_FDCT32_SUBSET(v, STORE_ROW_RECT_OUT, 1);
#undef STORE_ROW_RECT_OUT
}
#undef STORE_FDCT32_SUBSET

static void fidentity8x32_row_rect_neon(const int16x8_t *input, int32_t *output,
                                        int stride, int cos_bit) {
  (void)cos_bit;
  for (int i = 0; i < 32; ++i) {
    const int16x8_t val = vshlq_n_s16(input[i], 2);
    int32_t *const dst = output + (ptrdiff_t)i * stride;
    vst1q_s32(dst + 0, round_shift_sqrt2_s16_s32_4x1_neon(vget_low_s16(val)));
    vst1q_s32(dst + 4, round_shift_sqrt2_s16_s32_4x1_neon(vget_high_s16(val)));
  }
}

TRANSFORM_ROW_RECT_IMPL(fidentity4x8, 4, 8)
TRANSFORM_ROW_RECT_IMPL(fidentity8x4, 8, 4)
TRANSFORM_ROW_RECT_IMPL(fidentity8x8, 8, 8)
TRANSFORM_ROW_RECT(fidentity8x16, 8, 16)

typedef void (*col_transform_1d_lbd_8_neon)(const int16_t *input,
                                            int16x8_t *output, int stride,
                                            int cos_bit);

typedef void (*row_transform_1d_lbd_8_neon)(const int16x8_t *input,
                                            int32_t *output, int stride,
                                            int cos_bit);

static const row_transform_1d_lbd_8_neon row_txfm8x8_arr[TX_TYPES] = {
  fdct8x8_row_neon,       // DCT_DCT
  fdct8x8_row_neon,       // ADST_DCT
  fadst8x8_row_neon,      // DCT_ADST
  fadst8x8_row_neon,      // ADST_ADST
  fdct8x8_row_neon,       // FLIPADST_DCT
  fadst8x8_row_neon,      // DCT_FLIPADST
  fadst8x8_row_neon,      // FLIPADST_FLIPADST
  fadst8x8_row_neon,      // ADST_FLIPADST
  fadst8x8_row_neon,      // FLIPADST_ADST
  fidentity8x8_row_neon,  // IDTX
  fidentity8x8_row_neon,  // V_DCT
  fdct8x8_row_neon,       // H_DCT
  fidentity8x8_row_neon,  // V_ADST
  fadst8x8_row_neon,      // H_ADST
  fidentity8x8_row_neon,  // V_FLIPADST
  fadst8x8_row_neon       // H_FLIPADST
};

static const col_transform_1d_lbd_8_neon col_txfm8x16_arr[TX_TYPES] = {
  fdct8x16_col_neon,       // DCT_DCT
  fadst8x16_col_neon,      // ADST_DCT
  fdct8x16_col_neon,       // DCT_ADST
  fadst8x16_col_neon,      // ADST_ADST
  fadst8x16_col_neon,      // FLIPADST_DCT
  fdct8x16_col_neon,       // DCT_FLIPADST
  fadst8x16_col_neon,      // FLIPADST_FLIPADST
  fadst8x16_col_neon,      // ADST_FLIPADST
  fadst8x16_col_neon,      // FLIPADST_ADST
  fidentity8x16_col_neon,  // IDTX
  fdct8x16_col_neon,       // V_DCT
  fidentity8x16_col_neon,  // H_DCT
  fadst8x16_col_neon,      // V_ADST
  fidentity8x16_col_neon,  // H_ADST
  fadst8x16_col_neon,      // V_FLIPADST
  fidentity8x16_col_neon   // H_FLIPADST
};

static const row_transform_1d_lbd_8_neon row_txfm8x16_arr[TX_TYPES] = {
  fdct8x16_row_neon,       // DCT_DCT
  fdct8x16_row_neon,       // ADST_DCT
  fadst8x16_row_neon,      // DCT_ADST
  fadst8x16_row_neon,      // ADST_ADST
  fdct8x16_row_neon,       // FLIPADST_DCT
  fadst8x16_row_neon,      // DCT_FLIPADST
  fadst8x16_row_neon,      // FLIPADST_FLIPADST
  fadst8x16_row_neon,      // ADST_FLIPADST
  fadst8x16_row_neon,      // FLIPADST_ADST
  fidentity8x16_row_neon,  // IDTX
  fidentity8x16_row_neon,  // V_DCT
  fdct8x16_row_neon,       // H_DCT
  fidentity8x16_row_neon,  // V_ADST
  fadst8x16_row_neon,      // H_ADST
  fidentity8x16_row_neon,  // V_FLIPADST
  fadst8x16_row_neon       // H_FLIPADST
};

static const row_transform_1d_lbd_8_neon row_rect_txfm8x16_arr[TX_TYPES] = {
  fdct8x16_row_rect_neon,       // DCT_DCT
  fdct8x16_row_rect_neon,       // ADST_DCT
  fadst8x16_row_rect_neon,      // DCT_ADST
  fadst8x16_row_rect_neon,      // ADST_ADST
  fdct8x16_row_rect_neon,       // FLIPADST_DCT
  fadst8x16_row_rect_neon,      // DCT_FLIPADST
  fadst8x16_row_rect_neon,      // FLIPADST_FLIPADST
  fadst8x16_row_rect_neon,      // ADST_FLIPADST
  fadst8x16_row_rect_neon,      // FLIPADST_ADST
  fidentity8x16_row_rect_neon,  // IDTX
  fidentity8x16_row_rect_neon,  // V_DCT
  fdct8x16_row_rect_neon,       // H_DCT
  fidentity8x16_row_rect_neon,  // V_ADST
  fadst8x16_row_rect_neon,      // H_ADST
  fidentity8x16_row_rect_neon,  // V_FLIPADST
  fadst8x16_row_rect_neon       // H_FLIPADST
};

static const row_transform_1d_lbd_8_neon row_txfm8x32_arr[TX_TYPES] = {
  fdct8x32_row_neon,       // DCT_DCT
  NULL,                    // ADST_DCT
  NULL,                    // DCT_ADST
  NULL,                    // ADST_ADST
  NULL,                    // FLIPADST_DCT
  NULL,                    // DCT_FLIPADST
  NULL,                    // FLIPADST_FLIPADST
  NULL,                    // ADST_FLIPADST
  NULL,                    // FLIPADST_ADST
  fidentity8x32_row_neon,  // IDTX
  fidentity8x32_row_neon,  // V_DCT
  fdct8x32_row_neon,       // H_DCT
  NULL,                    // V_ADST
  NULL,                    // H_ADST
  NULL,                    // V_FLIPADST
  NULL                     // H_FLIPADST
};

static const row_transform_1d_lbd_8_neon row_rect_txfm8x32_arr[TX_TYPES] = {
  fdct8x32_row_rect_neon,       // DCT_DCT
  NULL,                         // ADST_DCT
  NULL,                         // DCT_ADST
  NULL,                         // ADST_ADST
  NULL,                         // FLIPADST_DCT
  NULL,                         // DCT_FLIPADST
  NULL,                         // FLIPADST_FLIPADST
  NULL,                         // ADST_FLIPADST
  NULL,                         // FLIPADST_ADST
  fidentity8x32_row_rect_neon,  // IDTX
  fidentity8x32_row_rect_neon,  // V_DCT
  fdct8x32_row_rect_neon,       // H_DCT
  NULL,                         // V_ADST
  NULL,                         // H_ADST
  NULL,                         // V_FLIPADST
  NULL                          // H_FLIPADST
};

static const col_transform_1d_lbd_8_neon col_txfm8x32_arr[TX_TYPES] = {
  fdct8x32_col_neon,       // DCT_DCT
  NULL,                    // ADST_DCT
  NULL,                    // DCT_ADST
  NULL,                    // ADST_ADST
  NULL,                    // FLIPADST_DCT
  NULL,                    // DCT_FLIPADST
  NULL,                    // FLIPADST_FLIPADST
  NULL,                    // ADST_FLIPADST
  NULL,                    // FLIPADST_ADST
  fidentity8x32_col_neon,  // IDTX
  fdct8x32_col_neon,       // V_DCT
  fidentity8x32_col_neon,  // H_DCT
  NULL,                    // V_ADST
  NULL,                    // H_ADST
  NULL,                    // V_FLIPADST
  NULL                     // H_FLIPADST
};

static void lowbd_fwd_txfm2d_4x4_neon(const int16_t *input, int32_t *output,
                                      int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 4);

  int16x4_t buf0[4], buf1[4];
  switch (tx_type) {
    case DCT_DCT:
      fdct4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fdct4x4_row_neon(buf1, output, 4, 13);
      break;
    case ADST_DCT:
      fadst4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fdct4x4_row_neon(buf1, output, 4, 13);
      break;
    case DCT_ADST:
      fdct4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fadst4x4_row_neon(buf1, output, 4, 13);
      break;
    case ADST_ADST:
      fadst4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fadst4x4_row_neon(buf1, output, 4, 13);
      break;
    case FLIPADST_DCT:
      fadst4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fdct4x4_row_neon(buf1, output, 4, 13);
      break;
    case DCT_FLIPADST:
      fdct4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      flip_buf_4_neon(buf1, buf0, 4);
      fadst4x4_row_neon(buf0, output, 4, 13);
      break;
    case FLIPADST_FLIPADST:
      fadst4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      flip_buf_4_neon(buf1, buf0, 4);
      fadst4x4_row_neon(buf0, output, 4, 13);
      break;
    case ADST_FLIPADST:
      fadst4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      flip_buf_4_neon(buf1, buf0, 4);
      fadst4x4_row_neon(buf0, output, 4, 13);
      break;
    case FLIPADST_ADST:
      fadst4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fadst4x4_row_neon(buf1, output, 4, 13);
      break;
    case IDTX:
      fidentity4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fidentity4x4_row_neon(buf1, output, 4, 13);
      break;
    case V_DCT:
      fdct4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fidentity4x4_row_neon(buf1, output, 4, 13);
      break;
    case H_DCT:
      fidentity4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fdct4x4_row_neon(buf1, output, 4, 13);
      break;
    case V_ADST:
      fadst4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fidentity4x4_row_neon(buf1, output, 4, 13);
      break;
    case H_ADST:
      fidentity4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fadst4x4_row_neon(buf1, output, 4, 13);
      break;
    case V_FLIPADST:
      fadst4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      fidentity4x4_row_neon(buf1, output, 4, 13);
      break;
    case H_FLIPADST:
      fidentity4x4_col_neon(input, buf0, stride, 13);
      transpose_arrays_s16_4x4(buf0, buf1);
      flip_buf_4_neon(buf1, buf0, 4);
      fadst4x4_row_neon(buf0, output, 4, 13);
      break;
  }
}

static void lowbd_fwd_txfm2d_4x8_neon(const int16_t *input, int32_t *output,
                                      int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x4_t buf0[8];
  int16x8_t buf1[4];
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 8);

  switch (vtx_tab[tx_type]) {
    case DCT_1D: fdct4x8_col_impl_neon(input, buf0, stride, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst4x8_col_impl_neon(input, buf0, stride, 13); break;
    default:
      assert(vtx_tab[tx_type] == IDTX_1D);
      fidentity4x8_col_impl_neon(input, buf0, stride, 13);
      break;
  }
  shift_right_1_round_s16_x4(buf0, buf0, 8);
  transpose_arrays_s16_4x8(buf0, buf1);

  if (lr_flip) {
    flip_buf_8_inplace_neon(buf1, 4);
  }
  switch (htx_tab[tx_type]) {
    case DCT_1D: fdct8x4_row_rect_impl_neon(buf1, output, 8, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst8x4_row_rect_impl_neon(buf1, output, 8, 13); break;
    default:
      assert(htx_tab[tx_type] == IDTX_1D);
      fidentity8x4_row_rect_impl_neon(buf1, output, 8, 13);
      break;
  }
}

static void lowbd_fwd_txfm2d_4x16_neon(const int16_t *input, int32_t *output,
                                       int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x4_t buf0[16];
  int16x8_t buf1[8];
  int ud_flip, lr_flip;

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 16);
  switch (vtx_tab[tx_type]) {
    case DCT_1D: fdct4x16_col_impl_neon(input, buf0, stride, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst4x16_col_impl_neon(input, buf0, stride, 13); break;
    default:
      assert(vtx_tab[tx_type] == IDTX_1D);
      fidentity4x16_col_impl_neon(input, buf0, stride, 13);
      break;
  }
  shift_right_1_round_s16_x4(buf0, buf0, 16);
  transpose_arrays_s16_4x8(buf0, buf1);
  transpose_arrays_s16_4x8(buf0 + 8, buf1 + 4);

  if (lr_flip) {
    flip_buf_8_inplace_neon(buf1, 4);
    flip_buf_8_inplace_neon(buf1 + 4, 4);
  }
  switch (htx_tab[tx_type]) {
    case DCT_1D: {
      int i = 0;
      do {
        fdct8x4_row_impl_neon(buf1 + 4 * i, output + 8 * i, 16, 12);
      } while (++i != 2);
      break;
    }
    case ADST_1D:
    case FLIPADST_1D: {
      int i = 0;
      do {
        fadst8x4_row_impl_neon(buf1 + 4 * i, output + 8 * i, 16, 12);
      } while (++i != 2);
      break;
    }
    default: {
      assert(htx_tab[tx_type] == IDTX_1D);
      int i = 0;
      do {
        fidentity8x4_row_impl_neon(buf1 + 4 * i, output + 8 * i, 16, 12);
      } while (++i != 2);
      break;
    }
  }
}

static void lowbd_fwd_txfm2d_8x4_neon(const int16_t *input, int32_t *output,
                                      int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[4];
  int16x4_t buf1[8];
  int ud_flip, lr_flip;

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 4);
  switch (vtx_tab[tx_type]) {
    case DCT_1D: fdct8x4_col_impl_neon(input, buf0, stride, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst8x4_col_impl_neon(input, buf0, stride, 13); break;
    default:
      assert(vtx_tab[tx_type] == IDTX_1D);
      fidentity8x4_col_impl_neon(input, buf0, stride, 13);
      break;
  }
  shift_right_1_round_s16_x8(buf0, buf0, 4);
  transpose_arrays_s16_8x4(buf0, buf1);

  if (lr_flip) {
    flip_buf_4_inplace_neon(buf1, 8);
  }
  switch (htx_tab[tx_type]) {
    case DCT_1D: fdct4x8_row_rect_impl_neon(buf1, output, 4, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst4x8_row_rect_impl_neon(buf1, output, 4, 13); break;
    default:
      assert(htx_tab[tx_type] == IDTX_1D);
      fidentity4x8_row_rect_impl_neon(buf1, output, 4, 13);
      break;
  }
}

static void lowbd_fwd_txfm2d_8x8_neon(const int16_t *input, int32_t *output,
                                      int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[8], buf1[8];
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 8);

  switch (vtx_tab[tx_type]) {
    case DCT_1D: fdct8x8_col_impl_neon(input, buf0, stride, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst8x8_col_impl_neon(input, buf0, stride, 13); break;
    default:
      assert(vtx_tab[tx_type] == IDTX_1D);
      fidentity8x8_col_impl_neon(input, buf0, stride, 13);
      break;
  }
  shift_right_1_round_s16_x8(buf0, buf0, 8);
  transpose_arrays_s16_8x8(buf0, buf1);

  if (lr_flip) {
    flip_buf_8_inplace_neon(buf1, 8);
  }
  switch (htx_tab[tx_type]) {
    case DCT_1D: fdct8x8_row_impl_neon(buf1, output, 8, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst8x8_row_impl_neon(buf1, output, 8, 13); break;
    default:
      assert(htx_tab[tx_type] == IDTX_1D);
      fidentity8x8_row_impl_neon(buf1, output, 8, 13);
      break;
  }
}

static void lowbd_fwd_txfm2d_8x16_neon(const int16_t *input, int32_t *output,
                                       int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[16], buf1[16];
  int ud_flip, lr_flip;

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 16);
  switch (vtx_tab[tx_type]) {
    case DCT_1D: fdct8x16_col_impl_neon(input, buf0, stride, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst8x16_col_impl_neon(input, buf0, stride, 13); break;
    default:
      assert(vtx_tab[tx_type] == IDTX_1D);
      fidentity8x16_col_impl_neon(input, buf0, stride, 13);
      break;
  }
  shift_right_2_round_transpose_8x8_neon(buf0, buf1);
  shift_right_2_round_transpose_8x8_neon(buf0 + 8, buf1 + 8);

  if (lr_flip) {
    flip_buf_8_inplace_neon(buf1, 8);
    flip_buf_8_inplace_neon(buf1 + 8, 8);
  }
  switch (htx_tab[tx_type]) {
    case DCT_1D: {
      int i = 0;
      do {
        fdct8x8_row_rect_impl_neon(buf1 + 8 * i, output + 8 * i, 16, 13);
      } while (++i != 2);
      break;
    }
    case ADST_1D:
    case FLIPADST_1D: {
      int i = 0;
      do {
        fadst8x8_row_rect_impl_neon(buf1 + 8 * i, output + 8 * i, 16, 13);
      } while (++i != 2);
      break;
    }
    default: {
      assert(htx_tab[tx_type] == IDTX_1D);
      int i = 0;
      do {
        fidentity8x8_row_rect_impl_neon(buf1 + 8 * i, output + 8 * i, 16, 13);
      } while (++i != 2);
      break;
    }
  }
}

static void lowbd_fwd_txfm2d_8x32_neon(const int16_t *input, int32_t *output,
                                       int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[32], buf1[32];
  const col_transform_1d_lbd_8_neon col_txfm = col_txfm8x32_arr[tx_type];
  const row_transform_1d_lbd_8_neon row_txfm = row_txfm8x8_arr[tx_type];
  int ud_flip, lr_flip;

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 32);
  col_txfm(input, buf0, stride, 12);
  for (int j = 0; j < 4; ++j) {
    shift_right_2_round_transpose_8x8_neon(buf0 + 8 * j, buf1 + 8 * j);
  }

  for (int i = 0; i < 4; i++) {
    if (lr_flip) {
      flip_buf_8_neon(buf1 + 8 * i, buf0, 8);
      row_txfm(buf0, output + 8 * i, 32, 12);
    } else {
      int16x8_t *buf = buf1 + 8 * i;
      row_txfm(buf, output + 8 * i, 32, 12);
    }
  }
}

static void lowbd_fwd_txfm2d_16x4_neon(const int16_t *input, int32_t *output,
                                       int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[4];
  int16x4_t buf1[16];
  int ud_flip, lr_flip;

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 4);
  switch (vtx_tab[tx_type]) {
    case DCT_1D: {
      int i = 0;
      do {
        fdct8x4_col_impl_neon(input + 8 * i, buf0, stride, 13);
        shift_right_1_round_s16_x8(buf0, buf0, 4);
        transpose_arrays_s16_8x4(buf0, buf1 + 8 * i);
      } while (++i != 2);
      break;
    }
    case ADST_1D:
    case FLIPADST_1D: {
      int i = 0;
      do {
        fadst8x4_col_impl_neon(input + 8 * i, buf0, stride, 13);
        shift_right_1_round_s16_x8(buf0, buf0, 4);
        transpose_arrays_s16_8x4(buf0, buf1 + 8 * i);
      } while (++i != 2);
      break;
    }
    default: {
      assert(vtx_tab[tx_type] == IDTX_1D);
      int i = 0;
      do {
        fidentity8x4_col_impl_neon(input + 8 * i, buf0, stride, 13);
        shift_right_1_round_s16_x8(buf0, buf0, 4);
        transpose_arrays_s16_8x4(buf0, buf1 + 8 * i);
      } while (++i != 2);
      break;
    }
  }

  if (lr_flip) {
    flip_buf_4_inplace_neon(buf1, 16);
  }
  switch (htx_tab[tx_type]) {
    case DCT_1D: fdct4x16_row_impl_neon(buf1, output, 4, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst4x16_row_impl_neon(buf1, output, 4, 13); break;
    default:
      assert(htx_tab[tx_type] == IDTX_1D);
      fidentity4x16_row_impl_neon(buf1, output, 4, 13);
      break;
  }
}

static void lowbd_fwd_txfm2d_16x8_neon(const int16_t *input, int32_t *output,
                                       int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[8], buf1[16];
  int ud_flip, lr_flip;

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 8);
  switch (vtx_tab[tx_type]) {
    case DCT_1D: {
      int i = 0;
      do {
        fdct8x8_col_impl_neon(input + 8 * i, buf0, stride, 13);
        shift_right_2_round_transpose_8x8_neon(buf0, buf1 + 8 * i);
      } while (++i != 2);
      break;
    }
    case ADST_1D:
    case FLIPADST_1D: {
      int i = 0;
      do {
        fadst8x8_col_impl_neon(input + 8 * i, buf0, stride, 13);
        shift_right_2_round_transpose_8x8_neon(buf0, buf1 + 8 * i);
      } while (++i != 2);
      break;
    }
    default: {
      assert(vtx_tab[tx_type] == IDTX_1D);
      int i = 0;
      do {
        fidentity8x8_col_impl_neon(input + 8 * i, buf0, stride, 13);
        shift_right_2_round_transpose_8x8_neon(buf0, buf1 + 8 * i);
      } while (++i != 2);
      break;
    }
  }

  if (lr_flip) {
    flip_buf_8_inplace_neon(buf1, 16);
  }
  switch (htx_tab[tx_type]) {
    case DCT_1D: fdct8x16_row_rect_impl_neon(buf1, output, 8, 13); break;
    case ADST_1D:
    case FLIPADST_1D: fadst8x16_row_rect_impl_neon(buf1, output, 8, 13); break;
    default:
      assert(htx_tab[tx_type] == IDTX_1D);
      fidentity8x16_row_rect_impl_neon(buf1, output, 8, 13);
      break;
  }
}

static void lowbd_fwd_txfm2d_16x16_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[16], buf1[32];
  const col_transform_1d_lbd_8_neon col_txfm = col_txfm8x16_arr[tx_type];
  const row_transform_1d_lbd_8_neon row_txfm = row_txfm8x16_arr[tx_type];
  int ud_flip, lr_flip;

  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 16);
  for (int i = 0; i < 2; i++) {
    col_txfm(input + 8 * i, buf0, stride, 13);
    shift_right_2_round_transpose_8x8_neon(buf0, buf1 + 0 * 16 + 8 * i);
    shift_right_2_round_transpose_8x8_neon(buf0 + 8, buf1 + 1 * 16 + 8 * i);
  }

  for (int i = 0; i < 2; i++) {
    if (lr_flip) {
      flip_buf_8_neon(buf1 + 16 * i, buf0, 16);
      row_txfm(buf0, output + 8 * i, 16, 12);
    } else {
      int16x8_t *buf = buf1 + 16 * i;
      row_txfm(buf, output + 8 * i, 16, 12);
    }
  }
}

static void lowbd_fwd_txfm2d_16x32_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[32], buf1[64];
  const col_transform_1d_lbd_8_neon col_txfm = col_txfm8x32_arr[tx_type];
  const row_transform_1d_lbd_8_neon row_txfm = row_rect_txfm8x16_arr[tx_type];

  if (col_txfm == NULL || row_txfm == NULL) {
    av1_fwd_txfm2d_16x32_c(input, output, stride, tx_type, bd);
    return;
  }

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 32);
  for (int i = 0; i < 2; i++) {
    col_txfm(input + 8 * i, buf0, stride, 12);
    for (int j = 0; j < 4; ++j) {
      shift_right_4_round_transpose_8x8_neon(buf0 + 8 * j,
                                             buf1 + 16 * j + 8 * i);
    }
  }

  for (int i = 0; i < 4; i++) {
    if (lr_flip) {
      flip_buf_8_neon(buf1 + 16 * i, buf0, 16);
      row_txfm(buf0, output + 8 * i, 32, 13);
    } else {
      int16x8_t *buf = buf1 + 16 * i;
      row_txfm(buf, output + 8 * i, 32, 13);
    }
  }
}

static void lowbd_fwd_txfm2d_32x8_neon(const int16_t *input, int32_t *output,
                                       int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[8], buf1[32];
  const row_transform_1d_lbd_8_neon row_txfm = row_txfm8x32_arr[tx_type];
  assert(row_txfm != NULL);

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 8);
  switch (vtx_tab[tx_type]) {
    case DCT_1D: {
      int i = 0;
      do {
        fdct8x8_col_impl_neon(input + 8 * i, buf0, stride, 13);
        shift_right_2_round_transpose_8x8_neon(buf0, buf1 + 8 * i);
      } while (++i != 4);
      break;
    }
    default: {
      assert(vtx_tab[tx_type] == IDTX_1D);
      int i = 0;
      do {
        fidentity8x8_col_impl_neon(input + 8 * i, buf0, stride, 13);
        shift_right_2_round_transpose_8x8_neon(buf0, buf1 + 8 * i);
      } while (++i != 4);
      break;
    }
  }

  if (lr_flip) {
    flip_buf_8_inplace_neon(buf1, 32);
  }
  row_txfm(buf1, output, 8, 12);
}

static void lowbd_fwd_txfm2d_32x16_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[32], buf1[64];
  const col_transform_1d_lbd_8_neon col_txfm = col_txfm8x16_arr[tx_type];
  const row_transform_1d_lbd_8_neon row_txfm = row_rect_txfm8x32_arr[tx_type];

  if (col_txfm == NULL || row_txfm == NULL) {
    av1_fwd_txfm2d_32x16_c(input, output, stride, tx_type, bd);
    return;
  }

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 16);
  for (int i = 0; i < 4; i++) {
    col_txfm(input + 8 * i, buf0, stride, 13);
    shift_right_4_round_transpose_8x8_neon(buf0, buf1 + 0 * 32 + 8 * i);
    shift_right_4_round_transpose_8x8_neon(buf0 + 8, buf1 + 1 * 32 + 8 * i);
  }

  for (int i = 0; i < 2; i++) {
    if (lr_flip) {
      flip_buf_8_neon(buf1 + 32 * i, buf0, 32);
      row_txfm(buf0, output + 8 * i, 16, 13);
    } else {
      int16x8_t *buf = buf1 + 32 * i;
      row_txfm(buf, output + 8 * i, 16, 13);
    }
  }
}

static void lowbd_fwd_txfm2d_32x32_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  int16x8_t buf0[32], buf1[128];
  const col_transform_1d_lbd_8_neon col_txfm = col_txfm8x32_arr[tx_type];
  const row_transform_1d_lbd_8_neon row_txfm = row_txfm8x32_arr[tx_type];

  if (col_txfm == NULL || row_txfm == NULL) {
    av1_fwd_txfm2d_32x32_c(input, output, stride, tx_type, bd);
    return;
  }

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  ud_adjust_input_and_stride(ud_flip, &input, &stride, 32);
  for (int i = 0; i < 4; i++) {
    col_txfm(input + 8 * i, buf0, stride, 12);
    for (int j = 0; j < 4; ++j) {
      shift_right_4_round_transpose_8x8_neon(buf0 + 8 * j,
                                             buf1 + 32 * j + 8 * i);
    }
  }

  for (int i = 0; i < 4; i++) {
    if (lr_flip) {
      flip_buf_8_neon(buf1 + 32 * i, buf0, 32);
      row_txfm(buf0, output + 8 * i, 32, 12);
    } else {
      int16x8_t *buf = buf1 + 32 * i;
      row_txfm(buf, output + 8 * i, 32, 12);
    }
  }
}

static void lowbd_fwd_txfm2d_64x16_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  (void)tx_type;
  assert(tx_type == DCT_DCT);
  int16x8_t buf0[16], buf1[128];

  for (int i = 0; i < 8; i++) {
    fdct8x16_col_impl_neon(input + 8 * i, buf0, stride, 13);
    for (int j = 0; j < 2; ++j) {
      shift_right_4_round_transpose_8x8_neon(buf0 + j * 8,
                                             buf1 + j * 64 + 8 * i);
    }
  }

  for (int i = 0; i < 2; i++) {
    int16x8_t *buf = buf1 + 64 * i;
    butterfly_dct_pre_inplace_s16_x8(buf, 64);
    fdct8x64_stages2_to_11_neon(buf, cospi_arr_q13(12), cospi32_x4_val(12));
    store_buffer_s16_x8(buf, output + 8 * i, 16, 32);
  }
  // Zero out the bottom 16x32 area.
  memset(output + 16 * 32, 0, 16 * 32 * sizeof(*output));
}

static void lowbd_fwd_txfm2d_16x64_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  (void)tx_type;
  assert(tx_type == DCT_DCT);
  int16x8_t buf0[64], buf1[64];

  for (int i = 0; i < 2; i++) {
    load_and_butterfly_dct_pre_s16_x8(input + 8 * i, stride, buf0, 64);
    fdct8x64_stages2_to_11_neon(buf0, cospi_arr_q13(13), cospi32_x4_val(13));
    for (int j = 0; j < 4; ++j) {
      shift_right_2_round_transpose_8x8_neon(buf0 + j * 8,
                                             buf1 + j * 16 + 8 * i);
    }
  }

  for (int i = 0; i < 4; i++) {
    int16x8_t *buf = buf1 + 16 * i;
    fdct8x16_neon(buf, buf, 12);
    store_buffer_s16_x8(buf, output + 8 * i, 32, 16);
  }
}

// Marked AOM_NOINLINE to prevent inlining and avoid register spills in
// 32x64 transforms. Expects stage-1 butterfly_dct_pre already in x[0..31];
// computes stages 2..9 in-place.
static AOM_NOINLINE void fdct32_stages2_to_9_neon(int32x4_t *x, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x4_t cospi32 = vld1_s16(&cospi[4 * 0]);
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);

  // stage 2 (even half)
  butterfly_dct_pre_inplace_s32_x4(x, 16);

  // stages 3..6 on x[0..7]
  {
    int32x4_t v[8];
    for (int i = 0; i < 8; ++i) v[i] = x[i];
    butterfly_dct_pre_inplace_s32_x4(v, 8);
    butterfly_dct_pre_inplace_s32_x4(v, 4);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[6], v[5], &v[6], &v[5]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[0], v[1], &v[0], &v[1]);
    butterfly_s32_s32_x4_0112_neon(cospi16, v[3], v[2], &v[2], &v[3]);
    butterfly_dct_post_inplace_s32_x4(v + 4, 4);
    const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi8_24), v[7], v[4], &v[4],
                                   &v[7]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi8_24), v[6], v[5], &v[5],
                                   &v[6]);
    for (int i = 0; i < 8; ++i) x[i] = v[i];
  }

  // stages 3..7 on x[8..15]
  {
    int32x4_t v[8];
    for (int i = 0; i < 8; ++i) v[i] = x[8 + i];
    butterfly_s32_s32_x4_0112_neon(cospi32, v[5], v[2], &v[5], &v[2]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[4], v[3], &v[4], &v[3]);
    butterfly_dct_post_inplace_s32_x4(v, 8);
    butterfly_s32_s32_x4_0112_neon(cospi16, v[6], v[1], &v[6], &v[1]);
    butterfly_s32_s32_x4_1223_neon(cospi16, v[5], v[2], &v[5], &v[2]);
    butterfly_dct_post_inplace_s32_x4(v, 4);
    butterfly_dct_post_inplace_s32_x4(v + 4, 4);
    const int16x8_t cospi4_12 = vld1q_s16(&cospi[4 * 4]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi4_12), v[7], v[0], &x[8],
                                   &x[15]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi4_12), v[4], v[3], &x[11],
                                   &x[12]);
    const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi20_28), v[5], v[2], &x[10],
                                   &x[13]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi20_28), v[6], v[1], &x[9],
                                   &x[14]);
  }

  // stages 2..8 on x[16..31]
  {
    int32x4_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = x[16 + i];
    butterfly_s32_s32_x4_0112_neon(cospi32, v[11], v[4], &v[11], &v[4]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[10], v[5], &v[10], &v[5]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[9], v[6], &v[9], &v[6]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[8], v[7], &v[8], &v[7]);
    butterfly_dct_post_inplace_s32_x4(v, 16);
    butterfly_s32_s32_x4_0112_neon(cospi16, v[13], v[2], &v[13], &v[2]);
    butterfly_s32_s32_x4_0112_neon(cospi16, v[12], v[3], &v[12], &v[3]);
    butterfly_s32_s32_x4_1223_neon(cospi16, v[11], v[4], &v[11], &v[4]);
    butterfly_s32_s32_x4_1223_neon(cospi16, v[10], v[5], &v[10], &v[5]);
    butterfly_dct_post_inplace_s32_x4(v, 8);
    butterfly_dct_post_inplace_s32_x4(v + 8, 8);
    const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi8_24), v[14], v[1], &v[14],
                                   &v[1]);
    butterfly_s32_s32_x4_1223_neon(vget_low_s16(cospi8_24), v[13], v[2], &v[13],
                                   &v[2]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi8_24), v[10], v[5],
                                   &v[10], &v[5]);
    butterfly_s32_s32_x4_0332_neon(vget_high_s16(cospi8_24), v[9], v[6], &v[9],
                                   &v[6]);
    butterfly_dct_post_inplace_s32_x4(v + 0, 4);
    butterfly_dct_post_inplace_s32_x4(v + 4, 4);
    butterfly_dct_post_inplace_s32_x4(v + 8, 4);
    butterfly_dct_post_inplace_s32_x4(v + 12, 4);
    const int16x8_t cospi2_6 = vld1q_s16(&cospi[4 * 8]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi2_6), v[15], v[0], &x[16],
                                   &x[31]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi2_6), v[8], v[7], &x[23],
                                   &x[24]);
    const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi10_14), v[11], v[4],
                                   &x[20], &x[27]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi10_14), v[12], v[3],
                                   &x[19], &x[28]);
    const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi18_22), v[13], v[2],
                                   &x[18], &x[29]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi18_22), v[10], v[5],
                                   &x[21], &x[26]);
    const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi26_30), v[9], v[6], &x[22],
                                   &x[25]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi26_30), v[14], v[1],
                                   &x[17], &x[30]);
  }

  // stage 9: 5-bit bit-reversal swaps on x[0..31]
#define SWAP_S32X4(a, b)      \
  do {                        \
    const int32x4_t t = x[a]; \
    x[a] = x[b];              \
    x[b] = t;                 \
  } while (0)
  SWAP_S32X4(1, 16);
  SWAP_S32X4(2, 8);
  SWAP_S32X4(3, 24);
  SWAP_S32X4(5, 20);
  SWAP_S32X4(6, 12);
  SWAP_S32X4(7, 28);
  SWAP_S32X4(9, 18);
  SWAP_S32X4(11, 26);
  SWAP_S32X4(13, 22);
  SWAP_S32X4(15, 30);
  SWAP_S32X4(19, 25);
  SWAP_S32X4(23, 29);
#undef SWAP_S32X4
}

// Marked AOM_NOINLINE to prevent inlining and avoid register spills in
// 64x64 / 64x32 transforms. Expects stage-1 butterfly_dct_pre already in
// x[0..63]; computes stages 2..11 in-place and outputs low 32 bands in
// x[0..31].
static AOM_NOINLINE void fdct64_stages2_to_11_neon(int32x4_t *x, int cos_bit) {
  const int16_t *cospi = cospi_arr_q13(cos_bit);
  const int16x4_t cospi32 = vld1_s16(&cospi[4 * 0]);
  const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);

  // stage 2 (even half)
  butterfly_dct_pre_inplace_s32_x4(x, 32);

  // stages 3..8 on x[0..15]
  {
    int32x4_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = x[i];
    butterfly_dct_pre_inplace_s32_x4(v, 16);

    // v[0..7]: stages 4..7
    butterfly_dct_pre_inplace_s32_x4(v, 8);
    butterfly_dct_pre_inplace_s32_x4(v, 4);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[6], v[5], &v[6], &v[5]);
    v[0] = butterfly_s32_s32_x4_0112_out0_neon(cospi32, v[0], v[1]);
    v[2] = butterfly_s32_s32_x4_0112_out0_neon(cospi16, v[3], v[2]);
    butterfly_dct_post_inplace_s32_x4(v + 4, 4);
    const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
    v[4] = butterfly_s32_s32_x4_0112_out0_neon(vget_low_s16(cospi8_24), v[7],
                                               v[4]);
    v[6] = butterfly_s32_s32_x4_1003_out1_neon(vget_high_s16(cospi8_24), v[6],
                                               v[5]);
    x[0] = v[0];
    x[2] = v[2];
    x[4] = v[4];
    x[6] = v[6];

    // v[8..15]: stages 4..8
    butterfly_s32_s32_x4_0112_neon(cospi32, v[13], v[10], &v[13], &v[10]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[12], v[11], &v[12], &v[11]);
    butterfly_dct_post_inplace_s32_x4(v + 8, 8);
    butterfly_s32_s32_x4_0112_neon(cospi16, v[14], v[9], &v[14], &v[9]);
    butterfly_s32_s32_x4_1223_neon(cospi16, v[13], v[10], &v[13], &v[10]);
    butterfly_dct_post_inplace_s32_x4(v + 8, 4);
    butterfly_dct_post_inplace_s32_x4(v + 12, 4);
    const int16x8_t cospi4_12 = vld1q_s16(&cospi[4 * 4]);
    v[8] = butterfly_s32_s32_x4_0112_out0_neon(vget_low_s16(cospi4_12), v[15],
                                               v[8]);
    v[12] = butterfly_s32_s32_x4_1003_out1_neon(vget_high_s16(cospi4_12), v[12],
                                                v[11]);
    const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
    v[10] = butterfly_s32_s32_x4_0112_out0_neon(vget_low_s16(cospi20_28), v[13],
                                                v[10]);
    v[14] = butterfly_s32_s32_x4_1003_out1_neon(vget_high_s16(cospi20_28),
                                                v[14], v[9]);
    x[8] = v[8];
    x[10] = v[10];
    x[12] = v[12];
    x[14] = v[14];
  }

  // stages 3..9 on x[16..31]
  {
    int32x4_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = x[16 + i];
    butterfly_s32_s32_x4_0112_neon(cospi32, v[11], v[4], &v[11], &v[4]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[10], v[5], &v[10], &v[5]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[9], v[6], &v[9], &v[6]);
    butterfly_s32_s32_x4_0112_neon(cospi32, v[8], v[7], &v[8], &v[7]);
    butterfly_dct_post_inplace_s32_x4(v, 16);
    butterfly_s32_s32_x4_0112_neon(cospi16, v[13], v[2], &v[13], &v[2]);
    butterfly_s32_s32_x4_0112_neon(cospi16, v[12], v[3], &v[12], &v[3]);
    butterfly_s32_s32_x4_1223_neon(cospi16, v[11], v[4], &v[11], &v[4]);
    butterfly_s32_s32_x4_1223_neon(cospi16, v[10], v[5], &v[10], &v[5]);
    butterfly_dct_post_inplace_s32_x4(v, 8);
    butterfly_dct_post_inplace_s32_x4(v + 8, 8);
    const int16x8_t cospi8_24 = vld1q_s16(&cospi[4 * 2]);
    butterfly_s32_s32_x4_0112_neon(vget_low_s16(cospi8_24), v[14], v[1], &v[14],
                                   &v[1]);
    butterfly_s32_s32_x4_1223_neon(vget_low_s16(cospi8_24), v[13], v[2], &v[13],
                                   &v[2]);
    butterfly_s32_s32_x4_1003_neon(vget_high_s16(cospi8_24), v[10], v[5],
                                   &v[10], &v[5]);
    butterfly_s32_s32_x4_0332_neon(vget_high_s16(cospi8_24), v[9], v[6], &v[9],
                                   &v[6]);
    butterfly_dct_post_inplace_s32_x4(v + 0, 4);
    butterfly_dct_post_inplace_s32_x4(v + 4, 4);
    butterfly_dct_post_inplace_s32_x4(v + 8, 4);
    butterfly_dct_post_inplace_s32_x4(v + 12, 4);
    const int16x8_t cospi2_6 = vld1q_s16(&cospi[4 * 8]);
    x[16] = butterfly_s32_s32_x4_0112_out0_neon(vget_low_s16(cospi2_6), v[15],
                                                v[0]);
    x[24] = butterfly_s32_s32_x4_1003_out1_neon(vget_high_s16(cospi2_6), v[8],
                                                v[7]);
    const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
    x[20] = butterfly_s32_s32_x4_0112_out0_neon(vget_low_s16(cospi10_14), v[11],
                                                v[4]);
    x[28] = butterfly_s32_s32_x4_1003_out1_neon(vget_high_s16(cospi10_14),
                                                v[12], v[3]);
    const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
    x[18] = butterfly_s32_s32_x4_0112_out0_neon(vget_low_s16(cospi18_22), v[13],
                                                v[2]);
    x[26] = butterfly_s32_s32_x4_1003_out1_neon(vget_high_s16(cospi18_22),
                                                v[10], v[5]);
    const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);
    x[22] = butterfly_s32_s32_x4_0112_out0_neon(vget_low_s16(cospi26_30), v[9],
                                                v[6]);
    x[30] = butterfly_s32_s32_x4_1003_out1_neon(vget_high_s16(cospi26_30),
                                                v[14], v[1]);
  }

  // stage 11 even-index bit-reversal swaps on x[0..30]
  {
    int32x4_t tmp = x[2];
    x[2] = x[16];
    x[16] = tmp;
    tmp = x[4];
    x[4] = x[8];
    x[8] = tmp;
    tmp = x[6];
    x[6] = x[24];
    x[24] = tmp;
    tmp = x[10];
    x[10] = x[20];
    x[20] = tmp;
    tmp = x[14];
    x[14] = x[28];
    x[28] = tmp;
    tmp = x[22];
    x[22] = x[26];
    x[26] = tmp;
  }

  // stages 2..5 on x[32..63] fused in closed 8-vector blocks.
  // Iteration k owns {32+k, 39-k, 40+k, 47-k, 48+k, 55-k, 56+k, 63-k}:
  // a = x[32..39], b = x[40..47], c = x[48..55], d = x[56..63].
  for (int k = 0; k < 4; ++k) {
    int32x4_t a0 = x[32 + k], a1 = x[39 - k];
    int32x4_t b0 = x[40 + k], b1 = x[47 - k];
    int32x4_t c0 = x[48 + k], c1 = x[55 - k];
    int32x4_t d0 = x[56 + k], d1 = x[63 - k];
    butterfly_s32_s32_x4_0112_neon(cospi32, c1, b0, &c1, &b0);
    butterfly_s32_s32_x4_0112_neon(cospi32, c0, b1, &c0, &b1);
    int32x4_t t0 = vqaddq_s32(a0, b1);
    int32x4_t t1 = vqsubq_s32(a0, b1);
    a0 = t0;
    b1 = t1;
    t0 = vqaddq_s32(a1, b0);
    t1 = vqsubq_s32(a1, b0);
    a1 = t0;
    b0 = t1;
    t0 = vqsubq_s32(d1, c0);
    t1 = vqaddq_s32(d1, c0);
    c0 = t0;
    d1 = t1;
    t0 = vqsubq_s32(d0, c1);
    t1 = vqaddq_s32(d0, c1);
    c1 = t0;
    d0 = t1;
    butterfly_s32_s32_x4_0112_neon(cospi16, d0, a1, &d0, &a1);
    butterfly_s32_s32_x4_1223_neon(cospi16, c1, b0, &c1, &b0);
    x[32 + k] = vqaddq_s32(a0, a1);
    x[39 - k] = vqsubq_s32(a0, a1);
    x[40 + k] = vqsubq_s32(b1, b0);
    x[47 - k] = vqaddq_s32(b1, b0);
    x[48 + k] = vqaddq_s32(c0, c1);
    x[55 - k] = vqsubq_s32(c0, c1);
    x[56 + k] = vqsubq_s32(d1, d0);
    x[63 - k] = vqaddq_s32(d1, d0);
  }

  // stages 6..10 half 1: x[32..39, 56..63]
  {
    int32x4_t v[16];
    for (int i = 0; i < 8; ++i) {
      v[i] = x[32 + i];
      v[8 + i] = x[56 + i];
    }
    const int16x4_t cospi8 = vld1_s16(&cospi[4 * 2]);
    butterfly_s32_s32_x4_0112_neon(cospi8, v[13], v[2], &v[13], &v[2]);
    butterfly_s32_s32_x4_0112_neon(cospi8, v[12], v[3], &v[12], &v[3]);
    butterfly_s32_s32_x4_1223_neon(cospi8, v[11], v[4], &v[11], &v[4]);
    butterfly_s32_s32_x4_1223_neon(cospi8, v[10], v[5], &v[10], &v[5]);
    butterfly_dct_post_inplace_s32_x4(v + 0, 8);
    butterfly_dct_post_inplace_s32_x4(v + 8, 8);
    const int16x4_t cospi4 = vld1_s16(&cospi[4 * 4]);
    butterfly_s32_s32_x4_0112_neon(cospi4, v[14], v[1], &v[14], &v[1]);
    butterfly_s32_s32_x4_1223_neon(cospi4, v[13], v[2], &v[13], &v[2]);
    const int16x4_t cospi28 = vld1_s16(&cospi[4 * 7]);
    butterfly_s32_s32_x4_1003_neon(cospi28, v[10], v[5], &v[10], &v[5]);
    butterfly_s32_s32_x4_0332_neon(cospi28, v[9], v[6], &v[9], &v[6]);
    butterfly_dct_post_inplace_s32_x4(v + 0, 4);
    butterfly_dct_post_inplace_s32_x4(v + 4, 4);
    butterfly_dct_post_inplace_s32_x4(v + 8, 4);
    butterfly_dct_post_inplace_s32_x4(v + 12, 4);
    x[1] = butterfly_s32_s32_x4_0112_out0_neon(vld1_s16(&cospi[4 * 16]), v[15],
                                               v[0]);
    x[31] = butterfly_s32_s32_x4_1003_out1_neon(vld1_s16(&cospi[4 * 31]), v[14],
                                                v[1]);
    x[17] = butterfly_s32_s32_x4_0112_out0_neon(vld1_s16(&cospi[4 * 24]), v[13],
                                                v[2]);
    x[15] = butterfly_s32_s32_x4_1003_out1_neon(vld1_s16(&cospi[4 * 23]), v[12],
                                                v[3]);
    x[9] = butterfly_s32_s32_x4_0112_out0_neon(vld1_s16(&cospi[4 * 20]), v[11],
                                               v[4]);
    x[23] = butterfly_s32_s32_x4_1003_out1_neon(vld1_s16(&cospi[4 * 27]), v[10],
                                                v[5]);
    x[25] = butterfly_s32_s32_x4_0112_out0_neon(vld1_s16(&cospi[4 * 28]), v[9],
                                                v[6]);
    x[7] = butterfly_s32_s32_x4_1003_out1_neon(vld1_s16(&cospi[4 * 19]), v[8],
                                               v[7]);
  }

  // stages 6..10 half 2: x[40..55]
  {
    int32x4_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = x[40 + i];
    const int16x4_t cospi24 = vld1_s16(&cospi[4 * 3]);
    butterfly_s32_s32_x4_1003_neon(cospi24, v[13], v[2], &v[13], &v[2]);
    butterfly_s32_s32_x4_1003_neon(cospi24, v[12], v[3], &v[12], &v[3]);
    butterfly_s32_s32_x4_0332_neon(cospi24, v[11], v[4], &v[11], &v[4]);
    butterfly_s32_s32_x4_0332_neon(cospi24, v[10], v[5], &v[10], &v[5]);
    butterfly_dct_post_inplace_s32_x4(v + 0, 8);
    butterfly_dct_post_inplace_s32_x4(v + 8, 8);
    const int16x4_t cospi20 = vld1_s16(&cospi[4 * 6]);
    butterfly_s32_s32_x4_0112_neon(cospi20, v[14], v[1], &v[14], &v[1]);
    butterfly_s32_s32_x4_1223_neon(cospi20, v[13], v[2], &v[13], &v[2]);
    const int16x4_t cospi12 = vld1_s16(&cospi[4 * 5]);
    butterfly_s32_s32_x4_1003_neon(cospi12, v[10], v[5], &v[10], &v[5]);
    butterfly_s32_s32_x4_0332_neon(cospi12, v[9], v[6], &v[9], &v[6]);
    butterfly_dct_post_inplace_s32_x4(v + 0, 4);
    butterfly_dct_post_inplace_s32_x4(v + 4, 4);
    butterfly_dct_post_inplace_s32_x4(v + 8, 4);
    butterfly_dct_post_inplace_s32_x4(v + 12, 4);
    x[5] = butterfly_s32_s32_x4_0112_out0_neon(vld1_s16(&cospi[4 * 18]), v[15],
                                               v[0]);
    x[27] = butterfly_s32_s32_x4_1003_out1_neon(vld1_s16(&cospi[4 * 29]), v[14],
                                                v[1]);
    x[21] = butterfly_s32_s32_x4_0112_out0_neon(vld1_s16(&cospi[4 * 26]), v[13],
                                                v[2]);
    x[11] = butterfly_s32_s32_x4_1003_out1_neon(vld1_s16(&cospi[4 * 21]), v[12],
                                                v[3]);
    x[13] = butterfly_s32_s32_x4_0112_out0_neon(vld1_s16(&cospi[4 * 22]), v[11],
                                                v[4]);
    x[19] = butterfly_s32_s32_x4_1003_out1_neon(vld1_s16(&cospi[4 * 25]), v[10],
                                                v[5]);
    x[29] = butterfly_s32_s32_x4_0112_out0_neon(vld1_s16(&cospi[4 * 30]), v[9],
                                                v[6]);
    x[3] = butterfly_s32_s32_x4_1003_out1_neon(vld1_s16(&cospi[4 * 17]), v[8],
                                               v[7]);
  }
}

// Widen the low (high_half == false) or high (high_half == true) 4 lanes of
// in[0..n-1] from int16_t to int32_t and compute the stage-1 DCT pre-butterfly
// into out[0..n-1].
static AOM_FORCE_INLINE void widen_and_butterfly_dct_pre_s16_s32_x4(
    const int16x8_t *in, int32x4_t *out, int n, bool high_half) {
  assert(n >= 2 && (n & 1) == 0);
  const int half_n = n >> 1;
  int j = 0;
  do {
    const int16x4_t a_s16 =
        high_half ? vget_high_s16(in[j]) : vget_low_s16(in[j]);
    const int16x4_t b_s16 =
        high_half ? vget_high_s16(in[n - 1 - j]) : vget_low_s16(in[n - 1 - j]);
    // Widened int16_t sums cannot overflow int32_t, so non-saturating is exact.
    out[j] = vaddl_s16(a_s16, b_s16);
    out[n - 1 - j] = vsubl_s16(a_s16, b_s16);
  } while (++j != half_n);
}

// Round-shift in[0..31] right by 2 (optionally scaling by 1/sqrt(2)) and store
// 4 lanes per row into out with stride 32.
static AOM_FORCE_INLINE void store_rshift2_s32_x4(const int32x4_t *in,
                                                  int32_t *out,
                                                  bool apply_sqrt2) {
  for (int j = 0; j < 32; ++j) {
    int32x4_t v = vrshrq_n_s32(in[j], 2);
    if (apply_sqrt2) v = round_shift_sqrt2_s32_s32_4x1_neon(v);
    vst1q_s32(out + 32 * j, v);
  }
}

static void lowbd_fwd_txfm2d_64x64_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  (void)tx_type;
  assert(tx_type == DCT_DCT);
  int16x8_t buf0[64], buf1[256];

  for (int i = 0; i < 8; i++) {
    load_and_butterfly_dct_pre_s16_x8(input + 8 * i, stride, buf0, 64);
    fdct8x64_stages2_to_11_neon(buf0, cospi_arr_q13(13), cospi32_x4_val(13));
    for (int j = 0; j < 4; ++j) {
      shift_right_2_round_transpose_8x8_neon(buf0 + j * 8,
                                             buf1 + j * 64 + 8 * i);
    }
  }
  for (int i = 0; i < 4; i++) {
    int32x4_t buf_s32[64];
    const int16x8_t *buf = buf1 + 64 * i;
    widen_and_butterfly_dct_pre_s16_s32_x4(buf, buf_s32, 64,
                                           /*high_half=*/false);
    fdct64_stages2_to_11_neon(buf_s32, 10);
    store_rshift2_s32_x4(buf_s32, output + i * 8, /*apply_sqrt2=*/false);

    widen_and_butterfly_dct_pre_s16_s32_x4(buf, buf_s32, 64,
                                           /*high_half=*/true);
    fdct64_stages2_to_11_neon(buf_s32, 10);
    store_rshift2_s32_x4(buf_s32, output + i * 8 + 4, /*apply_sqrt2=*/false);
  }
}

static void lowbd_fwd_txfm2d_64x32_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  (void)tx_type;
  assert(tx_type == DCT_DCT);
  int16x8_t buf0[32], buf1[256];

  for (int i = 0; i < 8; i++) {
    fdct8x32_col_neon(input + 8 * i, buf0, stride, 12);
    for (int j = 0; j < 4; ++j) {
      shift_right_4_round_transpose_8x8_neon(buf0 + j * 8,
                                             buf1 + j * 64 + 8 * i);
    }
  }
  for (int i = 0; i < 4; i++) {
    int32x4_t buf_s32[64];
    const int16x8_t *buf = buf1 + 64 * i;
    widen_and_butterfly_dct_pre_s16_s32_x4(buf, buf_s32, 64,
                                           /*high_half=*/false);
    fdct64_stages2_to_11_neon(buf_s32, 11);
    store_rshift2_s32_x4(buf_s32, output + i * 8, /*apply_sqrt2=*/true);

    widen_and_butterfly_dct_pre_s16_s32_x4(buf, buf_s32, 64,
                                           /*high_half=*/true);
    fdct64_stages2_to_11_neon(buf_s32, 11);
    store_rshift2_s32_x4(buf_s32, output + i * 8 + 4, /*apply_sqrt2=*/true);
  }
}

static void lowbd_fwd_txfm2d_32x64_neon(const int16_t *input, int32_t *output,
                                        int stride, TX_TYPE tx_type, int bd) {
  (void)bd;
  (void)tx_type;
  assert(tx_type == DCT_DCT);
  int16x8_t buf0[64], buf1[128];

  for (int i = 0; i < 4; i++) {
    load_and_butterfly_dct_pre_s16_x8(input + 8 * i, stride, buf0, 64);
    fdct8x64_stages2_to_11_neon(buf0, cospi_arr_q13(13), cospi32_x4_val(13));
    for (int j = 0; j < 4; ++j) {
      shift_right_2_round_transpose_8x8_neon(buf0 + j * 8,
                                             buf1 + j * 32 + 8 * i);
    }
  }

  for (int i = 0; i < 4; i++) {
    int32x4_t buf_s32[32];
    const int16x8_t *buf = buf1 + 32 * i;
    widen_and_butterfly_dct_pre_s16_s32_x4(buf, buf_s32, 32,
                                           /*high_half=*/false);
    fdct32_stages2_to_9_neon(buf_s32, 11);
    store_rshift2_s32_x4(buf_s32, output + i * 8, /*apply_sqrt2=*/true);

    widen_and_butterfly_dct_pre_s16_s32_x4(buf, buf_s32, 32,
                                           /*high_half=*/true);
    fdct32_stages2_to_9_neon(buf_s32, 11);
    store_rshift2_s32_x4(buf_s32, output + i * 8 + 4, /*apply_sqrt2=*/true);
  }
}

static FwdTxfm2dFunc lowbd_fwd_txfm_func_ls[TX_SIZES_ALL] = {
  lowbd_fwd_txfm2d_4x4_neon,    // 4x4 transform
  lowbd_fwd_txfm2d_8x8_neon,    // 8x8 transform
  lowbd_fwd_txfm2d_16x16_neon,  // 16x16 transform
  lowbd_fwd_txfm2d_32x32_neon,  // 32x32 transform
  lowbd_fwd_txfm2d_64x64_neon,  // 64x64 transform
  lowbd_fwd_txfm2d_4x8_neon,    // 4x8 transform
  lowbd_fwd_txfm2d_8x4_neon,    // 8x4 transform
  lowbd_fwd_txfm2d_8x16_neon,   // 8x16 transform
  lowbd_fwd_txfm2d_16x8_neon,   // 16x8 transform
  lowbd_fwd_txfm2d_16x32_neon,  // 16x32 transform
  lowbd_fwd_txfm2d_32x16_neon,  // 32x16 transform
  lowbd_fwd_txfm2d_32x64_neon,  // 32x64 transform
  lowbd_fwd_txfm2d_64x32_neon,  // 64x32 transform
  lowbd_fwd_txfm2d_4x16_neon,   // 4x16 transform
  lowbd_fwd_txfm2d_16x4_neon,   // 16x4 transform
  lowbd_fwd_txfm2d_8x32_neon,   // 8x32 transform
  lowbd_fwd_txfm2d_32x8_neon,   // 32x8 transform
  lowbd_fwd_txfm2d_16x64_neon,  // 16x64 transform
  lowbd_fwd_txfm2d_64x16_neon,  // 64x16 transform
};

void av1_lowbd_fwd_txfm_neon(const int16_t *src_diff, tran_low_t *coeff,
                             int diff_stride, TxfmParam *txfm_param) {
  assert(txfm_param->bd == 8);
  FwdTxfm2dFunc fwd_txfm2d_func = lowbd_fwd_txfm_func_ls[txfm_param->tx_size];
  if (txfm_param->lossless && txfm_param->tx_size == TX_4X4) {
    av1_lowbd_fwd_txfm_c(src_diff, coeff, diff_stride, txfm_param);
  } else {
    fwd_txfm2d_func(src_diff, coeff, diff_stride, txfm_param->tx_type,
                    txfm_param->bd);
  }
}
