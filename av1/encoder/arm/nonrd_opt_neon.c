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

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/sum_neon.h"
#include "aom_dsp/arm/transpose_neon.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#include "av1/common/blockd.h"
#include "av1/common/common_data.h"
#include "av1/common/enums.h"
#include "av1/encoder/block.h"
#include "av1/encoder/cost.h"
// Required by nonrd_opt.h inline helpers.
#include "av1/common/reconinter.h"
#include "av1/encoder/encodemv.h"
#include "av1/encoder/nonrd_opt.h"

// Fused low-bitdepth NEON YRD kernels mirroring av1_block_yrd() /
// av1_block_yrd_idtx(): each tile fuses residual subtraction + Hadamard/IDTX
// + av1_quantize_lp + SATD + av1_block_error_lp() >> 2 into one pass without
// materializing full-block src_diff or coeff buffers. For 16x16 Hadamard,
// four 8x8 quadrant transforms store to t_coeff[256] for the second-stage
// butterfly.

// temp_skippable comes from eob_cost == 0: get_msb(ncoeffs + 1) == 0 iff
// ncoeffs == 0, matching C's per-block skippable &= (ncoeffs == 0).
static AOM_FORCE_INLINE void yrd_finish_neon(RD_STATS *this_rdc, int *skippable,
                                             int temp_skippable, int eob_cost) {
  this_rdc->skip_txfm = *skippable = temp_skippable;
  if (this_rdc->sse < INT64_MAX) {
    this_rdc->sse = (this_rdc->sse << 6) >> 2;
    if (temp_skippable) {
      this_rdc->dist = this_rdc->sse;
      return;
    }
  }

  // If skippable is set, rate gets clobbered later.
  // Clamp to INT_MAX / 2 to avoid the INT_MAX invalid-rate sentinel and leave
  // headroom for mode, MV, and chroma rate costs added by callers.
  const int64_t block_rate =
      ((int64_t)this_rdc->rate << (2 + AV1_PROB_COST_SHIFT)) +
      ((int64_t)eob_cost << AV1_PROB_COST_SHIFT);
  this_rdc->rate = (int)AOMMIN(block_rate, INT_MAX / 2);
}

static AOM_FORCE_INLINE int yrd_get_max_eob(int16x8_t v_eobmax) {
#if AOM_ARCH_AARCH64
  return vmaxvq_s16(v_eobmax) + 1;
#else
  const int16x4_t v_max3210 =
      vmax_s16(vget_low_s16(v_eobmax), vget_high_s16(v_eobmax));
  const int64x1_t v_max_xx32 = vshr_n_s64(vreinterpret_s64_s16(v_max3210), 32);
  const int16x4_t v_max_tmp =
      vmax_s16(v_max3210, vreinterpret_s16_s64(v_max_xx32));
  const int64x1_t v_max_xxx3 = vshr_n_s64(vreinterpret_s64_s16(v_max_tmp), 16);
  const int16x4_t v_max_final =
      vmax_s16(v_max_tmp, vreinterpret_s16_s64(v_max_xxx3));
  return vget_lane_s16(v_max_final, 0) + 1;
#endif
}

static AOM_FORCE_INLINE void yrd_hadamard8x8_one_pass(
    int16x8_t *a0, int16x8_t *a1, int16x8_t *a2, int16x8_t *a3, int16x8_t *a4,
    int16x8_t *a5, int16x8_t *a6, int16x8_t *a7) {
  const int16x8_t b0 = vaddq_s16(*a0, *a1);
  const int16x8_t b1 = vsubq_s16(*a0, *a1);
  const int16x8_t b2 = vaddq_s16(*a2, *a3);
  const int16x8_t b3 = vsubq_s16(*a2, *a3);
  const int16x8_t b4 = vaddq_s16(*a4, *a5);
  const int16x8_t b5 = vsubq_s16(*a4, *a5);
  const int16x8_t b6 = vaddq_s16(*a6, *a7);
  const int16x8_t b7 = vsubq_s16(*a6, *a7);

  const int16x8_t c0 = vaddq_s16(b0, b2);
  const int16x8_t c1 = vaddq_s16(b1, b3);
  const int16x8_t c2 = vsubq_s16(b0, b2);
  const int16x8_t c3 = vsubq_s16(b1, b3);
  const int16x8_t c4 = vaddq_s16(b4, b6);
  const int16x8_t c5 = vaddq_s16(b5, b7);
  const int16x8_t c6 = vsubq_s16(b4, b6);
  const int16x8_t c7 = vsubq_s16(b5, b7);

  *a0 = vaddq_s16(c0, c4);
  *a1 = vsubq_s16(c2, c6);
  *a2 = vsubq_s16(c0, c4);
  *a3 = vaddq_s16(c2, c6);
  *a4 = vaddq_s16(c3, c7);
  *a5 = vsubq_s16(c3, c7);
  *a6 = vsubq_s16(c1, c5);
  *a7 = vaddq_s16(c1, c5);
}

static AOM_FORCE_INLINE void yrd_hadamard_lp_8x8_from_u8(const uint8_t *src,
                                                         ptrdiff_t src_stride,
                                                         const uint8_t *dst,
                                                         ptrdiff_t dst_stride,
                                                         int16x8_t out[8]) {
  int16x8_t a0 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(dst)));
  src += src_stride;
  dst += dst_stride;
  int16x8_t a1 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(dst)));
  src += src_stride;
  dst += dst_stride;
  int16x8_t a2 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(dst)));
  src += src_stride;
  dst += dst_stride;
  int16x8_t a3 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(dst)));
  src += src_stride;
  dst += dst_stride;
  int16x8_t a4 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(dst)));
  src += src_stride;
  dst += dst_stride;
  int16x8_t a5 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(dst)));
  src += src_stride;
  dst += dst_stride;
  int16x8_t a6 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(dst)));
  src += src_stride;
  dst += dst_stride;
  int16x8_t a7 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(dst)));

  yrd_hadamard8x8_one_pass(&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
  transpose_elems_inplace_s16_8x8(&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
  yrd_hadamard8x8_one_pass(&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);

  out[0] = a0;
  out[1] = a1;
  out[2] = a2;
  out[3] = a3;
  out[4] = a4;
  out[5] = a5;
  out[6] = a6;
  out[7] = a7;
}

// Quantizes 16 coefficients, computes EOB candidate index, SATD terms, and
// dequant error differences. For AV1 8-bit quantizers, quant_fp = (1 << 16) /
// dequant with 4 <= dequant <= 1828 (so quant_fp * dequant <= 65536 and
// per-coeff quantization error <= ~2603), keeping v_adq0/v_adq1 non-wrapping
// in int16_t and up to 32 squared diffs per uint32_t lane well below
// UINT32_MAX.
static AOM_FORCE_INLINE void yrd_quant_satd_err_16_step_neon(
    int16x8_t v_c0, int16x8_t v_c1, int16x8_t v_quant0, int16x8_t v_quant1,
    int16x8_t v_dequant0, int16x8_t v_dequant1, int16x8_t v_round0,
    int16x8_t v_round1, const int16_t *iscan0, const int16_t *iscan1,
    int16x8_t *v_nz01, uint16x8_t *v_aq_sum, uint16x8_t *v_d0,
    uint16x8_t *v_d1) {
  const int16x8_t v_abs0 = vabsq_s16(v_c0);
  const int16x8_t v_abs1 = vabsq_s16(v_c1);
  const int16x8_t v_tmp0 = vqaddq_s16(v_abs0, v_round0);
  const int16x8_t v_tmp1 = vqaddq_s16(v_abs1, v_round1);
  const int16x8_t v_aq0 = vshrq_n_s16(vqdmulhq_s16(v_tmp0, v_quant0), 1);
  const int16x8_t v_aq1 = vshrq_n_s16(vqdmulhq_s16(v_tmp1, v_quant1), 1);

  const int16x8_t v_zero = vdupq_n_s16(0);
  const uint16x8_t v_z0 = vcleq_s16(v_aq0, v_zero);
  const uint16x8_t v_z1 = vcleq_s16(v_aq1, v_zero);
  const int16x8_t v_nz0 =
      vorrq_s16(vld1q_s16(iscan0), vreinterpretq_s16_u16(v_z0));
  const int16x8_t v_nz1 =
      vorrq_s16(vld1q_s16(iscan1), vreinterpretq_s16_u16(v_z1));
  *v_nz01 = vmaxq_s16(v_nz0, v_nz1);
  *v_aq_sum =
      vaddq_u16(vreinterpretq_u16_s16(v_aq0), vreinterpretq_u16_s16(v_aq1));

  const int16x8_t v_adq0 = vmulq_s16(v_aq0, v_dequant0);
  const int16x8_t v_adq1 = vmulq_s16(v_aq1, v_dequant1);
  *v_d0 = vreinterpretq_u16_s16(vabdq_s16(v_abs0, v_adq0));
  *v_d1 = vreinterpretq_u16_s16(vabdq_s16(v_abs1, v_adq1));
}

static AOM_FORCE_INLINE void yrd_quant_satd_err_16_init_neon(
    int16x8_t v_c0, int16x8_t v_c1, int16x8_t v_quant0, int16x8_t v_quant1,
    int16x8_t v_dequant0, int16x8_t v_dequant1, int16x8_t v_round0,
    int16x8_t v_round1, const int16_t *iscan0, const int16_t *iscan1,
    int16x8_t *v_eobmax, uint32x4_t *v_rate, uint32x4_t *v_err0,
    uint32x4_t *v_err1) {
  int16x8_t v_nz01;
  uint16x8_t v_aq_sum, v_d0, v_d1;
  yrd_quant_satd_err_16_step_neon(v_c0, v_c1, v_quant0, v_quant1, v_dequant0,
                                  v_dequant1, v_round0, v_round1, iscan0,
                                  iscan1, &v_nz01, &v_aq_sum, &v_d0, &v_d1);
  *v_eobmax = v_nz01;
  *v_rate = vpaddlq_u16(v_aq_sum);
  *v_err0 = vmull_u16(vget_low_u16(v_d0), vget_low_u16(v_d0));
  *v_err1 = vmull_u16(vget_low_u16(v_d1), vget_low_u16(v_d1));
#if AOM_ARCH_AARCH64
  *v_err0 = vmlal_high_u16(*v_err0, v_d0, v_d0);
  *v_err1 = vmlal_high_u16(*v_err1, v_d1, v_d1);
#else
  *v_err0 = vmlal_u16(*v_err0, vget_high_u16(v_d0), vget_high_u16(v_d0));
  *v_err1 = vmlal_u16(*v_err1, vget_high_u16(v_d1), vget_high_u16(v_d1));
#endif
}

static AOM_FORCE_INLINE void yrd_quant_satd_err_16_neon(
    int16x8_t v_c0, int16x8_t v_c1, int16x8_t v_quant0, int16x8_t v_quant1,
    int16x8_t v_dequant0, int16x8_t v_dequant1, int16x8_t v_round0,
    int16x8_t v_round1, const int16_t *iscan0, const int16_t *iscan1,
    int16x8_t *v_eobmax, uint32x4_t *v_rate, uint32x4_t *v_err0,
    uint32x4_t *v_err1) {
  int16x8_t v_nz01;
  uint16x8_t v_aq_sum, v_d0, v_d1;
  yrd_quant_satd_err_16_step_neon(v_c0, v_c1, v_quant0, v_quant1, v_dequant0,
                                  v_dequant1, v_round0, v_round1, iscan0,
                                  iscan1, &v_nz01, &v_aq_sum, &v_d0, &v_d1);
  *v_eobmax = vmaxq_s16(*v_eobmax, v_nz01);
  *v_rate = vpadalq_u16(*v_rate, v_aq_sum);
  *v_err0 = vmlal_u16(*v_err0, vget_low_u16(v_d0), vget_low_u16(v_d0));
  *v_err1 = vmlal_u16(*v_err1, vget_low_u16(v_d1), vget_low_u16(v_d1));
#if AOM_ARCH_AARCH64
  *v_err0 = vmlal_high_u16(*v_err0, v_d0, v_d0);
  *v_err1 = vmlal_high_u16(*v_err1, v_d1, v_d1);
#else
  *v_err0 = vmlal_u16(*v_err0, vget_high_u16(v_d0), vget_high_u16(v_d0));
  *v_err1 = vmlal_u16(*v_err1, vget_high_u16(v_d1), vget_high_u16(v_d1));
#endif
}

static AOM_FORCE_INLINE int yrd_tile_8x8_neon(
    const uint8_t *src, ptrdiff_t src_stride, const uint8_t *dst,
    ptrdiff_t dst_stride, int16x8_t v_quant_dc, int16x8_t v_quant_ac,
    int16x8_t v_dequant_dc, int16x8_t v_dequant_ac, int16x8_t v_round_dc,
    int16x8_t v_round_ac, const int16_t *const iscan, int *rate_out,
    int64_t *dist_out) {
  int16x8_t c[8];
  yrd_hadamard_lp_8x8_from_u8(src, src_stride, dst, dst_stride, c);

  int16x8_t v_eobmax;
  uint32x4_t v_rate, v_err0, v_err1;

  yrd_quant_satd_err_16_init_neon(c[0], c[1], v_quant_dc, v_quant_ac,
                                  v_dequant_dc, v_dequant_ac, v_round_dc,
                                  v_round_ac, iscan, iscan + 8, &v_eobmax,
                                  &v_rate, &v_err0, &v_err1);
  yrd_quant_satd_err_16_neon(c[2], c[3], v_quant_ac, v_quant_ac, v_dequant_ac,
                             v_dequant_ac, v_round_ac, v_round_ac, iscan + 16,
                             iscan + 24, &v_eobmax, &v_rate, &v_err0, &v_err1);
  yrd_quant_satd_err_16_neon(c[4], c[5], v_quant_ac, v_quant_ac, v_dequant_ac,
                             v_dequant_ac, v_round_ac, v_round_ac, iscan + 32,
                             iscan + 40, &v_eobmax, &v_rate, &v_err0, &v_err1);
  yrd_quant_satd_err_16_neon(c[6], c[7], v_quant_ac, v_quant_ac, v_dequant_ac,
                             v_dequant_ac, v_round_ac, v_round_ac, iscan + 48,
                             iscan + 56, &v_eobmax, &v_rate, &v_err0, &v_err1);

  *rate_out += (int)horizontal_add_u32x4(v_rate);
  uint64x2_t v_err = vpaddlq_u32(v_err0);
  v_err = vpadalq_u32(v_err, v_err1);
  *dist_out += (int64_t)(horizontal_add_u64x2(v_err) >> 2);
  return yrd_get_max_eob(v_eobmax);
}

// Keep quadrant stack lifetimes isolated to avoid interleaving 32 vectors.
static AOM_NOINLINE void yrd_hadamard_lp_8x8_to_buf(const uint8_t *src,
                                                    ptrdiff_t src_stride,
                                                    const uint8_t *dst,
                                                    ptrdiff_t dst_stride,
                                                    int16_t *out_buf) {
  int16x8_t q[8];
  yrd_hadamard_lp_8x8_from_u8(src, src_stride, dst, dst_stride, q);
  for (int r = 0; r < 8; ++r) vst1q_s16(out_buf + r * 8, q[r]);
}

// Keep 512 B t_coeff frame & literal constants out of the outer tile loop.
static AOM_NOINLINE int yrd_tile_16x16_neon(const uint8_t *src,
                                            ptrdiff_t src_stride,
                                            const uint8_t *dst,
                                            ptrdiff_t dst_stride,
                                            const struct macroblock_plane *p,
                                            int *rate_out, int64_t *dist_out) {
  DECLARE_ALIGNED(16, int16_t, t_coeff[256]);

  yrd_hadamard_lp_8x8_to_buf(src, src_stride, dst, dst_stride, t_coeff + 0);
  yrd_hadamard_lp_8x8_to_buf(src + 8, src_stride, dst + 8, dst_stride,
                             t_coeff + 64);
  yrd_hadamard_lp_8x8_to_buf(src + 8 * src_stride, src_stride,
                             dst + 8 * dst_stride, dst_stride, t_coeff + 128);
  yrd_hadamard_lp_8x8_to_buf(src + 8 * src_stride + 8, src_stride,
                             dst + 8 * dst_stride + 8, dst_stride,
                             t_coeff + 192);

  const int16x8_t v_quant_dc = vld1q_s16(p->quant_fp_QTX);
  const int16x8_t v_dequant_dc = vld1q_s16(p->dequant_QTX);
  const int16x8_t v_round_dc = vld1q_s16(p->round_fp_QTX);
  const int16x8_t v_quant_ac = vdupq_lane_s16(vget_low_s16(v_quant_dc), 1);
  const int16x8_t v_dequant_ac = vdupq_lane_s16(vget_low_s16(v_dequant_dc), 1);
  const int16x8_t v_round_ac = vdupq_lane_s16(vget_low_s16(v_round_dc), 1);
  int16x8_t v_eobmax;
  uint32x4_t v_rate, v_err0, v_err1;
  const int16_t *const iscan = av1_default_iscan_lp_16x16_transpose;

  // For 8-bit diffs |a| <= 16320; vhaddq/vhsubq match C (a0 +/- a1) >> 1,
  // keeping |c| <= 32640 so the final vaddq_s16/vsubq_s16 cannot wrap.
  {
    const int16x8_t a0 = vld1q_s16(t_coeff + 0);
    const int16x8_t a1 = vld1q_s16(t_coeff + 64);
    const int16x8_t a2 = vld1q_s16(t_coeff + 128);
    const int16x8_t a3 = vld1q_s16(t_coeff + 192);
    const int16x8_t b0 = vhaddq_s16(a0, a1);
    const int16x8_t b1 = vhsubq_s16(a0, a1);
    const int16x8_t b2 = vhaddq_s16(a2, a3);
    const int16x8_t b3 = vhsubq_s16(a2, a3);
    const int16x8_t c0 = vaddq_s16(b0, b2);
    const int16x8_t c1 = vaddq_s16(b1, b3);
    const int16x8_t c2 = vsubq_s16(b0, b2);
    const int16x8_t c3 = vsubq_s16(b1, b3);

    yrd_quant_satd_err_16_init_neon(c0, c1, v_quant_dc, v_quant_ac,
                                    v_dequant_dc, v_dequant_ac, v_round_dc,
                                    v_round_ac, iscan + 0, iscan + 64,
                                    &v_eobmax, &v_rate, &v_err0, &v_err1);
    yrd_quant_satd_err_16_neon(c2, c3, v_quant_ac, v_quant_ac, v_dequant_ac,
                               v_dequant_ac, v_round_ac, v_round_ac,
                               iscan + 128, iscan + 192, &v_eobmax, &v_rate,
                               &v_err0, &v_err1);
  }

  int r = 8;
  do {
    const int16x8_t a0 = vld1q_s16(t_coeff + r);
    const int16x8_t a1 = vld1q_s16(t_coeff + 64 + r);
    const int16x8_t a2 = vld1q_s16(t_coeff + 128 + r);
    const int16x8_t a3 = vld1q_s16(t_coeff + 192 + r);
    const int16x8_t b0 = vhaddq_s16(a0, a1);
    const int16x8_t b1 = vhsubq_s16(a0, a1);
    const int16x8_t b2 = vhaddq_s16(a2, a3);
    const int16x8_t b3 = vhsubq_s16(a2, a3);
    const int16x8_t c0 = vaddq_s16(b0, b2);
    const int16x8_t c1 = vaddq_s16(b1, b3);
    const int16x8_t c2 = vsubq_s16(b0, b2);
    const int16x8_t c3 = vsubq_s16(b1, b3);

    yrd_quant_satd_err_16_neon(c0, c1, v_quant_ac, v_quant_ac, v_dequant_ac,
                               v_dequant_ac, v_round_ac, v_round_ac, iscan + r,
                               iscan + 64 + r, &v_eobmax, &v_rate, &v_err0,
                               &v_err1);
    yrd_quant_satd_err_16_neon(c2, c3, v_quant_ac, v_quant_ac, v_dequant_ac,
                               v_dequant_ac, v_round_ac, v_round_ac,
                               iscan + 128 + r, iscan + 192 + r, &v_eobmax,
                               &v_rate, &v_err0, &v_err1);
    r += 8;
  } while (r != 64);

  *rate_out += (int)horizontal_add_u32x4(v_rate);
  uint64x2_t v_err = vpaddlq_u32(v_err0);
  v_err = vpadalq_u32(v_err, v_err1);
  *dist_out += (int64_t)(horizontal_add_u64x2(v_err) >> 2);
  return yrd_get_max_eob(v_eobmax);
}

void av1_nonrd_block_yrd_lbd_8x8_neon(MACROBLOCK *x, RD_STATS *this_rdc,
                                      int *skippable, BLOCK_SIZE bsize) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblockd_plane *const pd = &xd->plane[AOM_PLANE_Y];
  const struct macroblock_plane *const p = &x->plane[AOM_PLANE_Y];
  assert(bsize < BLOCK_SIZES_ALL);
  assert(!is_cur_buf_hbd(xd));
  assert(block_size_wide[bsize] >= 8 && block_size_high[bsize] >= 8);
  assert(xd->mb_to_right_edge >= 0 || block_size_wide[bsize] < 16);
  assert(p->quant_fp_QTX[0] > 0 && p->dequant_QTX[0] >= 4);
  assert(p->quant_fp_QTX[1] > 0 && p->dequant_QTX[1] >= 4);
  assert((int)p->quant_fp_QTX[0] * p->dequant_QTX[0] <= 65536);
  assert((int)p->quant_fp_QTX[1] * p->dequant_QTX[1] <= 65536);
  const int num_4x4_w = mi_size_wide[bsize];
  const int num_4x4_h = mi_size_high[bsize];
  const int max_blocks_wide =
      num_4x4_w + (xd->mb_to_right_edge >= 0 ? 0 : xd->mb_to_right_edge >> 5);
  const int max_blocks_high =
      num_4x4_h + (xd->mb_to_bottom_edge >= 0 ? 0 : xd->mb_to_bottom_edge >> 5);
  const ptrdiff_t src_stride = p->src.stride;
  const ptrdiff_t dst_stride = pd->dst.stride;
  int eob_cost = 0;
  int rate = 0;
  int64_t dist = 0;

  if (max_blocks_high > 0 && max_blocks_wide > 0) {
    const int16x8_t v_quant_dc = vld1q_s16(p->quant_fp_QTX);
    const int16x8_t v_dequant_dc = vld1q_s16(p->dequant_QTX);
    const int16x8_t v_round_dc = vld1q_s16(p->round_fp_QTX);
    const int16x8_t v_quant_ac = vdupq_lane_s16(vget_low_s16(v_quant_dc), 1);
    const int16x8_t v_dequant_ac =
        vdupq_lane_s16(vget_low_s16(v_dequant_dc), 1);
    const int16x8_t v_round_ac = vdupq_lane_s16(vget_low_s16(v_round_dc), 1);
    // nonrd_opt.h iscan tables are static const; hide the table identity so
    // the compiler keeps one base pointer instead of spilling hoisted vecs.
    const int16_t *volatile iscan_v = av1_default_iscan_8x8_transpose;
    const int16_t *const iscan = iscan_v;

    for (int r = 0; r < max_blocks_high; r += 2) {
      const uint8_t *const src_row =
          p->src.buf + 4 * ((ptrdiff_t)r * src_stride);
      const uint8_t *const dst_row =
          pd->dst.buf + 4 * ((ptrdiff_t)r * dst_stride);
      for (int c = 0; c < max_blocks_wide; c += 2) {
        const int ncoeffs = yrd_tile_8x8_neon(
            src_row + 4 * c, src_stride, dst_row + 4 * c, dst_stride,
            v_quant_dc, v_quant_ac, v_dequant_dc, v_dequant_ac, v_round_dc,
            v_round_ac, iscan, &rate, &dist);
        assert(ncoeffs >= 0 && ncoeffs <= 64);
        x->txfm_search_info.blk_skip[r * num_4x4_w + c] = (ncoeffs == 0);
        eob_cost += get_msb(ncoeffs + 1);
      }
    }
  }

  this_rdc->rate = rate;
  this_rdc->dist = dist;
  yrd_finish_neon(this_rdc, skippable, eob_cost == 0, eob_cost);
}

void av1_nonrd_block_yrd_lbd_16x16_neon(MACROBLOCK *x, RD_STATS *this_rdc,
                                        int *skippable, BLOCK_SIZE bsize) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblockd_plane *const pd = &xd->plane[AOM_PLANE_Y];
  const struct macroblock_plane *const p = &x->plane[AOM_PLANE_Y];
  assert(bsize < BLOCK_SIZES_ALL);
  assert(!is_cur_buf_hbd(xd));
  assert(block_size_wide[bsize] >= 16 && block_size_high[bsize] >= 16);
  assert(p->quant_fp_QTX[0] > 0 && p->dequant_QTX[0] >= 4);
  assert(p->quant_fp_QTX[1] > 0 && p->dequant_QTX[1] >= 4);
  assert((int)p->quant_fp_QTX[0] * p->dequant_QTX[0] <= 65536);
  assert((int)p->quant_fp_QTX[1] * p->dequant_QTX[1] <= 65536);
  const int num_4x4_w = mi_size_wide[bsize];
  const int num_4x4_h = mi_size_high[bsize];
  const int max_blocks_wide =
      num_4x4_w + (xd->mb_to_right_edge >= 0 ? 0 : xd->mb_to_right_edge >> 5);
  const int max_blocks_high =
      num_4x4_h + (xd->mb_to_bottom_edge >= 0 ? 0 : xd->mb_to_bottom_edge >> 5);
  const ptrdiff_t src_stride = p->src.stride;
  const ptrdiff_t dst_stride = pd->dst.stride;

  int eob_cost = 0;
  int rate = 0;
  int64_t dist = 0;

  if (max_blocks_high > 0 && max_blocks_wide > 0) {
    for (int r = 0; r < max_blocks_high; r += 4) {
      const uint8_t *const src_row =
          p->src.buf + 4 * ((ptrdiff_t)r * src_stride);
      const uint8_t *const dst_row =
          pd->dst.buf + 4 * ((ptrdiff_t)r * dst_stride);
      for (int c = 0; c < max_blocks_wide; c += 4) {
        const int ncoeffs =
            yrd_tile_16x16_neon(src_row + 4 * c, src_stride, dst_row + 4 * c,
                                dst_stride, p, &rate, &dist);
        assert(ncoeffs >= 0 && ncoeffs <= 256);
        x->txfm_search_info.blk_skip[r * num_4x4_w + c] = (ncoeffs == 0);
        eob_cost += get_msb(ncoeffs + 1);
      }
    }
  }

  this_rdc->rate = rate;
  this_rdc->dist = dist;
  yrd_finish_neon(this_rdc, skippable, eob_cost == 0, eob_cost);
}

static AOM_FORCE_INLINE int yrd_idtx_4x4_neon(
    const uint8_t *src, ptrdiff_t src_stride, const uint8_t *pred,
    ptrdiff_t pred_stride, int16x8_t v_quant_dc, int16x8_t v_quant_ac,
    int16x8_t v_dequant_dc, int16x8_t v_dequant_ac, int16x8_t v_round_dc,
    int16x8_t v_round_ac, const int16_t *const iscan, int *rate_out,
    int64_t *dist_out) {
  const uint8x8_t s01 = load_unaligned_u8(src, src_stride);
  const uint8x8_t s23 = load_unaligned_u8(src + 2 * src_stride, src_stride);
  const uint8x8_t p01 = load_unaligned_u8(pred, pred_stride);
  const uint8x8_t p23 = load_unaligned_u8(pred + 2 * pred_stride, pred_stride);

  const int16x8_t c0 =
      vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(s01, p01)), 3);
  const int16x8_t c1 =
      vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(s23, p23)), 3);
  int16x8_t v_eobmax;
  uint32x4_t v_rate, v_err0, v_err1;
  yrd_quant_satd_err_16_init_neon(
      c0, c1, v_quant_dc, v_quant_ac, v_dequant_dc, v_dequant_ac, v_round_dc,
      v_round_ac, iscan, iscan + 8, &v_eobmax, &v_rate, &v_err0, &v_err1);
  *rate_out += (int)horizontal_add_u32x4(v_rate);
  uint64x2_t v_err = vpaddlq_u32(v_err0);
  v_err = vpadalq_u32(v_err, v_err1);
  *dist_out += (int64_t)(horizontal_add_u64x2(v_err) >> 2);
  return yrd_get_max_eob(v_eobmax);
}

static AOM_FORCE_INLINE int yrd_idtx_8x8_neon(
    const uint8_t *src, ptrdiff_t src_stride, const uint8_t *pred,
    ptrdiff_t pred_stride, int16x8_t v_quant_dc, int16x8_t v_quant_ac,
    int16x8_t v_dequant_dc, int16x8_t v_dequant_ac, int16x8_t v_round_dc,
    int16x8_t v_round_ac, const int16_t *const iscan, int *rate_out,
    int64_t *dist_out) {
  int16x8_t v_eobmax;
  uint32x4_t v_rate, v_err0, v_err1;

  {
    const int16x8_t c0 = vshlq_n_s16(
        vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(pred))), 3);
    const int16x8_t c1 = vshlq_n_s16(
        vreinterpretq_s16_u16(
            vsubl_u8(vld1_u8(src + src_stride), vld1_u8(pred + pred_stride))),
        3);
    yrd_quant_satd_err_16_init_neon(
        c0, c1, v_quant_dc, v_quant_ac, v_dequant_dc, v_dequant_ac, v_round_dc,
        v_round_ac, iscan, iscan + 8, &v_eobmax, &v_rate, &v_err0, &v_err1);
  }

  const int16_t *iscan_row = iscan;
  int rows = 3;
  do {
    src += 2 * src_stride;
    pred += 2 * pred_stride;
    iscan_row += 16;
    const int16x8_t c0 = vshlq_n_s16(
        vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src), vld1_u8(pred))), 3);
    const int16x8_t c1 = vshlq_n_s16(
        vreinterpretq_s16_u16(
            vsubl_u8(vld1_u8(src + src_stride), vld1_u8(pred + pred_stride))),
        3);
    yrd_quant_satd_err_16_neon(c0, c1, v_quant_ac, v_quant_ac, v_dequant_ac,
                               v_dequant_ac, v_round_ac, v_round_ac, iscan_row,
                               iscan_row + 8, &v_eobmax, &v_rate, &v_err0,
                               &v_err1);
  } while (--rows != 0);

  *rate_out += (int)horizontal_add_u32x4(v_rate);
  uint64x2_t v_err = vpaddlq_u32(v_err0);
  v_err = vpadalq_u32(v_err, v_err1);
  *dist_out += (int64_t)(horizontal_add_u64x2(v_err) >> 2);
  return yrd_get_max_eob(v_eobmax);
}

static AOM_FORCE_INLINE int yrd_idtx_16x16_neon(
    const uint8_t *src, ptrdiff_t src_stride, const uint8_t *pred,
    ptrdiff_t pred_stride, int16x8_t v_quant_dc, int16x8_t v_quant_ac,
    int16x8_t v_dequant_dc, int16x8_t v_dequant_ac, int16x8_t v_round_dc,
    int16x8_t v_round_ac, const int16_t *const iscan, int *rate_out,
    int64_t *dist_out) {
  int16x8_t v_eobmax;
  uint32x4_t v_rate, v_err0, v_err1;

  {
    const uint8x16_t vs = vld1q_u8(src);
    const uint8x16_t vp = vld1q_u8(pred);
    const int16x8_t c0 = vshlq_n_s16(
        vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(vs), vget_low_u8(vp))), 3);
#if AOM_ARCH_AARCH64
    const int16x8_t c1 =
        vshlq_n_s16(vreinterpretq_s16_u16(vsubl_high_u8(vs, vp)), 3);
#else
    const int16x8_t c1 = vshlq_n_s16(
        vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(vs), vget_high_u8(vp))), 3);
#endif
    yrd_quant_satd_err_16_init_neon(
        c0, c1, v_quant_dc, v_quant_ac, v_dequant_dc, v_dequant_ac, v_round_dc,
        v_round_ac, iscan, iscan + 8, &v_eobmax, &v_rate, &v_err0, &v_err1);
  }

  const int16_t *iscan_row = iscan;
  int rows = 15;
  do {
    src += src_stride;
    pred += pred_stride;
    iscan_row += 16;
    const uint8x16_t vs = vld1q_u8(src);
    const uint8x16_t vp = vld1q_u8(pred);
    const int16x8_t c0 = vshlq_n_s16(
        vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(vs), vget_low_u8(vp))), 3);
#if AOM_ARCH_AARCH64
    const int16x8_t c1 =
        vshlq_n_s16(vreinterpretq_s16_u16(vsubl_high_u8(vs, vp)), 3);
#else
    const int16x8_t c1 = vshlq_n_s16(
        vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(vs), vget_high_u8(vp))), 3);
#endif
    yrd_quant_satd_err_16_neon(c0, c1, v_quant_ac, v_quant_ac, v_dequant_ac,
                               v_dequant_ac, v_round_ac, v_round_ac, iscan_row,
                               iscan_row + 8, &v_eobmax, &v_rate, &v_err0,
                               &v_err1);
  } while (--rows != 0);

  *rate_out += (int)horizontal_add_u32x4(v_rate);
  uint64x2_t v_err = vpaddlq_u32(v_err0);
  v_err = vpadalq_u32(v_err, v_err1);
  *dist_out += (int64_t)(horizontal_add_u64x2(v_err) >> 2);
  return yrd_get_max_eob(v_eobmax);
}

// Keep 16x16 IDTX NEON loop frame out of av1_nonrd_block_yrd_idtx_lbd_neon()
// so each tx_size path tail-calls with its own register allocation.
static AOM_NOINLINE void block_yrd_idtx_lbd_16x16_neon(
    MACROBLOCK *x, const uint8_t *const pred_buf, int pred_stride,
    RD_STATS *this_rdc, int *skippable, BLOCK_SIZE bsize) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[AOM_PLANE_Y];
  assert(block_size_wide[bsize] >= 16 && block_size_high[bsize] >= 16);
  const int num_4x4_w = mi_size_wide[bsize];
  const int num_4x4_h = mi_size_high[bsize];
  const int max_blocks_wide =
      num_4x4_w + (xd->mb_to_right_edge >= 0 ? 0 : xd->mb_to_right_edge >> 5);
  const int max_blocks_high =
      num_4x4_h + (xd->mb_to_bottom_edge >= 0 ? 0 : xd->mb_to_bottom_edge >> 5);
  const ptrdiff_t src_stride = p->src.stride;
  int eob_cost = 0;
  int rate = 0;
  int64_t dist = 0;

  if (max_blocks_high > 0 && max_blocks_wide > 0) {
    const int16x8_t v_quant_dc = vld1q_s16(p->quant_fp_QTX);
    const int16x8_t v_dequant_dc = vld1q_s16(p->dequant_QTX);
    const int16x8_t v_round_dc = vld1q_s16(p->round_fp_QTX);
    const int16x8_t v_quant_ac = vdupq_lane_s16(vget_low_s16(v_quant_dc), 1);
    const int16x8_t v_dequant_ac =
        vdupq_lane_s16(vget_low_s16(v_dequant_dc), 1);
    const int16x8_t v_round_ac = vdupq_lane_s16(vget_low_s16(v_round_dc), 1);
    // nonrd_opt.h iscan tables are static const; hide the table identity so
    // the compiler keeps one base pointer instead of spilling hoisted vecs.
    const int16_t *volatile iscan_v = av1_fast_idtx_iscan_16x16;
    const int16_t *const iscan = iscan_v;

    for (int r = 0; r < max_blocks_high; r += 4) {
      const uint8_t *const src_row =
          p->src.buf + 4 * ((ptrdiff_t)r * src_stride);
      const uint8_t *const pred_row =
          pred_buf + 4 * ((ptrdiff_t)r * pred_stride);
      for (int c = 0; c < max_blocks_wide; c += 4) {
        const int ncoeffs = yrd_idtx_16x16_neon(
            src_row + 4 * c, src_stride, pred_row + 4 * c, pred_stride,
            v_quant_dc, v_quant_ac, v_dequant_dc, v_dequant_ac, v_round_dc,
            v_round_ac, iscan, &rate, &dist);
        assert(ncoeffs >= 0 && ncoeffs <= 256);
        x->txfm_search_info.blk_skip[r * num_4x4_w + c] = (ncoeffs == 0);
        eob_cost += get_msb(ncoeffs + 1);
      }
    }
  }
  this_rdc->rate = rate;
  this_rdc->dist = dist;
  yrd_finish_neon(this_rdc, skippable, eob_cost == 0, eob_cost);
}

// Keep 8x8 IDTX NEON loop frame out of av1_nonrd_block_yrd_idtx_lbd_neon()
// so each tx_size path tail-calls with its own register allocation.
static AOM_NOINLINE void block_yrd_idtx_lbd_8x8_neon(
    MACROBLOCK *x, const uint8_t *const pred_buf, int pred_stride,
    RD_STATS *this_rdc, int *skippable, BLOCK_SIZE bsize) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[AOM_PLANE_Y];
  assert(block_size_wide[bsize] >= 8 && block_size_high[bsize] >= 8);
  const int num_4x4_w = mi_size_wide[bsize];
  const int num_4x4_h = mi_size_high[bsize];
  const int max_blocks_wide =
      num_4x4_w + (xd->mb_to_right_edge >= 0 ? 0 : xd->mb_to_right_edge >> 5);
  const int max_blocks_high =
      num_4x4_h + (xd->mb_to_bottom_edge >= 0 ? 0 : xd->mb_to_bottom_edge >> 5);
  const ptrdiff_t src_stride = p->src.stride;
  int eob_cost = 0;
  int rate = 0;
  int64_t dist = 0;

  if (max_blocks_high > 0 && max_blocks_wide > 0) {
    const int16x8_t v_quant_dc = vld1q_s16(p->quant_fp_QTX);
    const int16x8_t v_dequant_dc = vld1q_s16(p->dequant_QTX);
    const int16x8_t v_round_dc = vld1q_s16(p->round_fp_QTX);
    const int16x8_t v_quant_ac = vdupq_lane_s16(vget_low_s16(v_quant_dc), 1);
    const int16x8_t v_dequant_ac =
        vdupq_lane_s16(vget_low_s16(v_dequant_dc), 1);
    const int16x8_t v_round_ac = vdupq_lane_s16(vget_low_s16(v_round_dc), 1);
    // nonrd_opt.h iscan tables are static const; hide the table identity so
    // the compiler keeps one base pointer instead of spilling hoisted vecs.
    const int16_t *volatile iscan_v = av1_fast_idtx_iscan_8x8;
    const int16_t *const iscan = iscan_v;

    for (int r = 0; r < max_blocks_high; r += 2) {
      const uint8_t *const src_row =
          p->src.buf + 4 * ((ptrdiff_t)r * src_stride);
      const uint8_t *const pred_row =
          pred_buf + 4 * ((ptrdiff_t)r * pred_stride);
      for (int c = 0; c < max_blocks_wide; c += 2) {
        const int ncoeffs = yrd_idtx_8x8_neon(
            src_row + 4 * c, src_stride, pred_row + 4 * c, pred_stride,
            v_quant_dc, v_quant_ac, v_dequant_dc, v_dequant_ac, v_round_dc,
            v_round_ac, iscan, &rate, &dist);
        assert(ncoeffs >= 0 && ncoeffs <= 64);
        x->txfm_search_info.blk_skip[r * num_4x4_w + c] = (ncoeffs == 0);
        eob_cost += get_msb(ncoeffs + 1);
      }
    }
  }
  this_rdc->rate = rate;
  this_rdc->dist = dist;
  yrd_finish_neon(this_rdc, skippable, eob_cost == 0, eob_cost);
}

// Keep 4x4 IDTX NEON loop frame out of av1_nonrd_block_yrd_idtx_lbd_neon()
// so each tx_size path tail-calls with its own register allocation.
static AOM_NOINLINE void block_yrd_idtx_lbd_4x4_neon(
    MACROBLOCK *x, const uint8_t *const pred_buf, int pred_stride,
    RD_STATS *this_rdc, int *skippable, BLOCK_SIZE bsize) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[AOM_PLANE_Y];
  assert(block_size_wide[bsize] >= 4 && block_size_high[bsize] >= 4);
  const int num_4x4_w = mi_size_wide[bsize];
  const int num_4x4_h = mi_size_high[bsize];
  const int max_blocks_wide =
      num_4x4_w + (xd->mb_to_right_edge >= 0 ? 0 : xd->mb_to_right_edge >> 5);
  const int max_blocks_high =
      num_4x4_h + (xd->mb_to_bottom_edge >= 0 ? 0 : xd->mb_to_bottom_edge >> 5);
  const ptrdiff_t src_stride = p->src.stride;
  int eob_cost = 0;
  int rate = 0;
  int64_t dist = 0;

  if (max_blocks_high > 0 && max_blocks_wide > 0) {
    const int16x8_t v_quant_dc = vld1q_s16(p->quant_fp_QTX);
    const int16x8_t v_dequant_dc = vld1q_s16(p->dequant_QTX);
    const int16x8_t v_round_dc = vld1q_s16(p->round_fp_QTX);
    const int16x8_t v_quant_ac = vdupq_lane_s16(vget_low_s16(v_quant_dc), 1);
    const int16x8_t v_dequant_ac =
        vdupq_lane_s16(vget_low_s16(v_dequant_dc), 1);
    const int16x8_t v_round_ac = vdupq_lane_s16(vget_low_s16(v_round_dc), 1);
    const int16_t *const iscan = av1_fast_idtx_iscan_4x4;

    for (int r = 0; r < max_blocks_high; ++r) {
      const uint8_t *const src_row =
          p->src.buf + 4 * ((ptrdiff_t)r * src_stride);
      const uint8_t *const pred_row =
          pred_buf + 4 * ((ptrdiff_t)r * pred_stride);
      for (int c = 0; c < max_blocks_wide; ++c) {
        const int ncoeffs = yrd_idtx_4x4_neon(
            src_row + 4 * c, src_stride, pred_row + 4 * c, pred_stride,
            v_quant_dc, v_quant_ac, v_dequant_dc, v_dequant_ac, v_round_dc,
            v_round_ac, iscan, &rate, &dist);
        assert(ncoeffs >= 0 && ncoeffs <= 16);
        x->txfm_search_info.blk_skip[r * num_4x4_w + c] = (ncoeffs == 0);
        eob_cost += get_msb(ncoeffs + 1);
      }
    }
  }
  this_rdc->rate = rate;
  this_rdc->dist = dist;
  yrd_finish_neon(this_rdc, skippable, eob_cost == 0, eob_cost);
}

void av1_nonrd_block_yrd_idtx_lbd_neon(MACROBLOCK *x,
                                       const uint8_t *const pred_buf,
                                       int pred_stride, RD_STATS *this_rdc,
                                       int *skippable, BLOCK_SIZE bsize,
                                       TX_SIZE tx_size) {
  assert(bsize < BLOCK_SIZES_ALL);
  assert(!is_cur_buf_hbd(&x->e_mbd));
  const struct macroblock_plane *const p = &x->plane[AOM_PLANE_Y];
  assert(p->quant_fp_QTX[0] > 0 && p->dequant_QTX[0] >= 4);
  assert(p->quant_fp_QTX[1] > 0 && p->dequant_QTX[1] >= 4);
  assert((int)p->quant_fp_QTX[0] * p->dequant_QTX[0] <= 65536);
  assert((int)p->quant_fp_QTX[1] * p->dequant_QTX[1] <= 65536);
  (void)p;
  if (tx_size == TX_16X16) {
    block_yrd_idtx_lbd_16x16_neon(x, pred_buf, pred_stride, this_rdc, skippable,
                                  bsize);
  } else if (tx_size == TX_8X8) {
    block_yrd_idtx_lbd_8x8_neon(x, pred_buf, pred_stride, this_rdc, skippable,
                                bsize);
  } else {
    assert(tx_size == TX_4X4);
    block_yrd_idtx_lbd_4x4_neon(x, pred_buf, pred_stride, this_rdc, skippable,
                                bsize);
  }
}
