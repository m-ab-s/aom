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

#include <arm_neon.h>

#include "config/aom_dsp_rtcd.h"
#include "config/aom_config.h"

#include "aom/aom_integer.h"
#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/transpose_neon.h"

static inline uint8x8_t lpf_mask(uint8x8_t p3q3, uint8x8_t p2q2, uint8x8_t p1q1,
                                 uint8x8_t p0q0, const uint8_t blimit,
                                 const uint8_t limit) {
  // Calculate mask values for four samples
  uint32x2x2_t p0q0_p1q1;
  uint16x8_t temp_16x8;
  uint16x4_t temp0_16x4, temp1_16x4;
  uint8x8_t mask_8x8, temp_8x8;
  const uint8x8_t limit_8x8 = vdup_n_u8(limit);
  const uint16x4_t blimit_16x4 = vdup_n_u16((uint16_t)blimit);

  mask_8x8 = vabd_u8(p3q3, p2q2);
  mask_8x8 = vmax_u8(mask_8x8, vabd_u8(p2q2, p1q1));
  mask_8x8 = vmax_u8(mask_8x8, vabd_u8(p1q1, p0q0));
  mask_8x8 = vcle_u8(mask_8x8, limit_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(mask_8x8)));
  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  p0q0_p1q1 = vtrn_u32(vreinterpret_u32_u8(p0q0), vreinterpret_u32_u8(p1q1));
  temp_8x8 = vabd_u8(vreinterpret_u8_u32(p0q0_p1q1.val[0]),
                     vreinterpret_u8_u32(p0q0_p1q1.val[1]));
  temp_16x8 = vmovl_u8(temp_8x8);
  temp0_16x4 = vshl_n_u16(vget_low_u16(temp_16x8), 1);
  temp1_16x4 = vshr_n_u16(vget_high_u16(temp_16x8), 1);
  temp0_16x4 = vadd_u16(temp0_16x4, temp1_16x4);
  temp0_16x4 = vcle_u16(temp0_16x4, blimit_16x4);
  temp_8x8 = vmovn_u16(vcombine_u16(temp0_16x4, temp0_16x4));

  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  return mask_8x8;
}

static inline uint8x8_t lpf_mask2(uint8x8_t p1q1, uint8x8_t p0q0,
                                  const uint8_t blimit, const uint8_t limit) {
  uint32x2x2_t p0q0_p1q1;
  uint16x8_t temp_16x8;
  uint16x4_t temp0_16x4, temp1_16x4;
  const uint16x4_t blimit_16x4 = vdup_n_u16(blimit);
  const uint8x8_t limit_8x8 = vdup_n_u8(limit);
  uint8x8_t mask_8x8, temp_8x8;

  mask_8x8 = vabd_u8(p1q1, p0q0);
  mask_8x8 = vcle_u8(mask_8x8, limit_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(mask_8x8)));
  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  p0q0_p1q1 = vtrn_u32(vreinterpret_u32_u8(p0q0), vreinterpret_u32_u8(p1q1));
  temp_8x8 = vabd_u8(vreinterpret_u8_u32(p0q0_p1q1.val[0]),
                     vreinterpret_u8_u32(p0q0_p1q1.val[1]));
  temp_16x8 = vmovl_u8(temp_8x8);
  temp0_16x4 = vshl_n_u16(vget_low_u16(temp_16x8), 1);
  temp1_16x4 = vshr_n_u16(vget_high_u16(temp_16x8), 1);
  temp0_16x4 = vadd_u16(temp0_16x4, temp1_16x4);
  temp0_16x4 = vcle_u16(temp0_16x4, blimit_16x4);
  temp_8x8 = vmovn_u16(vcombine_u16(temp0_16x4, temp0_16x4));

  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  return mask_8x8;
}

static inline uint8x8_t lpf_flat_mask4(uint8x8_t p3q3, uint8x8_t p2q2,
                                       uint8x8_t p1q1, uint8x8_t p0q0) {
  const uint8x8_t thresh_8x8 = vdup_n_u8(1);  // for bd==8 threshold is always 1
  uint8x8_t flat_8x8, temp_8x8;

  flat_8x8 = vabd_u8(p1q1, p0q0);
  flat_8x8 = vmax_u8(flat_8x8, vabd_u8(p2q2, p0q0));
  flat_8x8 = vmax_u8(flat_8x8, vabd_u8(p3q3, p0q0));
  flat_8x8 = vcle_u8(flat_8x8, thresh_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(flat_8x8)));
  flat_8x8 = vand_u8(flat_8x8, temp_8x8);

  return flat_8x8;
}

static inline uint8x8_t lpf_flat_mask3(uint8x8_t p2q2, uint8x8_t p1q1,
                                       uint8x8_t p0q0) {
  const uint8x8_t thresh_8x8 = vdup_n_u8(1);  // for bd==8 threshold is always 1
  uint8x8_t flat_8x8, temp_8x8;

  flat_8x8 = vabd_u8(p1q1, p0q0);
  flat_8x8 = vmax_u8(flat_8x8, vabd_u8(p2q2, p0q0));
  flat_8x8 = vcle_u8(flat_8x8, thresh_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(flat_8x8)));
  flat_8x8 = vand_u8(flat_8x8, temp_8x8);

  return flat_8x8;
}

static inline uint8x8_t lpf_mask3_chroma(uint8x8_t p2q2, uint8x8_t p1q1,
                                         uint8x8_t p0q0, const uint8_t blimit,
                                         const uint8_t limit) {
  // Calculate mask3 values for four samples
  uint32x2x2_t p0q0_p1q1;
  uint16x8_t temp_16x8;
  uint16x4_t temp0_16x4, temp1_16x4;
  uint8x8_t mask_8x8, temp_8x8;
  const uint8x8_t limit_8x8 = vdup_n_u8(limit);
  const uint16x4_t blimit_16x4 = vdup_n_u16((uint16_t)blimit);

  mask_8x8 = vabd_u8(p2q2, p1q1);
  mask_8x8 = vmax_u8(mask_8x8, vabd_u8(p1q1, p0q0));
  mask_8x8 = vcle_u8(mask_8x8, limit_8x8);

  temp_8x8 = vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(mask_8x8)));
  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  p0q0_p1q1 = vtrn_u32(vreinterpret_u32_u8(p0q0), vreinterpret_u32_u8(p1q1));
  temp_8x8 = vabd_u8(vreinterpret_u8_u32(p0q0_p1q1.val[0]),
                     vreinterpret_u8_u32(p0q0_p1q1.val[1]));
  temp_16x8 = vmovl_u8(temp_8x8);
  temp0_16x4 = vshl_n_u16(vget_low_u16(temp_16x8), 1);
  temp1_16x4 = vshr_n_u16(vget_high_u16(temp_16x8), 1);
  temp0_16x4 = vadd_u16(temp0_16x4, temp1_16x4);
  temp0_16x4 = vcle_u16(temp0_16x4, blimit_16x4);
  temp_8x8 = vmovn_u16(vcombine_u16(temp0_16x4, temp0_16x4));

  mask_8x8 = vand_u8(mask_8x8, temp_8x8);

  return mask_8x8;
}

static inline void filter4(const uint8x8_t p0q0, const uint8x8_t p1q1,
                           uint8x8_t *p0q0_output, uint8x8_t *p1q1_output,
                           uint8x8_t mask_8x8, const uint8_t thresh) {
  const uint8x8_t thresh_f4 = vdup_n_u8(thresh);
  const int8x8_t sign_mask = vdup_n_s8(0x80);
  const int8x8_t val_4 = vdup_n_s8(4);
  const int8x8_t val_3 = vdup_n_s8(3);

  int8x8_t pq_s0 = veor_s8(vreinterpret_s8_u8(p0q0), sign_mask);
  int8x8_t pq_s1 = veor_s8(vreinterpret_s8_u8(p1q1), sign_mask);

  int32x2x2_t ps0_qs0 =
      vtrn_s32(vreinterpret_s32_s8(pq_s0), vreinterpret_s32_s8(pq_s0));
  int32x2x2_t ps1_qs1 =
      vtrn_s32(vreinterpret_s32_s8(pq_s1), vreinterpret_s32_s8(pq_s1));
  int8x8_t ps0_s8 = vreinterpret_s8_s32(ps0_qs0.val[0]);
  int8x8_t qs0_s8 = vreinterpret_s8_s32(ps0_qs0.val[1]);
  int8x8_t ps1_s8 = vreinterpret_s8_s32(ps1_qs1.val[0]);
  int8x8_t qs1_s8 = vreinterpret_s8_s32(ps1_qs1.val[1]);

  // hev_mask
  uint8x8_t temp0_8x8 = vcgt_u8(vabd_u8(p0q0, p1q1), thresh_f4);
  uint8x8_t temp1_8x8 =
      vreinterpret_u8_u32(vrev64_u32(vreinterpret_u32_u8(temp0_8x8)));
  int8x8_t hev_8x8 = vreinterpret_s8_u8(vorr_u8(temp0_8x8, temp1_8x8));

  // add outer taps if we have high edge variance
  int8x8_t filter_s8 = vqsub_s8(ps1_s8, qs1_s8);
  filter_s8 = vand_s8(filter_s8, hev_8x8);

  // inner taps
  int8x8_t temp_s8 = vqsub_s8(qs0_s8, ps0_s8);
  int16x8_t filter_s16 = vmovl_s8(filter_s8);
  filter_s16 = vmlal_s8(filter_s16, temp_s8, val_3);
  filter_s8 = vqmovn_s16(filter_s16);
  filter_s8 = vand_s8(filter_s8, vreinterpret_s8_u8(mask_8x8));

  int8x8_t filter1_s8 = vqadd_s8(filter_s8, val_4);
  int8x8_t filter2_s8 = vqadd_s8(filter_s8, val_3);
  filter1_s8 = vshr_n_s8(filter1_s8, 3);
  filter2_s8 = vshr_n_s8(filter2_s8, 3);

  int8x8_t oq0 = veor_s8(vqsub_s8(qs0_s8, filter1_s8), sign_mask);
  int8x8_t op0 = veor_s8(vqadd_s8(ps0_s8, filter2_s8), sign_mask);

  filter_s8 = vrshr_n_s8(filter1_s8, 1);
  filter_s8 = vbic_s8(filter_s8, hev_8x8);

  int8x8_t oq1 = veor_s8(vqsub_s8(qs1_s8, filter_s8), sign_mask);
  int8x8_t op1 = veor_s8(vqadd_s8(ps1_s8, filter_s8), sign_mask);

  *p0q0_output = vreinterpret_u8_s8(vext_s8(op0, oq0, 4));
  *p1q1_output = vreinterpret_u8_s8(vext_s8(op1, oq1, 4));
}

static inline void filter8(const uint8x8_t p0q0, const uint8x8_t p1q1,
                           const uint8x8_t p2q2, const uint8x8_t p3q3,
                           uint8x8_t *p0q0_output, uint8x8_t *p1q1_output,
                           uint8x8_t *p2q2_output) {
  // Reverse p and q.
  uint8x8_t q0p0 = vext_u8(p0q0, p0q0, 4);
  uint8x8_t q1p1 = vext_u8(p1q1, p1q1, 4);
  uint8x8_t q2p2 = vext_u8(p2q2, p2q2, 4);

  uint16x8_t p0q0_p1q1 = vaddl_u8(p0q0, p1q1);
  uint16x8_t p2q2_p3q3 = vaddl_u8(p3q3, p2q2);
  uint16x8_t out = vaddq_u16(p0q0_p1q1, p2q2_p3q3);

  uint16x8_t q0p0_p3q3 = vaddl_u8(q0p0, p3q3);
  uint16x8_t out_q0p0_p3q3 = vaddq_u16(out, q0p0_p3q3);

  uint16x8_t out_pq2 = vaddq_u16(out_q0p0_p3q3, p2q2_p3q3);

  uint16x8_t p1q1_q1p1 = vaddl_u8(p1q1, q1p1);
  uint16x8_t out_pq1 = vaddq_u16(out_q0p0_p3q3, p1q1_q1p1);

  uint16x8_t q0p0_p0q0 = vaddl_u8(q0p0, p0q0);
  uint16x8_t q1p1_q2p2 = vaddl_u8(q1p1, q2p2);
  uint16x8_t out_pq0 = vaddq_u16(q0p0_p0q0, q1p1_q2p2);
  out_pq0 = vaddq_u16(out_pq0, out);

  *p0q0_output = vrshrn_n_u16(out_pq0, 3);
  *p1q1_output = vrshrn_n_u16(out_pq1, 3);
  *p2q2_output = vrshrn_n_u16(out_pq2, 3);
}

static inline void filter14(const uint8x8_t p0q0, const uint8x8_t p1q1,
                            const uint8x8_t p2q2, const uint8x8_t p3q3,
                            const uint8x8_t p4q4, const uint8x8_t p5q5,
                            const uint8x8_t p6q6, uint8x8_t *p0q0_output,
                            uint8x8_t *p1q1_output, uint8x8_t *p2q2_output,
                            uint8x8_t *p3q3_output, uint8x8_t *p4q4_output,
                            uint8x8_t *p5q5_output) {
  // Reverse p and q.
  uint8x8_t q0p0 = vext_u8(p0q0, p0q0, 4);
  uint8x8_t q1p1 = vext_u8(p1q1, p1q1, 4);
  uint8x8_t q2p2 = vext_u8(p2q2, p2q2, 4);
  uint8x8_t q3p3 = vext_u8(p3q3, p3q3, 4);
  uint8x8_t q4p4 = vext_u8(p4q4, p4q4, 4);
  uint8x8_t q5p5 = vext_u8(p5q5, p5q5, 4);

  uint16x8_t p0q0_p1q1 = vaddl_u8(p0q0, p1q1);
  uint16x8_t p2q2_p3q3 = vaddl_u8(p2q2, p3q3);
  uint16x8_t out = vaddq_u16(p0q0_p1q1, p2q2_p3q3);

  uint16x8_t q0p0_p4q4 = vaddl_u8(q0p0, p4q4);
  uint16x8_t p5q5_p6q6 = vaddl_u8(p5q5, p6q6);
  uint16x8_t tmp = vaddq_u16(q0p0_p4q4, p5q5_p6q6);
  // This offset removes the need for a rounding shift at the end.
  uint16x8_t tmp_offset = vaddq_u16(tmp, vdupq_n_u16(1 << 3));
  out = vaddq_u16(out, tmp_offset);

  uint16x8_t out_pq5 = vaddw_u8(out, p4q4);
  uint16x8_t out_pq4 = vaddw_u8(out_pq5, p3q3);
  uint16x8_t out_pq3 = vaddw_u8(out_pq4, p2q2);

  out_pq5 = vaddw_u8(out_pq5, p5q5);

  uint16x8_t out_pq0 = vaddw_u8(out, p1q1);
  uint16x8_t out_pq1 = vaddw_u8(out_pq0, p2q2);
  uint16x8_t out_pq2 = vaddw_u8(out_pq1, p3q3);

  uint16x8_t p0q0_q0p0 = vaddl_u8(p0q0, q0p0);
  out_pq0 = vaddq_u16(out_pq0, p0q0_q0p0);

  uint16x8_t p0q0_p6q6 = vaddl_u8(p0q0, p6q6);
  out_pq1 = vaddq_u16(out_pq1, p0q0_p6q6);
  uint16x8_t p5q5_q1p1 = vaddl_u8(p5q5, q1p1);
  out_pq4 = vaddq_u16(out_pq4, p5q5_q1p1);

  uint16x8_t p6q6_p6q6 = vaddl_u8(p6q6, p6q6);
  out_pq2 = vaddq_u16(out_pq2, p6q6_p6q6);
  uint16x8_t p6q6_temp = vaddw_u8(p6q6_p6q6, p6q6);
  out_pq3 = vaddq_u16(out_pq3, p6q6_temp);
  p6q6_temp = vaddw_u8(p6q6_temp, p6q6);
  out_pq4 = vaddq_u16(out_pq4, p6q6_temp);
  p6q6_temp = vaddq_u16(p6q6_temp, p6q6_p6q6);
  out_pq5 = vaddq_u16(out_pq5, p6q6_temp);

  uint16x8_t qp_sum = vaddl_u8(q2p2, q1p1);
  out_pq3 = vaddq_u16(out_pq3, qp_sum);

  qp_sum = vaddw_u8(qp_sum, q3p3);
  out_pq2 = vaddq_u16(out_pq2, qp_sum);

  qp_sum = vaddw_u8(qp_sum, q4p4);
  out_pq1 = vaddq_u16(out_pq1, qp_sum);

  qp_sum = vaddw_u8(qp_sum, q5p5);
  out_pq0 = vaddq_u16(out_pq0, qp_sum);

  *p0q0_output = vshrn_n_u16(out_pq0, 4);
  *p1q1_output = vshrn_n_u16(out_pq1, 4);
  *p2q2_output = vshrn_n_u16(out_pq2, 4);
  *p3q3_output = vshrn_n_u16(out_pq3, 4);
  *p4q4_output = vshrn_n_u16(out_pq4, 4);
  *p5q5_output = vshrn_n_u16(out_pq5, 4);
}

// Force-inline on AArch64 so callers avoid the 9-argument call overhead on
// active edges while zero-mask edges remain shrink-wrapped; keep plain inline
// on 32-bit ARM so its inlining heuristics are unchanged.
#if AOM_ARCH_AARCH64
#define LPF_14_INLINE AOM_FORCE_INLINE
#else
#define LPF_14_INLINE inline
#endif
static LPF_14_INLINE void lpf_14_neon(const uint8x8_t p6q6, uint8x8_t *p5q5,
                                      uint8x8_t *p4q4, uint8x8_t *p3q3,
                                      uint8x8_t *p2q2, uint8x8_t *p1q1,
                                      uint8x8_t *p0q0, const uint8x8_t mask_8x8,
                                      const uint8_t thresh) {
  uint8x8_t out_f14_pq0, out_f14_pq1, out_f14_pq2, out_f14_pq3, out_f14_pq4,
      out_f14_pq5;
  uint8x8_t out_f7_pq0, out_f7_pq1, out_f7_pq2;
  uint8x8_t out_f4_pq0, out_f4_pq1;

  uint8x8_t flat_8x8 = lpf_flat_mask4(*p3q3, *p2q2, *p1q1, *p0q0);
  uint8x8_t flat2_8x8 = lpf_flat_mask4(p6q6, *p5q5, *p4q4, *p0q0);

  uint8x8_t filter8_cond = vand_u8(flat_8x8, mask_8x8);
  uint8x8_t filter4_cond = vmvn_u8(filter8_cond);
  uint8x8_t filter14_cond = vand_u8(filter8_cond, flat2_8x8);

  if (vget_lane_s64(vreinterpret_s64_u8(filter14_cond), 0) == -1) {
    // Only filter14() applies.
    filter14(*p0q0, *p1q1, *p2q2, *p3q3, *p4q4, *p5q5, p6q6, &out_f14_pq0,
             &out_f14_pq1, &out_f14_pq2, &out_f14_pq3, &out_f14_pq4,
             &out_f14_pq5);

    *p0q0 = out_f14_pq0;
    *p1q1 = out_f14_pq1;
    *p2q2 = out_f14_pq2;
    *p3q3 = out_f14_pq3;
    *p4q4 = out_f14_pq4;
    *p5q5 = out_f14_pq5;
  } else if (vget_lane_u64(vreinterpret_u64_u8(filter14_cond), 0) == 0 &&
             vget_lane_s64(vreinterpret_s64_u8(filter8_cond), 0) == -1) {
    // Only filter8() applies.
    filter8(*p0q0, *p1q1, *p2q2, *p3q3, &out_f7_pq0, &out_f7_pq1, &out_f7_pq2);

    *p0q0 = out_f7_pq0;
    *p1q1 = out_f7_pq1;
    *p2q2 = out_f7_pq2;
  } else {
    filter4(*p0q0, *p1q1, &out_f4_pq0, &out_f4_pq1, mask_8x8, thresh);

    if (vget_lane_u64(vreinterpret_u64_u8(filter14_cond), 0) == 0 &&
        vget_lane_u64(vreinterpret_u64_u8(filter8_cond), 0) == 0) {
      // filter8() and filter14() do not apply, but filter4() applies to one or
      // more values.
      *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
      *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);
    } else {
      filter8(*p0q0, *p1q1, *p2q2, *p3q3, &out_f7_pq0, &out_f7_pq1,
              &out_f7_pq2);

      if (vget_lane_u64(vreinterpret_u64_u8(filter14_cond), 0) == 0) {
        // filter14() does not apply, but filter8() and filter4() apply to one
        // or more values. filter4 outputs
        *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
        *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);

        // filter8 outputs
        *p0q0 = vbsl_u8(filter8_cond, out_f7_pq0, *p0q0);
        *p1q1 = vbsl_u8(filter8_cond, out_f7_pq1, *p1q1);
        *p2q2 = vbsl_u8(filter8_cond, out_f7_pq2, *p2q2);
      } else {
        // All filters may contribute values to final outputs.
        filter14(*p0q0, *p1q1, *p2q2, *p3q3, *p4q4, *p5q5, p6q6, &out_f14_pq0,
                 &out_f14_pq1, &out_f14_pq2, &out_f14_pq3, &out_f14_pq4,
                 &out_f14_pq5);

        // filter4 outputs
        *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
        *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);

        // filter8 outputs
        *p0q0 = vbsl_u8(filter8_cond, out_f7_pq0, *p0q0);
        *p1q1 = vbsl_u8(filter8_cond, out_f7_pq1, *p1q1);
        *p2q2 = vbsl_u8(filter8_cond, out_f7_pq2, *p2q2);

        // filter14 outputs
        *p0q0 = vbsl_u8(filter14_cond, out_f14_pq0, *p0q0);
        *p1q1 = vbsl_u8(filter14_cond, out_f14_pq1, *p1q1);
        *p2q2 = vbsl_u8(filter14_cond, out_f14_pq2, *p2q2);
        *p3q3 = vbsl_u8(filter14_cond, out_f14_pq3, *p3q3);
        *p4q4 = vbsl_u8(filter14_cond, out_f14_pq4, *p4q4);
        *p5q5 = vbsl_u8(filter14_cond, out_f14_pq5, *p5q5);
      }
    }
  }
}

static inline void lpf_8_neon(uint8x8_t *p3q3, uint8x8_t *p2q2, uint8x8_t *p1q1,
                              uint8x8_t *p0q0, const uint8_t blimit,
                              const uint8_t limit, const uint8_t thresh) {
  uint8x8_t out_f7_pq0, out_f7_pq1, out_f7_pq2;
  uint8x8_t out_f4_pq0, out_f4_pq1;

  // Calculate filter masks.
  uint8x8_t mask_8x8 = lpf_mask(*p3q3, *p2q2, *p1q1, *p0q0, blimit, limit);

  // No filtering.
  if (vget_lane_u64(vreinterpret_u64_u8(mask_8x8), 0) == 0) {
    return;
  }

  uint8x8_t flat_8x8 = lpf_flat_mask4(*p3q3, *p2q2, *p1q1, *p0q0);
  uint8x8_t filter8_cond = vand_u8(flat_8x8, mask_8x8);
  uint8x8_t filter4_cond = vmvn_u8(filter8_cond);

  // Not needing filter4() at all is a very common case, so isolate it to avoid
  // needlessly computing filter4().
  if (vget_lane_s64(vreinterpret_s64_u8(filter8_cond), 0) == -1) {
    filter8(*p0q0, *p1q1, *p2q2, *p3q3, &out_f7_pq0, &out_f7_pq1, &out_f7_pq2);

    *p0q0 = out_f7_pq0;
    *p1q1 = out_f7_pq1;
    *p2q2 = out_f7_pq2;
  } else {
    filter4(*p0q0, *p1q1, &out_f4_pq0, &out_f4_pq1, mask_8x8, thresh);

    if (vget_lane_u64(vreinterpret_u64_u8(filter8_cond), 0) == 0) {
      // filter8() does not apply, but filter4() applies to one or more values.
      *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
      *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);
    } else {
      filter8(*p0q0, *p1q1, *p2q2, *p3q3, &out_f7_pq0, &out_f7_pq1,
              &out_f7_pq2);

      // filter4 outputs
      *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
      *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);

      // filter8 outputs
      *p0q0 = vbsl_u8(filter8_cond, out_f7_pq0, *p0q0);
      *p1q1 = vbsl_u8(filter8_cond, out_f7_pq1, *p1q1);
      *p2q2 = vbsl_u8(filter8_cond, out_f7_pq2, *p2q2);
    }
  }
}

static inline void filter6(const uint8x8_t p0q0, const uint8x8_t p1q1,
                           const uint8x8_t p2q2, uint8x8_t *p0q0_output,
                           uint8x8_t *p1q1_output) {
  uint8x8_t q0p0 = vext_u8(p0q0, p0q0, 4);

  uint16x8_t p0q0_p1q1 = vaddl_u8(p0q0, p1q1);
  uint16x8_t out = vaddq_u16(p0q0_p1q1, p0q0_p1q1);

  uint16x8_t q0p0_p2q2 = vaddl_u8(q0p0, p2q2);
  out = vaddq_u16(out, q0p0_p2q2);

  uint16x8_t q0p0_q1p1 = vextq_u16(p0q0_p1q1, p0q0_p1q1, 4);
  uint16x8_t out_pq0 = vaddq_u16(out, q0p0_q1p1);

  uint16x8_t p2q2_p2q2 = vaddl_u8(p2q2, p2q2);
  uint16x8_t out_pq1 = vaddq_u16(out, p2q2_p2q2);

  *p0q0_output = vrshrn_n_u16(out_pq0, 3);
  *p1q1_output = vrshrn_n_u16(out_pq1, 3);
}

static inline void lpf_6_neon(uint8x8_t *p2q2, uint8x8_t *p1q1, uint8x8_t *p0q0,
                              const uint8_t blimit, const uint8_t limit,
                              const uint8_t thresh) {
  uint8x8_t out_f6_pq0, out_f6_pq1;
  uint8x8_t out_f4_pq0, out_f4_pq1;

  // Calculate filter masks.
  uint8x8_t mask_8x8 = lpf_mask3_chroma(*p2q2, *p1q1, *p0q0, blimit, limit);

  // No filtering.
  if (vget_lane_u64(vreinterpret_u64_u8(mask_8x8), 0) == 0) {
    return;
  }

  uint8x8_t flat_8x8 = lpf_flat_mask3(*p2q2, *p1q1, *p0q0);
  uint8x8_t filter6_cond = vand_u8(flat_8x8, mask_8x8);
  uint8x8_t filter4_cond = vmvn_u8(filter6_cond);

  // Not needing filter4 at all is a very common case, so isolate it to avoid
  // needlessly computing filter4.
  if (vget_lane_s64(vreinterpret_s64_u8(filter6_cond), 0) == -1) {
    filter6(*p0q0, *p1q1, *p2q2, &out_f6_pq0, &out_f6_pq1);

    *p0q0 = out_f6_pq0;
    *p1q1 = out_f6_pq1;
  } else {
    filter4(*p0q0, *p1q1, &out_f4_pq0, &out_f4_pq1, mask_8x8, thresh);

    if (vget_lane_u64(vreinterpret_u64_u8(filter6_cond), 0) == 0) {
      // filter6 does not apply, but filter4 applies to one or more values.
      *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
      *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);
    } else {
      // All filters may contribute to the final output.
      filter6(*p0q0, *p1q1, *p2q2, &out_f6_pq0, &out_f6_pq1);

      // filter4 outputs
      *p0q0 = vbsl_u8(filter4_cond, out_f4_pq0, *p0q0);
      *p1q1 = vbsl_u8(filter4_cond, out_f4_pq1, *p1q1);

      // filter6 outputs
      *p0q0 = vbsl_u8(filter6_cond, out_f6_pq0, *p0q0);
      *p1q1 = vbsl_u8(filter6_cond, out_f6_pq1, *p1q1);
    }
  }
}

static inline void lpf_4_neon(uint8x8_t *p1q1, uint8x8_t *p0q0,
                              const uint8_t blimit, const uint8_t limit,
                              const uint8_t thresh) {
  uint8x8_t out_f4_pq0, out_f4_pq1;

  // Calculate filter mask
  uint8x8_t mask_8x8 = lpf_mask2(*p1q1, *p0q0, blimit, limit);

  // No filtering.
  if (vget_lane_u64(vreinterpret_u64_u8(mask_8x8), 0) == 0) {
    return;
  }

  filter4(*p0q0, *p1q1, &out_f4_pq0, &out_f4_pq1, mask_8x8, thresh);

  *p0q0 = out_f4_pq0;
  *p1q1 = out_f4_pq1;
}

// Broadcast edge 0 into lanes 0..3 and edge 1 into lanes 4..7.
static AOM_FORCE_INLINE uint8x8_t dup_4x2_u8(uint8_t a, uint8_t b) {
  return vext_u8(vdup_n_u8(a), vdup_n_u8(b), 4);
}

static AOM_FORCE_INLINE int any_nonzero_u8x8(uint8x8_t v) {
  return vget_lane_u64(vreinterpret_u64_u8(v), 0) != 0;
}

static AOM_FORCE_INLINE int all_ones_u8x8(uint8x8_t v) {
  return vget_lane_u64(vreinterpret_u64_u8(v), 0) == UINT64_MAX;
}

static AOM_FORCE_INLINE int any_nonzero_u8x16(uint8x16_t v) {
#if AOM_ARCH_AARCH64
  return vmaxvq_u32(vreinterpretq_u32_u8(v)) != 0;
#else
  const uint64x2_t v64 = vreinterpretq_u64_u8(v);
  return (vgetq_lane_u64(v64, 0) | vgetq_lane_u64(v64, 1)) != 0;
#endif
}

static AOM_FORCE_INLINE int all_ones_u8x16(uint8x16_t v) {
#if AOM_ARCH_AARCH64
  return vminvq_u32(vreinterpretq_u32_u8(v)) == UINT32_MAX;
#else
  const uint64x2_t v64 = vreinterpretq_u64_u8(v);
  return (vgetq_lane_u64(v64, 0) & vgetq_lane_u64(v64, 1)) == UINT64_MAX;
#endif
}

// Computes (2 * |p0 - q0| + (|p1 - q1| >> 1)) <= blimit across 8 lanes without
// widening or 8-bit saturation false positives (even for blimit == 255).
static AOM_FORCE_INLINE uint8x8_t outer_mask_u8x8(uint8x8_t p1, uint8x8_t p0,
                                                  uint8x8_t q0, uint8x8_t q1,
                                                  uint8x8_t v_blim) {
  const uint8x8_t abd_p0q0 = vabd_u8(p0, q0);
  const uint8x8_t b_half = vshr_n_u8(vabd_u8(p1, q1), 1);
  const uint8x8_t ok1 = vcge_u8(v_blim, b_half);
  const uint8x8_t half_diff = vshr_n_u8(vsub_u8(v_blim, b_half), 1);
  const uint8x8_t ok2 = vcle_u8(abd_p0q0, half_diff);
  return vand_u8(ok1, ok2);
}

static AOM_FORCE_INLINE uint8x16_t outer_mask_u8x16(uint8x16_t p1,
                                                    uint8x16_t p0,
                                                    uint8x16_t q0,
                                                    uint8x16_t q1,
                                                    uint8x16_t v_blim) {
  const uint8x16_t abd_p0q0 = vabdq_u8(p0, q0);
  const uint8x16_t b_half = vshrq_n_u8(vabdq_u8(p1, q1), 1);
  const uint8x16_t ok1 = vcgeq_u8(v_blim, b_half);
  const uint8x16_t half_diff = vshrq_n_u8(vsubq_u8(v_blim, b_half), 1);
  const uint8x16_t ok2 = vcleq_u8(abd_p0q0, half_diff);
  return vandq_u8(ok1, ok2);
}

static AOM_FORCE_INLINE void filter4_u8x8(
    const uint8x8_t p1, const uint8x8_t p0, const uint8x8_t q0,
    const uint8x8_t q1, const uint8x8_t mask, const uint8x8_t hev,
    uint8x8_t *op1, uint8x8_t *op0, uint8x8_t *oq0, uint8x8_t *oq1) {
  const int8x8_t sign_mask = vdup_n_s8(-128);
  const int8x8_t val_4 = vdup_n_s8(4);
  const int8x8_t val_3 = vdup_n_s8(3);

  const int8x8_t ps1 = veor_s8(vreinterpret_s8_u8(p1), sign_mask);
  const int8x8_t ps0 = veor_s8(vreinterpret_s8_u8(p0), sign_mask);
  const int8x8_t qs0 = veor_s8(vreinterpret_s8_u8(q0), sign_mask);
  const int8x8_t qs1 = veor_s8(vreinterpret_s8_u8(q1), sign_mask);

  int8x8_t filter = vand_s8(vqsub_s8(ps1, qs1), vreinterpret_s8_u8(hev));

  const int8x8_t qs0_ps0 = vqsub_s8(qs0, ps0);
  int16x8_t filter_s16 = vmovl_s8(filter);
  filter_s16 = vmlal_s8(filter_s16, qs0_ps0, val_3);
  filter = vand_s8(vqmovn_s16(filter_s16), vreinterpret_s8_u8(mask));

  const int8x8_t filter1 = vshr_n_s8(vqadd_s8(filter, val_4), 3);
  const int8x8_t filter2 = vshr_n_s8(vqadd_s8(filter, val_3), 3);

  *oq0 = vreinterpret_u8_s8(veor_s8(vqsub_s8(qs0, filter1), sign_mask));
  *op0 = vreinterpret_u8_s8(veor_s8(vqadd_s8(ps0, filter2), sign_mask));

  filter = vbic_s8(vrshr_n_s8(filter1, 1), vreinterpret_s8_u8(hev));

  *oq1 = vreinterpret_u8_s8(veor_s8(vqsub_s8(qs1, filter), sign_mask));
  *op1 = vreinterpret_u8_s8(veor_s8(vqadd_s8(ps1, filter), sign_mask));
}

static AOM_FORCE_INLINE void filter4_u8x16(
    const uint8x16_t p1, const uint8x16_t p0, const uint8x16_t q0,
    const uint8x16_t q1, const uint8x16_t mask, const uint8x16_t hev,
    uint8x16_t *op1, uint8x16_t *op0, uint8x16_t *oq0, uint8x16_t *oq1) {
  const int8x16_t sign_mask = vdupq_n_s8(-128);
  const int8x16_t val_4 = vdupq_n_s8(4);
  const int8x16_t val_3 = vdupq_n_s8(3);

  const int8x16_t ps1 = veorq_s8(vreinterpretq_s8_u8(p1), sign_mask);
  const int8x16_t ps0 = veorq_s8(vreinterpretq_s8_u8(p0), sign_mask);
  const int8x16_t qs0 = veorq_s8(vreinterpretq_s8_u8(q0), sign_mask);
  const int8x16_t qs1 = veorq_s8(vreinterpretq_s8_u8(q1), sign_mask);

  int8x16_t filter = vandq_s8(vqsubq_s8(ps1, qs1), vreinterpretq_s8_u8(hev));

  const int8x16_t qs0_ps0 = vqsubq_s8(qs0, ps0);
  const int16x8_t f_lo = vmlal_s8(vmovl_s8(vget_low_s8(filter)),
                                  vget_low_s8(qs0_ps0), vget_low_s8(val_3));
#if AOM_ARCH_AARCH64
  const int16x8_t f_hi = vmlal_high_s8(vmovl_high_s8(filter), qs0_ps0, val_3);
  filter = vqmovn_high_s16(vqmovn_s16(f_lo), f_hi);
#else
  const int16x8_t f_hi = vmlal_s8(vmovl_s8(vget_high_s8(filter)),
                                  vget_high_s8(qs0_ps0), vget_high_s8(val_3));
  filter = vcombine_s8(vqmovn_s16(f_lo), vqmovn_s16(f_hi));
#endif
  filter = vandq_s8(filter, vreinterpretq_s8_u8(mask));

  const int8x16_t filter1 = vshrq_n_s8(vqaddq_s8(filter, val_4), 3);
  const int8x16_t filter2 = vshrq_n_s8(vqaddq_s8(filter, val_3), 3);

  *oq0 = vreinterpretq_u8_s8(veorq_s8(vqsubq_s8(qs0, filter1), sign_mask));
  *op0 = vreinterpretq_u8_s8(veorq_s8(vqaddq_s8(ps0, filter2), sign_mask));

  filter = vbicq_s8(vrshrq_n_s8(filter1, 1), vreinterpretq_s8_u8(hev));

  *oq1 = vreinterpretq_u8_s8(veorq_s8(vqsubq_s8(qs1, filter), sign_mask));
  *op1 = vreinterpretq_u8_s8(veorq_s8(vqaddq_s8(ps1, filter), sign_mask));
}

static AOM_FORCE_INLINE void filter6_u8x8(
    const uint8x8_t p2, const uint8x8_t p1, const uint8x8_t p0,
    const uint8x8_t q0, const uint8x8_t q1, const uint8x8_t q2, uint8x8_t *op1,
    uint8x8_t *op0, uint8x8_t *oq0, uint8x8_t *oq1) {
  const uint16x8_t p1_p0 = vaddl_u8(p1, p0);
  const uint16x8_t q0_q1 = vaddl_u8(q0, q1);
  const uint16x8_t t_p = vaddw_u8(vshlq_n_u16(p1_p0, 1), q0);
  const uint16x8_t t_q = vaddw_u8(vshlq_n_u16(q0_q1, 1), p0);
  const uint16x8_t p2_x3 = vaddw_u8(vaddl_u8(p2, p2), p2);
  const uint16x8_t q2_x3 = vaddw_u8(vaddl_u8(q2, q2), q2);

  *op1 = vrshrn_n_u16(vaddq_u16(t_p, p2_x3), 3);
  *op0 = vrshrn_n_u16(vaddq_u16(vaddw_u8(t_p, p2), q0_q1), 3);
  *oq0 = vrshrn_n_u16(vaddq_u16(vaddw_u8(t_q, q2), p1_p0), 3);
  *oq1 = vrshrn_n_u16(vaddq_u16(t_q, q2_x3), 3);
}

static AOM_FORCE_INLINE void filter8_u8x8(
    const uint8x8_t p3, const uint8x8_t p2, const uint8x8_t p1,
    const uint8x8_t p0, const uint8x8_t q0, const uint8x8_t q1,
    const uint8x8_t q2, const uint8x8_t q3, uint8x8_t *op2, uint8x8_t *op1,
    uint8x8_t *op0, uint8x8_t *oq0, uint8x8_t *oq1, uint8x8_t *oq2) {
  const uint16x8_t p0_q0 = vaddl_u8(p0, q0);
  const uint16x8_t p1_q1 = vaddl_u8(p1, q1);
  const uint16x8_t p2_p3 = vaddl_u8(p2, p3);
  const uint16x8_t q2_q3 = vaddl_u8(q2, q3);
  const uint16x8_t base = vaddq_u16(p0_q0, p1_q1);
  const uint16x8_t base_p = vaddq_u16(base, p2_p3);
  const uint16x8_t base_q = vaddq_u16(base, q2_q3);

  *op2 =
      vrshrn_n_u16(vaddq_u16(vaddq_u16(vaddl_u8(p3, p3), vaddw_u8(p2_p3, p2)),
                             vaddw_u8(p0_q0, p1)),
                   3);
  *op1 = vrshrn_n_u16(vaddq_u16(base_p, vaddl_u8(p3, p1)), 3);
  *op0 = vrshrn_n_u16(vaddq_u16(base_p, vaddl_u8(p0, q2)), 3);
  *oq0 = vrshrn_n_u16(vaddq_u16(base_q, vaddl_u8(q0, p2)), 3);
  *oq1 = vrshrn_n_u16(vaddq_u16(base_q, vaddl_u8(q3, q1)), 3);
  *oq2 =
      vrshrn_n_u16(vaddq_u16(vaddq_u16(vaddl_u8(q3, q3), vaddw_u8(q2_q3, q2)),
                             vaddw_u8(p0_q0, q1)),
                   3);
}

static AOM_FORCE_INLINE uint8x16_t vrshrn4_u16_to_u8x16(uint16x8_t lo,
                                                        uint16x8_t hi) {
#if AOM_ARCH_AARCH64
  return vrshrn_high_n_u16(vrshrn_n_u16(lo, 4), hi, 4);
#else
  return vcombine_u8(vrshrn_n_u16(lo, 4), vrshrn_n_u16(hi, 4));
#endif
}

static AOM_FORCE_INLINE uint16x8_t vaddl_high_u8_pair(uint8x16_t a,
                                                      uint8x16_t b) {
#if AOM_ARCH_AARCH64
  return vaddl_high_u8(a, b);
#else
  return vaddl_u8(vget_high_u8(a), vget_high_u8(b));
#endif
}

static AOM_FORCE_INLINE uint16x8_t vaddw_high_u8_wrap(uint16x8_t a,
                                                      uint8x16_t b) {
#if AOM_ARCH_AARCH64
  return vaddw_high_u8(a, b);
#else
  return vaddw_u8(a, vget_high_u8(b));
#endif
}

// Sliding 15-tap window: final sums are <= 16 * 255 = 4080 and intermediate
// add-before-sub steps reach at most 18 * 255 = 4590, fitting in uint16x8_t.
static LPF_14_INLINE void filter14_u8x16_store(
    uint8_t *s, int pitch, const uint8x16_t p6, const uint8x16_t p5,
    const uint8x16_t p4, const uint8x16_t p3, const uint8x16_t p2,
    const uint8x16_t p1, const uint8x16_t p0, const uint8x16_t q0,
    const uint8x16_t q1, const uint8x16_t q2, const uint8x16_t q3,
    const uint8x16_t q4, const uint8x16_t q5, const uint8x16_t q6) {
  uint16x8_t sum_lo = vaddq_u16(vaddl_u8(vget_low_u8(p5), vget_low_u8(p4)),
                                vaddl_u8(vget_low_u8(p3), vget_low_u8(p2)));
  sum_lo = vaddq_u16(sum_lo, vaddl_u8(vget_low_u8(p1), vget_low_u8(p0)));
  sum_lo = vaddq_u16(sum_lo, vaddl_u8(vget_low_u8(q0), vget_low_u8(q1)));
  sum_lo = vaddq_u16(sum_lo, vaddl_u8(vget_low_u8(q2), vget_low_u8(q3)));
  sum_lo = vaddq_u16(sum_lo, vaddl_u8(vget_low_u8(q4), vget_low_u8(q5)));

  uint16x8_t sum_hi =
      vaddq_u16(vaddl_high_u8_pair(p5, p4), vaddl_high_u8_pair(p3, p2));
  sum_hi = vaddq_u16(sum_hi, vaddl_high_u8_pair(p1, p0));
  sum_hi = vaddq_u16(sum_hi, vaddl_high_u8_pair(q0, q1));
  sum_hi = vaddq_u16(sum_hi, vaddl_high_u8_pair(q2, q3));
  sum_hi = vaddq_u16(sum_hi, vaddl_high_u8_pair(q4, q5));

  uint16x8_t acc_p0_lo =
      vaddw_u8(vaddw_u8(sum_lo, vget_low_u8(p6)), vget_low_u8(p1));
  acc_p0_lo = vaddq_u16(acc_p0_lo, vaddl_u8(vget_low_u8(p0), vget_low_u8(q0)));
  uint16x8_t acc_p0_hi = vaddw_high_u8_wrap(vaddw_high_u8_wrap(sum_hi, p6), p1);
  acc_p0_hi = vaddq_u16(acc_p0_hi, vaddl_high_u8_pair(p0, q0));
  vst1q_u8(s - 1 * pitch, vrshrn4_u16_to_u8x16(acc_p0_lo, acc_p0_hi));

#define STEP_F14_STORE(off, add_a, add_b, sub_a, sub_b)                      \
  do {                                                                       \
    acc_lo = vsubq_u16(                                                      \
        vaddq_u16(acc_lo, vaddl_u8(vget_low_u8(add_a), vget_low_u8(add_b))), \
        vaddl_u8(vget_low_u8(sub_a), vget_low_u8(sub_b)));                   \
    acc_hi = vsubq_u16(vaddq_u16(acc_hi, vaddl_high_u8_pair(add_a, add_b)),  \
                       vaddl_high_u8_pair(sub_a, sub_b));                    \
    vst1q_u8(s + (off) * pitch, vrshrn4_u16_to_u8x16(acc_lo, acc_hi));       \
  } while (0)

  uint16x8_t acc_lo = acc_p0_lo;
  uint16x8_t acc_hi = acc_p0_hi;
  STEP_F14_STORE(-2, p6, p2, q0, q5);
  STEP_F14_STORE(-3, p6, p3, p0, q4);
  STEP_F14_STORE(-4, p6, p4, p1, q3);
  STEP_F14_STORE(-5, p6, p5, p2, q2);
  STEP_F14_STORE(-6, p6, p6, p3, q1);

  acc_lo = acc_p0_lo;
  acc_hi = acc_p0_hi;
  STEP_F14_STORE(0, q1, q6, p6, p1);
  STEP_F14_STORE(1, q6, q2, p0, p5);
  STEP_F14_STORE(2, q6, q3, q0, p4);
  STEP_F14_STORE(3, q6, q4, q1, p3);
  STEP_F14_STORE(4, q6, q5, q2, p2);
  STEP_F14_STORE(5, q6, q6, q3, p1);
#undef STEP_F14_STORE
}

// Sliding 15-tap window: intermediate add-before-sub values stay within
// [0, 18 * 255 = 4590], fitting without overflow in uint16x8_t.
static LPF_14_INLINE void filter14_u8x8(
    const uint8x8_t p6, const uint8x8_t p5, const uint8x8_t p4,
    const uint8x8_t p3, const uint8x8_t p2, const uint8x8_t p1,
    const uint8x8_t p0, const uint8x8_t q0, const uint8x8_t q1,
    const uint8x8_t q2, const uint8x8_t q3, const uint8x8_t q4,
    const uint8x8_t q5, const uint8x8_t q6, uint8x8_t *op5, uint8x8_t *op4,
    uint8x8_t *op3, uint8x8_t *op2, uint8x8_t *op1, uint8x8_t *op0,
    uint8x8_t *oq0, uint8x8_t *oq1, uint8x8_t *oq2, uint8x8_t *oq3,
    uint8x8_t *oq4, uint8x8_t *oq5) {
  uint16x8_t sum_p = vaddq_u16(vaddl_u8(p5, p4), vaddl_u8(p3, p2));
  sum_p = vaddq_u16(sum_p, vaddl_u8(p1, p0));
  uint16x8_t sum_q = vaddq_u16(vaddl_u8(q0, q1), vaddl_u8(q2, q3));
  sum_q = vaddq_u16(sum_q, vaddl_u8(q4, q5));
  const uint16x8_t sum_mid = vaddq_u16(sum_p, sum_q);

  uint16x8_t acc_p0 = vaddw_u8(vaddw_u8(sum_mid, p6), p1);
  acc_p0 = vaddq_u16(acc_p0, vaddl_u8(p0, q0));
  *op0 = vrshrn_n_u16(acc_p0, 4);

  uint16x8_t acc =
      vsubq_u16(vaddq_u16(acc_p0, vaddl_u8(p6, p2)), vaddl_u8(q0, q5));
  *op1 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(p6, p3)), vaddl_u8(p0, q4));
  *op2 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(p6, p4)), vaddl_u8(p1, q3));
  *op3 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(p6, p5)), vaddl_u8(p2, q2));
  *op4 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(p6, p6)), vaddl_u8(p3, q1));
  *op5 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc_p0, vaddl_u8(q1, q6)), vaddl_u8(p6, p1));
  *oq0 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(q6, q2)), vaddl_u8(p0, p5));
  *oq1 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(q6, q3)), vaddl_u8(q0, p4));
  *oq2 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(q6, q4)), vaddl_u8(q1, p3));
  *oq3 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(q6, q5)), vaddl_u8(q2, p2));
  *oq4 = vrshrn_n_u16(acc, 4);

  acc = vsubq_u16(vaddq_u16(acc, vaddl_u8(q6, q6)), vaddl_u8(q3, p1));
  *oq5 = vrshrn_n_u16(acc, 4);
}

// Returns 0 if mask == 0 (no pixels modified), 1 otherwise.
static AOM_FORCE_INLINE int lpf_4_dual_core_neon(
    uint8x8_t *p1, uint8x8_t *p0, uint8x8_t *q0, uint8x8_t *q1, uint8_t blimit0,
    uint8_t limit0, uint8_t thresh0, uint8_t blimit1, uint8_t limit1,
    uint8_t thresh1) {
  const uint8x8_t v_lim = dup_4x2_u8(limit0, limit1);
  const uint8x8_t v_blim = dup_4x2_u8(blimit0, blimit1);
  const uint8x8_t max_p1q1 = vmax_u8(vabd_u8(*p1, *p0), vabd_u8(*q1, *q0));
  const uint8x8_t inner = vcle_u8(max_p1q1, v_lim);
  const uint8x8_t outer = outer_mask_u8x8(*p1, *p0, *q0, *q1, v_blim);
  const uint8x8_t mask = vand_u8(inner, outer);
  if (!any_nonzero_u8x8(mask)) return 0;

  const uint8x8_t v_thresh = dup_4x2_u8(thresh0, thresh1);
  const uint8x8_t hev = vcgt_u8(max_p1q1, v_thresh);
  uint8x8_t op1, op0, oq0, oq1;
  filter4_u8x8(*p1, *p0, *q0, *q1, mask, hev, &op1, &op0, &oq0, &oq1);
  *p1 = op1;
  *p0 = op0;
  *q0 = oq0;
  *q1 = oq1;
  return 1;
}

// Returns 0 if mask == 0 (no pixels modified), 1 otherwise.
static AOM_FORCE_INLINE int lpf_4_quad_core_neon(uint8x16_t *p1, uint8x16_t *p0,
                                                 uint8x16_t *q0, uint8x16_t *q1,
                                                 uint8_t blimit, uint8_t limit,
                                                 uint8_t thresh) {
  const uint8x16_t v_lim = vdupq_n_u8(limit);
  const uint8x16_t v_blim = vdupq_n_u8(blimit);
  const uint8x16_t max_p1q1 = vmaxq_u8(vabdq_u8(*p1, *p0), vabdq_u8(*q1, *q0));
  const uint8x16_t inner = vcleq_u8(max_p1q1, v_lim);
  const uint8x16_t outer = outer_mask_u8x16(*p1, *p0, *q0, *q1, v_blim);
  const uint8x16_t mask = vandq_u8(inner, outer);
  if (!any_nonzero_u8x16(mask)) return 0;

  const uint8x16_t hev = vcgtq_u8(max_p1q1, vdupq_n_u8(thresh));
  uint8x16_t op1, op0, oq0, oq1;
  filter4_u8x16(*p1, *p0, *q0, *q1, mask, hev, &op1, &op0, &oq0, &oq1);
  *p1 = op1;
  *p0 = op0;
  *q0 = oq0;
  *q1 = oq1;
  return 1;
}

// Returns 0 if mask == 0 (no pixels modified), 1 otherwise.
static LPF_14_INLINE int lpf_6_dual_core_neon(uint8x8_t p2, uint8x8_t *p1,
                                              uint8x8_t *p0, uint8x8_t *q0,
                                              uint8x8_t *q1, uint8x8_t q2,
                                              uint8_t blimit0, uint8_t limit0,
                                              uint8_t thresh0, uint8_t blimit1,
                                              uint8_t limit1, uint8_t thresh1) {
  const uint8x8_t v_lim = dup_4x2_u8(limit0, limit1);
  const uint8x8_t v_blim = dup_4x2_u8(blimit0, blimit1);
  const uint8x8_t max_p1q1 = vmax_u8(vabd_u8(*p1, *p0), vabd_u8(*q1, *q0));
  const uint8x8_t max_p2q2 = vmax_u8(vabd_u8(p2, *p1), vabd_u8(q2, *q1));
  const uint8x8_t inner = vcle_u8(vmax_u8(max_p1q1, max_p2q2), v_lim);
  const uint8x8_t outer = outer_mask_u8x8(*p1, *p0, *q0, *q1, v_blim);
  const uint8x8_t mask = vand_u8(inner, outer);
  if (!any_nonzero_u8x8(mask)) return 0;

  const uint8x8_t flat_max =
      vmax_u8(max_p1q1, vmax_u8(vabd_u8(p2, *p0), vabd_u8(q2, *q0)));
  const uint8x8_t flat = vcle_u8(flat_max, vdup_n_u8(1));
  const uint8x8_t filter6_cond = vand_u8(flat, mask);

  if (all_ones_u8x8(filter6_cond)) {
    uint8x8_t op1, op0, oq0, oq1;
    filter6_u8x8(p2, *p1, *p0, *q0, *q1, q2, &op1, &op0, &oq0, &oq1);
    *p1 = op1;
    *p0 = op0;
    *q0 = oq0;
    *q1 = oq1;
  } else {
    const uint8x8_t hev = vcgt_u8(max_p1q1, dup_4x2_u8(thresh0, thresh1));
    uint8x8_t f4_p1, f4_p0, f4_q0, f4_q1;
    filter4_u8x8(*p1, *p0, *q0, *q1, mask, hev, &f4_p1, &f4_p0, &f4_q0, &f4_q1);
    if (!any_nonzero_u8x8(filter6_cond)) {
      *p1 = f4_p1;
      *p0 = f4_p0;
      *q0 = f4_q0;
      *q1 = f4_q1;
    } else {
      uint8x8_t f6_p1, f6_p0, f6_q0, f6_q1;
      filter6_u8x8(p2, *p1, *p0, *q0, *q1, q2, &f6_p1, &f6_p0, &f6_q0, &f6_q1);
      *p1 = vbsl_u8(filter6_cond, f6_p1, f4_p1);
      *p0 = vbsl_u8(filter6_cond, f6_p0, f4_p0);
      *q0 = vbsl_u8(filter6_cond, f6_q0, f4_q0);
      *q1 = vbsl_u8(filter6_cond, f6_q1, f4_q1);
    }
  }
  return 1;
}

// Returns 0 if mask == 0 (no pixels modified), 1 otherwise.
static LPF_14_INLINE int lpf_6_quad_core_neon(uint8x16_t p2, uint8x16_t *p1,
                                              uint8x16_t *p0, uint8x16_t *q0,
                                              uint8x16_t *q1, uint8x16_t q2,
                                              uint8_t blimit, uint8_t limit,
                                              uint8_t thresh) {
  const uint8x16_t v_lim = vdupq_n_u8(limit);
  const uint8x16_t v_blim = vdupq_n_u8(blimit);
  const uint8x16_t max_p1q1 = vmaxq_u8(vabdq_u8(*p1, *p0), vabdq_u8(*q1, *q0));
  const uint8x16_t max_p2q2 = vmaxq_u8(vabdq_u8(p2, *p1), vabdq_u8(q2, *q1));
  const uint8x16_t inner = vcleq_u8(vmaxq_u8(max_p1q1, max_p2q2), v_lim);
  const uint8x16_t outer = outer_mask_u8x16(*p1, *p0, *q0, *q1, v_blim);
  const uint8x16_t mask = vandq_u8(inner, outer);
  if (!any_nonzero_u8x16(mask)) return 0;

  const uint8x16_t flat_max =
      vmaxq_u8(max_p1q1, vmaxq_u8(vabdq_u8(p2, *p0), vabdq_u8(q2, *q0)));
  const uint8x16_t flat = vcleq_u8(flat_max, vdupq_n_u8(1));
  const uint8x16_t filter6_cond = vandq_u8(flat, mask);

  if (all_ones_u8x16(filter6_cond)) {
    uint8x8_t lo_p1, lo_p0, lo_q0, lo_q1;
    uint8x8_t hi_p1, hi_p0, hi_q0, hi_q1;
    filter6_u8x8(vget_low_u8(p2), vget_low_u8(*p1), vget_low_u8(*p0),
                 vget_low_u8(*q0), vget_low_u8(*q1), vget_low_u8(q2), &lo_p1,
                 &lo_p0, &lo_q0, &lo_q1);
    filter6_u8x8(vget_high_u8(p2), vget_high_u8(*p1), vget_high_u8(*p0),
                 vget_high_u8(*q0), vget_high_u8(*q1), vget_high_u8(q2), &hi_p1,
                 &hi_p0, &hi_q0, &hi_q1);
    *p1 = vcombine_u8(lo_p1, hi_p1);
    *p0 = vcombine_u8(lo_p0, hi_p0);
    *q0 = vcombine_u8(lo_q0, hi_q0);
    *q1 = vcombine_u8(lo_q1, hi_q1);
  } else {
    const uint8x16_t hev = vcgtq_u8(max_p1q1, vdupq_n_u8(thresh));
    uint8x16_t f4_p1, f4_p0, f4_q0, f4_q1;
    filter4_u8x16(*p1, *p0, *q0, *q1, mask, hev, &f4_p1, &f4_p0, &f4_q0,
                  &f4_q1);
    if (!any_nonzero_u8x16(filter6_cond)) {
      *p1 = f4_p1;
      *p0 = f4_p0;
      *q0 = f4_q0;
      *q1 = f4_q1;
    } else {
      uint8x8_t lo_p1, lo_p0, lo_q0, lo_q1;
      uint8x8_t hi_p1, hi_p0, hi_q0, hi_q1;
      filter6_u8x8(vget_low_u8(p2), vget_low_u8(*p1), vget_low_u8(*p0),
                   vget_low_u8(*q0), vget_low_u8(*q1), vget_low_u8(q2), &lo_p1,
                   &lo_p0, &lo_q0, &lo_q1);
      filter6_u8x8(vget_high_u8(p2), vget_high_u8(*p1), vget_high_u8(*p0),
                   vget_high_u8(*q0), vget_high_u8(*q1), vget_high_u8(q2),
                   &hi_p1, &hi_p0, &hi_q0, &hi_q1);
      *p1 = vbslq_u8(filter6_cond, vcombine_u8(lo_p1, hi_p1), f4_p1);
      *p0 = vbslq_u8(filter6_cond, vcombine_u8(lo_p0, hi_p0), f4_p0);
      *q0 = vbslq_u8(filter6_cond, vcombine_u8(lo_q0, hi_q0), f4_q0);
      *q1 = vbslq_u8(filter6_cond, vcombine_u8(lo_q1, hi_q1), f4_q1);
    }
  }
  return 1;
}

// Returns 0 if no filtering, 1 if only filter4 applied, 2 if filter8 applied.
static LPF_14_INLINE int lpf_8_dual_core_neon(
    uint8x8_t p3, uint8x8_t *p2, uint8x8_t *p1, uint8x8_t *p0, uint8x8_t *q0,
    uint8x8_t *q1, uint8x8_t *q2, uint8x8_t q3, uint8_t blimit0, uint8_t limit0,
    uint8_t thresh0, uint8_t blimit1, uint8_t limit1, uint8_t thresh1) {
  const uint8x8_t v_lim = dup_4x2_u8(limit0, limit1);
  const uint8x8_t v_blim = dup_4x2_u8(blimit0, blimit1);
  const uint8x8_t max_p1q1 = vmax_u8(vabd_u8(*p1, *p0), vabd_u8(*q1, *q0));
  uint8x8_t inner_max =
      vmax_u8(max_p1q1, vmax_u8(vabd_u8(*p2, *p1), vabd_u8(*q2, *q1)));
  inner_max = vmax_u8(inner_max, vmax_u8(vabd_u8(p3, *p2), vabd_u8(q3, *q2)));
  const uint8x8_t inner = vcle_u8(inner_max, v_lim);
  const uint8x8_t outer = outer_mask_u8x8(*p1, *p0, *q0, *q1, v_blim);
  const uint8x8_t mask = vand_u8(inner, outer);
  if (!any_nonzero_u8x8(mask)) return 0;

  uint8x8_t flat_max =
      vmax_u8(max_p1q1, vmax_u8(vabd_u8(*p2, *p0), vabd_u8(*q2, *q0)));
  flat_max = vmax_u8(flat_max, vmax_u8(vabd_u8(p3, *p0), vabd_u8(q3, *q0)));
  const uint8x8_t flat = vcle_u8(flat_max, vdup_n_u8(1));
  const uint8x8_t filter8_cond = vand_u8(flat, mask);

  if (all_ones_u8x8(filter8_cond)) {
    uint8x8_t op2, op1, op0, oq0, oq1, oq2;
    filter8_u8x8(p3, *p2, *p1, *p0, *q0, *q1, *q2, q3, &op2, &op1, &op0, &oq0,
                 &oq1, &oq2);
    *p2 = op2;
    *p1 = op1;
    *p0 = op0;
    *q0 = oq0;
    *q1 = oq1;
    *q2 = oq2;
    return 2;
  }

  const uint8x8_t hev = vcgt_u8(max_p1q1, dup_4x2_u8(thresh0, thresh1));
  uint8x8_t f4_p1, f4_p0, f4_q0, f4_q1;
  filter4_u8x8(*p1, *p0, *q0, *q1, mask, hev, &f4_p1, &f4_p0, &f4_q0, &f4_q1);
  if (!any_nonzero_u8x8(filter8_cond)) {
    *p1 = f4_p1;
    *p0 = f4_p0;
    *q0 = f4_q0;
    *q1 = f4_q1;
    return 1;
  }

  uint8x8_t f8_p2, f8_p1, f8_p0, f8_q0, f8_q1, f8_q2;
  filter8_u8x8(p3, *p2, *p1, *p0, *q0, *q1, *q2, q3, &f8_p2, &f8_p1, &f8_p0,
               &f8_q0, &f8_q1, &f8_q2);
  *p2 = vbsl_u8(filter8_cond, f8_p2, *p2);
  *p1 = vbsl_u8(filter8_cond, f8_p1, f4_p1);
  *p0 = vbsl_u8(filter8_cond, f8_p0, f4_p0);
  *q0 = vbsl_u8(filter8_cond, f8_q0, f4_q0);
  *q1 = vbsl_u8(filter8_cond, f8_q1, f4_q1);
  *q2 = vbsl_u8(filter8_cond, f8_q2, *q2);
  return 2;
}

// Returns 0 if no filtering, 1 if only filter4 applied, 2 if filter8 applied.
static LPF_14_INLINE int lpf_8_quad_core_neon(uint8x16_t p3, uint8x16_t *p2,
                                              uint8x16_t *p1, uint8x16_t *p0,
                                              uint8x16_t *q0, uint8x16_t *q1,
                                              uint8x16_t *q2, uint8x16_t q3,
                                              uint8_t blimit, uint8_t limit,
                                              uint8_t thresh) {
  const uint8x16_t v_lim = vdupq_n_u8(limit);
  const uint8x16_t v_blim = vdupq_n_u8(blimit);
  const uint8x16_t max_p1q1 = vmaxq_u8(vabdq_u8(*p1, *p0), vabdq_u8(*q1, *q0));
  uint8x16_t inner_max =
      vmaxq_u8(max_p1q1, vmaxq_u8(vabdq_u8(*p2, *p1), vabdq_u8(*q2, *q1)));
  inner_max =
      vmaxq_u8(inner_max, vmaxq_u8(vabdq_u8(p3, *p2), vabdq_u8(q3, *q2)));
  const uint8x16_t inner = vcleq_u8(inner_max, v_lim);
  const uint8x16_t outer = outer_mask_u8x16(*p1, *p0, *q0, *q1, v_blim);
  const uint8x16_t mask = vandq_u8(inner, outer);
  if (!any_nonzero_u8x16(mask)) return 0;

  uint8x16_t flat_max =
      vmaxq_u8(max_p1q1, vmaxq_u8(vabdq_u8(*p2, *p0), vabdq_u8(*q2, *q0)));
  flat_max = vmaxq_u8(flat_max, vmaxq_u8(vabdq_u8(p3, *p0), vabdq_u8(q3, *q0)));
  const uint8x16_t flat = vcleq_u8(flat_max, vdupq_n_u8(1));
  const uint8x16_t filter8_cond = vandq_u8(flat, mask);

  if (all_ones_u8x16(filter8_cond)) {
    uint8x8_t lo_p2, lo_p1, lo_p0, lo_q0, lo_q1, lo_q2;
    uint8x8_t hi_p2, hi_p1, hi_p0, hi_q0, hi_q1, hi_q2;
    filter8_u8x8(vget_low_u8(p3), vget_low_u8(*p2), vget_low_u8(*p1),
                 vget_low_u8(*p0), vget_low_u8(*q0), vget_low_u8(*q1),
                 vget_low_u8(*q2), vget_low_u8(q3), &lo_p2, &lo_p1, &lo_p0,
                 &lo_q0, &lo_q1, &lo_q2);
    filter8_u8x8(vget_high_u8(p3), vget_high_u8(*p2), vget_high_u8(*p1),
                 vget_high_u8(*p0), vget_high_u8(*q0), vget_high_u8(*q1),
                 vget_high_u8(*q2), vget_high_u8(q3), &hi_p2, &hi_p1, &hi_p0,
                 &hi_q0, &hi_q1, &hi_q2);
    *p2 = vcombine_u8(lo_p2, hi_p2);
    *p1 = vcombine_u8(lo_p1, hi_p1);
    *p0 = vcombine_u8(lo_p0, hi_p0);
    *q0 = vcombine_u8(lo_q0, hi_q0);
    *q1 = vcombine_u8(lo_q1, hi_q1);
    *q2 = vcombine_u8(lo_q2, hi_q2);
    return 2;
  }

  const uint8x16_t hev = vcgtq_u8(max_p1q1, vdupq_n_u8(thresh));
  uint8x16_t f4_p1, f4_p0, f4_q0, f4_q1;
  filter4_u8x16(*p1, *p0, *q0, *q1, mask, hev, &f4_p1, &f4_p0, &f4_q0, &f4_q1);
  if (!any_nonzero_u8x16(filter8_cond)) {
    *p1 = f4_p1;
    *p0 = f4_p0;
    *q0 = f4_q0;
    *q1 = f4_q1;
    return 1;
  }

  uint8x8_t lo_p2, lo_p1, lo_p0, lo_q0, lo_q1, lo_q2;
  uint8x8_t hi_p2, hi_p1, hi_p0, hi_q0, hi_q1, hi_q2;
  filter8_u8x8(vget_low_u8(p3), vget_low_u8(*p2), vget_low_u8(*p1),
               vget_low_u8(*p0), vget_low_u8(*q0), vget_low_u8(*q1),
               vget_low_u8(*q2), vget_low_u8(q3), &lo_p2, &lo_p1, &lo_p0,
               &lo_q0, &lo_q1, &lo_q2);
  filter8_u8x8(vget_high_u8(p3), vget_high_u8(*p2), vget_high_u8(*p1),
               vget_high_u8(*p0), vget_high_u8(*q0), vget_high_u8(*q1),
               vget_high_u8(*q2), vget_high_u8(q3), &hi_p2, &hi_p1, &hi_p0,
               &hi_q0, &hi_q1, &hi_q2);
  *p2 = vbslq_u8(filter8_cond, vcombine_u8(lo_p2, hi_p2), *p2);
  *p1 = vbslq_u8(filter8_cond, vcombine_u8(lo_p1, hi_p1), f4_p1);
  *p0 = vbslq_u8(filter8_cond, vcombine_u8(lo_p0, hi_p0), f4_p0);
  *q0 = vbslq_u8(filter8_cond, vcombine_u8(lo_q0, hi_q0), f4_q0);
  *q1 = vbslq_u8(filter8_cond, vcombine_u8(lo_q1, hi_q1), f4_q1);
  *q2 = vbslq_u8(filter8_cond, vcombine_u8(lo_q2, hi_q2), *q2);
  return 2;
}

static LPF_14_INLINE void lpf_14_dual_apply_masks(
    uint8x8_t p6, uint8x8_t *p5, uint8x8_t *p4, uint8x8_t *p3, uint8x8_t *p2,
    uint8x8_t *p1, uint8x8_t *p0, uint8x8_t *q0, uint8x8_t *q1, uint8x8_t *q2,
    uint8x8_t *q3, uint8x8_t *q4, uint8x8_t *q5, uint8x8_t q6, uint8x8_t mask,
    uint8x8_t hev, uint8x8_t filter8_cond, uint8x8_t filter14_cond) {
  uint8x8_t f4_p1, f4_p0, f4_q0, f4_q1;
  filter4_u8x8(*p1, *p0, *q0, *q1, mask, hev, &f4_p1, &f4_p0, &f4_q0, &f4_q1);
  if (!any_nonzero_u8x8(filter8_cond)) {
    *p1 = f4_p1;
    *p0 = f4_p0;
    *q0 = f4_q0;
    *q1 = f4_q1;
    return;
  }

  uint8x8_t f8_p2, f8_p1, f8_p0, f8_q0, f8_q1, f8_q2;
  filter8_u8x8(*p3, *p2, *p1, *p0, *q0, *q1, *q2, *q3, &f8_p2, &f8_p1, &f8_p0,
               &f8_q0, &f8_q1, &f8_q2);
  uint8x8_t res_p2 = vbsl_u8(filter8_cond, f8_p2, *p2);
  uint8x8_t res_p1 = vbsl_u8(filter8_cond, f8_p1, f4_p1);
  uint8x8_t res_p0 = vbsl_u8(filter8_cond, f8_p0, f4_p0);
  uint8x8_t res_q0 = vbsl_u8(filter8_cond, f8_q0, f4_q0);
  uint8x8_t res_q1 = vbsl_u8(filter8_cond, f8_q1, f4_q1);
  uint8x8_t res_q2 = vbsl_u8(filter8_cond, f8_q2, *q2);

  if (!any_nonzero_u8x8(filter14_cond)) {
    *p2 = res_p2;
    *p1 = res_p1;
    *p0 = res_p0;
    *q0 = res_q0;
    *q1 = res_q1;
    *q2 = res_q2;
    return;
  }

  uint8x8_t f14_p5, f14_p4, f14_p3, f14_p2, f14_p1, f14_p0;
  uint8x8_t f14_q0, f14_q1, f14_q2, f14_q3, f14_q4, f14_q5;
  filter14_u8x8(p6, *p5, *p4, *p3, *p2, *p1, *p0, *q0, *q1, *q2, *q3, *q4, *q5,
                q6, &f14_p5, &f14_p4, &f14_p3, &f14_p2, &f14_p1, &f14_p0,
                &f14_q0, &f14_q1, &f14_q2, &f14_q3, &f14_q4, &f14_q5);
  *p5 = vbsl_u8(filter14_cond, f14_p5, *p5);
  *p4 = vbsl_u8(filter14_cond, f14_p4, *p4);
  *p3 = vbsl_u8(filter14_cond, f14_p3, *p3);
  *p2 = vbsl_u8(filter14_cond, f14_p2, res_p2);
  *p1 = vbsl_u8(filter14_cond, f14_p1, res_p1);
  *p0 = vbsl_u8(filter14_cond, f14_p0, res_p0);
  *q0 = vbsl_u8(filter14_cond, f14_q0, res_q0);
  *q1 = vbsl_u8(filter14_cond, f14_q1, res_q1);
  *q2 = vbsl_u8(filter14_cond, f14_q2, res_q2);
  *q3 = vbsl_u8(filter14_cond, f14_q3, *q3);
  *q4 = vbsl_u8(filter14_cond, f14_q4, *q4);
  *q5 = vbsl_u8(filter14_cond, f14_q5, *q5);
}

// Returns 0=none, 1=filter4 only, 2=up to filter8, 3=up to filter14.
static LPF_14_INLINE int lpf_14_dual_core_neon(
    uint8x8_t p6, uint8x8_t *p5, uint8x8_t *p4, uint8x8_t *p3, uint8x8_t *p2,
    uint8x8_t *p1, uint8x8_t *p0, uint8x8_t *q0, uint8x8_t *q1, uint8x8_t *q2,
    uint8x8_t *q3, uint8x8_t *q4, uint8x8_t *q5, uint8x8_t q6, uint8_t blimit0,
    uint8_t limit0, uint8_t thresh0, uint8_t blimit1, uint8_t limit1,
    uint8_t thresh1) {
  const uint8x8_t v_lim = dup_4x2_u8(limit0, limit1);
  const uint8x8_t v_blim = dup_4x2_u8(blimit0, blimit1);
  const uint8x8_t max_p1q1 = vmax_u8(vabd_u8(*p1, *p0), vabd_u8(*q1, *q0));
  uint8x8_t inner_max =
      vmax_u8(max_p1q1, vmax_u8(vabd_u8(*p2, *p1), vabd_u8(*q2, *q1)));
  inner_max = vmax_u8(inner_max, vmax_u8(vabd_u8(*p3, *p2), vabd_u8(*q3, *q2)));
  const uint8x8_t inner = vcle_u8(inner_max, v_lim);
  const uint8x8_t outer = outer_mask_u8x8(*p1, *p0, *q0, *q1, v_blim);
  const uint8x8_t mask = vand_u8(inner, outer);
  if (!any_nonzero_u8x8(mask)) return 0;

  const uint8x8_t one = vdup_n_u8(1);
  uint8x8_t flat_max =
      vmax_u8(max_p1q1, vmax_u8(vabd_u8(*p2, *p0), vabd_u8(*q2, *q0)));
  flat_max = vmax_u8(flat_max, vmax_u8(vabd_u8(*p3, *p0), vabd_u8(*q3, *q0)));
  const uint8x8_t filter8_cond = vand_u8(vcle_u8(flat_max, one), mask);

  uint8x8_t flat2_max = vmax_u8(vabd_u8(*p4, *p0), vabd_u8(*q4, *q0));
  flat2_max = vmax_u8(flat2_max, vmax_u8(vabd_u8(*p5, *p0), vabd_u8(*q5, *q0)));
  flat2_max = vmax_u8(flat2_max, vmax_u8(vabd_u8(p6, *p0), vabd_u8(q6, *q0)));
  const uint8x8_t filter14_cond =
      vand_u8(filter8_cond, vcle_u8(flat2_max, one));

  if (all_ones_u8x8(filter14_cond)) {
    uint8x8_t op5, op4, op3, op2, op1, op0, oq0, oq1, oq2, oq3, oq4, oq5;
    filter14_u8x8(p6, *p5, *p4, *p3, *p2, *p1, *p0, *q0, *q1, *q2, *q3, *q4,
                  *q5, q6, &op5, &op4, &op3, &op2, &op1, &op0, &oq0, &oq1, &oq2,
                  &oq3, &oq4, &oq5);
    *p5 = op5;
    *p4 = op4;
    *p3 = op3;
    *p2 = op2;
    *p1 = op1;
    *p0 = op0;
    *q0 = oq0;
    *q1 = oq1;
    *q2 = oq2;
    *q3 = oq3;
    *q4 = oq4;
    *q5 = oq5;
    return 3;
  }

  if (!any_nonzero_u8x8(filter14_cond) && all_ones_u8x8(filter8_cond)) {
    uint8x8_t op2, op1, op0, oq0, oq1, oq2;
    filter8_u8x8(*p3, *p2, *p1, *p0, *q0, *q1, *q2, *q3, &op2, &op1, &op0, &oq0,
                 &oq1, &oq2);
    *p2 = op2;
    *p1 = op1;
    *p0 = op0;
    *q0 = oq0;
    *q1 = oq1;
    *q2 = oq2;
    return 2;
  }

  const uint8x8_t hev = vcgt_u8(max_p1q1, dup_4x2_u8(thresh0, thresh1));
  lpf_14_dual_apply_masks(p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5,
                          q6, mask, hev, filter8_cond, filter14_cond);
  if (!any_nonzero_u8x8(filter8_cond)) return 1;
  if (!any_nonzero_u8x8(filter14_cond)) return 2;
  return 3;
}
#undef LPF_14_INLINE

void aom_lpf_vertical_14_neon(uint8_t *src, int stride, const uint8_t *blimit,
                              const uint8_t *limit, const uint8_t *thresh) {
  uint8x16_t row0, row1, row2, row3;
  uint8x8_t pxp3, p6p2, p5p1, p4p0;
  uint8x8_t q0q4, q1q5, q2q6, q3qy;
  uint32x2x2_t p6q6_p2q2, p5q5_p1q1, p4q4_p0q0, pxqx_p3q3;
  uint32x2_t pq_rev;
  uint8x8_t p0q0, p1q1, p2q2, p3q3, p4q4, p5q5;

  // row0: x p6 p5 p4 p3 p2 p1 p0 | q0 q1 q2 q3 q4 q5 q6 y
  // row1: x p6 p5 p4 p3 p2 p1 p0 | q0 q1 q2 q3 q4 q5 q6 y
  // row2: x p6 p5 p4 p3 p2 p1 p0 | q0 q1 q2 q3 q4 q5 q6 y
  // row3: x p6 p5 p4 p3 p2 p1 p0 | q0 q1 q2 q3 q4 q5 q6 y
  load_u8_16x4(src - 8, stride, &row0, &row1, &row2, &row3);

  pxp3 = vget_low_u8(row0);
  p6p2 = vget_low_u8(row1);
  p5p1 = vget_low_u8(row2);
  p4p0 = vget_low_u8(row3);
  transpose_elems_inplace_u8_8x4(&pxp3, &p6p2, &p5p1, &p4p0);

  q0q4 = vget_high_u8(row0);
  q1q5 = vget_high_u8(row1);
  q2q6 = vget_high_u8(row2);
  q3qy = vget_high_u8(row3);
  transpose_elems_inplace_u8_8x4(&q0q4, &q1q5, &q2q6, &q3qy);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(q3qy));
  pxqx_p3q3 = vtrn_u32(vreinterpret_u32_u8(pxp3), pq_rev);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(q1q5));
  p5q5_p1q1 = vtrn_u32(vreinterpret_u32_u8(p5p1), pq_rev);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(q0q4));
  p4q4_p0q0 = vtrn_u32(vreinterpret_u32_u8(p4p0), pq_rev);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(q2q6));
  p6q6_p2q2 = vtrn_u32(vreinterpret_u32_u8(p6p2), pq_rev);

  p0q0 = vreinterpret_u8_u32(p4q4_p0q0.val[1]);
  p1q1 = vreinterpret_u8_u32(p5q5_p1q1.val[1]);
  p2q2 = vreinterpret_u8_u32(p6q6_p2q2.val[1]);
  p3q3 = vreinterpret_u8_u32(pxqx_p3q3.val[1]);

  const uint8x8_t mask_8x8 = lpf_mask(p3q3, p2q2, p1q1, p0q0, *blimit, *limit);
  if (vget_lane_u64(vreinterpret_u64_u8(mask_8x8), 0) == 0) {
    return;
  }

  p4q4 = vreinterpret_u8_u32(p4q4_p0q0.val[0]);
  p5q5 = vreinterpret_u8_u32(p5q5_p1q1.val[0]);
  const uint8x8_t p6q6 = vreinterpret_u8_u32(p6q6_p2q2.val[0]);

  lpf_14_neon(p6q6, &p5q5, &p4q4, &p3q3, &p2q2, &p1q1, &p0q0, mask_8x8,
              *thresh);

  pxqx_p3q3 = vtrn_u32(pxqx_p3q3.val[0], vreinterpret_u32_u8(p3q3));
  p5q5_p1q1 = vtrn_u32(vreinterpret_u32_u8(p5q5), vreinterpret_u32_u8(p1q1));
  p4q4_p0q0 = vtrn_u32(vreinterpret_u32_u8(p4q4), vreinterpret_u32_u8(p0q0));
  p6q6_p2q2 = vtrn_u32(vreinterpret_u32_u8(p6q6), vreinterpret_u32_u8(p2q2));

  pxqx_p3q3.val[1] = vrev64_u32(pxqx_p3q3.val[1]);
  p5q5_p1q1.val[1] = vrev64_u32(p5q5_p1q1.val[1]);
  p4q4_p0q0.val[1] = vrev64_u32(p4q4_p0q0.val[1]);
  p6q6_p2q2.val[1] = vrev64_u32(p6q6_p2q2.val[1]);

  q0q4 = vreinterpret_u8_u32(p4q4_p0q0.val[1]);
  q1q5 = vreinterpret_u8_u32(p5q5_p1q1.val[1]);
  q2q6 = vreinterpret_u8_u32(p6q6_p2q2.val[1]);
  q3qy = vreinterpret_u8_u32(pxqx_p3q3.val[1]);
  transpose_elems_inplace_u8_8x4(&q0q4, &q1q5, &q2q6, &q3qy);

  pxp3 = vreinterpret_u8_u32(pxqx_p3q3.val[0]);
  p6p2 = vreinterpret_u8_u32(p6q6_p2q2.val[0]);
  p5p1 = vreinterpret_u8_u32(p5q5_p1q1.val[0]);
  p4p0 = vreinterpret_u8_u32(p4q4_p0q0.val[0]);
  transpose_elems_inplace_u8_8x4(&pxp3, &p6p2, &p5p1, &p4p0);

  row0 = vcombine_u8(pxp3, q0q4);
  row1 = vcombine_u8(p6p2, q1q5);
  row2 = vcombine_u8(p5p1, q2q6);
  row3 = vcombine_u8(p4p0, q3qy);

  store_u8_16x4(src - 8, stride, row0, row1, row2, row3);
}

void aom_lpf_vertical_14_dual_neon(
    uint8_t *s, int pitch, const uint8_t *blimit0, const uint8_t *limit0,
    const uint8_t *thresh0, const uint8_t *blimit1, const uint8_t *limit1,
    const uint8_t *thresh1) {
  uint8x16_t row0, row1, row2, row3, row4, row5, row6, row7;
  load_u8_16x8(s - 8, pitch, &row0, &row1, &row2, &row3, &row4, &row5, &row6,
               &row7);

  uint8x8_t x = vget_low_u8(row0);
  uint8x8_t p6 = vget_low_u8(row1);
  uint8x8_t p5 = vget_low_u8(row2);
  uint8x8_t p4 = vget_low_u8(row3);
  uint8x8_t p3 = vget_low_u8(row4);
  uint8x8_t p2 = vget_low_u8(row5);
  uint8x8_t p1 = vget_low_u8(row6);
  uint8x8_t p0 = vget_low_u8(row7);
  transpose_elems_inplace_u8_8x8(&x, &p6, &p5, &p4, &p3, &p2, &p1, &p0);

  uint8x8_t q0 = vget_high_u8(row0);
  uint8x8_t q1 = vget_high_u8(row1);
  uint8x8_t q2 = vget_high_u8(row2);
  uint8x8_t q3 = vget_high_u8(row3);
  uint8x8_t q4 = vget_high_u8(row4);
  uint8x8_t q5 = vget_high_u8(row5);
  uint8x8_t q6 = vget_high_u8(row6);
  uint8x8_t y = vget_high_u8(row7);
  transpose_elems_inplace_u8_8x8(&q0, &q1, &q2, &q3, &q4, &q5, &q6, &y);

  if (!lpf_14_dual_core_neon(p6, &p5, &p4, &p3, &p2, &p1, &p0, &q0, &q1, &q2,
                             &q3, &q4, &q5, q6, *blimit0, *limit0, *thresh0,
                             *blimit1, *limit1, *thresh1)) {
    return;
  }

  transpose_elems_inplace_u8_8x8(&x, &p6, &p5, &p4, &p3, &p2, &p1, &p0);
  transpose_elems_inplace_u8_8x8(&q0, &q1, &q2, &q3, &q4, &q5, &q6, &y);

  row0 = vcombine_u8(x, q0);
  row1 = vcombine_u8(p6, q1);
  row2 = vcombine_u8(p5, q2);
  row3 = vcombine_u8(p4, q3);
  row4 = vcombine_u8(p3, q4);
  row5 = vcombine_u8(p2, q5);
  row6 = vcombine_u8(p1, q6);
  row7 = vcombine_u8(p0, y);

  store_u8_16x4(s - 8, pitch, row0, row1, row2, row3);
  store_u8_16x4(s - 8 + 4 * pitch, pitch, row4, row5, row6, row7);
}

void aom_lpf_vertical_14_quad_neon(uint8_t *s, int pitch, const uint8_t *blimit,
                                   const uint8_t *limit,
                                   const uint8_t *thresh) {
  aom_lpf_vertical_14_dual_neon(s, pitch, blimit, limit, thresh, blimit, limit,
                                thresh);
  aom_lpf_vertical_14_dual_neon(s + 2 * MI_SIZE * pitch, pitch, blimit, limit,
                                thresh, blimit, limit, thresh);
}

void aom_lpf_vertical_8_neon(uint8_t *src, int stride, const uint8_t *blimit,
                             const uint8_t *limit, const uint8_t *thresh) {
  uint32x2x2_t p2q2_p1q1, p3q3_p0q0;
  uint32x2_t pq_rev;
  uint8x8_t p3q0, p2q1, p1q2, p0q3;
  uint8x8_t p0q0, p1q1, p2q2, p3q3;

  // row0: p3 p2 p1 p0 | q0 q1 q2 q3
  // row1: p3 p2 p1 p0 | q0 q1 q2 q3
  // row2: p3 p2 p1 p0 | q0 q1 q2 q3
  // row3: p3 p2 p1 p0 | q0 q1 q2 q3
  load_u8_8x4(src - 4, stride, &p3q0, &p2q1, &p1q2, &p0q3);

  transpose_elems_inplace_u8_8x4(&p3q0, &p2q1, &p1q2, &p0q3);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(p0q3));
  p3q3_p0q0 = vtrn_u32(vreinterpret_u32_u8(p3q0), pq_rev);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(p1q2));
  p2q2_p1q1 = vtrn_u32(vreinterpret_u32_u8(p2q1), pq_rev);

  p0q0 = vreinterpret_u8_u32(vrev64_u32(p3q3_p0q0.val[1]));
  p1q1 = vreinterpret_u8_u32(vrev64_u32(p2q2_p1q1.val[1]));
  p2q2 = vreinterpret_u8_u32(p2q2_p1q1.val[0]);
  p3q3 = vreinterpret_u8_u32(p3q3_p0q0.val[0]);

  lpf_8_neon(&p3q3, &p2q2, &p1q1, &p0q0, *blimit, *limit, *thresh);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(p0q0));
  p3q3_p0q0 = vtrn_u32(vreinterpret_u32_u8(p3q3), pq_rev);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(p1q1));
  p2q2_p1q1 = vtrn_u32(vreinterpret_u32_u8(p2q2), pq_rev);

  p0q3 = vreinterpret_u8_u32(vrev64_u32(p3q3_p0q0.val[1]));
  p1q2 = vreinterpret_u8_u32(vrev64_u32(p2q2_p1q1.val[1]));
  p2q1 = vreinterpret_u8_u32(p2q2_p1q1.val[0]);
  p3q0 = vreinterpret_u8_u32(p3q3_p0q0.val[0]);
  transpose_elems_inplace_u8_8x4(&p3q0, &p2q1, &p1q2, &p0q3);

  store_u8_8x4(src - 4, stride, p3q0, p2q1, p1q2, p0q3);
}

void aom_lpf_vertical_8_dual_neon(uint8_t *s, int pitch, const uint8_t *blimit0,
                                  const uint8_t *limit0, const uint8_t *thresh0,
                                  const uint8_t *blimit1, const uint8_t *limit1,
                                  const uint8_t *thresh1) {
  uint8x8_t p3, p2, p1, p0, q0, q1, q2, q3;
  load_u8_8x8(s - 4, pitch, &p3, &p2, &p1, &p0, &q0, &q1, &q2, &q3);
  transpose_elems_inplace_u8_8x8(&p3, &p2, &p1, &p0, &q0, &q1, &q2, &q3);

  if (!lpf_8_dual_core_neon(p3, &p2, &p1, &p0, &q0, &q1, &q2, q3, *blimit0,
                            *limit0, *thresh0, *blimit1, *limit1, *thresh1)) {
    return;
  }

  transpose_elems_inplace_u8_8x8(&p3, &p2, &p1, &p0, &q0, &q1, &q2, &q3);
  store_u8_8x8(s - 4, pitch, p3, p2, p1, p0, q0, q1, q2, q3);
}

void aom_lpf_vertical_8_quad_neon(uint8_t *s, int pitch, const uint8_t *blimit,
                                  const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t rows[16];
  load_u8_8x8(s - 4, pitch, &rows[0], &rows[1], &rows[2], &rows[3], &rows[4],
              &rows[5], &rows[6], &rows[7]);
  load_u8_8x8(s - 4 + 8 * pitch, pitch, &rows[8], &rows[9], &rows[10],
              &rows[11], &rows[12], &rows[13], &rows[14], &rows[15]);
  uint8x16_t cols[8];
  transpose_arrays_u8_8x16(rows, cols);

  if (!lpf_8_quad_core_neon(cols[0], &cols[1], &cols[2], &cols[3], &cols[4],
                            &cols[5], &cols[6], cols[7], *blimit, *limit,
                            *thresh)) {
    return;
  }

  transpose_arrays_u8_16x8(cols, rows);
  store_u8_8x8(s - 4, pitch, rows[0], rows[1], rows[2], rows[3], rows[4],
               rows[5], rows[6], rows[7]);
  store_u8_8x8(s - 4 + 8 * pitch, pitch, rows[8], rows[9], rows[10], rows[11],
               rows[12], rows[13], rows[14], rows[15]);
}

void aom_lpf_vertical_6_neon(uint8_t *src, int stride, const uint8_t *blimit,
                             const uint8_t *limit, const uint8_t *thresh) {
  uint32x2x2_t p2q2_p1q1, pxqy_p0q0;
  uint32x2_t pq_rev;
  uint8x8_t pxq0, p2q1, p1q2, p0qy;
  uint8x8_t p0q0, p1q1, p2q2, pxqy;

  // row0: px p2 p1 p0 | q0 q1 q2 qy
  // row1: px p2 p1 p0 | q0 q1 q2 qy
  // row2: px p2 p1 p0 | q0 q1 q2 qy
  // row3: px p2 p1 p0 | q0 q1 q2 qy
  load_u8_8x4(src - 4, stride, &pxq0, &p2q1, &p1q2, &p0qy);

  transpose_elems_inplace_u8_8x4(&pxq0, &p2q1, &p1q2, &p0qy);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(p0qy));
  pxqy_p0q0 = vtrn_u32(vreinterpret_u32_u8(pxq0), pq_rev);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(p1q2));
  p2q2_p1q1 = vtrn_u32(vreinterpret_u32_u8(p2q1), pq_rev);

  p0q0 = vreinterpret_u8_u32(vrev64_u32(pxqy_p0q0.val[1]));
  p1q1 = vreinterpret_u8_u32(vrev64_u32(p2q2_p1q1.val[1]));
  p2q2 = vreinterpret_u8_u32(p2q2_p1q1.val[0]);
  pxqy = vreinterpret_u8_u32(pxqy_p0q0.val[0]);

  lpf_6_neon(&p2q2, &p1q1, &p0q0, *blimit, *limit, *thresh);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(p0q0));
  pxqy_p0q0 = vtrn_u32(vreinterpret_u32_u8(pxqy), pq_rev);

  pq_rev = vrev64_u32(vreinterpret_u32_u8(p1q1));
  p2q2_p1q1 = vtrn_u32(vreinterpret_u32_u8(p2q2), pq_rev);

  p0qy = vreinterpret_u8_u32(vrev64_u32(pxqy_p0q0.val[1]));
  p1q2 = vreinterpret_u8_u32(vrev64_u32(p2q2_p1q1.val[1]));
  p2q1 = vreinterpret_u8_u32(p2q2_p1q1.val[0]);
  pxq0 = vreinterpret_u8_u32(pxqy_p0q0.val[0]);
  transpose_elems_inplace_u8_8x4(&pxq0, &p2q1, &p1q2, &p0qy);

  store_u8_8x4(src - 4, stride, pxq0, p2q1, p1q2, p0qy);
}

void aom_lpf_vertical_6_dual_neon(uint8_t *s, int pitch, const uint8_t *blimit0,
                                  const uint8_t *limit0, const uint8_t *thresh0,
                                  const uint8_t *blimit1, const uint8_t *limit1,
                                  const uint8_t *thresh1) {
  uint8x8_t px, p2, p1, p0, q0, q1, q2, qy;
  load_u8_8x8(s - 4, pitch, &px, &p2, &p1, &p0, &q0, &q1, &q2, &qy);
  transpose_elems_inplace_u8_8x8(&px, &p2, &p1, &p0, &q0, &q1, &q2, &qy);

  if (!lpf_6_dual_core_neon(p2, &p1, &p0, &q0, &q1, q2, *blimit0, *limit0,
                            *thresh0, *blimit1, *limit1, *thresh1)) {
    return;
  }

  const uint8x8x2_t zp = vzip_u8(p1, p0);
  const uint8x8x2_t zq = vzip_u8(q0, q1);
  const uint16x4x2_t r03 =
      vzip_u16(vreinterpret_u16_u8(zp.val[0]), vreinterpret_u16_u8(zq.val[0]));
  const uint16x4x2_t r47 =
      vzip_u16(vreinterpret_u16_u8(zp.val[1]), vreinterpret_u16_u8(zq.val[1]));

  store_u8x4_strided_x2(s - 2, pitch, vreinterpret_u8_u16(r03.val[0]));
  store_u8x4_strided_x2(s - 2 + 2 * pitch, pitch,
                        vreinterpret_u8_u16(r03.val[1]));
  store_u8x4_strided_x2(s - 2 + 4 * pitch, pitch,
                        vreinterpret_u8_u16(r47.val[0]));
  store_u8x4_strided_x2(s - 2 + 6 * pitch, pitch,
                        vreinterpret_u8_u16(r47.val[1]));
}

void aom_lpf_vertical_6_quad_neon(uint8_t *s, int pitch, const uint8_t *blimit,
                                  const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t rows[16];
  load_u8_8x8(s - 4, pitch, &rows[0], &rows[1], &rows[2], &rows[3], &rows[4],
              &rows[5], &rows[6], &rows[7]);
  load_u8_8x8(s - 4 + 8 * pitch, pitch, &rows[8], &rows[9], &rows[10],
              &rows[11], &rows[12], &rows[13], &rows[14], &rows[15]);
  uint8x16_t cols[8];
  transpose_arrays_u8_8x16(rows, cols);

  if (!lpf_6_quad_core_neon(cols[1], &cols[2], &cols[3], &cols[4], &cols[5],
                            cols[6], *blimit, *limit, *thresh)) {
    return;
  }

  const uint8x16x2_t zp = vzipq_u8(cols[2], cols[3]);
  const uint8x16x2_t zq = vzipq_u8(cols[4], cols[5]);
  const uint16x8x2_t r07 = vzipq_u16(vreinterpretq_u16_u8(zp.val[0]),
                                     vreinterpretq_u16_u8(zq.val[0]));
  const uint16x8x2_t r8F = vzipq_u16(vreinterpretq_u16_u8(zp.val[1]),
                                     vreinterpretq_u16_u8(zq.val[1]));

  store_u8x4_strided_x4(s - 2, pitch, vreinterpretq_u8_u16(r07.val[0]));
  store_u8x4_strided_x4(s - 2 + 4 * pitch, pitch,
                        vreinterpretq_u8_u16(r07.val[1]));
  store_u8x4_strided_x4(s - 2 + 8 * pitch, pitch,
                        vreinterpretq_u8_u16(r8F.val[0]));
  store_u8x4_strided_x4(s - 2 + 12 * pitch, pitch,
                        vreinterpretq_u8_u16(r8F.val[1]));
}

void aom_lpf_vertical_4_neon(uint8_t *src, int stride, const uint8_t *blimit,
                             const uint8_t *limit, const uint8_t *thresh) {
  uint32x2x2_t p1q0_p0q1, p1q1_p0q0, p1p0_q1q0;
  uint32x2_t pq_rev;
  uint8x8_t p1p0, q0q1;
  uint8x8_t p0q0, p1q1;

  // row0: p1 p0 | q0 q1
  // row1: p1 p0 | q0 q1
  // row2: p1 p0 | q0 q1
  // row3: p1 p0 | q0 q1
  load_unaligned_u8_4x4(src - 2, stride, &p1p0, &q0q1);

  transpose_elems_inplace_u8_4x4(&p1p0, &q0q1);

  p1q0_p0q1 = vtrn_u32(vreinterpret_u32_u8(p1p0), vreinterpret_u32_u8(q0q1));

  pq_rev = vrev64_u32(p1q0_p0q1.val[1]);
  p1q1_p0q0 = vtrn_u32(p1q0_p0q1.val[0], pq_rev);

  p1q1 = vreinterpret_u8_u32(p1q1_p0q0.val[0]);
  p0q0 = vreinterpret_u8_u32(p1q1_p0q0.val[1]);

  lpf_4_neon(&p1q1, &p0q0, *blimit, *limit, *thresh);

  p1p0_q1q0 = vtrn_u32(vreinterpret_u32_u8(p1q1), vreinterpret_u32_u8(p0q0));

  p1p0 = vreinterpret_u8_u32(p1p0_q1q0.val[0]);
  q0q1 = vreinterpret_u8_u32(vrev64_u32(p1p0_q1q0.val[1]));

  transpose_elems_inplace_u8_4x4(&p1p0, &q0q1);

  store_u8x4_strided_x2(src - 2, 2 * stride, p1p0);
  store_u8x4_strided_x2(src + stride - 2, 2 * stride, q0q1);
}

void aom_lpf_vertical_4_dual_neon(uint8_t *s, int pitch, const uint8_t *blimit0,
                                  const uint8_t *limit0, const uint8_t *thresh0,
                                  const uint8_t *blimit1, const uint8_t *limit1,
                                  const uint8_t *thresh1) {
  uint8x8_t r01, r23, r45, r67;
  load_unaligned_u8_4x8(s - 2, pitch, &r01, &r23, &r45, &r67);

  const uint16x4x2_t u0 =
      vuzp_u16(vreinterpret_u16_u8(r01), vreinterpret_u16_u8(r23));
  const uint16x4x2_t u1 =
      vuzp_u16(vreinterpret_u16_u8(r45), vreinterpret_u16_u8(r67));
  const uint8x8x2_t p10 =
      vuzp_u8(vreinterpret_u8_u16(u0.val[0]), vreinterpret_u8_u16(u1.val[0]));
  const uint8x8x2_t q01 =
      vuzp_u8(vreinterpret_u8_u16(u0.val[1]), vreinterpret_u8_u16(u1.val[1]));

  uint8x8_t p1 = p10.val[0];
  uint8x8_t p0 = p10.val[1];
  uint8x8_t q0 = q01.val[0];
  uint8x8_t q1 = q01.val[1];
  if (!lpf_4_dual_core_neon(&p1, &p0, &q0, &q1, *blimit0, *limit0, *thresh0,
                            *blimit1, *limit1, *thresh1)) {
    return;
  }

  const uint8x8x2_t zp = vzip_u8(p1, p0);
  const uint8x8x2_t zq = vzip_u8(q0, q1);
  const uint16x4x2_t r03 =
      vzip_u16(vreinterpret_u16_u8(zp.val[0]), vreinterpret_u16_u8(zq.val[0]));
  const uint16x4x2_t r47 =
      vzip_u16(vreinterpret_u16_u8(zp.val[1]), vreinterpret_u16_u8(zq.val[1]));

  store_u8x4_strided_x2(s - 2, pitch, vreinterpret_u8_u16(r03.val[0]));
  store_u8x4_strided_x2(s - 2 + 2 * pitch, pitch,
                        vreinterpret_u8_u16(r03.val[1]));
  store_u8x4_strided_x2(s - 2 + 4 * pitch, pitch,
                        vreinterpret_u8_u16(r47.val[0]));
  store_u8x4_strided_x2(s - 2 + 6 * pitch, pitch,
                        vreinterpret_u8_u16(r47.val[1]));
}

void aom_lpf_vertical_4_quad_neon(uint8_t *s, int pitch, const uint8_t *blimit,
                                  const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t lo, hi;
  load_unaligned_u8_4x4(s - 2, pitch, &lo, &hi);
  const uint8x16_t r03 = vcombine_u8(lo, hi);
  load_unaligned_u8_4x4(s - 2 + 4 * pitch, pitch, &lo, &hi);
  const uint8x16_t r47 = vcombine_u8(lo, hi);
  load_unaligned_u8_4x4(s - 2 + 8 * pitch, pitch, &lo, &hi);
  const uint8x16_t r8B = vcombine_u8(lo, hi);
  load_unaligned_u8_4x4(s - 2 + 12 * pitch, pitch, &lo, &hi);
  const uint8x16_t rCF = vcombine_u8(lo, hi);

  const uint16x8x2_t u0 =
      vuzpq_u16(vreinterpretq_u16_u8(r03), vreinterpretq_u16_u8(r47));
  const uint16x8x2_t u1 =
      vuzpq_u16(vreinterpretq_u16_u8(r8B), vreinterpretq_u16_u8(rCF));
  const uint8x16x2_t p10 = vuzpq_u8(vreinterpretq_u8_u16(u0.val[0]),
                                    vreinterpretq_u8_u16(u1.val[0]));
  const uint8x16x2_t q01 = vuzpq_u8(vreinterpretq_u8_u16(u0.val[1]),
                                    vreinterpretq_u8_u16(u1.val[1]));

  uint8x16_t p1 = p10.val[0];
  uint8x16_t p0 = p10.val[1];
  uint8x16_t q0 = q01.val[0];
  uint8x16_t q1 = q01.val[1];
  if (!lpf_4_quad_core_neon(&p1, &p0, &q0, &q1, *blimit, *limit, *thresh)) {
    return;
  }

  const uint8x16x2_t zp = vzipq_u8(p1, p0);
  const uint8x16x2_t zq = vzipq_u8(q0, q1);
  const uint16x8x2_t o07 = vzipq_u16(vreinterpretq_u16_u8(zp.val[0]),
                                     vreinterpretq_u16_u8(zq.val[0]));
  const uint16x8x2_t o8F = vzipq_u16(vreinterpretq_u16_u8(zp.val[1]),
                                     vreinterpretq_u16_u8(zq.val[1]));

  store_u8x4_strided_x4(s - 2, pitch, vreinterpretq_u8_u16(o07.val[0]));
  store_u8x4_strided_x4(s - 2 + 4 * pitch, pitch,
                        vreinterpretq_u8_u16(o07.val[1]));
  store_u8x4_strided_x4(s - 2 + 8 * pitch, pitch,
                        vreinterpretq_u8_u16(o8F.val[0]));
  store_u8x4_strided_x4(s - 2 + 12 * pitch, pitch,
                        vreinterpretq_u8_u16(o8F.val[1]));
}

void aom_lpf_horizontal_14_neon(uint8_t *src, int stride, const uint8_t *blimit,
                                const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t p3q3 = load_u8_4x2(src - 4 * stride, 7 * stride);
  uint8x8_t p2q2 = load_u8_4x2(src - 3 * stride, 5 * stride);
  uint8x8_t p1q1 = load_u8_4x2(src - 2 * stride, 3 * stride);
  uint8x8_t p0q0 = load_u8_4x2(src - 1 * stride, 1 * stride);

  const uint8x8_t mask_8x8 = lpf_mask(p3q3, p2q2, p1q1, p0q0, *blimit, *limit);
  if (vget_lane_u64(vreinterpret_u64_u8(mask_8x8), 0) == 0) {
    return;
  }

  const uint8x8_t p6q6 = load_u8_4x2(src - 7 * stride, 13 * stride);
  uint8x8_t p5q5 = load_u8_4x2(src - 6 * stride, 11 * stride);
  uint8x8_t p4q4 = load_u8_4x2(src - 5 * stride, 9 * stride);

  lpf_14_neon(p6q6, &p5q5, &p4q4, &p3q3, &p2q2, &p1q1, &p0q0, mask_8x8,
              *thresh);

  store_u8x4_strided_x2(src - 1 * stride, 1 * stride, p0q0);
  store_u8x4_strided_x2(src - 2 * stride, 3 * stride, p1q1);
  store_u8x4_strided_x2(src - 3 * stride, 5 * stride, p2q2);
  store_u8x4_strided_x2(src - 4 * stride, 7 * stride, p3q3);
  store_u8x4_strided_x2(src - 5 * stride, 9 * stride, p4q4);
  store_u8x4_strided_x2(src - 6 * stride, 11 * stride, p5q5);
}

void aom_lpf_horizontal_14_dual_neon(
    uint8_t *s, int pitch, const uint8_t *blimit0, const uint8_t *limit0,
    const uint8_t *thresh0, const uint8_t *blimit1, const uint8_t *limit1,
    const uint8_t *thresh1) {
  const uint8x8_t p6 = vld1_u8(s - 7 * pitch);
  uint8x8_t p5 = vld1_u8(s - 6 * pitch);
  uint8x8_t p4 = vld1_u8(s - 5 * pitch);
  uint8x8_t p3 = vld1_u8(s - 4 * pitch);
  uint8x8_t p2 = vld1_u8(s - 3 * pitch);
  uint8x8_t p1 = vld1_u8(s - 2 * pitch);
  uint8x8_t p0 = vld1_u8(s - 1 * pitch);
  uint8x8_t q0 = vld1_u8(s);
  uint8x8_t q1 = vld1_u8(s + 1 * pitch);
  uint8x8_t q2 = vld1_u8(s + 2 * pitch);
  uint8x8_t q3 = vld1_u8(s + 3 * pitch);
  uint8x8_t q4 = vld1_u8(s + 4 * pitch);
  uint8x8_t q5 = vld1_u8(s + 5 * pitch);
  const uint8x8_t q6 = vld1_u8(s + 6 * pitch);

  const int mode = lpf_14_dual_core_neon(
      p6, &p5, &p4, &p3, &p2, &p1, &p0, &q0, &q1, &q2, &q3, &q4, &q5, q6,
      *blimit0, *limit0, *thresh0, *blimit1, *limit1, *thresh1);
  if (mode == 0) return;

  vst1_u8(s - 2 * pitch, p1);
  vst1_u8(s - 1 * pitch, p0);
  vst1_u8(s, q0);
  vst1_u8(s + 1 * pitch, q1);
  if (mode >= 2) {
    vst1_u8(s - 3 * pitch, p2);
    vst1_u8(s + 2 * pitch, q2);
    if (mode == 3) {
      vst1_u8(s - 6 * pitch, p5);
      vst1_u8(s - 5 * pitch, p4);
      vst1_u8(s - 4 * pitch, p3);
      vst1_u8(s + 3 * pitch, q3);
      vst1_u8(s + 4 * pitch, q4);
      vst1_u8(s + 5 * pitch, q5);
    }
  }
}

// Kept out-of-line so mixed-edge mask blending does not spill registers in
// the common uniform all-zeros or all-ones horizontal 14-tap quad paths.
static AOM_NOINLINE void lpf_horizontal_14_quad_mixed_neon(
    uint8_t *s, int pitch, const uint8_t *blimit, const uint8_t *limit,
    const uint8_t *thresh) {
  aom_lpf_horizontal_14_dual_neon(s, pitch, blimit, limit, thresh, blimit,
                                  limit, thresh);
  aom_lpf_horizontal_14_dual_neon(s + 2 * MI_SIZE, pitch, blimit, limit, thresh,
                                  blimit, limit, thresh);
}

void aom_lpf_horizontal_14_quad_neon(uint8_t *s, int pitch,
                                     const uint8_t *blimit,
                                     const uint8_t *limit,
                                     const uint8_t *thresh) {
  const uint8x16_t p3 = vld1q_u8(s - 4 * pitch);
  const uint8x16_t p2 = vld1q_u8(s - 3 * pitch);
  const uint8x16_t p1 = vld1q_u8(s - 2 * pitch);
  const uint8x16_t p0 = vld1q_u8(s - 1 * pitch);
  const uint8x16_t q0 = vld1q_u8(s);
  const uint8x16_t q1 = vld1q_u8(s + 1 * pitch);
  const uint8x16_t q2 = vld1q_u8(s + 2 * pitch);
  const uint8x16_t q3 = vld1q_u8(s + 3 * pitch);

  const uint8x16_t v_lim = vdupq_n_u8(*limit);
  const uint8x16_t v_blim = vdupq_n_u8(*blimit);
  const uint8x16_t max_p1q1 = vmaxq_u8(vabdq_u8(p1, p0), vabdq_u8(q1, q0));
  uint8x16_t inner_max =
      vmaxq_u8(max_p1q1, vmaxq_u8(vabdq_u8(p2, p1), vabdq_u8(q2, q1)));
  inner_max = vmaxq_u8(inner_max, vmaxq_u8(vabdq_u8(p3, p2), vabdq_u8(q3, q2)));
  const uint8x16_t inner = vcleq_u8(inner_max, v_lim);
  const uint8x16_t outer = outer_mask_u8x16(p1, p0, q0, q1, v_blim);
  const uint8x16_t mask = vandq_u8(inner, outer);
  if (!any_nonzero_u8x16(mask)) return;

  const uint8x16_t one = vdupq_n_u8(1);
  uint8x16_t flat_max =
      vmaxq_u8(max_p1q1, vmaxq_u8(vabdq_u8(p2, p0), vabdq_u8(q2, q0)));
  flat_max = vmaxq_u8(flat_max, vmaxq_u8(vabdq_u8(p3, p0), vabdq_u8(q3, q0)));
  const uint8x16_t filter8_cond = vandq_u8(vcleq_u8(flat_max, one), mask);

  if (!any_nonzero_u8x16(filter8_cond)) {
    const uint8x16_t hev = vcgtq_u8(max_p1q1, vdupq_n_u8(*thresh));
    uint8x16_t op1, op0, oq0, oq1;
    filter4_u8x16(p1, p0, q0, q1, mask, hev, &op1, &op0, &oq0, &oq1);
    vst1q_u8(s - 2 * pitch, op1);
    vst1q_u8(s - 1 * pitch, op0);
    vst1q_u8(s, oq0);
    vst1q_u8(s + 1 * pitch, oq1);
    return;
  }

  if (!all_ones_u8x16(filter8_cond)) {
    lpf_horizontal_14_quad_mixed_neon(s, pitch, blimit, limit, thresh);
    return;
  }

  const uint8x16_t p6 = vld1q_u8(s - 7 * pitch);
  const uint8x16_t p5 = vld1q_u8(s - 6 * pitch);
  const uint8x16_t p4 = vld1q_u8(s - 5 * pitch);
  const uint8x16_t q4 = vld1q_u8(s + 4 * pitch);
  const uint8x16_t q5 = vld1q_u8(s + 5 * pitch);
  const uint8x16_t q6 = vld1q_u8(s + 6 * pitch);

  uint8x16_t flat2_max = vmaxq_u8(vabdq_u8(p4, p0), vabdq_u8(q4, q0));
  flat2_max = vmaxq_u8(flat2_max, vmaxq_u8(vabdq_u8(p5, p0), vabdq_u8(q5, q0)));
  flat2_max = vmaxq_u8(flat2_max, vmaxq_u8(vabdq_u8(p6, p0), vabdq_u8(q6, q0)));
  const uint8x16_t filter14_cond = vcleq_u8(flat2_max, one);

  if (all_ones_u8x16(filter14_cond)) {
    filter14_u8x16_store(s, pitch, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3,
                         q4, q5, q6);
    return;
  }

  if (!any_nonzero_u8x16(filter14_cond)) {
    uint8x8_t lo_p2, lo_p1, lo_p0, lo_q0, lo_q1, lo_q2;
    uint8x8_t hi_p2, hi_p1, hi_p0, hi_q0, hi_q1, hi_q2;
    filter8_u8x8(vget_low_u8(p3), vget_low_u8(p2), vget_low_u8(p1),
                 vget_low_u8(p0), vget_low_u8(q0), vget_low_u8(q1),
                 vget_low_u8(q2), vget_low_u8(q3), &lo_p2, &lo_p1, &lo_p0,
                 &lo_q0, &lo_q1, &lo_q2);
    filter8_u8x8(vget_high_u8(p3), vget_high_u8(p2), vget_high_u8(p1),
                 vget_high_u8(p0), vget_high_u8(q0), vget_high_u8(q1),
                 vget_high_u8(q2), vget_high_u8(q3), &hi_p2, &hi_p1, &hi_p0,
                 &hi_q0, &hi_q1, &hi_q2);
    vst1q_u8(s - 3 * pitch, vcombine_u8(lo_p2, hi_p2));
    vst1q_u8(s - 2 * pitch, vcombine_u8(lo_p1, hi_p1));
    vst1q_u8(s - 1 * pitch, vcombine_u8(lo_p0, hi_p0));
    vst1q_u8(s, vcombine_u8(lo_q0, hi_q0));
    vst1q_u8(s + 1 * pitch, vcombine_u8(lo_q1, hi_q1));
    vst1q_u8(s + 2 * pitch, vcombine_u8(lo_q2, hi_q2));
    return;
  }

  lpf_horizontal_14_quad_mixed_neon(s, pitch, blimit, limit, thresh);
}

void aom_lpf_horizontal_8_neon(uint8_t *src, int stride, const uint8_t *blimit,
                               const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t p0q0, p1q1, p2q2, p3q3;

  p3q3 = load_u8_4x2(src - 4 * stride, 7 * stride);
  p2q2 = load_u8_4x2(src - 3 * stride, 5 * stride);
  p1q1 = load_u8_4x2(src - 2 * stride, 3 * stride);
  p0q0 = load_u8_4x2(src - stride, stride);

  lpf_8_neon(&p3q3, &p2q2, &p1q1, &p0q0, *blimit, *limit, *thresh);

  store_u8x4_strided_x2(src - stride, stride, p0q0);
  store_u8x4_strided_x2(src - 2 * stride, 3 * stride, p1q1);
  store_u8x4_strided_x2(src - 3 * stride, 5 * stride, p2q2);
  store_u8x4_strided_x2(src - 4 * stride, 7 * stride, p3q3);
}

void aom_lpf_horizontal_8_dual_neon(
    uint8_t *s, int pitch, const uint8_t *blimit0, const uint8_t *limit0,
    const uint8_t *thresh0, const uint8_t *blimit1, const uint8_t *limit1,
    const uint8_t *thresh1) {
  const uint8x8_t p3 = vld1_u8(s - 4 * pitch);
  uint8x8_t p2 = vld1_u8(s - 3 * pitch);
  uint8x8_t p1 = vld1_u8(s - 2 * pitch);
  uint8x8_t p0 = vld1_u8(s - 1 * pitch);
  uint8x8_t q0 = vld1_u8(s);
  uint8x8_t q1 = vld1_u8(s + 1 * pitch);
  uint8x8_t q2 = vld1_u8(s + 2 * pitch);
  const uint8x8_t q3 = vld1_u8(s + 3 * pitch);

  const int mode =
      lpf_8_dual_core_neon(p3, &p2, &p1, &p0, &q0, &q1, &q2, q3, *blimit0,
                           *limit0, *thresh0, *blimit1, *limit1, *thresh1);
  if (mode == 0) return;

  vst1_u8(s - 2 * pitch, p1);
  vst1_u8(s - 1 * pitch, p0);
  vst1_u8(s, q0);
  vst1_u8(s + 1 * pitch, q1);
  if (mode == 2) {
    vst1_u8(s - 3 * pitch, p2);
    vst1_u8(s + 2 * pitch, q2);
  }
}

void aom_lpf_horizontal_8_quad_neon(uint8_t *s, int pitch,
                                    const uint8_t *blimit, const uint8_t *limit,
                                    const uint8_t *thresh) {
  const uint8x16_t p3 = vld1q_u8(s - 4 * pitch);
  uint8x16_t p2 = vld1q_u8(s - 3 * pitch);
  uint8x16_t p1 = vld1q_u8(s - 2 * pitch);
  uint8x16_t p0 = vld1q_u8(s - 1 * pitch);
  uint8x16_t q0 = vld1q_u8(s);
  uint8x16_t q1 = vld1q_u8(s + 1 * pitch);
  uint8x16_t q2 = vld1q_u8(s + 2 * pitch);
  const uint8x16_t q3 = vld1q_u8(s + 3 * pitch);

  const int mode = lpf_8_quad_core_neon(p3, &p2, &p1, &p0, &q0, &q1, &q2, q3,
                                        *blimit, *limit, *thresh);
  if (mode == 0) return;

  vst1q_u8(s - 2 * pitch, p1);
  vst1q_u8(s - 1 * pitch, p0);
  vst1q_u8(s, q0);
  vst1q_u8(s + 1 * pitch, q1);
  if (mode == 2) {
    vst1q_u8(s - 3 * pitch, p2);
    vst1q_u8(s + 2 * pitch, q2);
  }
}

void aom_lpf_horizontal_6_neon(uint8_t *src, int stride, const uint8_t *blimit,
                               const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t p0q0, p1q1, p2q2;

  p2q2 = load_u8_4x2(src - 3 * stride, 5 * stride);
  p1q1 = load_u8_4x2(src - 2 * stride, 3 * stride);
  p0q0 = load_u8_4x2(src - stride, stride);

  lpf_6_neon(&p2q2, &p1q1, &p0q0, *blimit, *limit, *thresh);

  store_u8x4_strided_x2(src - stride, stride, p0q0);
  store_u8x4_strided_x2(src - 2 * stride, 3 * stride, p1q1);
  store_u8x4_strided_x2(src - 3 * stride, 5 * stride, p2q2);
}

void aom_lpf_horizontal_6_dual_neon(
    uint8_t *s, int pitch, const uint8_t *blimit0, const uint8_t *limit0,
    const uint8_t *thresh0, const uint8_t *blimit1, const uint8_t *limit1,
    const uint8_t *thresh1) {
  const uint8x8_t p2 = vld1_u8(s - 3 * pitch);
  uint8x8_t p1 = vld1_u8(s - 2 * pitch);
  uint8x8_t p0 = vld1_u8(s - 1 * pitch);
  uint8x8_t q0 = vld1_u8(s);
  uint8x8_t q1 = vld1_u8(s + 1 * pitch);
  const uint8x8_t q2 = vld1_u8(s + 2 * pitch);

  if (!lpf_6_dual_core_neon(p2, &p1, &p0, &q0, &q1, q2, *blimit0, *limit0,
                            *thresh0, *blimit1, *limit1, *thresh1)) {
    return;
  }

  vst1_u8(s - 2 * pitch, p1);
  vst1_u8(s - 1 * pitch, p0);
  vst1_u8(s, q0);
  vst1_u8(s + 1 * pitch, q1);
}

void aom_lpf_horizontal_6_quad_neon(uint8_t *s, int pitch,
                                    const uint8_t *blimit, const uint8_t *limit,
                                    const uint8_t *thresh) {
  const uint8x16_t p2 = vld1q_u8(s - 3 * pitch);
  uint8x16_t p1 = vld1q_u8(s - 2 * pitch);
  uint8x16_t p0 = vld1q_u8(s - 1 * pitch);
  uint8x16_t q0 = vld1q_u8(s);
  uint8x16_t q1 = vld1q_u8(s + 1 * pitch);
  const uint8x16_t q2 = vld1q_u8(s + 2 * pitch);

  if (!lpf_6_quad_core_neon(p2, &p1, &p0, &q0, &q1, q2, *blimit, *limit,
                            *thresh)) {
    return;
  }

  vst1q_u8(s - 2 * pitch, p1);
  vst1q_u8(s - 1 * pitch, p0);
  vst1q_u8(s, q0);
  vst1q_u8(s + 1 * pitch, q1);
}

void aom_lpf_horizontal_4_neon(uint8_t *src, int stride, const uint8_t *blimit,
                               const uint8_t *limit, const uint8_t *thresh) {
  uint8x8_t p1q1 = load_u8_4x2(src - 2 * stride, 3 * stride);
  uint8x8_t p0q0 = load_u8_4x2(src - 1 * stride, 1 * stride);

  lpf_4_neon(&p1q1, &p0q0, *blimit, *limit, *thresh);

  store_u8x4_strided_x2(src - 1 * stride, 1 * stride, p0q0);
  store_u8x4_strided_x2(src - 2 * stride, 3 * stride, p1q1);
}

void aom_lpf_horizontal_4_dual_neon(
    uint8_t *s, int pitch, const uint8_t *blimit0, const uint8_t *limit0,
    const uint8_t *thresh0, const uint8_t *blimit1, const uint8_t *limit1,
    const uint8_t *thresh1) {
  uint8x8_t p1 = vld1_u8(s - 2 * pitch);
  uint8x8_t p0 = vld1_u8(s - 1 * pitch);
  uint8x8_t q0 = vld1_u8(s);
  uint8x8_t q1 = vld1_u8(s + 1 * pitch);

  if (!lpf_4_dual_core_neon(&p1, &p0, &q0, &q1, *blimit0, *limit0, *thresh0,
                            *blimit1, *limit1, *thresh1)) {
    return;
  }

  vst1_u8(s - 2 * pitch, p1);
  vst1_u8(s - 1 * pitch, p0);
  vst1_u8(s, q0);
  vst1_u8(s + 1 * pitch, q1);
}

void aom_lpf_horizontal_4_quad_neon(uint8_t *s, int pitch,
                                    const uint8_t *blimit, const uint8_t *limit,
                                    const uint8_t *thresh) {
  uint8x16_t p1 = vld1q_u8(s - 2 * pitch);
  uint8x16_t p0 = vld1q_u8(s - 1 * pitch);
  uint8x16_t q0 = vld1q_u8(s);
  uint8x16_t q1 = vld1q_u8(s + 1 * pitch);

  if (!lpf_4_quad_core_neon(&p1, &p0, &q0, &q1, *blimit, *limit, *thresh)) {
    return;
  }

  vst1q_u8(s - 2 * pitch, p1);
  vst1q_u8(s - 1 * pitch, p0);
  vst1q_u8(s, q0);
  vst1q_u8(s + 1 * pitch, q1);
}
