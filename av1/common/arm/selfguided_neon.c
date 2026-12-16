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
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/txfm_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_ports/mem.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/common.h"
#include "av1/common/resize.h"
#include "av1/common/restoration.h"

// Constants used for right shift in final_filter calculation.
#define NB_EVEN 5
#define NB_ODD 4

#if AOM_ARCH_AARCH64
DECLARE_ALIGNED(16, static const uint8_t, kInvXByXPlus1Tbl[64]) = {
  255, 128, 85, 64, 51, 43, 37, 32, 28, 26, 23, 21, 20, 18, 17, 16,
  15,  14,  13, 13, 12, 12, 11, 11, 10, 10, 9,  9,  9,  9,  8,  8,
  8,   8,   7,  7,  7,  7,  7,  6,  6,  6,  6,  6,  6,  6,  5,  5,
  5,   5,   5,  5,  5,  5,  5,  5,  4,  4,  4,  4,  4,  4,  4,  4,
};

// Computes 256 - av1_x_by_xplus1[x] in uint8_t for 16 clamped [0, 255] inputs.
// For x in [0, 63], vqtbl4q/vqtbx4q looks up kInvXByXPlus1Tbl[x] directly
// (256 - av1_x_by_xplus1[x]). For x >= 64, 256 - av1_x_by_xplus1[x] steps
// through {4, 3, 2, 1, 0} at thresholds {73, 102, 170, 255}; NEON comparisons
// yield 0xFF (-1 mod 256), so adding them to 4 decrements once per threshold,
// and vqtbx4q_u8 preserves `hi` when x >= 64.
static inline uint8x16_t calc_inv_x_by_xplus1_u8(uint8x16_t p_u8) {
  const uint8x16x4_t tbl = { {
      vld1q_u8(kInvXByXPlus1Tbl + 0),
      vld1q_u8(kInvXByXPlus1Tbl + 16),
      vld1q_u8(kInvXByXPlus1Tbl + 32),
      vld1q_u8(kInvXByXPlus1Tbl + 48),
  } };
  const uint8x16_t c73 = vcgeq_u8(p_u8, vdupq_n_u8(73));
  const uint8x16_t c102 = vcgeq_u8(p_u8, vdupq_n_u8(102));
  const uint8x16_t c170 = vcgeq_u8(p_u8, vdupq_n_u8(170));
  const uint8x16_t c255 = vceqq_u8(p_u8, vdupq_n_u8(255));
  const uint8x16_t hi = vaddq_u8(
      vdupq_n_u8(4), vaddq_u8(vaddq_u8(c73, c102), vaddq_u8(c170, c255)));
  return vqtbx4q_u8(hi, tbl, p_u8);
}
#endif  // AOM_ARCH_AARCH64

static inline void calc_ab_fast_internal_common(
    uint32x4_t s0, uint32x4_t s1, uint32x4_t s2, uint32x4_t s3, uint32x4_t s4,
    uint32x4_t s5, uint32x4_t s6, uint32x4_t s7, int32x4_t sr4, int32x4_t sr5,
    int32x4_t sr6, int32x4_t sr7, uint32x4_t const_n_val, uint32x4_t s_vec,
    uint32x4_t const_val, uint32x4_t one_by_n_minus_1_vec,
    uint16x4_t sgrproj_sgr, int32_t *src1, uint16_t *dst_A16, int32_t *src2,
    const int buf_stride) {
  uint32x4_t q0, q1, q2, q3;
  uint32x4_t p0, p1, p2, p3;

  s0 = vmulq_u32(s0, const_n_val);
  s1 = vmulq_u32(s1, const_n_val);
  s2 = vmulq_u32(s2, const_n_val);
  s3 = vmulq_u32(s3, const_n_val);

  q0 = vmulq_u32(s4, s4);
  q1 = vmulq_u32(s5, s5);
  q2 = vmulq_u32(s6, s6);
  q3 = vmulq_u32(s7, s7);

  p0 = vqsubq_u32(s0, q0);
  p1 = vqsubq_u32(s1, q1);
  p2 = vqsubq_u32(s2, q2);
  p3 = vqsubq_u32(s3, q3);

  p0 = vmulq_u32(p0, s_vec);
  p1 = vmulq_u32(p1, s_vec);
  p2 = vmulq_u32(p2, s_vec);
  p3 = vmulq_u32(p3, s_vec);

  p0 = vrshrq_n_u32(p0, SGRPROJ_MTABLE_BITS);
  p1 = vrshrq_n_u32(p1, SGRPROJ_MTABLE_BITS);
  p2 = vrshrq_n_u32(p2, SGRPROJ_MTABLE_BITS);
  p3 = vrshrq_n_u32(p3, SGRPROJ_MTABLE_BITS);

#if AOM_ARCH_AARCH64
  (void)const_val;
  (void)src1;
  {
    // p = (q * s + 2^(MTABLE_BITS-1)) >> MTABLE_BITS <= (UINT32_MAX + 2^19)
    // >> 20 = 4096 <= UINT16_MAX, so vmovn_u32 never truncates before
    // vqmovn_u16 clamps to [0, 255].
    const uint16x8_t p16_01 = vmovn_high_u32(vmovn_u32(p0), p1);
    const uint16x8_t p16_23 = vmovn_high_u32(vmovn_u32(p2), p3);
    const uint8x16_t p_u8 = vqmovn_high_u16(vqmovn_u16(p16_01), p16_23);
    const uint8x16_t inv = calc_inv_x_by_xplus1_u8(p_u8);
    const uint16x8_t inv16_01 = vmovl_u8(vget_low_u8(inv));
    const uint16x8_t inv16_23 = vmovl_high_u8(inv);
    const uint16x8_t sgrproj_sgr_q = vcombine_u16(sgrproj_sgr, sgrproj_sgr);
    const uint16x8_t a16_01 = vsubq_u16(sgrproj_sgr_q, inv16_01);
    const uint16x8_t a16_23 = vsubq_u16(sgrproj_sgr_q, inv16_23);
    store_u16_4x4(dst_A16, buf_stride, vget_low_u16(a16_01),
                  vget_high_u16(a16_01), vget_low_u16(a16_23),
                  vget_high_u16(a16_23));
    p0 = vmovl_u16(vget_low_u16(inv16_01));
    p1 = vmovl_high_u16(inv16_01);
    p2 = vmovl_u16(vget_low_u16(inv16_23));
    p3 = vmovl_high_u16(inv16_23);
  }
#else
  p0 = vminq_u32(p0, const_val);
  p1 = vminq_u32(p1, const_val);
  p2 = vminq_u32(p2, const_val);
  p3 = vminq_u32(p3, const_val);

  {
    uint16x4_t d0, d1, d2, d3;
    store_u32_4x4((uint32_t *)src1, buf_stride, p0, p1, p2, p3);

    for (int x = 0; x < 4; x++) {
      for (int y = 0; y < 4; y++) {
        dst_A16[x * buf_stride + y] = av1_x_by_xplus1[src1[x * buf_stride + y]];
      }
    }
    load_u16_4x4(dst_A16, buf_stride, &d0, &d1, &d2, &d3);
    p0 = vsubl_u16(sgrproj_sgr, d0);
    p1 = vsubl_u16(sgrproj_sgr, d1);
    p2 = vsubl_u16(sgrproj_sgr, d2);
    p3 = vsubl_u16(sgrproj_sgr, d3);
  }
#endif  // AOM_ARCH_AARCH64

  s4 = vmulq_u32(vreinterpretq_u32_s32(sr4), one_by_n_minus_1_vec);
  s5 = vmulq_u32(vreinterpretq_u32_s32(sr5), one_by_n_minus_1_vec);
  s6 = vmulq_u32(vreinterpretq_u32_s32(sr6), one_by_n_minus_1_vec);
  s7 = vmulq_u32(vreinterpretq_u32_s32(sr7), one_by_n_minus_1_vec);

  s4 = vmulq_u32(s4, p0);
  s5 = vmulq_u32(s5, p1);
  s6 = vmulq_u32(s6, p2);
  s7 = vmulq_u32(s7, p3);

  p0 = vrshrq_n_u32(s4, SGRPROJ_RECIP_BITS);
  p1 = vrshrq_n_u32(s5, SGRPROJ_RECIP_BITS);
  p2 = vrshrq_n_u32(s6, SGRPROJ_RECIP_BITS);
  p3 = vrshrq_n_u32(s7, SGRPROJ_RECIP_BITS);

  store_s32_4x4(src2, buf_stride, vreinterpretq_s32_u32(p0),
                vreinterpretq_s32_u32(p1), vreinterpretq_s32_u32(p2),
                vreinterpretq_s32_u32(p3));
}
static inline void calc_ab_internal_common(
    uint32x4_t s0, uint32x4_t s1, uint32x4_t s2, uint32x4_t s3, uint32x4_t s4,
    uint32x4_t s5, uint32x4_t s6, uint32x4_t s7, uint16x8_t s16_0,
    uint16x8_t s16_1, uint16x8_t s16_2, uint16x8_t s16_3, uint16x8_t s16_4,
    uint16x8_t s16_5, uint16x8_t s16_6, uint16x8_t s16_7,
    uint32x4_t const_n_val, uint32x4_t s_vec, uint32x4_t const_val,
    uint16x4_t one_by_n_minus_1_vec, uint16x8_t sgrproj_sgr, int32_t *src1,
    uint16_t *dst_A16, int32_t *dst2, const int buf_stride) {
  uint16x4_t d0, d1, d2, d3, d4, d5, d6, d7;
  uint32x4_t q0, q1, q2, q3, q4, q5, q6, q7;
  uint32x4_t p0, p1, p2, p3, p4, p5, p6, p7;

  s0 = vmulq_u32(s0, const_n_val);
  s1 = vmulq_u32(s1, const_n_val);
  s2 = vmulq_u32(s2, const_n_val);
  s3 = vmulq_u32(s3, const_n_val);
  s4 = vmulq_u32(s4, const_n_val);
  s5 = vmulq_u32(s5, const_n_val);
  s6 = vmulq_u32(s6, const_n_val);
  s7 = vmulq_u32(s7, const_n_val);

  d0 = vget_low_u16(s16_4);
  d1 = vget_low_u16(s16_5);
  d2 = vget_low_u16(s16_6);
  d3 = vget_low_u16(s16_7);
  d4 = vget_high_u16(s16_4);
  d5 = vget_high_u16(s16_5);
  d6 = vget_high_u16(s16_6);
  d7 = vget_high_u16(s16_7);

  q0 = vmull_u16(d0, d0);
  q1 = vmull_u16(d1, d1);
  q2 = vmull_u16(d2, d2);
  q3 = vmull_u16(d3, d3);
  q4 = vmull_u16(d4, d4);
  q5 = vmull_u16(d5, d5);
  q6 = vmull_u16(d6, d6);
  q7 = vmull_u16(d7, d7);

  p0 = vqsubq_u32(s0, q0);
  p1 = vqsubq_u32(s1, q1);
  p2 = vqsubq_u32(s2, q2);
  p3 = vqsubq_u32(s3, q3);
  p4 = vqsubq_u32(s4, q4);
  p5 = vqsubq_u32(s5, q5);
  p6 = vqsubq_u32(s6, q6);
  p7 = vqsubq_u32(s7, q7);

  p0 = vmulq_u32(p0, s_vec);
  p1 = vmulq_u32(p1, s_vec);
  p2 = vmulq_u32(p2, s_vec);
  p3 = vmulq_u32(p3, s_vec);
  p4 = vmulq_u32(p4, s_vec);
  p5 = vmulq_u32(p5, s_vec);
  p6 = vmulq_u32(p6, s_vec);
  p7 = vmulq_u32(p7, s_vec);

  p0 = vrshrq_n_u32(p0, SGRPROJ_MTABLE_BITS);
  p1 = vrshrq_n_u32(p1, SGRPROJ_MTABLE_BITS);
  p2 = vrshrq_n_u32(p2, SGRPROJ_MTABLE_BITS);
  p3 = vrshrq_n_u32(p3, SGRPROJ_MTABLE_BITS);
  p4 = vrshrq_n_u32(p4, SGRPROJ_MTABLE_BITS);
  p5 = vrshrq_n_u32(p5, SGRPROJ_MTABLE_BITS);
  p6 = vrshrq_n_u32(p6, SGRPROJ_MTABLE_BITS);
  p7 = vrshrq_n_u32(p7, SGRPROJ_MTABLE_BITS);

  s0 = vmull_u16(vget_low_u16(s16_0), one_by_n_minus_1_vec);
  s1 = vmull_u16(vget_low_u16(s16_1), one_by_n_minus_1_vec);
  s2 = vmull_u16(vget_low_u16(s16_2), one_by_n_minus_1_vec);
  s3 = vmull_u16(vget_low_u16(s16_3), one_by_n_minus_1_vec);
  s4 = vmull_u16(vget_high_u16(s16_0), one_by_n_minus_1_vec);
  s5 = vmull_u16(vget_high_u16(s16_1), one_by_n_minus_1_vec);
  s6 = vmull_u16(vget_high_u16(s16_2), one_by_n_minus_1_vec);
  s7 = vmull_u16(vget_high_u16(s16_3), one_by_n_minus_1_vec);

#if AOM_ARCH_AARCH64
  (void)const_val;
  (void)src1;
  {
    // p = (q * s + 2^(MTABLE_BITS-1)) >> MTABLE_BITS <= (UINT32_MAX + 2^19)
    // >> 20 = 4096 <= UINT16_MAX, so vmovn_u32 never truncates before
    // vqmovn_u16 clamps to [0, 255].
    const uint16x8_t p16_0 = vmovn_high_u32(vmovn_u32(p0), p4);
    const uint16x8_t p16_1 = vmovn_high_u32(vmovn_u32(p1), p5);
    const uint16x8_t p16_2 = vmovn_high_u32(vmovn_u32(p2), p6);
    const uint16x8_t p16_3 = vmovn_high_u32(vmovn_u32(p3), p7);
    const uint8x16_t p_u8_01 = vqmovn_high_u16(vqmovn_u16(p16_0), p16_1);
    const uint8x16_t p_u8_23 = vqmovn_high_u16(vqmovn_u16(p16_2), p16_3);
    const uint8x16_t inv_01 = calc_inv_x_by_xplus1_u8(p_u8_01);
    const uint8x16_t inv_23 = calc_inv_x_by_xplus1_u8(p_u8_23);
    const uint16x8_t inv16_0 = vmovl_u8(vget_low_u8(inv_01));
    const uint16x8_t inv16_1 = vmovl_high_u8(inv_01);
    const uint16x8_t inv16_2 = vmovl_u8(vget_low_u8(inv_23));
    const uint16x8_t inv16_3 = vmovl_high_u8(inv_23);

    store_u16_8x4(dst_A16, buf_stride, vsubq_u16(sgrproj_sgr, inv16_0),
                  vsubq_u16(sgrproj_sgr, inv16_1),
                  vsubq_u16(sgrproj_sgr, inv16_2),
                  vsubq_u16(sgrproj_sgr, inv16_3));

    s0 = vmulq_u32(s0, vmovl_u16(vget_low_u16(inv16_0)));
    s1 = vmulq_u32(s1, vmovl_u16(vget_low_u16(inv16_1)));
    s2 = vmulq_u32(s2, vmovl_u16(vget_low_u16(inv16_2)));
    s3 = vmulq_u32(s3, vmovl_u16(vget_low_u16(inv16_3)));
    s4 = vmulq_u32(s4, vmovl_high_u16(inv16_0));
    s5 = vmulq_u32(s5, vmovl_high_u16(inv16_1));
    s6 = vmulq_u32(s6, vmovl_high_u16(inv16_2));
    s7 = vmulq_u32(s7, vmovl_high_u16(inv16_3));
  }
#else
  p0 = vminq_u32(p0, const_val);
  p1 = vminq_u32(p1, const_val);
  p2 = vminq_u32(p2, const_val);
  p3 = vminq_u32(p3, const_val);
  p4 = vminq_u32(p4, const_val);
  p5 = vminq_u32(p5, const_val);
  p6 = vminq_u32(p6, const_val);
  p7 = vminq_u32(p7, const_val);

  {
    store_u32_4x4((uint32_t *)src1, buf_stride, p0, p1, p2, p3);
    store_u32_4x4((uint32_t *)src1 + 4, buf_stride, p4, p5, p6, p7);

    for (int x = 0; x < 4; x++) {
      for (int y = 0; y < 8; y++) {
        dst_A16[x * buf_stride + y] = av1_x_by_xplus1[src1[x * buf_stride + y]];
      }
    }
    load_u16_8x4(dst_A16, buf_stride, &s16_4, &s16_5, &s16_6, &s16_7);
  }

  s16_4 = vsubq_u16(sgrproj_sgr, s16_4);
  s16_5 = vsubq_u16(sgrproj_sgr, s16_5);
  s16_6 = vsubq_u16(sgrproj_sgr, s16_6);
  s16_7 = vsubq_u16(sgrproj_sgr, s16_7);

  s0 = vmulq_u32(s0, vmovl_u16(vget_low_u16(s16_4)));
  s1 = vmulq_u32(s1, vmovl_u16(vget_low_u16(s16_5)));
  s2 = vmulq_u32(s2, vmovl_u16(vget_low_u16(s16_6)));
  s3 = vmulq_u32(s3, vmovl_u16(vget_low_u16(s16_7)));
  s4 = vmulq_u32(s4, vmovl_u16(vget_high_u16(s16_4)));
  s5 = vmulq_u32(s5, vmovl_u16(vget_high_u16(s16_5)));
  s6 = vmulq_u32(s6, vmovl_u16(vget_high_u16(s16_6)));
  s7 = vmulq_u32(s7, vmovl_u16(vget_high_u16(s16_7)));
#endif  // AOM_ARCH_AARCH64

  p0 = vrshrq_n_u32(s0, SGRPROJ_RECIP_BITS);
  p1 = vrshrq_n_u32(s1, SGRPROJ_RECIP_BITS);
  p2 = vrshrq_n_u32(s2, SGRPROJ_RECIP_BITS);
  p3 = vrshrq_n_u32(s3, SGRPROJ_RECIP_BITS);
  p4 = vrshrq_n_u32(s4, SGRPROJ_RECIP_BITS);
  p5 = vrshrq_n_u32(s5, SGRPROJ_RECIP_BITS);
  p6 = vrshrq_n_u32(s6, SGRPROJ_RECIP_BITS);
  p7 = vrshrq_n_u32(s7, SGRPROJ_RECIP_BITS);

  store_s32_4x4(dst2, buf_stride, vreinterpretq_s32_u32(p0),
                vreinterpretq_s32_u32(p1), vreinterpretq_s32_u32(p2),
                vreinterpretq_s32_u32(p3));
  store_s32_4x4(dst2 + 4, buf_stride, vreinterpretq_s32_u32(p4),
                vreinterpretq_s32_u32(p5), vreinterpretq_s32_u32(p6),
                vreinterpretq_s32_u32(p7));
}

static inline void boxsum2_square_sum_calc(
    int16x4_t t1, int16x4_t t2, int16x4_t t3, int16x4_t t4, int16x4_t t5,
    int16x4_t t6, int16x4_t t7, int16x4_t t8, int16x4_t t9, int16x4_t t10,
    int16x4_t t11, int32x4_t *r0, int32x4_t *r1, int32x4_t *r2, int32x4_t *r3) {
  int32x4_t d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
  int32x4_t r12, r34, r67, r89, r1011;
  int32x4_t r345, r6789, r789;

  d1 = vmull_s16(t1, t1);
  d2 = vmull_s16(t2, t2);
  d3 = vmull_s16(t3, t3);
  d4 = vmull_s16(t4, t4);
  d5 = vmull_s16(t5, t5);
  d6 = vmull_s16(t6, t6);
  d7 = vmull_s16(t7, t7);
  d8 = vmull_s16(t8, t8);
  d9 = vmull_s16(t9, t9);
  d10 = vmull_s16(t10, t10);
  d11 = vmull_s16(t11, t11);

  r12 = vaddq_s32(d1, d2);
  r34 = vaddq_s32(d3, d4);
  r67 = vaddq_s32(d6, d7);
  r89 = vaddq_s32(d8, d9);
  r1011 = vaddq_s32(d10, d11);
  r345 = vaddq_s32(r34, d5);
  r6789 = vaddq_s32(r67, r89);
  r789 = vsubq_s32(r6789, d6);
  *r0 = vaddq_s32(r12, r345);
  *r1 = vaddq_s32(r67, r345);
  *r2 = vaddq_s32(d5, r6789);
  *r3 = vaddq_s32(r789, r1011);
}

static inline void boxsum2(int16_t *src, const int src_stride, int16_t *dst16,
                           int32_t *dst32, int32_t *dst2, const int dst_stride,
                           const int width, const int height) {
  assert(width > 2 * SGRPROJ_BORDER_HORZ);
  assert(height > 2 * SGRPROJ_BORDER_VERT);

  int16_t *dst1_16_ptr, *src_ptr;
  int32_t *dst2_ptr;
  int h, w, count = 0;
  const int dst_stride_2 = (dst_stride << 1);
  const int dst_stride_8 = (dst_stride << 3);

  dst1_16_ptr = dst16;
  dst2_ptr = dst2;
  src_ptr = src;
  w = width;
  {
    int16x8_t t1, t2, t3, t4, t5, t6, t7;
    int16x8_t t8, t9, t10, t11, t12;

    int16x8_t q12345, q56789, q34567, q7891011;
    int16x8_t q12, q34, q67, q89, q1011;
    int16x8_t q345, q6789, q789;

    int32x4_t r12345, r56789, r34567, r7891011;

    do {
      h = height;
      dst1_16_ptr = dst16 + (count << 3);
      dst2_ptr = dst2 + (count << 3);
      src_ptr = src + (count << 3);

      dst1_16_ptr += dst_stride_2;
      dst2_ptr += dst_stride_2;
      do {
        load_s16_8x4(src_ptr, src_stride, &t1, &t2, &t3, &t4);
        src_ptr += 4 * src_stride;
        load_s16_8x4(src_ptr, src_stride, &t5, &t6, &t7, &t8);
        src_ptr += 4 * src_stride;
        load_s16_8x4(src_ptr, src_stride, &t9, &t10, &t11, &t12);

        q12 = vaddq_s16(t1, t2);
        q34 = vaddq_s16(t3, t4);
        q67 = vaddq_s16(t6, t7);
        q89 = vaddq_s16(t8, t9);
        q1011 = vaddq_s16(t10, t11);
        q345 = vaddq_s16(q34, t5);
        q6789 = vaddq_s16(q67, q89);
        q789 = vaddq_s16(q89, t7);
        q12345 = vaddq_s16(q12, q345);
        q34567 = vaddq_s16(q67, q345);
        q56789 = vaddq_s16(t5, q6789);
        q7891011 = vaddq_s16(q789, q1011);

        store_s16_8x4(dst1_16_ptr, dst_stride_2, q12345, q34567, q56789,
                      q7891011);
        dst1_16_ptr += dst_stride_8;

        boxsum2_square_sum_calc(
            vget_low_s16(t1), vget_low_s16(t2), vget_low_s16(t3),
            vget_low_s16(t4), vget_low_s16(t5), vget_low_s16(t6),
            vget_low_s16(t7), vget_low_s16(t8), vget_low_s16(t9),
            vget_low_s16(t10), vget_low_s16(t11), &r12345, &r34567, &r56789,
            &r7891011);

        store_s32_4x4(dst2_ptr, dst_stride_2, r12345, r34567, r56789, r7891011);

        boxsum2_square_sum_calc(
            vget_high_s16(t1), vget_high_s16(t2), vget_high_s16(t3),
            vget_high_s16(t4), vget_high_s16(t5), vget_high_s16(t6),
            vget_high_s16(t7), vget_high_s16(t8), vget_high_s16(t9),
            vget_high_s16(t10), vget_high_s16(t11), &r12345, &r34567, &r56789,
            &r7891011);

        store_s32_4x4(dst2_ptr + 4, dst_stride_2, r12345, r34567, r56789,
                      r7891011);
        dst2_ptr += (dst_stride_8);
        h -= 8;
      } while (h > 0);
      w -= 8;
      count++;
    } while (w > 0);
  }

  // Stage 2: row-wise 5-tap horizontal sliding sum on even rows (>= 2).
  // Matches calc_ab_fast_internal_* column/row bounds using ab_width and
  // ab_height; since Stage 1 writes n8_w = (width + 7) & ~7 columns and
  // n4_ab + 3 <= n8_w - 1, Stage 2 only reads initialized Stage 1 outputs.
  // Sum path: dst16 (<= 5 * 4095) has sum012 <= 15 * 4095 = 61,425 <=
  // UINT16_MAX, widened into dst32 (<= 25 * 4095).
  // Square-sum path (in-place dst2): p01[i] = c[i] + c[i + 1], so
  // sum(c[i..i+4]) = p01[i] + p01[i + 2] + c[i + 4].
  {
    const int ab_width = width - 2 * SGRPROJ_BORDER_HORZ + 2;
    const int ab_height = height - 2 * SGRPROJ_BORDER_VERT + 2;
    const int n4_ab = (ab_width + 3) & ~3;
    const int n_even_rows = ((ab_height + 7) >> 3) * 4;
    int32_t *dst1_32_row = dst32 + dst_stride_2;
    const int16_t *src1_row = dst16 + dst_stride_2;
    int32_t *dst2_row = dst2 + dst_stride_2;

    int rows = n_even_rows;
    do {
      const int16_t *s1 = src1_row;
      int32_t *d1 = dst1_32_row + 2;
      int32_t *p2 = dst2_row;
      int32_t *d2 = dst2_row + 2;

      int16x8_t s1_cur = vld1q_s16(s1);
      int32x4_t d2_0 = vld1q_s32(p2);
      int32x4_t d2_1 = vld1q_s32(p2 + 4);

      w = n4_ab;
      while (w >= 8) {
        const int16x8_t s1_next = vld1q_s16(s1 + 8);
        const uint16x8_t u0 = vreinterpretq_u16_s16(s1_cur);
        const uint16x8_t u1 =
            vreinterpretq_u16_s16(vextq_s16(s1_cur, s1_next, 1));
        const uint16x8_t u2 =
            vreinterpretq_u16_s16(vextq_s16(s1_cur, s1_next, 2));
        const uint16x8_t u3 =
            vreinterpretq_u16_s16(vextq_s16(s1_cur, s1_next, 3));
        const uint16x8_t u4 =
            vreinterpretq_u16_s16(vextq_s16(s1_cur, s1_next, 4));
        const uint16x8_t sum012 = vaddq_u16(vaddq_u16(u0, u1), u2);
        const uint16x8_t sum34 = vaddq_u16(u3, u4);
        const int32x4_t res1_0 = vreinterpretq_s32_u32(
            vaddl_u16(vget_low_u16(sum012), vget_low_u16(sum34)));
        const int32x4_t res1_1 = vreinterpretq_s32_u32(
            vaddl_u16(vget_high_u16(sum012), vget_high_u16(sum34)));
        vst1q_s32(d1, res1_0);
        vst1q_s32(d1 + 4, res1_1);
        s1_cur = s1_next;
        s1 += 8;
        d1 += 8;

        // Preload d2_2 (cols 8..11) before storing d2[0..7] (in-place 2..9).
        const int32x4_t d2_2 = vld1q_s32(p2 + 8);
        const int32x4_t p01_0 = vaddq_s32(d2_0, vextq_s32(d2_0, d2_1, 1));
        const int32x4_t p01_1 = vaddq_s32(d2_1, vextq_s32(d2_1, d2_2, 1));
        const int32x4_t p01_2 = vaddq_s32(d2_2, vextq_s32(d2_2, d2_2, 1));
        const int32x4_t res2_0 =
            vaddq_s32(vaddq_s32(p01_0, vextq_s32(p01_0, p01_1, 2)), d2_1);
        const int32x4_t res2_1 =
            vaddq_s32(vaddq_s32(p01_1, vextq_s32(p01_1, p01_2, 2)), d2_2);
        vst1q_s32(d2, res2_0);
        vst1q_s32(d2 + 4, res2_1);
        d2_0 = d2_2;
        d2_1 = vld1q_s32(p2 + 12);
        p2 += 8;
        d2 += 8;
        w -= 8;
      }

      if (w != 0) {  // w == 4
        const uint16x8_t u0 = vreinterpretq_u16_s16(s1_cur);
        const uint16x8_t u1 =
            vreinterpretq_u16_s16(vextq_s16(s1_cur, s1_cur, 1));
        const uint16x8_t u2 =
            vreinterpretq_u16_s16(vextq_s16(s1_cur, s1_cur, 2));
        const uint16x8_t u3 =
            vreinterpretq_u16_s16(vextq_s16(s1_cur, s1_cur, 3));
        const uint16x8_t u4 =
            vreinterpretq_u16_s16(vextq_s16(s1_cur, s1_cur, 4));
        const uint16x4_t sum012 =
            vget_low_u16(vaddq_u16(vaddq_u16(u0, u1), u2));
        const uint16x4_t sum34 = vget_low_u16(vaddq_u16(u3, u4));
        vst1q_s32(d1, vreinterpretq_s32_u32(vaddl_u16(sum012, sum34)));

        const int32x4_t p01_0 = vaddq_s32(d2_0, vextq_s32(d2_0, d2_1, 1));
        const int32x4_t p01_1 = vaddq_s32(d2_1, vextq_s32(d2_1, d2_1, 1));
        const int32x4_t res2_0 =
            vaddq_s32(vaddq_s32(p01_0, vextq_s32(p01_0, p01_1, 2)), d2_1);
        vst1q_s32(d2, res2_0);
      }

      dst1_32_row += dst_stride_2;
      src1_row += dst_stride_2;
      dst2_row += dst_stride_2;
    } while (--rows != 0);
  }
}

static inline void calc_ab_internal_lbd(int32_t *A, uint16_t *A16,
                                        uint16_t *B16, int32_t *B,
                                        const int buf_stride, const int width,
                                        const int height, const int r,
                                        const int s, const int ht_inc) {
  int32_t *src1, *dst2, count = 0;
  uint16_t *dst_A16, *src2;
  const uint32_t n = (2 * r + 1) * (2 * r + 1);
  const uint32x4_t const_n_val = vdupq_n_u32(n);
  const uint16x8_t sgrproj_sgr = vdupq_n_u16(SGRPROJ_SGR);
  const uint16x4_t one_by_n_minus_1_vec = vdup_n_u16(av1_one_by_x[n - 1]);
  const uint32x4_t const_val = vdupq_n_u32(255);

  uint16x8_t s16_0, s16_1, s16_2, s16_3, s16_4, s16_5, s16_6, s16_7;

  uint32x4_t s0, s1, s2, s3, s4, s5, s6, s7;

  const uint32x4_t s_vec = vdupq_n_u32(s);
  int w, h = height;

  do {
    dst_A16 = A16 + (count << 2) * buf_stride;
    src1 = A + (count << 2) * buf_stride;
    src2 = B16 + (count << 2) * buf_stride;
    dst2 = B + (count << 2) * buf_stride;
    w = width;
    do {
      load_u32_4x4((uint32_t *)src1, buf_stride, &s0, &s1, &s2, &s3);
      load_u32_4x4((uint32_t *)src1 + 4, buf_stride, &s4, &s5, &s6, &s7);
      load_u16_8x4(src2, buf_stride, &s16_0, &s16_1, &s16_2, &s16_3);

      s16_4 = s16_0;
      s16_5 = s16_1;
      s16_6 = s16_2;
      s16_7 = s16_3;

      calc_ab_internal_common(
          s0, s1, s2, s3, s4, s5, s6, s7, s16_0, s16_1, s16_2, s16_3, s16_4,
          s16_5, s16_6, s16_7, const_n_val, s_vec, const_val,
          one_by_n_minus_1_vec, sgrproj_sgr, src1, dst_A16, dst2, buf_stride);

      w -= 8;
      dst2 += 8;
      src1 += 8;
      src2 += 8;
      dst_A16 += 8;
    } while (w > 0);
    count++;
    h -= (ht_inc * 4);
  } while (h > 0);
}

#if CONFIG_AV1_HIGHBITDEPTH
static inline void calc_ab_internal_hbd(int32_t *A, uint16_t *A16,
                                        uint16_t *B16, int32_t *B,
                                        const int buf_stride, const int width,
                                        const int height, const int bit_depth,
                                        const int r, const int s,
                                        const int ht_inc) {
  int32_t *src1, *dst2, count = 0;
  uint16_t *dst_A16, *src2;
  const uint32_t n = (2 * r + 1) * (2 * r + 1);
  const int16x8_t bd_min_2_vec = vdupq_n_s16(-(bit_depth - 8));
  const int32x4_t bd_min_1_vec = vdupq_n_s32(-((bit_depth - 8) << 1));
  const uint32x4_t const_n_val = vdupq_n_u32(n);
  const uint16x8_t sgrproj_sgr = vdupq_n_u16(SGRPROJ_SGR);
  const uint16x4_t one_by_n_minus_1_vec = vdup_n_u16(av1_one_by_x[n - 1]);
  const uint32x4_t const_val = vdupq_n_u32(255);

  int32x4_t sr0, sr1, sr2, sr3, sr4, sr5, sr6, sr7;
  uint16x8_t s16_0, s16_1, s16_2, s16_3;
  uint16x8_t s16_4, s16_5, s16_6, s16_7;
  uint32x4_t s0, s1, s2, s3, s4, s5, s6, s7;

  const uint32x4_t s_vec = vdupq_n_u32(s);
  int w, h = height;

  do {
    src1 = A + (count << 2) * buf_stride;
    src2 = B16 + (count << 2) * buf_stride;
    dst2 = B + (count << 2) * buf_stride;
    dst_A16 = A16 + (count << 2) * buf_stride;
    w = width;
    do {
      load_s32_4x4(src1, buf_stride, &sr0, &sr1, &sr2, &sr3);
      load_s32_4x4(src1 + 4, buf_stride, &sr4, &sr5, &sr6, &sr7);
      load_u16_8x4(src2, buf_stride, &s16_0, &s16_1, &s16_2, &s16_3);

      s0 = vrshlq_u32(vreinterpretq_u32_s32(sr0), bd_min_1_vec);
      s1 = vrshlq_u32(vreinterpretq_u32_s32(sr1), bd_min_1_vec);
      s2 = vrshlq_u32(vreinterpretq_u32_s32(sr2), bd_min_1_vec);
      s3 = vrshlq_u32(vreinterpretq_u32_s32(sr3), bd_min_1_vec);
      s4 = vrshlq_u32(vreinterpretq_u32_s32(sr4), bd_min_1_vec);
      s5 = vrshlq_u32(vreinterpretq_u32_s32(sr5), bd_min_1_vec);
      s6 = vrshlq_u32(vreinterpretq_u32_s32(sr6), bd_min_1_vec);
      s7 = vrshlq_u32(vreinterpretq_u32_s32(sr7), bd_min_1_vec);

      s16_4 = vrshlq_u16(s16_0, bd_min_2_vec);
      s16_5 = vrshlq_u16(s16_1, bd_min_2_vec);
      s16_6 = vrshlq_u16(s16_2, bd_min_2_vec);
      s16_7 = vrshlq_u16(s16_3, bd_min_2_vec);

      calc_ab_internal_common(
          s0, s1, s2, s3, s4, s5, s6, s7, s16_0, s16_1, s16_2, s16_3, s16_4,
          s16_5, s16_6, s16_7, const_n_val, s_vec, const_val,
          one_by_n_minus_1_vec, sgrproj_sgr, src1, dst_A16, dst2, buf_stride);

      w -= 8;
      dst2 += 8;
      src1 += 8;
      src2 += 8;
      dst_A16 += 8;
    } while (w > 0);
    count++;
    h -= (ht_inc * 4);
  } while (h > 0);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

static inline void calc_ab_fast_internal_lbd(int32_t *A, uint16_t *A16,
                                             int32_t *B, const int buf_stride,
                                             const int width, const int height,
                                             const int r, const int s,
                                             const int ht_inc) {
  int32_t *src1, *src2, count = 0;
  uint16_t *dst_A16;
  const uint32_t n = (2 * r + 1) * (2 * r + 1);
  const uint32x4_t const_n_val = vdupq_n_u32(n);
  const uint16x4_t sgrproj_sgr = vdup_n_u16(SGRPROJ_SGR);
  const uint32x4_t one_by_n_minus_1_vec = vdupq_n_u32(av1_one_by_x[n - 1]);
  const uint32x4_t const_val = vdupq_n_u32(255);

  int32x4_t sr0, sr1, sr2, sr3, sr4, sr5, sr6, sr7;
  uint32x4_t s0, s1, s2, s3, s4, s5, s6, s7;

  const uint32x4_t s_vec = vdupq_n_u32(s);
  int w, h = height;

  do {
    src1 = A + (count << 2) * buf_stride;
    src2 = B + (count << 2) * buf_stride;
    dst_A16 = A16 + (count << 2) * buf_stride;
    w = width;
    do {
      load_s32_4x4(src1, buf_stride, &sr0, &sr1, &sr2, &sr3);
      load_s32_4x4(src2, buf_stride, &sr4, &sr5, &sr6, &sr7);

      s0 = vreinterpretq_u32_s32(sr0);
      s1 = vreinterpretq_u32_s32(sr1);
      s2 = vreinterpretq_u32_s32(sr2);
      s3 = vreinterpretq_u32_s32(sr3);
      s4 = vreinterpretq_u32_s32(sr4);
      s5 = vreinterpretq_u32_s32(sr5);
      s6 = vreinterpretq_u32_s32(sr6);
      s7 = vreinterpretq_u32_s32(sr7);

      calc_ab_fast_internal_common(s0, s1, s2, s3, s4, s5, s6, s7, sr4, sr5,
                                   sr6, sr7, const_n_val, s_vec, const_val,
                                   one_by_n_minus_1_vec, sgrproj_sgr, src1,
                                   dst_A16, src2, buf_stride);

      w -= 4;
      src1 += 4;
      src2 += 4;
      dst_A16 += 4;
    } while (w > 0);
    count++;
    h -= (ht_inc * 4);
  } while (h > 0);
}

#if CONFIG_AV1_HIGHBITDEPTH
static inline void calc_ab_fast_internal_hbd(int32_t *A, uint16_t *A16,
                                             int32_t *B, const int buf_stride,
                                             const int width, const int height,
                                             const int bit_depth, const int r,
                                             const int s, const int ht_inc) {
  int32_t *src1, *src2, count = 0;
  uint16_t *dst_A16;
  const uint32_t n = (2 * r + 1) * (2 * r + 1);
  const int32x4_t bd_min_2_vec = vdupq_n_s32(-(bit_depth - 8));
  const int32x4_t bd_min_1_vec = vdupq_n_s32(-((bit_depth - 8) << 1));
  const uint32x4_t const_n_val = vdupq_n_u32(n);
  const uint16x4_t sgrproj_sgr = vdup_n_u16(SGRPROJ_SGR);
  const uint32x4_t one_by_n_minus_1_vec = vdupq_n_u32(av1_one_by_x[n - 1]);
  const uint32x4_t const_val = vdupq_n_u32(255);

  int32x4_t sr0, sr1, sr2, sr3, sr4, sr5, sr6, sr7;
  uint32x4_t s0, s1, s2, s3, s4, s5, s6, s7;

  const uint32x4_t s_vec = vdupq_n_u32(s);
  int w, h = height;

  do {
    src1 = A + (count << 2) * buf_stride;
    src2 = B + (count << 2) * buf_stride;
    dst_A16 = A16 + (count << 2) * buf_stride;
    w = width;
    do {
      load_s32_4x4(src1, buf_stride, &sr0, &sr1, &sr2, &sr3);
      load_s32_4x4(src2, buf_stride, &sr4, &sr5, &sr6, &sr7);

      s0 = vrshlq_u32(vreinterpretq_u32_s32(sr0), bd_min_1_vec);
      s1 = vrshlq_u32(vreinterpretq_u32_s32(sr1), bd_min_1_vec);
      s2 = vrshlq_u32(vreinterpretq_u32_s32(sr2), bd_min_1_vec);
      s3 = vrshlq_u32(vreinterpretq_u32_s32(sr3), bd_min_1_vec);
      s4 = vrshlq_u32(vreinterpretq_u32_s32(sr4), bd_min_2_vec);
      s5 = vrshlq_u32(vreinterpretq_u32_s32(sr5), bd_min_2_vec);
      s6 = vrshlq_u32(vreinterpretq_u32_s32(sr6), bd_min_2_vec);
      s7 = vrshlq_u32(vreinterpretq_u32_s32(sr7), bd_min_2_vec);

      calc_ab_fast_internal_common(s0, s1, s2, s3, s4, s5, s6, s7, sr4, sr5,
                                   sr6, sr7, const_n_val, s_vec, const_val,
                                   one_by_n_minus_1_vec, sgrproj_sgr, src1,
                                   dst_A16, src2, buf_stride);

      w -= 4;
      src1 += 4;
      src2 += 4;
      dst_A16 += 4;
    } while (w > 0);
    count++;
    h -= (ht_inc * 4);
  } while (h > 0);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

static inline void boxsum1(int16_t *src, const int src_stride, uint16_t *dst1,
                           int32_t *dst2, const int dst_stride, const int width,
                           const int height) {
  assert(width > 2 * SGRPROJ_BORDER_HORZ);
  assert(height > 2 * SGRPROJ_BORDER_VERT);

  int16_t *src_ptr;
  int32_t *dst2_ptr;
  uint16_t *dst1_ptr;
  int h, w, count = 0;

  w = width;
  {
    int16x8_t s1, s2, s3, s4, s5, s6, s7, s8;
    int16x8_t q23, q34, q56, q234, q345, q456, q567;
    int32x4_t r23, r56, r345, r456, r567, r78, r678;
    int32x4_t r4_low, r4_high, r34_low, r34_high, r234_low, r234_high;
    int32x4_t r2, r3, r5, r6, r7, r8;
    int16x8_t q678, q78;

    do {
      dst1_ptr = dst1 + (count << 3);
      dst2_ptr = dst2 + (count << 3);
      src_ptr = src + (count << 3);
      h = height;

      load_s16_8x4(src_ptr, src_stride, &s1, &s2, &s3, &s4);
      src_ptr += 4 * src_stride;

      q23 = vaddq_s16(s2, s3);
      q234 = vaddq_s16(q23, s4);
      q34 = vaddq_s16(s3, s4);
      dst1_ptr += (dst_stride << 1);

      r2 = vmull_s16(vget_low_s16(s2), vget_low_s16(s2));
      r3 = vmull_s16(vget_low_s16(s3), vget_low_s16(s3));
      r4_low = vmull_s16(vget_low_s16(s4), vget_low_s16(s4));
      r23 = vaddq_s32(r2, r3);
      r234_low = vaddq_s32(r23, r4_low);
      r34_low = vaddq_s32(r3, r4_low);

      r2 = vmull_s16(vget_high_s16(s2), vget_high_s16(s2));
      r3 = vmull_s16(vget_high_s16(s3), vget_high_s16(s3));
      r4_high = vmull_s16(vget_high_s16(s4), vget_high_s16(s4));
      r23 = vaddq_s32(r2, r3);
      r234_high = vaddq_s32(r23, r4_high);
      r34_high = vaddq_s32(r3, r4_high);

      dst2_ptr += (dst_stride << 1);

      do {
        load_s16_8x4(src_ptr, src_stride, &s5, &s6, &s7, &s8);
        src_ptr += 4 * src_stride;

        q345 = vaddq_s16(s5, q34);
        q56 = vaddq_s16(s5, s6);
        q456 = vaddq_s16(s4, q56);
        q567 = vaddq_s16(s7, q56);
        q78 = vaddq_s16(s7, s8);
        q678 = vaddq_s16(s6, q78);

        store_s16_8x4((int16_t *)dst1_ptr, dst_stride, q234, q345, q456, q567);
        dst1_ptr += (dst_stride << 2);

        s4 = s8;
        q34 = q78;
        q234 = q678;

        r5 = vmull_s16(vget_low_s16(s5), vget_low_s16(s5));
        r6 = vmull_s16(vget_low_s16(s6), vget_low_s16(s6));
        r7 = vmull_s16(vget_low_s16(s7), vget_low_s16(s7));
        r8 = vmull_s16(vget_low_s16(s8), vget_low_s16(s8));

        r345 = vaddq_s32(r5, r34_low);
        r56 = vaddq_s32(r5, r6);
        r456 = vaddq_s32(r4_low, r56);
        r567 = vaddq_s32(r7, r56);
        r78 = vaddq_s32(r7, r8);
        r678 = vaddq_s32(r6, r78);
        store_s32_4x4(dst2_ptr, dst_stride, r234_low, r345, r456, r567);

        r4_low = r8;
        r34_low = r78;
        r234_low = r678;

        r5 = vmull_s16(vget_high_s16(s5), vget_high_s16(s5));
        r6 = vmull_s16(vget_high_s16(s6), vget_high_s16(s6));
        r7 = vmull_s16(vget_high_s16(s7), vget_high_s16(s7));
        r8 = vmull_s16(vget_high_s16(s8), vget_high_s16(s8));

        r345 = vaddq_s32(r5, r34_high);
        r56 = vaddq_s32(r5, r6);
        r456 = vaddq_s32(r4_high, r56);
        r567 = vaddq_s32(r7, r56);
        r78 = vaddq_s32(r7, r8);
        r678 = vaddq_s32(r6, r78);
        store_s32_4x4((dst2_ptr + 4), dst_stride, r234_high, r345, r456, r567);
        dst2_ptr += (dst_stride << 2);

        r4_high = r8;
        r34_high = r78;
        r234_high = r678;

        h -= 4;
      } while (h > 0);
      w -= 8;
      count++;
    } while (w > 0);
  }

  // Stage 1 writes n8_w = (width + 7) & ~7 columns. Stage 2 matches
  // calc_ab_internal_* column/row bounds using ab_width and ab_height.
  const int ab_width = width - 2 * SGRPROJ_BORDER_HORZ + 2;
  const int ab_height = height - 2 * SGRPROJ_BORDER_VERT + 2;
  const int n8_ab = (ab_width + 7) & ~7;
  const int n_rows = (ab_height + 3) & ~3;
  {
    // Zero extra columns past Stage 1 output [0 .. n8_w - 1] so Stage 2's
    // lookahead loads never touch uninitialized memory.
    const int n8_w = (width + 7) & ~7;
    assert(dst_stride >= n8_w + 8);
    for (int x = 2; x < n_rows + 2; x++) {
      const int dst_offset = x * dst_stride + n8_w;
      memset(dst1 + dst_offset, 0, 8 * sizeof(*dst1));
      memset(dst2 + dst_offset, 0, 8 * sizeof(*dst2));
    }
  }

  // Stage 2: row-wise in-place 3-tap horizontal sliding sum on rows >= 2.
  {
    uint16_t *dst1_row = dst1 + (dst_stride << 1);
    int32_t *dst2_row = dst2 + (dst_stride << 1);

    int rows = n_rows;
    do {
      uint16_t *p1 = dst1_row;
      uint16_t *d1 = dst1_row + 2;
      int32_t *p2 = dst2_row;
      int32_t *d2 = dst2_row + 2;

      uint16x8_t s1_cur = vld1q_u16(p1);
      int32x4_t d2_0 = vld1q_s32(p2);

      w = n8_ab;
      while (w != 0) {
        const uint16x8_t s1_next = vld1q_u16(p1 + 8);
        const uint16x8_t t1 = vextq_u16(s1_cur, s1_next, 1);
        const uint16x8_t t2 = vextq_u16(s1_cur, s1_next, 2);
        const uint16x8_t t3 = vextq_u16(s1_cur, s1_next, 3);
        const uint16x8_t sum1 = vaddq_u16(vaddq_u16(t1, t2), t3);
        vst1q_u16(d1, sum1);
        s1_cur = s1_next;
        p1 += 8;
        d1 += 8;

        // Preload d2_1/d2_2 before storing d2[0..7] (in-place cols 2..9).
        const int32x4_t d2_1 = vld1q_s32(p2 + 4);
        const int32x4_t d2_2 = vld1q_s32(p2 + 8);
        const int32x4_t res2_0 = vaddq_s32(
            vaddq_s32(vextq_s32(d2_0, d2_1, 1), vextq_s32(d2_0, d2_1, 2)),
            vextq_s32(d2_0, d2_1, 3));
        const int32x4_t res2_1 = vaddq_s32(
            vaddq_s32(vextq_s32(d2_1, d2_2, 1), vextq_s32(d2_1, d2_2, 2)),
            vextq_s32(d2_1, d2_2, 3));
        vst1q_s32(d2, res2_0);
        vst1q_s32(d2 + 4, res2_1);
        d2_0 = d2_2;
        p2 += 8;
        d2 += 8;
        w -= 8;
      }

      dst1_row += dst_stride;
      dst2_row += dst_stride;
    } while (--rows != 0);
  }
}

// Stores 1..7 trailing elements cleanly so exact-width strides (dst_stride ==
// width) never clobber row r + 1 or overrun flt0/flt1 buffers.
static AOM_FORCE_INLINE void store_s32_tail(int32_t *dst, int32x4_t lo,
                                            int32x4_t hi, int rem) {
  assert(rem > 0 && rem < 8);
  if (rem >= 4) {
    vst1q_s32(dst, lo);
    dst += 4;
    rem -= 4;
    lo = hi;
  }
  if (rem >= 2) {
    vst1_s32(dst, vget_low_s32(lo));
    dst += 2;
    rem -= 2;
    if (rem) vst1q_lane_s32(dst, lo, 2);
  } else if (rem == 1) {
    vst1q_lane_s32(dst, lo, 0);
  }
}

static AOM_FORCE_INLINE uint16x8_t sum_565_u16(uint16x8_t lo, uint16x8_t hi) {
  const uint16x8_t c = vextq_u16(lo, hi, 1);
  const uint16x8_t r = vextq_u16(lo, hi, 2);
  const uint16x8_t lcr = vaddq_u16(vaddq_u16(lo, c), r);
  // 5 * (L + C + R) + C == 5 * (L + R) + 6 * C.
  return vmlaq_n_u16(c, lcr, 5);
}

static AOM_FORCE_INLINE int32x4_t sum_565_s32(int32x4_t lo, int32x4_t hi) {
  const int32x4_t c = vextq_s32(lo, hi, 1);
  const int32x4_t r = vextq_s32(lo, hi, 2);
  const int32x4_t lcr = vaddq_s32(vaddq_s32(lo, c), r);
  // ((L + C + R) * 4 + (L + C + R)) + C == 5 * (L + R) + 6 * C.
  return vaddq_s32(vaddq_s32(vshlq_n_s32(lcr, 2), lcr), c);
}

static AOM_FORCE_INLINE void filter_store_fast_even_8(
    uint16x8_t ha_p, uint16x8_t ha_n, int32x4_t hb_p0, int32x4_t hb_p1,
    int32x4_t hb_n0, int32x4_t hb_n1, const int16_t *src_even,
    int32_t *dst_even, int rem) {
  // Even row r: H(r - 1) + H(r + 1), max a_even <= 32 * 256 = 8192 <= 32767.
  // For 12-bit pixels (<= 4095), a_even * src <= 3.35e7 and res <= 6.7e7.
  const int16x8_t a_even = vreinterpretq_s16_u16(vaddq_u16(ha_p, ha_n));
  const int16x8_t s_even = vld1q_s16(src_even);
  int32x4_t res0 = vaddq_s32(hb_p0, hb_n0);
  int32x4_t res1 = vaddq_s32(hb_p1, hb_n1);
  res0 = vmlal_s16(res0, vget_low_s16(s_even), vget_low_s16(a_even));
  res1 = vmlal_s16(res1, vget_high_s16(s_even), vget_high_s16(a_even));
  res0 = vrshrq_n_s32(res0, SGRPROJ_SGR_BITS + NB_EVEN - SGRPROJ_RST_BITS);
  res1 = vrshrq_n_s32(res1, SGRPROJ_SGR_BITS + NB_EVEN - SGRPROJ_RST_BITS);
  if (rem >= 8) {
    vst1q_s32(dst_even, res0);
    vst1q_s32(dst_even + 4, res1);
  } else {
    store_s32_tail(dst_even, res0, res1, rem);
  }
}

// Computes r = 2 final filter with odd-row horizontal sum reuse:
// H(r) = 5 * (L + R) + 6 * C on odd rows only; even row r uses
// H(r - 1) + H(r + 1) (vmlal_s16 safe: max a <= 32 * 256 = 8192 <= 32767,
// res <= 6.7e7 << INT32_MAX), and odd row r + 1 uses H(r + 1).
static void final_filter_fast_internal(const uint16_t *A, const int32_t *B,
                                       const int buf_stride, const int16_t *src,
                                       const int src_stride, int32_t *dst,
                                       const int dst_stride, const int width,
                                       const int height) {
  assert(SGRPROJ_SGR_BITS == 8);
  assert(SGRPROJ_RST_BITS == 4);
  assert(width > 0 && width <= RESTORATION_PROC_UNIT_SIZE);
  assert(height > 0);

  const int n8 = (width + 7) & ~7;
  DECLARE_ALIGNED(16, uint16_t, hA_buf[RESTORATION_PROC_UNIT_SIZE]);
  DECLARE_ALIGNED(16, int32_t, hB_buf[RESTORATION_PROC_UNIT_SIZE]);

  // Precompute odd row -1 horizontal (5, 6, 5) sums.
  {
    const uint16_t *a_row = A - buf_stride;
    const int32_t *b_row = B - buf_stride;
    uint16x8_t a0 = vld1q_u16(a_row - 1);
    int32x4_t b0 = vld1q_s32(b_row - 1);
    int k = 0;
    do {
      const uint16x8_t a1 = vld1q_u16(a_row + 7);
      vst1q_u16(hA_buf + k, sum_565_u16(a0, a1));
      a0 = a1;
      a_row += 8;

      const int32x4_t b1 = vld1q_s32(b_row + 3);
      const int32x4_t b2 = vld1q_s32(b_row + 7);
      vst1q_s32(hB_buf + k, sum_565_s32(b0, b1));
      vst1q_s32(hB_buf + k + 4, sum_565_s32(b1, b2));
      b0 = b2;
      b_row += 8;
      k += 8;
    } while (k != n8);
  }

  int r = 0;
  for (; r + 1 < height; r += 2) {
    const uint16_t *a_row = A + (r + 1) * buf_stride;
    const int32_t *b_row = B + (r + 1) * buf_stride;
    const int16_t *src_even = src + r * src_stride;
    const int16_t *src_odd = src_even + src_stride;
    int32_t *dst_even = dst + r * dst_stride;
    int32_t *dst_odd = dst_even + dst_stride;

    uint16x8_t a0 = vld1q_u16(a_row - 1);
    int32x4_t b0 = vld1q_s32(b_row - 1);
    int k = 0;
    do {
      const uint16x8_t a1 = vld1q_u16(a_row + 7);
      const uint16x8_t ha_n = sum_565_u16(a0, a1);
      a0 = a1;
      a_row += 8;

      const int32x4_t b1 = vld1q_s32(b_row + 3);
      const int32x4_t b2 = vld1q_s32(b_row + 7);
      const int32x4_t hb_n0 = sum_565_s32(b0, b1);
      const int32x4_t hb_n1 = sum_565_s32(b1, b2);
      b0 = b2;
      b_row += 8;

      const uint16x8_t ha_p = vld1q_u16(hA_buf + k);
      const int32x4_t hb_p0 = vld1q_s32(hB_buf + k);
      const int32x4_t hb_p1 = vld1q_s32(hB_buf + k + 4);

      filter_store_fast_even_8(ha_p, ha_n, hb_p0, hb_p1, hb_n0, hb_n1,
                               src_even + k, dst_even + k, width - k);

      // Odd row r + 1: H(r + 1), max a_odd <= 16 * 256 = 4096.
      const int16x8_t a_odd = vreinterpretq_s16_u16(ha_n);
      const int16x8_t s_odd = vld1q_s16(src_odd + k);
      int32x4_t res_o0 =
          vmlal_s16(hb_n0, vget_low_s16(s_odd), vget_low_s16(a_odd));
      int32x4_t res_o1 =
          vmlal_s16(hb_n1, vget_high_s16(s_odd), vget_high_s16(a_odd));
      res_o0 =
          vrshrq_n_s32(res_o0, SGRPROJ_SGR_BITS + NB_ODD - SGRPROJ_RST_BITS);
      res_o1 =
          vrshrq_n_s32(res_o1, SGRPROJ_SGR_BITS + NB_ODD - SGRPROJ_RST_BITS);
      if (k + 8 <= width) {
        vst1q_s32(dst_odd + k, res_o0);
        vst1q_s32(dst_odd + k + 4, res_o1);
      } else {
        store_s32_tail(dst_odd + k, res_o0, res_o1, width - k);
      }

      vst1q_u16(hA_buf + k, ha_n);
      vst1q_s32(hB_buf + k, hb_n0);
      vst1q_s32(hB_buf + k + 4, hb_n1);
      k += 8;
    } while (k != n8);
  }

  if (r < height) {
    const uint16_t *a_row = A + (r + 1) * buf_stride;
    const int32_t *b_row = B + (r + 1) * buf_stride;
    const int16_t *src_even = src + r * src_stride;
    int32_t *dst_even = dst + r * dst_stride;

    uint16x8_t a0 = vld1q_u16(a_row - 1);
    int32x4_t b0 = vld1q_s32(b_row - 1);
    int k = 0;
    do {
      const uint16x8_t a1 = vld1q_u16(a_row + 7);
      const uint16x8_t ha_n = sum_565_u16(a0, a1);
      a0 = a1;
      a_row += 8;

      const int32x4_t b1 = vld1q_s32(b_row + 3);
      const int32x4_t b2 = vld1q_s32(b_row + 7);
      const int32x4_t hb_n0 = sum_565_s32(b0, b1);
      const int32x4_t hb_n1 = sum_565_s32(b1, b2);
      b0 = b2;
      b_row += 8;

      const uint16x8_t ha_p = vld1q_u16(hA_buf + k);
      const int32x4_t hb_p0 = vld1q_s32(hB_buf + k);
      const int32x4_t hb_p1 = vld1q_s32(hB_buf + k + 4);

      filter_store_fast_even_8(ha_p, ha_n, hb_p0, hb_p1, hb_n0, hb_n1,
                               src_even + k, dst_even + k, width - k);
      k += 8;
    } while (k != n8);
  }
}

static AOM_FORCE_INLINE void calc_s3_lr_u16(uint16x8_t lo, uint16x8_t hi,
                                            uint16x8_t *s3, uint16x8_t *lr) {
  const uint16x8_t c = vextq_u16(lo, hi, 1);
  const uint16x8_t r = vextq_u16(lo, hi, 2);
  const uint16x8_t lr_v = vaddq_u16(lo, r);
  const uint16x8_t lcr = vaddq_u16(lr_v, c);
  // 4 * (L + R + C) - (L + R) == 3 * (L + R) + 4 * C.
  *s3 = vsubq_u16(vshlq_n_u16(lcr, 2), lr_v);
  *lr = lr_v;
}

static AOM_FORCE_INLINE void calc_s3_lr_s32(int32x4_t lo, int32x4_t hi,
                                            int32x4_t *s3, int32x4_t *lr) {
  const int32x4_t c = vextq_s32(lo, hi, 1);
  const int32x4_t r = vextq_s32(lo, hi, 2);
  const int32x4_t lr_v = vaddq_s32(lo, r);
  const int32x4_t lcr = vaddq_s32(lr_v, c);
  // 4 * (L + R + C) - (L + R) == 3 * (L + R) + 4 * C.
  *s3 = vsubq_s32(vshlq_n_s32(lcr, 2), lr_v);
  *lr = lr_v;
}

// Computes r = 1 final filter via the 2-buffer S/T recurrence:
// LR(r) = L(r) + R(r), S3(r) = 3 * LR(r) + 4 * C(r),
// S = S3(r), T = S3(r - 1) + S3(r) + LR(r).
// Each row evaluates T + S3(r + 1), then updates T = S + S3(r + 1) + LR(r + 1)
// and S = S3(r + 1).
static void final_filter_internal(const uint16_t *A, const int32_t *B,
                                  const int buf_stride, const int16_t *src,
                                  const int src_stride, int32_t *dst,
                                  const int dst_stride, const int width,
                                  const int height) {
  assert(SGRPROJ_SGR_BITS == 8);
  assert(SGRPROJ_RST_BITS == 4);
  assert(width > 0 && width <= RESTORATION_PROC_UNIT_SIZE);
  assert(height > 0);

  const int n8 = (width + 7) & ~7;
  DECLARE_ALIGNED(16, uint16_t, sA_buf[RESTORATION_PROC_UNIT_SIZE]);
  DECLARE_ALIGNED(16, uint16_t, tA_buf[RESTORATION_PROC_UNIT_SIZE]);
  DECLARE_ALIGNED(16, int32_t, sB_buf[RESTORATION_PROC_UNIT_SIZE]);
  DECLARE_ALIGNED(16, int32_t, tB_buf[RESTORATION_PROC_UNIT_SIZE]);

  // Precompute S = S3(0) and T = S3(-1) + S3(0) + LR(0).
  {
    const uint16_t *am_row = A - buf_stride;
    const uint16_t *a0_row = A;
    const int32_t *bm_row = B - buf_stride;
    const int32_t *b0_row = B;
    uint16x8_t am0 = vld1q_u16(am_row - 1);
    uint16x8_t a0 = vld1q_u16(a0_row - 1);
    int32x4_t bm0 = vld1q_s32(bm_row - 1);
    int32x4_t b0 = vld1q_s32(b0_row - 1);
    int k = 0;
    do {
      const uint16x8_t am1 = vld1q_u16(am_row + 7);
      const uint16x8_t a1 = vld1q_u16(a0_row + 7);
      uint16x8_t s3a_m1, lr_unused, s3a_0, lra_0;
      calc_s3_lr_u16(am0, am1, &s3a_m1, &lr_unused);
      calc_s3_lr_u16(a0, a1, &s3a_0, &lra_0);
      vst1q_u16(sA_buf + k, s3a_0);
      vst1q_u16(tA_buf + k, vaddq_u16(vaddq_u16(s3a_m1, s3a_0), lra_0));
      am0 = am1;
      a0 = a1;
      am_row += 8;
      a0_row += 8;

      const int32x4_t bm1 = vld1q_s32(bm_row + 3);
      const int32x4_t bm2 = vld1q_s32(bm_row + 7);
      const int32x4_t b1 = vld1q_s32(b0_row + 3);
      const int32x4_t b2 = vld1q_s32(b0_row + 7);
      int32x4_t s3b_m0, s3b_m1, lrb_unused, s3b_0, s3b_1, lrb_0, lrb_1;
      calc_s3_lr_s32(bm0, bm1, &s3b_m0, &lrb_unused);
      calc_s3_lr_s32(bm1, bm2, &s3b_m1, &lrb_unused);
      calc_s3_lr_s32(b0, b1, &s3b_0, &lrb_0);
      calc_s3_lr_s32(b1, b2, &s3b_1, &lrb_1);
      vst1q_s32(sB_buf + k, s3b_0);
      vst1q_s32(sB_buf + k + 4, s3b_1);
      vst1q_s32(tB_buf + k, vaddq_s32(vaddq_s32(s3b_m0, s3b_0), lrb_0));
      vst1q_s32(tB_buf + k + 4, vaddq_s32(vaddq_s32(s3b_m1, s3b_1), lrb_1));
      bm0 = bm2;
      b0 = b2;
      bm_row += 8;
      b0_row += 8;
      k += 8;
    } while (k != n8);
  }

  int r = 0;
  do {
    const uint16_t *a_row = A + (r + 1) * buf_stride;
    const int32_t *b_row = B + (r + 1) * buf_stride;
    const int16_t *src_row = src + r * src_stride;
    int32_t *dst_row = dst + r * dst_stride;

    uint16x8_t a0 = vld1q_u16(a_row - 1);
    int32x4_t b0 = vld1q_s32(b_row - 1);
    int k = 0;
    do {
      const uint16x8_t a1 = vld1q_u16(a_row + 7);
      uint16x8_t s3a_n, lra_n;
      calc_s3_lr_u16(a0, a1, &s3a_n, &lra_n);
      a0 = a1;
      a_row += 8;

      const int32x4_t b1 = vld1q_s32(b_row + 3);
      const int32x4_t b2 = vld1q_s32(b_row + 7);
      int32x4_t s3b_n0, lrb_n0, s3b_n1, lrb_n1;
      calc_s3_lr_s32(b0, b1, &s3b_n0, &lrb_n0);
      calc_s3_lr_s32(b1, b2, &s3b_n1, &lrb_n1);
      b0 = b2;
      b_row += 8;

      const uint16x8_t s_a = vld1q_u16(sA_buf + k);
      const uint16x8_t t_a = vld1q_u16(tA_buf + k);
      // Max a_sum <= 32 * 256 = 8192 <= 32767 (fits in int16_t).
      const int16x8_t a_sum = vreinterpretq_s16_u16(vaddq_u16(t_a, s3a_n));
      const int16x8_t s0 = vld1q_s16(src_row + k);

      const int32x4_t s_b0 = vld1q_s32(sB_buf + k);
      const int32x4_t s_b1 = vld1q_s32(sB_buf + k + 4);
      const int32x4_t t_b0 = vld1q_s32(tB_buf + k);
      const int32x4_t t_b1 = vld1q_s32(tB_buf + k + 4);

      int32x4_t res0 = vaddq_s32(t_b0, s3b_n0);
      int32x4_t res1 = vaddq_s32(t_b1, s3b_n1);
      res0 = vmlal_s16(res0, vget_low_s16(s0), vget_low_s16(a_sum));
      res1 = vmlal_s16(res1, vget_high_s16(s0), vget_high_s16(a_sum));
      res0 = vrshrq_n_s32(res0, SGRPROJ_SGR_BITS + NB_EVEN - SGRPROJ_RST_BITS);
      res1 = vrshrq_n_s32(res1, SGRPROJ_SGR_BITS + NB_EVEN - SGRPROJ_RST_BITS);
      if (k + 8 <= width) {
        vst1q_s32(dst_row + k, res0);
        vst1q_s32(dst_row + k + 4, res1);
      } else {
        store_s32_tail(dst_row + k, res0, res1, width - k);
      }

      vst1q_u16(tA_buf + k, vaddq_u16(vaddq_u16(s_a, s3a_n), lra_n));
      vst1q_u16(sA_buf + k, s3a_n);
      vst1q_s32(tB_buf + k, vaddq_s32(vaddq_s32(s_b0, s3b_n0), lrb_n0));
      vst1q_s32(tB_buf + k + 4, vaddq_s32(vaddq_s32(s_b1, s3b_n1), lrb_n1));
      vst1q_s32(sB_buf + k, s3b_n0);
      vst1q_s32(sB_buf + k + 4, s3b_n1);
      k += 8;
    } while (k != n8);

    ++r;
  } while (r != height);
}

// Scratch layout within SGRPROJ_SGR_BUF_ELTS (N = RESTORATION_PROC_UNIT_PELS):
// [0, 3 * N) int32_t for restoration_*_internal(), followed by uint16_t
// dgd16_[N].
#define SGR_NEON_INTERNAL_BUF_ELTS (3 * RESTORATION_PROC_UNIT_PELS)
static_assert(SGR_NEON_INTERNAL_BUF_ELTS * sizeof(int32_t) +
                      RESTORATION_PROC_UNIT_PELS * sizeof(uint16_t) <=
                  SGRPROJ_SGR_BUF_ELTS * sizeof(int32_t),
              "SGR scratch buffer is too small.");

static inline void restoration_fast_internal(uint16_t *dgd16, int width,
                                             int height, int dgd_stride,
                                             int32_t *dst, int dst_stride,
                                             int bit_depth, int sgr_params_idx,
                                             int radius_idx, int32_t *buf) {
  const sgr_params_type *const params = &av1_sgr_params[sgr_params_idx];
  const int r = params->r[radius_idx];
  const int width_ext = width + 2 * SGRPROJ_BORDER_HORZ;
  const int height_ext = height + 2 * SGRPROJ_BORDER_VERT;
  const int buf_stride = ((width_ext + 3) & ~3) + 16;

  static_assert(2 * RESTORATION_PROC_UNIT_PELS * sizeof(int32_t) +
                        RESTORATION_PROC_UNIT_PELS * sizeof(uint16_t) <=
                    SGR_NEON_INTERNAL_BUF_ELTS * sizeof(int32_t),
                "Scratch buffer is too small. Resize the buffer.");
  assert(buf != NULL);

  int32_t *square_sum_buf = buf;
  int32_t *sum_buf = square_sum_buf + RESTORATION_PROC_UNIT_PELS;
  uint16_t *tmp16_buf = (uint16_t *)(sum_buf + RESTORATION_PROC_UNIT_PELS);

  assert(r <= MAX_RADIUS && "Need MAX_RADIUS >= r");
  assert(r <= SGRPROJ_BORDER_VERT - 1 && r <= SGRPROJ_BORDER_HORZ - 1 &&
         "Need SGRPROJ_BORDER_* >= r+1");

  assert(radius_idx == 0);
  assert(r == 2);

  // input(dgd16) is 16bit.
  // sum of pixels 1st stage output will be in 16bit(tmp16_buf). End output is
  // kept in 32bit [sum_buf]. sum of squares output is kept in 32bit
  // buffer(square_sum_buf).
  boxsum2((int16_t *)(dgd16 - dgd_stride * SGRPROJ_BORDER_VERT -
                      SGRPROJ_BORDER_HORZ),
          dgd_stride, (int16_t *)tmp16_buf, sum_buf, square_sum_buf, buf_stride,
          width_ext, height_ext);

  square_sum_buf += SGRPROJ_BORDER_VERT * buf_stride + SGRPROJ_BORDER_HORZ;
  sum_buf += SGRPROJ_BORDER_VERT * buf_stride + SGRPROJ_BORDER_HORZ;
  tmp16_buf += SGRPROJ_BORDER_VERT * buf_stride + SGRPROJ_BORDER_HORZ;

  // Calculation of a, b. a output is in 16bit tmp_buf which is in range of
  // [1, 256] for all bit depths. b output is kept in 32bit buffer.

#if CONFIG_AV1_HIGHBITDEPTH
  if (bit_depth > 8) {
    calc_ab_fast_internal_hbd(
        (square_sum_buf - buf_stride - 1), (tmp16_buf - buf_stride - 1),
        (sum_buf - buf_stride - 1), buf_stride * 2, width + 2, height + 2,
        bit_depth, r, params->s[radius_idx], 2);
  } else {
    calc_ab_fast_internal_lbd(
        (square_sum_buf - buf_stride - 1), (tmp16_buf - buf_stride - 1),
        (sum_buf - buf_stride - 1), buf_stride * 2, width + 2, height + 2, r,
        params->s[radius_idx], 2);
  }
#else
  (void)bit_depth;
  calc_ab_fast_internal_lbd((square_sum_buf - buf_stride - 1),
                            (tmp16_buf - buf_stride - 1),
                            (sum_buf - buf_stride - 1), buf_stride * 2,
                            width + 2, height + 2, r, params->s[radius_idx], 2);
#endif
  final_filter_fast_internal(tmp16_buf, sum_buf, buf_stride, (int16_t *)dgd16,
                             dgd_stride, dst, dst_stride, width, height);
}

static inline void restoration_internal(uint16_t *dgd16, int width, int height,
                                        int dgd_stride, int32_t *dst,
                                        int dst_stride, int bit_depth,
                                        int sgr_params_idx, int radius_idx,
                                        int32_t *buf) {
  const sgr_params_type *const params = &av1_sgr_params[sgr_params_idx];
  const int r = params->r[radius_idx];
  const int width_ext = width + 2 * SGRPROJ_BORDER_HORZ;
  const int height_ext = height + 2 * SGRPROJ_BORDER_VERT;
  const int buf_stride = ((width_ext + 3) & ~3) + 16;

  static_assert(2 * RESTORATION_PROC_UNIT_PELS * sizeof(int32_t) +
                        2 * RESTORATION_PROC_UNIT_PELS * sizeof(uint16_t) <=
                    SGR_NEON_INTERNAL_BUF_ELTS * sizeof(int32_t),
                "Scratch buffer is too small. Resize the buffer.");
  assert(buf != NULL);

  int32_t *square_sum_buf = buf;
  int32_t *B = square_sum_buf + RESTORATION_PROC_UNIT_PELS;
  uint16_t *A16 = (uint16_t *)(B + RESTORATION_PROC_UNIT_PELS);
  uint16_t *sum_buf = A16 + RESTORATION_PROC_UNIT_PELS;

  assert(r <= MAX_RADIUS && "Need MAX_RADIUS >= r");
  assert(r <= SGRPROJ_BORDER_VERT - 1 && r <= SGRPROJ_BORDER_HORZ - 1 &&
         "Need SGRPROJ_BORDER_* >= r+1");

  assert(radius_idx == 1);
  assert(r == 1);

  // input(dgd16) is 16bit.
  // sum of pixels output will be in 16bit(sum_buf).
  // sum of squares output is kept in 32bit buffer(square_sum_buf).
  boxsum1((int16_t *)(dgd16 - dgd_stride * SGRPROJ_BORDER_VERT -
                      SGRPROJ_BORDER_HORZ),
          dgd_stride, sum_buf, square_sum_buf, buf_stride, width_ext,
          height_ext);

  square_sum_buf += SGRPROJ_BORDER_VERT * buf_stride + SGRPROJ_BORDER_HORZ;
  B += SGRPROJ_BORDER_VERT * buf_stride + SGRPROJ_BORDER_HORZ;
  A16 += SGRPROJ_BORDER_VERT * buf_stride + SGRPROJ_BORDER_HORZ;
  sum_buf += SGRPROJ_BORDER_VERT * buf_stride + SGRPROJ_BORDER_HORZ;

#if CONFIG_AV1_HIGHBITDEPTH
  // Calculation of a, b. a output is in 16bit tmp_buf which is in range of
  // [1, 256] for all bit depths. b output is kept in 32bit buffer.
  if (bit_depth > 8) {
    calc_ab_internal_hbd((square_sum_buf - buf_stride - 1),
                         (A16 - buf_stride - 1), (sum_buf - buf_stride - 1),
                         (B - buf_stride - 1), buf_stride, width + 2,
                         height + 2, bit_depth, r, params->s[radius_idx], 1);
  } else {
    calc_ab_internal_lbd((square_sum_buf - buf_stride - 1),
                         (A16 - buf_stride - 1), (sum_buf - buf_stride - 1),
                         (B - buf_stride - 1), buf_stride, width + 2,
                         height + 2, r, params->s[radius_idx], 1);
  }
#else
  (void)bit_depth;
  calc_ab_internal_lbd((square_sum_buf - buf_stride - 1),
                       (A16 - buf_stride - 1), (sum_buf - buf_stride - 1),
                       (B - buf_stride - 1), buf_stride, width + 2, height + 2,
                       r, params->s[radius_idx], 1);
#endif
  final_filter_internal(A16, B, buf_stride, (int16_t *)dgd16, dgd_stride, dst,
                        dst_stride, width, height);
}

static inline void src_convert_u8_to_u16(const uint8_t *src,
                                         const int src_stride, uint16_t *dst,
                                         const int dst_stride, const int width,
                                         const int height) {
  const uint8_t *src_ptr;
  uint16_t *dst_ptr;
  int h, w, count = 0;

  uint8x8_t t1, t2, t3, t4;
  uint16x8_t s1, s2, s3, s4;
  h = height;
  do {
    src_ptr = src + (count << 2) * src_stride;
    dst_ptr = dst + (count << 2) * dst_stride;
    w = width;
    if (w >= 7) {
      do {
        load_u8_8x4(src_ptr, src_stride, &t1, &t2, &t3, &t4);
        s1 = vmovl_u8(t1);
        s2 = vmovl_u8(t2);
        s3 = vmovl_u8(t3);
        s4 = vmovl_u8(t4);
        store_u16_8x4(dst_ptr, dst_stride, s1, s2, s3, s4);

        src_ptr += 8;
        dst_ptr += 8;
        w -= 8;
      } while (w > 7);
    }

    for (int y = 0; y < w; y++) {
      dst_ptr[y] = src_ptr[y];
      dst_ptr[y + 1 * dst_stride] = src_ptr[y + 1 * src_stride];
      dst_ptr[y + 2 * dst_stride] = src_ptr[y + 2 * src_stride];
      dst_ptr[y + 3 * dst_stride] = src_ptr[y + 3 * src_stride];
    }
    count++;
    h -= 4;
  } while (h > 3);

  src_ptr = src + (count << 2) * src_stride;
  dst_ptr = dst + (count << 2) * dst_stride;
  for (int x = 0; x < h; x++) {
    for (int y = 0; y < width; y++) {
      dst_ptr[y + x * dst_stride] = src_ptr[y + x * src_stride];
    }
  }

  // memset uninitialized rows of src buffer as they are needed for the
  // boxsum filter calculation.
  for (int x = height; x < height + 5; x++)
    memset(dst + x * dst_stride, 0, (width + 2) * sizeof(*dst));
}

#if CONFIG_AV1_HIGHBITDEPTH
static inline void src_convert_hbd_copy(const uint16_t *src, int src_stride,
                                        uint16_t *dst, const int dst_stride,
                                        int width, int height) {
  const uint16_t *src_ptr;
  uint16_t *dst_ptr;
  int h, w, count = 0;
  uint16x8_t s1, s2, s3, s4;

  h = height;
  do {
    src_ptr = src + (count << 2) * src_stride;
    dst_ptr = dst + (count << 2) * dst_stride;
    w = width;
    do {
      load_u16_8x4(src_ptr, src_stride, &s1, &s2, &s3, &s4);
      store_u16_8x4(dst_ptr, dst_stride, s1, s2, s3, s4);
      src_ptr += 8;
      dst_ptr += 8;
      w -= 8;
    } while (w > 7);

    for (int y = 0; y < w; y++) {
      dst_ptr[y] = src_ptr[y];
      dst_ptr[y + 1 * dst_stride] = src_ptr[y + 1 * src_stride];
      dst_ptr[y + 2 * dst_stride] = src_ptr[y + 2 * src_stride];
      dst_ptr[y + 3 * dst_stride] = src_ptr[y + 3 * src_stride];
    }
    count++;
    h -= 4;
  } while (h > 3);

  src_ptr = src + (count << 2) * src_stride;
  dst_ptr = dst + (count << 2) * dst_stride;

  for (int x = 0; x < h; x++) {
    memcpy((dst_ptr + x * dst_stride), (src_ptr + x * src_stride),
           sizeof(uint16_t) * width);
  }
  // memset uninitialized rows of src buffer as they are needed for the
  // boxsum filter calculation.
  for (int x = height; x < height + 5; x++)
    memset(dst + x * dst_stride, 0, (width + 2) * sizeof(*dst));
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

int av1_selfguided_restoration_neon(const uint8_t *dat8, int width, int height,
                                    int stride, int32_t *flt0, int32_t *flt1,
                                    int flt_stride, int sgr_params_idx,
                                    int bit_depth, int highbd,
                                    int32_t *sgr_buf) {
  const sgr_params_type *const params = &av1_sgr_params[sgr_params_idx];
  assert(!(params->r[0] == 0 && params->r[1] == 0));
  assert(sgr_buf != NULL);
  assert(((uintptr_t)sgr_buf & (SGRPROJ_SGR_BUF_ALIGN - 1)) == 0);

  uint16_t *dgd16_ = (uint16_t *)(sgr_buf + SGR_NEON_INTERNAL_BUF_ELTS);
  const int dgd16_stride = width + 2 * SGRPROJ_BORDER_HORZ;
  uint16_t *dgd16 =
      dgd16_ + dgd16_stride * SGRPROJ_BORDER_VERT + SGRPROJ_BORDER_HORZ;
  const int width_ext = width + 2 * SGRPROJ_BORDER_HORZ;
  const int height_ext = height + 2 * SGRPROJ_BORDER_VERT;
  const int dgd_stride = stride;

#if CONFIG_AV1_HIGHBITDEPTH
  if (highbd) {
    const uint16_t *dgd16_tmp = CONVERT_TO_SHORTPTR(dat8);
    src_convert_hbd_copy(
        dgd16_tmp - SGRPROJ_BORDER_VERT * dgd_stride - SGRPROJ_BORDER_HORZ,
        dgd_stride,
        dgd16 - SGRPROJ_BORDER_VERT * dgd16_stride - SGRPROJ_BORDER_HORZ,
        dgd16_stride, width_ext, height_ext);
  } else {
    src_convert_u8_to_u16(
        dat8 - SGRPROJ_BORDER_VERT * dgd_stride - SGRPROJ_BORDER_HORZ,
        dgd_stride,
        dgd16 - SGRPROJ_BORDER_VERT * dgd16_stride - SGRPROJ_BORDER_HORZ,
        dgd16_stride, width_ext, height_ext);
  }
#else
  (void)highbd;
  src_convert_u8_to_u16(
      dat8 - SGRPROJ_BORDER_VERT * dgd_stride - SGRPROJ_BORDER_HORZ, dgd_stride,
      dgd16 - SGRPROJ_BORDER_VERT * dgd16_stride - SGRPROJ_BORDER_HORZ,
      dgd16_stride, width_ext, height_ext);
#endif

  if (params->r[0] > 0) {
    restoration_fast_internal(dgd16, width, height, dgd16_stride, flt0,
                              flt_stride, bit_depth, sgr_params_idx, 0,
                              sgr_buf);
  }
  if (params->r[1] > 0) {
    restoration_internal(dgd16, width, height, dgd16_stride, flt1, flt_stride,
                         bit_depth, sgr_params_idx, 1, sgr_buf);
  }
  return 0;
}

int av1_apply_selfguided_restoration_neon(const uint8_t *dat8, int width,
                                          int height, int stride, int eps,
                                          const int *xqd, uint8_t *dst8,
                                          int dst_stride, int32_t *tmpbuf,
                                          int bit_depth, int highbd) {
  assert(tmpbuf != NULL);
  int32_t *flt0 = tmpbuf;
  int32_t *flt1 = flt0 + RESTORATION_UNITPELS_MAX;
  int32_t *sgr_buf = tmpbuf + SGRPROJ_SGR_BUF_OFFSET;
  assert(width * height <= RESTORATION_UNITPELS_MAX);
  assert(((uintptr_t)sgr_buf & (SGRPROJ_SGR_BUF_ALIGN - 1)) == 0);
  uint16_t *dgd16_ = (uint16_t *)(sgr_buf + SGR_NEON_INTERNAL_BUF_ELTS);
  const int dgd16_stride = width + 2 * SGRPROJ_BORDER_HORZ;
  uint16_t *dgd16 =
      dgd16_ + dgd16_stride * SGRPROJ_BORDER_VERT + SGRPROJ_BORDER_HORZ;
  const int width_ext = width + 2 * SGRPROJ_BORDER_HORZ;
  const int height_ext = height + 2 * SGRPROJ_BORDER_VERT;
  const int dgd_stride = stride;
  const sgr_params_type *const params = &av1_sgr_params[eps];
  int xq[2];

  assert(!(params->r[0] == 0 && params->r[1] == 0));

#if CONFIG_AV1_HIGHBITDEPTH
  if (highbd) {
    const uint16_t *dgd16_tmp = CONVERT_TO_SHORTPTR(dat8);
    src_convert_hbd_copy(
        dgd16_tmp - SGRPROJ_BORDER_VERT * dgd_stride - SGRPROJ_BORDER_HORZ,
        dgd_stride,
        dgd16 - SGRPROJ_BORDER_VERT * dgd16_stride - SGRPROJ_BORDER_HORZ,
        dgd16_stride, width_ext, height_ext);
  } else {
    src_convert_u8_to_u16(
        dat8 - SGRPROJ_BORDER_VERT * dgd_stride - SGRPROJ_BORDER_HORZ,
        dgd_stride,
        dgd16 - SGRPROJ_BORDER_VERT * dgd16_stride - SGRPROJ_BORDER_HORZ,
        dgd16_stride, width_ext, height_ext);
  }
#else
  (void)highbd;
  src_convert_u8_to_u16(
      dat8 - SGRPROJ_BORDER_VERT * dgd_stride - SGRPROJ_BORDER_HORZ, dgd_stride,
      dgd16 - SGRPROJ_BORDER_VERT * dgd16_stride - SGRPROJ_BORDER_HORZ,
      dgd16_stride, width_ext, height_ext);
#endif
  if (params->r[0] > 0) {
    restoration_fast_internal(dgd16, width, height, dgd16_stride, flt0, width,
                              bit_depth, eps, 0, sgr_buf);
  }
  if (params->r[1] > 0) {
    restoration_internal(dgd16, width, height, dgd16_stride, flt1, width,
                         bit_depth, eps, 1, sgr_buf);
  }

  av1_decode_xq(xqd, xq, params);

  {
    int16_t *src_ptr;
    uint8_t *dst_ptr;
#if CONFIG_AV1_HIGHBITDEPTH
    uint16_t *dst16 = CONVERT_TO_SHORTPTR(dst8);
    uint16_t *dst16_ptr;
#endif
    int16x4_t d0, d4;
    int16x8_t r0, s0;
    uint16x8_t r4;
    int32x4_t u0, u4, v0, v4, f00, f10;
    uint8x8_t t0;
    int count = 0, w = width, h = height, rc = 0;

    const int32x4_t xq0_vec = vdupq_n_s32(xq[0]);
    const int32x4_t xq1_vec = vdupq_n_s32(xq[1]);
    const int16x8_t zero = vdupq_n_s16(0);
    const uint16x8_t max = vdupq_n_u16((1 << bit_depth) - 1);
    src_ptr = (int16_t *)dgd16;
    do {
      w = width;
      count = 0;
      dst_ptr = dst8 + rc * dst_stride;
#if CONFIG_AV1_HIGHBITDEPTH
      dst16_ptr = dst16 + rc * dst_stride;
#endif
      do {
        s0 = vld1q_s16(src_ptr + count);

        u0 = vshll_n_s16(vget_low_s16(s0), SGRPROJ_RST_BITS);
        u4 = vshll_n_s16(vget_high_s16(s0), SGRPROJ_RST_BITS);

        v0 = vshlq_n_s32(u0, SGRPROJ_PRJ_BITS);
        v4 = vshlq_n_s32(u4, SGRPROJ_PRJ_BITS);

        if (params->r[0] > 0) {
          f00 = vld1q_s32(flt0 + count);
          f10 = vld1q_s32(flt0 + count + 4);

          f00 = vsubq_s32(f00, u0);
          f10 = vsubq_s32(f10, u4);

          v0 = vmlaq_s32(v0, xq0_vec, f00);
          v4 = vmlaq_s32(v4, xq0_vec, f10);
        }

        if (params->r[1] > 0) {
          f00 = vld1q_s32(flt1 + count);
          f10 = vld1q_s32(flt1 + count + 4);

          f00 = vsubq_s32(f00, u0);
          f10 = vsubq_s32(f10, u4);

          v0 = vmlaq_s32(v0, xq1_vec, f00);
          v4 = vmlaq_s32(v4, xq1_vec, f10);
        }

        d0 = vqrshrn_n_s32(v0, SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);
        d4 = vqrshrn_n_s32(v4, SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);

        r0 = vcombine_s16(d0, d4);

        r4 = vreinterpretq_u16_s16(vmaxq_s16(r0, zero));

#if CONFIG_AV1_HIGHBITDEPTH
        if (highbd) {
          r4 = vminq_u16(r4, max);
          vst1q_u16(dst16_ptr, r4);
          dst16_ptr += 8;
        } else {
          t0 = vqmovn_u16(r4);
          vst1_u8(dst_ptr, t0);
          dst_ptr += 8;
        }
#else
        (void)max;
        t0 = vqmovn_u16(r4);
        vst1_u8(dst_ptr, t0);
        dst_ptr += 8;
#endif
        w -= 8;
        count += 8;
      } while (w > 0);

      src_ptr += dgd16_stride;
      flt1 += width;
      flt0 += width;
      rc++;
      h--;
    } while (h > 0);
  }
  return 0;
}
