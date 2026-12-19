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

#include <arm_neon.h>
#include <assert.h>
#include <stddef.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/sum_neon.h"
#include "aom_ports/bitops.h"
#include "av1/common/cdef_block.h"

void cdef_copy_rect8_8bit_to_16bit_neon(uint16_t *dst, int dstride,
                                        const uint8_t *src, int sstride,
                                        int width, int height) {
  do {
    const uint8_t *src_ptr = src;
    uint16_t *dst_ptr = dst;

    int w = 0;
    while (width - w >= 16) {
      uint8x16_t row = vld1q_u8(src_ptr + w);
      uint8x16x2_t row_u16 = { { row, vdupq_n_u8(0) } };
      vst2q_u8((uint8_t *)(dst_ptr + w), row_u16);

      w += 16;
    }
    if (width - w >= 8) {
      uint8x8_t row = vld1_u8(src_ptr + w);
      vst1q_u16(dst_ptr + w, vmovl_u8(row));
      w += 8;
    }
    if (width - w == 4) {
      for (int i = w; i < w + 4; i++) {
        dst_ptr[i] = src_ptr[i];
      }
    }

    src += sstride;
    dst += dstride;
  } while (--height != 0);
}

#if CONFIG_AV1_HIGHBITDEPTH
void cdef_copy_rect8_16bit_to_16bit_neon(uint16_t *dst, int dstride,
                                         const uint16_t *src, int sstride,
                                         int width, int height) {
  do {
    const uint16_t *src_ptr = src;
    uint16_t *dst_ptr = dst;

    int w = 0;
    while (width - w >= 8) {
      uint16x8_t row = vld1q_u16(src_ptr + w);
      vst1q_u16(dst_ptr + w, row);

      w += 8;
    }
    if (width - w == 4) {
      uint16x4_t row = vld1_u16(src_ptr + w);
      vst1_u16(dst_ptr + w, row);
    }

    src += sstride;
    dst += dstride;
  } while (--height != 0);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

// partial A is a 16-bit vector of the form:
// [x8 x7 x6 x5 x4 x3 x2 x1] and partial B has the form:
// [0  y1 y2 y3 y4 y5 y6 y7].
// This function computes (x1^2+y1^2)*C1 + (x2^2+y2^2)*C2 + ...
// (x7^2+y2^7)*C7 + (x8^2+0^2)*C8 where the C1..C8 constants are in const1
// and const2.
static inline uint32x4_t fold_mul_and_sum_neon(int16x8_t partiala,
                                               int16x8_t partialb,
                                               uint32x4_t const1,
                                               uint32x4_t const2) {
#if AOM_ARCH_AARCH64
  // Reverse lanes 0..6 and zero lane 7 (callers guarantee partialb[7] == 0).
  const int16x8_t zero = vdupq_n_s16(0);
  partialb = vrev64q_s16(partialb);
  partialb = vextq_s16(partialb, partialb, 4);
  partialb = vextq_s16(partialb, zero, 1);
#else
  // Reverse partial B.
  // pattern = { 12 13 10 11 8 9 6 7 4 5 2 3 0 1 14 15 }.
  uint8x16_t pattern = vreinterpretq_u8_u64(
      vcombine_u64(vcreate_u64((uint64_t)0x07060908 << 32 | 0x0b0a0d0c),
                   vcreate_u64((uint64_t)0x0f0e0100 << 32 | 0x03020504)));
  int8x8x2_t p = { { vget_low_s8(vreinterpretq_s8_s16(partialb)),
                     vget_high_s8(vreinterpretq_s8_s16(partialb)) } };
  int8x8_t shuffle_hi = vtbl2_s8(p, vget_high_s8(vreinterpretq_s8_u8(pattern)));
  int8x8_t shuffle_lo = vtbl2_s8(p, vget_low_s8(vreinterpretq_s8_u8(pattern)));
  partialb = vreinterpretq_s16_s8(vcombine_s8(shuffle_lo, shuffle_hi));
#endif

  // Square and add the corresponding x and y values.
  int32x4_t cost_lo = vmull_s16(vget_low_s16(partiala), vget_low_s16(partiala));
  cost_lo = vmlal_s16(cost_lo, vget_low_s16(partialb), vget_low_s16(partialb));
  int32x4_t cost_hi =
      vmull_s16(vget_high_s16(partiala), vget_high_s16(partiala));
  cost_hi =
      vmlal_s16(cost_hi, vget_high_s16(partialb), vget_high_s16(partialb));

  // Multiply by constant.
  uint32x4_t cost = vmulq_u32(vreinterpretq_u32_s32(cost_lo), const1);
  cost = vmlaq_u32(cost, vreinterpretq_u32_s32(cost_hi), const2);
  return cost;
}

#if AOM_ARCH_AARCH64
// Compute directions 1/3/5/7 by packing shifted row-pair sums (rows0..rows3)
// into partial[0..10] and folding symmetric products with const_d13 and 105.
static inline uint32x4_t fold_mul_and_sum_dir13_neon(
    int16x8_t rows0, int16x8_t rows1, int16x8_t rows2, int16x8_t rows3,
    uint32x4_t const_d13, int16x8_t zero) {
  const int16x8_t partiala = vaddq_s16(
      vaddq_s16(rows0, vextq_s16(zero, rows1, 7)),
      vaddq_s16(vextq_s16(zero, rows2, 6), vextq_s16(zero, rows3, 5)));

  int16x8_t partialb =
      vaddq_s16(vextq_s16(rows1, zero, 7), vextq_s16(rows2, zero, 6));
  partialb = vaddq_s16(partialb, vextq_s16(rows3, zero, 5));

  // partialb[0..2] holds partial[8..10]; reverse into [partial[10], partial[9],
  // partial[8], 0] to pair with partiala[0..3] = [partial[0..3]].
  const int16x4_t partialb_rev =
      vext_s16(vrev64_s16(vget_low_s16(partialb)), vget_low_s16(zero), 1);

  int32x4_t sq_lo = vmull_s16(vget_low_s16(partiala), vget_low_s16(partiala));
  sq_lo = vmlal_s16(sq_lo, partialb_rev, partialb_rev);
  const int32x4_t sq_hi = vmull_high_s16(partiala, partiala);

  uint32x4_t cost = vmulq_u32(vreinterpretq_u32_s32(sq_lo), const_d13);
  return vmlaq_n_u32(cost, vreinterpretq_u32_s32(sq_hi), 105);
}
#endif  // AOM_ARCH_AARCH64

// This function computes the cost along directions 4, 5, 6, 7. (4 is diagonal
// down-right, 6 is vertical).
//
// For each direction the lines are shifted so that we can perform a
// basic sum on each vector element. For example, direction 5 is "south by
// southeast", so we need to add the pixels along each line i below:
//
// 0  1 2 3 4 5 6 7
// 0  1 2 3 4 5 6 7
// 8  0 1 2 3 4 5 6
// 8  0 1 2 3 4 5 6
// 9  8 0 1 2 3 4 5
// 9  8 0 1 2 3 4 5
// 10 9 8 0 1 2 3 4
// 10 9 8 0 1 2 3 4
//
// For this to fit nicely in vectors, the lines need to be shifted like so:
//        0 1 2 3 4 5 6 7
//        0 1 2 3 4 5 6 7
//      8 0 1 2 3 4 5 6
//      8 0 1 2 3 4 5 6
//    9 8 0 1 2 3 4 5
//    9 8 0 1 2 3 4 5
// 10 9 8 0 1 2 3 4
// 10 9 8 0 1 2 3 4
//
// In this configuration we can now perform SIMD additions to get the cost
// along direction 5. Since this won't fit into a single 128-bit vector, we use
// two of them to compute each half of the new configuration, and pad the empty
// spaces with zeros. Similar shifting is done for other directions, except
// direction 6 which is straightforward as it's the vertical direction.
#if AOM_ARCH_AARCH64
static inline uint32x4_t compute_vert_directions_neon(const int16x8_t lines[8],
                                                      uint32x4_t const_d13,
                                                      uint32x4_t const0,
                                                      uint32x4_t const1,
                                                      int16x8_t zero) {
  uint32x4_t costs[4];

  // Pairwise vertical sums for directions 5, 6, 7.
  const int16x8_t t01 = vaddq_s16(lines[0], lines[1]);
  const int16x8_t t23 = vaddq_s16(lines[2], lines[3]);
  const int16x8_t t45 = vaddq_s16(lines[4], lines[5]);
  const int16x8_t t67 = vaddq_s16(lines[6], lines[7]);
  const int16x8_t partial6 =
      vaddq_s16(vaddq_s16(t01, t23), vaddq_s16(t45, t67));

  int32x4_t partial6_s32 =
      vmull_s16(vget_low_s16(partial6), vget_low_s16(partial6));
  partial6_s32 = vmlal_high_s16(partial6_s32, partial6, partial6);

  costs[1] = fold_mul_and_sum_dir13_neon(t67, t45, t23, t01, const_d13, zero);
  costs[2] = vmulq_n_u32(vreinterpretq_u32_s32(partial6_s32), 105);
  costs[3] = fold_mul_and_sum_dir13_neon(t01, t23, t45, t67, const_d13, zero);

  // Direction 4 (45-degree down-right): pair, quad, and 8-line diagonal
  // shift-and-add tree yielding partial[4][0..14] with partial4b[7] == 0.
  const int16x8_t p76a = vaddq_s16(lines[7], vextq_s16(zero, lines[6], 7));
  const int16x8_t p54a = vaddq_s16(lines[5], vextq_s16(zero, lines[4], 7));
  const int16x8_t p32a = vaddq_s16(lines[3], vextq_s16(zero, lines[2], 7));
  const int16x8_t p10a = vaddq_s16(lines[1], vextq_s16(zero, lines[0], 7));

  const int16x8_t p76b = vextq_s16(lines[6], zero, 7);
  const int16x8_t p54b = vextq_s16(lines[4], zero, 7);
  const int16x8_t p32b = vextq_s16(lines[2], zero, 7);
  const int16x8_t p10b = vextq_s16(lines[0], zero, 7);

  const int16x8_t p74a = vaddq_s16(p76a, vextq_s16(zero, p54a, 6));
  const int16x8_t p74b = vaddq_s16(p76b, vextq_s16(p54a, p54b, 6));
  const int16x8_t p30a = vaddq_s16(p32a, vextq_s16(zero, p10a, 6));
  const int16x8_t p30b = vaddq_s16(p32b, vextq_s16(p10a, p10b, 6));

  const int16x8_t partial4a = vaddq_s16(p74a, vextq_s16(zero, p30a, 4));
  const int16x8_t partial4b = vaddq_s16(p74b, vextq_s16(p30a, p30b, 4));

  costs[0] = fold_mul_and_sum_neon(partial4a, partial4b, const0, const1);
  return horizontal_add_4d_u32x4(costs);
}
#else
static inline uint32x4_t compute_vert_directions_neon(const int16x8_t lines[8],
                                                      uint32_t cost[4]) {
  const int16x8_t zero = vdupq_n_s16(0);

  // Partial sums for lines 0 and 1.
  int16x8_t partial4a = vextq_s16(zero, lines[0], 1);
  partial4a = vaddq_s16(partial4a, vextq_s16(zero, lines[1], 2));
  int16x8_t partial4b = vextq_s16(lines[0], zero, 1);
  partial4b = vaddq_s16(partial4b, vextq_s16(lines[1], zero, 2));
  int16x8_t tmp = vaddq_s16(lines[0], lines[1]);
  int16x8_t partial5a = vextq_s16(zero, tmp, 3);
  int16x8_t partial5b = vextq_s16(tmp, zero, 3);
  int16x8_t partial7a = vextq_s16(zero, tmp, 6);
  int16x8_t partial7b = vextq_s16(tmp, zero, 6);
  int16x8_t partial6 = tmp;

  // Partial sums for lines 2 and 3.
  partial4a = vaddq_s16(partial4a, vextq_s16(zero, lines[2], 3));
  partial4a = vaddq_s16(partial4a, vextq_s16(zero, lines[3], 4));
  partial4b = vaddq_s16(partial4b, vextq_s16(lines[2], zero, 3));
  partial4b = vaddq_s16(partial4b, vextq_s16(lines[3], zero, 4));
  tmp = vaddq_s16(lines[2], lines[3]);
  partial5a = vaddq_s16(partial5a, vextq_s16(zero, tmp, 4));
  partial5b = vaddq_s16(partial5b, vextq_s16(tmp, zero, 4));
  partial7a = vaddq_s16(partial7a, vextq_s16(zero, tmp, 5));
  partial7b = vaddq_s16(partial7b, vextq_s16(tmp, zero, 5));
  partial6 = vaddq_s16(partial6, tmp);

  // Partial sums for lines 4 and 5.
  partial4a = vaddq_s16(partial4a, vextq_s16(zero, lines[4], 5));
  partial4a = vaddq_s16(partial4a, vextq_s16(zero, lines[5], 6));
  partial4b = vaddq_s16(partial4b, vextq_s16(lines[4], zero, 5));
  partial4b = vaddq_s16(partial4b, vextq_s16(lines[5], zero, 6));
  tmp = vaddq_s16(lines[4], lines[5]);
  partial5a = vaddq_s16(partial5a, vextq_s16(zero, tmp, 5));
  partial5b = vaddq_s16(partial5b, vextq_s16(tmp, zero, 5));
  partial7a = vaddq_s16(partial7a, vextq_s16(zero, tmp, 4));
  partial7b = vaddq_s16(partial7b, vextq_s16(tmp, zero, 4));
  partial6 = vaddq_s16(partial6, tmp);

  // Partial sums for lines 6 and 7.
  partial4a = vaddq_s16(partial4a, vextq_s16(zero, lines[6], 7));
  partial4a = vaddq_s16(partial4a, lines[7]);
  partial4b = vaddq_s16(partial4b, vextq_s16(lines[6], zero, 7));
  tmp = vaddq_s16(lines[6], lines[7]);
  partial5a = vaddq_s16(partial5a, vextq_s16(zero, tmp, 6));
  partial5b = vaddq_s16(partial5b, vextq_s16(tmp, zero, 6));
  partial7a = vaddq_s16(partial7a, vextq_s16(zero, tmp, 3));
  partial7b = vaddq_s16(partial7b, vextq_s16(tmp, zero, 3));
  partial6 = vaddq_s16(partial6, tmp);

  uint32x4_t const0 = vreinterpretq_u32_u64(
      vcombine_u64(vcreate_u64((uint64_t)420 << 32 | 840),
                   vcreate_u64((uint64_t)210 << 32 | 280)));
  uint32x4_t const1 = vreinterpretq_u32_u64(
      vcombine_u64(vcreate_u64((uint64_t)140 << 32 | 168),
                   vcreate_u64((uint64_t)105 << 32 | 120)));
  uint32x4_t const2 = vreinterpretq_u32_u64(
      vcombine_u64(vcreate_u64(0), vcreate_u64((uint64_t)210 << 32 | 420)));
  uint32x4_t const3 = vreinterpretq_u32_u64(
      vcombine_u64(vcreate_u64((uint64_t)105 << 32 | 140),
                   vcreate_u64((uint64_t)105 << 32 | 105)));

  // Compute costs in terms of partial sums.
  int32x4_t partial6_s32 =
      vmull_s16(vget_low_s16(partial6), vget_low_s16(partial6));
  partial6_s32 =
      vmlal_s16(partial6_s32, vget_high_s16(partial6), vget_high_s16(partial6));

  uint32x4_t costs[4];
  costs[0] = fold_mul_and_sum_neon(partial4a, partial4b, const0, const1);
  costs[1] = fold_mul_and_sum_neon(partial5a, partial5b, const2, const3);
  costs[2] = vmulq_n_u32(vreinterpretq_u32_s32(partial6_s32), 105);
  costs[3] = fold_mul_and_sum_neon(partial7a, partial7b, const2, const3);

  costs[0] = horizontal_add_4d_u32x4(costs);
  vst1q_u32(cost, costs[0]);
  return costs[0];
}

static inline uint32x4_t fold_mul_and_sum_pairwise_neon(int16x8_t partiala,
                                                        int16x8_t partialb,
                                                        int16x8_t partialc,
                                                        uint32x4_t const0) {
  // Reverse partial c.
  // pattern = { 10 11 8 9 6 7 4 5 2 3 0 1 12 13 14 15 }.
  uint8x16_t pattern = vreinterpretq_u8_u64(
      vcombine_u64(vcreate_u64((uint64_t)0x05040706 << 32 | 0x09080b0a),
                   vcreate_u64((uint64_t)0x0f0e0d0c << 32 | 0x01000302)));

  int8x8x2_t p = { { vget_low_s8(vreinterpretq_s8_s16(partialc)),
                     vget_high_s8(vreinterpretq_s8_s16(partialc)) } };
  int8x8_t shuffle_hi = vtbl2_s8(p, vget_high_s8(vreinterpretq_s8_u8(pattern)));
  int8x8_t shuffle_lo = vtbl2_s8(p, vget_low_s8(vreinterpretq_s8_u8(pattern)));
  partialc = vreinterpretq_s16_s8(vcombine_s8(shuffle_lo, shuffle_hi));

  int32x4_t partiala_s32 = vpaddlq_s16(partiala);
  int32x4_t partialb_s32 = vpaddlq_s16(partialb);
  int32x4_t partialc_s32 = vpaddlq_s16(partialc);

  partiala_s32 = vmulq_s32(partiala_s32, partiala_s32);
  partialb_s32 = vmulq_s32(partialb_s32, partialb_s32);
  partialc_s32 = vmulq_s32(partialc_s32, partialc_s32);

  partiala_s32 = vaddq_s32(partiala_s32, partialc_s32);

  uint32x4_t cost = vmulq_n_u32(vreinterpretq_u32_s32(partialb_s32), 105);
  cost = vmlaq_u32(cost, vreinterpretq_u32_s32(partiala_s32), const0);
  return cost;
}
#endif  // AOM_ARCH_AARCH64

// This function computes the cost along directions 0, 1, 2, 3. (0 means
// 45-degree up-right, 2 is horizontal).
//
// For direction 1 ("east northeast"), we need to compute the sums along the
// line i below (and symmetrically for direction 3, "east southeast"):
// 0 0 1 1 2 2 3  3
// 1 1 2 2 3 3 4  4
// 2 2 3 3 4 4 5  5
// 3 3 4 4 5 5 6  6
// 4 4 5 5 6 6 7  7
// 5 5 6 6 7 7 8  8
// 6 6 7 7 8 8 9  9
// 7 7 8 8 9 9 10 10
//
// Which means we need the following configuration:
// 0 0 1 1 2 2 3 3
//     1 1 2 2 3 3 4 4
//         2 2 3 3 4 4 5 5
//             3 3 4 4 5 5 6 6
//                 4 4 5 5 6 6 7 7
//                     5 5 6 6 7 7 8 8
//                         6 6 7 7 8 8 9 9
//                             7 7 8 8 9 9 10 10
#if AOM_ARCH_AARCH64
static inline uint32x4_t compute_horiz_directions_neon(const int16x8_t lines[8],
                                                       uint32x4_t const_d13,
                                                       uint32x4_t const0,
                                                       uint32x4_t const1,
                                                       int16x8_t zero) {
  // Pairwise horizontal sums for directions 1, 2, 3.
  const int16x8_t p01 = vpaddq_s16(lines[0], lines[1]);
  const int16x8_t p23 = vpaddq_s16(lines[2], lines[3]);
  const int16x8_t p45 = vpaddq_s16(lines[4], lines[5]);
  const int16x8_t p67 = vpaddq_s16(lines[6], lines[7]);

  // Direction 2 (horizontal).
  const int16x8_t partial2a = vpaddq_s16(p01, p23);
  const int16x8_t partial2b = vpaddq_s16(p45, p67);
  const int16x8_t partial2 = vpaddq_s16(partial2a, partial2b);
  int32x4_t partial2_sq =
      vmull_s16(vget_low_s16(partial2), vget_low_s16(partial2));
  partial2_sq = vmlal_high_s16(partial2_sq, partial2, partial2);

  // Pack non-overlapping row pairs (r0,r4), (r1,r5), (r2,r6), (r3,r7) via
  // vtrn{1,2}q_s64 for fold_mul_and_sum_dir13_neon().
  const int16x8_t q04 = vreinterpretq_s16_s64(
      vtrn1q_s64(vreinterpretq_s64_s16(p01), vreinterpretq_s64_s16(p45)));
  const int16x8_t q15 = vreinterpretq_s16_s64(
      vtrn2q_s64(vreinterpretq_s64_s16(p01), vreinterpretq_s64_s16(p45)));
  const int16x8_t q26 = vreinterpretq_s16_s64(
      vtrn1q_s64(vreinterpretq_s64_s16(p23), vreinterpretq_s64_s16(p67)));
  const int16x8_t q37 = vreinterpretq_s16_s64(
      vtrn2q_s64(vreinterpretq_s64_s16(p23), vreinterpretq_s64_s16(p67)));

  uint32x4_t costs[4];
  costs[1] = fold_mul_and_sum_dir13_neon(q04, q15, q26, q37, const_d13, zero);
  costs[2] = vmulq_n_u32(vreinterpretq_u32_s32(partial2_sq), 105);
  // Swapping halves and reversing (q37..q04) yields reversed partial[3]
  // (symmetric weights).
  costs[3] = fold_mul_and_sum_dir13_neon(
      vextq_s16(q37, q37, 4), vextq_s16(q26, q26, 4), vextq_s16(q15, q15, 4),
      vextq_s16(q04, q04, 4), const_d13, zero);

  // Direction 0 (45-degree up-right): pair, quad, and 8-line diagonal
  // shift-and-add tree yielding partial[0][0..14] with partial0b[7] == 0.
  const int16x8_t p01a = vaddq_s16(lines[0], vextq_s16(zero, lines[1], 7));
  const int16x8_t p23a = vaddq_s16(lines[2], vextq_s16(zero, lines[3], 7));
  const int16x8_t p45a = vaddq_s16(lines[4], vextq_s16(zero, lines[5], 7));
  const int16x8_t p67a = vaddq_s16(lines[6], vextq_s16(zero, lines[7], 7));

  const int16x8_t p01b = vextq_s16(lines[1], zero, 7);
  const int16x8_t p23b = vextq_s16(lines[3], zero, 7);
  const int16x8_t p45b = vextq_s16(lines[5], zero, 7);
  const int16x8_t p67b = vextq_s16(lines[7], zero, 7);

  const int16x8_t p03a = vaddq_s16(p01a, vextq_s16(zero, p23a, 6));
  const int16x8_t p03b = vaddq_s16(p01b, vextq_s16(p23a, p23b, 6));
  const int16x8_t p47a = vaddq_s16(p45a, vextq_s16(zero, p67a, 6));
  const int16x8_t p47b = vaddq_s16(p45b, vextq_s16(p67a, p67b, 6));

  const int16x8_t partial0a = vaddq_s16(p03a, vextq_s16(zero, p47a, 4));
  const int16x8_t partial0b = vaddq_s16(p03b, vextq_s16(p47a, p47b, 4));

  costs[0] = fold_mul_and_sum_neon(partial0a, partial0b, const0, const1);
  return horizontal_add_4d_u32x4(costs);
}
#else
// On 32-bit Arm, directions 1 and 3 need three vectors instead of two, as well
// as some extra pairwise additions.
static uint32x4_t compute_horiz_directions_neon(const int16x8_t lines[8],
                                                uint32_t cost[4]) {
  const int16x8_t zero = vdupq_n_s16(0);

  // Compute diagonal directions (1, 2, 3).
  // Partial sums for lines 0 and 1.
  int16x8_t partial0a = lines[0];
  partial0a = vaddq_s16(partial0a, vextq_s16(zero, lines[1], 7));
  int16x8_t partial0b = vextq_s16(lines[1], zero, 7);
  int16x8_t partial1a = vaddq_s16(lines[0], vextq_s16(zero, lines[1], 6));
  int16x8_t partial1b = vextq_s16(lines[1], zero, 6);
  int16x8_t partial3a = vextq_s16(lines[0], zero, 2);
  partial3a = vaddq_s16(partial3a, vextq_s16(lines[1], zero, 4));
  int16x8_t partial3b = vextq_s16(zero, lines[0], 2);
  partial3b = vaddq_s16(partial3b, vextq_s16(zero, lines[1], 4));

  // Partial sums for lines 2 and 3.
  partial0a = vaddq_s16(partial0a, vextq_s16(zero, lines[2], 6));
  partial0a = vaddq_s16(partial0a, vextq_s16(zero, lines[3], 5));
  partial0b = vaddq_s16(partial0b, vextq_s16(lines[2], zero, 6));
  partial0b = vaddq_s16(partial0b, vextq_s16(lines[3], zero, 5));
  partial1a = vaddq_s16(partial1a, vextq_s16(zero, lines[2], 4));
  partial1a = vaddq_s16(partial1a, vextq_s16(zero, lines[3], 2));
  partial1b = vaddq_s16(partial1b, vextq_s16(lines[2], zero, 4));
  partial1b = vaddq_s16(partial1b, vextq_s16(lines[3], zero, 2));
  partial3a = vaddq_s16(partial3a, vextq_s16(lines[2], zero, 6));
  partial3b = vaddq_s16(partial3b, vextq_s16(zero, lines[2], 6));
  partial3b = vaddq_s16(partial3b, lines[3]);

  // Partial sums for lines 4 and 5.
  partial0a = vaddq_s16(partial0a, vextq_s16(zero, lines[4], 4));
  partial0a = vaddq_s16(partial0a, vextq_s16(zero, lines[5], 3));
  partial0b = vaddq_s16(partial0b, vextq_s16(lines[4], zero, 4));
  partial0b = vaddq_s16(partial0b, vextq_s16(lines[5], zero, 3));
  partial1b = vaddq_s16(partial1b, lines[4]);
  partial1b = vaddq_s16(partial1b, vextq_s16(zero, lines[5], 6));
  int16x8_t partial1c = vextq_s16(lines[5], zero, 6);
  partial3b = vaddq_s16(partial3b, vextq_s16(lines[4], zero, 2));
  partial3b = vaddq_s16(partial3b, vextq_s16(lines[5], zero, 4));
  int16x8_t partial3c = vextq_s16(zero, lines[4], 2);
  partial3c = vaddq_s16(partial3c, vextq_s16(zero, lines[5], 4));

  // Partial sums for lines 6 and 7.
  partial0a = vaddq_s16(partial0a, vextq_s16(zero, lines[6], 2));
  partial0a = vaddq_s16(partial0a, vextq_s16(zero, lines[7], 1));
  partial0b = vaddq_s16(partial0b, vextq_s16(lines[6], zero, 2));
  partial0b = vaddq_s16(partial0b, vextq_s16(lines[7], zero, 1));
  partial1b = vaddq_s16(partial1b, vextq_s16(zero, lines[6], 4));
  partial1b = vaddq_s16(partial1b, vextq_s16(zero, lines[7], 2));
  partial1c = vaddq_s16(partial1c, vextq_s16(lines[6], zero, 4));
  partial1c = vaddq_s16(partial1c, vextq_s16(lines[7], zero, 2));
  partial3b = vaddq_s16(partial3b, vextq_s16(lines[6], zero, 6));
  partial3c = vaddq_s16(partial3c, vextq_s16(zero, lines[6], 6));
  partial3c = vaddq_s16(partial3c, lines[7]);

  // Special case for direction 2 as it's just a sum along each line.
  int16x8_t lines03[4] = { lines[0], lines[1], lines[2], lines[3] };
  int16x8_t lines47[4] = { lines[4], lines[5], lines[6], lines[7] };
  int32x4_t partial2a = horizontal_add_4d_s16x8(lines03);
  int32x4_t partial2b = horizontal_add_4d_s16x8(lines47);

  uint32x4_t partial2a_u32 =
      vreinterpretq_u32_s32(vmulq_s32(partial2a, partial2a));
  uint32x4_t partial2b_u32 =
      vreinterpretq_u32_s32(vmulq_s32(partial2b, partial2b));

  uint32x4_t const0 = vreinterpretq_u32_u64(
      vcombine_u64(vcreate_u64((uint64_t)420 << 32 | 840),
                   vcreate_u64((uint64_t)210 << 32 | 280)));
  uint32x4_t const1 = vreinterpretq_u32_u64(
      vcombine_u64(vcreate_u64((uint64_t)140 << 32 | 168),
                   vcreate_u64((uint64_t)105 << 32 | 120)));
  uint32x4_t const2 = vreinterpretq_u32_u64(
      vcombine_u64(vcreate_u64((uint64_t)210 << 32 | 420),
                   vcreate_u64((uint64_t)105 << 32 | 140)));

  uint32x4_t costs[4];
  costs[0] = fold_mul_and_sum_neon(partial0a, partial0b, const0, const1);
  costs[1] =
      fold_mul_and_sum_pairwise_neon(partial1a, partial1b, partial1c, const2);
  costs[2] = vaddq_u32(partial2a_u32, partial2b_u32);
  costs[2] = vmulq_n_u32(costs[2], 105);
  costs[3] =
      fold_mul_and_sum_pairwise_neon(partial3c, partial3b, partial3a, const2);

  costs[0] = horizontal_add_4d_u32x4(costs);
  vst1q_u32(cost, costs[0]);
  return costs[0];
}
#endif  // AOM_ARCH_AARCH64

int cdef_find_dir_neon(const uint16_t *img, int stride, int32_t *var,
                       int coeff_shift) {
  int16x8_t lines[8];
  for (int i = 0; i < 8; i++) {
    uint16x8_t s = vld1q_u16(&img[i * stride]);
    lines[i] = vreinterpretq_s16_u16(
        vsubq_u16(vshlq_u16(s, vdupq_n_s16(-coeff_shift)), vdupq_n_u16(128)));
  }

  int best_dir;

#if AOM_ARCH_AARCH64
  static const uint32_t kConstD13[4] = { 420, 210, 140, 105 };
  static const uint32_t kConst0[4] = { 840, 420, 280, 210 };
  static const uint32_t kConst1[4] = { 168, 140, 120, 105 };
  const uint32x4_t const_d13 = vld1q_u32(kConstD13);
  const uint32x4_t const0 = vld1q_u32(kConst0);
  const uint32x4_t const1 = vld1q_u32(kConst1);

  const int16x8_t zero = vdupq_n_s16(0);

  // Compute "mostly vertical" directions.
  const uint32x4_t cost47 =
      compute_vert_directions_neon(lines, const_d13, const0, const1, zero);

  // Compute "mostly horizontal" directions.
  const uint32x4_t cost03 =
      compute_horiz_directions_neon(lines, const_d13, const0, const1, zero);

  // Find max cost as well as its index to get best_dir.
  // The max cost needs to be propagated in the whole vector to find its
  // position in the original cost vectors cost03 and cost47.
  const uint32x4_t cost07 = vmaxq_u32(cost03, cost47);
  const uint32x4_t min07 = vminq_u32(cost03, cost47);
  const uint32_t best_cost = vmaxvq_u32(cost07);
  const uint32x4_t max_cost = vdupq_n_u32(best_cost);
  const uint32x4_t eq03 = vceqq_u32(max_cost, cost03);
  const uint32x4_t eq47 = vceqq_u32(max_cost, cost47);
  const uint16x8_t eq07 =
      vuzp1q_u16(vreinterpretq_u16_u32(eq03), vreinterpretq_u16_u32(eq47));
  const uint8x8_t eq_bytes = vmovn_u16(eq07);
#if CONFIG_BIG_ENDIAN || defined(__AARCH64EB__)
  const uint64_t a = vget_lane_u64(vreinterpret_u64_u8(eq_bytes), 0);
#else
  const uint64_t a = vget_lane_u64(vreinterpret_u64_u8(vrev64_u8(eq_bytes)), 0);
#endif
  assert(a != 0);
  best_dir = aom_clzll(a) >> 3;

  // Difference between the optimal variance and the variance along the
  // orthogonal direction (min07[best_dir & 3] == cost[(best_dir + 4) & 7]).
  // Again, the sum(x^2) terms cancel out.
#if CONFIG_BIG_ENDIAN || defined(__AARCH64EB__)
  uint32_t min_arr[4];
  vst1q_u32(min_arr, min07);
  const uint32_t orth_cost = min_arr[best_dir & 3];
#else
  const uint64_t min_lo = vgetq_lane_u64(vreinterpretq_u64_u32(min07), 0);
  const uint64_t min_hi = vgetq_lane_u64(vreinterpretq_u64_u32(min07), 1);
  const uint64_t min_pair = (best_dir & 2) ? min_hi : min_lo;
  const uint32_t orth_cost =
      (uint32_t)(min_pair >> ((unsigned)(best_dir & 1) << 5));
#endif
  *var = (int32_t)(best_cost - orth_cost);
#else
  uint32_t cost[8];
  // Compute "mostly vertical" directions.
  uint32x4_t cost47 = compute_vert_directions_neon(lines, cost + 4);

  // Compute "mostly horizontal" directions.
  uint32x4_t cost03 = compute_horiz_directions_neon(lines, cost);

  // Find max cost as well as its index to get best_dir.
  // The max cost needs to be propagated in the whole vector to find its
  // position in the original cost vectors cost03 and cost47.
  uint32x4_t cost07 = vmaxq_u32(cost03, cost47);
  uint32x2_t cost64 = vpmax_u32(vget_low_u32(cost07), vget_high_u32(cost07));
  cost64 = vpmax_u32(cost64, cost64);
  uint32x4_t max_cost = vcombine_u32(cost64, cost64);
  const uint32_t best_cost = vget_lane_u32(cost64, 0);
  uint16x8_t costs = vcombine_u16(vmovn_u32(vceqq_u32(max_cost, cost03)),
                                  vmovn_u32(vceqq_u32(max_cost, cost47)));
  uint8x8_t idx =
      vand_u8(vmovn_u16(costs),
              vreinterpret_u8_u64(vcreate_u64(0x8040201008040201ULL)));
  int sum = horizontal_add_u8x8(idx);
  best_dir = get_msb(sum ^ (sum - 1));

  // Difference between the optimal variance and the variance along the
  // orthogonal direction. Again, the sum(x^2) terms cancel out.
  *var = best_cost - cost[(best_dir + 4) & 7];
#endif

  // We'd normally divide by 840, but dividing by 1024 is close enough
  // for what we're going to do with this.
  *var >>= 10;
  return best_dir;
}

void cdef_find_dir_dual_neon(const uint16_t *img1, const uint16_t *img2,
                             int stride, int32_t *var_out_1st,
                             int32_t *var_out_2nd, int coeff_shift,
                             int *out_dir_1st_8x8, int *out_dir_2nd_8x8) {
  // Call cdef_find_dir_neon() directly to avoid indirect RTCD dispatch and
  // allow inlining.
  *out_dir_1st_8x8 = cdef_find_dir_neon(img1, stride, var_out_1st, coeff_shift);
  *out_dir_2nd_8x8 = cdef_find_dir_neon(img2, stride, var_out_2nd, coeff_shift);
}

// sign(a-b) * min(abs(a-b), max(0, threshold - (abs(a-b) >> adjdamp)))
static inline int16x8_t constrain16(uint16x8_t a, uint16x8_t b,
                                    unsigned int threshold, int adjdamp) {
  uint16x8_t diff = vabdq_u16(a, b);
  const uint16x8_t a_gt_b = vcgtq_u16(a, b);
  const uint16x8_t s = vqsubq_u16(vdupq_n_u16(threshold),
                                  vshlq_u16(diff, vdupq_n_s16(-adjdamp)));
  const int16x8_t clip = vreinterpretq_s16_u16(vminq_u16(diff, s));
  return vbslq_s16(a_gt_b, clip, vnegq_s16(clip));
}

static inline void primary_filter(uint16x8_t s, uint16x8_t tap[4],
                                  const int *pri_taps, int pri_strength,
                                  int pri_damping, int16x8_t *sum) {
  // Near taps
  int16x8_t n0 = constrain16(tap[0], s, pri_strength, pri_damping);
  int16x8_t n1 = constrain16(tap[1], s, pri_strength, pri_damping);
  // sum += pri_taps[0] * (n0 + n1)
  n0 = vaddq_s16(n0, n1);
  *sum = vmlaq_n_s16(*sum, n0, pri_taps[0]);

  // Far taps
  int16x8_t f0 = constrain16(tap[2], s, pri_strength, pri_damping);
  int16x8_t f1 = constrain16(tap[3], s, pri_strength, pri_damping);
  // sum += pri_taps[1] * (f0 + f1)
  f0 = vaddq_s16(f0, f1);
  *sum = vmlaq_n_s16(*sum, f0, pri_taps[1]);
}

static inline int16x8_t constrain_sum4(uint16x8_t s, const uint16x8_t tap[4],
                                       int strength, int damping) {
  int16x8_t s0 = constrain16(tap[0], s, strength, damping);
  const int16x8_t s1 = constrain16(tap[1], s, strength, damping);
  int16x8_t s2 = constrain16(tap[2], s, strength, damping);
  const int16x8_t s3 = constrain16(tap[3], s, strength, damping);
  s0 = vaddq_s16(s0, s1);
  s2 = vaddq_s16(s2, s3);
  return vaddq_s16(s0, s2);
}

static inline void secondary_filter(uint16x8_t s, const uint16x8_t tap[8],
                                    const int *sec_taps, int sec_strength,
                                    int sec_damping, int16x8_t *sum) {
  // Near taps: sum += sec_taps[0] * (p0 + p1 + p2 + p3)
  const int16x8_t near_sum = constrain_sum4(s, tap, sec_strength, sec_damping);
  *sum = vmlaq_n_s16(*sum, near_sum, sec_taps[0]);

  // Far taps: sum += sec_taps[1] * (p0 + p1 + p2 + p3)
  const int16x8_t far_sum =
      constrain_sum4(s, tap + 4, sec_strength, sec_damping);
  *sum = vmlaq_n_s16(*sum, far_sum, sec_taps[1]);
}

#if !(AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN)
void cdef_filter_8_0_neon(void *dest, int dstride, const uint16_t *in,
                          int pri_strength, int sec_strength, int dir,
                          int pri_damping, int sec_damping, int coeff_shift,
                          int block_width, int block_height) {
  uint16x8_t max, min;
  const uint16x8_t cdef_large_value_mask =
      vdupq_n_u16(((uint16_t)~CDEF_VERY_LARGE));
  const int po1 = cdef_directions[dir][0];
  const int po2 = cdef_directions[dir][1];
  const int s1o1 = cdef_directions[dir + 2][0];
  const int s1o2 = cdef_directions[dir + 2][1];
  const int s2o1 = cdef_directions[dir - 2][0];
  const int s2o2 = cdef_directions[dir - 2][1];
  const int *pri_taps = cdef_pri_taps[(pri_strength >> coeff_shift) & 1];
  const int *sec_taps = cdef_sec_taps;

  if (pri_strength) {
    pri_damping = AOMMAX(0, pri_damping - get_msb(pri_strength));
  }
  if (sec_strength) {
    sec_damping = AOMMAX(0, sec_damping - get_msb(sec_strength));
  }

  if (block_width == 8) {
    uint8_t *dst8 = (uint8_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = vld1q_u16(in);
      max = min = s;

      uint16x8_t pri_src[4];

      // Primary near taps
      pri_src[0] = vld1q_u16(in + po1);
      pri_src[1] = vld1q_u16(in - po1);

      // Primary far taps
      pri_src[2] = vld1q_u16(in + po2);
      pri_src[3] = vld1q_u16(in - po2);

      primary_filter(s, pri_src, pri_taps, pri_strength, pri_damping, &sum);

      // The source is 16 bits, however, we only really care about the lower
      // 8 bits.  The upper 8 bits contain the "large" flag.  After the final
      // primary max has been calculated, zero out the upper 8 bits.  Use this
      // to find the "16 bit" max.
      uint8x16_t pri_max0 = vmaxq_u8(vreinterpretq_u8_u16(pri_src[0]),
                                     vreinterpretq_u8_u16(pri_src[1]));
      uint8x16_t pri_max1 = vmaxq_u8(vreinterpretq_u8_u16(pri_src[2]),
                                     vreinterpretq_u8_u16(pri_src[3]));
      pri_max0 = vmaxq_u8(pri_max0, pri_max1);
      max = vmaxq_u16(max, vandq_u16(vreinterpretq_u16_u8(pri_max0),
                                     cdef_large_value_mask));

      uint16x8_t pri_min0 = vminq_u16(pri_src[0], pri_src[1]);
      uint16x8_t pri_min1 = vminq_u16(pri_src[2], pri_src[3]);
      pri_min0 = vminq_u16(pri_min0, pri_min1);
      min = vminq_u16(min, pri_min0);

      uint16x8_t sec_src[8];

      // Secondary near taps
      sec_src[0] = vld1q_u16(in + s1o1);
      sec_src[1] = vld1q_u16(in - s1o1);
      sec_src[2] = vld1q_u16(in + s2o1);
      sec_src[3] = vld1q_u16(in - s2o1);

      // Secondary far taps
      sec_src[4] = vld1q_u16(in + s1o2);
      sec_src[5] = vld1q_u16(in - s1o2);
      sec_src[6] = vld1q_u16(in + s2o2);
      sec_src[7] = vld1q_u16(in - s2o2);

      secondary_filter(s, sec_src, sec_taps, sec_strength, sec_damping, &sum);

      // The source is 16 bits, however, we only really care about the lower
      // 8 bits.  The upper 8 bits contain the "large" flag.  After the final
      // primary max has been calculated, zero out the upper 8 bits.  Use this
      // to find the "16 bit" max.
      uint8x16_t sec_max0 = vmaxq_u8(vreinterpretq_u8_u16(sec_src[0]),
                                     vreinterpretq_u8_u16(sec_src[1]));
      uint8x16_t sec_max1 = vmaxq_u8(vreinterpretq_u8_u16(sec_src[2]),
                                     vreinterpretq_u8_u16(sec_src[3]));
      uint8x16_t sec_max2 = vmaxq_u8(vreinterpretq_u8_u16(sec_src[4]),
                                     vreinterpretq_u8_u16(sec_src[5]));
      uint8x16_t sec_max3 = vmaxq_u8(vreinterpretq_u8_u16(sec_src[6]),
                                     vreinterpretq_u8_u16(sec_src[7]));
      sec_max0 = vmaxq_u8(sec_max0, sec_max1);
      sec_max2 = vmaxq_u8(sec_max2, sec_max3);
      sec_max0 = vmaxq_u8(sec_max0, sec_max2);
      max = vmaxq_u16(max, vandq_u16(vreinterpretq_u16_u8(sec_max0),
                                     cdef_large_value_mask));

      uint16x8_t sec_min0 = vminq_u16(sec_src[0], sec_src[1]);
      uint16x8_t sec_min1 = vminq_u16(sec_src[2], sec_src[3]);
      uint16x8_t sec_min2 = vminq_u16(sec_src[4], sec_src[5]);
      uint16x8_t sec_min3 = vminq_u16(sec_src[6], sec_src[7]);
      sec_min0 = vminq_u16(sec_min0, sec_min1);
      sec_min2 = vminq_u16(sec_min2, sec_min3);
      sec_min0 = vminq_u16(sec_min0, sec_min2);
      min = vminq_u16(min, sec_min0);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      int16x8_t res_s16 = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      res_s16 = vminq_s16(vmaxq_s16(res_s16, vreinterpretq_s16_u16(min)),
                          vreinterpretq_s16_u16(max));

      const uint8x8_t res_u8 = vqmovun_s16(res_s16);
      vst1_u8(dst8, res_u8);

      in += CDEF_BSTRIDE;
      dst8 += dstride;
    } while (--h != 0);
  } else {
    uint8_t *dst8 = (uint8_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = load_unaligned_u16_4x2(in, CDEF_BSTRIDE);
      max = min = s;

      uint16x8_t pri_src[4];

      // Primary near taps
      pri_src[0] = load_unaligned_u16_4x2(in + po1, CDEF_BSTRIDE);
      pri_src[1] = load_unaligned_u16_4x2(in - po1, CDEF_BSTRIDE);

      // Primary far taps
      pri_src[2] = load_unaligned_u16_4x2(in + po2, CDEF_BSTRIDE);
      pri_src[3] = load_unaligned_u16_4x2(in - po2, CDEF_BSTRIDE);

      primary_filter(s, pri_src, pri_taps, pri_strength, pri_damping, &sum);

      // The source is 16 bits, however, we only really care about the lower
      // 8 bits.  The upper 8 bits contain the "large" flag.  After the final
      // primary max has been calculated, zero out the upper 8 bits.  Use this
      // to find the "16 bit" max.
      uint8x16_t pri_max0 = vmaxq_u8(vreinterpretq_u8_u16(pri_src[0]),
                                     vreinterpretq_u8_u16(pri_src[1]));
      uint8x16_t pri_max1 = vmaxq_u8(vreinterpretq_u8_u16(pri_src[2]),
                                     vreinterpretq_u8_u16(pri_src[3]));
      pri_max0 = vmaxq_u8(pri_max0, pri_max1);
      max = vmaxq_u16(max, vandq_u16(vreinterpretq_u16_u8(pri_max0),
                                     cdef_large_value_mask));

      uint16x8_t pri_min1 = vminq_u16(pri_src[0], pri_src[1]);
      uint16x8_t pri_min2 = vminq_u16(pri_src[2], pri_src[3]);
      pri_min1 = vminq_u16(pri_min1, pri_min2);
      min = vminq_u16(min, pri_min1);

      uint16x8_t sec_src[8];

      // Secondary near taps
      sec_src[0] = load_unaligned_u16_4x2(in + s1o1, CDEF_BSTRIDE);
      sec_src[1] = load_unaligned_u16_4x2(in - s1o1, CDEF_BSTRIDE);
      sec_src[2] = load_unaligned_u16_4x2(in + s2o1, CDEF_BSTRIDE);
      sec_src[3] = load_unaligned_u16_4x2(in - s2o1, CDEF_BSTRIDE);

      // Secondary far taps
      sec_src[4] = load_unaligned_u16_4x2(in + s1o2, CDEF_BSTRIDE);
      sec_src[5] = load_unaligned_u16_4x2(in - s1o2, CDEF_BSTRIDE);
      sec_src[6] = load_unaligned_u16_4x2(in + s2o2, CDEF_BSTRIDE);
      sec_src[7] = load_unaligned_u16_4x2(in - s2o2, CDEF_BSTRIDE);

      secondary_filter(s, sec_src, sec_taps, sec_strength, sec_damping, &sum);

      // The source is 16 bits, however, we only really care about the lower
      // 8 bits.  The upper 8 bits contain the "large" flag.  After the final
      // primary max has been calculated, zero out the upper 8 bits.  Use this
      // to find the "16 bit" max.
      uint8x16_t sec_max0 = vmaxq_u8(vreinterpretq_u8_u16(sec_src[0]),
                                     vreinterpretq_u8_u16(sec_src[1]));
      uint8x16_t sec_max1 = vmaxq_u8(vreinterpretq_u8_u16(sec_src[2]),
                                     vreinterpretq_u8_u16(sec_src[3]));
      uint8x16_t sec_max2 = vmaxq_u8(vreinterpretq_u8_u16(sec_src[4]),
                                     vreinterpretq_u8_u16(sec_src[5]));
      uint8x16_t sec_max3 = vmaxq_u8(vreinterpretq_u8_u16(sec_src[6]),
                                     vreinterpretq_u8_u16(sec_src[7]));
      sec_max0 = vmaxq_u8(sec_max0, sec_max1);
      sec_max2 = vmaxq_u8(sec_max2, sec_max3);
      sec_max0 = vmaxq_u8(sec_max0, sec_max2);
      max = vmaxq_u16(max, vandq_u16(vreinterpretq_u16_u8(sec_max0),
                                     cdef_large_value_mask));

      uint16x8_t sec_min0 = vminq_u16(sec_src[0], sec_src[1]);
      uint16x8_t sec_min1 = vminq_u16(sec_src[2], sec_src[3]);
      uint16x8_t sec_min2 = vminq_u16(sec_src[4], sec_src[5]);
      uint16x8_t sec_min3 = vminq_u16(sec_src[6], sec_src[7]);
      sec_min0 = vminq_u16(sec_min0, sec_min1);
      sec_min2 = vminq_u16(sec_min2, sec_min3);
      sec_min0 = vminq_u16(sec_min0, sec_min2);
      min = vminq_u16(min, sec_min0);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      int16x8_t res_s16 = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      res_s16 = vminq_s16(vmaxq_s16(res_s16, vreinterpretq_s16_u16(min)),
                          vreinterpretq_s16_u16(max));

      const uint8x8_t res_u8 = vqmovun_s16(res_s16);
      store_u8x4_strided_x2(dst8, dstride, res_u8);

      in += 2 * CDEF_BSTRIDE;
      dst8 += 2 * dstride;
      h -= 2;
    } while (h != 0);
  }
}

void cdef_filter_8_1_neon(void *dest, int dstride, const uint16_t *in,
                          int pri_strength, int sec_strength, int dir,
                          int pri_damping, int sec_damping, int coeff_shift,
                          int block_width, int block_height) {
  (void)sec_strength;
  (void)sec_damping;

  const int po1 = cdef_directions[dir][0];
  const int po2 = cdef_directions[dir][1];
  const int *pri_taps = cdef_pri_taps[(pri_strength >> coeff_shift) & 1];

  if (pri_strength) {
    pri_damping = AOMMAX(0, pri_damping - get_msb(pri_strength));
  }

  if (block_width == 8) {
    uint8_t *dst8 = (uint8_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = vld1q_u16(in);

      uint16x8_t tap[4];

      // Primary near taps
      tap[0] = vld1q_u16(in + po1);
      tap[1] = vld1q_u16(in - po1);

      // Primary far taps
      tap[2] = vld1q_u16(in + po2);
      tap[3] = vld1q_u16(in - po2);

      primary_filter(s, tap, pri_taps, pri_strength, pri_damping, &sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      const int16x8_t res_s16 = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      const uint8x8_t res_u8 = vqmovun_s16(res_s16);
      vst1_u8(dst8, res_u8);

      in += CDEF_BSTRIDE;
      dst8 += dstride;
    } while (--h != 0);

  } else {
    uint8_t *dst8 = (uint8_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum0 = vdupq_n_s16(0);
      int16x8_t sum1 = vdupq_n_s16(0);
      uint16x8_t s0, s1;
      load_unaligned_u16_4x4(in, CDEF_BSTRIDE, &s0, &s1);

      uint16x8_t pri_src0[4], pri_src1[4];

      // Primary near taps
      load_unaligned_u16_4x4(in + po1, CDEF_BSTRIDE, &pri_src0[0],
                             &pri_src1[0]);
      load_unaligned_u16_4x4(in - po1, CDEF_BSTRIDE, &pri_src0[1],
                             &pri_src1[1]);

      // Primary far taps
      load_unaligned_u16_4x4(in + po2, CDEF_BSTRIDE, &pri_src0[2],
                             &pri_src1[2]);
      load_unaligned_u16_4x4(in - po2, CDEF_BSTRIDE, &pri_src0[3],
                             &pri_src1[3]);

      primary_filter(s0, pri_src0, pri_taps, pri_strength, pri_damping, &sum0);
      primary_filter(s1, pri_src1, pri_taps, pri_strength, pri_damping, &sum1);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum0 = vaddq_s16(sum0,
                       vreinterpretq_s16_u16(vcltq_s16(sum0, vdupq_n_s16(0))));
      sum1 = vaddq_s16(sum1,
                       vreinterpretq_s16_u16(vcltq_s16(sum1, vdupq_n_s16(0))));
      const int16x8_t res0_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(s0), sum0, 4);
      const int16x8_t res1_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(s1), sum1, 4);

      const uint8x16_t res_u8 =
          vcombine_u8(vqmovun_s16(res0_s16), vqmovun_s16(res1_s16));
      store_u8x4_strided_x4(dst8, dstride, res_u8);

      in += 4 * CDEF_BSTRIDE;
      dst8 += 4 * dstride;
      h -= 4;
    } while (h != 0);
  }
}

void cdef_filter_8_2_neon(void *dest, int dstride, const uint16_t *in,
                          int pri_strength, int sec_strength, int dir,
                          int pri_damping, int sec_damping, int coeff_shift,
                          int block_width, int block_height) {
  (void)pri_strength;
  (void)pri_damping;
  (void)coeff_shift;

  const int s1o1 = cdef_directions[dir + 2][0];
  const int s1o2 = cdef_directions[dir + 2][1];
  const int s2o1 = cdef_directions[dir - 2][0];
  const int s2o2 = cdef_directions[dir - 2][1];

  if (sec_strength) {
    sec_damping = AOMMAX(0, sec_damping - get_msb(sec_strength));
  }

  if (block_width == 8) {
    const int *sec_taps = cdef_sec_taps;
    uint8_t *dst8 = (uint8_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = vld1q_u16(in);

      uint16x8_t sec_src[8];

      // Secondary near taps
      sec_src[0] = vld1q_u16(in + s1o1);
      sec_src[1] = vld1q_u16(in - s1o1);
      sec_src[2] = vld1q_u16(in + s2o1);
      sec_src[3] = vld1q_u16(in - s2o1);

      // Secondary far taps
      sec_src[4] = vld1q_u16(in + s1o2);
      sec_src[5] = vld1q_u16(in - s1o2);
      sec_src[6] = vld1q_u16(in + s2o2);
      sec_src[7] = vld1q_u16(in - s2o2);

      secondary_filter(s, sec_src, sec_taps, sec_strength, sec_damping, &sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      const int16x8_t res_s16 = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      const uint8x8_t res_u8 = vqmovun_s16(res_s16);
      vst1_u8(dst8, res_u8);

      in += CDEF_BSTRIDE;
      dst8 += dstride;
    } while (--h != 0);
  } else {
    assert(cdef_sec_taps[0] == 2 && cdef_sec_taps[1] == 1);
    uint8_t *dst8 = (uint8_t *)dest;

    int h = block_height;
    do {
      uint16x8_t s0, s1;
      load_unaligned_u16_4x4(in, CDEF_BSTRIDE, &s0, &s1);

      uint16x8_t sec_src0[4], sec_src1[4];

      // Secondary near taps (cdef_sec_taps[0] == 2)
      load_unaligned_u16_4x4(in + s1o1, CDEF_BSTRIDE, &sec_src0[0],
                             &sec_src1[0]);
      load_unaligned_u16_4x4(in - s1o1, CDEF_BSTRIDE, &sec_src0[1],
                             &sec_src1[1]);
      load_unaligned_u16_4x4(in + s2o1, CDEF_BSTRIDE, &sec_src0[2],
                             &sec_src1[2]);
      load_unaligned_u16_4x4(in - s2o1, CDEF_BSTRIDE, &sec_src0[3],
                             &sec_src1[3]);

      const int16x8_t near0 =
          constrain_sum4(s0, sec_src0, sec_strength, sec_damping);
      const int16x8_t near1 =
          constrain_sum4(s1, sec_src1, sec_strength, sec_damping);
      int16x8_t sum0 = vaddq_s16(near0, near0);
      int16x8_t sum1 = vaddq_s16(near1, near1);

      // Secondary far taps (cdef_sec_taps[1] == 1)
      load_unaligned_u16_4x4(in + s1o2, CDEF_BSTRIDE, &sec_src0[0],
                             &sec_src1[0]);
      load_unaligned_u16_4x4(in - s1o2, CDEF_BSTRIDE, &sec_src0[1],
                             &sec_src1[1]);
      load_unaligned_u16_4x4(in + s2o2, CDEF_BSTRIDE, &sec_src0[2],
                             &sec_src1[2]);
      load_unaligned_u16_4x4(in - s2o2, CDEF_BSTRIDE, &sec_src0[3],
                             &sec_src1[3]);

      sum0 = vaddq_s16(sum0,
                       constrain_sum4(s0, sec_src0, sec_strength, sec_damping));
      sum1 = vaddq_s16(sum1,
                       constrain_sum4(s1, sec_src1, sec_strength, sec_damping));

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum0 = vaddq_s16(sum0,
                       vreinterpretq_s16_u16(vcltq_s16(sum0, vdupq_n_s16(0))));
      sum1 = vaddq_s16(sum1,
                       vreinterpretq_s16_u16(vcltq_s16(sum1, vdupq_n_s16(0))));
      const int16x8_t res0_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(s0), sum0, 4);
      const int16x8_t res1_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(s1), sum1, 4);

      const uint8x16_t res_u8 =
          vcombine_u8(vqmovun_s16(res0_s16), vqmovun_s16(res1_s16));
      store_u8x4_strided_x4(dst8, dstride, res_u8);

      in += 4 * CDEF_BSTRIDE;
      dst8 += 4 * dstride;
      h -= 4;
    } while (h != 0);
  }
}

#else  // AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN

static_assert(CDEF_VERY_LARGE == 0x4000, "");

// 16-pixel 8-bit constrain:
// sign(p - s) * min(|p - s|, max(0, threshold - (|p - s| >> damping))).
// p_lo holds the low bytes of 16 uint16_t taps ([0..255], or 0x00 for
// CDEF_VERY_LARGE == 0x4000) and p_hi holds their high bytes (0x00 for valid
// 8-bit pixels, 0x40 for CDEF_VERY_LARGE). For threshold <= 63 and
// damping <= 7, ORing p_hi makes shifted >= 64 > threshold on border lanes so
// vqsubq_u8 saturates to 0, while valid lanes yield result in [-63, 63].
static inline int8x16_t constrain8(uint8x16_t p_lo, uint8x16_t p_hi,
                                   uint8x16_t s_lo, uint8x16_t threshold,
                                   int8x16_t neg_damping) {
  const uint8x16_t diff = vabdq_u8(p_lo, s_lo);
  const uint8x16_t shifted = vorrq_u8(vshlq_u8(diff, neg_damping), p_hi);
  const uint8x16_t s = vqsubq_u8(threshold, shifted);
  const int8x16_t clip = vreinterpretq_s8_u8(vminq_u8(diff, s));
  const int8x16_t mask = vreinterpretq_s8_u8(vcltq_u8(p_lo, s_lo));
  return vsubq_s8(veorq_s8(clip, mask), mask);
}

static inline int8x16_t constrain8_interior(uint8x16_t p, uint8x16_t s,
                                            uint8x16_t threshold,
                                            int8x16_t neg_damping) {
  const uint8x16_t diff = vabdq_u8(p, s);
  const uint8x16_t clamped = vqsubq_u8(threshold, vshlq_u8(diff, neg_damping));
  const int8x16_t clip = vreinterpretq_s8_u8(vminq_u8(diff, clamped));
  const int8x16_t mask = vreinterpretq_s8_u8(vcltq_u8(p, s));
  return vsubq_s8(veorq_s8(clip, mask), mask);
}

// Build a 32-entry lookup table for constrain8_interior when
// (strength << adj_damping) <= 32. Out-of-range indices (>= 32) return 0 via
// vqtbl2q_u8, matching constrain(diff) == 0 for all diff >= 32.
static inline uint8x16x2_t build_constrain_lut32(int strength, int adj_damp) {
  static const uint8_t kRamp32[32] = { 0,  1,  2,  3,  4,  5,  6,  7,
                                       8,  9,  10, 11, 12, 13, 14, 15,
                                       16, 17, 18, 19, 20, 21, 22, 23,
                                       24, 25, 26, 27, 28, 29, 30, 31 };
  const uint8x16_t thr = vdupq_n_u8((uint8_t)strength);
  const int8x16_t nd = vdupq_n_s8((int8_t)(-adj_damp));
  const uint8x16_t r0 = vld1q_u8(kRamp32);
  const uint8x16_t r1 = vld1q_u8(kRamp32 + 16);
  const uint8x16x2_t lut = { {
      vminq_u8(r0, vqsubq_u8(thr, vshlq_u8(r0, nd))),
      vminq_u8(r1, vqsubq_u8(thr, vshlq_u8(r1, nd))),
  } };
  return lut;
}

static inline int8x16_t constrain8_tbl32(uint8x16_t p, uint8x16_t s,
                                         uint8x16x2_t lut) {
  const uint8x16_t diff = vabdq_u8(p, s);
  const int8x16_t clip = vreinterpretq_s8_u8(vqtbl2q_u8(lut, diff));
  const int8x16_t mask = vreinterpretq_s8_u8(vcltq_u8(p, s));
  return vsubq_s8(veorq_s8(clip, mask), mask);
}

static inline int8x16_t load_constrain_pair_minmax_8x2(
    const uint16_t *p_pos, const uint16_t *p_neg, uint8x16_t s_lo,
    uint8x16_t threshold, int8x16_t neg_damping, uint16x8_t *min0,
    uint16x8_t *min1, uint8x16_t *max_u8) {
  const uint16x8_t a0 = vld1q_u16(p_pos);
  const uint16x8_t a1 = vld1q_u16(p_pos + CDEF_BSTRIDE);
  const uint16x8_t b0 = vld1q_u16(p_neg);
  const uint16x8_t b1 = vld1q_u16(p_neg + CDEF_BSTRIDE);
  *min0 = vminq_u16(*min0, vminq_u16(a0, b0));
  *min1 = vminq_u16(*min1, vminq_u16(a1, b1));
  const uint8x16_t a_lo =
      vuzp1q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1));
  const uint8x16_t a_hi =
      vuzp2q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1));
  const uint8x16_t b_lo =
      vuzp1q_u8(vreinterpretq_u8_u16(b0), vreinterpretq_u8_u16(b1));
  const uint8x16_t b_hi =
      vuzp2q_u8(vreinterpretq_u8_u16(b0), vreinterpretq_u8_u16(b1));
  *max_u8 = vmaxq_u8(*max_u8, vmaxq_u8(a_lo, b_lo));
  return vaddq_s8(constrain8(a_lo, a_hi, s_lo, threshold, neg_damping),
                  constrain8(b_lo, b_hi, s_lo, threshold, neg_damping));
}

static inline int8x16_t load_constrain_pair_minmax_4x4(
    const uint16_t *p_pos, const uint16_t *p_neg, uint8x16_t s_lo,
    uint8x16_t threshold, int8x16_t neg_damping, uint16x8_t *min0,
    uint16x8_t *min1, uint8x16_t *max_u8) {
  uint16x8_t a0, a1, b0, b1;
  load_unaligned_u16_4x4(p_pos, CDEF_BSTRIDE, &a0, &a1);
  load_unaligned_u16_4x4(p_neg, CDEF_BSTRIDE, &b0, &b1);
  *min0 = vminq_u16(*min0, vminq_u16(a0, b0));
  *min1 = vminq_u16(*min1, vminq_u16(a1, b1));
  const uint8x16_t a_lo =
      vuzp1q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1));
  const uint8x16_t a_hi =
      vuzp2q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1));
  const uint8x16_t b_lo =
      vuzp1q_u8(vreinterpretq_u8_u16(b0), vreinterpretq_u8_u16(b1));
  const uint8x16_t b_hi =
      vuzp2q_u8(vreinterpretq_u8_u16(b0), vreinterpretq_u8_u16(b1));
  *max_u8 = vmaxq_u8(*max_u8, vmaxq_u8(a_lo, b_lo));
  return vaddq_s8(constrain8(a_lo, a_hi, s_lo, threshold, neg_damping),
                  constrain8(b_lo, b_hi, s_lo, threshold, neg_damping));
}

static inline int8x16_t load_constrain_pair_8x2(const uint16_t *p_pos,
                                                const uint16_t *p_neg,
                                                uint8x16_t s_lo,
                                                uint8x16_t threshold,
                                                int8x16_t neg_damping) {
  const uint8x16_t a0 = vreinterpretq_u8_u16(vld1q_u16(p_pos));
  const uint8x16_t a1 = vreinterpretq_u8_u16(vld1q_u16(p_pos + CDEF_BSTRIDE));
  const uint8x16_t b0 = vreinterpretq_u8_u16(vld1q_u16(p_neg));
  const uint8x16_t b1 = vreinterpretq_u8_u16(vld1q_u16(p_neg + CDEF_BSTRIDE));
  const uint8x16_t a_lo = vuzp1q_u8(a0, a1);
  const uint8x16_t a_hi = vuzp2q_u8(a0, a1);
  const uint8x16_t b_lo = vuzp1q_u8(b0, b1);
  const uint8x16_t b_hi = vuzp2q_u8(b0, b1);
  return vaddq_s8(constrain8(a_lo, a_hi, s_lo, threshold, neg_damping),
                  constrain8(b_lo, b_hi, s_lo, threshold, neg_damping));
}

static inline int8x16_t load_constrain_pair_4x4(const uint16_t *p_pos,
                                                const uint16_t *p_neg,
                                                uint8x16_t s_lo,
                                                uint8x16_t threshold,
                                                int8x16_t neg_damping) {
  uint16x8_t a0, a1, b0, b1;
  load_unaligned_u16_4x4(p_pos, CDEF_BSTRIDE, &a0, &a1);
  load_unaligned_u16_4x4(p_neg, CDEF_BSTRIDE, &b0, &b1);
  const uint8x16_t a_lo =
      vuzp1q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1));
  const uint8x16_t a_hi =
      vuzp2q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1));
  const uint8x16_t b_lo =
      vuzp1q_u8(vreinterpretq_u8_u16(b0), vreinterpretq_u8_u16(b1));
  const uint8x16_t b_hi =
      vuzp2q_u8(vreinterpretq_u8_u16(b0), vreinterpretq_u8_u16(b1));
  return vaddq_s8(constrain8(a_lo, a_hi, s_lo, threshold, neg_damping),
                  constrain8(b_lo, b_hi, s_lo, threshold, neg_damping));
}

// Direction offsets for packed 8-bit buffers with stride 16 (block_width == 8)
// and stride 8 (block_width == 4), padded by +/-2 entries like cdef_directions.
static const int8_t kCdefDirs16Padded[12][2] = {
  { 1 * 16 + 0, 2 * 16 + 0 },    // dir 6
  { 1 * 16 + 0, 2 * 16 - 1 },    // dir 7
  { -1 * 16 + 1, -2 * 16 + 2 },  // dir 0
  { 0 * 16 + 1, -1 * 16 + 2 },   // dir 1
  { 0 * 16 + 1, 0 * 16 + 2 },    // dir 2
  { 0 * 16 + 1, 1 * 16 + 2 },    // dir 3
  { 1 * 16 + 1, 2 * 16 + 2 },    // dir 4
  { 1 * 16 + 0, 2 * 16 + 1 },    // dir 5
  { 1 * 16 + 0, 2 * 16 + 0 },    // dir 6
  { 1 * 16 + 0, 2 * 16 - 1 },    // dir 7
  { -1 * 16 + 1, -2 * 16 + 2 },  // dir 0
  { 0 * 16 + 1, -1 * 16 + 2 },   // dir 1
};

static const int8_t kCdefDirs8Padded[12][2] = {
  { 1 * 8 + 0, 2 * 8 + 0 },    // dir 6
  { 1 * 8 + 0, 2 * 8 - 1 },    // dir 7
  { -1 * 8 + 1, -2 * 8 + 2 },  // dir 0
  { 0 * 8 + 1, -1 * 8 + 2 },   // dir 1
  { 0 * 8 + 1, 0 * 8 + 2 },    // dir 2
  { 0 * 8 + 1, 1 * 8 + 2 },    // dir 3
  { 1 * 8 + 1, 2 * 8 + 2 },    // dir 4
  { 1 * 8 + 0, 2 * 8 + 1 },    // dir 5
  { 1 * 8 + 0, 2 * 8 + 0 },    // dir 6
  { 1 * 8 + 0, 2 * 8 - 1 },    // dir 7
  { -1 * 8 + 1, -2 * 8 + 2 },  // dir 0
  { 0 * 8 + 1, -1 * 8 + 2 },   // dir 1
};

static inline uint8x16_t load_u8_8x2_s16(const uint8_t *p) {
  return vcombine_u8(vld1_u8(p), vld1_u8(p + 16));
}

static inline uint8x16_t load_u8_4x4_s8(const uint8_t *p) {
  const uint32x4_t v0 = vreinterpretq_u32_u8(vld1q_u8(p));
  const uint32x4_t v1 = vreinterpretq_u32_u8(vld1q_u8(p + 16));
  return vreinterpretq_u8_u32(vuzp1q_u32(v0, v1));
}

static inline int8x16_t load_constrain_pair_minmax_u8_8x2(
    const uint8_t *p_pos, const uint8_t *p_neg, uint8x16_t s,
    uint8x16_t threshold, int8x16_t neg_damping, uint8x16_t *min_u8,
    uint8x16_t *max_u8) {
  const uint8x16_t a = load_u8_8x2_s16(p_pos);
  const uint8x16_t b = load_u8_8x2_s16(p_neg);
  *min_u8 = vminq_u8(*min_u8, vminq_u8(a, b));
  *max_u8 = vmaxq_u8(*max_u8, vmaxq_u8(a, b));
  return vaddq_s8(constrain8_interior(a, s, threshold, neg_damping),
                  constrain8_interior(b, s, threshold, neg_damping));
}

static inline int8x16_t load_constrain_pair_minmax_u8_4x4(
    const uint8_t *p_pos, const uint8_t *p_neg, uint8x16_t s,
    uint8x16_t threshold, int8x16_t neg_damping, uint8x16_t *min_u8,
    uint8x16_t *max_u8) {
  const uint8x16_t a = load_u8_4x4_s8(p_pos);
  const uint8x16_t b = load_u8_4x4_s8(p_neg);
  *min_u8 = vminq_u8(*min_u8, vminq_u8(a, b));
  *max_u8 = vmaxq_u8(*max_u8, vmaxq_u8(a, b));
  return vaddq_s8(constrain8_interior(a, s, threshold, neg_damping),
                  constrain8_interior(b, s, threshold, neg_damping));
}

static inline int8x16_t load_constrain_pair_minmax_tbl32_8x2(
    const uint8_t *p_pos, const uint8_t *p_neg, uint8x16_t s, uint8x16x2_t lut,
    uint8x16_t *min_u8, uint8x16_t *max_u8) {
  const uint8x16_t a = load_u8_8x2_s16(p_pos);
  const uint8x16_t b = load_u8_8x2_s16(p_neg);
  *min_u8 = vminq_u8(*min_u8, vminq_u8(a, b));
  *max_u8 = vmaxq_u8(*max_u8, vmaxq_u8(a, b));
  return vaddq_s8(constrain8_tbl32(a, s, lut), constrain8_tbl32(b, s, lut));
}

static inline int8x16_t load_constrain_pair_minmax_tbl32_4x4(
    const uint8_t *p_pos, const uint8_t *p_neg, uint8x16_t s, uint8x16x2_t lut,
    uint8x16_t *min_u8, uint8x16_t *max_u8) {
  const uint8x16_t a = load_u8_4x4_s8(p_pos);
  const uint8x16_t b = load_u8_4x4_s8(p_neg);
  *min_u8 = vminq_u8(*min_u8, vminq_u8(a, b));
  *max_u8 = vmaxq_u8(*max_u8, vmaxq_u8(a, b));
  return vaddq_s8(constrain8_tbl32(a, s, lut), constrain8_tbl32(b, s, lut));
}

static inline int8x16_t load_constrain_pair_tbl32_8x2(const uint8_t *p_pos,
                                                      const uint8_t *p_neg,
                                                      uint8x16_t s,
                                                      uint8x16x2_t lut) {
  const uint8x16_t a = load_u8_8x2_s16(p_pos);
  const uint8x16_t b = load_u8_8x2_s16(p_neg);
  return vaddq_s8(constrain8_tbl32(a, s, lut), constrain8_tbl32(b, s, lut));
}

static inline int8x16_t load_constrain_pair_tbl32_4x4(const uint8_t *p_pos,
                                                      const uint8_t *p_neg,
                                                      uint8x16_t s,
                                                      uint8x16x2_t lut) {
  const uint8x16_t a = load_u8_4x4_s8(p_pos);
  const uint8x16_t b = load_u8_4x4_s8(p_neg);
  return vaddq_s8(constrain8_tbl32(a, s, lut), constrain8_tbl32(b, s, lut));
}

// Unpack (block_height + 4) rows of width 12 (cols -2..+9) into lo_buf with
// stride 16. Returns 0 if no CDEF_VERY_LARGE pixel is present in the 12-col
// tap window, or non-zero otherwise.
static inline uint8_t unpack_cdef_w8_interior(const uint16_t *in,
                                              int block_height,
                                              uint8_t *lo_buf) {
  static const uint8_t kMask12[16] = { 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                                       0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                                       0x00, 0x00, 0x00, 0x00 };
  const uint16_t *src_row = in - 2 * CDEF_BSTRIDE - 2;
  uint8x16_t or_hi0 = vdupq_n_u8(0);
  uint8x16_t or_hi1 = vdupq_n_u8(0);
  int r = block_height + 4;
  do {
    const uint8x16x2_t d0 =
        vld2q_u8((const uint8_t *)(src_row + 0 * CDEF_BSTRIDE));
    const uint8x16x2_t d1 =
        vld2q_u8((const uint8_t *)(src_row + 1 * CDEF_BSTRIDE));
    const uint8x16x2_t d2 =
        vld2q_u8((const uint8_t *)(src_row + 2 * CDEF_BSTRIDE));
    const uint8x16x2_t d3 =
        vld2q_u8((const uint8_t *)(src_row + 3 * CDEF_BSTRIDE));
    vst1q_u8(lo_buf + 0 * 16, d0.val[0]);
    vst1q_u8(lo_buf + 1 * 16, d1.val[0]);
    vst1q_u8(lo_buf + 2 * 16, d2.val[0]);
    vst1q_u8(lo_buf + 3 * 16, d3.val[0]);
    or_hi0 = vorrq_u8(or_hi0, vorrq_u8(d0.val[1], d1.val[1]));
    or_hi1 = vorrq_u8(or_hi1, vorrq_u8(d2.val[1], d3.val[1]));
    src_row += 4 * CDEF_BSTRIDE;
    lo_buf += 4 * 16;
    r -= 4;
  } while (r != 0);
  const uint8x16_t or_hi =
      vandq_u8(vorrq_u8(or_hi0, or_hi1), vld1q_u8(kMask12));
  return vmaxvq_u8(or_hi);
}

// Unpack (block_height + 4) rows of width 8 (cols -2..+5) into lo_buf with
// stride 8 and zero the trailing 8-byte guard row used by load_u8_4x4_s8().
static inline uint8_t unpack_cdef_w4_interior(const uint16_t *in,
                                              int block_height,
                                              uint8_t *lo_buf) {
  const uint16_t *src_row = in - 2 * CDEF_BSTRIDE - 2;
  uint8x16_t or_hi = vdupq_n_u8(0);
  int r = block_height + 4;
  do {
    const uint8x8x2_t d0 =
        vld2_u8((const uint8_t *)(src_row + 0 * CDEF_BSTRIDE));
    const uint8x8x2_t d1 =
        vld2_u8((const uint8_t *)(src_row + 1 * CDEF_BSTRIDE));
    const uint8x8x2_t d2 =
        vld2_u8((const uint8_t *)(src_row + 2 * CDEF_BSTRIDE));
    const uint8x8x2_t d3 =
        vld2_u8((const uint8_t *)(src_row + 3 * CDEF_BSTRIDE));
    vst1q_u8(lo_buf + 0, vcombine_u8(d0.val[0], d1.val[0]));
    vst1q_u8(lo_buf + 16, vcombine_u8(d2.val[0], d3.val[0]));
    or_hi = vorrq_u8(or_hi, vcombine_u8(vorr_u8(d0.val[1], d1.val[1]),
                                        vorr_u8(d2.val[1], d3.val[1])));
    src_row += 4 * CDEF_BSTRIDE;
    lo_buf += 4 * 8;
    r -= 4;
  } while (r != 0);
  vst1_u8(lo_buf, vdup_n_u8(0));
  return vmaxvq_u8(or_hi);
}

// Signed int8_t delta bounds (asserted at entry): pri_strength <= 63 gives
// pri_near, pri_far in [-126, 126]; sec_strength <= 10 gives
// sec_sum = 2 * sec_near + sec_far in [-120, 120] and adj in [-121, 120].
// Outlined to keep border-block register pressure out of the interior path.
static AOM_NOINLINE void cdef_filter_8_0_border_neon(
    void *dest, int dstride, const uint16_t *in, int pri_strength,
    int sec_strength, int dir, int pri_damping, int sec_damping,
    int coeff_shift, int block_width, int block_height) {
  (void)coeff_shift;
  const int adj_pri_damping =
      pri_strength ? AOMMAX(0, pri_damping - get_msb(pri_strength))
                   : pri_damping;
  const int adj_sec_damping =
      sec_strength ? AOMMAX(0, sec_damping - get_msb(sec_strength))
                   : sec_damping;
  const int po1 = cdef_directions[dir][0];
  const int po2 = cdef_directions[dir][1];
  const int odd = pri_strength & 1;

  const int8x16_t v_pri_tap0 = vdupq_n_s8((int8_t)(4 - odd));
  const int8x16_t v_pri_tap1 = vdupq_n_s8((int8_t)(2 + odd));
  const uint8x16_t v_pri_threshold = vdupq_n_u8((uint8_t)pri_strength);
  const int8x16_t v_pri_neg_damping = vdupq_n_s8((int8_t)(-adj_pri_damping));
  const uint8x16_t v_sec_threshold = vdupq_n_u8((uint8_t)sec_strength);
  const int8x16_t v_sec_neg_damping = vdupq_n_s8((int8_t)(-adj_sec_damping));

  if (block_width == 8) {
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      const uint16x8_t s0 = vld1q_u16(in);
      const uint16x8_t s1 = vld1q_u16(in + CDEF_BSTRIDE);
      const uint8x16_t s_lo =
          vuzp1q_u8(vreinterpretq_u8_u16(s0), vreinterpretq_u8_u16(s1));
      uint16x8_t min0 = s0;
      uint16x8_t min1 = s1;
      uint8x16_t max_u8 = s_lo;

      const int8x16_t pri_near = load_constrain_pair_minmax_8x2(
          in + po1, in - po1, s_lo, v_pri_threshold, v_pri_neg_damping, &min0,
          &min1, &max_u8);
      const int8x16_t pri_far = load_constrain_pair_minmax_8x2(
          in + po2, in - po2, s_lo, v_pri_threshold, v_pri_neg_damping, &min0,
          &min1, &max_u8);

      int16x8_t sum_lo =
          vmull_s8(vget_low_s8(pri_near), vget_low_s8(v_pri_tap0));
      sum_lo = vmlal_s8(sum_lo, vget_low_s8(pri_far), vget_low_s8(v_pri_tap1));
      int16x8_t sum_hi = vmull_high_s8(pri_near, v_pri_tap0);
      sum_hi = vmlal_high_s8(sum_hi, pri_far, v_pri_tap1);

      int8x16_t sec_sum = vdupq_n_s8(0);
      // Keep the 2-iteration loop un-unrolled to avoid vector spills.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (int k = 0; k < 2; ++k) {
        const int s1o = cdef_directions[dir + 2][k];
        const int s2o = cdef_directions[dir - 2][k];
        const int8x16_t sec0 = load_constrain_pair_minmax_8x2(
            in + s1o, in - s1o, s_lo, v_sec_threshold, v_sec_neg_damping, &min0,
            &min1, &max_u8);
        const int8x16_t sec1 = load_constrain_pair_minmax_8x2(
            in + s2o, in - s2o, s_lo, v_sec_threshold, v_sec_neg_damping, &min0,
            &min1, &max_u8);
        sec_sum = vaddq_s8(vaddq_s8(sec_sum, sec_sum), vaddq_s8(sec0, sec1));
      }

      sum_lo = vaddw_s8(sum_lo, vget_low_s8(sec_sum));
      sum_hi = vaddw_high_s8(sum_hi, sec_sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum_lo = vaddq_s16(sum_lo, vreinterpretq_s16_u16(vcltzq_s16(sum_lo)));
      sum_hi = vaddq_s16(sum_hi, vreinterpretq_s16_u16(vcltzq_s16(sum_hi)));
      const int16x8_t res0_s16 = vrsraq_n_s16(
          vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(s_lo))), sum_lo, 4);
      const int16x8_t res1_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(vmovl_high_u8(s_lo)), sum_hi, 4);

      const uint8x16_t min_u8 =
          vuzp1q_u8(vreinterpretq_u8_u16(min0), vreinterpretq_u8_u16(min1));
      uint8x16_t res_u8 =
          vcombine_u8(vqmovun_s16(res0_s16), vqmovun_s16(res1_s16));
      res_u8 = vminq_u8(vmaxq_u8(res_u8, min_u8), max_u8);

      vst1_u8(dst8, vget_low_u8(res_u8));
      vst1_u8(dst8 + dstride, vget_high_u8(res_u8));

      in += 2 * CDEF_BSTRIDE;
      dst8 += 2 * (ptrdiff_t)dstride;
      h -= 2;
    } while (h != 0);
  } else {
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      uint16x8_t s0, s1;
      load_unaligned_u16_4x4(in, CDEF_BSTRIDE, &s0, &s1);
      const uint8x16_t s_lo =
          vuzp1q_u8(vreinterpretq_u8_u16(s0), vreinterpretq_u8_u16(s1));
      uint16x8_t min0 = s0;
      uint16x8_t min1 = s1;
      uint8x16_t max_u8 = s_lo;

      const int8x16_t pri_near = load_constrain_pair_minmax_4x4(
          in + po1, in - po1, s_lo, v_pri_threshold, v_pri_neg_damping, &min0,
          &min1, &max_u8);
      const int8x16_t pri_far = load_constrain_pair_minmax_4x4(
          in + po2, in - po2, s_lo, v_pri_threshold, v_pri_neg_damping, &min0,
          &min1, &max_u8);

      int16x8_t sum_lo =
          vmull_s8(vget_low_s8(pri_near), vget_low_s8(v_pri_tap0));
      sum_lo = vmlal_s8(sum_lo, vget_low_s8(pri_far), vget_low_s8(v_pri_tap1));
      int16x8_t sum_hi = vmull_high_s8(pri_near, v_pri_tap0);
      sum_hi = vmlal_high_s8(sum_hi, pri_far, v_pri_tap1);

      int8x16_t sec_sum = vdupq_n_s8(0);
      // Keep the 2-iteration loop un-unrolled to avoid vector spills.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (int k = 0; k < 2; ++k) {
        const int s1o = cdef_directions[dir + 2][k];
        const int s2o = cdef_directions[dir - 2][k];
        const int8x16_t sec0 = load_constrain_pair_minmax_4x4(
            in + s1o, in - s1o, s_lo, v_sec_threshold, v_sec_neg_damping, &min0,
            &min1, &max_u8);
        const int8x16_t sec1 = load_constrain_pair_minmax_4x4(
            in + s2o, in - s2o, s_lo, v_sec_threshold, v_sec_neg_damping, &min0,
            &min1, &max_u8);
        sec_sum = vaddq_s8(vaddq_s8(sec_sum, sec_sum), vaddq_s8(sec0, sec1));
      }

      sum_lo = vaddw_s8(sum_lo, vget_low_s8(sec_sum));
      sum_hi = vaddw_high_s8(sum_hi, sec_sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum_lo = vaddq_s16(sum_lo, vreinterpretq_s16_u16(vcltzq_s16(sum_lo)));
      sum_hi = vaddq_s16(sum_hi, vreinterpretq_s16_u16(vcltzq_s16(sum_hi)));
      const int16x8_t res0_s16 = vrsraq_n_s16(
          vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(s_lo))), sum_lo, 4);
      const int16x8_t res1_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(vmovl_high_u8(s_lo)), sum_hi, 4);

      const uint8x16_t min_u8 =
          vuzp1q_u8(vreinterpretq_u8_u16(min0), vreinterpretq_u8_u16(min1));
      uint8x16_t res_u8 =
          vcombine_u8(vqmovun_s16(res0_s16), vqmovun_s16(res1_s16));
      res_u8 = vminq_u8(vmaxq_u8(res_u8, min_u8), max_u8);

      store_u8x4_strided_x4(dst8, dstride, res_u8);

      in += 4 * CDEF_BSTRIDE;
      dst8 += 4 * (ptrdiff_t)dstride;
      h -= 4;
    } while (h != 0);
  }
}

// Secondary-only weights (4*2 + 4*1 = 12 < 16) give sec_sum in
// [12*(min-s), 12*(max-s)] (and [-120, 120]), so s + ((adj + 8) >> 4) stays
// strictly within [min, max] subset [0, 255] without explicit clamping.
static AOM_NOINLINE void cdef_filter_8_2_border_neon(
    void *dest, int dstride, const uint16_t *in, int pri_strength,
    int sec_strength, int dir, int pri_damping, int sec_damping,
    int coeff_shift, int block_width, int block_height) {
  (void)pri_strength;
  (void)pri_damping;
  (void)coeff_shift;
  const int adj_sec_damping =
      sec_strength ? AOMMAX(0, sec_damping - get_msb(sec_strength))
                   : sec_damping;
  const int s1o1 = cdef_directions[dir + 2][0];
  const int s1o2 = cdef_directions[dir + 2][1];
  const int s2o1 = cdef_directions[dir - 2][0];
  const int s2o2 = cdef_directions[dir - 2][1];

  const uint8x16_t v_sec_threshold = vdupq_n_u8((uint8_t)sec_strength);
  const int8x16_t v_sec_neg_damping = vdupq_n_s8((int8_t)(-adj_sec_damping));

  if (block_width == 8) {
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      const uint8x16_t s0 = vreinterpretq_u8_u16(vld1q_u16(in));
      const uint8x16_t s1 = vreinterpretq_u8_u16(vld1q_u16(in + CDEF_BSTRIDE));
      const uint8x16_t s_lo = vuzp1q_u8(s0, s1);

      const int8x16_t sec_n0 = load_constrain_pair_8x2(
          in + s1o1, in - s1o1, s_lo, v_sec_threshold, v_sec_neg_damping);
      const int8x16_t sec_n1 = load_constrain_pair_8x2(
          in + s2o1, in - s2o1, s_lo, v_sec_threshold, v_sec_neg_damping);
      const int8x16_t sec_near = vaddq_s8(sec_n0, sec_n1);

      const int8x16_t sec_f0 = load_constrain_pair_8x2(
          in + s1o2, in - s1o2, s_lo, v_sec_threshold, v_sec_neg_damping);
      const int8x16_t sec_f1 = load_constrain_pair_8x2(
          in + s2o2, in - s2o2, s_lo, v_sec_threshold, v_sec_neg_damping);
      const int8x16_t sec_sum =
          vaddq_s8(vaddq_s8(sec_near, sec_near), vaddq_s8(sec_f0, sec_f1));

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      const int8x16_t adj =
          vaddq_s8(sec_sum, vreinterpretq_s8_u8(vcltzq_s8(sec_sum)));
      const uint8x16_t res_u8 =
          vaddq_u8(s_lo, vreinterpretq_u8_s8(vrshrq_n_s8(adj, 4)));

      vst1_u8(dst8, vget_low_u8(res_u8));
      vst1_u8(dst8 + dstride, vget_high_u8(res_u8));

      in += 2 * CDEF_BSTRIDE;
      dst8 += 2 * (ptrdiff_t)dstride;
      h -= 2;
    } while (h != 0);
  } else {
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      uint16x8_t s0, s1;
      load_unaligned_u16_4x4(in, CDEF_BSTRIDE, &s0, &s1);
      const uint8x16_t s_lo =
          vuzp1q_u8(vreinterpretq_u8_u16(s0), vreinterpretq_u8_u16(s1));

      const int8x16_t sec_n0 = load_constrain_pair_4x4(
          in + s1o1, in - s1o1, s_lo, v_sec_threshold, v_sec_neg_damping);
      const int8x16_t sec_n1 = load_constrain_pair_4x4(
          in + s2o1, in - s2o1, s_lo, v_sec_threshold, v_sec_neg_damping);
      const int8x16_t sec_near = vaddq_s8(sec_n0, sec_n1);

      const int8x16_t sec_f0 = load_constrain_pair_4x4(
          in + s1o2, in - s1o2, s_lo, v_sec_threshold, v_sec_neg_damping);
      const int8x16_t sec_f1 = load_constrain_pair_4x4(
          in + s2o2, in - s2o2, s_lo, v_sec_threshold, v_sec_neg_damping);
      const int8x16_t sec_sum =
          vaddq_s8(vaddq_s8(sec_near, sec_near), vaddq_s8(sec_f0, sec_f1));

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      const int8x16_t adj =
          vaddq_s8(sec_sum, vreinterpretq_s8_u8(vcltzq_s8(sec_sum)));
      const uint8x16_t res_u8 =
          vaddq_u8(s_lo, vreinterpretq_u8_s8(vrshrq_n_s8(adj, 4)));

      store_u8x4_strided_x4(dst8, dstride, res_u8);

      in += 4 * CDEF_BSTRIDE;
      dst8 += 4 * (ptrdiff_t)dstride;
      h -= 4;
    } while (h != 0);
  }
}

void cdef_filter_8_0_neon(void *dest, int dstride, const uint16_t *in,
                          int pri_strength, int sec_strength, int dir,
                          int pri_damping, int sec_damping, int coeff_shift,
                          int block_width, int block_height) {
  assert(coeff_shift == 0);
  assert(dir >= 0 && dir < 8);
  assert(block_width == 4 || block_width == 8);
  assert(block_height == 4 || block_height == 8);
  assert(pri_strength >= 0 && pri_strength <= 63);
  assert(sec_strength >= 0 && sec_strength <= 10);
  assert(cdef_sec_taps[0] == 2 && cdef_sec_taps[1] == 1);
  const int adj_pri_damping =
      pri_strength ? AOMMAX(0, pri_damping - get_msb(pri_strength))
                   : pri_damping;
  const int adj_sec_damping =
      sec_strength ? AOMMAX(0, sec_damping - get_msb(sec_strength))
                   : sec_damping;
  assert(adj_pri_damping >= 0 && adj_pri_damping <= 7);
  assert(adj_sec_damping >= 0 && adj_sec_damping <= 7);
  if ((sec_strength << adj_sec_damping) > 32) {
    cdef_filter_8_0_border_neon(dest, dstride, in, pri_strength, sec_strength,
                                dir, pri_damping, sec_damping, coeff_shift,
                                block_width, block_height);
    return;
  }

  const int odd = pri_strength & 1;
  assert(cdef_pri_taps[odd][0] == 4 - odd && cdef_pri_taps[odd][1] == 2 + odd);
  const int8x16_t v_pri_tap0 = vdupq_n_s8((int8_t)(4 - odd));
  const int8x16_t v_pri_tap1 = vdupq_n_s8((int8_t)(2 + odd));
  const uint8x16_t v_pri_threshold = vdupq_n_u8((uint8_t)pri_strength);
  const int8x16_t v_pri_neg_damping = vdupq_n_s8((int8_t)(-adj_pri_damping));
  const uint8x16x2_t sec_lut =
      build_constrain_lut32(sec_strength, adj_sec_damping);

  if (block_width == 8) {
    DECLARE_ALIGNED(16, uint8_t, lo_buf[12 * 16]);
    if (unpack_cdef_w8_interior(in, block_height, lo_buf) != 0) {
      cdef_filter_8_0_border_neon(dest, dstride, in, pri_strength, sec_strength,
                                  dir, pri_damping, sec_damping, coeff_shift,
                                  block_width, block_height);
      return;
    }

    const int8_t (*const dirs)[2] = kCdefDirs16Padded + 2;
    const int po1 = dirs[dir][0];
    const int po2 = dirs[dir][1];
    const uint8_t *p = lo_buf + 2 * 16 + 2;
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      const uint8x16_t s = load_u8_8x2_s16(p);
      uint8x16_t min_u8 = s;
      uint8x16_t max_u8 = s;

      const int8x16_t pri_near = load_constrain_pair_minmax_u8_8x2(
          p + po1, p - po1, s, v_pri_threshold, v_pri_neg_damping, &min_u8,
          &max_u8);
      const int8x16_t pri_far = load_constrain_pair_minmax_u8_8x2(
          p + po2, p - po2, s, v_pri_threshold, v_pri_neg_damping, &min_u8,
          &max_u8);

      int16x8_t sum_lo =
          vmull_s8(vget_low_s8(pri_near), vget_low_s8(v_pri_tap0));
      sum_lo = vmlal_s8(sum_lo, vget_low_s8(pri_far), vget_low_s8(v_pri_tap1));
      int16x8_t sum_hi = vmull_high_s8(pri_near, v_pri_tap0);
      sum_hi = vmlal_high_s8(sum_hi, pri_far, v_pri_tap1);

      int8x16_t sec_sum = vdupq_n_s8(0);
      // Keep the 2-iteration loop un-unrolled to avoid vector spills.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (int k = 0; k < 2; ++k) {
        const int s1o = dirs[dir + 2][k];
        const int s2o = dirs[dir - 2][k];
        const int8x16_t sec0 = load_constrain_pair_minmax_tbl32_8x2(
            p + s1o, p - s1o, s, sec_lut, &min_u8, &max_u8);
        const int8x16_t sec1 = load_constrain_pair_minmax_tbl32_8x2(
            p + s2o, p - s2o, s, sec_lut, &min_u8, &max_u8);
        sec_sum = vaddq_s8(vaddq_s8(sec_sum, sec_sum), vaddq_s8(sec0, sec1));
      }

      sum_lo = vaddw_s8(sum_lo, vget_low_s8(sec_sum));
      sum_hi = vaddw_high_s8(sum_hi, sec_sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum_lo = vaddq_s16(sum_lo, vreinterpretq_s16_u16(vcltzq_s16(sum_lo)));
      sum_hi = vaddq_s16(sum_hi, vreinterpretq_s16_u16(vcltzq_s16(sum_hi)));
      const int16x8_t res0_s16 = vrsraq_n_s16(
          vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(s))), sum_lo, 4);
      const int16x8_t res1_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(vmovl_high_u8(s)), sum_hi, 4);

      uint8x16_t res_u8 =
          vcombine_u8(vqmovun_s16(res0_s16), vqmovun_s16(res1_s16));
      res_u8 = vminq_u8(vmaxq_u8(res_u8, min_u8), max_u8);

      vst1_u8(dst8, vget_low_u8(res_u8));
      vst1_u8(dst8 + dstride, vget_high_u8(res_u8));

      p += 2 * 16;
      dst8 += 2 * (ptrdiff_t)dstride;
      h -= 2;
    } while (h != 0);
  } else {
    DECLARE_ALIGNED(16, uint8_t, lo_buf[13 * 8]);
    if (unpack_cdef_w4_interior(in, block_height, lo_buf) != 0) {
      cdef_filter_8_0_border_neon(dest, dstride, in, pri_strength, sec_strength,
                                  dir, pri_damping, sec_damping, coeff_shift,
                                  block_width, block_height);
      return;
    }

    const int8_t (*const dirs)[2] = kCdefDirs8Padded + 2;
    const int po1 = dirs[dir][0];
    const int po2 = dirs[dir][1];
    const uint8_t *p = lo_buf + 2 * 8 + 2;
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      const uint8x16_t s = load_u8_4x4_s8(p);
      uint8x16_t min_u8 = s;
      uint8x16_t max_u8 = s;

      const int8x16_t pri_near = load_constrain_pair_minmax_u8_4x4(
          p + po1, p - po1, s, v_pri_threshold, v_pri_neg_damping, &min_u8,
          &max_u8);
      const int8x16_t pri_far = load_constrain_pair_minmax_u8_4x4(
          p + po2, p - po2, s, v_pri_threshold, v_pri_neg_damping, &min_u8,
          &max_u8);

      int16x8_t sum_lo =
          vmull_s8(vget_low_s8(pri_near), vget_low_s8(v_pri_tap0));
      sum_lo = vmlal_s8(sum_lo, vget_low_s8(pri_far), vget_low_s8(v_pri_tap1));
      int16x8_t sum_hi = vmull_high_s8(pri_near, v_pri_tap0);
      sum_hi = vmlal_high_s8(sum_hi, pri_far, v_pri_tap1);

      int8x16_t sec_sum = vdupq_n_s8(0);
      // Keep the 2-iteration loop un-unrolled to avoid vector spills.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (int k = 0; k < 2; ++k) {
        const int s1o = dirs[dir + 2][k];
        const int s2o = dirs[dir - 2][k];
        const int8x16_t sec0 = load_constrain_pair_minmax_tbl32_4x4(
            p + s1o, p - s1o, s, sec_lut, &min_u8, &max_u8);
        const int8x16_t sec1 = load_constrain_pair_minmax_tbl32_4x4(
            p + s2o, p - s2o, s, sec_lut, &min_u8, &max_u8);
        sec_sum = vaddq_s8(vaddq_s8(sec_sum, sec_sum), vaddq_s8(sec0, sec1));
      }

      sum_lo = vaddw_s8(sum_lo, vget_low_s8(sec_sum));
      sum_hi = vaddw_high_s8(sum_hi, sec_sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum_lo = vaddq_s16(sum_lo, vreinterpretq_s16_u16(vcltzq_s16(sum_lo)));
      sum_hi = vaddq_s16(sum_hi, vreinterpretq_s16_u16(vcltzq_s16(sum_hi)));
      const int16x8_t res0_s16 = vrsraq_n_s16(
          vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(s))), sum_lo, 4);
      const int16x8_t res1_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(vmovl_high_u8(s)), sum_hi, 4);

      uint8x16_t res_u8 =
          vcombine_u8(vqmovun_s16(res0_s16), vqmovun_s16(res1_s16));
      res_u8 = vminq_u8(vmaxq_u8(res_u8, min_u8), max_u8);

      store_u8x4_strided_x4(dst8, dstride, res_u8);

      p += 4 * 8;
      dst8 += 4 * (ptrdiff_t)dstride;
      h -= 4;
    } while (h != 0);
  }
}

void cdef_filter_8_1_neon(void *dest, int dstride, const uint16_t *in,
                          int pri_strength, int sec_strength, int dir,
                          int pri_damping, int sec_damping, int coeff_shift,
                          int block_width, int block_height) {
  (void)sec_strength;
  (void)sec_damping;
  assert(coeff_shift == 0);
  (void)coeff_shift;
  assert(dir >= 0 && dir < 8);
  assert(block_width == 4 || block_width == 8);
  assert(block_height == 4 || block_height == 8);
  assert(pri_strength >= 0 && pri_strength <= 63);
  const int adj_pri_damping =
      pri_strength ? AOMMAX(0, pri_damping - get_msb(pri_strength))
                   : pri_damping;
  assert(adj_pri_damping >= 0 && adj_pri_damping <= 7);

  const int po1 = cdef_directions[dir][0];
  const int po2 = cdef_directions[dir][1];
  const int odd = pri_strength & 1;
  assert(cdef_pri_taps[odd][0] == 4 - odd && cdef_pri_taps[odd][1] == 2 + odd);

  const int8x16_t v_pri_tap0 = vdupq_n_s8((int8_t)(4 - odd));
  const int8x16_t v_pri_tap1 = vdupq_n_s8((int8_t)(2 + odd));
  const uint8x16_t v_pri_threshold = vdupq_n_u8((uint8_t)pri_strength);
  const int8x16_t v_pri_neg_damping = vdupq_n_s8((int8_t)(-adj_pri_damping));

  if (block_width == 8) {
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      const uint16x8_t s0 = vld1q_u16(in);
      const uint16x8_t s1 = vld1q_u16(in + CDEF_BSTRIDE);
      const uint8x16_t s_lo =
          vuzp1q_u8(vreinterpretq_u8_u16(s0), vreinterpretq_u8_u16(s1));

      const int8x16_t pri_near = load_constrain_pair_8x2(
          in + po1, in - po1, s_lo, v_pri_threshold, v_pri_neg_damping);
      const int8x16_t pri_far = load_constrain_pair_8x2(
          in + po2, in - po2, s_lo, v_pri_threshold, v_pri_neg_damping);

      int16x8_t sum_lo =
          vmull_s8(vget_low_s8(pri_near), vget_low_s8(v_pri_tap0));
      sum_lo = vmlal_s8(sum_lo, vget_low_s8(pri_far), vget_low_s8(v_pri_tap1));
      int16x8_t sum_hi = vmull_high_s8(pri_near, v_pri_tap0);
      sum_hi = vmlal_high_s8(sum_hi, pri_far, v_pri_tap1);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum_lo = vaddq_s16(sum_lo, vreinterpretq_s16_u16(vcltzq_s16(sum_lo)));
      sum_hi = vaddq_s16(sum_hi, vreinterpretq_s16_u16(vcltzq_s16(sum_hi)));
      const int16x8_t res0_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(s0), sum_lo, 4);
      const int16x8_t res1_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(s1), sum_hi, 4);

      vst1_u8(dst8, vqmovun_s16(res0_s16));
      vst1_u8(dst8 + dstride, vqmovun_s16(res1_s16));

      in += 2 * CDEF_BSTRIDE;
      dst8 += 2 * (ptrdiff_t)dstride;
      h -= 2;
    } while (h != 0);
  } else {
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      uint16x8_t s0, s1;
      load_unaligned_u16_4x4(in, CDEF_BSTRIDE, &s0, &s1);
      const uint8x16_t s_lo =
          vuzp1q_u8(vreinterpretq_u8_u16(s0), vreinterpretq_u8_u16(s1));

      const int8x16_t pri_near = load_constrain_pair_4x4(
          in + po1, in - po1, s_lo, v_pri_threshold, v_pri_neg_damping);
      const int8x16_t pri_far = load_constrain_pair_4x4(
          in + po2, in - po2, s_lo, v_pri_threshold, v_pri_neg_damping);

      int16x8_t sum_lo =
          vmull_s8(vget_low_s8(pri_near), vget_low_s8(v_pri_tap0));
      sum_lo = vmlal_s8(sum_lo, vget_low_s8(pri_far), vget_low_s8(v_pri_tap1));
      int16x8_t sum_hi = vmull_high_s8(pri_near, v_pri_tap0);
      sum_hi = vmlal_high_s8(sum_hi, pri_far, v_pri_tap1);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum_lo = vaddq_s16(sum_lo, vreinterpretq_s16_u16(vcltzq_s16(sum_lo)));
      sum_hi = vaddq_s16(sum_hi, vreinterpretq_s16_u16(vcltzq_s16(sum_hi)));
      const int16x8_t res0_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(s0), sum_lo, 4);
      const int16x8_t res1_s16 =
          vrsraq_n_s16(vreinterpretq_s16_u16(s1), sum_hi, 4);

      const uint8x16_t res_u8 =
          vcombine_u8(vqmovun_s16(res0_s16), vqmovun_s16(res1_s16));
      store_u8x4_strided_x4(dst8, dstride, res_u8);

      in += 4 * CDEF_BSTRIDE;
      dst8 += 4 * (ptrdiff_t)dstride;
      h -= 4;
    } while (h != 0);
  }
}

// Secondary-only filter is a convex sum (2*(s0+s1) + (s2+s3) + 8 - off) >> 4
// with total tap weight 12 < 16 and sec_sum in [-120, 120] (adj in [-121,
// 120]), keeping res strictly inside [min(in), max(in)] subset [0, 255] without
// clamp.
void cdef_filter_8_2_neon(void *dest, int dstride, const uint16_t *in,
                          int pri_strength, int sec_strength, int dir,
                          int pri_damping, int sec_damping, int coeff_shift,
                          int block_width, int block_height) {
  assert(coeff_shift == 0);
  assert(dir >= 0 && dir < 8);
  assert(block_width == 4 || block_width == 8);
  assert(block_height == 4 || block_height == 8);
  assert(sec_strength >= 0 && sec_strength <= 10);
  assert(cdef_sec_taps[0] == 2 && cdef_sec_taps[1] == 1);
  const int adj_sec_damping =
      sec_strength ? AOMMAX(0, sec_damping - get_msb(sec_strength))
                   : sec_damping;
  assert(adj_sec_damping >= 0 && adj_sec_damping <= 7);
  // For 4x4 (a single 16-pixel pass), LUT setup and lo_buf unpacking do not
  // amortize; filter directly from the 16-bit buffer instead.
  if ((block_width == 4 && block_height == 4) ||
      (sec_strength << adj_sec_damping) > 32) {
    cdef_filter_8_2_border_neon(dest, dstride, in, pri_strength, sec_strength,
                                dir, pri_damping, sec_damping, coeff_shift,
                                block_width, block_height);
    return;
  }

  const uint8x16x2_t sec_lut =
      build_constrain_lut32(sec_strength, adj_sec_damping);

  if (block_width == 8) {
    DECLARE_ALIGNED(16, uint8_t, lo_buf[12 * 16]);
    if (unpack_cdef_w8_interior(in, block_height, lo_buf) != 0) {
      cdef_filter_8_2_border_neon(dest, dstride, in, pri_strength, sec_strength,
                                  dir, pri_damping, sec_damping, coeff_shift,
                                  block_width, block_height);
      return;
    }

    const int8_t (*const dirs)[2] = kCdefDirs16Padded + 2;
    const int s1o1 = dirs[dir + 2][0];
    const int s1o2 = dirs[dir + 2][1];
    const int s2o1 = dirs[dir - 2][0];
    const int s2o2 = dirs[dir - 2][1];

    const uint8_t *p = lo_buf + 2 * 16 + 2;
    uint8_t *dst8 = (uint8_t *)dest;
    int h = block_height;
    do {
      const uint8x16_t s = load_u8_8x2_s16(p);

      const int8x16_t sec_n0 =
          load_constrain_pair_tbl32_8x2(p + s1o1, p - s1o1, s, sec_lut);
      const int8x16_t sec_n1 =
          load_constrain_pair_tbl32_8x2(p + s2o1, p - s2o1, s, sec_lut);
      const int8x16_t sec_near = vaddq_s8(sec_n0, sec_n1);

      const int8x16_t sec_f0 =
          load_constrain_pair_tbl32_8x2(p + s1o2, p - s1o2, s, sec_lut);
      const int8x16_t sec_f1 =
          load_constrain_pair_tbl32_8x2(p + s2o2, p - s2o2, s, sec_lut);
      const int8x16_t sec_sum =
          vaddq_s8(vaddq_s8(sec_near, sec_near), vaddq_s8(sec_f0, sec_f1));

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      const int8x16_t adj =
          vaddq_s8(sec_sum, vreinterpretq_s8_u8(vcltzq_s8(sec_sum)));
      const uint8x16_t res_u8 =
          vaddq_u8(s, vreinterpretq_u8_s8(vrshrq_n_s8(adj, 4)));

      vst1_u8(dst8, vget_low_u8(res_u8));
      vst1_u8(dst8 + dstride, vget_high_u8(res_u8));

      p += 2 * 16;
      dst8 += 2 * (ptrdiff_t)dstride;
      h -= 2;
    } while (h != 0);
  } else {
    assert(block_height == 8);
    DECLARE_ALIGNED(16, uint8_t, lo_buf[13 * 8]);
    if (unpack_cdef_w4_interior(in, 8, lo_buf) != 0) {
      cdef_filter_8_2_border_neon(dest, dstride, in, pri_strength, sec_strength,
                                  dir, pri_damping, sec_damping, coeff_shift,
                                  block_width, block_height);
      return;
    }

    const int8_t (*const dirs)[2] = kCdefDirs8Padded + 2;
    const int s1o1 = dirs[dir + 2][0];
    const int s1o2 = dirs[dir + 2][1];
    const int s2o1 = dirs[dir - 2][0];
    const int s2o2 = dirs[dir - 2][1];

    const uint8_t *p = lo_buf + 2 * 8 + 2;
    uint8_t *dst8 = (uint8_t *)dest;
    int h = 8;
    do {
      const uint8x16_t s = load_u8_4x4_s8(p);

      const int8x16_t sec_n0 =
          load_constrain_pair_tbl32_4x4(p + s1o1, p - s1o1, s, sec_lut);
      const int8x16_t sec_n1 =
          load_constrain_pair_tbl32_4x4(p + s2o1, p - s2o1, s, sec_lut);
      const int8x16_t sec_near = vaddq_s8(sec_n0, sec_n1);

      const int8x16_t sec_f0 =
          load_constrain_pair_tbl32_4x4(p + s1o2, p - s1o2, s, sec_lut);
      const int8x16_t sec_f1 =
          load_constrain_pair_tbl32_4x4(p + s2o2, p - s2o2, s, sec_lut);
      const int8x16_t sec_sum =
          vaddq_s8(vaddq_s8(sec_near, sec_near), vaddq_s8(sec_f0, sec_f1));

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      const int8x16_t adj =
          vaddq_s8(sec_sum, vreinterpretq_s8_u8(vcltzq_s8(sec_sum)));
      const uint8x16_t res_u8 =
          vaddq_u8(s, vreinterpretq_u8_s8(vrshrq_n_s8(adj, 4)));

      store_u8x4_strided_x4(dst8, dstride, res_u8);

      p += 4 * 8;
      dst8 += 4 * (ptrdiff_t)dstride;
      h -= 4;
    } while (h != 0);
  }
}

#endif  // !(AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN)

void cdef_filter_8_3_neon(void *dest, int dstride, const uint16_t *in,
                          int pri_strength, int sec_strength, int dir,
                          int pri_damping, int sec_damping, int coeff_shift,
                          int block_width, int block_height) {
  (void)pri_strength;
  (void)sec_strength;
  (void)dir;
  (void)pri_damping;
  (void)sec_damping;
  (void)coeff_shift;
  (void)block_width;
  if (block_width == 8) {
    uint8_t *dst8 = (uint8_t *)dest;

    int h = block_height;
    do {
      const uint16x8_t s = vld1q_u16(in);
      const uint8x8_t res = vqmovn_u16(s);
      vst1_u8(dst8, res);

      in += CDEF_BSTRIDE;
      dst8 += dstride;
    } while (--h != 0);
  } else {
    uint8_t *dst8 = (uint8_t *)dest;

    int h = block_height;
    do {
      const uint16x8_t s = load_unaligned_u16_4x2(in, CDEF_BSTRIDE);
      const uint8x8_t res = vqmovn_u16(s);
      store_u8x4_strided_x2(dst8, dstride, res);

      in += 2 * CDEF_BSTRIDE;
      dst8 += 2 * dstride;
      h -= 2;
    } while (h != 0);
  }
}

void cdef_filter_16_0_neon(void *dest, int dstride, const uint16_t *in,
                           int pri_strength, int sec_strength, int dir,
                           int pri_damping, int sec_damping, int coeff_shift,
                           int block_width, int block_height) {
  uint16x8_t max, min;
  const uint16x8_t cdef_large_value_mask =
      vdupq_n_u16(((uint16_t)~CDEF_VERY_LARGE));
  const int po1 = cdef_directions[dir][0];
  const int po2 = cdef_directions[dir][1];
  const int s1o1 = cdef_directions[dir + 2][0];
  const int s1o2 = cdef_directions[dir + 2][1];
  const int s2o1 = cdef_directions[dir - 2][0];
  const int s2o2 = cdef_directions[dir - 2][1];
  const int *pri_taps = cdef_pri_taps[(pri_strength >> coeff_shift) & 1];
  const int *sec_taps = cdef_sec_taps;

  if (pri_strength) {
    pri_damping = AOMMAX(0, pri_damping - get_msb(pri_strength));
  }
  if (sec_strength) {
    sec_damping = AOMMAX(0, sec_damping - get_msb(sec_strength));
  }

  if (block_width == 8) {
    uint16_t *dst16 = (uint16_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = vld1q_u16(in);
      max = min = s;

      uint16x8_t pri_src[4];

      // Primary near taps
      pri_src[0] = vld1q_u16(in + po1);
      pri_src[1] = vld1q_u16(in - po1);

      // Primary far taps
      pri_src[2] = vld1q_u16(in + po2);
      pri_src[3] = vld1q_u16(in - po2);

      primary_filter(s, pri_src, pri_taps, pri_strength, pri_damping, &sum);

      uint16x8_t pri_min0 = vminq_u16(pri_src[0], pri_src[1]);
      uint16x8_t pri_min1 = vminq_u16(pri_src[2], pri_src[3]);
      pri_min0 = vminq_u16(pri_min0, pri_min1);
      min = vminq_u16(min, pri_min0);

      /* Convert CDEF_VERY_LARGE to 0 before calculating max. */
      pri_src[0] = vandq_u16(pri_src[0], cdef_large_value_mask);
      pri_src[1] = vandq_u16(pri_src[1], cdef_large_value_mask);
      pri_src[2] = vandq_u16(pri_src[2], cdef_large_value_mask);
      pri_src[3] = vandq_u16(pri_src[3], cdef_large_value_mask);

      uint16x8_t pri_max0 = vmaxq_u16(pri_src[0], pri_src[1]);
      uint16x8_t pri_max1 = vmaxq_u16(pri_src[2], pri_src[3]);
      pri_max0 = vmaxq_u16(pri_max0, pri_max1);
      max = vmaxq_u16(max, pri_max0);

      uint16x8_t sec_src[8];

      // Secondary near taps
      sec_src[0] = vld1q_u16(in + s1o1);
      sec_src[1] = vld1q_u16(in - s1o1);
      sec_src[2] = vld1q_u16(in + s2o1);
      sec_src[3] = vld1q_u16(in - s2o1);

      // Secondary far taps
      sec_src[4] = vld1q_u16(in + s1o2);
      sec_src[5] = vld1q_u16(in - s1o2);
      sec_src[6] = vld1q_u16(in + s2o2);
      sec_src[7] = vld1q_u16(in - s2o2);

      secondary_filter(s, sec_src, sec_taps, sec_strength, sec_damping, &sum);

      uint16x8_t sec_min0 = vminq_u16(sec_src[0], sec_src[1]);
      uint16x8_t sec_min1 = vminq_u16(sec_src[2], sec_src[3]);
      uint16x8_t sec_min2 = vminq_u16(sec_src[4], sec_src[5]);
      uint16x8_t sec_min3 = vminq_u16(sec_src[6], sec_src[7]);
      sec_min0 = vminq_u16(sec_min0, sec_min1);
      sec_min2 = vminq_u16(sec_min2, sec_min3);
      sec_min0 = vminq_u16(sec_min0, sec_min2);
      min = vminq_u16(min, sec_min0);

      /* Convert CDEF_VERY_LARGE to 0 before calculating max. */
      sec_src[0] = vandq_u16(sec_src[0], cdef_large_value_mask);
      sec_src[1] = vandq_u16(sec_src[1], cdef_large_value_mask);
      sec_src[2] = vandq_u16(sec_src[2], cdef_large_value_mask);
      sec_src[3] = vandq_u16(sec_src[3], cdef_large_value_mask);
      sec_src[4] = vandq_u16(sec_src[4], cdef_large_value_mask);
      sec_src[5] = vandq_u16(sec_src[5], cdef_large_value_mask);
      sec_src[6] = vandq_u16(sec_src[6], cdef_large_value_mask);
      sec_src[7] = vandq_u16(sec_src[7], cdef_large_value_mask);

      uint16x8_t sec_max0 = vmaxq_u16(sec_src[0], sec_src[1]);
      uint16x8_t sec_max1 = vmaxq_u16(sec_src[2], sec_src[3]);
      uint16x8_t sec_max2 = vmaxq_u16(sec_src[4], sec_src[5]);
      uint16x8_t sec_max3 = vmaxq_u16(sec_src[6], sec_src[7]);
      sec_max0 = vmaxq_u16(sec_max0, sec_max1);
      sec_max2 = vmaxq_u16(sec_max2, sec_max3);
      sec_max0 = vmaxq_u16(sec_max0, sec_max2);
      max = vmaxq_u16(max, sec_max0);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      int16x8_t res = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      res = vminq_s16(vmaxq_s16(res, vreinterpretq_s16_u16(min)),
                      vreinterpretq_s16_u16(max));

      vst1q_u16(dst16, vreinterpretq_u16_s16(res));

      in += CDEF_BSTRIDE;
      dst16 += dstride;
    } while (--h != 0);
  } else {
    uint16_t *dst16 = (uint16_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = load_unaligned_u16_4x2(in, CDEF_BSTRIDE);
      max = min = s;

      uint16x8_t pri_src[4];

      // Primary near taps
      pri_src[0] = load_unaligned_u16_4x2(in + po1, CDEF_BSTRIDE);
      pri_src[1] = load_unaligned_u16_4x2(in - po1, CDEF_BSTRIDE);

      // Primary far taps
      pri_src[2] = load_unaligned_u16_4x2(in + po2, CDEF_BSTRIDE);
      pri_src[3] = load_unaligned_u16_4x2(in - po2, CDEF_BSTRIDE);

      primary_filter(s, pri_src, pri_taps, pri_strength, pri_damping, &sum);

      uint16x8_t pri_min1 = vminq_u16(pri_src[0], pri_src[1]);
      uint16x8_t pri_min2 = vminq_u16(pri_src[2], pri_src[3]);
      pri_min1 = vminq_u16(pri_min1, pri_min2);
      min = vminq_u16(min, pri_min1);

      /* Convert CDEF_VERY_LARGE to 0 before calculating max. */
      pri_src[0] = vandq_u16(pri_src[0], cdef_large_value_mask);
      pri_src[1] = vandq_u16(pri_src[1], cdef_large_value_mask);
      pri_src[2] = vandq_u16(pri_src[2], cdef_large_value_mask);
      pri_src[3] = vandq_u16(pri_src[3], cdef_large_value_mask);
      uint16x8_t pri_max0 = vmaxq_u16(pri_src[0], pri_src[1]);
      uint16x8_t pri_max1 = vmaxq_u16(pri_src[2], pri_src[3]);
      pri_max0 = vmaxq_u16(pri_max0, pri_max1);
      max = vmaxq_u16(max, pri_max0);

      uint16x8_t sec_src[8];

      // Secondary near taps
      sec_src[0] = load_unaligned_u16_4x2(in + s1o1, CDEF_BSTRIDE);
      sec_src[1] = load_unaligned_u16_4x2(in - s1o1, CDEF_BSTRIDE);
      sec_src[2] = load_unaligned_u16_4x2(in + s2o1, CDEF_BSTRIDE);
      sec_src[3] = load_unaligned_u16_4x2(in - s2o1, CDEF_BSTRIDE);

      // Secondary far taps
      sec_src[4] = load_unaligned_u16_4x2(in + s1o2, CDEF_BSTRIDE);
      sec_src[5] = load_unaligned_u16_4x2(in - s1o2, CDEF_BSTRIDE);
      sec_src[6] = load_unaligned_u16_4x2(in + s2o2, CDEF_BSTRIDE);
      sec_src[7] = load_unaligned_u16_4x2(in - s2o2, CDEF_BSTRIDE);

      secondary_filter(s, sec_src, sec_taps, sec_strength, sec_damping, &sum);

      uint16x8_t sec_min0 = vminq_u16(sec_src[0], sec_src[1]);
      uint16x8_t sec_min1 = vminq_u16(sec_src[2], sec_src[3]);
      uint16x8_t sec_min2 = vminq_u16(sec_src[4], sec_src[5]);
      uint16x8_t sec_min3 = vminq_u16(sec_src[6], sec_src[7]);
      sec_min0 = vminq_u16(sec_min0, sec_min1);
      sec_min2 = vminq_u16(sec_min2, sec_min3);
      sec_min0 = vminq_u16(sec_min0, sec_min2);
      min = vminq_u16(min, sec_min0);

      /* Convert CDEF_VERY_LARGE to 0 before calculating max. */
      sec_src[0] = vandq_u16(sec_src[0], cdef_large_value_mask);
      sec_src[1] = vandq_u16(sec_src[1], cdef_large_value_mask);
      sec_src[2] = vandq_u16(sec_src[2], cdef_large_value_mask);
      sec_src[3] = vandq_u16(sec_src[3], cdef_large_value_mask);
      sec_src[4] = vandq_u16(sec_src[4], cdef_large_value_mask);
      sec_src[5] = vandq_u16(sec_src[5], cdef_large_value_mask);
      sec_src[6] = vandq_u16(sec_src[6], cdef_large_value_mask);
      sec_src[7] = vandq_u16(sec_src[7], cdef_large_value_mask);

      uint16x8_t sec_max0 = vmaxq_u16(sec_src[0], sec_src[1]);
      uint16x8_t sec_max1 = vmaxq_u16(sec_src[2], sec_src[3]);
      uint16x8_t sec_max2 = vmaxq_u16(sec_src[4], sec_src[5]);
      uint16x8_t sec_max3 = vmaxq_u16(sec_src[6], sec_src[7]);
      sec_max0 = vmaxq_u16(sec_max0, sec_max1);
      sec_max2 = vmaxq_u16(sec_max2, sec_max3);
      sec_max0 = vmaxq_u16(sec_max0, sec_max2);
      max = vmaxq_u16(max, sec_max0);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      int16x8_t res = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      res = vminq_s16(vmaxq_s16(res, vreinterpretq_s16_u16(min)),
                      vreinterpretq_s16_u16(max));

      store_u16x4_strided_x2(dst16, dstride, vreinterpretq_u16_s16(res));

      in += 2 * CDEF_BSTRIDE;
      dst16 += 2 * dstride;
      h -= 2;
    } while (h != 0);
  }
}

void cdef_filter_16_1_neon(void *dest, int dstride, const uint16_t *in,
                           int pri_strength, int sec_strength, int dir,
                           int pri_damping, int sec_damping, int coeff_shift,
                           int block_width, int block_height) {
  (void)sec_strength;
  (void)sec_damping;

  const int po1 = cdef_directions[dir][0];
  const int po2 = cdef_directions[dir][1];
  const int *pri_taps = cdef_pri_taps[(pri_strength >> coeff_shift) & 1];

  if (pri_strength) {
    pri_damping = AOMMAX(0, pri_damping - get_msb(pri_strength));
  }

  if (block_width == 8) {
    uint16_t *dst16 = (uint16_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = vld1q_u16(in);

      uint16x8_t tap[4];

      // Primary near taps
      tap[0] = vld1q_u16(in + po1);
      tap[1] = vld1q_u16(in - po1);

      // Primary far taps
      tap[2] = vld1q_u16(in + po2);
      tap[3] = vld1q_u16(in - po2);

      primary_filter(s, tap, pri_taps, pri_strength, pri_damping, &sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      const int16x8_t res = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      vst1q_u16(dst16, vreinterpretq_u16_s16(res));

      in += CDEF_BSTRIDE;
      dst16 += dstride;
    } while (--h != 0);
  } else {
    uint16_t *dst16 = (uint16_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum0 = vdupq_n_s16(0);
      int16x8_t sum1 = vdupq_n_s16(0);
      uint16x8_t s0, s1;
      load_unaligned_u16_4x4(in, CDEF_BSTRIDE, &s0, &s1);

      uint16x8_t pri_src0[4], pri_src1[4];

      // Primary near taps
      load_unaligned_u16_4x4(in + po1, CDEF_BSTRIDE, &pri_src0[0],
                             &pri_src1[0]);
      load_unaligned_u16_4x4(in - po1, CDEF_BSTRIDE, &pri_src0[1],
                             &pri_src1[1]);

      // Primary far taps
      load_unaligned_u16_4x4(in + po2, CDEF_BSTRIDE, &pri_src0[2],
                             &pri_src1[2]);
      load_unaligned_u16_4x4(in - po2, CDEF_BSTRIDE, &pri_src0[3],
                             &pri_src1[3]);

      primary_filter(s0, pri_src0, pri_taps, pri_strength, pri_damping, &sum0);
      primary_filter(s1, pri_src1, pri_taps, pri_strength, pri_damping, &sum1);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum0 = vaddq_s16(sum0,
                       vreinterpretq_s16_u16(vcltq_s16(sum0, vdupq_n_s16(0))));
      sum1 = vaddq_s16(sum1,
                       vreinterpretq_s16_u16(vcltq_s16(sum1, vdupq_n_s16(0))));
      const int16x8_t res0 = vrsraq_n_s16(vreinterpretq_s16_u16(s0), sum0, 4);
      const int16x8_t res1 = vrsraq_n_s16(vreinterpretq_s16_u16(s1), sum1, 4);

      store_u16x4_strided_x2(dst16, dstride, vreinterpretq_u16_s16(res0));
      store_u16x4_strided_x2(dst16 + 2 * dstride, dstride,
                             vreinterpretq_u16_s16(res1));

      in += 4 * CDEF_BSTRIDE;
      dst16 += 4 * dstride;
      h -= 4;
    } while (h != 0);
  }
}

void cdef_filter_16_2_neon(void *dest, int dstride, const uint16_t *in,
                           int pri_strength, int sec_strength, int dir,
                           int pri_damping, int sec_damping, int coeff_shift,
                           int block_width, int block_height) {
  (void)pri_strength;
  (void)pri_damping;
  (void)coeff_shift;

  const int s1o1 = cdef_directions[dir + 2][0];
  const int s1o2 = cdef_directions[dir + 2][1];
  const int s2o1 = cdef_directions[dir - 2][0];
  const int s2o2 = cdef_directions[dir - 2][1];
  const int *sec_taps = cdef_sec_taps;

  if (sec_strength) {
    sec_damping = AOMMAX(0, sec_damping - get_msb(sec_strength));
  }

  if (block_width == 8) {
    uint16_t *dst16 = (uint16_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = vld1q_u16(in);

      uint16x8_t sec_src[8];

      // Secondary near taps
      sec_src[0] = vld1q_u16(in + s1o1);
      sec_src[1] = vld1q_u16(in - s1o1);
      sec_src[2] = vld1q_u16(in + s2o1);
      sec_src[3] = vld1q_u16(in - s2o1);

      // Secondary far taps
      sec_src[4] = vld1q_u16(in + s1o2);
      sec_src[5] = vld1q_u16(in - s1o2);
      sec_src[6] = vld1q_u16(in + s2o2);
      sec_src[7] = vld1q_u16(in - s2o2);

      secondary_filter(s, sec_src, sec_taps, sec_strength, sec_damping, &sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      const int16x8_t res = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      vst1q_u16(dst16, vreinterpretq_u16_s16(res));

      in += CDEF_BSTRIDE;
      dst16 += dstride;
    } while (--h != 0);
  } else {
    uint16_t *dst16 = (uint16_t *)dest;

    int h = block_height;
    do {
      int16x8_t sum = vdupq_n_s16(0);
      uint16x8_t s = load_unaligned_u16_4x2(in, CDEF_BSTRIDE);

      uint16x8_t sec_src[8];

      // Secondary near taps
      sec_src[0] = load_unaligned_u16_4x2(in + s1o1, CDEF_BSTRIDE);
      sec_src[1] = load_unaligned_u16_4x2(in - s1o1, CDEF_BSTRIDE);
      sec_src[2] = load_unaligned_u16_4x2(in + s2o1, CDEF_BSTRIDE);
      sec_src[3] = load_unaligned_u16_4x2(in - s2o1, CDEF_BSTRIDE);

      // Secondary far taps
      sec_src[4] = load_unaligned_u16_4x2(in + s1o2, CDEF_BSTRIDE);
      sec_src[5] = load_unaligned_u16_4x2(in - s1o2, CDEF_BSTRIDE);
      sec_src[6] = load_unaligned_u16_4x2(in + s2o2, CDEF_BSTRIDE);
      sec_src[7] = load_unaligned_u16_4x2(in - s2o2, CDEF_BSTRIDE);

      secondary_filter(s, sec_src, sec_taps, sec_strength, sec_damping, &sum);

      // res = s + ((sum - (sum < 0) + 8) >> 4)
      sum =
          vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
      const int16x8_t res = vrsraq_n_s16(vreinterpretq_s16_u16(s), sum, 4);

      store_u16x4_strided_x2(dst16, dstride, vreinterpretq_u16_s16(res));

      in += 2 * CDEF_BSTRIDE;
      dst16 += 2 * dstride;
      h -= 2;
    } while (h != 0);
  }
}

void cdef_filter_16_3_neon(void *dest, int dstride, const uint16_t *in,
                           int pri_strength, int sec_strength, int dir,
                           int pri_damping, int sec_damping, int coeff_shift,
                           int block_width, int block_height) {
  (void)pri_strength;
  (void)sec_strength;
  (void)dir;
  (void)pri_damping;
  (void)sec_damping;
  (void)coeff_shift;
  (void)block_width;
  if (block_width == 8) {
    uint16_t *dst16 = (uint16_t *)dest;

    int h = block_height;
    do {
      const uint16x8_t s = vld1q_u16(in);
      vst1q_u16(dst16, s);

      in += CDEF_BSTRIDE;
      dst16 += dstride;
    } while (--h != 0);
  } else {
    uint16_t *dst16 = (uint16_t *)dest;

    int h = block_height;
    do {
      const uint16x8_t s = load_unaligned_u16_4x2(in, CDEF_BSTRIDE);
      store_u16x4_strided_x2(dst16, dstride, s);

      in += 2 * CDEF_BSTRIDE;
      dst16 += 2 * dstride;
      h -= 2;
    } while (h != 0);
  }
}
