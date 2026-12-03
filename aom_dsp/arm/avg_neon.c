/*
 * Copyright (c) 2019, Alliance for Open Media. All rights reserved.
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
#include <stdlib.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "aom/aom_integer.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/sum_neon.h"
#include "aom_dsp/arm/transpose_neon.h"
#include "aom_ports/mem.h"

unsigned int aom_avg_4x4_neon(const uint8_t *p, int stride) {
  const uint8x8_t s0 = load_unaligned_u8(p, stride);
  const uint8x8_t s1 = load_unaligned_u8(p + 2 * stride, stride);

  const uint32_t sum = horizontal_add_u16x8(vaddl_u8(s0, s1));
  return (sum + (1 << 3)) >> 4;
}

unsigned int aom_avg_8x8_neon(const uint8_t *p, int stride) {
  uint8x8_t s0 = vld1_u8(p);
  p += stride;
  uint8x8_t s1 = vld1_u8(p);
  p += stride;
  uint16x8_t acc = vaddl_u8(s0, s1);

  int i = 0;
  do {
    const uint8x8_t si = vld1_u8(p);
    p += stride;
    acc = vaddw_u8(acc, si);
  } while (++i < 6);

  const uint32_t sum = horizontal_add_u16x8(acc);
  return (sum + (1 << 5)) >> 6;
}

void aom_avg_8x8_quad_neon(const uint8_t *s, int p, int x16_idx, int y16_idx,
                           int *avg) {
  avg[0] = aom_avg_8x8_neon(s + y16_idx * p + x16_idx, p);
  avg[1] = aom_avg_8x8_neon(s + y16_idx * p + (x16_idx + 8), p);
  avg[2] = aom_avg_8x8_neon(s + (y16_idx + 8) * p + x16_idx, p);
  avg[3] = aom_avg_8x8_neon(s + (y16_idx + 8) * p + (x16_idx + 8), p);
}

static inline uint16x8_t load_abs_s16(const int16_t *p) {
  return vreinterpretq_u16_s16(vabsq_s16(vld1q_s16(p)));
}

// coeff: 16 bits, dynamic range [-32640, 32640].
// |coeff[i]| + |coeff[i + 8]| <= 65280 fits in uint16_t without wrapping.
// length: value range {16, 32, 64, 128, 256, 512, 1024}.
int aom_satd_lp_neon(const int16_t *coeff, int length) {
  assert(length == 16 || (length >= 32 && length % 32 == 0));
  const uint16x8_t sum0 =
      vaddq_u16(load_abs_s16(coeff), load_abs_s16(coeff + 8));
  if (length == 16) {
    return (int)horizontal_add_u16x8(sum0);
  }

  uint32x4_t acc0 = vpaddlq_u16(sum0);
  uint32x4_t acc1 = vpaddlq_u16(
      vaddq_u16(load_abs_s16(coeff + 16), load_abs_s16(coeff + 24)));

  length -= 32;
  coeff += 32;

  while (length != 0) {
    acc0 = vpadalq_u16(acc0,
                       vaddq_u16(load_abs_s16(coeff), load_abs_s16(coeff + 8)));
    acc1 = vpadalq_u16(
        acc1, vaddq_u16(load_abs_s16(coeff + 16), load_abs_s16(coeff + 24)));

    length -= 32;
    coeff += 32;
  }

  return (int)horizontal_add_u32x4(vaddq_u32(acc0, acc1));
}

void aom_int_pro_row_neon(int16_t *hbuf, const uint8_t *ref,
                          const int ref_stride, const int width,
                          const int height, int norm_factor) {
  assert(width % 16 == 0);
  assert(height % 4 == 0);

  const int16x8_t neg_norm_factor = vdupq_n_s16(-norm_factor);
  uint16x8_t sum_lo[2], sum_hi[2];

  int w = 0;
  do {
    const uint8_t *r = ref + w;
    uint8x16_t r0 = vld1q_u8(r + 0 * ref_stride);
    uint8x16_t r1 = vld1q_u8(r + 1 * ref_stride);
    uint8x16_t r2 = vld1q_u8(r + 2 * ref_stride);
    uint8x16_t r3 = vld1q_u8(r + 3 * ref_stride);

    sum_lo[0] = vaddl_u8(vget_low_u8(r0), vget_low_u8(r1));
    sum_hi[0] = vaddl_u8(vget_high_u8(r0), vget_high_u8(r1));
    sum_lo[1] = vaddl_u8(vget_low_u8(r2), vget_low_u8(r3));
    sum_hi[1] = vaddl_u8(vget_high_u8(r2), vget_high_u8(r3));

    r += 4 * ref_stride;

    for (int h = height - 4; h != 0; h -= 4) {
      r0 = vld1q_u8(r + 0 * ref_stride);
      r1 = vld1q_u8(r + 1 * ref_stride);
      r2 = vld1q_u8(r + 2 * ref_stride);
      r3 = vld1q_u8(r + 3 * ref_stride);

      uint16x8_t tmp0_lo = vaddl_u8(vget_low_u8(r0), vget_low_u8(r1));
      uint16x8_t tmp0_hi = vaddl_u8(vget_high_u8(r0), vget_high_u8(r1));
      uint16x8_t tmp1_lo = vaddl_u8(vget_low_u8(r2), vget_low_u8(r3));
      uint16x8_t tmp1_hi = vaddl_u8(vget_high_u8(r2), vget_high_u8(r3));

      sum_lo[0] = vaddq_u16(sum_lo[0], tmp0_lo);
      sum_hi[0] = vaddq_u16(sum_hi[0], tmp0_hi);
      sum_lo[1] = vaddq_u16(sum_lo[1], tmp1_lo);
      sum_hi[1] = vaddq_u16(sum_hi[1], tmp1_hi);

      r += 4 * ref_stride;
    }

    sum_lo[0] = vaddq_u16(sum_lo[0], sum_lo[1]);
    sum_hi[0] = vaddq_u16(sum_hi[0], sum_hi[1]);

    const int16x8_t avg0 =
        vshlq_s16(vreinterpretq_s16_u16(sum_lo[0]), neg_norm_factor);
    const int16x8_t avg1 =
        vshlq_s16(vreinterpretq_s16_u16(sum_hi[0]), neg_norm_factor);

    vst1q_s16(hbuf + w, avg0);
    vst1q_s16(hbuf + w + 8, avg1);
    w += 16;
  } while (w < width);
}

void aom_int_pro_col_neon(int16_t *vbuf, const uint8_t *ref,
                          const int ref_stride, const int width,
                          const int height, int norm_factor) {
  assert(width % 16 == 0);
  assert(height % 4 == 0);

  const int16x4_t neg_norm_factor = vdup_n_s16(-norm_factor);
  uint16x8_t sum[4];

  int h = 0;
  do {
    sum[0] = vpaddlq_u8(vld1q_u8(ref + 0 * ref_stride));
    sum[1] = vpaddlq_u8(vld1q_u8(ref + 1 * ref_stride));
    sum[2] = vpaddlq_u8(vld1q_u8(ref + 2 * ref_stride));
    sum[3] = vpaddlq_u8(vld1q_u8(ref + 3 * ref_stride));

    for (int w = 16; w < width; w += 16) {
      sum[0] = vpadalq_u8(sum[0], vld1q_u8(ref + 0 * ref_stride + w));
      sum[1] = vpadalq_u8(sum[1], vld1q_u8(ref + 1 * ref_stride + w));
      sum[2] = vpadalq_u8(sum[2], vld1q_u8(ref + 2 * ref_stride + w));
      sum[3] = vpadalq_u8(sum[3], vld1q_u8(ref + 3 * ref_stride + w));
    }

    uint16x4_t sum_4d = vmovn_u32(horizontal_add_4d_u16x8(sum));
    int16x4_t avg = vshl_s16(vreinterpret_s16_u16(sum_4d), neg_norm_factor);
    vst1_s16(vbuf + h, avg);

    ref += 4 * ref_stride;
    h += 4;
  } while (h < height);
}

// coeff: 20 bits, dynamic range [-524287, 524287].
// length: value range {16, 32, 64, 128, 256, 512, 1024}.
int aom_satd_neon(const tran_low_t *coeff, int length) {
  assert(length == 16 || (length >= 32 && length % 32 == 0));
  if (length == 16) {
    const int32x4_t s0 = vld1q_s32(&coeff[0]);
    const int32x4_t s1 = vld1q_s32(&coeff[4]);
    const int32x4_t s2 = vld1q_s32(&coeff[8]);
    const int32x4_t s3 = vld1q_s32(&coeff[12]);

    const int32x4_t a0 = vabsq_s32(s0);
    const int32x4_t a1 = vabsq_s32(s1);
    const int32x4_t a2 = vabsq_s32(s2);
    const int32x4_t a3 = vabsq_s32(s3);

    return horizontal_add_s32x4(
        vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
  }

  const int32x4_t init0 = vld1q_s32(&coeff[0]);
  const int32x4_t init1 = vld1q_s32(&coeff[4]);
  const int32x4_t init2 = vld1q_s32(&coeff[8]);
  const int32x4_t init3 = vld1q_s32(&coeff[12]);
  const int32x4_t init4 = vld1q_s32(&coeff[16]);
  const int32x4_t init5 = vld1q_s32(&coeff[20]);
  const int32x4_t init6 = vld1q_s32(&coeff[24]);
  const int32x4_t init7 = vld1q_s32(&coeff[28]);

  int32x4_t acc0 = vaddq_s32(vabsq_s32(init0), vabsq_s32(init4));
  int32x4_t acc1 = vaddq_s32(vabsq_s32(init1), vabsq_s32(init5));
  int32x4_t acc2 = vaddq_s32(vabsq_s32(init2), vabsq_s32(init6));
  int32x4_t acc3 = vaddq_s32(vabsq_s32(init3), vabsq_s32(init7));

  length -= 32;
  coeff += 32;

  while (length != 0) {
    const int32x4_t s0 = vld1q_s32(&coeff[0]);
    const int32x4_t s1 = vld1q_s32(&coeff[4]);
    const int32x4_t s2 = vld1q_s32(&coeff[8]);
    const int32x4_t s3 = vld1q_s32(&coeff[12]);
    const int32x4_t s4 = vld1q_s32(&coeff[16]);
    const int32x4_t s5 = vld1q_s32(&coeff[20]);
    const int32x4_t s6 = vld1q_s32(&coeff[24]);
    const int32x4_t s7 = vld1q_s32(&coeff[28]);

    const int32x4_t sum0 = vaddq_s32(vabsq_s32(s0), vabsq_s32(s4));
    const int32x4_t sum1 = vaddq_s32(vabsq_s32(s1), vabsq_s32(s5));
    const int32x4_t sum2 = vaddq_s32(vabsq_s32(s2), vabsq_s32(s6));
    const int32x4_t sum3 = vaddq_s32(vabsq_s32(s3), vabsq_s32(s7));

    acc0 = vaddq_s32(acc0, sum0);
    acc1 = vaddq_s32(acc1, sum1);
    acc2 = vaddq_s32(acc2, sum2);
    acc3 = vaddq_s32(acc3, sum3);

    length -= 32;
    coeff += 32;
  }

  // satd: 30 bits, dynamic range [-524287 * 1024, 524287 * 1024]
  return horizontal_add_s32x4(
      vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
}

int aom_vector_var_neon(const int16_t *ref, const int16_t *src, int bwl) {
  assert(bwl >= 2 && bwl <= 5);
  int width = 4 << bwl;

  int16x8_t r = vld1q_s16(ref);
  int16x8_t s = vld1q_s16(src);

  // diff: dynamic range [-510, 510] 10 (signed) bits.
  int16x8_t diff = vsubq_s16(r, s);
  // v_mean: dynamic range 16 * diff -> [-8160, 8160], 14 (signed) bits.
  int16x8_t v_mean = diff;
  // v_sse: dynamic range 2 * 16 * diff^2 -> [0, 8,323,200], 24 (signed) bits.
  int32x4_t v_sse[2];
  v_sse[0] = vmull_s16(vget_low_s16(diff), vget_low_s16(diff));
  v_sse[1] = vmull_s16(vget_high_s16(diff), vget_high_s16(diff));

  ref += 8;
  src += 8;
  width -= 8;

  do {
    r = vld1q_s16(ref);
    s = vld1q_s16(src);

    diff = vsubq_s16(r, s);
    v_mean = vaddq_s16(v_mean, diff);

    v_sse[0] = vmlal_s16(v_sse[0], vget_low_s16(diff), vget_low_s16(diff));
    v_sse[1] = vmlal_s16(v_sse[1], vget_high_s16(diff), vget_high_s16(diff));

    ref += 8;
    src += 8;
    width -= 8;
  } while (width != 0);

  // Dynamic range [0, 65280], 16 (unsigned) bits.
  const uint32_t mean_abs = abs(horizontal_add_s16x8(v_mean));
  const int32_t sse = horizontal_add_s32x4(vaddq_s32(v_sse[0], v_sse[1]));

  // (mean_abs * mean_abs): dynamic range 32 (unsigned) bits.
  return sse - ((mean_abs * mean_abs) >> (bwl + 2));
}

static inline void vector_xcorr_accumulate_x16(int32x4_t sum[4],
                                               const int16_t *ref,
                                               int16x4_t src) {
  const int16x8_t r0 = vld1q_s16(ref);
  const int16x8_t r1 = vld1q_s16(ref + 8);

  sum[0] = vmlal_s16(sum[0], vget_low_s16(r0), src);
  sum[1] = vmlal_s16(sum[1], vget_high_s16(r0), src);
  sum[2] = vmlal_s16(sum[2], vget_low_s16(r1), src);
  sum[3] = vmlal_s16(sum[3], vget_high_s16(r1), src);
}

// ref: [0 - 510]
// src: [0 - 510]
// bwl: {2, 3, 4, 5}
void aom_vector_xcorr_x16_neon(const int16_t *ref, const int16_t *src, int bwl,
                               int32_t *xcorr) {
  assert(bwl >= 2 && bwl <= 5);
  const int width = 4 << bwl;
  // Each lane holds one of 16 consecutive ref offsets. Several sets of
  // accumulators hide the multiply-accumulate latency. Armv7 has only 16 Neon
  // registers, so it uses two sets to avoid spills.
#if AOM_ARCH_AARCH64
  enum { kSets = 4 };
#else
  enum { kSets = 2 };
#endif
  int32x4_t sum[kSets][4];
  for (int j = 0; j < kSets; ++j) {
    for (int k = 0; k < 4; ++k) sum[j][k] = vdupq_n_s32(0);
  }

  for (int i = 0; i < width; i += 4) {
    const int16x4_t s = vld1_s16(src + i);
    vector_xcorr_accumulate_x16(sum[0], ref + i + 0, vdup_lane_s16(s, 0));
    vector_xcorr_accumulate_x16(sum[1], ref + i + 1, vdup_lane_s16(s, 1));
    vector_xcorr_accumulate_x16(sum[2 % kSets], ref + i + 2,
                                vdup_lane_s16(s, 2));
    vector_xcorr_accumulate_x16(sum[3 % kSets], ref + i + 3,
                                vdup_lane_s16(s, 3));
  }

  // xcorr: dynamic range 25 bits.
  for (int k = 0; k < 4; ++k) {
    int32x4_t total = sum[0][k];
    for (int j = 1; j < kSets; ++j) total = vaddq_s32(total, sum[j][k]);
    vst1q_s32(xcorr + 4 * k, total);
  }
}

static inline uint32_t vector_sad_neon(const int16_t *ref, const int16_t *src,
                                       int width) {
  uint16x8_t sad = vdupq_n_u16(0);
  for (int i = 0; i < width; i += 8) {
    sad = vabaq_u16(sad, vreinterpretq_u16_s16(vld1q_s16(ref + i)),
                    vreinterpretq_u16_s16(vld1q_s16(src + i)));
  }
  return horizontal_add_u16x8(sad);
}

static inline bool any_lane_set_u16x8(uint16x8_t a) {
#if AOM_ARCH_AARCH64
  return vmaxvq_u16(a) != 0;
#else
  const uint64x2_t b = vreinterpretq_u64_u16(a);
  return (vgetq_lane_u64(b, 0) | vgetq_lane_u64(b, 1)) != 0;
#endif
}

// Sad of the sums of 4 entries for 16 offsets, lanes of lo and hi. ref4[n] is
// the sum of 4 ref entries from n on.
static AOM_FORCE_INLINE void vector_sad4_x16(const uint16_t *ref4,
                                             const uint16x8_t *src4, int groups,
                                             uint16x8_t *lo, uint16x8_t *hi) {
  uint16x8_t sum[4] = { vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0),
                        vdupq_n_u16(0) };
  for (int g = 0; g < groups; g += 2) {
    const uint16x8_t r0 = vld1q_u16(ref4 + 4 * g);
    const uint16x8_t r1 = vld1q_u16(ref4 + 4 * g + 4);
    const uint16x8_t r2 = vld1q_u16(ref4 + 4 * g + 8);
    const uint16x8_t r3 = vld1q_u16(ref4 + 4 * g + 12);
    sum[0] = vabaq_u16(sum[0], r0, src4[g]);
    sum[1] = vabaq_u16(sum[1], r1, src4[g + 1]);
    sum[2] = vabaq_u16(sum[2], r2, src4[g]);
    sum[3] = vabaq_u16(sum[3], r3, src4[g + 1]);
  }
  *lo = vaddq_u16(sum[0], sum[1]);
  *hi = vaddq_u16(sum[2], sum[3]);
}

static AOM_FORCE_INLINE bool vector_sad_below_neon(const int16_t *ref,
                                                   const int16_t *src, int bwl,
                                                   int num, int max_sad) {
  const int width = 4 << bwl;
  const int groups = width >> 2;
  // Sums of 4 entries: dynamic range [0, 2040], so the sad of up to 32 of
  // them fits in 16 bits.
  uint16x8_t src4[32];
  for (int g = 0; g < groups; ++g) {
    src4[g] = vdupq_n_u16(src[4 * g] + src[4 * g + 1] + src[4 * g + 2] +
                          src[4 * g + 3]);
  }
  const uint16x8_t limit = vdupq_n_u16((uint16_t)max_sad);
  const uint16x8_t lane = vcombine_u16(vcreate_u16(0x0003000200010000ULL),
                                       vcreate_u16(0x0007000600050004ULL));

  enum { kTile = 512 };
  uint16_t ref4[kTile + 128 + 16];
  for (int t0 = 0; t0 < num; t0 += kTile) {
    const int tile = AOMMIN(kTile, num - t0);
    const int16_t *r = ref + t0;
    const int num4 = tile + width - 4;
    int n = 0;
    for (; n + 8 <= num4; n += 8) {
      const int16x8_t a = vaddq_s16(vld1q_s16(r + n), vld1q_s16(r + n + 1));
      const int16x8_t b = vaddq_s16(vld1q_s16(r + n + 2), vld1q_s16(r + n + 3));
      vst1q_u16(ref4 + n, vreinterpretq_u16_s16(vaddq_s16(a, b)));
    }
    // The tail and the padding read by the lanes past the tile.
    for (; n < num4 + 16; ++n) {
      ref4[n] = n < num4 ? r[n] + r[n + 1] + r[n + 2] + r[n + 3] : 0;
    }

    for (int b = 0; b < tile; b += 16) {
      uint16x8_t lo, hi;
      vector_sad4_x16(ref4 + b, src4, groups, &lo, &hi);
      const uint16x8_t valid_lo = vcltq_u16(lane, vdupq_n_u16(tile - b));
      const uint16x8_t valid_hi =
          vcltq_u16(vaddq_u16(lane, vdupq_n_u16(8)), vdupq_n_u16(tile - b));
      const uint16x8_t below_lo = vandq_u16(vcltq_u16(lo, limit), valid_lo);
      const uint16x8_t below_hi = vandq_u16(vcltq_u16(hi, limit), valid_hi);
      if (!any_lane_set_u16x8(vorrq_u16(below_lo, below_hi))) continue;

      // The bound is below max_sad, so check the full sad.
      uint16_t below[16];
      vst1q_u16(below, below_lo);
      vst1q_u16(below + 8, below_hi);
      for (int k = 0; k < 16; ++k) {
        if (below[k] &&
            vector_sad_neon(r + b + k, src, width) < (uint32_t)max_sad) {
          return true;
        }
      }
    }
  }
  return false;
}

bool aom_vector_sad_below_neon(const int16_t *ref, const int16_t *src, int bwl,
                               int num, int max_sad) {
  assert(bwl >= 2 && bwl <= 5);
  // The 16 bit sums need max_sad to fit.
  if (max_sad > UINT16_MAX) {
    return aom_vector_sad_below_c(ref, src, bwl, num, max_sad);
  }
  if (max_sad <= 0) return false;
  // Constant widths let the compiler unroll the group loop.
  switch (bwl) {
    case 2: return vector_sad_below_neon(ref, src, 2, num, max_sad);
    case 3: return vector_sad_below_neon(ref, src, 3, num, max_sad);
    case 4: return vector_sad_below_neon(ref, src, 4, num, max_sad);
    default: return vector_sad_below_neon(ref, src, 5, num, max_sad);
  }
}

void aom_minmax_8x8_neon(const uint8_t *a, int a_stride, const uint8_t *b,
                         int b_stride, int *min, int *max) {
  // Load and concatenate.
  const uint8x16_t a01 = load_u8_8x2(a + 0 * a_stride, a_stride);
  const uint8x16_t a23 = load_u8_8x2(a + 2 * a_stride, a_stride);
  const uint8x16_t a45 = load_u8_8x2(a + 4 * a_stride, a_stride);
  const uint8x16_t a67 = load_u8_8x2(a + 6 * a_stride, a_stride);

  const uint8x16_t b01 = load_u8_8x2(b + 0 * b_stride, b_stride);
  const uint8x16_t b23 = load_u8_8x2(b + 2 * b_stride, b_stride);
  const uint8x16_t b45 = load_u8_8x2(b + 4 * b_stride, b_stride);
  const uint8x16_t b67 = load_u8_8x2(b + 6 * b_stride, b_stride);

  // Absolute difference.
  const uint8x16_t ab01_diff = vabdq_u8(a01, b01);
  const uint8x16_t ab23_diff = vabdq_u8(a23, b23);
  const uint8x16_t ab45_diff = vabdq_u8(a45, b45);
  const uint8x16_t ab67_diff = vabdq_u8(a67, b67);

  // Max values between the Q vectors.
  const uint8x16_t ab0123_max = vmaxq_u8(ab01_diff, ab23_diff);
  const uint8x16_t ab4567_max = vmaxq_u8(ab45_diff, ab67_diff);
  const uint8x16_t ab0123_min = vminq_u8(ab01_diff, ab23_diff);
  const uint8x16_t ab4567_min = vminq_u8(ab45_diff, ab67_diff);

  const uint8x16_t ab07_max = vmaxq_u8(ab0123_max, ab4567_max);
  const uint8x16_t ab07_min = vminq_u8(ab0123_min, ab4567_min);

#if AOM_ARCH_AARCH64
  *min = *max = 0;  // Clear high bits
  *((uint8_t *)max) = vmaxvq_u8(ab07_max);
  *((uint8_t *)min) = vminvq_u8(ab07_min);
#else
  // Split into 64-bit vectors and execute pairwise min/max.
  uint8x8_t ab_max = vmax_u8(vget_high_u8(ab07_max), vget_low_u8(ab07_max));
  uint8x8_t ab_min = vmin_u8(vget_high_u8(ab07_min), vget_low_u8(ab07_min));

  // Enough runs of vpmax/min propagate the max/min values to every position.
  ab_max = vpmax_u8(ab_max, ab_max);
  ab_min = vpmin_u8(ab_min, ab_min);

  ab_max = vpmax_u8(ab_max, ab_max);
  ab_min = vpmin_u8(ab_min, ab_min);

  ab_max = vpmax_u8(ab_max, ab_max);
  ab_min = vpmin_u8(ab_min, ab_min);

  *min = *max = 0;  // Clear high bits
  // Store directly to avoid costly neon->gpr transfer.
  vst1_lane_u8((uint8_t *)max, ab_max, 0);
  vst1_lane_u8((uint8_t *)min, ab_min, 0);
#endif
}
