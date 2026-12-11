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
#include <immintrin.h>
#include <stdint.h>

#include "config/av1_rtcd.h"

#include "av1/common/warped_motion.h"

#if defined(__GNUC__) || defined(__clang__)
#define AOM_HBD_WARP_HOT __attribute__((hot))
#else
#define AOM_HBD_WARP_HOT
#endif

// Split masks for 256-bit 32-bit lane order [0, 2, 4, 6 | 1, 3, 5, 7]. Row n
// selects the second filter for output pixels n..7.
// clang-format off
DECLARE_ALIGNED(32, static const int32_t, kHbdWarpSplitMask32[8][8]) = {
  { 0, 0, 0, 0, 0, 0, 0, 0 },
  { 0, -1, -1, -1, -1, -1, -1, -1 },
  { 0, -1, -1, -1, 0, -1, -1, -1 },
  { 0, 0, -1, -1, 0, -1, -1, -1 },
  { 0, 0, -1, -1, 0, 0, -1, -1 },
  { 0, 0, 0, -1, 0, 0, -1, -1 },
  { 0, 0, 0, -1, 0, 0, 0, -1 },
  { 0, 0, 0, 0, 0, 0, 0, -1 },
};
// clang-format on

typedef struct {
  __m256i c01, c23, c45, c67;
  __m256i offs;
  int32_t lo;
  int32_t hi;
  int step;
  uint32_t recip;
} HbdWarpCoeffCache;

static AOM_FORCE_INLINE void hbd_warp_cache_init(HbdWarpCoeffCache *cc,
                                                 int step) {
  const int abs_s = step < 0 ? -step : step;
  cc->step = step;
  cc->recip = (abs_s > 0 && abs_s < (1 << WARPEDDIFF_PREC_BITS))
                  ? (((1u << 20) / (uint32_t)abs_s) + 1u)
                  : 0u;
  cc->lo = 1;
  cc->hi = 0;
  cc->offs = _mm256_setr_epi32(0, step, 2 * step, 3 * step, 4 * step, 5 * step,
                               6 * step, 7 * step);
  cc->c01 = cc->c23 = cc->c45 = cc->c67 = _mm256_setzero_si256();
}

static AOM_FORCE_INLINE void hbd_warp_cache_update(HbdWarpCoeffCache *cc,
                                                   int32_t s) {
  const int32_t kMask = (1 << WARPEDDIFF_PREC_BITS) - 1;
  const int step = cc->step;
  const uint32_t p0 = (uint32_t)s >> WARPEDDIFF_PREC_BITS;
  const uint32_t p7 = (uint32_t)(s + 7 * step) >> WARPEDDIFF_PREC_BITS;
  const int32_t r0 = s & kMask;

  if (p0 == p7) {
    const int32_t base = s - r0;
    const int32_t s7 = 7 * step;
    cc->lo = (step >= 0) ? base : (base - s7);
    cc->hi = (step >= 0) ? (base + kMask - s7) : (base + kMask);
    const __m128i f = _mm_loadu_si128((const __m128i *)av1_warped_filter[p0]);
    cc->c01 = _mm256_broadcastd_epi32(f);
    cc->c23 = _mm256_broadcastd_epi32(_mm_shuffle_epi32(f, 0x55));
    cc->c45 = _mm256_broadcastd_epi32(_mm_shuffle_epi32(f, 0xaa));
    cc->c67 = _mm256_broadcastd_epi32(_mm_shuffle_epi32(f, 0xff));
    return;
  }
  if (p7 == p0 + 1) {
    const uint32_t sp = (((uint32_t)(kMask - r0) * cc->recip) >> 20) + 1u;
    const int32_t isp = (int32_t)sp;
    const int32_t min_s = r0 + isp * step - (1 << WARPEDDIFF_PREC_BITS);
    const int32_t min_r = r0 < min_s ? r0 : min_s;
    const int32_t r_prev = r0 + (isp - 1) * step;
    const int32_t r_last = r0 + 7 * step - (1 << WARPEDDIFF_PREC_BITS);
    const int32_t max_r = r_prev > r_last ? r_prev : r_last;
    cc->lo = s - min_r;
    cc->hi = s + kMask - max_r;
    const __m128i f0 = _mm_loadu_si128((const __m128i *)av1_warped_filter[p0]);
    const __m128i f1 =
        _mm_loadu_si128((const __m128i *)av1_warped_filter[p0 + 1]);
    const __m256i m =
        _mm256_load_si256((const __m256i *)kHbdWarpSplitMask32[sp]);
    cc->c01 = _mm256_blendv_epi8(_mm256_broadcastd_epi32(f0),
                                 _mm256_broadcastd_epi32(f1), m);
    cc->c23 = _mm256_blendv_epi8(
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f0, 0x55)),
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f1, 0x55)), m);
    cc->c45 = _mm256_blendv_epi8(
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f0, 0xaa)),
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f1, 0xaa)), m);
    cc->c67 = _mm256_blendv_epi8(
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f0, 0xff)),
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f1, 0xff)), m);
    return;
  }
  if (p0 == p7 + 1) {
    const int32_t abs_s = -step;
    const uint32_t sp = (((uint32_t)r0 * cc->recip) >> 20) + 1u;
    const int32_t isp = (int32_t)sp;
    const int32_t r_prev = r0 - (isp - 1) * abs_s;
    const int32_t r_last = r0 - 7 * abs_s + (1 << WARPEDDIFF_PREC_BITS);
    const int32_t min_r = r_prev < r_last ? r_prev : r_last;
    const int32_t max_s = r0 - isp * abs_s + (1 << WARPEDDIFF_PREC_BITS);
    const int32_t max_r = r0 > max_s ? r0 : max_s;
    cc->lo = s - min_r;
    cc->hi = s + kMask - max_r;
    const __m128i f0 = _mm_loadu_si128((const __m128i *)av1_warped_filter[p0]);
    const __m128i f1 = _mm_loadu_si128((const __m128i *)av1_warped_filter[p7]);
    const __m256i m =
        _mm256_load_si256((const __m256i *)kHbdWarpSplitMask32[sp]);
    cc->c01 = _mm256_blendv_epi8(_mm256_broadcastd_epi32(f0),
                                 _mm256_broadcastd_epi32(f1), m);
    cc->c23 = _mm256_blendv_epi8(
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f0, 0x55)),
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f1, 0x55)), m);
    cc->c45 = _mm256_blendv_epi8(
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f0, 0xaa)),
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f1, 0xaa)), m);
    cc->c67 = _mm256_blendv_epi8(
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f0, 0xff)),
        _mm256_broadcastd_epi32(_mm_shuffle_epi32(f1, 0xff)), m);
    return;
  }

  const __m256i rem =
      _mm256_and_si256(_mm256_add_epi32(_mm256_set1_epi32(s), cc->offs),
                       _mm256_set1_epi32(kMask));
  const __m128i rlo = _mm256_castsi256_si128(rem);
  const __m128i rhi = _mm256_extracti128_si256(rem, 1);
  __m128i vmin = _mm_min_epi32(rlo, rhi);
  __m128i vmax = _mm_max_epi32(rlo, rhi);
  vmin = _mm_min_epi32(vmin, _mm_shuffle_epi32(vmin, 0x4e));
  vmax = _mm_max_epi32(vmax, _mm_shuffle_epi32(vmax, 0x4e));
  vmin = _mm_min_epi32(vmin, _mm_shuffle_epi32(vmin, 0xb1));
  vmax = _mm_max_epi32(vmax, _mm_shuffle_epi32(vmax, 0xb1));
  const int32_t min_r = _mm_cvtsi128_si32(vmin);
  const int32_t max_r = _mm_cvtsi128_si32(vmax);
  cc->lo = s - min_r;
  cc->hi = s + kMask - max_r;

  const __m256i c01_in = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_loadu_si128(
          (const __m128i *)
              av1_warped_filter[(s + 0 * step) >> WARPEDDIFF_PREC_BITS])),
      _mm_loadu_si128(
          (const __m128i *)
              av1_warped_filter[(s + 1 * step) >> WARPEDDIFF_PREC_BITS]),
      1);
  const __m256i c23_in = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_loadu_si128(
          (const __m128i *)
              av1_warped_filter[(s + 2 * step) >> WARPEDDIFF_PREC_BITS])),
      _mm_loadu_si128(
          (const __m128i *)
              av1_warped_filter[(s + 3 * step) >> WARPEDDIFF_PREC_BITS]),
      1);
  const __m256i c45_in = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_loadu_si128(
          (const __m128i *)
              av1_warped_filter[(s + 4 * step) >> WARPEDDIFF_PREC_BITS])),
      _mm_loadu_si128(
          (const __m128i *)
              av1_warped_filter[(s + 5 * step) >> WARPEDDIFF_PREC_BITS]),
      1);
  const __m256i c67_in = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_loadu_si128(
          (const __m128i *)
              av1_warped_filter[(s + 6 * step) >> WARPEDDIFF_PREC_BITS])),
      _mm_loadu_si128(
          (const __m128i *)
              av1_warped_filter[(s + 7 * step) >> WARPEDDIFF_PREC_BITS]),
      1);

  const __m256i c0123l = _mm256_unpacklo_epi32(c01_in, c23_in);
  const __m256i c0123h = _mm256_unpackhi_epi32(c01_in, c23_in);
  const __m256i c4567l = _mm256_unpacklo_epi32(c45_in, c67_in);
  const __m256i c4567h = _mm256_unpackhi_epi32(c45_in, c67_in);
  cc->c01 = _mm256_unpacklo_epi64(c0123l, c4567l);
  cc->c23 = _mm256_unpackhi_epi64(c0123l, c4567l);
  cc->c45 = _mm256_unpacklo_epi64(c0123h, c4567h);
  cc->c67 = _mm256_unpackhi_epi64(c0123h, c4567h);
}

static AOM_FORCE_INLINE void hbd_warp_cache_ensure(HbdWarpCoeffCache *cc,
                                                   int32_t s) {
  if (s < cc->lo || s > cc->hi) hbd_warp_cache_update(cc, s);
}

static AOM_FORCE_INLINE __m256i hbd_warp_horiz_row(const uint16_t *row_ptr,
                                                   const HbdWarpCoeffCache *cc,
                                                   const __m256i v_ohoriz_round,
                                                   const __m128i v_rbshift,
                                                   int reduce_bits_horiz) {
  // Low 128 gets row_ptr[0..7] (even cols 0,2,4,6), high 128 gets row_ptr[1..8]
  // (odd cols 1,3,5,7), and row_ptr[6..13] / row_ptr[7..14] supply taps 6..7.
  const __m128i r0 = _mm_loadu_si128((const __m128i *)row_ptr);
  const __m128i r8 = _mm_loadu_si128((const __m128i *)(row_ptr + 8));
  const __m256i p01 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0),
                                              _mm_alignr_epi8(r8, r0, 2), 1);
  const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(r8),
                                             _mm_srli_si128(r8, 2), 1);
  const __m256i p23 = _mm256_alignr_epi8(hi, p01, 4);
  const __m256i p45 = _mm256_alignr_epi8(hi, p01, 8);
  const __m256i p67 = _mm256_alignr_epi8(hi, p01, 12);

  const __m256i s0 =
      _mm256_add_epi32(v_ohoriz_round, _mm256_madd_epi16(cc->c01, p01));
  const __m256i s1 = _mm256_add_epi32(_mm256_madd_epi16(cc->c23, p23),
                                      _mm256_madd_epi16(cc->c45, p45));
  const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(s0, s1),
                                       _mm256_madd_epi16(cc->c67, p67));
  if (reduce_bits_horiz == 3) return _mm256_srai_epi32(sum, 3);
  if (reduce_bits_horiz == 5) return _mm256_srai_epi32(sum, 5);
  return _mm256_sra_epi32(sum, v_rbshift);
}

static AOM_FORCE_INLINE __m256i hbd_pack_pair(__m256i a, __m256i b) {
  return _mm256_packus_epi32(_mm256_unpacklo_epi32(a, b),
                             _mm256_unpackhi_epi32(a, b));
}

AOM_HBD_WARP_HOT void av1_highbd_warp_affine_avx2(
    const int32_t *mat, const uint16_t *ref, int width, int height, int stride,
    uint16_t *pred, int p_col, int p_row, int p_width, int p_height,
    int p_stride, int subsampling_x, int subsampling_y, int bd,
    ConvolveParams *conv_params, int16_t alpha, int16_t beta, int16_t gamma,
    int16_t delta) {
  __m256i tmp[15];
  const int is_compound = conv_params->is_compound;
  const int reduce_bits_horiz = conv_params->round_0;
  const int reduce_bits_vert =
      is_compound ? conv_params->round_1 : 2 * FILTER_BITS - reduce_bits_horiz;
  const int offset_bits_horiz = bd + FILTER_BITS - 1;
  const int offset_bits_vert = bd + 2 * FILTER_BITS - reduce_bits_horiz;
  const int round_bits =
      2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;
  assert(IMPLIES(is_compound, conv_params->dst != NULL));
  assert(bd + FILTER_BITS + 2 - conv_params->round_0 <= 16);

  const __m128i clip_pixel128 =
      _mm_set1_epi16(bd == 10 ? 1023 : (bd == 12 ? 4095 : 255));
  const __m128i reduce_bits_vert_shift = _mm_cvtsi32_si128(reduce_bits_vert);
  const __m256i compound_add_const = _mm256_set1_epi32(
      (1 << offset_bits_vert) + ((1 << reduce_bits_vert) >> 1));
  const __m256i single_add_const = _mm256_set1_epi32(
      -(1 << (bd + reduce_bits_vert - 1)) + ((1 << reduce_bits_vert) >> 1));
  const __m256i res_sub_round_const =
      _mm256_set1_epi32(-(1 << (offset_bits_vert - conv_params->round_1)) -
                        (1 << (offset_bits_vert - conv_params->round_1 - 1)) +
                        ((1 << round_bits) >> 1));
  const __m128i round_bits_shift = _mm_cvtsi32_si128(round_bits);
  const __m256i wt0 = _mm256_set1_epi32(conv_params->fwd_offset);
  const __m256i wt1 = _mm256_set1_epi32(conv_params->bck_offset);

  const int ohoriz = 1 << offset_bits_horiz;
  const __m256i v_ohoriz_round =
      _mm256_set1_epi32(ohoriz + (1 << (reduce_bits_horiz - 1)));
  const __m128i v_rbshift = _mm_cvtsi32_si128(reduce_bits_horiz);
  const __m256i v_phase_hi_mask =
      _mm256_set1_epi32(~((1 << WARPEDDIFF_PREC_BITS) - 1));

  const int32_t const1 = alpha * (-4) + beta * (-4) +
                         (1 << (WARPEDDIFF_PREC_BITS - 1)) +
                         (WARPEDPIXEL_PREC_SHIFTS << WARPEDDIFF_PREC_BITS);
  const int32_t const2 = gamma * (-4) + delta * (-4) +
                         (1 << (WARPEDDIFF_PREC_BITS - 1)) +
                         (WARPEDPIXEL_PREC_SHIFTS << WARPEDDIFF_PREC_BITS);
  const int32_t const3 = (1 << WARP_PARAM_REDUCE_BITS) - 1;
  const int32_t oob_base = 1 << (bd + FILTER_BITS - reduce_bits_horiz - 1);
  const int oob_shift = FILTER_BITS - reduce_bits_horiz;

  const int64_t dst_x_stride_j = (int64_t)mat[2] * (8 << subsampling_x);
  const int64_t dst_y_stride_j = (int64_t)mat[4] * (8 << subsampling_x);
  const int64_t dst_x_stride_i = (int64_t)mat[3] * (8 << subsampling_y);
  const int64_t dst_y_stride_i = (int64_t)mat[5] * (8 << subsampling_y);
  const int32_t src_x_0 = (p_col + 4) << subsampling_x;
  const int32_t src_y_0 = (p_row + 4) << subsampling_y;
  int64_t dst_x_col =
      (int64_t)mat[2] * src_x_0 + (int64_t)mat[3] * src_y_0 + (int64_t)mat[0];
  int64_t dst_y_col =
      (int64_t)mat[4] * src_x_0 + (int64_t)mat[5] * src_y_0 + (int64_t)mat[1];

  HbdWarpCoeffCache hc, vc;
  hbd_warp_cache_init(&hc, alpha);
  hbd_warp_cache_init(&vc, gamma);

  for (int j = 0; j < p_width; j += 8) {
    int64_t dst_x = dst_x_col;
    int64_t dst_y = dst_y_col;
    int prev_interior = 0;
    int32_t prev_ix4 = 0, prev_iy4 = 0, prev_sx4 = 0;

    for (int i = 0; i < p_height; i += 8) {
      const int64_t x4 = dst_x >> subsampling_x;
      const int64_t y4 = dst_y >> subsampling_y;
      const int32_t ix4 = (int32_t)(x4 >> WARPEDMODEL_PREC_BITS);
      int32_t sx4 = (int32_t)(x4 & ((1 << WARPEDMODEL_PREC_BITS) - 1));
      const int32_t iy4 = (int32_t)(y4 >> WARPEDMODEL_PREC_BITS);
      int32_t sy4 = (int32_t)(y4 & ((1 << WARPEDMODEL_PREC_BITS) - 1));
      sx4 = (sx4 + const1) & ~const3;
      sy4 = (sy4 + const2) & ~const3;

      const int end_k = AOMMIN(8, p_height - i);

      // Horizontal filter
      if (ix4 >= 7 && ix4 + 9 <= width) {
        const uint16_t *col_ptr = ref + ix4 - 7;
        if (iy4 >= 7 && iy4 + 7 < height) {
          int k = -7;
          if (prev_interior && ix4 == prev_ix4 && iy4 == prev_iy4 + 8) {
            if (beta == 0) {
              if (sx4 >= hc.lo && sx4 <= hc.hi) {
                for (int r = 0; r < 7; ++r) tmp[r] = tmp[r + 8];
                k = 0;
              }
            } else {
              const int32_t d = sx4 - (prev_sx4 + 8 * beta);
              if (d == 0) {
                for (int r = 0; r < 7; ++r) tmp[r] = tmp[r + 8];
                k = 0;
              } else if (d >= -384 && d <= 384) {
                for (int r = 0; r < 7; ++r) {
                  const int rk = r - 7;
                  const int32_t sx_new = sx4 + beta * (rk + 4);
                  const __m256i vn =
                      _mm256_add_epi32(_mm256_set1_epi32(sx_new), hc.offs);
                  const __m256i vo =
                      _mm256_add_epi32(_mm256_set1_epi32(sx_new - d), hc.offs);
                  if (_mm256_testz_si256(_mm256_xor_si256(vn, vo),
                                         v_phase_hi_mask)) {
                    tmp[r] = tmp[r + 8];
                  } else {
                    hbd_warp_cache_ensure(&hc, sx_new);
                    tmp[r] = hbd_warp_horiz_row(col_ptr + (iy4 + rk) * stride,
                                                &hc, v_ohoriz_round, v_rbshift,
                                                reduce_bits_horiz);
                  }
                }
                k = 0;
              }
            }
          }
          if (beta == 0) {
            hbd_warp_cache_ensure(&hc, sx4);
            const uint16_t *rptr = col_ptr + (iy4 + k) * stride;
            for (; k < end_k; ++k, rptr += stride) {
              tmp[k + 7] = hbd_warp_horiz_row(rptr, &hc, v_ohoriz_round,
                                              v_rbshift, reduce_bits_horiz);
            }
          } else {
            int32_t sx = sx4 + beta * (k + 4);
            const uint16_t *rptr = col_ptr + (iy4 + k) * stride;
            for (; k < end_k; ++k, sx += beta, rptr += stride) {
              hbd_warp_cache_ensure(&hc, sx);
              tmp[k + 7] = hbd_warp_horiz_row(rptr, &hc, v_ohoriz_round,
                                              v_rbshift, reduce_bits_horiz);
            }
          }
          prev_interior = (end_k == 8);
          prev_ix4 = ix4;
          prev_iy4 = iy4;
          prev_sx4 = sx4;
        } else {
          prev_interior = 0;
          if (beta == 0) hbd_warp_cache_ensure(&hc, sx4);
          for (int k = -7; k < end_k; ++k) {
            const int iy = clamp(iy4 + k, 0, height - 1);
            if (beta != 0) hbd_warp_cache_ensure(&hc, sx4 + beta * (k + 4));
            tmp[k + 7] =
                hbd_warp_horiz_row(col_ptr + iy * stride, &hc, v_ohoriz_round,
                                   v_rbshift, reduce_bits_horiz);
          }
        }
      } else {
        prev_interior = 0;
        if (ix4 <= -7 || ix4 >= width + 6) {
          const int col = (ix4 <= -7) ? 0 : (width - 1);
          for (int k = -7; k < end_k; ++k) {
            const int iy = clamp(iy4 + k, 0, height - 1);
            tmp[k + 7] = _mm256_set1_epi32(
                (int16_t)(oob_base +
                          ((int32_t)ref[iy * stride + col] << oob_shift)));
          }
        } else {
          int32_t tmp1[8];
          for (int k = -7; k < end_k; ++k) {
            const int iy = clamp(iy4 + k, 0, height - 1);
            int32_t sx = sx4 + beta * (k + 4);
            for (int l = -4; l < 4; ++l) {
              const int ix = ix4 + l - 3;
              const int16_t *coeffs =
                  av1_warped_filter[sx >> WARPEDDIFF_PREC_BITS];
              int32_t sum = ohoriz;
              for (int m = 0; m < 8; ++m) {
                const int sample_x = clamp(ix + m, 0, width - 1);
                sum += ref[iy * stride + sample_x] * coeffs[m];
              }
              sum = ROUND_POWER_OF_TWO(sum, reduce_bits_horiz);
              tmp1[(l + 4) / 2 + ((l + 4) % 2) * 4] = sum;
              sx += alpha;
            }
            tmp[k + 7] = _mm256_loadu_si256((const __m256i *)tmp1);
          }
        }
      }

      // Vertical filter with rolling packed row pairs (each pair is packed
      // once and reused by the next output row of the same parity).
      const int end_row = AOMMIN(8, p_height - i);
      if (delta == 0) hbd_warp_cache_ensure(&vc, sy4);
      __m256i p01 = hbd_pack_pair(tmp[0], tmp[1]);
      __m256i p23 = hbd_pack_pair(tmp[2], tmp[3]);
      __m256i p45 = hbd_pack_pair(tmp[4], tmp[5]);
      __m256i p12 = hbd_pack_pair(tmp[1], tmp[2]);
      __m256i p34 = hbd_pack_pair(tmp[3], tmp[4]);
      __m256i p56 = hbd_pack_pair(tmp[5], tmp[6]);

      int32_t sy = sy4;
      for (int row = 0; row < end_row; ++row, sy += delta) {
        if (delta != 0) hbd_warp_cache_ensure(&vc, sy);
        __m256i v_sum;
        if ((row & 1) == 0) {
          const __m256i p67 = hbd_pack_pair(tmp[row + 6], tmp[row + 7]);
          v_sum = _mm256_add_epi32(
              _mm256_add_epi32(_mm256_madd_epi16(p01, vc.c01),
                               _mm256_madd_epi16(p23, vc.c23)),
              _mm256_add_epi32(_mm256_madd_epi16(p45, vc.c45),
                               _mm256_madd_epi16(p67, vc.c67)));
          p01 = p23;
          p23 = p45;
          p45 = p67;
        } else {
          const __m256i p78 = hbd_pack_pair(tmp[row + 6], tmp[row + 7]);
          v_sum = _mm256_add_epi32(
              _mm256_add_epi32(_mm256_madd_epi16(p12, vc.c01),
                               _mm256_madd_epi16(p34, vc.c23)),
              _mm256_add_epi32(_mm256_madd_epi16(p56, vc.c45),
                               _mm256_madd_epi16(p78, vc.c67)));
          p12 = p34;
          p34 = p56;
          p56 = p78;
        }

        // Unpack [S0,S2,S4,S6 | S1,S3,S5,S7] -> [S0,S1,S2,S3 | S4,S5,S6,S7].
        const __m128i s_ev = _mm256_castsi256_si128(v_sum);
        const __m128i s_od = _mm256_extracti128_si256(v_sum, 1);
        v_sum = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi32(s_ev, s_od)),
            _mm_unpackhi_epi32(s_ev, s_od), 1);

        if (is_compound) {
          uint16_t *const p =
              &conv_params->dst[(i + row) * conv_params->dst_stride + j];
          v_sum = _mm256_add_epi32(v_sum, compound_add_const);
          v_sum = (reduce_bits_vert == 7)
                      ? _mm256_srai_epi32(v_sum, 7)
                      : _mm256_sra_epi32(v_sum, reduce_bits_vert_shift);
          if (conv_params->do_average) {
            uint16_t *const dst16 = &pred[(i + row) * p_stride + j];
            const __m128i p_16 = (p_width == 4)
                                     ? _mm_loadl_epi64((const __m128i *)p)
                                     : _mm_loadu_si128((const __m128i *)p);
            const __m256i p_32 = _mm256_cvtepu16_epi32(p_16);
            if (conv_params->use_dist_wtd_comp_avg) {
              v_sum = _mm256_srai_epi32(
                  _mm256_add_epi32(_mm256_mullo_epi32(p_32, wt0),
                                   _mm256_mullo_epi32(v_sum, wt1)),
                  DIST_PRECISION_BITS);
            } else {
              v_sum = _mm256_srai_epi32(_mm256_add_epi32(p_32, v_sum), 1);
            }
            v_sum = _mm256_sra_epi32(
                _mm256_add_epi32(v_sum, res_sub_round_const), round_bits_shift);
            const __m128i res16 = _mm_min_epu16(
                _mm_packus_epi32(_mm256_castsi256_si128(v_sum),
                                 _mm256_extracti128_si256(v_sum, 1)),
                clip_pixel128);
            if (p_width == 4)
              _mm_storel_epi64((__m128i *)dst16, res16);
            else
              _mm_storeu_si128((__m128i *)dst16, res16);
          } else {
            const __m128i res16 =
                _mm_packus_epi32(_mm256_castsi256_si128(v_sum),
                                 _mm256_extracti128_si256(v_sum, 1));
            if (p_width == 4)
              _mm_storel_epi64((__m128i *)p, res16);
            else
              _mm_storeu_si128((__m128i *)p, res16);
          }
        } else {
          uint16_t *const dst16 = &pred[(i + row) * p_stride + j];
          v_sum = _mm256_add_epi32(v_sum, single_add_const);
          v_sum = (reduce_bits_vert == 11)
                      ? _mm256_srai_epi32(v_sum, 11)
                      : _mm256_sra_epi32(v_sum, reduce_bits_vert_shift);
          const __m128i res16 = _mm_min_epu16(
              _mm_packus_epi32(_mm256_castsi256_si128(v_sum),
                               _mm256_extracti128_si256(v_sum, 1)),
              clip_pixel128);
          if (p_width == 4)
            _mm_storel_epi64((__m128i *)dst16, res16);
          else
            _mm_storeu_si128((__m128i *)dst16, res16);
        }
      }

      dst_x += dst_x_stride_i;
      dst_y += dst_y_stride_i;
    }
    dst_x_col += dst_x_stride_j;
    dst_y_col += dst_y_stride_j;
  }
}
