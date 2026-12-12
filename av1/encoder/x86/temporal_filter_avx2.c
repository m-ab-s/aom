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

#include <assert.h>
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "config/av1_rtcd.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/temporal_filter.h"

#define SSE_STRIDE BW

#define CALC_X_GRADIENT(AC, GI, DF, out) \
  out = _mm256_abs_epi16(                \
      _mm256_add_epi16(_mm256_add_epi16(AC, GI), _mm256_slli_epi16(DF, 1)));

#define CALC_Y_GRADIENT(AC, GI, BH, out) \
  out = _mm256_abs_epi16(                \
      _mm256_add_epi16(_mm256_sub_epi16(AC, GI), _mm256_slli_epi16(BH, 1)));

double av1_estimate_noise_from_single_plane_avx2(const uint8_t *src, int height,
                                                 int width, int stride,
                                                 int edge_thresh) {
  // When width < 3 || height < 3, there is no interior pixel; return -1.0 early
  // to avoid negative w32 values and out-of-bounds row loads on tiny planes
  // (matching the Highway implementation in temporal_filter_hwy.h).
  if (width < 3 || height < 3) return -1.0;
  int count = 0;
  int64_t accum = 0;
  // w32 stores interior width (width - 2) rounded down to a multiple of 32.
  const int w32 = (width - 2) & ~0x1f;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i edge_threshold = _mm256_set1_epi16(edge_thresh);
  __m256i num_accumulator = zero;
  __m256i sum_accumulator = zero;

  //  A | B | C
  //  D | E | F
  //  G | H | I
  // g_x = (A - C) + (G - I) + 2*(D - F)
  // g_y = (A + C) - (G + I) + 2*(B - H)
  // v   = 4*E - 2*(D+F+B+H) + (A+C+G+I)

  // Process the width multiple of 32 here.
  for (int w = 1; w < w32; w += 32) {
    int h = 1;
    const int start_idx = h * stride + w;
    const int stride_0 = start_idx - stride;

    __m256i num_accum_row_lvl = zero;
    const __m256i A = _mm256_loadu_si256((__m256i *)(&src[stride_0 - 1]));
    const __m256i C = _mm256_loadu_si256((__m256i *)(&src[stride_0 + 1]));
    const __m256i D = _mm256_loadu_si256((__m256i *)(&src[start_idx - 1]));
    const __m256i F = _mm256_loadu_si256((__m256i *)(&src[start_idx + 1]));
    __m256i B = _mm256_loadu_si256((__m256i *)(&src[stride_0]));
    __m256i E = _mm256_loadu_si256((__m256i *)(&src[start_idx]));

    const __m256i A_lo = _mm256_unpacklo_epi8(A, zero);
    const __m256i A_hi = _mm256_unpackhi_epi8(A, zero);
    const __m256i C_lo = _mm256_unpacklo_epi8(C, zero);
    const __m256i C_hi = _mm256_unpackhi_epi8(C, zero);
    const __m256i D_lo = _mm256_unpacklo_epi8(D, zero);
    const __m256i D_hi = _mm256_unpackhi_epi8(D, zero);
    const __m256i F_lo = _mm256_unpacklo_epi8(F, zero);
    const __m256i F_hi = _mm256_unpackhi_epi8(F, zero);

    __m256i sub_AC_lo = _mm256_sub_epi16(A_lo, C_lo);
    __m256i sub_AC_hi = _mm256_sub_epi16(A_hi, C_hi);
    __m256i sum_AC_lo = _mm256_add_epi16(A_lo, C_lo);
    __m256i sum_AC_hi = _mm256_add_epi16(A_hi, C_hi);
    __m256i sub_DF_lo = _mm256_sub_epi16(D_lo, F_lo);
    __m256i sub_DF_hi = _mm256_sub_epi16(D_hi, F_hi);
    __m256i sum_DF_lo = _mm256_add_epi16(D_lo, F_lo);
    __m256i sum_DF_hi = _mm256_add_epi16(D_hi, F_hi);

    for (; h < height - 1; h++) {
      __m256i sum_GI_lo, sub_GI_lo, sum_GI_hi, sub_GI_hi, gx_lo, gy_lo, gx_hi,
          gy_hi;
      const int k = h * stride + w;
      const __m256i G = _mm256_loadu_si256((__m256i *)(&src[k + stride - 1]));
      const __m256i H = _mm256_loadu_si256((__m256i *)(&src[k + stride]));
      const __m256i I = _mm256_loadu_si256((__m256i *)(&src[k + stride + 1]));

      const __m256i B_lo = _mm256_unpacklo_epi8(B, zero);
      const __m256i B_hi = _mm256_unpackhi_epi8(B, zero);
      const __m256i G_lo = _mm256_unpacklo_epi8(G, zero);
      const __m256i G_hi = _mm256_unpackhi_epi8(G, zero);
      const __m256i I_lo = _mm256_unpacklo_epi8(I, zero);
      const __m256i I_hi = _mm256_unpackhi_epi8(I, zero);
      const __m256i H_lo = _mm256_unpacklo_epi8(H, zero);
      const __m256i H_hi = _mm256_unpackhi_epi8(H, zero);

      sub_GI_lo = _mm256_sub_epi16(G_lo, I_lo);
      sub_GI_hi = _mm256_sub_epi16(G_hi, I_hi);
      sum_GI_lo = _mm256_add_epi16(G_lo, I_lo);
      sum_GI_hi = _mm256_add_epi16(G_hi, I_hi);
      const __m256i sub_BH_lo = _mm256_sub_epi16(B_lo, H_lo);
      const __m256i sub_BH_hi = _mm256_sub_epi16(B_hi, H_hi);

      CALC_X_GRADIENT(sub_AC_lo, sub_GI_lo, sub_DF_lo, gx_lo)
      CALC_Y_GRADIENT(sum_AC_lo, sum_GI_lo, sub_BH_lo, gy_lo)

      const __m256i ga_lo = _mm256_add_epi16(gx_lo, gy_lo);

      CALC_X_GRADIENT(sub_AC_hi, sub_GI_hi, sub_DF_hi, gx_hi)
      CALC_Y_GRADIENT(sum_AC_hi, sum_GI_hi, sub_BH_hi, gy_hi)

      const __m256i ga_hi = _mm256_add_epi16(gx_hi, gy_hi);

      __m256i cmp_lo = _mm256_cmpgt_epi16(edge_threshold, ga_lo);
      __m256i cmp_hi = _mm256_cmpgt_epi16(edge_threshold, ga_hi);
      const __m256i comp_reg = _mm256_add_epi16(cmp_lo, cmp_hi);

      // v = 4*E -2*(D+F+B+H) + (A+C+G+I)
      if (_mm256_movemask_epi8(comp_reg) != 0) {
        const __m256i sum_BH_lo = _mm256_add_epi16(B_lo, H_lo);
        const __m256i sum_BH_hi = _mm256_add_epi16(B_hi, H_hi);

        // 2*(D+F+B+H)
        const __m256i sum_DFBH_lo =
            _mm256_slli_epi16(_mm256_add_epi16(sum_DF_lo, sum_BH_lo), 1);
        // (A+C+G+I)
        const __m256i sum_ACGI_lo = _mm256_add_epi16(sum_AC_lo, sum_GI_lo);
        const __m256i sum_DFBH_hi =
            _mm256_slli_epi16(_mm256_add_epi16(sum_DF_hi, sum_BH_hi), 1);
        const __m256i sum_ACGI_hi = _mm256_add_epi16(sum_AC_hi, sum_GI_hi);

        // Convert E register values from 8bit to 16bit
        const __m256i E_lo = _mm256_unpacklo_epi8(E, zero);
        const __m256i E_hi = _mm256_unpackhi_epi8(E, zero);

        // 4*E - 2*(D+F+B+H)+ (A+C+G+I)
        const __m256i var_lo_0 = _mm256_abs_epi16(_mm256_add_epi16(
            _mm256_sub_epi16(_mm256_slli_epi16(E_lo, 2), sum_DFBH_lo),
            sum_ACGI_lo));
        const __m256i var_hi_0 = _mm256_abs_epi16(_mm256_add_epi16(
            _mm256_sub_epi16(_mm256_slli_epi16(E_hi, 2), sum_DFBH_hi),
            sum_ACGI_hi));
        cmp_lo = _mm256_srli_epi16(cmp_lo, 15);
        cmp_hi = _mm256_srli_epi16(cmp_hi, 15);
        const __m256i var_lo = _mm256_mullo_epi16(var_lo_0, cmp_lo);
        const __m256i var_hi = _mm256_mullo_epi16(var_hi_0, cmp_hi);

        num_accum_row_lvl = _mm256_add_epi16(num_accum_row_lvl, cmp_lo);
        num_accum_row_lvl = _mm256_add_epi16(num_accum_row_lvl, cmp_hi);

        sum_accumulator = _mm256_add_epi32(sum_accumulator,
                                           _mm256_unpacklo_epi16(var_lo, zero));
        sum_accumulator = _mm256_add_epi32(sum_accumulator,
                                           _mm256_unpackhi_epi16(var_lo, zero));
        sum_accumulator = _mm256_add_epi32(sum_accumulator,
                                           _mm256_unpacklo_epi16(var_hi, zero));
        sum_accumulator = _mm256_add_epi32(sum_accumulator,
                                           _mm256_unpackhi_epi16(var_hi, zero));
      }
      sub_AC_lo = sub_DF_lo;
      sub_AC_hi = sub_DF_hi;
      sub_DF_lo = sub_GI_lo;
      sub_DF_hi = sub_GI_hi;
      sum_AC_lo = sum_DF_lo;
      sum_AC_hi = sum_DF_hi;
      sum_DF_lo = sum_GI_lo;
      sum_DF_hi = sum_GI_hi;
      B = E;
      E = H;
    }
    const __m256i num_0 = _mm256_unpacklo_epi16(num_accum_row_lvl, zero);
    const __m256i num_1 = _mm256_unpackhi_epi16(num_accum_row_lvl, zero);
    num_accumulator =
        _mm256_add_epi32(num_accumulator, _mm256_add_epi32(num_0, num_1));
  }

  // Process the remaining width here.
  for (int h = 1; h < height - 1; ++h) {
    for (int w = w32 + 1; w < width - 1; ++w) {
      const int k = h * stride + w;

      // Compute sobel gradients
      const int g_x = (src[k - stride - 1] - src[k - stride + 1]) +
                      (src[k + stride - 1] - src[k + stride + 1]) +
                      2 * (src[k - 1] - src[k + 1]);
      const int g_y = (src[k - stride - 1] - src[k + stride - 1]) +
                      (src[k - stride + 1] - src[k + stride + 1]) +
                      2 * (src[k - stride] - src[k + stride]);
      const int ga = abs(g_x) + abs(g_y);

      if (ga < edge_thresh) {
        // Find Laplacian
        const int v =
            4 * src[k] -
            2 * (src[k - 1] + src[k + 1] + src[k - stride] + src[k + stride]) +
            (src[k - stride - 1] + src[k - stride + 1] + src[k + stride - 1] +
             src[k + stride + 1]);
        accum += abs(v);
        ++count;
      }
    }
  }

  // s0 s1 n0 n1 s2 s3 n2 n3
  __m256i sum_avx = _mm256_hadd_epi32(sum_accumulator, num_accumulator);
  __m128i sum_avx_lo = _mm256_castsi256_si128(sum_avx);
  __m128i sum_avx_hi = _mm256_extractf128_si256(sum_avx, 1);
  // s0+s2 s1+s3 n0+n2 n1+n3
  __m128i sum_avx_1 = _mm_add_epi32(sum_avx_lo, sum_avx_hi);
  // s0+s2+s1+s3 n0+n2+n1+n3
  __m128i result = _mm_add_epi32(_mm_srli_si128(sum_avx_1, 4), sum_avx_1);

  accum += _mm_cvtsi128_si32(result);
  count += _mm_extract_epi32(result, 2);

  // If very few smooth pels, return -1 since the estimate is unreliable.
  return (count < 16) ? -1.0 : (double)accum / (6 * count) * SQRT_PI_BY_2;
}

static AOM_FORCE_INLINE void get_squared_error_avx2(
    const uint8_t *frame1, const unsigned int stride, const uint8_t *frame2,
    const unsigned int stride2, const int block_width, const int block_height,
    uint16_t *frame_sse, const unsigned int sse_stride) {
  assert((uintptr_t)frame_sse % 32 == 0);
  assert(sse_stride % 16 == 0);
  assert(block_width >= 32 && block_width % 32 == 0);
  const uint8_t *src1 = frame1;
  const uint8_t *src2 = frame2;
  uint16_t *dst = frame_sse;
  for (int i = 0; i < block_height; i++) {
    for (int j = 0; j < block_width; j += 32) {
      __m256i vsrc1, vsrc2, vmin, vmax, vdiff, vdiff1, vdiff2, vres1, vres2;

      vsrc1 = _mm256_loadu_si256((__m256i *)(src1 + j));
      vsrc2 = _mm256_loadu_si256((__m256i *)(src2 + j));
      vmax = _mm256_max_epu8(vsrc1, vsrc2);
      vmin = _mm256_min_epu8(vsrc1, vsrc2);
      vdiff = _mm256_subs_epu8(vmax, vmin);

      __m128i vtmp1 = _mm256_castsi256_si128(vdiff);
      __m128i vtmp2 = _mm256_extracti128_si256(vdiff, 1);
      vdiff1 = _mm256_cvtepu8_epi16(vtmp1);
      vdiff2 = _mm256_cvtepu8_epi16(vtmp2);

      vres1 = _mm256_mullo_epi16(vdiff1, vdiff1);
      vres2 = _mm256_mullo_epi16(vdiff2, vdiff2);
      _mm256_store_si256((__m256i *)(dst + j), vres1);
      _mm256_store_si256((__m256i *)(dst + 16 + j), vres2);
    }

    src1 += stride;
    src2 += stride2;
    dst += sse_stride;
  }
}

// AVX2 implementation of approx_exp()
static inline __m256 approx_exp_avx2(__m256 y) {
#define A ((1 << 23) / 0.69314718056f)  // (1 << 23) / ln(2)
#define B \
  127  // Offset for the exponent according to IEEE floating point standard.
#define C 60801  // Magic number controls the accuracy of approximation
  const __m256 multiplier = _mm256_set1_ps(A);
  const __m256i offset = _mm256_set1_epi32(B * (1 << 23) - C);

  y = _mm256_mul_ps(y, multiplier);
  y = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_cvttps_epi32(y), offset));
  return y;
#undef A
#undef B
#undef C
}

// Bit-exact AVX2 double-precision implementation of exp(-x) for x in [0, 7]
static inline __m256d exact_exp_neg_pd_avx2(__m256d x) {
  x = _mm256_min_pd(x, _mm256_set1_pd(7.0));
  const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
  const __m256d ln2_hi = _mm256_set1_pd(0.6931471805596629565116);
  const __m256d ln2_lo = _mm256_set1_pd(0.2823529056303157712259e-12);
  const __m256d k = _mm256_round_pd(
      _mm256_mul_pd(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d r = _mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(k, ln2_hi), x),
                                  _mm256_mul_pd(k, ln2_lo));
  const __m256d c1 = _mm256_set1_pd(1.0);
  const __m256d c2 = _mm256_set1_pd(0.5);
  const __m256d c3 = _mm256_set1_pd(1.0 / 6.0);
  const __m256d c4 = _mm256_set1_pd(1.0 / 24.0);
  const __m256d c5 = _mm256_set1_pd(1.0 / 120.0);
  const __m256d c6 = _mm256_set1_pd(1.0 / 720.0);
  const __m256d c7 = _mm256_set1_pd(1.0 / 5040.0);
  __m256d p = _mm256_add_pd(_mm256_mul_pd(c7, r), c6);
  p = _mm256_add_pd(_mm256_mul_pd(p, r), c5);
  p = _mm256_add_pd(_mm256_mul_pd(p, r), c4);
  p = _mm256_add_pd(_mm256_mul_pd(p, r), c3);
  p = _mm256_add_pd(_mm256_mul_pd(p, r), c2);
  p = _mm256_add_pd(_mm256_mul_pd(p, r), c1);
  p = _mm256_add_pd(_mm256_mul_pd(p, r), c1);
  const __m128i ki = _mm256_cvtpd_epi32(k);
  const __m256i ki64 =
      _mm256_cvtepi32_epi64(_mm_sub_epi32(_mm_set1_epi32(1023), ki));
  const __m256d pow2 = _mm256_castsi256_pd(_mm256_slli_epi64(ki64, 52));
  return _mm256_mul_pd(p, pow2);
}

static AOM_FORCE_INLINE void apply_temporal_filter(
    const uint8_t *frame1, const unsigned int stride, const uint8_t *frame2,
    const unsigned int stride2, const int block_width, const int block_height,
    const int *subblock_mses, unsigned int *accumulator, uint16_t *count,
    uint16_t *frame_sse, const uint32_t *luma_sse_sum,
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
  // vbase[-2..block_width+1] holds 5-row sums (max 5 * 255^2 = 325,125) with
  // 2-px edge replication; the +8 offset keeps vbase 32-byte aligned.
  DECLARE_ALIGNED(32, uint32_t, vert5[BW + 16]);
  uint32_t *const vbase = vert5 + 8;
  const uint16_t *const row0 = frame_sse;
  const uint16_t *const row1 = frame_sse + SSE_STRIDE;
  const uint16_t *const row2 = frame_sse + 2 * SSE_STRIDE;
  // Rows -2 and -1 replicate row 0, so row 0 starts at 3 * row0 + row1 + row2.
  for (int j = 0; j < block_width; j += 8) {
    const __m256i r0 =
        _mm256_cvtepu16_epi32(_mm_load_si128((const __m128i *)(row0 + j)));
    const __m256i r1 =
        _mm256_cvtepu16_epi32(_mm_load_si128((const __m128i *)(row1 + j)));
    const __m256i r2 =
        _mm256_cvtepu16_epi32(_mm_load_si128((const __m128i *)(row2 + j)));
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
  const __m256 zero = _mm256_set1_ps(0.0f);
  const __m256 point_five = _mm256_set1_ps(0.5f);
  const __m256 seven = _mm256_set1_ps(7.0f);
  const __m256d inv_num_ref_pixel_256bit = _mm256_set1_pd(inv_num_ref_pixels);
  const __m256d weight_factor_256bit = _mm256_set1_pd(weight_factor);
  const __m256 tf_weight_scale = _mm256_set1_ps((float)TF_WEIGHT_SCALE);
  const __m256d tf_weight_scale_pd = _mm256_set1_pd((double)TF_WEIGHT_SCALE);
  const int half_h = block_height >> 1;
  const int quarter_h = block_height >> 2;
  const int half_w = block_width >> 1;
  const int quarter_w = block_width >> 2;

  for (int i = 0; i < block_height; i++) {
    // 16x16 subblock index uses Z-order: 32x32 quadrant * 4 + 16x16 subblock.
    const int y_subblock =
        ((i >= half_h) << 3) + (((i & (half_h - 1)) >= quarter_h) << 1);
    const uint32_t *const luma_sse_sum_temp =
        (luma_sse_sum != NULL) ? (luma_sse_sum + i * BW) : NULL;
    for (int j = 0; j < block_width; j += 8) {
      // 5-tap horizontal sum over vert5[j-2..j+2]; max 25 * 255^2 = 1,625,625.
      const __m256i v_m2 = _mm256_loadu_si256((const __m256i *)(vbase + j - 2));
      const __m256i v_m1 = _mm256_loadu_si256((const __m256i *)(vbase + j - 1));
      const __m256i v_0 = _mm256_load_si256((const __m256i *)(vbase + j));
      const __m256i v_p1 = _mm256_loadu_si256((const __m256i *)(vbase + j + 1));
      const __m256i v_p2 = _mm256_loadu_si256((const __m256i *)(vbase + j + 2));
      const __m256i sum01 = _mm256_add_epi32(v_m2, v_m1);
      const __m256i sum23 = _mm256_add_epi32(v_0, v_p1);
      const __m256i acc_sse =
          _mm256_add_epi32(_mm256_add_epi32(sum01, sum23), v_p2);

      // luma_sse_sum_temp is NULL on Y plane; chroma adds 1-4 luma samples
      // (total diff_sse <= 29 * 255^2 = 1,885,725 < INT32_MAX).
      const __m256i diff_sse =
          (luma_sse_sum_temp != NULL)
              ? _mm256_add_epi32(
                    acc_sse,
                    _mm256_load_si256((const __m256i *)(luma_sse_sum_temp + j)))
              : acc_sse;

      const __m256d diff_sse_pd_1 =
          _mm256_cvtepi32_pd(_mm256_castsi256_si128(diff_sse));
      const __m256d diff_sse_pd_2 =
          _mm256_cvtepi32_pd(_mm256_extracti128_si256(diff_sse, 1));

      const __m256d window_error_1 =
          _mm256_mul_pd(diff_sse_pd_1, inv_num_ref_pixel_256bit);
      const __m256d window_error_2 =
          _mm256_mul_pd(diff_sse_pd_2, inv_num_ref_pixel_256bit);

      const int x_subblock =
          ((j >= half_w) << 2) + ((j & (half_w - 1)) >= quarter_w);
      const int subblock_idx = y_subblock + x_subblock;
      const __m256d blk_error =
          _mm256_set1_pd(subblock_mses_scaled[subblock_idx]);

      const __m256d combined_error_1 = _mm256_add_pd(
          _mm256_mul_pd(window_error_1, weight_factor_256bit), blk_error);

      const __m256d combined_error_2 = _mm256_add_pd(
          _mm256_mul_pd(window_error_2, weight_factor_256bit), blk_error);

      const __m256d d_fact_mul_n_decay =
          _mm256_set1_pd(d_factor_decayed[subblock_idx]);

      const __m256d scaled_error_1 =
          _mm256_mul_pd(combined_error_1, d_fact_mul_n_decay);
      const __m256d scaled_error_2 =
          _mm256_mul_pd(combined_error_2, d_fact_mul_n_decay);

      __m256i weights_in_32bit;
      if (tf_wgt_calc_lvl == 0) {
        const __m128i w1 = _mm256_cvttpd_epi32(_mm256_mul_pd(
            exact_exp_neg_pd_avx2(scaled_error_1), tf_weight_scale_pd));
        const __m128i w2 = _mm256_cvttpd_epi32(_mm256_mul_pd(
            exact_exp_neg_pd_avx2(scaled_error_2), tf_weight_scale_pd));
        weights_in_32bit =
            _mm256_inserti128_si256(_mm256_castsi128_si256(w1), w2, 0x1);
      } else {
        const __m128 scaled_error_ps_1 = _mm256_cvtpd_ps(scaled_error_1);
        const __m128 scaled_error_ps_2 = _mm256_cvtpd_ps(scaled_error_2);

        const __m256 scaled_error_ps = _mm256_insertf128_ps(
            _mm256_castps128_ps256(scaled_error_ps_1), scaled_error_ps_2, 0x1);

        // scaled_error = AOMMIN(scaled_error, 7);
        const __m256 scaled_diff_ps = _mm256_min_ps(scaled_error_ps, seven);
        const __m256 minus_scaled_diff_ps = _mm256_sub_ps(zero, scaled_diff_ps);
        // const int weight =
        //(int)(approx_exp((float)-scaled_error) * TF_WEIGHT_SCALE + 0.5f);
        const __m256 exp_result = approx_exp_avx2(minus_scaled_diff_ps);
        const __m256 scale_weight_exp_result =
            _mm256_mul_ps(exp_result, tf_weight_scale);
        const __m256 round_result =
            _mm256_add_ps(scale_weight_exp_result, point_five);
        weights_in_32bit = _mm256_cvttps_epi32(round_result);
      }

      __m128i weights_in_16bit =
          _mm_packus_epi32(_mm256_castsi256_si128(weights_in_32bit),
                           _mm256_extractf128_si256(weights_in_32bit, 0x1));

      // count[k] += weight;
      // accumulator[k] += weight * pixel_value;
      const int stride_idx = i * stride2 + j;
      const __m128i count_array =
          _mm_loadu_si128((__m128i *)(count + stride_idx));
      _mm_storeu_si128((__m128i *)(count + stride_idx),
                       _mm_add_epi16(count_array, weights_in_16bit));

      const __m256i accumulator_array =
          _mm256_loadu_si256((__m256i *)(accumulator + stride_idx));
      const __m128i pred_values =
          _mm_loadl_epi64((__m128i *)(frame2 + stride_idx));

      const __m256i pred_values_u32 = _mm256_cvtepu8_epi32(pred_values);
      const __m256i mull_frame2_weight_u32 =
          _mm256_mullo_epi32(pred_values_u32, weights_in_32bit);
      _mm256_storeu_si256(
          (__m256i *)(accumulator + stride_idx),
          _mm256_add_epi32(accumulator_array, mull_frame2_weight_u32));
    }
    if (i + 1 < block_height) {
      // Slide vert5 to row i+1 via cur - row(clip(i-2)) + row(clip(i+3)).
      const int out_row = (i >= 2) ? (i - 2) : 0;
      const int in_row = (i + 3 < block_height) ? (i + 3) : (block_height - 1);
      const uint16_t *const out_ptr = frame_sse + out_row * SSE_STRIDE;
      const uint16_t *const in_ptr = frame_sse + in_row * SSE_STRIDE;
      for (int j = 0; j < block_width; j += 8) {
        const __m256i cur = _mm256_load_si256((const __m256i *)(vbase + j));
        const __m256i out_v = _mm256_cvtepu16_epi32(
            _mm_load_si128((const __m128i *)(out_ptr + j)));
        const __m256i in_v = _mm256_cvtepu16_epi32(
            _mm_load_si128((const __m128i *)(in_ptr + j)));
        _mm256_store_si256(
            (__m256i *)(vbase + j),
            _mm256_add_epi32(_mm256_sub_epi32(cur, out_v), in_v));
      }
      vbase[-2] = vbase[-1] = vbase[0];
      vbase[block_width] = vbase[block_width + 1] = vbase[block_width - 1];
    }
  }
}

void av1_apply_temporal_filter_avx2(
    const YV12_BUFFER_CONFIG *frame_to_filter, const MACROBLOCKD *mbd,
    const BLOCK_SIZE block_size, const int mb_row, const int mb_col,
    const int num_planes, const double *noise_levels, const MV *subblock_mvs,
    const int *subblock_mses, const int q_factor, const int filter_strength,
    int tf_wgt_calc_lvl, const uint8_t *pred, uint32_t *accum,
    uint16_t *count) {
  const int is_high_bitdepth = frame_to_filter->flags & YV12_FLAG_HIGHBITDEPTH;
  assert(block_size == BLOCK_64X64 && "Only support 64x64 block with avx2!");
  assert(TF_WINDOW_LENGTH == 5 && "Only support window length 5 with avx2!");
  assert(!is_high_bitdepth && "Only support low bit-depth with avx2!");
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
  uint16_t *frame_sse =
      (uint16_t *)aom_memalign(32, sizeof(frame_sse[0]) * SSE_STRIDE * BH);
  uint32_t *luma_sse_sum =
      (uint32_t *)aom_memalign(32, sizeof(luma_sse_sum[0]) * BW * BH);
  if (!frame_sse || !luma_sse_sum) {
    aom_free(frame_sse);
    aom_free(luma_sse_sum);
    // Assert that the aom_internal_error() call does a long jump.
    assert(mbd->error_info->setjmp);
    aom_internal_error(mbd->error_info, AOM_CODEC_MEM_ERROR,
                       "Error allocating temporal filter data");
  }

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

    const uint8_t *ref = frame_to_filter->buffers[plane] + frame_offset;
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
        // Mask+shift sums horizontal u16 SSE pairs in u32 (max 65025 >
        // INT16_MAX, so _mm256_madd_epi16 cannot be used).
        const __m256i low16_mask = _mm256_set1_epi32(0x0000FFFF);
        for (unsigned int i = 0; i < plane_h; i++) {
          const uint16_t *src_0 = &frame_sse[2 * i * SSE_STRIDE];
          const uint16_t *src_1 = &frame_sse[(2 * i + 1) * SSE_STRIDE];
          uint32_t *dst_sum = &luma_sse_sum[i * BW];
          for (unsigned int j = 0; j < plane_w; j += 8) {
            const __m256i reg0 =
                _mm256_load_si256((const __m256i *)(src_0 + j * 2));
            const __m256i reg1 =
                _mm256_load_si256((const __m256i *)(src_1 + j * 2));
            const __m256i pair0 =
                _mm256_add_epi32(_mm256_and_si256(reg0, low16_mask),
                                 _mm256_srli_epi32(reg0, 16));
            const __m256i pair1 =
                _mm256_add_epi32(_mm256_and_si256(reg1, low16_mask),
                                 _mm256_srli_epi32(reg1, 16));
            _mm256_store_si256((__m256i *)(dst_sum + j),
                               _mm256_add_epi32(pair0, pair1));
          }
        }
      } else if (ss_x_shift == 1 && ss_y_shift == 0) {
        assert(plane_w % 8 == 0);
        // Sum horizontally adjacent pairs of luma SSEs for 4:2:2 chroma.
        const __m256i low16_mask = _mm256_set1_epi32(0x0000FFFF);
        for (unsigned int i = 0; i < plane_h; i++) {
          const uint16_t *src_0 = &frame_sse[i * SSE_STRIDE];
          uint32_t *dst_sum = &luma_sse_sum[i * BW];
          for (unsigned int j = 0; j < plane_w; j += 8) {
            const __m256i reg0 =
                _mm256_load_si256((const __m256i *)(src_0 + j * 2));
            _mm256_store_si256(
                (__m256i *)(dst_sum + j),
                _mm256_add_epi32(_mm256_and_si256(reg0, low16_mask),
                                 _mm256_srli_epi32(reg0, 16)));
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
      apply_temporal_filter(
          ref, frame_stride, pred + plane_offset, plane_w, plane_w, plane_h,
          subblock_mses, accum + plane_offset, count + plane_offset, frame_sse,
          plane_luma_sse, inv_num_ref_pixels, decay_factor, inv_factor,
          weight_factor, d_factor, 0);
    } else {
      apply_temporal_filter(
          ref, frame_stride, pred + plane_offset, plane_w, plane_w, plane_h,
          subblock_mses, accum + plane_offset, count + plane_offset, frame_sse,
          plane_luma_sse, inv_num_ref_pixels, decay_factor, inv_factor,
          weight_factor, d_factor, 1);
    }
    plane_offset += plane_h * plane_w;
  }
  aom_free(frame_sse);
  aom_free(luma_sse_sum);
}
