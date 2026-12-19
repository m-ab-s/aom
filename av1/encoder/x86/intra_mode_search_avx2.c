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

#include <assert.h>
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_ports/mem.h"
#include "av1/encoder/intra_mode_search_utils.h"

static inline void sobel_3x3_lowbd_8_avx2(const uint8_t *row_above,
                                          const uint8_t *row_cur,
                                          const uint8_t *row_below, __m128i *dx,
                                          __m128i *dy) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i raw_a = _mm_loadu_si128((const __m128i *)row_above);
  const __m128i raw_m = _mm_loadu_si128((const __m128i *)row_cur);
  const __m128i raw_b = _mm_loadu_si128((const __m128i *)row_below);

  const __m128i a_l = _mm_unpacklo_epi8(raw_a, zero);
  const __m128i a_m = _mm_unpacklo_epi8(_mm_srli_si128(raw_a, 1), zero);
  const __m128i a_r = _mm_unpacklo_epi8(_mm_srli_si128(raw_a, 2), zero);
  const __m128i m_l = _mm_unpacklo_epi8(raw_m, zero);
  const __m128i m_r = _mm_unpacklo_epi8(_mm_srli_si128(raw_m, 2), zero);
  const __m128i b_l = _mm_unpacklo_epi8(raw_b, zero);
  const __m128i b_m = _mm_unpacklo_epi8(_mm_srli_si128(raw_b, 1), zero);
  const __m128i b_r = _mm_unpacklo_epi8(_mm_srli_si128(raw_b, 2), zero);

  const __m128i v_l =
      _mm_add_epi16(_mm_add_epi16(a_l, b_l), _mm_slli_epi16(m_l, 1));
  const __m128i v_r =
      _mm_add_epi16(_mm_add_epi16(a_r, b_r), _mm_slli_epi16(m_r, 1));
  *dx = _mm_sub_epi16(v_r, v_l);

  const __m128i d_l = _mm_sub_epi16(b_l, a_l);
  const __m128i d_m = _mm_sub_epi16(b_m, a_m);
  const __m128i d_r = _mm_sub_epi16(b_r, a_r);
  *dy = _mm_add_epi16(_mm_add_epi16(d_l, d_r), _mm_slli_epi16(d_m, 1));
}

static inline void sobel_3x3_lowbd_6_avx2(const uint8_t *row_above,
                                          const uint8_t *row_cur,
                                          const uint8_t *row_below, __m128i *dx,
                                          __m128i *dy) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i a =
      _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)row_above), zero);
  const __m128i m =
      _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)row_cur), zero);
  const __m128i b =
      _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)row_below), zero);

  const __m128i v = _mm_add_epi16(_mm_add_epi16(a, b), _mm_slli_epi16(m, 1));
  // Zero unused lanes 6..7 so |dx[6..7]| cannot trigger the > 1609 64-bit path.
  *dx = _mm_blend_epi16(_mm_sub_epi16(_mm_srli_si128(v, 4), v),
                        _mm_setzero_si128(), 0xc0);

  const __m128i d = _mm_sub_epi16(b, a);
  const __m128i d_m = _mm_srli_si128(d, 2);
  const __m128i d_r = _mm_srli_si128(d, 4);
  *dy = _mm_add_epi16(_mm_add_epi16(d, d_r), _mm_slli_epi16(d_m, 1));
}

static_assert(HOG_BINS == 32 && HOG_FIX_PREC_BITS == 16, "");
static_assert(1609LL * 1334015LL <= INT32_MAX, "");

#define HOG_T15 -3194
#define HOG_T7 -72303
#define HOG_T23 59426
DECLARE_ALIGNED(32, static const int32_t,
                kHogTbl2[8]) = { -183158, -30982, 23479, 138594, 0, 0, 0, 0 };
DECLARE_ALIGNED(32, static const int32_t,
                kHogTbl3[8]) = { -441798, -109331, -48579, -16400,
                                 9749,    39306,   88393,  261639 };
DECLARE_ALIGNED(32, static const int32_t,
                kHogTbl4Lo[8]) = { -1334015, -261605, -138560, -88359,
                                   -59392,   -39272,  -23445,  -9715 };
DECLARE_ALIGNED(32, static const int32_t,
                kHogTbl4Hi[8]) = { 3228,  16434,  31016,  48612,
                                   72337, 109365, 183192, 441832 };

static inline void check_hog_thresholds_avx2(void) {
#ifndef NDEBUG
  const int32_t *const ref = av1_get_hog_thresholds();
  assert(ref[15] == HOG_T15 && ref[7] == HOG_T7 && ref[23] + 1 == HOG_T23);
  for (int i = 0; i < 4; ++i) {
    assert(kHogTbl2[i] == ref[8 * i + 3] + (i >= 2));
  }
  for (int i = 0; i < 8; ++i) {
    assert(kHogTbl3[i] == ref[4 * i + 1] + (i >= 4));
    assert(kHogTbl4Lo[i] == ref[2 * i]);
    assert(kHogTbl4Hi[i] == ref[16 + 2 * i] + 1);
  }
#endif
}

// Division-free 5-step binary search for 8 pixels in parallel.
// Requires |dx| <= 1609 so M[k] * |dx| fits in signed int32_t.
static inline __m256i get_8_hist_bin_idxs_32_avx2(__m256i dx32, __m256i dy32,
                                                  __m256i adx) {
  const __m256i sdy = _mm256_sign_epi32(dy32, dx32);
  const __m256i sdy_s16 = _mm256_slli_epi32(sdy, HOG_FIX_PREC_BITS);
  const __m256i is_nonneg = _mm256_cmpgt_epi32(sdy, _mm256_set1_epi32(-1));
  const __m256i adj_sdy_s16 = _mm256_sub_epi32(sdy_s16, is_nonneg);

  // Threshold multipliers M[k] = k <= 15 ? thresholds[k] : thresholds[k] + 1.
  const __m256i m0 = _mm256_cmpgt_epi32(
      adj_sdy_s16, _mm256_mullo_epi32(adx, _mm256_set1_epi32(HOG_T15)));
  __m256i idx = _mm256_and_si256(m0, _mm256_set1_epi32(16));

  const __m256i mt1 = _mm256_blendv_epi8(_mm256_set1_epi32(HOG_T7),
                                         _mm256_set1_epi32(HOG_T23), m0);
  const __m256i m1 =
      _mm256_cmpgt_epi32(adj_sdy_s16, _mm256_mullo_epi32(adx, mt1));
  idx = _mm256_add_epi32(idx, _mm256_and_si256(m1, _mm256_set1_epi32(8)));

  const __m256i tbl2 = _mm256_load_si256((const __m256i *)kHogTbl2);
  const __m256i mt2 =
      _mm256_permutevar8x32_epi32(tbl2, _mm256_srli_epi32(idx, 3));
  const __m256i m2 =
      _mm256_cmpgt_epi32(adj_sdy_s16, _mm256_mullo_epi32(adx, mt2));
  idx = _mm256_add_epi32(idx, _mm256_and_si256(m2, _mm256_set1_epi32(4)));

  const __m256i tbl3 = _mm256_load_si256((const __m256i *)kHogTbl3);
  const __m256i mt3 =
      _mm256_permutevar8x32_epi32(tbl3, _mm256_srli_epi32(idx, 2));
  const __m256i m3 =
      _mm256_cmpgt_epi32(adj_sdy_s16, _mm256_mullo_epi32(adx, mt3));
  idx = _mm256_add_epi32(idx, _mm256_and_si256(m3, _mm256_set1_epi32(2)));

  const __m256i tbl4_lo = _mm256_load_si256((const __m256i *)kHogTbl4Lo);
  const __m256i tbl4_hi = _mm256_load_si256((const __m256i *)kHogTbl4Hi);
  const __m256i sel4 = _mm256_srli_epi32(idx, 1);
  const __m256i mt4 =
      _mm256_blendv_epi8(_mm256_permutevar8x32_epi32(tbl4_lo, sel4),
                         _mm256_permutevar8x32_epi32(tbl4_hi, sel4), m0);
  const __m256i m4 =
      _mm256_cmpgt_epi32(adj_sdy_s16, _mm256_mullo_epi32(adx, mt4));
  return _mm256_sub_epi32(idx, m4);
}

#if CONFIG_AV1_HIGHBITDEPTH
// Exact 64-bit binary search for 4 pixels when |dx| > 1609 (up to 16380).
static inline __m128i get_4_hist_bin_idxs_64_avx2(__m128i dx4, __m128i dy4,
                                                  __m128i adx4) {
  const __m128i sdy = _mm_sign_epi32(dy4, dx4);
  const __m128i sdy_s16 = _mm_slli_epi32(sdy, HOG_FIX_PREC_BITS);
  const __m128i is_nonneg = _mm_cmpgt_epi32(sdy, _mm_set1_epi32(-1));
  const __m128i adj_sdy_s16_32 = _mm_sub_epi32(sdy_s16, is_nonneg);

  const __m256i adj_sdy_s16 = _mm256_cvtepi32_epi64(adj_sdy_s16_32);
  const __m256i adx64 = _mm256_cvtepi32_epi64(adx4);

  const __m256i m0 = _mm256_cmpgt_epi64(
      adj_sdy_s16, _mm256_mul_epi32(adx64, _mm256_set1_epi64x(HOG_T15)));
  __m256i idx = _mm256_and_si256(m0, _mm256_set1_epi64x(16));

  const __m256i mt1 = _mm256_blendv_epi8(_mm256_set1_epi64x(HOG_T7),
                                         _mm256_set1_epi64x(HOG_T23), m0);
  const __m256i m1 =
      _mm256_cmpgt_epi64(adj_sdy_s16, _mm256_mul_epi32(adx64, mt1));
  idx = _mm256_add_epi64(idx, _mm256_and_si256(m1, _mm256_set1_epi64x(8)));

  const __m256i tbl2 = _mm256_load_si256((const __m256i *)kHogTbl2);
  const __m256i mt2 =
      _mm256_permutevar8x32_epi32(tbl2, _mm256_srli_epi64(idx, 3));
  const __m256i m2 =
      _mm256_cmpgt_epi64(adj_sdy_s16, _mm256_mul_epi32(adx64, mt2));
  idx = _mm256_add_epi64(idx, _mm256_and_si256(m2, _mm256_set1_epi64x(4)));

  const __m256i tbl3 = _mm256_load_si256((const __m256i *)kHogTbl3);
  const __m256i mt3 =
      _mm256_permutevar8x32_epi32(tbl3, _mm256_srli_epi64(idx, 2));
  const __m256i m3 =
      _mm256_cmpgt_epi64(adj_sdy_s16, _mm256_mul_epi32(adx64, mt3));
  idx = _mm256_add_epi64(idx, _mm256_and_si256(m3, _mm256_set1_epi64x(2)));

  const __m256i tbl4_lo = _mm256_load_si256((const __m256i *)kHogTbl4Lo);
  const __m256i tbl4_hi = _mm256_load_si256((const __m256i *)kHogTbl4Hi);
  const __m256i sel4 = _mm256_srli_epi64(idx, 1);
  const __m256i mt4 =
      _mm256_blendv_epi8(_mm256_permutevar8x32_epi32(tbl4_lo, sel4),
                         _mm256_permutevar8x32_epi32(tbl4_hi, sel4), m0);
  const __m256i m4 =
      _mm256_cmpgt_epi64(adj_sdy_s16, _mm256_mul_epi32(adx64, mt4));
  idx = _mm256_sub_epi64(idx, m4);
  return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
      idx, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0)));
}

// Keep the rare 64-bit |dx| > 1609 fallback out of the 32-bit hot loop to
// avoid spilling vector/scalar state in the common case.
static AOM_NOINLINE __m256i get_8_hist_bin_idxs_64_slow_avx2(__m256i dx32,
                                                             __m256i dy32,
                                                             __m256i adx) {
  const __m128i b_lo = get_4_hist_bin_idxs_64_avx2(_mm256_castsi256_si128(dx32),
                                                   _mm256_castsi256_si128(dy32),
                                                   _mm256_castsi256_si128(adx));
  const __m128i b_hi = get_4_hist_bin_idxs_64_avx2(
      _mm256_extracti128_si256(dx32, 1), _mm256_extracti128_si256(dy32, 1),
      _mm256_extracti128_si256(adx, 1));
  return _mm256_setr_m128i(b_lo, b_hi);
}

static inline __m256i get_8_hist_bin_idxs_highbd_avx2(__m256i dx32,
                                                      __m256i dy32,
                                                      __m256i adx) {
  const __m256i over = _mm256_cmpgt_epi32(adx, _mm256_set1_epi32(1609));
  if (_mm256_testz_si256(over, over)) {
    return get_8_hist_bin_idxs_32_avx2(dx32, dy32, adx);
  }
  return get_8_hist_bin_idxs_64_slow_avx2(dx32, dy32, adx);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

static AOM_FORCE_INLINE void accum_hog_chunk_avx2(__m128i dx, __m128i dy,
                                                  int count, int highbd,
                                                  float *hist, float *total) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i temp = _mm_add_epi16(_mm_abs_epi16(dx), _mm_abs_epi16(dy));
  const int zero_mask = _mm_movemask_epi8(_mm_cmpeq_epi16(temp, zero));
  const int full_zero_mask = (count == 8) ? 0xffff : 0x0fff;
  if ((zero_mask & full_zero_mask) == full_zero_mask) return;

  const __m256i dx32 = _mm256_cvtepi16_epi32(dx);
  const __m256i dy32 = _mm256_cvtepi16_epi32(dy);
  const __m256i adx = _mm256_abs_epi32(dx32);
#if CONFIG_AV1_HIGHBITDEPTH
  const __m256i bins = highbd ? get_8_hist_bin_idxs_highbd_avx2(dx32, dy32, adx)
                              : get_8_hist_bin_idxs_32_avx2(dx32, dy32, adx);
#else
  (void)highbd;
  const __m256i bins = get_8_hist_bin_idxs_32_avx2(dx32, dy32, adx);
#endif

  DECLARE_ALIGNED(32, int32_t, bin_arr[8]);
  DECLARE_ALIGNED(16, uint16_t, temp_arr[8]);
  _mm256_store_si256((__m256i *)bin_arr, bins);
  _mm_store_si128((__m128i *)temp_arr, temp);

  const int dxz_mask =
      _mm_movemask_epi8(_mm_cmpeq_epi16(dx, zero)) & full_zero_mask;
  float row_total = *total;
  if (dxz_mask == 0) {
    for (int k = 0; k < count; ++k) {
      const float t = (float)temp_arr[k];
      row_total += t;
      hist[bin_arr[k]] += t;
    }
  } else {
    DECLARE_ALIGNED(16, int16_t, dx_arr[8]);
    _mm_store_si128((__m128i *)dx_arr, dx);
    for (int k = 0; k < count; ++k) {
      const uint16_t t = temp_arr[k];
      if (t == 0) continue;
      row_total += (float)t;
      if (dx_arr[k] == 0) {
        const float half = (float)(t >> 1);
        hist[0] += half;
        hist[HOG_BINS - 1] += half;
      } else {
        hist[bin_arr[k]] += (float)t;
      }
    }
  }
  *total = row_total;
}

static inline void store_grad_info_chunk_avx2(__m128i dx, __m128i dy,
                                              PixelLevelGradientInfo *dst,
                                              int count, int highbd) {
  static_assert(sizeof(PixelLevelGradientInfo) == 4 &&
                    offsetof(PixelLevelGradientInfo, abs_dx_abs_dy_sum) == 0 &&
                    offsetof(PixelLevelGradientInfo, hist_bin_idx) == 2 &&
                    offsetof(PixelLevelGradientInfo, is_dx_zero) == 3,
                "");
  const __m128i zero = _mm_setzero_si128();
  const __m128i temp = _mm_add_epi16(_mm_abs_epi16(dx), _mm_abs_epi16(dy));
  const __m256i dx32 = _mm256_cvtepi16_epi32(dx);
  const __m256i dy32 = _mm256_cvtepi16_epi32(dy);
  const __m256i adx = _mm256_abs_epi32(dx32);
#if CONFIG_AV1_HIGHBITDEPTH
  const __m256i bins = highbd ? get_8_hist_bin_idxs_highbd_avx2(dx32, dy32, adx)
                              : get_8_hist_bin_idxs_32_avx2(dx32, dy32, adx);
#else
  (void)highbd;
  const __m256i bins = get_8_hist_bin_idxs_32_avx2(dx32, dy32, adx);
#endif
  const __m128i bins_lo = _mm256_castsi256_si128(bins);
  const __m128i bins_hi = _mm256_extracti128_si256(bins, 1);
  const __m128i dxz16 = _mm_cmpeq_epi16(dx, zero);
  const __m128i hi16 = _mm_blendv_epi8(_mm_packs_epi32(bins_lo, bins_hi),
                                       _mm_set1_epi16(HOG_BINS), dxz16);

  const __m128i keep_b3 = _mm_set1_epi32((int)0xff000000u);
  const __m128i out_lo = _mm_unpacklo_epi16(temp, hi16);
  const __m128i out_hi = _mm_unpackhi_epi16(temp, hi16);
  const __m128i old_lo = _mm_loadu_si128((const __m128i *)dst);
  _mm_storeu_si128((__m128i *)dst,
                   _mm_or_si128(out_lo, _mm_and_si128(old_lo, keep_b3)));
  if (count == 8) {
    const __m128i old_hi = _mm_loadu_si128((const __m128i *)(dst + 4));
    _mm_storeu_si128((__m128i *)(dst + 4),
                     _mm_or_si128(out_hi, _mm_and_si128(old_hi, keep_b3)));
  } else {
    const __m128i old_hi = _mm_loadl_epi64((const __m128i *)(dst + 4));
    _mm_storel_epi64((__m128i *)(dst + 4),
                     _mm_or_si128(out_hi, _mm_and_si128(old_hi, keep_b3)));
  }
}

void av1_lowbd_generate_hog_avx2(const uint8_t *src, int stride, int rows,
                                 int cols, float *hist) {
  assert(src != NULL && hist != NULL);
  check_hog_thresholds_avx2();
  float total = 0.1f;
  if (cols >= 3 && rows >= 3) {
    src += stride;
    for (int r = 1; r < rows - 1; ++r) {
      const uint8_t *const row_above = src - stride;
      const uint8_t *const row_cur = src;
      const uint8_t *const row_below = src + stride;
      int c = 1;
      for (; c + 15 <= cols; c += 8) {
        __m128i dx, dy;
        sobel_3x3_lowbd_8_avx2(row_above + c - 1, row_cur + c - 1,
                               row_below + c - 1, &dx, &dy);
        accum_hog_chunk_avx2(dx, dy, 8, 0, hist, &total);
      }
      if (c + 7 <= cols) {
        __m128i dx, dy;
        sobel_3x3_lowbd_6_avx2(row_above + c - 1, row_cur + c - 1,
                               row_below + c - 1, &dx, &dy);
        accum_hog_chunk_avx2(dx, dy, 6, 0, hist, &total);
        c += 6;
      }
      if (c < cols - 1) {
        int v0 = row_above[c - 1] + 2 * row_cur[c - 1] + row_below[c - 1];
        int v1 = row_above[c] + 2 * row_cur[c] + row_below[c];
        int d0 = row_below[c - 1] - row_above[c - 1];
        int d1 = row_below[c] - row_above[c];
        for (; c < cols - 1; ++c) {
          const int above_r = row_above[c + 1];
          const int cur_r = row_cur[c + 1];
          const int below_r = row_below[c + 1];
          const int v2 = above_r + 2 * cur_r + below_r;
          const int d2 = below_r - above_r;
          const int dx = v2 - v0;
          const int dy = d0 + 2 * d1 + d2;
          v0 = v1;
          v1 = v2;
          d0 = d1;
          d1 = d2;

          if ((dx | dy) == 0) continue;
          const int temp = abs(dx) + abs(dy);
          total += (float)temp;
          if (dx == 0) {
            // dx + dy is always even, so temp = |dy| is even when dx == 0.
            assert((temp & 1) == 0);
            const float half = (float)(temp >> 1);
            hist[0] += half;
            hist[HOG_BINS - 1] += half;
          } else {
            const int idx = get_hist_bin_idx(dx, dy);
            assert(idx >= 0 && idx < HOG_BINS);
            hist[idx] += (float)temp;
          }
        }
      }
      src += stride;
    }
  }
  normalize_hog(total, hist);
}

void av1_lowbd_compute_gradient_info_sb_avx2(MACROBLOCK *const x,
                                             BLOCK_SIZE sb_size,
                                             PLANE_TYPE plane) {
  assert(x != NULL && sb_size < BLOCK_SIZES_ALL);
  check_hog_thresholds_avx2();
  PixelLevelGradientInfo *const grad_info_sb =
      x->pixel_gradient_info + plane * MAX_SB_SQUARE;
  const uint8_t *src = x->plane[plane].src.buf;
  const int stride = x->plane[plane].src.stride;
  const int ss_x = x->e_mbd.plane[plane].subsampling_x;
  const int ss_y = x->e_mbd.plane[plane].subsampling_y;
  const int sb_height = block_size_high[sb_size] >> ss_y;
  const int sb_width = block_size_wide[sb_size] >> ss_x;
  if (sb_width < 3 || sb_height < 3) return;
  src += stride;
  for (int r = 1; r < sb_height - 1; ++r) {
    const uint8_t *const row_above = src - stride;
    const uint8_t *const row_cur = src;
    const uint8_t *const row_below = src + stride;
    PixelLevelGradientInfo *const row_info = grad_info_sb + r * sb_width;
    int c = 1;
    for (; c + 15 <= sb_width; c += 8) {
      __m128i dx, dy;
      sobel_3x3_lowbd_8_avx2(row_above + c - 1, row_cur + c - 1,
                             row_below + c - 1, &dx, &dy);
      store_grad_info_chunk_avx2(dx, dy, row_info + c, 8, 0);
    }
    if (c + 7 <= sb_width) {
      __m128i dx, dy;
      sobel_3x3_lowbd_6_avx2(row_above + c - 1, row_cur + c - 1,
                             row_below + c - 1, &dx, &dy);
      store_grad_info_chunk_avx2(dx, dy, row_info + c, 6, 0);
      c += 6;
    }
    if (c < sb_width - 1) {
      int v0 = row_above[c - 1] + 2 * row_cur[c - 1] + row_below[c - 1];
      int v1 = row_above[c] + 2 * row_cur[c] + row_below[c];
      int d0 = row_below[c - 1] - row_above[c - 1];
      int d1 = row_below[c] - row_above[c];
      for (; c < sb_width - 1; ++c) {
        const int above_r = row_above[c + 1];
        const int cur_r = row_cur[c + 1];
        const int below_r = row_below[c + 1];
        const int v2 = above_r + 2 * cur_r + below_r;
        const int d2 = below_r - above_r;
        const int dx = v2 - v0;
        const int dy = d0 + 2 * d1 + d2;
        v0 = v1;
        v1 = v2;
        d0 = d1;
        d1 = d2;

        row_info[c].abs_dx_abs_dy_sum = (uint16_t)(abs(dx) + abs(dy));
        row_info[c].hist_bin_idx =
            (dx == 0) ? HOG_BINS : (int8_t)get_hist_bin_idx(dx, dy);
      }
    }
    src += stride;
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
static inline void sobel_3x3_highbd_8_avx2(const uint16_t *row_above,
                                           const uint16_t *row_cur,
                                           const uint16_t *row_below,
                                           __m128i *dx, __m128i *dy) {
  const __m128i a_l = _mm_loadu_si128((const __m128i *)row_above);
  const __m128i a_m = _mm_loadu_si128((const __m128i *)(row_above + 1));
  const __m128i a_r = _mm_loadu_si128((const __m128i *)(row_above + 2));
  const __m128i m_l = _mm_loadu_si128((const __m128i *)row_cur);
  const __m128i m_r = _mm_loadu_si128((const __m128i *)(row_cur + 2));
  const __m128i b_l = _mm_loadu_si128((const __m128i *)row_below);
  const __m128i b_m = _mm_loadu_si128((const __m128i *)(row_below + 1));
  const __m128i b_r = _mm_loadu_si128((const __m128i *)(row_below + 2));

  const __m128i v_l =
      _mm_add_epi16(_mm_add_epi16(a_l, b_l), _mm_slli_epi16(m_l, 1));
  const __m128i v_r =
      _mm_add_epi16(_mm_add_epi16(a_r, b_r), _mm_slli_epi16(m_r, 1));
  *dx = _mm_sub_epi16(v_r, v_l);

  const __m128i d_l = _mm_sub_epi16(b_l, a_l);
  const __m128i d_m = _mm_sub_epi16(b_m, a_m);
  const __m128i d_r = _mm_sub_epi16(b_r, a_r);
  *dy = _mm_add_epi16(_mm_add_epi16(d_l, d_r), _mm_slli_epi16(d_m, 1));
}

static inline void sobel_3x3_highbd_6_avx2(const uint16_t *row_above,
                                           const uint16_t *row_cur,
                                           const uint16_t *row_below,
                                           __m128i *dx, __m128i *dy) {
  const __m128i a = _mm_loadu_si128((const __m128i *)row_above);
  const __m128i m = _mm_loadu_si128((const __m128i *)row_cur);
  const __m128i b = _mm_loadu_si128((const __m128i *)row_below);

  const __m128i v = _mm_add_epi16(_mm_add_epi16(a, b), _mm_slli_epi16(m, 1));
  // Zero unused lanes 6..7 so |dx[6..7]| cannot trigger the > 1609 64-bit path.
  *dx = _mm_blend_epi16(_mm_sub_epi16(_mm_srli_si128(v, 4), v),
                        _mm_setzero_si128(), 0xc0);

  const __m128i d = _mm_sub_epi16(b, a);
  const __m128i d_m = _mm_srli_si128(d, 2);
  const __m128i d_r = _mm_srli_si128(d, 4);
  *dy = _mm_add_epi16(_mm_add_epi16(d, d_r), _mm_slli_epi16(d_m, 1));
}

void av1_highbd_generate_hog_avx2(const uint8_t *src8, int stride, int rows,
                                  int cols, float *hist) {
  assert(src8 != NULL && hist != NULL);
  check_hog_thresholds_avx2();
  float total = 0.1f;
  if (cols >= 3 && rows >= 3) {
    const uint16_t *src = CONVERT_TO_SHORTPTR(src8);
    src += stride;
    for (int r = 1; r < rows - 1; ++r) {
      const uint16_t *const row_above = src - stride;
      const uint16_t *const row_cur = src;
      const uint16_t *const row_below = src + stride;
      int c = 1;
      for (; c + 9 <= cols; c += 8) {
        __m128i dx, dy;
        sobel_3x3_highbd_8_avx2(row_above + c - 1, row_cur + c - 1,
                                row_below + c - 1, &dx, &dy);
        accum_hog_chunk_avx2(dx, dy, 8, 1, hist, &total);
      }
      if (c + 7 <= cols) {
        __m128i dx, dy;
        sobel_3x3_highbd_6_avx2(row_above + c - 1, row_cur + c - 1,
                                row_below + c - 1, &dx, &dy);
        accum_hog_chunk_avx2(dx, dy, 6, 1, hist, &total);
        c += 6;
      }
      if (c < cols - 1) {
        int v0 = row_above[c - 1] + 2 * row_cur[c - 1] + row_below[c - 1];
        int v1 = row_above[c] + 2 * row_cur[c] + row_below[c];
        int d0 = row_below[c - 1] - row_above[c - 1];
        int d1 = row_below[c] - row_above[c];
        for (; c < cols - 1; ++c) {
          const int above_r = row_above[c + 1];
          const int cur_r = row_cur[c + 1];
          const int below_r = row_below[c + 1];
          const int v2 = above_r + 2 * cur_r + below_r;
          const int d2 = below_r - above_r;
          const int dx = v2 - v0;
          const int dy = d0 + 2 * d1 + d2;
          v0 = v1;
          v1 = v2;
          d0 = d1;
          d1 = d2;

          if ((dx | dy) == 0) continue;
          const int temp = abs(dx) + abs(dy);
          total += (float)temp;
          if (dx == 0) {
            // dx + dy is always even, so temp = |dy| is even when dx == 0.
            assert((temp & 1) == 0);
            const float half = (float)(temp >> 1);
            hist[0] += half;
            hist[HOG_BINS - 1] += half;
          } else {
            const int idx = get_hist_bin_idx(dx, dy);
            assert(idx >= 0 && idx < HOG_BINS);
            hist[idx] += (float)temp;
          }
        }
      }
      src += stride;
    }
  }
  normalize_hog(total, hist);
}

void av1_highbd_compute_gradient_info_sb_avx2(MACROBLOCK *const x,
                                              BLOCK_SIZE sb_size,
                                              PLANE_TYPE plane) {
  assert(x != NULL && sb_size < BLOCK_SIZES_ALL);
  check_hog_thresholds_avx2();
  PixelLevelGradientInfo *const grad_info_sb =
      x->pixel_gradient_info + plane * MAX_SB_SQUARE;
  const uint16_t *src = CONVERT_TO_SHORTPTR(x->plane[plane].src.buf);
  const int stride = x->plane[plane].src.stride;
  const int ss_x = x->e_mbd.plane[plane].subsampling_x;
  const int ss_y = x->e_mbd.plane[plane].subsampling_y;
  const int sb_height = block_size_high[sb_size] >> ss_y;
  const int sb_width = block_size_wide[sb_size] >> ss_x;
  if (sb_width < 3 || sb_height < 3) return;
  src += stride;
  for (int r = 1; r < sb_height - 1; ++r) {
    const uint16_t *const row_above = src - stride;
    const uint16_t *const row_cur = src;
    const uint16_t *const row_below = src + stride;
    PixelLevelGradientInfo *const row_info = grad_info_sb + r * sb_width;
    int c = 1;
    for (; c + 9 <= sb_width; c += 8) {
      __m128i dx, dy;
      sobel_3x3_highbd_8_avx2(row_above + c - 1, row_cur + c - 1,
                              row_below + c - 1, &dx, &dy);
      store_grad_info_chunk_avx2(dx, dy, row_info + c, 8, 1);
    }
    if (c + 7 <= sb_width) {
      __m128i dx, dy;
      sobel_3x3_highbd_6_avx2(row_above + c - 1, row_cur + c - 1,
                              row_below + c - 1, &dx, &dy);
      store_grad_info_chunk_avx2(dx, dy, row_info + c, 6, 1);
      c += 6;
    }
    if (c < sb_width - 1) {
      int v0 = row_above[c - 1] + 2 * row_cur[c - 1] + row_below[c - 1];
      int v1 = row_above[c] + 2 * row_cur[c] + row_below[c];
      int d0 = row_below[c - 1] - row_above[c - 1];
      int d1 = row_below[c] - row_above[c];
      for (; c < sb_width - 1; ++c) {
        const int above_r = row_above[c + 1];
        const int cur_r = row_cur[c + 1];
        const int below_r = row_below[c + 1];
        const int v2 = above_r + 2 * cur_r + below_r;
        const int d2 = below_r - above_r;
        const int dx = v2 - v0;
        const int dy = d0 + 2 * d1 + d2;
        v0 = v1;
        v1 = v2;
        d0 = d1;
        d1 = d2;

        row_info[c].abs_dx_abs_dy_sum = (uint16_t)(abs(dx) + abs(dy));
        row_info[c].hist_bin_idx =
            (dx == 0) ? HOG_BINS : (int8_t)get_hist_bin_idx(dx, dy);
      }
    }
    src += stride;
  }
}
#endif  // CONFIG_AV1_HIGHBITDEPTH
