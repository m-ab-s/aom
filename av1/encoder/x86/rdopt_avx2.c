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

#include <assert.h>
#include <immintrin.h>
#include "aom_dsp/x86/mem_sse2.h"
#include "aom_dsp/x86/synonyms_avx2.h"

#include "config/av1_rtcd.h"
#include "av1/encoder/rdopt.h"

static inline uint64_t xx_cvtsi128_si64(__m128i a) {
#if AOM_ARCH_X86_64
  return (uint64_t)_mm_cvtsi128_si64(a);
#else
  uint64_t tmp;
  _mm_storel_epi64((__m128i *)&tmp, a);
  return tmp;
#endif
}

// Sums the 8 signed 32-bit lanes of v into a signed 64-bit result.
static inline int64_t hsum_epi32x8_to_64(__m256i v) {
  const __m256i s4 =
      _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)),
                       _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)));
  const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s4),
                                   _mm256_extracti128_si256(s4, 1));
  const __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
  return (int64_t)xx_cvtsi128_si64(s1);
}

// Sums the 4 signed 32-bit lanes of v into a signed 64-bit result.
static inline int64_t hsum_epi32x4_to_64(__m128i v) {
  const __m256i s4 = _mm256_cvtepi32_epi64(v);
  const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s4),
                                   _mm256_extracti128_si256(s4, 1));
  const __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
  return (int64_t)xx_cvtsi128_si64(s1);
}

// Sums the 2 low signed 32-bit lanes of v into a signed 64-bit result.
static inline int64_t hsum_epi32x2_to_64(__m128i v) {
  return (int64_t)_mm_cvtsi128_si32(v) + (int64_t)_mm_extract_epi32(v, 1);
}

void av1_get_horver_correlation_full_avx2(const int16_t *diff, int stride,
                                          int width, int height, float *hcorr,
                                          float *vcorr) {
  // The following notation is used:
  // x - current pixel
  // y - right neighbour pixel
  // z - below neighbour pixel
  int64_t xy_sum = 0, xz_sum = 0, x_sum = 0, x2_sum = 0;
  int64_t x_firstrow = 0, x2_firstrow = 0, x_finalrow = 0, x2_finalrow = 0;
  int64_t x_firstcol = 0, x2_firstcol = 0, x_finalcol = 0, x2_finalcol = 0;

  assert(width >= 4 && height >= 4 && (width & (width - 1)) == 0);
  const __m256i ones = _mm256_set1_epi16(1);
  const int h_m1 = height - 1;

  if (width >= 16) {
    // Masks out the last lane (j + 15) of the final 16-column chunk, which has
    // no right neighbour.
    const __m256i last_mask = _mm256_setr_epi16(-1, -1, -1, -1, -1, -1, -1, -1,
                                                -1, -1, -1, -1, -1, -1, -1, 0);
    // Accumulate x * y, x * z, x and x^2 over all rows but the last. The int32
    // accumulators are flushed to int64 every 8 rows, so that even 12-bit
    // 128-wide input (|x| <= 4095) cannot overflow:
    // 8 rows * 8 chunks * 2 * 4095^2 < 2^31.
    int i = 0;
    while (i < h_m1) {
      const int end = AOMMIN(i + 8, h_m1);
      __m256i vxy = _mm256_setzero_si256(), vxz = _mm256_setzero_si256();
      __m256i vx = _mm256_setzero_si256(), vx2 = _mm256_setzero_si256();
      for (; i < end; ++i) {
        const int16_t *row = diff + i * stride;
        const int16_t *nxt = row + stride;
        const int32_t c0 = row[0], cn = row[width - 1];
        x_firstcol += c0;
        x2_firstcol += (int64_t)c0 * c0;
        x_finalcol += cn;
        x2_finalcol += (int64_t)cn * cn;
        int j = 0;
        for (; j < width - 16; j += 16) {
          const __m256i cur = _mm256_loadu_si256((const __m256i *)(row + j));
          const __m256i rgt =
              _mm256_loadu_si256((const __m256i *)(row + j + 1));
          const __m256i blw = _mm256_loadu_si256((const __m256i *)(nxt + j));
          vxy = _mm256_add_epi32(vxy, _mm256_madd_epi16(cur, rgt));
          vxz = _mm256_add_epi32(vxz, _mm256_madd_epi16(cur, blw));
          vx = _mm256_add_epi32(vx, _mm256_madd_epi16(cur, ones));
          vx2 = _mm256_add_epi32(vx2, _mm256_madd_epi16(cur, cur));
        }
        // Final 16-column chunk: build the right neighbours by shifting cur
        // down by one lane instead of reading past the end of the row.
        const __m256i cur = _mm256_loadu_si256((const __m256i *)(row + j));
        const __m256i cur_m = _mm256_and_si256(cur, last_mask);
        const __m256i hi_sh = _mm256_permute2x128_si256(cur, cur, 0x81);
        const __m256i rgt = _mm256_alignr_epi8(hi_sh, cur, 2);
        const __m256i blw = _mm256_loadu_si256((const __m256i *)(nxt + j));
        vxy = _mm256_add_epi32(vxy, _mm256_madd_epi16(cur_m, rgt));
        vxz = _mm256_add_epi32(vxz, _mm256_madd_epi16(cur, blw));
        vx = _mm256_add_epi32(vx, _mm256_madd_epi16(cur, ones));
        vx2 = _mm256_add_epi32(vx2, _mm256_madd_epi16(cur, cur));
      }
      xy_sum += hsum_epi32x8_to_64(vxy);
      xz_sum += hsum_epi32x8_to_64(vxz);
      x_sum += hsum_epi32x8_to_64(vx);
      x2_sum += hsum_epi32x8_to_64(vx2);
    }

    // First row sums, and the final row's sums and horizontal correlation.
    const int16_t *first = diff;
    const int16_t *last = diff + h_m1 * stride;
    const int32_t c0 = last[0], cn = last[width - 1];
    x_firstcol += c0;
    x2_firstcol += (int64_t)c0 * c0;
    x_finalcol += cn;
    x2_finalcol += (int64_t)cn * cn;
    __m256i vfx = _mm256_setzero_si256(), vfx2 = _mm256_setzero_si256();
    __m256i vlx = _mm256_setzero_si256(), vlx2 = _mm256_setzero_si256();
    __m256i vlxy = _mm256_setzero_si256();
    for (int j = 0; j < width; j += 16) {
      const __m256i f = _mm256_loadu_si256((const __m256i *)(first + j));
      const __m256i l = _mm256_loadu_si256((const __m256i *)(last + j));
      vfx = _mm256_add_epi32(vfx, _mm256_madd_epi16(f, ones));
      vfx2 = _mm256_add_epi32(vfx2, _mm256_madd_epi16(f, f));
      vlx = _mm256_add_epi32(vlx, _mm256_madd_epi16(l, ones));
      vlx2 = _mm256_add_epi32(vlx2, _mm256_madd_epi16(l, l));
      if (j < width - 16) {
        const __m256i lr = _mm256_loadu_si256((const __m256i *)(last + j + 1));
        vlxy = _mm256_add_epi32(vlxy, _mm256_madd_epi16(l, lr));
      } else {
        const __m256i hi_sh = _mm256_permute2x128_si256(l, l, 0x81);
        const __m256i lr = _mm256_alignr_epi8(hi_sh, l, 2);
        vlxy = _mm256_add_epi32(
            vlxy, _mm256_madd_epi16(_mm256_and_si256(l, last_mask), lr));
      }
    }
    x_firstrow = hsum_epi32x8_to_64(vfx);
    x2_firstrow = hsum_epi32x8_to_64(vfx2);
    x_finalrow = hsum_epi32x8_to_64(vlx);
    x2_finalrow = hsum_epi32x8_to_64(vlx2);
    xy_sum += hsum_epi32x8_to_64(vlxy);
    x_sum += x_finalrow;
    x2_sum += x2_finalrow;
  } else if (width == 8) {
    // height <= 32, so the int32 accumulators cannot overflow.
    const __m128i ones128 = _mm256_castsi256_si128(ones);
    const __m128i m7 = _mm_setr_epi16(-1, -1, -1, -1, -1, -1, -1, 0);
    __m128i vxy = _mm_setzero_si128(), vxz = _mm_setzero_si128();
    __m128i vx = _mm_setzero_si128(), vx2 = _mm_setzero_si128();
    for (int i = 0; i < h_m1; ++i) {
      const int16_t *row = diff + i * stride;
      const int32_t c0 = row[0], cn = row[7];
      x_firstcol += c0;
      x2_firstcol += (int64_t)c0 * c0;
      x_finalcol += cn;
      x2_finalcol += (int64_t)cn * cn;
      const __m128i cur = _mm_loadu_si128((const __m128i *)row);
      const __m128i blw = _mm_loadu_si128((const __m128i *)(row + stride));
      vxy = _mm_add_epi32(
          vxy, _mm_madd_epi16(_mm_and_si128(cur, m7), _mm_srli_si128(cur, 2)));
      vxz = _mm_add_epi32(vxz, _mm_madd_epi16(cur, blw));
      vx = _mm_add_epi32(vx, _mm_madd_epi16(cur, ones128));
      vx2 = _mm_add_epi32(vx2, _mm_madd_epi16(cur, cur));
    }
    const int16_t *last = diff + h_m1 * stride;
    x_firstcol += last[0];
    x2_firstcol += (int64_t)last[0] * last[0];
    x_finalcol += last[7];
    x2_finalcol += (int64_t)last[7] * last[7];
    const __m128i f = _mm_loadu_si128((const __m128i *)diff);
    const __m128i l = _mm_loadu_si128((const __m128i *)last);
    vxy = _mm_add_epi32(
        vxy, _mm_madd_epi16(_mm_and_si128(l, m7), _mm_srli_si128(l, 2)));
    const __m128i vlx = _mm_madd_epi16(l, ones128);
    const __m128i vlx2 = _mm_madd_epi16(l, l);
    vx = _mm_add_epi32(vx, vlx);
    vx2 = _mm_add_epi32(vx2, vlx2);
    xy_sum = hsum_epi32x4_to_64(vxy);
    xz_sum = hsum_epi32x4_to_64(vxz);
    x_sum = hsum_epi32x4_to_64(vx);
    x2_sum = hsum_epi32x4_to_64(vx2);
    x_firstrow = hsum_epi32x4_to_64(_mm_madd_epi16(f, ones128));
    x2_firstrow = hsum_epi32x4_to_64(_mm_madd_epi16(f, f));
    x_finalrow = hsum_epi32x4_to_64(vlx);
    x2_finalrow = hsum_epi32x4_to_64(vlx2);
  } else {
    assert(width == 4);
    // Only the 2 low int32 lanes are used: each holds the sum of 2 columns.
    const __m128i ones128 = _mm256_castsi256_si128(ones);
    const __m128i m3 = _mm_setr_epi16(-1, -1, -1, 0, 0, 0, 0, 0);
    __m128i vxy = _mm_setzero_si128(), vxz = _mm_setzero_si128();
    __m128i vx = _mm_setzero_si128(), vx2 = _mm_setzero_si128();
    for (int i = 0; i < h_m1; ++i) {
      const int16_t *row = diff + i * stride;
      x_firstcol += row[0];
      x2_firstcol += (int64_t)row[0] * row[0];
      x_finalcol += row[3];
      x2_finalcol += (int64_t)row[3] * row[3];
      const __m128i cur = _mm_loadl_epi64((const __m128i *)row);
      const __m128i blw = _mm_loadl_epi64((const __m128i *)(row + stride));
      vxy = _mm_add_epi32(
          vxy, _mm_madd_epi16(_mm_and_si128(cur, m3), _mm_srli_si128(cur, 2)));
      vxz = _mm_add_epi32(vxz, _mm_madd_epi16(cur, blw));
      vx = _mm_add_epi32(vx, _mm_madd_epi16(cur, ones128));
      vx2 = _mm_add_epi32(vx2, _mm_madd_epi16(cur, cur));
    }
    const int16_t *last = diff + h_m1 * stride;
    x_firstcol += last[0];
    x2_firstcol += (int64_t)last[0] * last[0];
    x_finalcol += last[3];
    x2_finalcol += (int64_t)last[3] * last[3];
    const __m128i f = _mm_loadl_epi64((const __m128i *)diff);
    const __m128i l = _mm_loadl_epi64((const __m128i *)last);
    vxy = _mm_add_epi32(
        vxy, _mm_madd_epi16(_mm_and_si128(l, m3), _mm_srli_si128(l, 2)));
    const __m128i vlx = _mm_madd_epi16(l, ones128);
    const __m128i vlx2 = _mm_madd_epi16(l, l);
    vx = _mm_add_epi32(vx, vlx);
    vx2 = _mm_add_epi32(vx2, vlx2);
    xy_sum = hsum_epi32x2_to_64(vxy);
    xz_sum = hsum_epi32x2_to_64(vxz);
    x_sum = hsum_epi32x2_to_64(vx);
    x2_sum = hsum_epi32x2_to_64(vx2);
    x_firstrow = hsum_epi32x2_to_64(_mm_madd_epi16(f, ones128));
    x2_firstrow = hsum_epi32x2_to_64(_mm_madd_epi16(f, f));
    x_finalrow = hsum_epi32x2_to_64(vlx);
    x2_finalrow = hsum_epi32x2_to_64(vlx2);
  }

  int64_t xhor_sum = x_sum - x_finalcol;
  int64_t xver_sum = x_sum - x_finalrow;
  int64_t y_sum = x_sum - x_firstcol;
  int64_t z_sum = x_sum - x_firstrow;
  int64_t x2hor_sum = x2_sum - x2_finalcol;
  int64_t x2ver_sum = x2_sum - x2_finalrow;
  int64_t y2_sum = x2_sum - x2_firstcol;
  int64_t z2_sum = x2_sum - x2_firstrow;

  const float num_hor = (float)(height * (width - 1));
  const float num_ver = (float)((height - 1) * width);

  const float xhor_var_n = x2hor_sum - (xhor_sum * xhor_sum) / num_hor;
  const float xver_var_n = x2ver_sum - (xver_sum * xver_sum) / num_ver;

  const float y_var_n = y2_sum - (y_sum * y_sum) / num_hor;
  const float z_var_n = z2_sum - (z_sum * z_sum) / num_ver;

  const float xy_var_n = xy_sum - (xhor_sum * y_sum) / num_hor;
  const float xz_var_n = xz_sum - (xver_sum * z_sum) / num_ver;

  if (xhor_var_n > 0 && y_var_n > 0) {
    *hcorr = xy_var_n / sqrtf(xhor_var_n * y_var_n);
    *hcorr = *hcorr < 0 ? 0 : *hcorr;
  } else {
    *hcorr = 1.0;
  }
  if (xver_var_n > 0 && z_var_n > 0) {
    *vcorr = xz_var_n / sqrtf(xver_var_n * z_var_n);
    *vcorr = *vcorr < 0 ? 0 : *vcorr;
  } else {
    *vcorr = 1.0;
  }
}

static inline uint64_t sum_u32x4_to_u64(__m128i v) {
  const __m256i v64 = _mm256_cvtepu32_epi64(v);
  const __m128i sum2 = _mm_add_epi64(_mm256_castsi256_si128(v64),
                                     _mm256_extracti128_si256(v64, 1));
  const __m128i sum1 = _mm_add_epi64(sum2, _mm_srli_si128(sum2, 8));
  return xx_cvtsi128_si64(sum1);
}

static inline uint64_t sum_u32x8_to_u64(__m256i v) {
  const __m256i lo64 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v));
  const __m256i hi64 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(v, 1));
  const __m256i sum4 = _mm256_add_epi64(lo64, hi64);
  const __m128i sum2 = _mm_add_epi64(_mm256_castsi256_si128(sum4),
                                     _mm256_extracti128_si256(sum4, 1));
  const __m128i sum1 = _mm_add_epi64(sum2, _mm_srli_si128(sum2, 8));
  return xx_cvtsi128_si64(sum1);
}

void av1_get_energy_distribution_finer_avx2(const int16_t *diff, int stride,
                                            int bw, int bh, float *hordist,
                                            float *verdist) {
  const int w_shift = bw <= 8 ? 0 : 1;
  const int h_shift = bh <= 8 ? 0 : 1;
  const int esq_w = bw >> w_shift;
  const int esq_h = bh >> h_shift;
  assert(esq_w <= 16);
  assert(esq_h <= 16);
  uint32_t col_sum[16] = { 0 };
  uint32_t row_sum[16] = { 0 };
  uint64_t total = 0;

  if (bw == 4) {
    __m128i v_col = _mm_setzero_si128();
    if (h_shift == 0) {
      for (int i = 0; i < esq_h; ++i) {
        const __m128i d = _mm_cvtepi16_epi32(
            _mm_loadl_epi64((const __m128i *)(diff + i * stride)));
        const __m128i sq = _mm_mullo_epi32(d, d);
        v_col = _mm_add_epi32(v_col, sq);
        const __m128i s1 = _mm_hadd_epi32(sq, sq);
        const __m128i s2 = _mm_hadd_epi32(s1, s1);
        row_sum[i] = (uint32_t)_mm_cvtsi128_si32(s2);
      }
    } else {
      for (int i = 0; i < esq_h; ++i) {
        const __m128i d0 =
            _mm_loadl_epi64((const __m128i *)(diff + (2 * i) * stride));
        const __m128i d1 =
            _mm_loadl_epi64((const __m128i *)(diff + (2 * i + 1) * stride));
        const __m128i d01 = _mm_unpacklo_epi16(d0, d1);
        const __m128i sq = _mm_madd_epi16(d01, d01);
        v_col = _mm_add_epi32(v_col, sq);
        const __m128i s1 = _mm_hadd_epi32(sq, sq);
        const __m128i s2 = _mm_hadd_epi32(s1, s1);
        row_sum[i] = (uint32_t)_mm_cvtsi128_si32(s2);
      }
    }
    _mm_storeu_si128((__m128i *)col_sum, v_col);
    total = sum_u32x4_to_u64(v_col);
  } else if (bw == 8) {
    __m256i v_col = _mm256_setzero_si256();
    if (h_shift == 0) {
      for (int i = 0; i < esq_h; ++i) {
        const __m256i d = _mm256_cvtepi16_epi32(
            _mm_loadu_si128((const __m128i *)(diff + i * stride)));
        const __m256i sq = _mm256_mullo_epi32(d, d);
        v_col = _mm256_add_epi32(v_col, sq);
        const __m128i sq128 = _mm_add_epi32(_mm256_castsi256_si128(sq),
                                            _mm256_extracti128_si256(sq, 1));
        const __m128i s1 = _mm_hadd_epi32(sq128, sq128);
        const __m128i s2 = _mm_hadd_epi32(s1, s1);
        row_sum[i] = (uint32_t)_mm_cvtsi128_si32(s2);
      }
    } else {
      for (int i = 0; i < esq_h; ++i) {
        const __m128i d0 =
            _mm_loadu_si128((const __m128i *)(diff + (2 * i) * stride));
        const __m128i d1 =
            _mm_loadu_si128((const __m128i *)(diff + (2 * i + 1) * stride));
        const __m256i d0_256 = _mm256_cvtepi16_epi32(d0);
        const __m256i d1_256 = _mm256_cvtepi16_epi32(d1);
        const __m256i sq = _mm256_add_epi32(_mm256_mullo_epi32(d0_256, d0_256),
                                            _mm256_mullo_epi32(d1_256, d1_256));
        v_col = _mm256_add_epi32(v_col, sq);
        const __m128i sq128 = _mm_add_epi32(_mm256_castsi256_si128(sq),
                                            _mm256_extracti128_si256(sq, 1));
        const __m128i s1 = _mm_hadd_epi32(sq128, sq128);
        const __m128i s2 = _mm_hadd_epi32(s1, s1);
        row_sum[i] = (uint32_t)_mm_cvtsi128_si32(s2);
      }
    }
    _mm256_storeu_si256((__m256i *)col_sum, v_col);
    total = sum_u32x8_to_u64(v_col);
  } else if (bw == 16) {
    __m256i v_col = _mm256_setzero_si256();
    if (h_shift == 0) {
      for (int i = 0; i < esq_h; ++i) {
        const __m256i d =
            _mm256_loadu_si256((const __m256i *)(diff + i * stride));
        const __m256i sq = _mm256_madd_epi16(d, d);
        v_col = _mm256_add_epi32(v_col, sq);
        const __m128i sq128 = _mm_add_epi32(_mm256_castsi256_si128(sq),
                                            _mm256_extracti128_si256(sq, 1));
        const __m128i s1 = _mm_hadd_epi32(sq128, sq128);
        const __m128i s2 = _mm_hadd_epi32(s1, s1);
        row_sum[i] = (uint32_t)_mm_cvtsi128_si32(s2);
      }
    } else {
      for (int i = 0; i < esq_h; ++i) {
        const __m256i d0 =
            _mm256_loadu_si256((const __m256i *)(diff + (2 * i) * stride));
        const __m256i d1 =
            _mm256_loadu_si256((const __m256i *)(diff + (2 * i + 1) * stride));
        const __m256i sq = _mm256_add_epi32(_mm256_madd_epi16(d0, d0),
                                            _mm256_madd_epi16(d1, d1));
        v_col = _mm256_add_epi32(v_col, sq);
        const __m128i sq128 = _mm_add_epi32(_mm256_castsi256_si128(sq),
                                            _mm256_extracti128_si256(sq, 1));
        const __m128i s1 = _mm_hadd_epi32(sq128, sq128);
        const __m128i s2 = _mm_hadd_epi32(s1, s1);
        row_sum[i] = (uint32_t)_mm_cvtsi128_si32(s2);
      }
    }
    _mm256_storeu_si256((__m256i *)col_sum, v_col);
    total = sum_u32x8_to_u64(v_col);
  } else {
    assert(bw == 32);
    __m256i v_col_lo = _mm256_setzero_si256();
    __m256i v_col_hi = _mm256_setzero_si256();
    if (h_shift == 0) {
      for (int i = 0; i < esq_h; ++i) {
        const int16_t *r0 = diff + i * stride;
        const __m256i d0_lo = _mm256_loadu_si256((const __m256i *)r0);
        const __m256i d0_hi = _mm256_loadu_si256((const __m256i *)(r0 + 16));
        const __m256i sq_lo = _mm256_madd_epi16(d0_lo, d0_lo);
        const __m256i sq_hi = _mm256_madd_epi16(d0_hi, d0_hi);
        v_col_lo = _mm256_add_epi32(v_col_lo, sq_lo);
        v_col_hi = _mm256_add_epi32(v_col_hi, sq_hi);
        const __m256i sq_sum = _mm256_add_epi32(sq_lo, sq_hi);
        const __m128i sq128 =
            _mm_add_epi32(_mm256_castsi256_si128(sq_sum),
                          _mm256_extracti128_si256(sq_sum, 1));
        const __m128i s1 = _mm_hadd_epi32(sq128, sq128);
        const __m128i s2 = _mm_hadd_epi32(s1, s1);
        row_sum[i] = (uint32_t)_mm_cvtsi128_si32(s2);
      }
    } else {
      for (int i = 0; i < esq_h; ++i) {
        const int16_t *r0 = diff + (2 * i) * stride;
        const int16_t *r1 = diff + (2 * i + 1) * stride;
        const __m256i d0_lo = _mm256_loadu_si256((const __m256i *)r0);
        const __m256i d0_hi = _mm256_loadu_si256((const __m256i *)(r0 + 16));
        const __m256i d1_lo = _mm256_loadu_si256((const __m256i *)r1);
        const __m256i d1_hi = _mm256_loadu_si256((const __m256i *)(r1 + 16));
        const __m256i sq_lo = _mm256_add_epi32(_mm256_madd_epi16(d0_lo, d0_lo),
                                               _mm256_madd_epi16(d1_lo, d1_lo));
        const __m256i sq_hi = _mm256_add_epi32(_mm256_madd_epi16(d0_hi, d0_hi),
                                               _mm256_madd_epi16(d1_hi, d1_hi));
        v_col_lo = _mm256_add_epi32(v_col_lo, sq_lo);
        v_col_hi = _mm256_add_epi32(v_col_hi, sq_hi);
        const __m256i sq_sum = _mm256_add_epi32(sq_lo, sq_hi);
        const __m128i sq128 =
            _mm_add_epi32(_mm256_castsi256_si128(sq_sum),
                          _mm256_extracti128_si256(sq_sum, 1));
        const __m128i s1 = _mm_hadd_epi32(sq128, sq128);
        const __m128i s2 = _mm_hadd_epi32(s1, s1);
        row_sum[i] = (uint32_t)_mm_cvtsi128_si32(s2);
      }
    }
    _mm256_storeu_si256((__m256i *)col_sum, v_col_lo);
    _mm256_storeu_si256((__m256i *)(col_sum + 8), v_col_hi);
    total = sum_u32x8_to_u64(v_col_lo) + sum_u32x8_to_u64(v_col_hi);
  }

  // Output hordist and verdist arrays are normalized 1D projections of esq
  if (total == 0) {
    const float hor_val = 1.0f / esq_w;
    for (int j = 0; j < esq_w - 1; ++j) hordist[j] = hor_val;
    const float ver_val = 1.0f / esq_h;
    for (int i = 0; i < esq_h - 1; ++i) verdist[i] = ver_val;
    return;
  }

  const float e_recip = 1.0f / (float)total;
  for (int j = 0; j < esq_w - 1; ++j) hordist[j] = (float)col_sum[j] * e_recip;
  for (int i = 0; i < esq_h - 1; ++i) verdist[i] = (float)row_sum[i] * e_recip;
}
