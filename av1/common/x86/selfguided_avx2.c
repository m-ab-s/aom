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
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "av1/common/restoration.h"
#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/x86/synonyms.h"
#include "aom_dsp/x86/synonyms_avx2.h"
#include "aom_ports/mem.h"

// Load 8 bytes from the possibly-misaligned pointer p, extend each byte to
// 32-bit precision and return them in an AVX2 register.
static __m256i yy256_load_extend_8_32(const void *p) {
  return _mm256_cvtepu8_epi32(xx_loadl_64(p));
}

// Load 8 halfwords from the possibly-misaligned pointer p, extend each
// halfword to 32-bit precision and return them in an AVX2 register.
static __m256i yy256_load_extend_16_32(const void *p) {
  return _mm256_cvtepu16_epi32(xx_loadu_128(p));
}

// Compute the scan of an AVX2 register holding 8 32-bit integers. If the
// register holds x0..x7 then the scan will hold x0, x0+x1, x0+x1+x2, ...,
// x0+x1+...+x7
//
// Let [...] represent a 128-bit block, and let a, ..., h be 32-bit integers
// (assumed small enough to be able to add them without overflow).
//
// Use -> as shorthand for summing, i.e. h->a = h + g + f + e + d + c + b + a.
//
// x   = [h g f e][d c b a]
// x01 = [g f e 0][c b a 0]
// x02 = [g+h f+g e+f e][c+d b+c a+b a]
// x03 = [e+f e 0 0][a+b a 0 0]
// x04 = [e->h e->g e->f e][a->d a->c a->b a]
// s01 = [e->h e->h e->h e->h][a->d a->d a->d a->d]
// s02 = [a->d a->d a->d a->d][0 0 0 0]
// ret = [a->h a->g a->f a->e][a->d a->c a->b a]
static __m256i scan_32(__m256i x) {
  const __m256i x01 = _mm256_slli_si256(x, 4);
  const __m256i x02 = _mm256_add_epi32(x, x01);
  const __m256i x03 = _mm256_slli_si256(x02, 8);
  const __m256i x04 = _mm256_add_epi32(x02, x03);
  const __m256i s01 = _mm256_shuffle_epi32(x04, 0xff);
  const __m256i s02 = _mm256_permute2x128_si256(s01, s01, 0x08);
  return _mm256_add_epi32(x04, s02);
}

// Compute two integral images from src. B sums elements; A sums their
// squares. The images are offset by one pixel, so will have width and height
// equal to width + 1, height + 1 and the first row and column will be zero.
//
// A+1 and B+1 should be aligned to 32 bytes. buf_stride should be a multiple
// of 8.
static void integral_images(const uint8_t *src, int src_stride, int width,
                            int height, int32_t *A, int32_t *B,
                            int buf_stride) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i idx7 = _mm256_set1_epi32(7);
  // Write out the zero top row.
  memset(A, 0, (size_t)(width + 8) * sizeof(*A));
  memset(B, 0, (size_t)(width + 8) * sizeof(*B));
  for (int i = 0; i < height; ++i) {
    // Zero the left column.
    A[(i + 1) * buf_stride] = B[(i + 1) * buf_stride] = 0;

    // ldiff is the difference H - D where H is the output sample immediately
    // to the left and D is the output sample above it. These are scalars,
    // replicated across the eight lanes.
    __m256i ldiff1 = zero, ldiff2 = zero;
    for (int j = 0; j < width; j += 8) {
      const int ABj = 1 + j;

      const __m256i above1 = yy_load_256(B + ABj + i * buf_stride);
      const __m256i above2 = yy_load_256(A + ABj + i * buf_stride);

      const __m256i x1 = yy256_load_extend_8_32(src + j + i * src_stride);
      const __m256i x2 = _mm256_madd_epi16(x1, x1);

      const __m256i sc1 = scan_32(x1);
      const __m256i sc2 = scan_32(x2);

      const __m256i diff1 = _mm256_add_epi32(sc1, ldiff1);
      const __m256i diff2 = _mm256_add_epi32(sc2, ldiff2);
      const __m256i row1 = _mm256_add_epi32(diff1, above1);
      const __m256i row2 = _mm256_add_epi32(diff2, above2);

      yy_store_256(B + ABj + (i + 1) * buf_stride, row1);
      yy_store_256(A + ABj + (i + 1) * buf_stride, row2);

      // Calculate the new H - D (= sc + ldiff).
      ldiff1 = _mm256_permutevar8x32_epi32(diff1, idx7);
      ldiff2 = _mm256_permutevar8x32_epi32(diff2, idx7);
    }
  }
}

// Compute two integral images from src. B sums elements; A sums their squares
//
// A and B should be aligned to 32 bytes. buf_stride should be a multiple of 8.
static void integral_images_highbd(const uint16_t *src, int src_stride,
                                   int width, int height, int32_t *A,
                                   int32_t *B, int buf_stride) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i idx7 = _mm256_set1_epi32(7);
  // Write out the zero top row.
  memset(A, 0, (size_t)(width + 8) * sizeof(*A));
  memset(B, 0, (size_t)(width + 8) * sizeof(*B));

  for (int i = 0; i < height; ++i) {
    // Zero the left column.
    A[(i + 1) * buf_stride] = B[(i + 1) * buf_stride] = 0;

    // ldiff is the difference H - D where H is the output sample immediately
    // to the left and D is the output sample above it. These are scalars,
    // replicated across the eight lanes.
    __m256i ldiff1 = zero, ldiff2 = zero;
    for (int j = 0; j < width; j += 8) {
      const int ABj = 1 + j;

      const __m256i above1 = yy_load_256(B + ABj + i * buf_stride);
      const __m256i above2 = yy_load_256(A + ABj + i * buf_stride);

      const __m256i x1 = yy256_load_extend_16_32(src + j + i * src_stride);
      const __m256i x2 = _mm256_madd_epi16(x1, x1);

      const __m256i sc1 = scan_32(x1);
      const __m256i sc2 = scan_32(x2);

      const __m256i diff1 = _mm256_add_epi32(sc1, ldiff1);
      const __m256i diff2 = _mm256_add_epi32(sc2, ldiff2);
      const __m256i row1 = _mm256_add_epi32(diff1, above1);
      const __m256i row2 = _mm256_add_epi32(diff2, above2);

      yy_store_256(B + ABj + (i + 1) * buf_stride, row1);
      yy_store_256(A + ABj + (i + 1) * buf_stride, row2);

      // Calculate the new H - D (= sc + ldiff).
      ldiff1 = _mm256_permutevar8x32_epi32(diff1, idx7);
      ldiff2 = _mm256_permutevar8x32_epi32(diff2, idx7);
    }
  }
}

// Compute 8 values of boxsum from the given integral image. ii should point
// at the middle of the box (for the first value). r is the box radius.
static inline __m256i boxsum_from_ii(const int32_t *ii, int stride, int r) {
  const __m256i tl = yy_loadu_256(ii - (r + 1) - (r + 1) * stride);
  const __m256i tr = yy_loadu_256(ii + (r + 0) - (r + 1) * stride);
  const __m256i bl = yy_loadu_256(ii - (r + 1) + r * stride);
  const __m256i br = yy_loadu_256(ii + (r + 0) + r * stride);
  const __m256i u = _mm256_sub_epi32(tr, tl);
  const __m256i v = _mm256_sub_epi32(br, bl);
  return _mm256_sub_epi32(v, u);
}

static __m256i round_for_shift(unsigned shift) {
  return _mm256_set1_epi32((1 << shift) >> 1);
}

static __m256i compute_p(__m256i sum1, __m256i sum2, int bit_depth, int n) {
  __m256i an, bb;
  if (bit_depth > 8) {
    const __m256i rounding_a = round_for_shift(2 * (bit_depth - 8));
    const __m256i rounding_b = round_for_shift(bit_depth - 8);
    const __m128i shift_a = _mm_cvtsi32_si128(2 * (bit_depth - 8));
    const __m128i shift_b = _mm_cvtsi32_si128(bit_depth - 8);
    const __m256i a =
        _mm256_srl_epi32(_mm256_add_epi32(sum2, rounding_a), shift_a);
    const __m256i b =
        _mm256_srl_epi32(_mm256_add_epi32(sum1, rounding_b), shift_b);
    // b < 2^14, so we can use a 16-bit madd rather than a 32-bit
    // mullo to square it
    bb = _mm256_madd_epi16(b, b);
    an = _mm256_max_epi32(_mm256_mullo_epi32(a, _mm256_set1_epi32(n)), bb);
  } else {
    bb = _mm256_madd_epi16(sum1, sum1);
    an = _mm256_mullo_epi32(sum2, _mm256_set1_epi32(n));
  }
  return _mm256_sub_epi32(an, bb);
}

// For rem in [1, 7], loading 8 lanes at mask_32bit + 7 - rem yields rem -1s
// followed by (8 - rem) 0s; rem == 0 loads 8 zeros in-bounds (unused).
DECLARE_ALIGNED(32, static const int32_t,
                mask_32bit[16]) = { -1, -1, -1, -1, -1, -1, -1, 0,
                                    0,  0,  0,  0,  0,  0,  0,  0 };

static AOM_FORCE_INLINE void calc_ab_8px(int32_t *A, int32_t *B, __m256i sum1,
                                         __m256i sum2, int bit_depth, int n,
                                         const __m256i *consts) {
  // consts[0] = s, consts[1] = one_over_n, consts[2] = rnd_z,
  // consts[3] = rnd_res
  const __m256i p = compute_p(sum1, sum2, bit_depth, n);

  const __m256i z = _mm256_min_epi32(
      _mm256_srli_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(p, consts[0]), consts[2]),
          SGRPROJ_MTABLE_BITS),
      _mm256_set1_epi32(255));

  const __m256i a_res = _mm256_i32gather_epi32(av1_x_by_xplus1, z, 4);

  yy_storeu_256(A, a_res);

  const __m256i a_complement =
      _mm256_sub_epi32(_mm256_set1_epi32(SGRPROJ_SGR), a_res);

  // sum1 might have lanes greater than 2^15, so we can't use madd to do
  // multiplication involving sum1. However, a_complement (<= 255) and
  // consts[1] (one_over_n <= 455) both fit in int16, so multiply them first.
  const __m256i a_comp_over_n = _mm256_madd_epi16(a_complement, consts[1]);
  const __m256i b_int = _mm256_mullo_epi32(a_comp_over_n, sum1);
  const __m256i b_res =
      _mm256_srli_epi32(_mm256_add_epi32(b_int, consts[3]), SGRPROJ_RECIP_BITS);

  yy_storeu_256(B, b_res);
}

// Assumes that C, D are integral images for the original buffer which has been
// extended to have a padding of SGRPROJ_BORDER_VERT/SGRPROJ_BORDER_HORZ pixels
// on the sides. A, B, C, D point at logical position (0, 0).
//
// Marked AOM_NOINLINE to share one body across both radius call sites and
// reduce code size.
static AOM_NOINLINE void calc_ab(int32_t *A, int32_t *B, const int32_t *C,
                                 const int32_t *D, int width, int height,
                                 int buf_stride, int bit_depth,
                                 int sgr_params_idx, int radius_idx, int step) {
  const sgr_params_type *const params = &av1_sgr_params[sgr_params_idx];
  const int r = params->r[radius_idx];
  const int n = (2 * r + 1) * (2 * r + 1);
  const __m256i consts[4] = {
    _mm256_set1_epi32(params->s[radius_idx]),
    // av1_one_by_x[n - 1] is 2^12 / n (<= 455), so it fits in an int16.
    _mm256_set1_epi32(av1_one_by_x[n - 1]),
    round_for_shift(SGRPROJ_MTABLE_BITS),
    round_for_shift(SGRPROJ_RECIP_BITS),
  };
  assert(width >= 1);
  assert(step == 1 || step == 2);

  const int full_end = width - 6;
  const int rem = (width + 2) & 7;
  const __m256i tail_mask = yy_loadu_256(mask_32bit + 7 - rem);

  for (int i = -1; i < height + 1; i += step) {
    for (int j = -1; j < width + 1; j += 8) {
      const int off = i * buf_stride + j;
      __m256i sum1 = boxsum_from_ii(D + off, buf_stride, r);
      __m256i sum2 = boxsum_from_ii(C + off, buf_stride, r);
      // When width + 2 isn't a multiple of 8, sum1 and sum2 will contain
      // some uninitialised data in their upper words. We use a mask to
      // ensure that these bits are set to 0.
      if (j >= full_end) {
        sum1 = _mm256_and_si256(tail_mask, sum1);
        sum2 = _mm256_and_si256(tail_mask, sum2);
      }
      calc_ab_8px(A + off, B + off, sum1, sum2, bit_depth, n, consts);
    }
  }
}

// Calculate 8 values of the "cross sum" starting at buf. This is a 3x3 filter
// where the outer four corners have weight 3 and all other pixels have weight
// 4.
//
// Pixels are indexed as follows:
// xtl  xt   xtr
// xl    x   xr
// xbl  xb   xbr
//
// buf points to x
//
// fours = xl + xt + xr + xb + x
// threes = xtl + xtr + xbr + xbl
// cross_sum = 4 * fours + 3 * threes
//           = 4 * (fours + threes) - threes
//           = (fours + threes) << 2 - threes
static inline __m256i cross_sum(const int32_t *buf, int stride) {
  const __m256i xtl = yy_loadu_256(buf - 1 - stride);
  const __m256i xt = yy_loadu_256(buf - stride);
  const __m256i xtr = yy_loadu_256(buf + 1 - stride);
  const __m256i xl = yy_loadu_256(buf - 1);
  const __m256i x = yy_loadu_256(buf);
  const __m256i xr = yy_loadu_256(buf + 1);
  const __m256i xbl = yy_loadu_256(buf - 1 + stride);
  const __m256i xb = yy_loadu_256(buf + stride);
  const __m256i xbr = yy_loadu_256(buf + 1 + stride);

  const __m256i fours = _mm256_add_epi32(
      xl, _mm256_add_epi32(xt, _mm256_add_epi32(xr, _mm256_add_epi32(xb, x))));
  const __m256i threes =
      _mm256_add_epi32(xtl, _mm256_add_epi32(xtr, _mm256_add_epi32(xbr, xbl)));

  return _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(fours, threes), 2),
                          threes);
}

// The final filter for self-guided restoration. Computes a weighted average
// across A, B with "cross sums" (see cross_sum implementation above).
static void final_filter(int32_t *dst, int dst_stride, const int32_t *A,
                         const int32_t *B, int buf_stride, const void *dgd8,
                         int dgd_stride, int width, int height, int highbd) {
  const int nb = 5;
  const __m256i rounding =
      round_for_shift(SGRPROJ_SGR_BITS + nb - SGRPROJ_RST_BITS);
  const uint8_t *dgd_real =
      highbd ? (const uint8_t *)CONVERT_TO_SHORTPTR(dgd8) : dgd8;

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 8) {
      const __m256i a = cross_sum(A + i * buf_stride + j, buf_stride);
      const __m256i b = cross_sum(B + i * buf_stride + j, buf_stride);

      const __m128i raw =
          xx_loadu_128(dgd_real + ((i * dgd_stride + j) << highbd));
      const __m256i src =
          highbd ? _mm256_cvtepu16_epi32(raw) : _mm256_cvtepu8_epi32(raw);

      __m256i v = _mm256_add_epi32(_mm256_madd_epi16(a, src), b);
      __m256i w = _mm256_srai_epi32(_mm256_add_epi32(v, rounding),
                                    SGRPROJ_SGR_BITS + nb - SGRPROJ_RST_BITS);

      yy_storeu_256(dst + i * dst_stride + j, w);
    }
  }
}

// Calculate 8 values of the "cross sum" starting at buf.
//
// Pixels are indexed like this:
// xl    x   xr
//
// Pixels are weighted like this:
//  5    6    5
//
// buf points to x
//
// fives = xl + xr
// sixes = x
// cross_sum = 5 * fives + 6 * sixes
//           = 4 * (fives + sixes) + (fives + sixes) + sixes
//           = (fives + sixes) << 2 + (fives + sixes) + sixes
static inline __m256i cross_sum_fast_odd_row(const int32_t *buf) {
  const __m256i xl = yy_loadu_256(buf - 1);
  const __m256i x = yy_loadu_256(buf);
  const __m256i xr = yy_loadu_256(buf + 1);

  const __m256i fives = _mm256_add_epi32(xl, xr);
  const __m256i sixes = x;

  const __m256i fives_plus_sixes = _mm256_add_epi32(fives, sixes);

  return _mm256_add_epi32(
      _mm256_add_epi32(_mm256_slli_epi32(fives_plus_sixes, 2),
                       fives_plus_sixes),
      sixes);
}

static AOM_FORCE_INLINE void final_filter_fast_store(int32_t *dst,
                                                     const void *dgd, __m256i a,
                                                     __m256i b,
                                                     __m256i rounding,
                                                     int shift, bool highbd) {
  const __m256i src =
      highbd ? yy256_load_extend_16_32(dgd) : yy256_load_extend_8_32(dgd);
  const __m256i v = _mm256_add_epi32(_mm256_madd_epi16(a, src), b);
  const __m256i w = _mm256_srai_epi32(_mm256_add_epi32(v, rounding), shift);
  yy_storeu_256(dst, w);
}

static AOM_FORCE_INLINE void final_filter_fast_tile(
    int32_t *dst, int dst_stride, const int32_t *A, const int32_t *B,
    int buf_stride, const uint8_t *dgd_real, int dgd_stride, int width,
    int height, bool highbd) {
  const int nb0 = 5;
  const int nb1 = 4;
  const int shift0 = SGRPROJ_SGR_BITS + nb0 - SGRPROJ_RST_BITS;
  const int shift1 = SGRPROJ_SGR_BITS + nb1 - SGRPROJ_RST_BITS;
  const __m256i rounding0 = round_for_shift(shift0);
  const __m256i rounding1 = round_for_shift(shift1);
  const int dgd_scale = highbd ? 2 : 1;
  const ptrdiff_t dgd_row_bytes = (ptrdiff_t)dgd_stride * dgd_scale;

  // Cache one row of odd-row [5, 6, 5] sums across a tile of up to 64 pixels
  // (8 vectors, 512 bytes) so even row i sums rows (i - 1) and (i + 1)
  // (weights [5 6 5 / 0 0 0 / 5 6 5], total weight 32, nb0 = 5) and odd row
  // (i + 1) reuses its own [5, 6, 5] sum (weight 16, nb1 = 4) with sequential
  // row-major memory access.
  __m256i a_prev[RESTORATION_PROC_UNIT_SIZE / 8];
  __m256i b_prev[RESTORATION_PROC_UNIT_SIZE / 8];
  assert(width >= 1 && width <= RESTORATION_PROC_UNIT_SIZE);
  const int num_vecs = (width + 7) >> 3;

  for (int idx = 0; idx < num_vecs; ++idx) {
    const int j = idx * 8;
    a_prev[idx] = cross_sum_fast_odd_row(A - buf_stride + j);
    b_prev[idx] = cross_sum_fast_odd_row(B - buf_stride + j);
  }

  for (int i = 0; i < height; i += 2) {
    const int32_t *const a_row = A + (ptrdiff_t)(i + 1) * buf_stride;
    const int32_t *const b_row = B + (ptrdiff_t)(i + 1) * buf_stride;
    int32_t *const dst_even = dst + (ptrdiff_t)i * dst_stride;
    const uint8_t *const dgd_even = dgd_real + i * dgd_row_bytes;
    for (int idx = 0; idx < num_vecs; ++idx) {
      const int j = idx * 8;
      const __m256i a_curr = cross_sum_fast_odd_row(a_row + j);
      const __m256i b_curr = cross_sum_fast_odd_row(b_row + j);
      const __m256i a_even = _mm256_add_epi32(a_prev[idx], a_curr);
      const __m256i b_even = _mm256_add_epi32(b_prev[idx], b_curr);
      a_prev[idx] = a_curr;
      b_prev[idx] = b_curr;
      final_filter_fast_store(dst_even + j, dgd_even + (ptrdiff_t)j * dgd_scale,
                              a_even, b_even, rounding0, shift0, highbd);
    }

    if (i + 1 < height) {
      int32_t *const dst_odd = dst + (ptrdiff_t)(i + 1) * dst_stride;
      const uint8_t *const dgd_odd = dgd_real + (i + 1) * dgd_row_bytes;
      for (int idx = 0; idx < num_vecs; ++idx) {
        const int j = idx * 8;
        final_filter_fast_store(dst_odd + j, dgd_odd + (ptrdiff_t)j * dgd_scale,
                                a_prev[idx], b_prev[idx], rounding1, shift1,
                                highbd);
      }
    }
  }
}

// The final filter for the self-guided restoration. Computes a weighted average
// across A, B using cross_sum_fast_odd_row above.
static void final_filter_fast(int32_t *dst, int dst_stride, const int32_t *A,
                              const int32_t *B, int buf_stride,
                              const void *dgd8, int dgd_stride, int width,
                              int height, int highbd) {
  assert(width >= 1 && height >= 1);
  assert(dst_stride >= width);
  // Process in right-to-left 64-pixel tiles (a single tile for standard
  // <= 64-wide processing units) so any 8-lane tail store when
  // dst_stride == width spills into row i + 1, columns 0..6, which tile
  // j0 == 0 (written last) overwrites.
#if CONFIG_AV1_HIGHBITDEPTH
  if (highbd) {
    const uint8_t *const dgd_real = (const uint8_t *)CONVERT_TO_SHORTPTR(dgd8);
    for (int j0 = (width - 1) & ~(RESTORATION_PROC_UNIT_SIZE - 1); j0 >= 0;
         j0 -= RESTORATION_PROC_UNIT_SIZE) {
      const int tile_w = AOMMIN(RESTORATION_PROC_UNIT_SIZE, width - j0);
      final_filter_fast_tile(dst + j0, dst_stride, A + j0, B + j0, buf_stride,
                             dgd_real + (ptrdiff_t)j0 * 2, dgd_stride, tile_w,
                             height, /*highbd=*/true);
    }
    return;
  }
#else
  assert(!highbd);
  (void)highbd;
#endif  // CONFIG_AV1_HIGHBITDEPTH
  const uint8_t *const dgd_real = (const uint8_t *)dgd8;
  for (int j0 = (width - 1) & ~(RESTORATION_PROC_UNIT_SIZE - 1); j0 >= 0;
       j0 -= RESTORATION_PROC_UNIT_SIZE) {
    const int tile_w = AOMMIN(RESTORATION_PROC_UNIT_SIZE, width - j0);
    final_filter_fast_tile(dst + j0, dst_stride, A + j0, B + j0, buf_stride,
                           dgd_real + j0, dgd_stride, tile_w, height,
                           /*highbd=*/false);
  }
}

int av1_selfguided_restoration_avx2(const uint8_t *dgd8, int width, int height,
                                    int dgd_stride, int32_t *flt0,
                                    int32_t *flt1, int flt_stride,
                                    int sgr_params_idx, int bit_depth,
                                    int highbd, int32_t *sgr_buf) {
  static_assert(4 * ALIGN_POWER_OF_TWO(RESTORATION_PROC_UNIT_PELS, 3) <=
                    SGRPROJ_SGR_BUF_ELTS,
                "SGR scratch buffer is too small.");
  // The ALIGN_POWER_OF_TWO macro here ensures that column 1 of Atl, Btl,
  // Ctl and Dtl is 32-byte aligned.
  const int buf_elts = ALIGN_POWER_OF_TWO(RESTORATION_PROC_UNIT_PELS, 3);
  int32_t *buf = sgr_buf;
  assert(buf != NULL);
  assert(((uintptr_t)buf & (SGRPROJ_SGR_BUF_ALIGN - 1)) == 0);

  const int width_ext = width + 2 * SGRPROJ_BORDER_HORZ;
  const int height_ext = height + 2 * SGRPROJ_BORDER_VERT;

  // Adjusting the stride of A and B here appears to avoid bad cache effects,
  // leading to a significant speed improvement.
  // We also align the stride to a multiple of 32 bytes for efficiency.
  int buf_stride = ALIGN_POWER_OF_TWO(width_ext + 16, 3);

  // The "tl" pointers point at the top-left of the initialised data for the
  // array.
  int32_t *Atl = buf + 0 * buf_elts + 7;
  int32_t *Btl = buf + 1 * buf_elts + 7;
  int32_t *Ctl = buf + 2 * buf_elts + 7;
  int32_t *Dtl = buf + 3 * buf_elts + 7;

  // The "0" pointers are (- SGRPROJ_BORDER_VERT, -SGRPROJ_BORDER_HORZ). Note
  // there's a zero row and column in A, B (integral images), so we move down
  // and right one for them.
  const int buf_diag_border =
      SGRPROJ_BORDER_HORZ + buf_stride * SGRPROJ_BORDER_VERT;

  int32_t *A0 = Atl + 1 + buf_stride;
  int32_t *B0 = Btl + 1 + buf_stride;
  int32_t *C0 = Ctl + 1 + buf_stride;
  int32_t *D0 = Dtl + 1 + buf_stride;

  // Finally, A, B, C, D point at position (0, 0).
  int32_t *A = A0 + buf_diag_border;
  int32_t *B = B0 + buf_diag_border;
  int32_t *C = C0 + buf_diag_border;
  int32_t *D = D0 + buf_diag_border;

  const int dgd_diag_border =
      SGRPROJ_BORDER_HORZ + dgd_stride * SGRPROJ_BORDER_VERT;
  const uint8_t *dgd0 = dgd8 - dgd_diag_border;

  // Generate integral images from the input. C will contain sums of squares; D
  // will contain just sums
  if (highbd)
    integral_images_highbd(CONVERT_TO_SHORTPTR(dgd0), dgd_stride, width_ext,
                           height_ext, Ctl, Dtl, buf_stride);
  else
    integral_images(dgd0, dgd_stride, width_ext, height_ext, Ctl, Dtl,
                    buf_stride);

  const sgr_params_type *const params = &av1_sgr_params[sgr_params_idx];
  // Write to flt0 and flt1
  // If params->r == 0 we skip the corresponding filter. We only allow one of
  // the radii to be 0, as having both equal to 0 would be equivalent to
  // skipping SGR entirely.
  assert(!(params->r[0] == 0 && params->r[1] == 0));
  assert(params->r[0] < AOMMIN(SGRPROJ_BORDER_VERT, SGRPROJ_BORDER_HORZ));
  assert(params->r[1] < AOMMIN(SGRPROJ_BORDER_VERT, SGRPROJ_BORDER_HORZ));

  if (params->r[0] > 0) {
    calc_ab(A, B, C, D, width, height, buf_stride, bit_depth, sgr_params_idx, 0,
            2);
    final_filter_fast(flt0, flt_stride, A, B, buf_stride, dgd8, dgd_stride,
                      width, height, highbd);
  }

  if (params->r[1] > 0) {
    calc_ab(A, B, C, D, width, height, buf_stride, bit_depth, sgr_params_idx, 1,
            1);
    final_filter(flt1, flt_stride, A, B, buf_stride, dgd8, dgd_stride, width,
                 height, highbd);
  }
  return 0;
}

static AOM_FORCE_INLINE void apply_sgr_store_lowbd(uint8_t *dst, __m256i v_0,
                                                   __m256i v_1,
                                                   __m256i rounding) {
  const __m256i w_0 = _mm256_srai_epi32(_mm256_add_epi32(v_0, rounding),
                                        SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);
  const __m256i w_1 = _mm256_srai_epi32(_mm256_add_epi32(v_1, rounding),
                                        SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);
  // Pack into 8 bits and clamp to [0, 256). _mm256_packs_epi32 produces
  // [p0..3, p8..11 | p4..7, p12..15]; packing the 128-bit halves and shuffling
  // 32-bit chunks with 0xd8 restores [p0..15] with only one cross-lane op.
  const __m256i tmp = _mm256_packs_epi32(w_0, w_1);
  const __m128i lo = _mm256_castsi256_si128(tmp);
  const __m128i hi = _mm256_extracti128_si256(tmp, 1);
  const __m128i res = _mm_shuffle_epi32(_mm_packus_epi16(lo, hi), 0xd8);
  xx_storeu_128(dst, res);
}

// Broadcast a runtime int16_t in the low 16 bits of each 32-bit lane (with 0 in
// the high 16 bits) for 32-bit-lane _mm256_madd_epi16 without yy_set2_epi16()'s
// 16-operand _mm256_setr_epi16().
static __m256i pack_lo16_epi32(int16_t lo) {
  const int16_t pair[2] = { lo, 0 };
  int32_t packed;
  memcpy(&packed, pair, sizeof(packed));
  return _mm256_set1_epi32(packed);
}

static AOM_FORCE_INLINE void apply_sgr_lowbd_dual(
    const uint8_t *dat8, int width, int height, int stride, const int32_t *flt0,
    const int32_t *flt1, uint8_t *dst8, int dst_stride, int xq0, int xq1) {
  // For 8-bit inputs, dat8 is in [0, 255] and flt0/flt1 are in [0, 4084]
  // (upper 16 bits of each int32_t lane are 0), while xq0 is in [-96, 31],
  // xq1 is in [2, 256], and u_coeff = 128 - xq0 - xq1 is in [-32, 95].
  // Folding << SGRPROJ_RST_BITS into u_coeff stays in [-512, 1520] (int16_t),
  // so 32-bit-lane _mm256_madd_epi16 computes each product without packing.
  const int u_coeff = (1 << SGRPROJ_PRJ_BITS) - xq0 - xq1;
  const int u_coeff_scaled = u_coeff * (1 << SGRPROJ_RST_BITS);
  assert(xq0 >= SGRPROJ_PRJ_MIN0 && xq0 <= SGRPROJ_PRJ_MAX0);
  assert(u_coeff >= SGRPROJ_PRJ_MIN1 && u_coeff <= SGRPROJ_PRJ_MAX1);
  assert(xq1 >= INT16_MIN && xq1 <= INT16_MAX);
  assert(u_coeff_scaled >= INT16_MIN && u_coeff_scaled <= INT16_MAX);
  const __m256i u_coeff_vec = pack_lo16_epi32((int16_t)u_coeff_scaled);
  const __m256i xq0_vec = pack_lo16_epi32((int16_t)xq0);
  const __m256i xq1_vec = pack_lo16_epi32((int16_t)xq1);
  const __m256i rounding = round_for_shift(SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 16) {
      const ptrdiff_t k = (ptrdiff_t)i * width + j;
      const ptrdiff_t m = (ptrdiff_t)i * dst_stride + j;
      const uint8_t *const dat8ij = dat8 + (ptrdiff_t)i * stride + j;
      const __m256i u_0 = yy256_load_extend_8_32(dat8ij);
      const __m256i u_1 = yy256_load_extend_8_32(dat8ij + 8);

      const __m256i f0_0 = _mm256_madd_epi16(yy_loadu_256(&flt0[k]), xq0_vec);
      const __m256i f0_1 =
          _mm256_madd_epi16(yy_loadu_256(&flt0[k + 8]), xq0_vec);
      const __m256i f1_0 = _mm256_madd_epi16(yy_loadu_256(&flt1[k]), xq1_vec);
      const __m256i f1_1 =
          _mm256_madd_epi16(yy_loadu_256(&flt1[k + 8]), xq1_vec);

      const __m256i v_0 = _mm256_add_epi32(_mm256_madd_epi16(u_0, u_coeff_vec),
                                           _mm256_add_epi32(f0_0, f1_0));
      const __m256i v_1 = _mm256_add_epi32(_mm256_madd_epi16(u_1, u_coeff_vec),
                                           _mm256_add_epi32(f0_1, f1_1));
      apply_sgr_store_lowbd(dst8 + m, v_0, v_1, rounding);
    }
  }
}

static AOM_FORCE_INLINE void apply_sgr_lowbd_single(
    const uint8_t *dat8, int width, int height, int stride, const int32_t *flt,
    uint8_t *dst8, int dst_stride, int xq_val) {
  // For single-filter 8-bit inputs, xq_val is in [-96, 160],
  // u_coeff = 128 - xq_val is in [-32, 224], u_coeff_scaled is in [-512, 3584],
  // and flt is in [0, 4084] (upper 16 bits of each int32_t lane are 0).
  const int u_coeff = (1 << SGRPROJ_PRJ_BITS) - xq_val;
  const int u_coeff_scaled = u_coeff * (1 << SGRPROJ_RST_BITS);
  assert(xq_val >= SGRPROJ_PRJ_MIN0 &&
         xq_val <= (1 << SGRPROJ_PRJ_BITS) - SGRPROJ_PRJ_MIN1);
  assert(u_coeff >= SGRPROJ_PRJ_MIN1 &&
         u_coeff <= (1 << SGRPROJ_PRJ_BITS) - SGRPROJ_PRJ_MIN0);
  assert(xq_val >= INT16_MIN && xq_val <= INT16_MAX);
  assert(u_coeff_scaled >= INT16_MIN && u_coeff_scaled <= INT16_MAX);
  const __m256i u_coeff_vec = pack_lo16_epi32((int16_t)u_coeff_scaled);
  const __m256i xq_vec = pack_lo16_epi32((int16_t)xq_val);
  const __m256i rounding = round_for_shift(SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 16) {
      const ptrdiff_t k = (ptrdiff_t)i * width + j;
      const ptrdiff_t m = (ptrdiff_t)i * dst_stride + j;
      const uint8_t *const dat8ij = dat8 + (ptrdiff_t)i * stride + j;
      const __m256i u_0 = yy256_load_extend_8_32(dat8ij);
      const __m256i u_1 = yy256_load_extend_8_32(dat8ij + 8);
      const __m256i v_0 =
          _mm256_add_epi32(_mm256_madd_epi16(u_0, u_coeff_vec),
                           _mm256_madd_epi16(yy_loadu_256(&flt[k]), xq_vec));
      const __m256i v_1 = _mm256_add_epi32(
          _mm256_madd_epi16(u_1, u_coeff_vec),
          _mm256_madd_epi16(yy_loadu_256(&flt[k + 8]), xq_vec));
      apply_sgr_store_lowbd(dst8 + m, v_0, v_1, rounding);
    }
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
static AOM_FORCE_INLINE void apply_sgr_store_highbd(uint16_t *dst, __m256i v_0,
                                                    __m256i v_1,
                                                    const __m256i *consts) {
  // consts[0] = rounding, consts[1] = max
  const __m256i w_0 = _mm256_srai_epi32(_mm256_add_epi32(v_0, consts[0]),
                                        SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);
  const __m256i w_1 = _mm256_srai_epi32(_mm256_add_epi32(v_1, consts[0]),
                                        SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);
  // Pack into 16 bits and clamp to [0, 2^bit_depth).
  const __m256i tmp = _mm256_packus_epi32(w_0, w_1);
  const __m256i tmp2 = _mm256_permute4x64_epi64(tmp, 0xd8);
  const __m256i res = _mm256_min_epi16(tmp2, consts[1]);
  yy_storeu_256(dst, res);
}

static void apply_sgr_highbd_dual(const uint8_t *dat8, int width, int height,
                                  int stride, const int32_t *flt0,
                                  const int32_t *flt1, uint8_t *dst8,
                                  int dst_stride, int bit_depth, int xq0,
                                  int xq1) {
  const __m256i xq0_vec = _mm256_set1_epi32(xq0);
  const __m256i xq1_vec = _mm256_set1_epi32(xq1);
  const __m256i consts[2] = {
    round_for_shift(SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS),
    _mm256_set1_epi16((int16_t)((1 << bit_depth) - 1)),
  };
  const uint16_t *dat16 = CONVERT_TO_SHORTPTR(dat8);
  uint16_t *dst16 = CONVERT_TO_SHORTPTR(dst8);

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 16) {
      const ptrdiff_t k = (ptrdiff_t)i * width + j;
      const ptrdiff_t m = (ptrdiff_t)i * dst_stride + j;
      const uint16_t *dat16ij = dat16 + (ptrdiff_t)i * stride + j;
      const __m256i u_0 =
          _mm256_slli_epi32(yy256_load_extend_16_32(dat16ij), SGRPROJ_RST_BITS);
      const __m256i u_1 = _mm256_slli_epi32(
          yy256_load_extend_16_32(dat16ij + 8), SGRPROJ_RST_BITS);

      const __m256i f0_0 = _mm256_sub_epi32(yy_loadu_256(&flt0[k]), u_0);
      const __m256i f0_1 = _mm256_sub_epi32(yy_loadu_256(&flt0[k + 8]), u_1);
      const __m256i f1_0 = _mm256_sub_epi32(yy_loadu_256(&flt1[k]), u_0);
      const __m256i f1_1 = _mm256_sub_epi32(yy_loadu_256(&flt1[k + 8]), u_1);

      __m256i v_0 = _mm256_slli_epi32(u_0, SGRPROJ_PRJ_BITS);
      __m256i v_1 = _mm256_slli_epi32(u_1, SGRPROJ_PRJ_BITS);
      v_0 = _mm256_add_epi32(v_0, _mm256_mullo_epi32(xq0_vec, f0_0));
      v_1 = _mm256_add_epi32(v_1, _mm256_mullo_epi32(xq0_vec, f0_1));
      v_0 = _mm256_add_epi32(v_0, _mm256_mullo_epi32(xq1_vec, f1_0));
      v_1 = _mm256_add_epi32(v_1, _mm256_mullo_epi32(xq1_vec, f1_1));

      apply_sgr_store_highbd(dst16 + m, v_0, v_1, consts);
    }
  }
}

static void apply_sgr_highbd_single(const uint8_t *dat8, int width, int height,
                                    int stride, const int32_t *flt,
                                    uint8_t *dst8, int dst_stride,
                                    int bit_depth, int xq_val) {
  const __m256i xq_vec = _mm256_set1_epi32(xq_val);
  const __m256i consts[2] = {
    round_for_shift(SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS),
    _mm256_set1_epi16((int16_t)((1 << bit_depth) - 1)),
  };
  const uint16_t *dat16 = CONVERT_TO_SHORTPTR(dat8);
  uint16_t *dst16 = CONVERT_TO_SHORTPTR(dst8);

  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; j += 16) {
      const ptrdiff_t k = (ptrdiff_t)i * width + j;
      const ptrdiff_t m = (ptrdiff_t)i * dst_stride + j;
      const uint16_t *dat16ij = dat16 + (ptrdiff_t)i * stride + j;
      const __m256i u_0 =
          _mm256_slli_epi32(yy256_load_extend_16_32(dat16ij), SGRPROJ_RST_BITS);
      const __m256i u_1 = _mm256_slli_epi32(
          yy256_load_extend_16_32(dat16ij + 8), SGRPROJ_RST_BITS);

      const __m256i f_0 = _mm256_sub_epi32(yy_loadu_256(&flt[k]), u_0);
      const __m256i f_1 = _mm256_sub_epi32(yy_loadu_256(&flt[k + 8]), u_1);
      const __m256i v_0 =
          _mm256_add_epi32(_mm256_slli_epi32(u_0, SGRPROJ_PRJ_BITS),
                           _mm256_mullo_epi32(xq_vec, f_0));
      const __m256i v_1 =
          _mm256_add_epi32(_mm256_slli_epi32(u_1, SGRPROJ_PRJ_BITS),
                           _mm256_mullo_epi32(xq_vec, f_1));

      apply_sgr_store_highbd(dst16 + m, v_0, v_1, consts);
    }
  }
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

int av1_apply_selfguided_restoration_avx2(const uint8_t *dat8, int width,
                                          int height, int stride, int eps,
                                          const int *xqd, uint8_t *dst8,
                                          int dst_stride, int32_t *tmpbuf,
                                          int bit_depth, int highbd) {
  assert(tmpbuf != NULL);
  int32_t *flt0 = tmpbuf;
  int32_t *flt1 = flt0 + RESTORATION_UNITPELS_MAX;
  int32_t *sgr_buf = tmpbuf + SGRPROJ_SGR_BUF_OFFSET;
  assert(width * height <= RESTORATION_UNITPELS_MAX);
  const int ret =
      av1_selfguided_restoration_avx2(dat8, width, height, stride, flt0, flt1,
                                      width, eps, bit_depth, highbd, sgr_buf);
  if (ret != 0) return ret;
  const sgr_params_type *const params = &av1_sgr_params[eps];
  int xq[2];
  av1_decode_xq(xqd, xq, params);
  const bool has_r0 = params->r[0] > 0;
  const bool has_r1 = params->r[1] > 0;
  assert(has_r0 || has_r1);

#if CONFIG_AV1_HIGHBITDEPTH
  if (highbd) {
    if (has_r0 && has_r1) {
      apply_sgr_highbd_dual(dat8, width, height, stride, flt0, flt1, dst8,
                            dst_stride, bit_depth, xq[0], xq[1]);
    } else {
      const int32_t *const flt = has_r0 ? flt0 : flt1;
      const int xq_val = has_r0 ? xq[0] : xq[1];
      apply_sgr_highbd_single(dat8, width, height, stride, flt, dst8,
                              dst_stride, bit_depth, xq_val);
    }
    return 0;
  }
#else
  assert(!highbd);
  (void)highbd;
#endif  // CONFIG_AV1_HIGHBITDEPTH

  assert(bit_depth == 8);
  if (has_r0 && has_r1) {
    apply_sgr_lowbd_dual(dat8, width, height, stride, flt0, flt1, dst8,
                         dst_stride, xq[0], xq[1]);
  } else {
    const int32_t *const flt = has_r0 ? flt0 : flt1;
    const int xq_val = has_r0 ? xq[0] : xq[1];
    apply_sgr_lowbd_single(dat8, width, height, stride, flt, dst8, dst_stride,
                           xq_val);
  }
  return 0;
}
