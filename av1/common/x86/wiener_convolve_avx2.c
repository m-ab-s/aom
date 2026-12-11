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

#include <immintrin.h>
#include <assert.h>

#include "config/av1_rtcd.h"

#include "av1/common/convolve.h"
#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/aom_filter.h"
#include "aom_dsp/x86/convolve_avx2.h"
#include "aom_dsp/x86/synonyms.h"
#include "aom_dsp/x86/synonyms_avx2.h"

// 128-bit xmmwords are written as [ ... ] with the MSB on the left.
// 256-bit ymmwords are written as two xmmwords, [ ... ][ ... ] with the MSB
// on the left.
// A row of, say, 8-bit pixels with values p0, p1, p2, ..., p30, p31 will be
// loaded and stored as [ p31 ... p17 p16 ][ p15 ... p1 p0 ].

// Exploiting the range of wiener filter coefficients,
// horizontal filtering can be done in 16 bit intermediate precision.
// The details are as follows :
// Consider the horizontal wiener filter coefficients of the following form :
//      [C0, C1, C2, 2^(FILTER_BITS) -2 * (C0 + C1 + C2), C2, C1, C0]
// Subtracting  2^(FILTER_BITS) from the centre tap we get the following  :
//      [C0, C1, C2,     -2 * (C0 + C1 + C2),             C2, C1, C0]
// The sum of the product "C0 * p0 + C1 * p1 + C2 * p2 -2 * (C0 + C1 + C2) * p3
// + C2 * p4 + C1 * p5 + C0 * p6" would be in the range of signed 16 bit
// precision. Finally, after rounding the above result by round_0, we multiply
// the centre pixel by 2^(FILTER_BITS - round_0) and add it to get the
// horizontal filter output.
//
// Kernels with C0 == 0 (5-tap, as used for chroma) need one multiply-add pair
// less in each direction, and kernels with C0 == C1 == C2 == 0 are the
// identity, for which the filtering is skipped. Both cases are bit exact with
// the full 7-tap computation.

typedef struct {
  __m256i filt_center;
  __m256i round_const_h;
  __m256i round_const_horz;
  __m256i clamp_low;
  __m256i clamp_high;
  __m128i round_shift_h;
  int round_0;
  int std_r0;
} WienerHorizRound;

// Rounds the 16-bit horizontal filter sum 'res' by round_0, adds the centre
// pixel of 'data' scaled by 2^(FILTER_BITS - round_0) plus the offset, and
// clamps the result to the intermediate range.
static AOM_FORCE_INLINE __m256i
wiener_horiz_round_clamp(__m256i res, __m256i data, const WienerHorizRound *r) {
  res = _mm256_add_epi16(res, r->round_const_h);
  res = r->std_r0 ? _mm256_srai_epi16(res, 3)
                  : _mm256_sra_epi16(res, r->round_shift_h);
  __m256i center = _mm256_shuffle_epi8(data, r->filt_center);
  center = r->std_r0 ? _mm256_slli_epi16(center, FILTER_BITS - 3)
                     : _mm256_slli_epi16(center, FILTER_BITS - r->round_0);
  res = _mm256_add_epi16(_mm256_add_epi16(res, center), r->round_const_horz);
  return _mm256_min_epi16(_mm256_max_epi16(res, r->clamp_low), r->clamp_high);
}

// 5-tap horizontal filter: filter_x = [0, c1, c2, c3, c2, c1, 0, 0].
// Multiplies the pixel pairs (1, 2), (3, 4) and (5, 6) with c6 = 0. Every pair
// sum stays within int16 for valid Wiener coefficients, and the 16-bit adds
// wrap, so the result equals the 7-tap sum.
static AOM_FORCE_INLINE __m256i wiener_convolve_x_5tap(__m256i data,
                                                       const __m256i *coeffs_5,
                                                       const __m256i *filt_5) {
  const __m256i p0 =
      _mm256_maddubs_epi16(_mm256_shuffle_epi8(data, filt_5[0]), coeffs_5[0]);
  const __m256i p1 =
      _mm256_maddubs_epi16(_mm256_shuffle_epi8(data, filt_5[1]), coeffs_5[1]);
  const __m256i p2 =
      _mm256_maddubs_epi16(_mm256_shuffle_epi8(data, filt_5[2]), coeffs_5[2]);
  return _mm256_add_epi16(_mm256_add_epi16(p0, p1), p2);
}

DECLARE_ALIGNED(32, static const uint8_t,
                kWienerFilt5_0[32]) = { 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                                        7, 7, 8, 8, 9, 1, 2, 2, 3, 3, 4,
                                        4, 5, 5, 6, 6, 7, 7, 8, 8, 9 };
DECLARE_ALIGNED(32, static const uint8_t,
                kWienerFilt5_1[32]) = { 3, 4, 4,  5,  5,  6, 6, 7,  7,  8, 8,
                                        9, 9, 10, 10, 11, 3, 4, 4,  5,  5, 6,
                                        6, 7, 7,  8,  8,  9, 9, 10, 10, 11 };
DECLARE_ALIGNED(32, static const uint8_t, kWienerFilt5_2[32]) = {
  5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
  5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13
};

void av1_wiener_convolve_add_src_avx2(const uint8_t *src, ptrdiff_t src_stride,
                                      uint8_t *dst, ptrdiff_t dst_stride,
                                      const int16_t *filter_x, int x_step_q4,
                                      const int16_t *filter_y, int y_step_q4,
                                      int w, int h,
                                      const WienerConvolveParams *conv_params) {
  const int bd = 8;
  assert(x_step_q4 == 16 && y_step_q4 == 16);
  assert(!(w & 7));
  (void)x_step_q4;
  (void)y_step_q4;

  const int round_0 = conv_params->round_0;
  const int round_1 = conv_params->round_1;
  assert(round_0 > 0);
  const int std_r1 = (round_1 == 11);

  // Detect 5-tap (outer taps 0 and 6 are zero, plus padding tap 7 == 0) and
  // identity (all residual taps 0..6 are zero).
  const int x_is_5tap = ((filter_x[0] | filter_x[6] | filter_x[7]) == 0);
  const int x_is_ident =
      x_is_5tap && ((filter_x[1] | filter_x[2] | filter_x[3] | filter_x[4] |
                     filter_x[5]) == 0);
  const int y_is_5tap = ((filter_y[0] | filter_y[6] | filter_y[7]) == 0);
  const int y_is_ident =
      y_is_5tap && ((filter_y[1] | filter_y[2] | filter_y[3] | filter_y[4] |
                     filter_y[5]) == 0);

  // Identity in both directions: the output equals the source.
  if (x_is_ident && y_is_ident && (round_0 + round_1 == 2 * FILTER_BITS)) {
    for (int i = 0; i < h; ++i) {
      const uint8_t *sp = src + i * src_stride;
      uint8_t *dp = dst + i * dst_stride;
      int j = 0;
      for (; j + 32 <= w; j += 32) {
        _mm256_storeu_si256((__m256i *)(dp + j),
                            _mm256_loadu_si256((const __m256i *)(sp + j)));
      }
      for (; j + 16 <= w; j += 16) {
        _mm_storeu_si128((__m128i *)(dp + j),
                         _mm_loadu_si128((const __m128i *)(sp + j)));
      }
      if (j < w) {
        _mm_storel_epi64((__m128i *)(dp + j),
                         _mm_loadl_epi64((const __m128i *)(sp + j)));
      }
    }
    return;
  }

  DECLARE_ALIGNED(32, int16_t, im_block[(MAX_SB_SIZE + SUBPEL_TAPS + 2) * 8]);
  const int v_pad = y_is_ident ? 0 : (y_is_5tap ? 4 : 6);
  const int v_off = v_pad >> 1;
  const int im_h = h + v_pad;
  const int im_h_even = im_h & ~1;
  // The vertical filter reads up to two rows past im_h, which are multiplied
  // by zero taps; zero them.
  _mm256_storeu_si256((__m256i *)(im_block + im_h * 8), _mm256_setzero_si256());

  const uint8_t *const src_ptr = src - v_off * src_stride - 3;

  WienerHorizRound hr;
  hr.filt_center = _mm256_load_si256((const __m256i *)filt_center_global_avx2);
  hr.round_const_h = _mm256_set1_epi16(1 << (round_0 - 1));
  hr.round_const_horz =
      _mm256_set1_epi16(1 << (bd + FILTER_BITS - round_0 - 1));
  hr.clamp_low = _mm256_setzero_si256();
  hr.clamp_high = _mm256_set1_epi16(WIENER_CLAMP_LIMIT(round_0, bd) - 1);
  hr.round_shift_h = _mm_cvtsi32_si128(round_0);
  hr.round_0 = round_0;
  hr.std_r0 = (round_0 == 3);

  const __m128i coeffs_x = _mm_loadu_si128((const __m128i *)filter_x);
  const __m256i fcx = _mm256_broadcastsi128_si256(coeffs_x);
  // 7-tap: coeffs 0 1 0 1 ..., 2 3 2 3 ..., 4 5 4 5 ..., 6 7 6 7 ...
  __m256i filt[4], coeffs_h[4];
  filt[0] = _mm256_load_si256((const __m256i *)filt1_global_avx2);
  filt[1] = _mm256_load_si256((const __m256i *)filt2_global_avx2);
  filt[2] = _mm256_load_si256((const __m256i *)filt3_global_avx2);
  filt[3] = _mm256_load_si256((const __m256i *)filt4_global_avx2);
  coeffs_h[0] = _mm256_shuffle_epi8(fcx, _mm256_set1_epi16(0x0200u));
  coeffs_h[1] = _mm256_shuffle_epi8(fcx, _mm256_set1_epi16(0x0604u));
  coeffs_h[2] = _mm256_shuffle_epi8(fcx, _mm256_set1_epi16(0x0a08u));
  coeffs_h[3] = _mm256_shuffle_epi8(fcx, _mm256_set1_epi16(0x0e0cu));
  // 5-tap: coeffs 1 2 1 2 ..., 3 4 3 4 ..., 5 6 5 6 ...
  __m256i filt5[3], coeffs_h5[3];
  filt5[0] = _mm256_load_si256((const __m256i *)kWienerFilt5_0);
  filt5[1] = _mm256_load_si256((const __m256i *)kWienerFilt5_1);
  filt5[2] = _mm256_load_si256((const __m256i *)kWienerFilt5_2);
  coeffs_h5[0] = _mm256_shuffle_epi8(fcx, _mm256_set1_epi16(0x0402u));
  coeffs_h5[1] = _mm256_shuffle_epi8(fcx, _mm256_set1_epi16(0x0806u));
  coeffs_h5[2] = _mm256_shuffle_epi8(fcx, _mm256_set1_epi16(0x0c0au));

  // Add an offset to account for the "add_src" part of the convolve function.
  const __m128i offset_0 =
      _mm_insert_epi16(_mm_setzero_si128(), 1 << FILTER_BITS, 3);
  const __m128i coeffs_y = _mm_add_epi16(xx_loadu_128(filter_y), offset_0);
  const __m256i fcy = _mm256_broadcastsi128_si256(coeffs_y);
  __m256i coeffs_v[4], coeffs_v5[3];
  coeffs_v[0] = _mm256_shuffle_epi32(fcy, 0x00);
  coeffs_v[1] = _mm256_shuffle_epi32(fcy, 0x55);
  coeffs_v[2] = _mm256_shuffle_epi32(fcy, 0xaa);
  coeffs_v[3] = _mm256_shuffle_epi32(fcy, 0xff);
  // 5-tap: [c1, c2, c3, c4, c5, 0, 0, 0]
  const __m256i fcy5 = _mm256_broadcastsi128_si256(_mm_srli_si128(coeffs_y, 2));
  coeffs_v5[0] = _mm256_shuffle_epi32(fcy5, 0x00);
  coeffs_v5[1] = _mm256_shuffle_epi32(fcy5, 0x55);
  coeffs_v5[2] = _mm256_shuffle_epi32(fcy5, 0xaa);

  const __m256i round_const_v =
      _mm256_set1_epi32((1 << (round_1 - 1)) - (1 << (bd + round_1 - 1)));
  const __m128i round_shift_v = _mm_cvtsi32_si128(round_1);
  const ptrdiff_t src_stride2 = 2 * src_stride;

  for (int j = 0; j < w; j += 8) {
    // Horizontal filter: two rows per iteration plus an odd tail row.
    const uint8_t *sp = src_ptr + j;
    if (x_is_ident) {
      const int sh = FILTER_BITS - round_0;
      const uint8_t *sp_c = sp + 3;
      int i = 0;
      for (; i < im_h_even; i += 2, sp_c += src_stride2) {
        const __m128i r0 = _mm_loadl_epi64((const __m128i *)sp_c);
        const __m128i r1 =
            _mm_loadl_epi64((const __m128i *)(sp_c + src_stride));
        __m256i v = _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(r0, r1));
        v = _mm256_add_epi16(_mm256_slli_epi16(v, sh), hr.round_const_horz);
        v = _mm256_min_epi16(v, hr.clamp_high);
        _mm256_store_si256((__m256i *)(im_block + i * 8), v);
      }
      if (i < im_h) {
        __m128i v = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)sp_c));
        v = _mm_add_epi16(_mm_slli_epi16(v, sh),
                          _mm256_castsi256_si128(hr.round_const_horz));
        v = _mm_min_epi16(v, _mm256_castsi256_si128(hr.clamp_high));
        _mm_store_si128((__m128i *)(im_block + i * 8), v);
      }
    } else if (x_is_5tap) {
      int i = 0;
      for (; i < im_h_even; i += 2, sp += src_stride2) {
        const __m256i data = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)sp)),
            _mm_loadu_si128((const __m128i *)(sp + src_stride)), 1);
        const __m256i res = wiener_convolve_x_5tap(data, coeffs_h5, filt5);
        _mm256_store_si256((__m256i *)(im_block + i * 8),
                           wiener_horiz_round_clamp(res, data, &hr));
      }
      if (i < im_h) {
        const __m256i data =
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)sp));
        const __m256i res = wiener_convolve_x_5tap(data, coeffs_h5, filt5);
        const __m256i cl = wiener_horiz_round_clamp(res, data, &hr);
        _mm_store_si128((__m128i *)(im_block + i * 8),
                        _mm256_castsi256_si128(cl));
      }
    } else {
      int i = 0;
      for (; i < im_h_even; i += 2, sp += src_stride2) {
        const __m256i data = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)sp)),
            _mm_loadu_si128((const __m128i *)(sp + src_stride)), 1);
        const __m256i res = convolve_lowbd_x(data, coeffs_h, filt);
        _mm256_store_si256((__m256i *)(im_block + i * 8),
                           wiener_horiz_round_clamp(res, data, &hr));
      }
      if (i < im_h) {
        const __m256i data =
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)sp));
        const __m256i res = convolve_lowbd_x(data, coeffs_h, filt);
        const __m256i cl = wiener_horiz_round_clamp(res, data, &hr);
        _mm_store_si128((__m128i *)(im_block + i * 8),
                        _mm256_castsi256_si128(cl));
      }
    }

    // Vertical filter: one aligned load per two rows; each 256-bit register
    // holds a pair of consecutive im_block rows.
    uint8_t *dp = dst + j;
    const ptrdiff_t dst_stride2 = 2 * dst_stride;
    if (y_is_ident) {
      int i = 0;
      for (; i < h - 1; i += 2, dp += dst_stride2) {
        const __m256i s0 =
            _mm256_load_si256((const __m256i *)(im_block + i * 8));
        const __m256i a = _mm256_add_epi32(
            _mm256_slli_epi32(_mm256_unpacklo_epi16(s0, hr.clamp_low),
                              FILTER_BITS),
            round_const_v);
        const __m256i b = _mm256_add_epi32(
            _mm256_slli_epi32(_mm256_unpackhi_epi16(s0, hr.clamp_low),
                              FILTER_BITS),
            round_const_v);
        const __m256i ar = std_r1 ? _mm256_srai_epi32(a, 11)
                                  : _mm256_sra_epi32(a, round_shift_v);
        const __m256i br = std_r1 ? _mm256_srai_epi32(b, 11)
                                  : _mm256_sra_epi32(b, round_shift_v);
        const __m256i r16 = _mm256_packs_epi32(ar, br);
        const __m256i r8 = _mm256_packus_epi16(r16, r16);
        _mm_storel_epi64((__m128i *)dp, _mm256_castsi256_si128(r8));
        _mm_storel_epi64((__m128i *)(dp + dst_stride),
                         _mm256_extracti128_si256(r8, 1));
      }
      if (i < h) {
        const __m128i s0 = _mm_load_si128((const __m128i *)(im_block + i * 8));
        const __m256i a = _mm256_add_epi32(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(s0), FILTER_BITS),
            round_const_v);
        const __m256i ar = std_r1 ? _mm256_srai_epi32(a, 11)
                                  : _mm256_sra_epi32(a, round_shift_v);
        const __m128i r16 = _mm_packs_epi32(_mm256_castsi256_si128(ar),
                                            _mm256_extracti128_si256(ar, 1));
        _mm_storel_epi64((__m128i *)dp, _mm_packus_epi16(r16, r16));
      }
    } else if (y_is_5tap) {
      const __m256i r01 =
          _mm256_load_si256((const __m256i *)(im_block + 0 * 8));
      const __m256i r23 =
          _mm256_load_si256((const __m256i *)(im_block + 2 * 8));
      __m256i r_even = _mm256_load_si256((const __m256i *)(im_block + 4 * 8));
      const __m256i r12 = _mm256_permute2x128_si256(r01, r23, 0x21);
      const __m256i r34 = _mm256_permute2x128_si256(r23, r_even, 0x21);
      __m256i s0 = _mm256_unpacklo_epi16(r01, r12);
      __m256i s1 = _mm256_unpacklo_epi16(r23, r34);
      __m256i s3 = _mm256_unpackhi_epi16(r01, r12);
      __m256i s4 = _mm256_unpackhi_epi16(r23, r34);
      int i = 0;
      for (; i < h - 1; i += 2, dp += dst_stride2) {
        const __m256i r_next =
            _mm256_load_si256((const __m256i *)(im_block + (i + 6) * 8));
        const __m256i r_odd = _mm256_permute2x128_si256(r_even, r_next, 0x21);
        const __m256i s2 = _mm256_unpacklo_epi16(r_even, r_odd);
        const __m256i s5 = _mm256_unpackhi_epi16(r_even, r_odd);
        r_even = r_next;

        const __m256i ra = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(s0, coeffs_v5[0]),
                             _mm256_madd_epi16(s1, coeffs_v5[1])),
            _mm256_add_epi32(_mm256_madd_epi16(s2, coeffs_v5[2]),
                             round_const_v));
        const __m256i rb = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(s3, coeffs_v5[0]),
                             _mm256_madd_epi16(s4, coeffs_v5[1])),
            _mm256_add_epi32(_mm256_madd_epi16(s5, coeffs_v5[2]),
                             round_const_v));
        const __m256i rar = std_r1 ? _mm256_srai_epi32(ra, 11)
                                   : _mm256_sra_epi32(ra, round_shift_v);
        const __m256i rbr = std_r1 ? _mm256_srai_epi32(rb, 11)
                                   : _mm256_sra_epi32(rb, round_shift_v);
        const __m256i r16 = _mm256_packs_epi32(rar, rbr);
        const __m256i r8 = _mm256_packus_epi16(r16, r16);
        _mm_storel_epi64((__m128i *)dp, _mm256_castsi256_si128(r8));
        _mm_storel_epi64((__m128i *)(dp + dst_stride),
                         _mm256_extracti128_si256(r8, 1));
        s0 = s1;
        s1 = s2;
        s3 = s4;
        s4 = s5;
      }
      if (i < h) {
        const __m256i q0 = _mm256_permute2x128_si256(s0, s3, 0x20);
        const __m256i q1 = _mm256_permute2x128_si256(s1, s4, 0x20);
        const __m128i r4 = _mm256_castsi256_si128(r_even);
        const __m128i r5 = _mm256_extracti128_si256(r_even, 1);
        const __m256i q2 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi16(r4, r5)),
            _mm_unpackhi_epi16(r4, r5), 1);
        const __m256i rc = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(q0, coeffs_v5[0]),
                             _mm256_madd_epi16(q1, coeffs_v5[1])),
            _mm256_add_epi32(_mm256_madd_epi16(q2, coeffs_v5[2]),
                             round_const_v));
        const __m256i rcr = std_r1 ? _mm256_srai_epi32(rc, 11)
                                   : _mm256_sra_epi32(rc, round_shift_v);
        const __m128i r16 = _mm_packus_epi32(_mm256_castsi256_si128(rcr),
                                             _mm256_extracti128_si256(rcr, 1));
        _mm_storel_epi64((__m128i *)dp, _mm_packus_epi16(r16, r16));
      }
    } else {
      const __m256i r01 =
          _mm256_load_si256((const __m256i *)(im_block + 0 * 8));
      const __m256i r23 =
          _mm256_load_si256((const __m256i *)(im_block + 2 * 8));
      const __m256i r45 =
          _mm256_load_si256((const __m256i *)(im_block + 4 * 8));
      __m256i r_even = _mm256_load_si256((const __m256i *)(im_block + 6 * 8));
      const __m256i r12 = _mm256_permute2x128_si256(r01, r23, 0x21);
      const __m256i r34 = _mm256_permute2x128_si256(r23, r45, 0x21);
      const __m256i r56 = _mm256_permute2x128_si256(r45, r_even, 0x21);
      __m256i s0 = _mm256_unpacklo_epi16(r01, r12);
      __m256i s1 = _mm256_unpacklo_epi16(r23, r34);
      __m256i s2 = _mm256_unpacklo_epi16(r45, r56);
      __m256i s4 = _mm256_unpackhi_epi16(r01, r12);
      __m256i s5 = _mm256_unpackhi_epi16(r23, r34);
      __m256i s6 = _mm256_unpackhi_epi16(r45, r56);
      int i = 0;
      for (; i < h - 1; i += 2, dp += dst_stride2) {
        const __m256i r_next =
            _mm256_load_si256((const __m256i *)(im_block + (i + 8) * 8));
        const __m256i r_odd = _mm256_permute2x128_si256(r_even, r_next, 0x21);
        const __m256i s3 = _mm256_unpacklo_epi16(r_even, r_odd);
        const __m256i s7 = _mm256_unpackhi_epi16(r_even, r_odd);
        r_even = r_next;

        const __m256i ra = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(s0, coeffs_v[0]),
                                 _mm256_madd_epi16(s1, coeffs_v[1])),
                _mm256_add_epi32(_mm256_madd_epi16(s2, coeffs_v[2]),
                                 _mm256_madd_epi16(s3, coeffs_v[3]))),
            round_const_v);
        const __m256i rb = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(s4, coeffs_v[0]),
                                 _mm256_madd_epi16(s5, coeffs_v[1])),
                _mm256_add_epi32(_mm256_madd_epi16(s6, coeffs_v[2]),
                                 _mm256_madd_epi16(s7, coeffs_v[3]))),
            round_const_v);
        const __m256i rar = std_r1 ? _mm256_srai_epi32(ra, 11)
                                   : _mm256_sra_epi32(ra, round_shift_v);
        const __m256i rbr = std_r1 ? _mm256_srai_epi32(rb, 11)
                                   : _mm256_sra_epi32(rb, round_shift_v);
        const __m256i r16 = _mm256_packs_epi32(rar, rbr);
        const __m256i r8 = _mm256_packus_epi16(r16, r16);
        _mm_storel_epi64((__m128i *)dp, _mm256_castsi256_si128(r8));
        _mm_storel_epi64((__m128i *)(dp + dst_stride),
                         _mm256_extracti128_si256(r8, 1));
        s0 = s1;
        s1 = s2;
        s2 = s3;
        s4 = s5;
        s5 = s6;
        s6 = s7;
      }
      if (i < h) {
        const __m256i q0 = _mm256_permute2x128_si256(s0, s4, 0x20);
        const __m256i q1 = _mm256_permute2x128_si256(s1, s5, 0x20);
        const __m256i q2 = _mm256_permute2x128_si256(s2, s6, 0x20);
        const __m128i r6 = _mm256_castsi256_si128(r_even);
        const __m128i r7 = _mm256_extracti128_si256(r_even, 1);
        const __m256i q3 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi16(r6, r7)),
            _mm_unpackhi_epi16(r6, r7), 1);
        const __m256i rc = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(q0, coeffs_v[0]),
                                 _mm256_madd_epi16(q1, coeffs_v[1])),
                _mm256_add_epi32(_mm256_madd_epi16(q2, coeffs_v[2]),
                                 _mm256_madd_epi16(q3, coeffs_v[3]))),
            round_const_v);
        const __m256i rcr = std_r1 ? _mm256_srai_epi32(rc, 11)
                                   : _mm256_sra_epi32(rc, round_shift_v);
        const __m128i r16 = _mm_packus_epi32(_mm256_castsi256_si128(rcr),
                                             _mm256_extracti128_si256(rcr, 1));
        _mm_storel_epi64((__m128i *)dp, _mm_packus_epi16(r16, r16));
      }
    }
  }
}
