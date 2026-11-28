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
#include <assert.h>
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "av1/common/av1_inv_txfm1d_cfg.h"
#include "av1/common/idct.h"
#include "av1/common/x86/av1_inv_txfm_ssse3.h"
#include "av1/common/x86/highbd_txfm_utility_sse4.h"

#if INV_COS_BIT != 12
#error "highbd_inv_txfm_avx2.c requires INV_COS_BIT == 12"
#endif

// Compile-time copies of av1_cospi_arr_data[2] and av1_sinpi_arr_data[2]
// (cos_bit = 12) so the compiler folds weights into RIP-relative broadcasts.
static const int32_t kCospi12[64] = {
  4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920,
  3889, 3857, 3822, 3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349,
  3290, 3229, 3166, 3102, 3035, 2967, 2896, 2824, 2751, 2675, 2598, 2520, 2440,
  2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660, 1567, 1474, 1380, 1285,
  1189, 1092, 995,  897,  799,  700,  601,  501,  401,  301,  201,  101
};

static const int32_t kSinpi12[5] = { 0, 1321, 2482, 3344, 3803 };

// Input u comes from _mm256_packus_epi32 (already unsigned-saturated to
// [0, 65535]), so unsigned min with (1 << bd) - 1 clamps [0, (1 << bd) - 1].
static inline __m256i highbd_clamp_epu16_avx2(__m256i u, __m256i max_u16) {
  return _mm256_min_epu16(u, max_u16);
}

static inline __m256i highbd_get_recon_16x8_avx2(const uint16_t *output,
                                                 const __m256i *res0,
                                                 const __m256i *res1,
                                                 const __m256i *max_u16) {
  __m256i x0 =
      _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(output + 0)));
  __m256i x1 =
      _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(output + 8)));
  x0 = _mm256_add_epi32(*res0, x0);
  x1 = _mm256_add_epi32(*res1, x1);
  x0 = _mm256_packus_epi32(x0, x1);
  x0 = _mm256_permute4x64_epi64(x0, 0xd8);
  return highbd_clamp_epu16_avx2(x0, *max_u16);
}

// Fuses shift1 (>> 4) + add-pred + pack + clamp for 16-pixel-wide strips.
static inline void highbd_shift_write_buffer_16xn_avx2(const __m256i *in,
                                                       uint16_t *output,
                                                       int stride, int flipud,
                                                       int height,
                                                       const int bd) {
  assert(height > 0);
  const __m256i rnd4 = _mm256_set1_epi32(1 << (4 - 1));
  const __m256i max_u16 = _mm256_set1_epi16((int16_t)((1 << bd) - 1));
  const ptrdiff_t s = stride;
  int j = flipud ? (height - 1) : 0;
  const int step = flipud ? -1 : 1;
  for (int i = 0; i < height; ++i, j += step) {
    uint16_t *const row_out = output + i * s;
    const __m256i r0 = _mm256_srai_epi32(_mm256_add_epi32(in[j], rnd4), 4);
    const __m256i r1 =
        _mm256_srai_epi32(_mm256_add_epi32(in[j + height], rnd4), 4);
    const __m256i u = highbd_get_recon_16x8_avx2(row_out, &r0, &r1, &max_u16);
    _mm256_storeu_si256((__m256i *)row_out, u);
  }
}

// Fuses shift1 (>> 4) + 2-row-packed add-pred + clamp for 8-pixel-wide strips.
static inline void highbd_shift_write_buffer_8xn_avx2(const __m256i *in,
                                                      uint16_t *output,
                                                      int stride, int flipud,
                                                      int height,
                                                      const int bd) {
  assert(height > 0 && (height & 1) == 0);
  const __m256i rnd4 = _mm256_set1_epi32(1 << (4 - 1));
  const __m256i max_u16 = _mm256_set1_epi16((int16_t)((1 << bd) - 1));
  const ptrdiff_t s = stride;
  int j = flipud ? (height - 1) : 0;
  const int step = flipud ? -1 : 1;
  for (int i = 0; i < height; i += 2, j += 2 * step) {
    uint16_t *const row_out = output + i * s;
    const __m256i r0 = _mm256_srai_epi32(_mm256_add_epi32(in[j], rnd4), 4);
    const __m256i r1 =
        _mm256_srai_epi32(_mm256_add_epi32(in[j + step], rnd4), 4);
    const __m256i p0 =
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)row_out));
    const __m256i p1 =
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row_out + s)));
    const __m256i s0 = _mm256_add_epi32(r0, p0);
    const __m256i s1 = _mm256_add_epi32(r1, p1);
    const __m256i pk = highbd_clamp_epu16_avx2(
        _mm256_permute4x64_epi64(_mm256_packus_epi32(s0, s1), 0xd8), max_u16);
    _mm_storeu_si128((__m128i *)row_out, _mm256_castsi256_si128(pk));
    _mm_storeu_si128((__m128i *)(row_out + s), _mm256_extracti128_si256(pk, 1));
  }
}

static inline void transpose_8x8_avx2(const __m256i *in, __m256i *out) {
  const __m256i u0 = _mm256_unpacklo_epi32(in[0], in[1]);
  const __m256i u1 = _mm256_unpackhi_epi32(in[0], in[1]);
  const __m256i u2 = _mm256_unpacklo_epi32(in[2], in[3]);
  const __m256i u3 = _mm256_unpackhi_epi32(in[2], in[3]);
  const __m256i u4 = _mm256_unpacklo_epi32(in[4], in[5]);
  const __m256i u5 = _mm256_unpackhi_epi32(in[4], in[5]);
  const __m256i u6 = _mm256_unpacklo_epi32(in[6], in[7]);
  const __m256i u7 = _mm256_unpackhi_epi32(in[6], in[7]);
  __m256i x0, x1;

  x0 = _mm256_unpacklo_epi64(u0, u2);
  x1 = _mm256_unpacklo_epi64(u4, u6);
  out[0] = _mm256_permute2f128_si256(x0, x1, 0x20);
  out[4] = _mm256_permute2f128_si256(x0, x1, 0x31);

  x0 = _mm256_unpackhi_epi64(u0, u2);
  x1 = _mm256_unpackhi_epi64(u4, u6);
  out[1] = _mm256_permute2f128_si256(x0, x1, 0x20);
  out[5] = _mm256_permute2f128_si256(x0, x1, 0x31);

  x0 = _mm256_unpacklo_epi64(u1, u3);
  x1 = _mm256_unpacklo_epi64(u5, u7);
  out[2] = _mm256_permute2f128_si256(x0, x1, 0x20);
  out[6] = _mm256_permute2f128_si256(x0, x1, 0x31);

  x0 = _mm256_unpackhi_epi64(u1, u3);
  x1 = _mm256_unpackhi_epi64(u5, u7);
  out[3] = _mm256_permute2f128_si256(x0, x1, 0x20);
  out[7] = _mm256_permute2f128_si256(x0, x1, 0x31);
}

static inline void transpose_8x8_flip_avx2(const __m256i *in, __m256i *out) {
  const __m256i u0 = _mm256_unpacklo_epi32(in[7], in[6]);
  const __m256i u1 = _mm256_unpackhi_epi32(in[7], in[6]);
  const __m256i u2 = _mm256_unpacklo_epi32(in[5], in[4]);
  const __m256i u3 = _mm256_unpackhi_epi32(in[5], in[4]);
  const __m256i u4 = _mm256_unpacklo_epi32(in[3], in[2]);
  const __m256i u5 = _mm256_unpackhi_epi32(in[3], in[2]);
  const __m256i u6 = _mm256_unpacklo_epi32(in[1], in[0]);
  const __m256i u7 = _mm256_unpackhi_epi32(in[1], in[0]);
  __m256i x0, x1;

  x0 = _mm256_unpacklo_epi64(u0, u2);
  x1 = _mm256_unpacklo_epi64(u4, u6);
  out[0] = _mm256_permute2f128_si256(x0, x1, 0x20);
  out[4] = _mm256_permute2f128_si256(x0, x1, 0x31);

  x0 = _mm256_unpackhi_epi64(u0, u2);
  x1 = _mm256_unpackhi_epi64(u4, u6);
  out[1] = _mm256_permute2f128_si256(x0, x1, 0x20);
  out[5] = _mm256_permute2f128_si256(x0, x1, 0x31);

  x0 = _mm256_unpacklo_epi64(u1, u3);
  x1 = _mm256_unpacklo_epi64(u5, u7);
  out[2] = _mm256_permute2f128_si256(x0, x1, 0x20);
  out[6] = _mm256_permute2f128_si256(x0, x1, 0x31);

  x0 = _mm256_unpackhi_epi64(u1, u3);
  x1 = _mm256_unpackhi_epi64(u5, u7);
  out[3] = _mm256_permute2f128_si256(x0, x1, 0x20);
  out[7] = _mm256_permute2f128_si256(x0, x1, 0x31);
}

// Transposes rows 0..3 of an 8x8 block (when rows 4..7 are known zero).
static inline void transpose_8x4_avx2(const __m256i *in, __m256i *out,
                                      int lr_flip) {
  const __m128i a0 = _mm256_castsi256_si128(in[lr_flip ? 7 : 0]);
  const __m128i a1 = _mm256_castsi256_si128(in[lr_flip ? 6 : 1]);
  const __m128i a2 = _mm256_castsi256_si128(in[lr_flip ? 5 : 2]);
  const __m128i a3 = _mm256_castsi256_si128(in[lr_flip ? 4 : 3]);
  const __m128i b0 = _mm256_castsi256_si128(in[lr_flip ? 3 : 4]);
  const __m128i b1 = _mm256_castsi256_si128(in[lr_flip ? 2 : 5]);
  const __m128i b2 = _mm256_castsi256_si128(in[lr_flip ? 1 : 6]);
  const __m128i b3 = _mm256_castsi256_si128(in[lr_flip ? 0 : 7]);
  __m128i l0, l1, l2, l3, h0, h1, h2, h3;
  TRANSPOSE_4X4(a0, a1, a2, a3, l0, l1, l2, l3);
  TRANSPOSE_4X4(b0, b1, b2, b3, h0, h1, h2, h3);
  out[0] = _mm256_inserti128_si256(_mm256_castsi128_si256(l0), h0, 1);
  out[1] = _mm256_inserti128_si256(_mm256_castsi128_si256(l1), h1, 1);
  out[2] = _mm256_inserti128_si256(_mm256_castsi128_si256(l2), h2, 1);
  out[3] = _mm256_inserti128_si256(_mm256_castsi128_si256(l3), h3, 1);
}

static inline void load_buffer_32bit_input(const int32_t *in, int stride,
                                           __m256i *out, int out_size,
                                           int do_rect_scale) {
  if (do_rect_scale) {
    const __m256i sqrt2 = _mm256_set1_epi32(NewInvSqrt2);
    const __m256i rnd = _mm256_set1_epi32(1 << (NewSqrt2Bits - 1));
    for (int i = 0; i < out_size; ++i) {
      const __m256i v = _mm256_loadu_si256((const __m256i *)(in + i * stride));
      out[i] = _mm256_srai_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(sqrt2, v), rnd), NewSqrt2Bits);
    }
  } else {
    for (int i = 0; i < out_size; ++i) {
      out[i] = _mm256_loadu_si256((const __m256i *)(in + i * stride));
    }
  }
}

static inline __m256i btf0_c_avx2(int32_t w0, __m256i n0) {
  const __m256i rnd = _mm256_set1_epi32(1 << (INV_COS_BIT - 1));
  const __m256i x = _mm256_mullo_epi32(_mm256_set1_epi32(w0), n0);
  return _mm256_srai_epi32(_mm256_add_epi32(x, rnd), INV_COS_BIT);
}

static inline __m256i btf_c_avx2(int32_t w0, __m256i n0, int32_t w1,
                                 __m256i n1) {
  const __m256i rnd = _mm256_set1_epi32(1 << (INV_COS_BIT - 1));
  const __m256i x = _mm256_mullo_epi32(_mm256_set1_epi32(w0), n0);
  const __m256i y = _mm256_mullo_epi32(_mm256_set1_epi32(w1), n1);
  return _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(x, y), rnd),
                           INV_COS_BIT);
}

static inline void rot_pair_avx2(__m256i *a, __m256i *b, int32_t w00,
                                 int32_t w01, int32_t w10, int32_t w11) {
  const __m256i va = *a;
  const __m256i vb = *b;
  *a = btf_c_avx2(w00, va, w01, vb);
  *b = btf_c_avx2(w10, va, w11, vb);
}

// cospi[32] rotation: a' = (-c32*a + c32*b + rnd)>>12,
// b' = (c32*a + c32*b + rnd)>>12 using only 2 multiplies.
static inline void rot_c32_avx2(__m256i *a, __m256i *b) {
  const __m256i c32 = _mm256_set1_epi32(kCospi12[32]);
  const __m256i rnd = _mm256_set1_epi32(1 << (INV_COS_BIT - 1));
  const __m256i x = _mm256_mullo_epi32(*a, c32);
  const __m256i y = _mm256_mullo_epi32(*b, c32);
  *a = _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(y, x), rnd),
                         INV_COS_BIT);
  *b = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(x, y), rnd),
                         INV_COS_BIT);
}

// ADST cospi[32] rotation: a' = (c32*a + c32*b + rnd)>>12,
// b' = (c32*a - c32*b + rnd)>>12 using only 2 multiplies.
static inline void rot_c32_adst_avx2(__m256i *a, __m256i *b) {
  const __m256i c32 = _mm256_set1_epi32(kCospi12[32]);
  const __m256i rnd = _mm256_set1_epi32(1 << (INV_COS_BIT - 1));
  const __m256i y = _mm256_mullo_epi32(*a, c32);
  const __m256i x = _mm256_mullo_epi32(*b, c32);
  *a = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(y, x), rnd),
                         INV_COS_BIT);
  *b = _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(y, x), rnd),
                         INV_COS_BIT);
}

static inline void addsub_avx2(const __m256i in0, const __m256i in1,
                               __m256i *out0, __m256i *out1,
                               const __m256i *clamp_lo,
                               const __m256i *clamp_hi) {
  __m256i a0 = _mm256_add_epi32(in0, in1);
  __m256i a1 = _mm256_sub_epi32(in0, in1);
  a0 = _mm256_max_epi32(a0, *clamp_lo);
  a0 = _mm256_min_epi32(a0, *clamp_hi);
  a1 = _mm256_max_epi32(a1, *clamp_lo);
  a1 = _mm256_min_epi32(a1, *clamp_hi);
  *out0 = a0;
  *out1 = a1;
}

// Single-pass final IDCT butterfly + optional (!do_cols) round-shift & clamp.
// Row pass sets do_cols=0, shifting by out_shift and clamping to log_range_out.
static inline void highbd_final_addsub_avx2(const __m256i *e, const __m256i *o,
                                            __m256i *out, int half, int do_cols,
                                            int bd, int out_shift,
                                            const __m256i *clamp_lo,
                                            const __m256i *clamp_hi) {
  if (do_cols) {
    for (int i = 0; i < half; ++i) {
      addsub_avx2(e[i], o[half - 1 - i], &out[i], &out[2 * half - 1 - i],
                  clamp_lo, clamp_hi);
    }
    return;
  }
  const int log_range_out = get_log_range_out(bd);
  const __m256i clo_out = _mm256_set1_epi32(-(1 << (log_range_out - 1)));
  const __m256i chi_out = _mm256_set1_epi32((1 << (log_range_out - 1)) - 1);
  if (out_shift == 1) {
    const __m256i rnd = _mm256_set1_epi32(1);
    for (int i = 0; i < half; ++i) {
      __m256i a0, a1;
      addsub_avx2(e[i], o[half - 1 - i], &a0, &a1, clamp_lo, clamp_hi);
      a0 = _mm256_srai_epi32(_mm256_add_epi32(a0, rnd), 1);
      a1 = _mm256_srai_epi32(_mm256_add_epi32(a1, rnd), 1);
      out[i] = _mm256_min_epi32(_mm256_max_epi32(a0, clo_out), chi_out);
      out[2 * half - 1 - i] =
          _mm256_min_epi32(_mm256_max_epi32(a1, clo_out), chi_out);
    }
  } else if (out_shift == 2) {
    const __m256i rnd = _mm256_set1_epi32(2);
    for (int i = 0; i < half; ++i) {
      __m256i a0, a1;
      addsub_avx2(e[i], o[half - 1 - i], &a0, &a1, clamp_lo, clamp_hi);
      a0 = _mm256_srai_epi32(_mm256_add_epi32(a0, rnd), 2);
      a1 = _mm256_srai_epi32(_mm256_add_epi32(a1, rnd), 2);
      out[i] = _mm256_min_epi32(_mm256_max_epi32(a0, clo_out), chi_out);
      out[2 * half - 1 - i] =
          _mm256_min_epi32(_mm256_max_epi32(a1, clo_out), chi_out);
    }
  } else {
    const __m256i rnd = _mm256_set1_epi32((1 << out_shift) >> 1);
    const __m128i vshift = _mm_cvtsi32_si128(out_shift);
    for (int i = 0; i < half; ++i) {
      __m256i a0, a1;
      addsub_avx2(e[i], o[half - 1 - i], &a0, &a1, clamp_lo, clamp_hi);
      if (out_shift != 0) {
        a0 = _mm256_sra_epi32(_mm256_add_epi32(a0, rnd), vshift);
        a1 = _mm256_sra_epi32(_mm256_add_epi32(a1, rnd), vshift);
      }
      out[i] = _mm256_min_epi32(_mm256_max_epi32(a0, clo_out), chi_out);
      out[2 * half - 1 - i] =
          _mm256_min_epi32(_mm256_max_epi32(a1, clo_out), chi_out);
    }
  }
}

// Single-pass final IADST sign-negation + optional (!do_cols) shift & clamp.
static inline void highbd_iadst_store_pairs_avx2(const __m256i *pos,
                                                 const __m256i *neg,
                                                 __m256i *out, int pairs,
                                                 int do_cols, int bd,
                                                 int out_shift) {
  if (do_cols) {
    const __m256i zero = _mm256_setzero_si256();
    for (int i = 0; i < pairs; ++i) {
      out[2 * i] = pos[i];
      out[2 * i + 1] = _mm256_sub_epi32(zero, neg[i]);
    }
    return;
  }
  const int log_range_out = get_log_range_out(bd);
  const __m256i clo = _mm256_set1_epi32(-(1 << (log_range_out - 1)));
  const __m256i chi = _mm256_set1_epi32((1 << (log_range_out - 1)) - 1);
  if (out_shift == 1) {
    const __m256i rnd = _mm256_set1_epi32(1);
    for (int i = 0; i < pairs; ++i) {
      const __m256i a0 = _mm256_srai_epi32(_mm256_add_epi32(rnd, pos[i]), 1);
      const __m256i a1 = _mm256_srai_epi32(_mm256_sub_epi32(rnd, neg[i]), 1);
      out[2 * i] = _mm256_min_epi32(_mm256_max_epi32(a0, clo), chi);
      out[2 * i + 1] = _mm256_min_epi32(_mm256_max_epi32(a1, clo), chi);
    }
  } else if (out_shift == 2) {
    const __m256i rnd = _mm256_set1_epi32(2);
    for (int i = 0; i < pairs; ++i) {
      const __m256i a0 = _mm256_srai_epi32(_mm256_add_epi32(rnd, pos[i]), 2);
      const __m256i a1 = _mm256_srai_epi32(_mm256_sub_epi32(rnd, neg[i]), 2);
      out[2 * i] = _mm256_min_epi32(_mm256_max_epi32(a0, clo), chi);
      out[2 * i + 1] = _mm256_min_epi32(_mm256_max_epi32(a1, clo), chi);
    }
  } else {
    const __m256i rnd = _mm256_set1_epi32((1 << out_shift) >> 1);
    const __m128i vshift = _mm_cvtsi32_si128(out_shift);
    for (int i = 0; i < pairs; ++i) {
      __m256i a0 = _mm256_add_epi32(rnd, pos[i]);
      __m256i a1 = _mm256_sub_epi32(rnd, neg[i]);
      if (out_shift != 0) {
        a0 = _mm256_sra_epi32(a0, vshift);
        a1 = _mm256_sra_epi32(a1, vshift);
      }
      out[2 * i] = _mm256_min_epi32(_mm256_max_epi32(a0, clo), chi);
      out[2 * i + 1] = _mm256_min_epi32(_mm256_max_epi32(a1, clo), chi);
    }
  }
}

// Sub-tree scheduled 1D transforms factor each N-pt IDCT into independent
// N/2-pt even (e[]) and odd (o[]) halves so live values stay in YMM registers.
// ---- Sub-tree scheduled 8-point IDCT cores ----

static inline void idct8_tail_avx2(const __m256i v[8], __m256i *out,
                                   const __m256i *clamp_lo,
                                   const __m256i *clamp_hi) {
  __m256i u0, u1, u2, u3;
  __m256i v5 = v[5];
  __m256i v6 = v[6];
  addsub_avx2(v[0], v[3], &u0, &u3, clamp_lo, clamp_hi);
  addsub_avx2(v[1], v[2], &u1, &u2, clamp_lo, clamp_hi);
  rot_c32_avx2(&v5, &v6);
  addsub_avx2(u0, v[7], out + 0, out + 7, clamp_lo, clamp_hi);
  addsub_avx2(u1, v6, out + 1, out + 6, clamp_lo, clamp_hi);
  addsub_avx2(u2, v5, out + 2, out + 5, clamp_lo, clamp_hi);
  addsub_avx2(u3, v[4], out + 3, out + 4, clamp_lo, clamp_hi);
}

static inline void idct8_core_avx2(const __m256i *in, __m256i *out, int step,
                                   const __m256i *clamp_lo,
                                   const __m256i *clamp_hi) {
  const __m256i in0 = in[0 * step];
  const __m256i in1 = in[1 * step];
  const __m256i in2 = in[2 * step];
  const __m256i in3 = in[3 * step];
  const __m256i in4 = in[4 * step];
  const __m256i in5 = in[5 * step];
  const __m256i in6 = in[6 * step];
  const __m256i in7 = in[7 * step];

  const __m256i u4 = btf_c_avx2(kCospi12[56], in1, -kCospi12[8], in7);
  const __m256i u7 = btf_c_avx2(kCospi12[8], in1, kCospi12[56], in7);
  const __m256i u5 = btf_c_avx2(kCospi12[24], in5, -kCospi12[40], in3);
  const __m256i u6 = btf_c_avx2(kCospi12[40], in5, kCospi12[24], in3);

  __m256i v[8];
  v[0] = in0;
  v[1] = in4;
  rot_c32_adst_avx2(&v[0], &v[1]);
  v[2] = btf_c_avx2(kCospi12[48], in2, -kCospi12[16], in6);
  v[3] = btf_c_avx2(kCospi12[16], in2, kCospi12[48], in6);
  addsub_avx2(u4, u5, &v[4], &v[5], clamp_lo, clamp_hi);
  addsub_avx2(u7, u6, &v[7], &v[6], clamp_lo, clamp_hi);
  idct8_tail_avx2(v, out, clamp_lo, clamp_hi);
}

static inline void idct8_low4_core_avx2(const __m256i *in, __m256i *out,
                                        int step, const __m256i *clamp_lo,
                                        const __m256i *clamp_hi) {
  const __m256i in0 = in[0 * step];
  const __m256i in1 = in[1 * step];
  const __m256i in2 = in[2 * step];
  const __m256i in3 = in[3 * step];

  const __m256i u4 = btf0_c_avx2(kCospi12[56], in1);
  const __m256i u7 = btf0_c_avx2(kCospi12[8], in1);
  const __m256i u5 = btf0_c_avx2(-kCospi12[40], in3);
  const __m256i u6 = btf0_c_avx2(kCospi12[24], in3);

  __m256i v[8];
  v[0] = btf0_c_avx2(kCospi12[32], in0);
  v[1] = v[0];
  v[2] = btf0_c_avx2(kCospi12[48], in2);
  v[3] = btf0_c_avx2(kCospi12[16], in2);
  addsub_avx2(u4, u5, &v[4], &v[5], clamp_lo, clamp_hi);
  addsub_avx2(u7, u6, &v[7], &v[6], clamp_lo, clamp_hi);
  idct8_tail_avx2(v, out, clamp_lo, clamp_hi);
}

static inline void idct8_low2_core_avx2(const __m256i *in, __m256i *out,
                                        int step, const __m256i *clamp_lo,
                                        const __m256i *clamp_hi) {
  const __m256i v0 = btf0_c_avx2(kCospi12[32], in[0 * step]);
  const __m256i u4 = btf0_c_avx2(kCospi12[56], in[1 * step]);
  const __m256i u7 = btf0_c_avx2(kCospi12[8], in[1 * step]);
  __m256i u5 = u4;
  __m256i u6 = u7;
  rot_c32_avx2(&u5, &u6);
  addsub_avx2(v0, u7, out + 0, out + 7, clamp_lo, clamp_hi);
  addsub_avx2(v0, u6, out + 1, out + 6, clamp_lo, clamp_hi);
  addsub_avx2(v0, u5, out + 2, out + 5, clamp_lo, clamp_hi);
  addsub_avx2(v0, u4, out + 3, out + 4, clamp_lo, clamp_hi);
}

static void idct8x8_low1_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                              int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i x = btf0_c_avx2(kCospi12[32], in[0]);
  if (!do_cols) {
    const int log_range_out = get_log_range_out(bd);
    const __m256i offset = _mm256_set1_epi32((1 << out_shift) >> 1);
    clamp_lo = _mm256_set1_epi32(-(1 << (log_range_out - 1)));
    clamp_hi = _mm256_set1_epi32((1 << (log_range_out - 1)) - 1);
    x = _mm256_sra_epi32(_mm256_add_epi32(x, offset),
                         _mm_cvtsi32_si128(out_shift));
  }
  x = _mm256_min_epi32(_mm256_max_epi32(x, clamp_lo), clamp_hi);
  for (int i = 0; i < 8; ++i) out[i] = x;
}

// AOM_NOINLINE avoids inlining bloat and register spills across callers.
static AOM_NOINLINE void idct8x8_avx2(__m256i *in, __m256i *out, int bit,
                                      int do_cols, int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  const __m256i u4 = btf_c_avx2(kCospi12[56], in[1], -kCospi12[8], in[7]);
  const __m256i u7 = btf_c_avx2(kCospi12[8], in[1], kCospi12[56], in[7]);
  const __m256i u5 = btf_c_avx2(kCospi12[24], in[5], -kCospi12[40], in[3]);
  const __m256i u6 = btf_c_avx2(kCospi12[40], in[5], kCospi12[24], in[3]);

  __m256i v0 = in[0];
  __m256i v1 = in[4];
  rot_c32_adst_avx2(&v0, &v1);
  const __m256i v2 = btf_c_avx2(kCospi12[48], in[2], -kCospi12[16], in[6]);
  const __m256i v3 = btf_c_avx2(kCospi12[16], in[2], kCospi12[48], in[6]);
  __m256i v4, v5, v6, v7;
  addsub_avx2(u4, u5, &v4, &v5, &clamp_lo, &clamp_hi);
  addsub_avx2(u7, u6, &v7, &v6, &clamp_lo, &clamp_hi);

  __m256i e[4], o[4];
  addsub_avx2(v0, v3, &e[0], &e[3], &clamp_lo, &clamp_hi);
  addsub_avx2(v1, v2, &e[1], &e[2], &clamp_lo, &clamp_hi);
  rot_c32_avx2(&v5, &v6);
  o[0] = v4;
  o[1] = v5;
  o[2] = v6;
  o[3] = v7;
  highbd_final_addsub_avx2(e, o, out, 4, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

static inline void idct8_low4_avx2(const __m256i *in, __m256i *out, int do_cols,
                                   int bd, int out_shift) {
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  const __m256i u4 = btf0_c_avx2(kCospi12[56], in[1]);
  const __m256i u7 = btf0_c_avx2(kCospi12[8], in[1]);
  const __m256i u5 = btf0_c_avx2(-kCospi12[40], in[3]);
  const __m256i u6 = btf0_c_avx2(kCospi12[24], in[3]);
  const __m256i v0 = btf0_c_avx2(kCospi12[32], in[0]);
  const __m256i v2 = btf0_c_avx2(kCospi12[48], in[2]);
  const __m256i v3 = btf0_c_avx2(kCospi12[16], in[2]);
  __m256i v4, v5, v6, v7, e[4], o[4];
  addsub_avx2(u4, u5, &v4, &v5, &clamp_lo, &clamp_hi);
  addsub_avx2(u7, u6, &v7, &v6, &clamp_lo, &clamp_hi);
  addsub_avx2(v0, v3, &e[0], &e[3], &clamp_lo, &clamp_hi);
  addsub_avx2(v0, v2, &e[1], &e[2], &clamp_lo, &clamp_hi);
  rot_c32_avx2(&v5, &v6);
  o[0] = v4;
  o[1] = v5;
  o[2] = v6;
  o[3] = v7;
  highbd_final_addsub_avx2(e, o, out, 4, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

// ---- Sub-tree scheduled 8-point IADST cores ----

static inline void iadst8_tail_avx2(__m256i u[8], __m256i *out, int do_cols,
                                    int bd, int out_shift,
                                    const __m256i *clamp_lo,
                                    const __m256i *clamp_hi) {
  addsub_avx2(u[0], u[4], &u[0], &u[4], clamp_lo, clamp_hi);
  addsub_avx2(u[1], u[5], &u[1], &u[5], clamp_lo, clamp_hi);
  addsub_avx2(u[2], u[6], &u[2], &u[6], clamp_lo, clamp_hi);
  addsub_avx2(u[3], u[7], &u[3], &u[7], clamp_lo, clamp_hi);

  rot_pair_avx2(&u[4], &u[5], kCospi12[16], kCospi12[48], kCospi12[48],
                -kCospi12[16]);
  rot_pair_avx2(&u[6], &u[7], -kCospi12[48], kCospi12[16], kCospi12[16],
                kCospi12[48]);

  addsub_avx2(u[0], u[2], &u[0], &u[2], clamp_lo, clamp_hi);
  addsub_avx2(u[1], u[3], &u[1], &u[3], clamp_lo, clamp_hi);
  addsub_avx2(u[4], u[6], &u[4], &u[6], clamp_lo, clamp_hi);
  addsub_avx2(u[5], u[7], &u[5], &u[7], clamp_lo, clamp_hi);

  rot_c32_adst_avx2(&u[2], &u[3]);
  rot_c32_adst_avx2(&u[6], &u[7]);

  const __m256i pos[4] = { u[0], u[6], u[3], u[5] };
  const __m256i neg[4] = { u[4], u[2], u[7], u[1] };
  highbd_iadst_store_pairs_avx2(pos, neg, out, 4, do_cols, bd, out_shift);
}

static void iadst8x8_low1_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                               int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  __m256i u[8];
  u[0] = btf0_c_avx2(kCospi12[60], in[0]);
  u[1] = btf0_c_avx2(-kCospi12[4], in[0]);
  u[4] = btf_c_avx2(kCospi12[16], u[0], kCospi12[48], u[1]);
  u[5] = btf_c_avx2(kCospi12[48], u[0], -kCospi12[16], u[1]);
  u[2] = u[0];
  u[3] = u[1];
  rot_c32_adst_avx2(&u[2], &u[3]);
  u[6] = u[4];
  u[7] = u[5];
  rot_c32_adst_avx2(&u[6], &u[7]);

  const __m256i pos[4] = { u[0], u[6], u[3], u[5] };
  const __m256i neg[4] = { u[4], u[2], u[7], u[1] };
  highbd_iadst_store_pairs_avx2(pos, neg, out, 4, do_cols, bd, out_shift);
}

static inline void iadst8_low4_avx2(const __m256i *in, __m256i *out,
                                    int do_cols, int bd, int out_shift) {
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i u[8];
  u[0] = btf0_c_avx2(kCospi12[60], in[0]);
  u[1] = btf0_c_avx2(-kCospi12[4], in[0]);
  u[2] = btf0_c_avx2(kCospi12[44], in[2]);
  u[3] = btf0_c_avx2(-kCospi12[20], in[2]);
  u[4] = btf0_c_avx2(kCospi12[36], in[3]);
  u[5] = btf0_c_avx2(kCospi12[28], in[3]);
  u[6] = btf0_c_avx2(kCospi12[52], in[1]);
  u[7] = btf0_c_avx2(kCospi12[12], in[1]);
  iadst8_tail_avx2(u, out, do_cols, bd, out_shift, &clamp_lo, &clamp_hi);
}

static AOM_NOINLINE void iadst8x8_avx2(__m256i *in, __m256i *out, int bit,
                                       int do_cols, int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i u[8];
  u[0] = btf_c_avx2(kCospi12[4], in[7], kCospi12[60], in[0]);
  u[1] = btf_c_avx2(kCospi12[60], in[7], -kCospi12[4], in[0]);
  u[2] = btf_c_avx2(kCospi12[20], in[5], kCospi12[44], in[2]);
  u[3] = btf_c_avx2(kCospi12[44], in[5], -kCospi12[20], in[2]);
  u[4] = btf_c_avx2(kCospi12[36], in[3], kCospi12[28], in[4]);
  u[5] = btf_c_avx2(kCospi12[28], in[3], -kCospi12[36], in[4]);
  u[6] = btf_c_avx2(kCospi12[52], in[1], kCospi12[12], in[6]);
  u[7] = btf_c_avx2(kCospi12[12], in[1], -kCospi12[52], in[6]);
  iadst8_tail_avx2(u, out, do_cols, bd, out_shift, &clamp_lo, &clamp_hi);
}

// ---- Sub-tree scheduled 16-point IDCT cores ----

static inline void idct16_odd_stage4_to_6_avx2(__m256i o[8],
                                               const __m256i *clamp_lo,
                                               const __m256i *clamp_hi) {
  rot_pair_avx2(&o[1], &o[6], -kCospi12[16], kCospi12[48], kCospi12[48],
                kCospi12[16]);
  rot_pair_avx2(&o[2], &o[5], -kCospi12[48], -kCospi12[16], -kCospi12[16],
                kCospi12[48]);
  addsub_avx2(o[0], o[3], &o[0], &o[3], clamp_lo, clamp_hi);
  addsub_avx2(o[1], o[2], &o[1], &o[2], clamp_lo, clamp_hi);
  addsub_avx2(o[7], o[4], &o[7], &o[4], clamp_lo, clamp_hi);
  addsub_avx2(o[6], o[5], &o[6], &o[5], clamp_lo, clamp_hi);
  rot_c32_avx2(&o[2], &o[5]);
  rot_c32_avx2(&o[3], &o[4]);
}

static inline void idct16_odd_stage3_to_6_avx2(__m256i o[8],
                                               const __m256i *clamp_lo,
                                               const __m256i *clamp_hi) {
  addsub_avx2(o[0], o[1], &o[0], &o[1], clamp_lo, clamp_hi);
  addsub_avx2(o[3], o[2], &o[3], &o[2], clamp_lo, clamp_hi);
  addsub_avx2(o[4], o[5], &o[4], &o[5], clamp_lo, clamp_hi);
  addsub_avx2(o[7], o[6], &o[7], &o[6], clamp_lo, clamp_hi);
  idct16_odd_stage4_to_6_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct16_odd_full_avx2(const __m256i *in, __m256i o[8],
                                        int step, const __m256i *clamp_lo,
                                        const __m256i *clamp_hi) {
  const __m256i i1 = in[1 * step];
  const __m256i i15 = in[15 * step];
  const __m256i i9 = in[9 * step];
  const __m256i i7 = in[7 * step];
  o[0] = btf_c_avx2(kCospi12[60], i1, -kCospi12[4], i15);
  o[7] = btf_c_avx2(kCospi12[4], i1, kCospi12[60], i15);
  o[1] = btf_c_avx2(kCospi12[28], i9, -kCospi12[36], i7);
  o[6] = btf_c_avx2(kCospi12[36], i9, kCospi12[28], i7);

  const __m256i i5 = in[5 * step];
  const __m256i i11 = in[11 * step];
  const __m256i i13 = in[13 * step];
  const __m256i i3 = in[3 * step];
  o[2] = btf_c_avx2(kCospi12[44], i5, -kCospi12[20], i11);
  o[5] = btf_c_avx2(kCospi12[20], i5, kCospi12[44], i11);
  o[3] = btf_c_avx2(kCospi12[12], i13, -kCospi12[52], i3);
  o[4] = btf_c_avx2(kCospi12[52], i13, kCospi12[12], i3);
  idct16_odd_stage3_to_6_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct16_odd_low8_avx2(const __m256i *in, __m256i o[8],
                                        int step, const __m256i *clamp_lo,
                                        const __m256i *clamp_hi) {
  const __m256i i1 = in[1 * step];
  const __m256i i7 = in[7 * step];
  const __m256i i5 = in[5 * step];
  const __m256i i3 = in[3 * step];
  o[0] = btf0_c_avx2(kCospi12[60], i1);
  o[7] = btf0_c_avx2(kCospi12[4], i1);
  o[1] = btf0_c_avx2(-kCospi12[36], i7);
  o[6] = btf0_c_avx2(kCospi12[28], i7);
  o[2] = btf0_c_avx2(kCospi12[44], i5);
  o[5] = btf0_c_avx2(kCospi12[20], i5);
  o[3] = btf0_c_avx2(-kCospi12[52], i3);
  o[4] = btf0_c_avx2(kCospi12[12], i3);
  idct16_odd_stage3_to_6_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct16_odd_low4_avx2(const __m256i *in, __m256i o[8],
                                        int step, const __m256i *clamp_lo,
                                        const __m256i *clamp_hi) {
  const __m256i i1 = in[1 * step];
  const __m256i i3 = in[3 * step];
  o[0] = btf0_c_avx2(kCospi12[60], i1);
  o[1] = o[0];
  o[7] = btf0_c_avx2(kCospi12[4], i1);
  o[6] = o[7];
  o[3] = btf0_c_avx2(-kCospi12[52], i3);
  o[2] = o[3];
  o[4] = btf0_c_avx2(kCospi12[12], i3);
  o[5] = o[4];
  idct16_odd_stage4_to_6_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct16_core_avx2(const __m256i *in, __m256i *out, int step,
                                    const __m256i *clamp_lo,
                                    const __m256i *clamp_hi) {
  __m256i e[8], o[8];
  idct8_core_avx2(in, e, 2 * step, clamp_lo, clamp_hi);
  idct16_odd_full_avx2(in, o, step, clamp_lo, clamp_hi);
  for (int i = 0; i < 8; ++i) {
    addsub_avx2(e[i], o[7 - i], &out[i], &out[15 - i], clamp_lo, clamp_hi);
  }
}

static inline void idct16_low8_core_avx2(const __m256i *in, __m256i *out,
                                         int step, const __m256i *clamp_lo,
                                         const __m256i *clamp_hi) {
  __m256i e[8], o[8];
  idct8_low4_core_avx2(in, e, 2 * step, clamp_lo, clamp_hi);
  idct16_odd_low8_avx2(in, o, step, clamp_lo, clamp_hi);
  for (int i = 0; i < 8; ++i) {
    addsub_avx2(e[i], o[7 - i], &out[i], &out[15 - i], clamp_lo, clamp_hi);
  }
}

static inline void idct16_low4_core_avx2(const __m256i *in, __m256i *out,
                                         int step, const __m256i *clamp_lo,
                                         const __m256i *clamp_hi) {
  __m256i e[8], o[8];
  idct8_low2_core_avx2(in, e, 2 * step, clamp_lo, clamp_hi);
  idct16_odd_low4_avx2(in, o, step, clamp_lo, clamp_hi);
  for (int i = 0; i < 8; ++i) {
    addsub_avx2(e[i], o[7 - i], &out[i], &out[15 - i], clamp_lo, clamp_hi);
  }
}

static inline void idct16_low2_core_avx2(const __m256i *in, __m256i *out,
                                         int step, const __m256i *clamp_lo,
                                         const __m256i *clamp_hi) {
  const __m256i dc = btf0_c_avx2(kCospi12[32], in[0 * step]);
  __m256i o[8];
  o[0] = btf0_c_avx2(kCospi12[60], in[1 * step]);
  o[7] = btf0_c_avx2(kCospi12[4], in[1 * step]);
  o[1] = o[0];
  o[6] = o[7];
  rot_pair_avx2(&o[1], &o[6], -kCospi12[16], kCospi12[48], kCospi12[48],
                kCospi12[16]);
  o[3] = o[0];
  o[2] = o[1];
  o[4] = o[7];
  o[5] = o[6];
  rot_c32_avx2(&o[2], &o[5]);
  rot_c32_avx2(&o[3], &o[4]);
  for (int i = 0; i < 8; ++i) {
    addsub_avx2(dc, o[7 - i], &out[i], &out[15 - i], clamp_lo, clamp_hi);
  }
}

static void idct16_low1_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                             int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i x = btf0_c_avx2(kCospi12[32], in[0]);
  if (!do_cols) {
    const int log_range_out = get_log_range_out(bd);
    const __m256i offset = _mm256_set1_epi32((1 << out_shift) >> 1);
    clamp_lo = _mm256_set1_epi32(-(1 << (log_range_out - 1)));
    clamp_hi = _mm256_set1_epi32((1 << (log_range_out - 1)) - 1);
    x = _mm256_sra_epi32(_mm256_add_epi32(x, offset),
                         _mm_cvtsi32_si128(out_shift));
  }
  x = _mm256_min_epi32(_mm256_max_epi32(x, clamp_lo), clamp_hi);
  for (int i = 0; i < 16; ++i) out[i] = x;
}

static void idct16_low8_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                             int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i e[8], o[8];
  idct8_low4_core_avx2(in, e, 2, &clamp_lo, &clamp_hi);
  idct16_odd_low8_avx2(in, o, 1, &clamp_lo, &clamp_hi);
  highbd_final_addsub_avx2(e, o, out, 8, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

static void idct16_avx2(__m256i *in, __m256i *out, int bit, int do_cols, int bd,
                        int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i e[8], o[8];
  idct8_core_avx2(in, e, 2, &clamp_lo, &clamp_hi);
  idct16_odd_full_avx2(in, o, 1, &clamp_lo, &clamp_hi);
  highbd_final_addsub_avx2(e, o, out, 8, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

// ---- Sub-tree scheduled 16-point IADST cores ----

static inline void iadst16_half_stage5_to_8_avx2(__m256i *u,
                                                 const __m256i *clamp_lo,
                                                 const __m256i *clamp_hi) {
  addsub_avx2(u[0], u[4], &u[0], &u[4], clamp_lo, clamp_hi);
  addsub_avx2(u[1], u[5], &u[1], &u[5], clamp_lo, clamp_hi);
  addsub_avx2(u[2], u[6], &u[2], &u[6], clamp_lo, clamp_hi);
  addsub_avx2(u[3], u[7], &u[3], &u[7], clamp_lo, clamp_hi);

  rot_pair_avx2(&u[4], &u[5], kCospi12[16], kCospi12[48], kCospi12[48],
                -kCospi12[16]);
  rot_pair_avx2(&u[6], &u[7], -kCospi12[48], kCospi12[16], kCospi12[16],
                kCospi12[48]);

  addsub_avx2(u[0], u[2], &u[0], &u[2], clamp_lo, clamp_hi);
  addsub_avx2(u[1], u[3], &u[1], &u[3], clamp_lo, clamp_hi);
  addsub_avx2(u[4], u[6], &u[4], &u[6], clamp_lo, clamp_hi);
  addsub_avx2(u[5], u[7], &u[5], &u[7], clamp_lo, clamp_hi);

  rot_c32_adst_avx2(&u[2], &u[3]);
  rot_c32_adst_avx2(&u[6], &u[7]);
}

static inline void iadst16_stage4_to_9_avx2(__m256i u[16], __m256i *out,
                                            int do_cols, int bd, int out_shift,
                                            const __m256i *clamp_lo,
                                            const __m256i *clamp_hi) {
  // Lower 8 vectors (stages 5..8) run completely independently in registers.
  iadst16_half_stage5_to_8_avx2(u, clamp_lo, clamp_hi);

  // Upper 8 vectors (stages 4..8) run completely independently in registers.
  rot_pair_avx2(&u[8], &u[9], kCospi12[8], kCospi12[56], kCospi12[56],
                -kCospi12[8]);
  rot_pair_avx2(&u[10], &u[11], kCospi12[40], kCospi12[24], kCospi12[24],
                -kCospi12[40]);
  rot_pair_avx2(&u[12], &u[13], -kCospi12[56], kCospi12[8], kCospi12[8],
                kCospi12[56]);
  rot_pair_avx2(&u[14], &u[15], -kCospi12[24], kCospi12[40], kCospi12[40],
                kCospi12[24]);
  iadst16_half_stage5_to_8_avx2(u + 8, clamp_lo, clamp_hi);

  const __m256i pos[8] = { u[0], u[12], u[6], u[10], u[3], u[15], u[5], u[9] };
  const __m256i neg[8] = { u[8], u[4], u[14], u[2], u[11], u[7], u[13], u[1] };
  highbd_iadst_store_pairs_avx2(pos, neg, out, 8, do_cols, bd, out_shift);
}

static void iadst16_low1_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                              int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  __m256i v[16];
  v[0] = btf0_c_avx2(kCospi12[62], in[0]);
  v[1] = btf0_c_avx2(-kCospi12[2], in[0]);

  v[8] = v[0];
  v[9] = v[1];
  rot_pair_avx2(&v[8], &v[9], kCospi12[8], kCospi12[56], kCospi12[56],
                -kCospi12[8]);

  v[4] = v[0];
  v[5] = v[1];
  rot_pair_avx2(&v[4], &v[5], kCospi12[16], kCospi12[48], kCospi12[48],
                -kCospi12[16]);
  v[12] = v[8];
  v[13] = v[9];
  rot_pair_avx2(&v[12], &v[13], kCospi12[16], kCospi12[48], kCospi12[48],
                -kCospi12[16]);

  v[2] = v[0];
  v[3] = v[1];
  rot_c32_adst_avx2(&v[2], &v[3]);
  v[6] = v[4];
  v[7] = v[5];
  rot_c32_adst_avx2(&v[6], &v[7]);
  v[10] = v[8];
  v[11] = v[9];
  rot_c32_adst_avx2(&v[10], &v[11]);
  v[14] = v[12];
  v[15] = v[13];
  rot_c32_adst_avx2(&v[14], &v[15]);

  const __m256i pos[8] = { v[0], v[12], v[6], v[10], v[3], v[15], v[5], v[9] };
  const __m256i neg[8] = { v[8], v[4], v[14], v[2], v[11], v[7], v[13], v[1] };
  highbd_iadst_store_pairs_avx2(pos, neg, out, 8, do_cols, bd, out_shift);
}

static void iadst16_low8_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                              int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i u[16];

  // Fuse stage 2 + stage 3 in 4-vector pairs to minimize live registers.
  addsub_avx2(btf0_c_avx2(kCospi12[62], in[0]),
              btf0_c_avx2(kCospi12[34], in[7]), &u[0], &u[8], &clamp_lo,
              &clamp_hi);
  addsub_avx2(btf0_c_avx2(-kCospi12[2], in[0]),
              btf0_c_avx2(kCospi12[30], in[7]), &u[1], &u[9], &clamp_lo,
              &clamp_hi);

  addsub_avx2(btf0_c_avx2(kCospi12[54], in[2]),
              btf0_c_avx2(kCospi12[42], in[5]), &u[2], &u[10], &clamp_lo,
              &clamp_hi);
  addsub_avx2(btf0_c_avx2(-kCospi12[10], in[2]),
              btf0_c_avx2(kCospi12[22], in[5]), &u[3], &u[11], &clamp_lo,
              &clamp_hi);

  addsub_avx2(btf0_c_avx2(kCospi12[46], in[4]),
              btf0_c_avx2(kCospi12[50], in[3]), &u[4], &u[12], &clamp_lo,
              &clamp_hi);
  addsub_avx2(btf0_c_avx2(-kCospi12[18], in[4]),
              btf0_c_avx2(kCospi12[14], in[3]), &u[5], &u[13], &clamp_lo,
              &clamp_hi);

  addsub_avx2(btf0_c_avx2(kCospi12[38], in[6]),
              btf0_c_avx2(kCospi12[58], in[1]), &u[6], &u[14], &clamp_lo,
              &clamp_hi);
  addsub_avx2(btf0_c_avx2(-kCospi12[26], in[6]),
              btf0_c_avx2(kCospi12[6], in[1]), &u[7], &u[15], &clamp_lo,
              &clamp_hi);

  iadst16_stage4_to_9_avx2(u, out, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

static void iadst16_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                         int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i u[16];

  // Fuse stage 2 + stage 3 in 4-vector pairs to keep peak YMM usage low.
  addsub_avx2(btf_c_avx2(kCospi12[2], in[15], kCospi12[62], in[0]),
              btf_c_avx2(kCospi12[34], in[7], kCospi12[30], in[8]), &u[0],
              &u[8], &clamp_lo, &clamp_hi);
  addsub_avx2(btf_c_avx2(kCospi12[62], in[15], -kCospi12[2], in[0]),
              btf_c_avx2(kCospi12[30], in[7], -kCospi12[34], in[8]), &u[1],
              &u[9], &clamp_lo, &clamp_hi);

  addsub_avx2(btf_c_avx2(kCospi12[10], in[13], kCospi12[54], in[2]),
              btf_c_avx2(kCospi12[42], in[5], kCospi12[22], in[10]), &u[2],
              &u[10], &clamp_lo, &clamp_hi);
  addsub_avx2(btf_c_avx2(kCospi12[54], in[13], -kCospi12[10], in[2]),
              btf_c_avx2(kCospi12[22], in[5], -kCospi12[42], in[10]), &u[3],
              &u[11], &clamp_lo, &clamp_hi);

  addsub_avx2(btf_c_avx2(kCospi12[18], in[11], kCospi12[46], in[4]),
              btf_c_avx2(kCospi12[50], in[3], kCospi12[14], in[12]), &u[4],
              &u[12], &clamp_lo, &clamp_hi);
  addsub_avx2(btf_c_avx2(kCospi12[46], in[11], -kCospi12[18], in[4]),
              btf_c_avx2(kCospi12[14], in[3], -kCospi12[50], in[12]), &u[5],
              &u[13], &clamp_lo, &clamp_hi);

  addsub_avx2(btf_c_avx2(kCospi12[26], in[9], kCospi12[38], in[6]),
              btf_c_avx2(kCospi12[58], in[1], kCospi12[6], in[14]), &u[6],
              &u[14], &clamp_lo, &clamp_hi);
  addsub_avx2(btf_c_avx2(kCospi12[38], in[9], -kCospi12[26], in[6]),
              btf_c_avx2(kCospi12[6], in[1], -kCospi12[58], in[14]), &u[7],
              &u[15], &clamp_lo, &clamp_hi);

  iadst16_stage4_to_9_avx2(u, out, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

// ---- Sub-tree scheduled 32-point IDCT cores ----

static inline void idct32_odd_stage6_to_8_avx2(__m256i o[16],
                                               const __m256i *clamp_lo,
                                               const __m256i *clamp_hi) {
  rot_pair_avx2(&o[2], &o[13], -kCospi12[16], kCospi12[48], kCospi12[48],
                kCospi12[16]);
  rot_pair_avx2(&o[3], &o[12], -kCospi12[16], kCospi12[48], kCospi12[48],
                kCospi12[16]);
  rot_pair_avx2(&o[4], &o[11], -kCospi12[48], -kCospi12[16], -kCospi12[16],
                kCospi12[48]);
  rot_pair_avx2(&o[5], &o[10], -kCospi12[48], -kCospi12[16], -kCospi12[16],
                kCospi12[48]);

  addsub_avx2(o[0], o[7], &o[0], &o[7], clamp_lo, clamp_hi);
  addsub_avx2(o[1], o[6], &o[1], &o[6], clamp_lo, clamp_hi);
  addsub_avx2(o[2], o[5], &o[2], &o[5], clamp_lo, clamp_hi);
  addsub_avx2(o[3], o[4], &o[3], &o[4], clamp_lo, clamp_hi);
  addsub_avx2(o[15], o[8], &o[15], &o[8], clamp_lo, clamp_hi);
  addsub_avx2(o[14], o[9], &o[14], &o[9], clamp_lo, clamp_hi);
  addsub_avx2(o[13], o[10], &o[13], &o[10], clamp_lo, clamp_hi);
  addsub_avx2(o[12], o[11], &o[12], &o[11], clamp_lo, clamp_hi);

  rot_c32_avx2(&o[4], &o[11]);
  rot_c32_avx2(&o[5], &o[10]);
  rot_c32_avx2(&o[6], &o[9]);
  rot_c32_avx2(&o[7], &o[8]);
}

static inline void idct32_odd_stage4_to_8_avx2(__m256i o[16],
                                               const __m256i *clamp_lo,
                                               const __m256i *clamp_hi) {
  rot_pair_avx2(&o[1], &o[14], -kCospi12[8], kCospi12[56], kCospi12[56],
                kCospi12[8]);
  rot_pair_avx2(&o[2], &o[13], -kCospi12[56], -kCospi12[8], -kCospi12[8],
                kCospi12[56]);
  rot_pair_avx2(&o[5], &o[10], -kCospi12[40], kCospi12[24], kCospi12[24],
                kCospi12[40]);
  rot_pair_avx2(&o[6], &o[9], -kCospi12[24], -kCospi12[40], -kCospi12[40],
                kCospi12[24]);

  addsub_avx2(o[0], o[3], &o[0], &o[3], clamp_lo, clamp_hi);
  addsub_avx2(o[1], o[2], &o[1], &o[2], clamp_lo, clamp_hi);
  addsub_avx2(o[7], o[4], &o[7], &o[4], clamp_lo, clamp_hi);
  addsub_avx2(o[6], o[5], &o[6], &o[5], clamp_lo, clamp_hi);
  addsub_avx2(o[8], o[11], &o[8], &o[11], clamp_lo, clamp_hi);
  addsub_avx2(o[9], o[10], &o[9], &o[10], clamp_lo, clamp_hi);
  addsub_avx2(o[15], o[12], &o[15], &o[12], clamp_lo, clamp_hi);
  addsub_avx2(o[14], o[13], &o[14], &o[13], clamp_lo, clamp_hi);

  idct32_odd_stage6_to_8_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct32_odd_full_avx2(const __m256i *in, __m256i o[16],
                                        int step, const __m256i *clamp_lo,
                                        const __m256i *clamp_hi) {
  // Fuse stage 2 + stage 3 in 4-input groups.
  {
    const __m256i a0 =
        btf_c_avx2(kCospi12[62], in[1 * step], -kCospi12[2], in[31 * step]);
    const __m256i a15 =
        btf_c_avx2(kCospi12[2], in[1 * step], kCospi12[62], in[31 * step]);
    const __m256i a1 =
        btf_c_avx2(kCospi12[30], in[17 * step], -kCospi12[34], in[15 * step]);
    const __m256i a14 =
        btf_c_avx2(kCospi12[34], in[17 * step], kCospi12[30], in[15 * step]);
    addsub_avx2(a0, a1, &o[0], &o[1], clamp_lo, clamp_hi);
    addsub_avx2(a15, a14, &o[15], &o[14], clamp_lo, clamp_hi);
  }
  {
    const __m256i a2 =
        btf_c_avx2(kCospi12[46], in[9 * step], -kCospi12[18], in[23 * step]);
    const __m256i a13 =
        btf_c_avx2(kCospi12[18], in[9 * step], kCospi12[46], in[23 * step]);
    const __m256i a3 =
        btf_c_avx2(kCospi12[14], in[25 * step], -kCospi12[50], in[7 * step]);
    const __m256i a12 =
        btf_c_avx2(kCospi12[50], in[25 * step], kCospi12[14], in[7 * step]);
    addsub_avx2(a3, a2, &o[3], &o[2], clamp_lo, clamp_hi);
    addsub_avx2(a12, a13, &o[12], &o[13], clamp_lo, clamp_hi);
  }
  {
    const __m256i a4 =
        btf_c_avx2(kCospi12[54], in[5 * step], -kCospi12[10], in[27 * step]);
    const __m256i a11 =
        btf_c_avx2(kCospi12[10], in[5 * step], kCospi12[54], in[27 * step]);
    const __m256i a5 =
        btf_c_avx2(kCospi12[22], in[21 * step], -kCospi12[42], in[11 * step]);
    const __m256i a10 =
        btf_c_avx2(kCospi12[42], in[21 * step], kCospi12[22], in[11 * step]);
    addsub_avx2(a4, a5, &o[4], &o[5], clamp_lo, clamp_hi);
    addsub_avx2(a11, a10, &o[11], &o[10], clamp_lo, clamp_hi);
  }
  {
    const __m256i a6 =
        btf_c_avx2(kCospi12[38], in[13 * step], -kCospi12[26], in[19 * step]);
    const __m256i a9 =
        btf_c_avx2(kCospi12[26], in[13 * step], kCospi12[38], in[19 * step]);
    const __m256i a7 =
        btf_c_avx2(kCospi12[6], in[29 * step], -kCospi12[58], in[3 * step]);
    const __m256i a8 =
        btf_c_avx2(kCospi12[58], in[29 * step], kCospi12[6], in[3 * step]);
    addsub_avx2(a7, a6, &o[7], &o[6], clamp_lo, clamp_hi);
    addsub_avx2(a8, a9, &o[8], &o[9], clamp_lo, clamp_hi);
  }
  idct32_odd_stage4_to_8_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct32_odd_low16_avx2(const __m256i *in, __m256i o[16],
                                         int step, const __m256i *clamp_lo,
                                         const __m256i *clamp_hi) {
  {
    const __m256i a0 = btf0_c_avx2(kCospi12[62], in[1 * step]);
    const __m256i a15 = btf0_c_avx2(kCospi12[2], in[1 * step]);
    const __m256i a1 = btf0_c_avx2(-kCospi12[34], in[15 * step]);
    const __m256i a14 = btf0_c_avx2(kCospi12[30], in[15 * step]);
    addsub_avx2(a0, a1, &o[0], &o[1], clamp_lo, clamp_hi);
    addsub_avx2(a15, a14, &o[15], &o[14], clamp_lo, clamp_hi);
  }
  {
    const __m256i a2 = btf0_c_avx2(kCospi12[46], in[9 * step]);
    const __m256i a13 = btf0_c_avx2(kCospi12[18], in[9 * step]);
    const __m256i a3 = btf0_c_avx2(-kCospi12[50], in[7 * step]);
    const __m256i a12 = btf0_c_avx2(kCospi12[14], in[7 * step]);
    addsub_avx2(a3, a2, &o[3], &o[2], clamp_lo, clamp_hi);
    addsub_avx2(a12, a13, &o[12], &o[13], clamp_lo, clamp_hi);
  }
  {
    const __m256i a4 = btf0_c_avx2(kCospi12[54], in[5 * step]);
    const __m256i a11 = btf0_c_avx2(kCospi12[10], in[5 * step]);
    const __m256i a5 = btf0_c_avx2(-kCospi12[42], in[11 * step]);
    const __m256i a10 = btf0_c_avx2(kCospi12[22], in[11 * step]);
    addsub_avx2(a4, a5, &o[4], &o[5], clamp_lo, clamp_hi);
    addsub_avx2(a11, a10, &o[11], &o[10], clamp_lo, clamp_hi);
  }
  {
    const __m256i a6 = btf0_c_avx2(kCospi12[38], in[13 * step]);
    const __m256i a9 = btf0_c_avx2(kCospi12[26], in[13 * step]);
    const __m256i a7 = btf0_c_avx2(-kCospi12[58], in[3 * step]);
    const __m256i a8 = btf0_c_avx2(kCospi12[6], in[3 * step]);
    addsub_avx2(a7, a6, &o[7], &o[6], clamp_lo, clamp_hi);
    addsub_avx2(a8, a9, &o[8], &o[9], clamp_lo, clamp_hi);
  }
  idct32_odd_stage4_to_8_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct32_odd_low8_avx2(const __m256i *in, __m256i o[16],
                                        int step, const __m256i *clamp_lo,
                                        const __m256i *clamp_hi) {
  o[0] = btf0_c_avx2(kCospi12[62], in[1 * step]);
  o[1] = o[0];
  o[15] = btf0_c_avx2(kCospi12[2], in[1 * step]);
  o[14] = o[15];
  o[3] = btf0_c_avx2(-kCospi12[50], in[7 * step]);
  o[2] = o[3];
  o[12] = btf0_c_avx2(kCospi12[14], in[7 * step]);
  o[13] = o[12];
  o[4] = btf0_c_avx2(kCospi12[54], in[5 * step]);
  o[5] = o[4];
  o[11] = btf0_c_avx2(kCospi12[10], in[5 * step]);
  o[10] = o[11];
  o[7] = btf0_c_avx2(-kCospi12[58], in[3 * step]);
  o[6] = o[7];
  o[8] = btf0_c_avx2(kCospi12[6], in[3 * step]);
  o[9] = o[8];
  idct32_odd_stage4_to_8_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct32_odd_low4_avx2(const __m256i *in, __m256i o[16],
                                        int step, const __m256i *clamp_lo,
                                        const __m256i *clamp_hi) {
  const __m256i a0 = btf0_c_avx2(kCospi12[62], in[1 * step]);
  const __m256i a15 = btf0_c_avx2(kCospi12[2], in[1 * step]);
  const __m256i a7 = btf0_c_avx2(-kCospi12[58], in[3 * step]);
  const __m256i a8 = btf0_c_avx2(kCospi12[6], in[3 * step]);
  __m256i b1 = a0;
  __m256i b14 = a15;
  rot_pair_avx2(&b1, &b14, -kCospi12[8], kCospi12[56], kCospi12[56],
                kCospi12[8]);
  __m256i b6 = a7;
  __m256i b9 = a8;
  rot_pair_avx2(&b6, &b9, -kCospi12[24], -kCospi12[40], -kCospi12[40],
                kCospi12[24]);
  o[0] = a0;
  o[3] = a0;
  o[1] = b1;
  o[2] = b1;
  o[4] = a7;
  o[7] = a7;
  o[5] = b6;
  o[6] = b6;
  o[8] = a8;
  o[11] = a8;
  o[9] = b9;
  o[10] = b9;
  o[12] = a15;
  o[15] = a15;
  o[13] = b14;
  o[14] = b14;
  idct32_odd_stage6_to_8_avx2(o, clamp_lo, clamp_hi);
}

static inline void idct32_low16_core_avx2(const __m256i *in, __m256i *out,
                                          int step, const __m256i *clamp_lo,
                                          const __m256i *clamp_hi) {
  __m256i e[16], o[16];
  idct16_low8_core_avx2(in, e, 2 * step, clamp_lo, clamp_hi);
  idct32_odd_low16_avx2(in, o, step, clamp_lo, clamp_hi);
  for (int i = 0; i < 16; ++i) {
    addsub_avx2(e[i], o[15 - i], &out[i], &out[31 - i], clamp_lo, clamp_hi);
  }
}

static inline void idct32_low8_core_avx2(const __m256i *in, __m256i *out,
                                         int step, const __m256i *clamp_lo,
                                         const __m256i *clamp_hi) {
  __m256i e[16], o[16];
  idct16_low4_core_avx2(in, e, 2 * step, clamp_lo, clamp_hi);
  idct32_odd_low8_avx2(in, o, step, clamp_lo, clamp_hi);
  for (int i = 0; i < 16; ++i) {
    addsub_avx2(e[i], o[15 - i], &out[i], &out[31 - i], clamp_lo, clamp_hi);
  }
}

static inline void idct32_low4_core_avx2(const __m256i *in, __m256i *out,
                                         int step, const __m256i *clamp_lo,
                                         const __m256i *clamp_hi) {
  __m256i e[16], o[16];
  idct16_low2_core_avx2(in, e, 2 * step, clamp_lo, clamp_hi);
  idct32_odd_low4_avx2(in, o, step, clamp_lo, clamp_hi);
  for (int i = 0; i < 16; ++i) {
    addsub_avx2(e[i], o[15 - i], &out[i], &out[31 - i], clamp_lo, clamp_hi);
  }
}

static void idct32_low1_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                             int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i x = btf0_c_avx2(kCospi12[32], in[0]);
  if (!do_cols) {
    const int log_range_out = get_log_range_out(bd);
    const __m256i offset = _mm256_set1_epi32((1 << out_shift) >> 1);
    clamp_lo = _mm256_set1_epi32(-(1 << (log_range_out - 1)));
    clamp_hi = _mm256_set1_epi32((1 << (log_range_out - 1)) - 1);
    x = _mm256_sra_epi32(_mm256_add_epi32(x, offset),
                         _mm_cvtsi32_si128(out_shift));
  }
  x = _mm256_min_epi32(_mm256_max_epi32(x, clamp_lo), clamp_hi);
  for (int i = 0; i < 32; ++i) out[i] = x;
}

static void idct32_low8_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                             int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i e[16], o[16];
  idct16_low4_core_avx2(in, e, 2, &clamp_lo, &clamp_hi);
  idct32_odd_low8_avx2(in, o, 1, &clamp_lo, &clamp_hi);
  highbd_final_addsub_avx2(e, o, out, 16, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

static void idct32_low16_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                              int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i e[16], o[16];
  idct16_low8_core_avx2(in, e, 2, &clamp_lo, &clamp_hi);
  idct32_odd_low16_avx2(in, o, 1, &clamp_lo, &clamp_hi);
  highbd_final_addsub_avx2(e, o, out, 16, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

static void idct32_avx2(__m256i *in, __m256i *out, int bit, int do_cols, int bd,
                        int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i e[16], o[16];
  idct16_core_avx2(in, e, 2, &clamp_lo, &clamp_hi);
  idct32_odd_full_avx2(in, o, 1, &clamp_lo, &clamp_hi);
  highbd_final_addsub_avx2(e, o, out, 16, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

// ---- Sub-tree scheduled 64-point IDCT cores ----

static inline void idct64_odd_stage6_to_10_avx2(__m256i o[32],
                                                const __m256i *clamp_lo,
                                                const __m256i *clamp_hi) {
  // Stage 6
  rot_pair_avx2(&o[2], &o[29], -kCospi12[8], kCospi12[56], kCospi12[56],
                kCospi12[8]);
  rot_pair_avx2(&o[3], &o[28], -kCospi12[8], kCospi12[56], kCospi12[56],
                kCospi12[8]);
  rot_pair_avx2(&o[4], &o[27], -kCospi12[56], -kCospi12[8], -kCospi12[8],
                kCospi12[56]);
  rot_pair_avx2(&o[5], &o[26], -kCospi12[56], -kCospi12[8], -kCospi12[8],
                kCospi12[56]);
  rot_pair_avx2(&o[10], &o[21], -kCospi12[40], kCospi12[24], kCospi12[24],
                kCospi12[40]);
  rot_pair_avx2(&o[11], &o[20], -kCospi12[40], kCospi12[24], kCospi12[24],
                kCospi12[40]);
  rot_pair_avx2(&o[12], &o[19], -kCospi12[24], -kCospi12[40], -kCospi12[40],
                kCospi12[24]);
  rot_pair_avx2(&o[13], &o[18], -kCospi12[24], -kCospi12[40], -kCospi12[40],
                kCospi12[24]);

  // Stage 7
  for (int i = 0; i < 32; i += 16) {
    for (int j = i; j < i + 4; ++j) {
      addsub_avx2(o[j], o[j ^ 7], &o[j], &o[j ^ 7], clamp_lo, clamp_hi);
      addsub_avx2(o[j ^ 15], o[j ^ 8], &o[j ^ 15], &o[j ^ 8], clamp_lo,
                  clamp_hi);
    }
  }

  // Stage 8
  for (int i = 4; i < 8; ++i) {
    rot_pair_avx2(&o[i], &o[31 - i], -kCospi12[16], kCospi12[48], kCospi12[48],
                  kCospi12[16]);
  }
  for (int i = 8; i < 12; ++i) {
    rot_pair_avx2(&o[i], &o[31 - i], -kCospi12[48], -kCospi12[16],
                  -kCospi12[16], kCospi12[48]);
  }

  // Stage 9
  for (int i = 0; i < 8; ++i) {
    addsub_avx2(o[i], o[i ^ 15], &o[i], &o[i ^ 15], clamp_lo, clamp_hi);
  }
  for (int i = 16; i < 24; ++i) {
    addsub_avx2(o[i ^ 15], o[i], &o[i ^ 15], &o[i], clamp_lo, clamp_hi);
  }

  // Stage 10
  for (int i = 8; i < 16; ++i) {
    rot_c32_avx2(&o[i], &o[31 - i]);
  }
}

static inline void idct64_odd_stage4_to_10_avx2(__m256i o[32],
                                                const __m256i *clamp_lo,
                                                const __m256i *clamp_hi) {
  // Stage 4
  rot_pair_avx2(&o[1], &o[30], -kCospi12[4], kCospi12[60], kCospi12[60],
                kCospi12[4]);
  rot_pair_avx2(&o[2], &o[29], -kCospi12[60], -kCospi12[4], -kCospi12[4],
                kCospi12[60]);
  rot_pair_avx2(&o[5], &o[26], -kCospi12[36], kCospi12[28], kCospi12[28],
                kCospi12[36]);
  rot_pair_avx2(&o[6], &o[25], -kCospi12[28], -kCospi12[36], -kCospi12[36],
                kCospi12[28]);
  rot_pair_avx2(&o[9], &o[22], -kCospi12[20], kCospi12[44], kCospi12[44],
                kCospi12[20]);
  rot_pair_avx2(&o[10], &o[21], -kCospi12[44], -kCospi12[20], -kCospi12[20],
                kCospi12[44]);
  rot_pair_avx2(&o[13], &o[18], -kCospi12[52], kCospi12[12], kCospi12[12],
                kCospi12[52]);
  rot_pair_avx2(&o[14], &o[17], -kCospi12[12], -kCospi12[52], -kCospi12[52],
                kCospi12[12]);

  // Stage 5
  for (int i = 0; i < 32; i += 8) {
    addsub_avx2(o[i + 0], o[i + 3], &o[i + 0], &o[i + 3], clamp_lo, clamp_hi);
    addsub_avx2(o[i + 1], o[i + 2], &o[i + 1], &o[i + 2], clamp_lo, clamp_hi);
    addsub_avx2(o[i + 7], o[i + 4], &o[i + 7], &o[i + 4], clamp_lo, clamp_hi);
    addsub_avx2(o[i + 6], o[i + 5], &o[i + 6], &o[i + 5], clamp_lo, clamp_hi);
  }

  idct64_odd_stage6_to_10_avx2(o, clamp_lo, clamp_hi);
}

static void idct64_low1_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                             int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i x = btf0_c_avx2(kCospi12[32], in[0]);
  if (!do_cols) {
    const int log_range_out = get_log_range_out(bd);
    clamp_lo = _mm256_set1_epi32(-(1 << (log_range_out - 1)));
    clamp_hi = _mm256_set1_epi32((1 << (log_range_out - 1)) - 1);
    if (out_shift != 0) {
      const __m256i offset = _mm256_set1_epi32((1 << out_shift) >> 1);
      x = _mm256_sra_epi32(_mm256_add_epi32(x, offset),
                           _mm_cvtsi32_si128(out_shift));
    }
  }
  x = _mm256_min_epi32(_mm256_max_epi32(x, clamp_lo), clamp_hi);
  for (int i = 0; i < 64; ++i) out[i] = x;
}

static void idct64_low8_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                             int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i e[32], o[32];

  idct32_low4_core_avx2(in, e, 2, &clamp_lo, &clamp_hi);

  // Odd 32-pt sub-tree (only in[1], in[3], in[5], in[7] are non-zero).
  const __m256i a0 = btf0_c_avx2(kCospi12[63], in[1]);
  const __m256i a31 = btf0_c_avx2(kCospi12[1], in[1]);
  const __m256i a7 = btf0_c_avx2(-kCospi12[57], in[7]);
  const __m256i a24 = btf0_c_avx2(kCospi12[7], in[7]);
  const __m256i a8 = btf0_c_avx2(kCospi12[59], in[5]);
  const __m256i a23 = btf0_c_avx2(kCospi12[5], in[5]);
  const __m256i a15 = btf0_c_avx2(-kCospi12[61], in[3]);
  const __m256i a16 = btf0_c_avx2(kCospi12[3], in[3]);

  __m256i b1 = a0, b30 = a31;
  rot_pair_avx2(&b1, &b30, -kCospi12[4], kCospi12[60], kCospi12[60],
                kCospi12[4]);
  __m256i b6 = a7, b25 = a24;
  rot_pair_avx2(&b6, &b25, -kCospi12[28], -kCospi12[36], -kCospi12[36],
                kCospi12[28]);
  __m256i b9 = a8, b22 = a23;
  rot_pair_avx2(&b9, &b22, -kCospi12[20], kCospi12[44], kCospi12[44],
                kCospi12[20]);
  __m256i b14 = a15, b17 = a16;
  rot_pair_avx2(&b14, &b17, -kCospi12[12], -kCospi12[52], -kCospi12[52],
                kCospi12[12]);

  o[0] = a0;
  o[3] = a0;
  o[1] = b1;
  o[2] = b1;
  o[4] = a7;
  o[7] = a7;
  o[5] = b6;
  o[6] = b6;
  o[8] = a8;
  o[11] = a8;
  o[9] = b9;
  o[10] = b9;
  o[12] = a15;
  o[15] = a15;
  o[13] = b14;
  o[14] = b14;
  o[16] = a16;
  o[19] = a16;
  o[17] = b17;
  o[18] = b17;
  o[20] = a23;
  o[23] = a23;
  o[21] = b22;
  o[22] = b22;
  o[24] = a24;
  o[27] = a24;
  o[25] = b25;
  o[26] = b25;
  o[28] = a31;
  o[31] = a31;
  o[29] = b30;
  o[30] = b30;

  idct64_odd_stage6_to_10_avx2(o, &clamp_lo, &clamp_hi);
  highbd_final_addsub_avx2(e, o, out, 32, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

static void idct64_low16_avx2(__m256i *in, __m256i *out, int bit, int do_cols,
                              int bd, int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i e[32], o[32];

  idct32_low8_core_avx2(in, e, 2, &clamp_lo, &clamp_hi);

  // Odd 32-pt sub-tree (in[1,3,5,7,9,11,13,15] are non-zero).
  o[0] = btf0_c_avx2(kCospi12[63], in[1]);
  o[1] = o[0];
  o[31] = btf0_c_avx2(kCospi12[1], in[1]);
  o[30] = o[31];
  o[3] = btf0_c_avx2(-kCospi12[49], in[15]);
  o[2] = o[3];
  o[28] = btf0_c_avx2(kCospi12[15], in[15]);
  o[29] = o[28];
  o[4] = btf0_c_avx2(kCospi12[55], in[9]);
  o[5] = o[4];
  o[27] = btf0_c_avx2(kCospi12[9], in[9]);
  o[26] = o[27];
  o[7] = btf0_c_avx2(-kCospi12[57], in[7]);
  o[6] = o[7];
  o[24] = btf0_c_avx2(kCospi12[7], in[7]);
  o[25] = o[24];
  o[8] = btf0_c_avx2(kCospi12[59], in[5]);
  o[9] = o[8];
  o[23] = btf0_c_avx2(kCospi12[5], in[5]);
  o[22] = o[23];
  o[11] = btf0_c_avx2(-kCospi12[53], in[11]);
  o[10] = o[11];
  o[20] = btf0_c_avx2(kCospi12[11], in[11]);
  o[21] = o[20];
  o[12] = btf0_c_avx2(kCospi12[51], in[13]);
  o[13] = o[12];
  o[19] = btf0_c_avx2(kCospi12[13], in[13]);
  o[18] = o[19];
  o[15] = btf0_c_avx2(-kCospi12[61], in[3]);
  o[14] = o[15];
  o[16] = btf0_c_avx2(kCospi12[3], in[3]);
  o[17] = o[16];

  idct64_odd_stage4_to_10_avx2(o, &clamp_lo, &clamp_hi);
  highbd_final_addsub_avx2(e, o, out, 32, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

static void idct64_avx2(__m256i *in, __m256i *out, int bit, int do_cols, int bd,
                        int out_shift) {
  assert(bit == INV_COS_BIT);
  (void)bit;
  const int log_range = get_log_range(bd, do_cols);
  const __m256i clamp_lo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i clamp_hi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i e[32], o[32];

  idct32_low16_core_avx2(in, e, 2, &clamp_lo, &clamp_hi);

  // Odd 32-pt sub-tree: fuse stage 2 + stage 3 in 2-input groups.
  {
    const __m256i a0 = btf0_c_avx2(kCospi12[63], in[1]);
    const __m256i a31 = btf0_c_avx2(kCospi12[1], in[1]);
    const __m256i a1 = btf0_c_avx2(-kCospi12[33], in[31]);
    const __m256i a30 = btf0_c_avx2(kCospi12[31], in[31]);
    addsub_avx2(a0, a1, &o[0], &o[1], &clamp_lo, &clamp_hi);
    addsub_avx2(a31, a30, &o[31], &o[30], &clamp_lo, &clamp_hi);
  }
  {
    const __m256i a2 = btf0_c_avx2(kCospi12[47], in[17]);
    const __m256i a29 = btf0_c_avx2(kCospi12[17], in[17]);
    const __m256i a3 = btf0_c_avx2(-kCospi12[49], in[15]);
    const __m256i a28 = btf0_c_avx2(kCospi12[15], in[15]);
    addsub_avx2(a3, a2, &o[3], &o[2], &clamp_lo, &clamp_hi);
    addsub_avx2(a28, a29, &o[28], &o[29], &clamp_lo, &clamp_hi);
  }
  {
    const __m256i a4 = btf0_c_avx2(kCospi12[55], in[9]);
    const __m256i a27 = btf0_c_avx2(kCospi12[9], in[9]);
    const __m256i a5 = btf0_c_avx2(-kCospi12[41], in[23]);
    const __m256i a26 = btf0_c_avx2(kCospi12[23], in[23]);
    addsub_avx2(a4, a5, &o[4], &o[5], &clamp_lo, &clamp_hi);
    addsub_avx2(a27, a26, &o[27], &o[26], &clamp_lo, &clamp_hi);
  }
  {
    const __m256i a6 = btf0_c_avx2(kCospi12[39], in[25]);
    const __m256i a25 = btf0_c_avx2(kCospi12[25], in[25]);
    const __m256i a7 = btf0_c_avx2(-kCospi12[57], in[7]);
    const __m256i a24 = btf0_c_avx2(kCospi12[7], in[7]);
    addsub_avx2(a7, a6, &o[7], &o[6], &clamp_lo, &clamp_hi);
    addsub_avx2(a24, a25, &o[24], &o[25], &clamp_lo, &clamp_hi);
  }
  {
    const __m256i a8 = btf0_c_avx2(kCospi12[59], in[5]);
    const __m256i a23 = btf0_c_avx2(kCospi12[5], in[5]);
    const __m256i a9 = btf0_c_avx2(-kCospi12[37], in[27]);
    const __m256i a22 = btf0_c_avx2(kCospi12[27], in[27]);
    addsub_avx2(a8, a9, &o[8], &o[9], &clamp_lo, &clamp_hi);
    addsub_avx2(a23, a22, &o[23], &o[22], &clamp_lo, &clamp_hi);
  }
  {
    const __m256i a10 = btf0_c_avx2(kCospi12[43], in[21]);
    const __m256i a21 = btf0_c_avx2(kCospi12[21], in[21]);
    const __m256i a11 = btf0_c_avx2(-kCospi12[53], in[11]);
    const __m256i a20 = btf0_c_avx2(kCospi12[11], in[11]);
    addsub_avx2(a11, a10, &o[11], &o[10], &clamp_lo, &clamp_hi);
    addsub_avx2(a20, a21, &o[20], &o[21], &clamp_lo, &clamp_hi);
  }
  {
    const __m256i a12 = btf0_c_avx2(kCospi12[51], in[13]);
    const __m256i a19 = btf0_c_avx2(kCospi12[13], in[13]);
    const __m256i a13 = btf0_c_avx2(-kCospi12[45], in[19]);
    const __m256i a18 = btf0_c_avx2(kCospi12[19], in[19]);
    addsub_avx2(a12, a13, &o[12], &o[13], &clamp_lo, &clamp_hi);
    addsub_avx2(a19, a18, &o[19], &o[18], &clamp_lo, &clamp_hi);
  }
  {
    const __m256i a14 = btf0_c_avx2(kCospi12[35], in[29]);
    const __m256i a17 = btf0_c_avx2(kCospi12[29], in[29]);
    const __m256i a15 = btf0_c_avx2(-kCospi12[61], in[3]);
    const __m256i a16 = btf0_c_avx2(kCospi12[3], in[3]);
    addsub_avx2(a15, a14, &o[15], &o[14], &clamp_lo, &clamp_hi);
    addsub_avx2(a16, a17, &o[16], &o[17], &clamp_lo, &clamp_hi);
  }

  idct64_odd_stage4_to_10_avx2(o, &clamp_lo, &clamp_hi);
  highbd_final_addsub_avx2(e, o, out, 32, do_cols, bd, out_shift, &clamp_lo,
                           &clamp_hi);
}

typedef void (*transform_1d_avx2)(__m256i *in, __m256i *out, int bit,
                                  int do_cols, int bd, int out_shift);

static const transform_1d_avx2
    highbd_txfm_all_1d_zeros_w8_arr[TX_SIZES][ITX_TYPES_1D][4] = {
      {
          { NULL, NULL, NULL, NULL },
          { NULL, NULL, NULL, NULL },
          { NULL, NULL, NULL, NULL },
      },
      {
          { idct8x8_low1_avx2, idct8x8_avx2, NULL, NULL },
          { iadst8x8_low1_avx2, iadst8x8_avx2, NULL, NULL },
          { NULL, NULL, NULL, NULL },
      },
      {
          { idct16_low1_avx2, idct16_low8_avx2, idct16_avx2, NULL },
          { iadst16_low1_avx2, iadst16_low8_avx2, iadst16_avx2, NULL },
          { NULL, NULL, NULL, NULL },
      },
      { { idct32_low1_avx2, idct32_low8_avx2, idct32_low16_avx2, idct32_avx2 },
        { NULL, NULL, NULL, NULL },
        { NULL, NULL, NULL, NULL } },
      { { idct64_low1_avx2, idct64_low8_avx2, idct64_low16_avx2, idct64_avx2 },
        { NULL, NULL, NULL, NULL },
        { NULL, NULL, NULL, NULL } }
    };

// ---- Small block (4x4, 4x8, 8x4, 8x8) specialized AVX2 paths ----

// Exact ((int64_t)u + 2048) >> 12 without int32 overflow: ((u >> 11) + 1) >> 1.
static inline __m128i round_shift12_no_ovf_128_avx2(const __m128i u) {
  const __m128i one = _mm_set1_epi32(1);
  return _mm_srai_epi32(_mm_add_epi32(_mm_srai_epi32(u, 11), one), 1);
}

static inline __m256i round_shift12_no_ovf_256_avx2(const __m256i u) {
  const __m256i one = _mm256_set1_epi32(1);
  return _mm256_srai_epi32(_mm256_add_epi32(_mm256_srai_epi32(u, 11), one), 1);
}

static inline __m128i btf_c_128_avx2(int32_t w0, __m128i n0, int32_t w1,
                                     __m128i n1) {
  const __m128i rnd = _mm_set1_epi32(1 << (INV_COS_BIT - 1));
  const __m128i x = _mm_mullo_epi32(_mm_set1_epi32(w0), n0);
  const __m128i y = _mm_mullo_epi32(_mm_set1_epi32(w1), n1);
  return _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(x, y), rnd), INV_COS_BIT);
}

static inline void addsub_128_avx2(__m128i in0, __m128i in1, __m128i *out0,
                                   __m128i *out1, const __m128i *clo,
                                   const __m128i *chi) {
  *out0 = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(in0, in1), *clo), *chi);
  *out1 = _mm_min_epi32(_mm_max_epi32(_mm_sub_epi32(in0, in1), *clo), *chi);
}

static inline void highbd_idct4_128_avx2(__m128i x[4], int do_cols, int bd) {
  const __m128i c32 = _mm_set1_epi32(kCospi12[32]);
  const __m128i rnd = _mm_set1_epi32(1 << (INV_COS_BIT - 1));
  const int log_range = do_cols ? get_log_range(bd, 1) : get_log_range_out(bd);
  const __m128i clo = _mm_set1_epi32(-(1 << (log_range - 1)));
  const __m128i chi = _mm_set1_epi32((1 << (log_range - 1)) - 1);

  const __m128i m0 = _mm_mullo_epi32(x[0], c32);
  const __m128i m2 = _mm_mullo_epi32(x[2], c32);
  const __m128i v0 =
      _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(m0, m2), rnd), INV_COS_BIT);
  const __m128i v1 =
      _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(m0, m2), rnd), INV_COS_BIT);
  const __m128i v2 = btf_c_128_avx2(kCospi12[48], x[1], -kCospi12[16], x[3]);
  const __m128i v3 = btf_c_128_avx2(kCospi12[16], x[1], kCospi12[48], x[3]);

  addsub_128_avx2(v0, v3, &x[0], &x[3], &clo, &chi);
  addsub_128_avx2(v1, v2, &x[1], &x[2], &clo, &chi);
}

// Both column-pass (|x| <= 2^(bd+5)) and spec-conformant AV1 row-pass inputs
// (stage_range + INV_COS_BIT <= 32, |x| <= 2^(bd+7)) stay within int32_t
// under _mm_mullo_epi32 with |kSinpi12| <= 3803.
static inline void highbd_iadst4_128_avx2(__m128i x[4], int do_cols, int bd) {
  const __m128i s1 = _mm_set1_epi32(kSinpi12[1]);
  const __m128i s2 = _mm_set1_epi32(kSinpi12[2]);
  const __m128i s3 = _mm_set1_epi32(kSinpi12[3]);
  const __m128i s4 = _mm_set1_epi32(kSinpi12[4]);
  const __m128i x0 = x[0];
  const __m128i x1 = x[1];
  const __m128i x2 = x[2];
  const __m128i x3 = x[3];

  const __m128i a0 = _mm_add_epi32(
      _mm_add_epi32(_mm_mullo_epi32(x0, s1), _mm_mullo_epi32(x2, s4)),
      _mm_mullo_epi32(x3, s2));
  const __m128i a1 = _mm_sub_epi32(
      _mm_sub_epi32(_mm_mullo_epi32(x0, s2), _mm_mullo_epi32(x2, s1)),
      _mm_mullo_epi32(x3, s4));
  const __m128i a3 = _mm_mullo_epi32(x1, s3);
  const __m128i a2 =
      _mm_mullo_epi32(_mm_add_epi32(_mm_sub_epi32(x0, x2), x3), s3);

  __m128i u0 = round_shift12_no_ovf_128_avx2(_mm_add_epi32(a0, a3));
  __m128i u1 = round_shift12_no_ovf_128_avx2(_mm_add_epi32(a1, a3));
  __m128i u2 = round_shift12_no_ovf_128_avx2(a2);
  __m128i u3 =
      round_shift12_no_ovf_128_avx2(_mm_sub_epi32(_mm_add_epi32(a0, a1), a3));

  if (!do_cols) {
    const int log_range = get_log_range_out(bd);
    const __m128i clo = _mm_set1_epi32(-(1 << (log_range - 1)));
    const __m128i chi = _mm_set1_epi32((1 << (log_range - 1)) - 1);
    u0 = _mm_min_epi32(_mm_max_epi32(u0, clo), chi);
    u1 = _mm_min_epi32(_mm_max_epi32(u1, clo), chi);
    u2 = _mm_min_epi32(_mm_max_epi32(u2, clo), chi);
    u3 = _mm_min_epi32(_mm_max_epi32(u3, clo), chi);
  }
  x[0] = u0;
  x[1] = u1;
  x[2] = u2;
  x[3] = u3;
}

static inline void highbd_idct4_256_avx2(__m256i x[4], int do_cols, int bd) {
  const int log_range = do_cols ? get_log_range(bd, 1) : get_log_range_out(bd);
  const __m256i clo = _mm256_set1_epi32(-(1 << (log_range - 1)));
  const __m256i chi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
  __m256i v0 = x[0];
  __m256i v1 = x[2];
  rot_c32_adst_avx2(&v0, &v1);
  const __m256i v2 = btf_c_avx2(kCospi12[48], x[1], -kCospi12[16], x[3]);
  const __m256i v3 = btf_c_avx2(kCospi12[16], x[1], kCospi12[48], x[3]);
  addsub_avx2(v0, v3, &x[0], &x[3], &clo, &chi);
  addsub_avx2(v1, v2, &x[1], &x[2], &clo, &chi);
}

// Both column-pass (|x| <= 2^(bd+5)) and spec-conformant AV1 row-pass inputs
// (stage_range + INV_COS_BIT <= 32, |x| <= 2^(bd+7)) stay within int32_t
// under _mm256_mullo_epi32 with |kSinpi12| <= 3803.
static inline void highbd_iadst4_256_avx2(__m256i x[4], int do_cols, int bd) {
  const __m256i s1 = _mm256_set1_epi32(kSinpi12[1]);
  const __m256i s2 = _mm256_set1_epi32(kSinpi12[2]);
  const __m256i s3 = _mm256_set1_epi32(kSinpi12[3]);
  const __m256i s4 = _mm256_set1_epi32(kSinpi12[4]);
  const __m256i x0 = x[0];
  const __m256i x1 = x[1];
  const __m256i x2 = x[2];
  const __m256i x3 = x[3];

  const __m256i a0 = _mm256_add_epi32(
      _mm256_add_epi32(_mm256_mullo_epi32(x0, s1), _mm256_mullo_epi32(x2, s4)),
      _mm256_mullo_epi32(x3, s2));
  const __m256i a1 = _mm256_sub_epi32(
      _mm256_sub_epi32(_mm256_mullo_epi32(x0, s2), _mm256_mullo_epi32(x2, s1)),
      _mm256_mullo_epi32(x3, s4));
  const __m256i a3 = _mm256_mullo_epi32(x1, s3);
  const __m256i a2 =
      _mm256_mullo_epi32(_mm256_add_epi32(_mm256_sub_epi32(x0, x2), x3), s3);

  __m256i u0 = round_shift12_no_ovf_256_avx2(_mm256_add_epi32(a0, a3));
  __m256i u1 = round_shift12_no_ovf_256_avx2(_mm256_add_epi32(a1, a3));
  __m256i u2 = round_shift12_no_ovf_256_avx2(a2);
  __m256i u3 = round_shift12_no_ovf_256_avx2(
      _mm256_sub_epi32(_mm256_add_epi32(a0, a1), a3));

  if (!do_cols) {
    const int log_range = get_log_range_out(bd);
    const __m256i clo = _mm256_set1_epi32(-(1 << (log_range - 1)));
    const __m256i chi = _mm256_set1_epi32((1 << (log_range - 1)) - 1);
    u0 = _mm256_min_epi32(_mm256_max_epi32(u0, clo), chi);
    u1 = _mm256_min_epi32(_mm256_max_epi32(u1, clo), chi);
    u2 = _mm256_min_epi32(_mm256_max_epi32(u2, clo), chi);
    u3 = _mm256_min_epi32(_mm256_max_epi32(u3, clo), chi);
  }
  x[0] = u0;
  x[1] = u1;
  x[2] = u2;
  x[3] = u3;
}

static inline void highbd_idct8_128_avx2(__m128i x[8], int do_cols, int bd) {
  const __m128i c32 = _mm_set1_epi32(kCospi12[32]);
  const __m128i rnd = _mm_set1_epi32(1 << (INV_COS_BIT - 1));
  const int log_range = get_log_range(bd, do_cols);
  const __m128i clo = _mm_set1_epi32(-(1 << (log_range - 1)));
  const __m128i chi = _mm_set1_epi32((1 << (log_range - 1)) - 1);

  const __m128i u4 = btf_c_128_avx2(kCospi12[56], x[1], -kCospi12[8], x[7]);
  const __m128i u7 = btf_c_128_avx2(kCospi12[8], x[1], kCospi12[56], x[7]);
  const __m128i u5 = btf_c_128_avx2(kCospi12[24], x[5], -kCospi12[40], x[3]);
  const __m128i u6 = btf_c_128_avx2(kCospi12[40], x[5], kCospi12[24], x[3]);

  const __m128i m0 = _mm_mullo_epi32(x[0], c32);
  const __m128i m4 = _mm_mullo_epi32(x[4], c32);
  const __m128i v0 =
      _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(m0, m4), rnd), INV_COS_BIT);
  const __m128i v1 =
      _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(m0, m4), rnd), INV_COS_BIT);
  const __m128i v2 = btf_c_128_avx2(kCospi12[48], x[2], -kCospi12[16], x[6]);
  const __m128i v3 = btf_c_128_avx2(kCospi12[16], x[2], kCospi12[48], x[6]);

  __m128i v4, v5, v6, v7, e0, e1, e2, e3;
  addsub_128_avx2(u4, u5, &v4, &v5, &clo, &chi);
  addsub_128_avx2(u7, u6, &v7, &v6, &clo, &chi);
  addsub_128_avx2(v0, v3, &e0, &e3, &clo, &chi);
  addsub_128_avx2(v1, v2, &e1, &e2, &clo, &chi);

  const __m128i p5 = _mm_mullo_epi32(v5, c32);
  const __m128i p6 = _mm_mullo_epi32(v6, c32);
  const __m128i o5 =
      _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(p6, p5), rnd), INV_COS_BIT);
  const __m128i o6 =
      _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(p6, p5), rnd), INV_COS_BIT);

  // For 4x8 / 8x4, out_shift == 0, so clamping directly to get_log_range_out
  // when !do_cols is identical to clamping to log_range then log_range_out.
  const int lr_f = do_cols ? log_range : get_log_range_out(bd);
  const __m128i f_lo = _mm_set1_epi32(-(1 << (lr_f - 1)));
  const __m128i f_hi = _mm_set1_epi32((1 << (lr_f - 1)) - 1);
  addsub_128_avx2(e0, v7, &x[0], &x[7], &f_lo, &f_hi);
  addsub_128_avx2(e1, o6, &x[1], &x[6], &f_lo, &f_hi);
  addsub_128_avx2(e2, o5, &x[2], &x[5], &f_lo, &f_hi);
  addsub_128_avx2(e3, v4, &x[3], &x[4], &f_lo, &f_hi);
}

static inline void highbd_iadst8_128_avx2(__m128i x[8], int do_cols, int bd) {
  const __m128i c32 = _mm_set1_epi32(kCospi12[32]);
  const __m128i rnd = _mm_set1_epi32(1 << (INV_COS_BIT - 1));
  const int log_range = get_log_range(bd, do_cols);
  const __m128i clo = _mm_set1_epi32(-(1 << (log_range - 1)));
  const __m128i chi = _mm_set1_epi32((1 << (log_range - 1)) - 1);

  __m128i u0 = btf_c_128_avx2(kCospi12[4], x[7], kCospi12[60], x[0]);
  __m128i u1 = btf_c_128_avx2(kCospi12[60], x[7], -kCospi12[4], x[0]);
  __m128i u2 = btf_c_128_avx2(kCospi12[20], x[5], kCospi12[44], x[2]);
  __m128i u3 = btf_c_128_avx2(kCospi12[44], x[5], -kCospi12[20], x[2]);
  __m128i u4 = btf_c_128_avx2(kCospi12[36], x[3], kCospi12[28], x[4]);
  __m128i u5 = btf_c_128_avx2(kCospi12[28], x[3], -kCospi12[36], x[4]);
  __m128i u6 = btf_c_128_avx2(kCospi12[52], x[1], kCospi12[12], x[6]);
  __m128i u7 = btf_c_128_avx2(kCospi12[12], x[1], -kCospi12[52], x[6]);

  addsub_128_avx2(u0, u4, &u0, &u4, &clo, &chi);
  addsub_128_avx2(u1, u5, &u1, &u5, &clo, &chi);
  addsub_128_avx2(u2, u6, &u2, &u6, &clo, &chi);
  addsub_128_avx2(u3, u7, &u3, &u7, &clo, &chi);

  {
    const __m128i t4 = btf_c_128_avx2(kCospi12[16], u4, kCospi12[48], u5);
    u5 = btf_c_128_avx2(kCospi12[48], u4, -kCospi12[16], u5);
    u4 = t4;
    const __m128i t6 = btf_c_128_avx2(-kCospi12[48], u6, kCospi12[16], u7);
    u7 = btf_c_128_avx2(kCospi12[16], u6, kCospi12[48], u7);
    u6 = t6;
  }

  addsub_128_avx2(u0, u2, &u0, &u2, &clo, &chi);
  addsub_128_avx2(u1, u3, &u1, &u3, &clo, &chi);
  addsub_128_avx2(u4, u6, &u4, &u6, &clo, &chi);
  addsub_128_avx2(u5, u7, &u5, &u7, &clo, &chi);

  {
    const __m128i y2 = _mm_mullo_epi32(u2, c32);
    const __m128i x3 = _mm_mullo_epi32(u3, c32);
    u2 = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(y2, x3), rnd), INV_COS_BIT);
    u3 = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(y2, x3), rnd), INV_COS_BIT);
    const __m128i y6 = _mm_mullo_epi32(u6, c32);
    const __m128i x7 = _mm_mullo_epi32(u7, c32);
    u6 = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(y6, x7), rnd), INV_COS_BIT);
    u7 = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(y6, x7), rnd), INV_COS_BIT);
  }

  const __m128i zero = _mm_setzero_si128();
  x[0] = u0;
  x[1] = _mm_sub_epi32(zero, u4);
  x[2] = u6;
  x[3] = _mm_sub_epi32(zero, u2);
  x[4] = u3;
  x[5] = _mm_sub_epi32(zero, u7);
  x[6] = u5;
  x[7] = _mm_sub_epi32(zero, u1);
  if (!do_cols) {
    const int lr_out = get_log_range_out(bd);
    const __m128i olo = _mm_set1_epi32(-(1 << (lr_out - 1)));
    const __m128i ohi = _mm_set1_epi32((1 << (lr_out - 1)) - 1);
    for (int i = 0; i < 8; ++i) {
      x[i] = _mm_min_epi32(_mm_max_epi32(x[i], olo), ohi);
    }
  }
}

static inline void highbd_write_4x4_same_row_128_avx2(const __m128i res,
                                                      uint16_t *output,
                                                      int stride, int bd) {
  const __m128i max_u16 = _mm_set1_epi16((int16_t)((1 << bd) - 1));
  const ptrdiff_t s = stride;
  const __m128i p0 =
      _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(output + 0 * s)));
  const __m128i p1 =
      _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(output + 1 * s)));
  const __m128i p2 =
      _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(output + 2 * s)));
  const __m128i p3 =
      _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(output + 3 * s)));
  const __m128i u01 = _mm_min_epu16(
      _mm_packus_epi32(_mm_add_epi32(p0, res), _mm_add_epi32(p1, res)),
      max_u16);
  const __m128i u23 = _mm_min_epu16(
      _mm_packus_epi32(_mm_add_epi32(p2, res), _mm_add_epi32(p3, res)),
      max_u16);
  _mm_storel_epi64((__m128i *)(output + 0 * s), u01);
  _mm_storel_epi64((__m128i *)(output + 1 * s), _mm_unpackhi_epi64(u01, u01));
  _mm_storel_epi64((__m128i *)(output + 2 * s), u23);
  _mm_storel_epi64((__m128i *)(output + 3 * s), _mm_unpackhi_epi64(u23, u23));
}

static inline void highbd_shift_write_4x4_128_avx2(const __m128i x[4],
                                                   uint16_t *output, int stride,
                                                   int flipud, int bd) {
  const __m128i rnd4 = _mm_set1_epi32(1 << (4 - 1));
  const __m128i max_u16 = _mm_set1_epi16((int16_t)((1 << bd) - 1));
  const ptrdiff_t s = stride;
  const __m128i r0 = _mm_srai_epi32(_mm_add_epi32(x[flipud ? 3 : 0], rnd4), 4);
  const __m128i r1 = _mm_srai_epi32(_mm_add_epi32(x[flipud ? 2 : 1], rnd4), 4);
  const __m128i r2 = _mm_srai_epi32(_mm_add_epi32(x[flipud ? 1 : 2], rnd4), 4);
  const __m128i r3 = _mm_srai_epi32(_mm_add_epi32(x[flipud ? 0 : 3], rnd4), 4);
  const __m128i p0 =
      _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(output + 0 * s)));
  const __m128i p1 =
      _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(output + 1 * s)));
  const __m128i p2 =
      _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(output + 2 * s)));
  const __m128i p3 =
      _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(output + 3 * s)));
  const __m128i u01 = _mm_min_epu16(
      _mm_packus_epi32(_mm_add_epi32(p0, r0), _mm_add_epi32(p1, r1)), max_u16);
  const __m128i u23 = _mm_min_epu16(
      _mm_packus_epi32(_mm_add_epi32(p2, r2), _mm_add_epi32(p3, r3)), max_u16);
  _mm_storel_epi64((__m128i *)(output + 0 * s), u01);
  _mm_storel_epi64((__m128i *)(output + 1 * s), _mm_unpackhi_epi64(u01, u01));
  _mm_storel_epi64((__m128i *)(output + 2 * s), u23);
  _mm_storel_epi64((__m128i *)(output + 3 * s), _mm_unpackhi_epi64(u23, u23));
}

// Pure 128-bit VEX AVX2 highbd 4x4 non-identity inverse transform (zero stack,
// zero vzeroupper, eob == 1 fast path).
static AOM_NOINLINE void highbd_inv_txfm2d_4x4_no_identity_avx2(
    const int32_t *input, uint16_t *output, int stride, TX_TYPE tx_type,
    int eob, const int bd) {
  if (eob == 1) {
    const __m128i c32 = _mm_set1_epi32(kCospi12[32]);
    const __m128i rnd12 = _mm_set1_epi32(1 << (INV_COS_BIT - 1));
    const __m128i rnd4 = _mm_set1_epi32(1 << (4 - 1));
    const int lr_out = get_log_range_out(bd);
    const __m128i clo_out = _mm_set1_epi32(-(1 << (lr_out - 1)));
    const __m128i chi_out = _mm_set1_epi32((1 << (lr_out - 1)) - 1);
    const __m128i v0 = _mm_set1_epi32(input[0]);

    if (tx_type == DCT_DCT) {
      const int lr_col = get_log_range(bd, 1);
      const __m128i clo_col = _mm_set1_epi32(-(1 << (lr_col - 1)));
      const __m128i chi_col = _mm_set1_epi32((1 << (lr_col - 1)) - 1);
      __m128i dc = _mm_srai_epi32(
          _mm_add_epi32(_mm_mullo_epi32(v0, c32), rnd12), INV_COS_BIT);
      dc = _mm_min_epi32(_mm_max_epi32(dc, clo_out), chi_out);
      dc = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(dc, c32), rnd12),
                          INV_COS_BIT);
      dc = _mm_min_epi32(_mm_max_epi32(dc, clo_col), chi_col);
      dc = _mm_srai_epi32(_mm_add_epi32(dc, rnd4), 4);
      highbd_write_4x4_same_row_128_avx2(dc, output, stride, bd);
      return;
    }

    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    __m128i row;
    if (hitx_1d_tab[tx_type] == IDCT_1D) {
      row = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(v0, c32), rnd12),
                           INV_COS_BIT);
    } else {
      const __m128i w_sin =
          _mm_setr_epi32(kSinpi12[1], kSinpi12[2], kSinpi12[3], kSinpi12[4]);
      row = round_shift12_no_ovf_128_avx2(_mm_mullo_epi32(v0, w_sin));
    }
    row = _mm_min_epi32(_mm_max_epi32(row, clo_out), chi_out);
    if (lr_flip) {
      row = _mm_shuffle_epi32(row, 0x1b);
    }
    if (vitx_1d_tab[tx_type] == IDCT_1D) {
      const int lr_col = get_log_range(bd, 1);
      const __m128i clo_col = _mm_set1_epi32(-(1 << (lr_col - 1)));
      const __m128i chi_col = _mm_set1_epi32((1 << (lr_col - 1)) - 1);
      __m128i res = _mm_srai_epi32(
          _mm_add_epi32(_mm_mullo_epi32(row, c32), rnd12), INV_COS_BIT);
      res = _mm_min_epi32(_mm_max_epi32(res, clo_col), chi_col);
      res = _mm_srai_epi32(_mm_add_epi32(res, rnd4), 4);
      highbd_write_4x4_same_row_128_avx2(res, output, stride, bd);
    } else {
      __m128i out[4];
      out[0] = round_shift12_no_ovf_128_avx2(
          _mm_mullo_epi32(row, _mm_set1_epi32(kSinpi12[1])));
      out[1] = round_shift12_no_ovf_128_avx2(
          _mm_mullo_epi32(row, _mm_set1_epi32(kSinpi12[2])));
      out[2] = round_shift12_no_ovf_128_avx2(
          _mm_mullo_epi32(row, _mm_set1_epi32(kSinpi12[3])));
      out[3] = round_shift12_no_ovf_128_avx2(
          _mm_mullo_epi32(row, _mm_set1_epi32(kSinpi12[4])));
      highbd_shift_write_4x4_128_avx2(out, output, stride, ud_flip, bd);
    }
    return;
  }

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  __m128i x[4];
  x[0] = _mm_loadu_si128((const __m128i *)(input + 0));
  x[1] = _mm_loadu_si128((const __m128i *)(input + 4));
  x[2] = _mm_loadu_si128((const __m128i *)(input + 8));
  x[3] = _mm_loadu_si128((const __m128i *)(input + 12));

  if (hitx_1d_tab[tx_type] == IDCT_1D) {
    highbd_idct4_128_avx2(x, 0, bd);
  } else {
    highbd_iadst4_128_avx2(x, 0, bd);
  }
  if (lr_flip) {
    TRANSPOSE_4X4(x[3], x[2], x[1], x[0], x[0], x[1], x[2], x[3]);
  } else {
    TRANSPOSE_4X4(x[0], x[1], x[2], x[3], x[0], x[1], x[2], x[3]);
  }
  if (vitx_1d_tab[tx_type] == IDCT_1D) {
    highbd_idct4_128_avx2(x, 1, bd);
  } else {
    highbd_iadst4_128_avx2(x, 1, bd);
  }
  highbd_shift_write_4x4_128_avx2(x, output, stride, ud_flip, bd);
}

// Computes exact DC residual (in all 8 int32 lanes) for eob == 1 && DCT_DCT.
static inline __m256i highbd_dc_only_dct_avx2(int32_t in0, int out_shift,
                                              int do_rect_scale, int bd) {
  const __m128i c32 = _mm_set1_epi32(kCospi12[32]);
  const __m128i rnd12 = _mm_set1_epi32(1 << (INV_COS_BIT - 1));
  __m128i dc = _mm_cvtsi32_si128(in0);
  if (do_rect_scale) {
    dc = _mm_srai_epi32(
        _mm_add_epi32(_mm_mullo_epi32(dc, _mm_set1_epi32(NewInvSqrt2)),
                      _mm_set1_epi32(1 << (NewSqrt2Bits - 1))),
        NewSqrt2Bits);
  }
  dc = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(dc, c32), rnd12),
                      INV_COS_BIT);
  if (out_shift != 0) {
    dc = _mm_sra_epi32(_mm_add_epi32(dc, _mm_set1_epi32((1 << out_shift) >> 1)),
                       _mm_cvtsi32_si128(out_shift));
  }
  const int lr_out = get_log_range_out(bd);
  dc = _mm_min_epi32(_mm_max_epi32(dc, _mm_set1_epi32(-(1 << (lr_out - 1)))),
                     _mm_set1_epi32((1 << (lr_out - 1)) - 1));

  dc = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(dc, c32), rnd12),
                      INV_COS_BIT);
  const int lr_col = get_log_range(bd, 1);
  dc = _mm_min_epi32(_mm_max_epi32(dc, _mm_set1_epi32(-(1 << (lr_col - 1)))),
                     _mm_set1_epi32((1 << (lr_col - 1)) - 1));
  dc = _mm_srai_epi32(_mm_add_epi32(dc, _mm_set1_epi32(1 << (4 - 1))), 4);
  return _mm256_broadcastd_epi32(dc);
}

static inline void highbd_write_dc_16xn_avx2(const __m256i *dc,
                                             uint16_t *output, int stride,
                                             int height, int bd) {
  assert(height > 0);
  const __m256i max_u16 = _mm256_set1_epi16((int16_t)((1 << bd) - 1));
  const ptrdiff_t s = stride;
  for (int i = 0; i < height; ++i) {
    uint16_t *const row_out = output + i * s;
    const __m256i u = highbd_get_recon_16x8_avx2(row_out, dc, dc, &max_u16);
    _mm256_storeu_si256((__m256i *)row_out, u);
  }
}

static inline void highbd_write_dc_8xn_avx2(const __m256i *dc, uint16_t *output,
                                            int stride, int height, int bd) {
  assert(height > 0 && (height & 1) == 0);
  const __m256i max_u16 = _mm256_set1_epi16((int16_t)((1 << bd) - 1));
  const ptrdiff_t s = stride;
  const __m256i dc_val = *dc;
  for (int i = 0; i < height; i += 2) {
    uint16_t *const row0 = output + i * s;
    uint16_t *const row1 = row0 + s;
    const __m256i p0 =
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)row0));
    const __m256i p1 =
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)row1));
    const __m256i pk = highbd_clamp_epu16_avx2(
        _mm256_permute4x64_epi64(
            _mm256_packus_epi32(_mm256_add_epi32(p0, dc_val),
                                _mm256_add_epi32(p1, dc_val)),
            0xd8),
        max_u16);
    _mm_storeu_si128((__m128i *)row0, _mm256_castsi256_si128(pk));
    _mm_storeu_si128((__m128i *)row1, _mm256_extracti128_si256(pk, 1));
  }
}

// 256-bit AVX2 highbd 4x8 non-identity inverse transform (single 8-wide 4-pt
// row pass + fused NewInvSqrt2 + DC-only fast path).
static AOM_NOINLINE void highbd_inv_txfm2d_4x8_no_identity_avx2(
    const int32_t *input, uint16_t *output, int stride, TX_TYPE tx_type,
    int eob, const int bd) {
  if (eob == 1 && tx_type == DCT_DCT) {
    const __m128i dc =
        _mm256_castsi256_si128(highbd_dc_only_dct_avx2(input[0], 0, 1, bd));
    highbd_write_4x4_same_row_128_avx2(dc, output, stride, bd);
    highbd_write_4x4_same_row_128_avx2(dc, output + 4 * (ptrdiff_t)stride,
                                       stride, bd);
    return;
  }

  __m256i x[4];
  load_buffer_32bit_input(input, 8, x, 4, 1);
  if (hitx_1d_tab[tx_type] == IDCT_1D) {
    highbd_idct4_256_avx2(x, 0, bd);
  } else {
    highbd_iadst4_256_avx2(x, 0, bd);
  }

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  const __m256i a0 = x[lr_flip ? 3 : 0];
  const __m256i a1 = x[lr_flip ? 2 : 1];
  const __m256i a2 = x[lr_flip ? 1 : 2];
  const __m256i a3 = x[lr_flip ? 0 : 3];
  const __m256i u0 = _mm256_unpacklo_epi32(a0, a1);
  const __m256i u1 = _mm256_unpackhi_epi32(a0, a1);
  const __m256i u2 = _mm256_unpacklo_epi32(a2, a3);
  const __m256i u3 = _mm256_unpackhi_epi32(a2, a3);
  const __m256i t0 = _mm256_unpacklo_epi64(u0, u2);
  const __m256i t1 = _mm256_unpackhi_epi64(u0, u2);
  const __m256i t2 = _mm256_unpacklo_epi64(u1, u3);
  const __m256i t3 = _mm256_unpackhi_epi64(u1, u3);

  __m128i c[8];
  c[0] = _mm256_castsi256_si128(t0);
  c[1] = _mm256_castsi256_si128(t1);
  c[2] = _mm256_castsi256_si128(t2);
  c[3] = _mm256_castsi256_si128(t3);
  c[4] = _mm256_extracti128_si256(t0, 1);
  c[5] = _mm256_extracti128_si256(t1, 1);
  c[6] = _mm256_extracti128_si256(t2, 1);
  c[7] = _mm256_extracti128_si256(t3, 1);

  if (vitx_1d_tab[tx_type] == IDCT_1D) {
    highbd_idct8_128_avx2(c, 1, bd);
  } else {
    highbd_iadst8_128_avx2(c, 1, bd);
  }
  if (ud_flip) {
    highbd_shift_write_4x4_128_avx2(c + 4, output, stride, 1, bd);
    highbd_shift_write_4x4_128_avx2(c, output + 4 * (ptrdiff_t)stride, stride,
                                    1, bd);
  } else {
    highbd_shift_write_4x4_128_avx2(c, output, stride, 0, bd);
    highbd_shift_write_4x4_128_avx2(c + 4, output + 4 * (ptrdiff_t)stride,
                                    stride, 0, bd);
  }
}

// 256-bit AVX2 highbd 8x4 non-identity inverse transform (single 8-wide 4-pt
// col pass + fused NewInvSqrt2 + DC-only fast path).
static AOM_NOINLINE void highbd_inv_txfm2d_8x4_no_identity_avx2(
    const int32_t *input, uint16_t *output, int stride, TX_TYPE tx_type,
    int eob, const int bd) {
  if (eob == 1 && tx_type == DCT_DCT) {
    const __m256i dc = highbd_dc_only_dct_avx2(input[0], 0, 1, bd);
    highbd_write_dc_8xn_avx2(&dc, output, stride, 4, bd);
    return;
  }

  const __m128i sqrt2 = _mm_set1_epi32(NewInvSqrt2);
  const __m128i rnd = _mm_set1_epi32(1 << (NewSqrt2Bits - 1));
  __m128i x[8];
  for (int i = 0; i < 8; ++i) {
    const __m128i v = _mm_loadu_si128((const __m128i *)(input + 4 * i));
    x[i] = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(sqrt2, v), rnd),
                          NewSqrt2Bits);
  }
  if (hitx_1d_tab[tx_type] == IDCT_1D) {
    highbd_idct8_128_avx2(x, 0, bd);
  } else {
    highbd_iadst8_128_avx2(x, 0, bd);
  }

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);
  __m256i y[4];
  if (lr_flip) {
    y[0] = _mm256_inserti128_si256(_mm256_castsi128_si256(x[7]), x[3], 1);
    y[1] = _mm256_inserti128_si256(_mm256_castsi128_si256(x[6]), x[2], 1);
    y[2] = _mm256_inserti128_si256(_mm256_castsi128_si256(x[5]), x[1], 1);
    y[3] = _mm256_inserti128_si256(_mm256_castsi128_si256(x[4]), x[0], 1);
  } else {
    y[0] = _mm256_inserti128_si256(_mm256_castsi128_si256(x[0]), x[4], 1);
    y[1] = _mm256_inserti128_si256(_mm256_castsi128_si256(x[1]), x[5], 1);
    y[2] = _mm256_inserti128_si256(_mm256_castsi128_si256(x[2]), x[6], 1);
    y[3] = _mm256_inserti128_si256(_mm256_castsi128_si256(x[3]), x[7], 1);
  }
  const __m256i u0 = _mm256_unpacklo_epi32(y[0], y[1]);
  const __m256i u1 = _mm256_unpackhi_epi32(y[0], y[1]);
  const __m256i u2 = _mm256_unpacklo_epi32(y[2], y[3]);
  const __m256i u3 = _mm256_unpackhi_epi32(y[2], y[3]);
  y[0] = _mm256_unpacklo_epi64(u0, u2);
  y[1] = _mm256_unpackhi_epi64(u0, u2);
  y[2] = _mm256_unpacklo_epi64(u1, u3);
  y[3] = _mm256_unpackhi_epi64(u1, u3);

  if (vitx_1d_tab[tx_type] == IDCT_1D) {
    highbd_idct4_256_avx2(y, 1, bd);
  } else {
    highbd_iadst4_256_avx2(y, 1, bd);
  }
  highbd_shift_write_buffer_8xn_avx2(y, output, stride, ud_flip, 4, bd);
}

// Compact 256-byte-frame AVX2 highbd 8x8 non-identity inverse transform
// (DC-only, eob == 1, eob <= 10 top-left 4x4 low4, and full 8x8).
static AOM_NOINLINE void highbd_inv_txfm2d_8x8_no_identity_avx2(
    const int32_t *input, uint16_t *output, int stride, TX_TYPE tx_type,
    int eob, const int bd) {
  if (eob == 1 && tx_type == DCT_DCT) {
    const __m256i dc = highbd_dc_only_dct_avx2(input[0], 1, 0, bd);
    highbd_write_dc_8xn_avx2(&dc, output, stride, 8, bd);
    return;
  }

  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  if (eob == 1) {
    __m256i buf[8];
    buf[0] = _mm256_setr_epi32(input[0], 0, 0, 0, 0, 0, 0, 0);
    if (hitx_1d_tab[tx_type] == IDCT_1D) {
      idct8x8_low1_avx2(buf, buf, INV_COS_BIT, 0, bd, 1);
    } else {
      iadst8x8_low1_avx2(buf, buf, INV_COS_BIT, 0, bd, 1);
    }
    if (lr_flip) {
      transpose_8x8_flip_avx2(buf, buf);
    } else {
      transpose_8x8_avx2(buf, buf);
    }
    if (vitx_1d_tab[tx_type] == IDCT_1D) {
      idct8x8_low1_avx2(buf, buf, INV_COS_BIT, 1, bd, 0);
    } else {
      iadst8x8_low1_avx2(buf, buf, INV_COS_BIT, 1, bd, 0);
    }
    highbd_shift_write_buffer_8xn_avx2(buf, output, stride, ud_flip, 8, bd);
  } else if (eob <= 10) {
    // default_scan_8x8 indices 0..9 lie strictly in top-left 4x4 (row,col<=3).
    // Scoped locally so SROA keeps low4[] in YMM registers.
    __m256i low4[8];
    low4[0] = _mm256_loadu_si256((const __m256i *)(input + 0));
    low4[1] = _mm256_loadu_si256((const __m256i *)(input + 8));
    low4[2] = _mm256_loadu_si256((const __m256i *)(input + 16));
    low4[3] = _mm256_loadu_si256((const __m256i *)(input + 24));
    if (hitx_1d_tab[tx_type] == IDCT_1D) {
      idct8_low4_avx2(low4, low4, 0, bd, 1);
    } else {
      iadst8_low4_avx2(low4, low4, 0, bd, 1);
    }
    transpose_8x4_avx2(low4, low4, lr_flip);
    if (vitx_1d_tab[tx_type] == IDCT_1D) {
      idct8_low4_avx2(low4, low4, 1, bd, 0);
    } else {
      iadst8_low4_avx2(low4, low4, 1, bd, 0);
    }
    highbd_shift_write_buffer_8xn_avx2(low4, output, stride, ud_flip, 8, bd);
  } else {
    __m256i buf[8];
    load_buffer_32bit_input(input, 8, buf, 8, 0);
    if (hitx_1d_tab[tx_type] == IDCT_1D) {
      idct8x8_avx2(buf, buf, INV_COS_BIT, 0, bd, 1);
    } else {
      iadst8x8_avx2(buf, buf, INV_COS_BIT, 0, bd, 1);
    }
    if (lr_flip) {
      transpose_8x8_flip_avx2(buf, buf);
    } else {
      transpose_8x8_avx2(buf, buf);
    }
    if (vitx_1d_tab[tx_type] == IDCT_1D) {
      idct8x8_avx2(buf, buf, INV_COS_BIT, 1, bd, 0);
    } else {
      iadst8x8_avx2(buf, buf, INV_COS_BIT, 1, bd, 0);
    }
    highbd_shift_write_buffer_8xn_avx2(buf, output, stride, ud_flip, 8, bd);
  }
}

static AOM_NOINLINE void highbd_inv_txfm2d_add_no_identity_avx2(
    const int32_t *input, uint16_t *output, int stride, TX_TYPE tx_type,
    TX_SIZE tx_size, int eob, const int bd) {
  const int8_t *shift = av1_inv_txfm_shift_ls[tx_size];
  const int txfm_size_col = tx_size_wide[tx_size];
  const int txfm_size_row = tx_size_high[tx_size];
  const int buf_size_w_div8 = txfm_size_col >> 3;
  const int rect_type = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
  const int do_rect_scale = (rect_type == 1 || rect_type == -1);

  assert(shift[1] == -4);

  if (eob == 1 && tx_type == DCT_DCT) {
    const __m256i dc =
        highbd_dc_only_dct_avx2(input[0], -shift[0], do_rect_scale, bd);
    if (txfm_size_col >= 16) {
      for (int i = 0; i < (txfm_size_col >> 4); ++i) {
        highbd_write_dc_16xn_avx2(&dc, output + 16 * i, stride, txfm_size_row,
                                  bd);
      }
    } else {
      highbd_write_dc_8xn_avx2(&dc, output, stride, txfm_size_row, bd);
    }
    return;
  }

  // Row transform produces at most 32 non-zero rows (eoby <= 31), so buf1
  // only needs stride = min(32, txfm_size_row) (8 KiB instead of 16 KiB).
  __m256i buf1[32 * 8];
  int eobx, eoby;
  get_eobx_eoby_scan_default(&eobx, &eoby, tx_size, eob);
  assert(eob == 1 || ((eobx & 7) == 7 && (eoby & 7) == 7));
  const int txw_idx = get_txw_idx(tx_size);
  const int txh_idx = get_txh_idx(tx_size);
  const int buf_size_nonzero_w = eobx + 1;
  const int buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
  const int input_stride = AOMMIN(32, txfm_size_row);
  const int buf1_stride = input_stride;
  const int fun_idx_x = lowbd_txfm_all_1d_zeros_idx[eobx];
  const int fun_idx_y = lowbd_txfm_all_1d_zeros_idx[eoby];
  const transform_1d_avx2 row_txfm =
      highbd_txfm_all_1d_zeros_w8_arr[txw_idx][hitx_1d_tab[tx_type]][fun_idx_x];
  const transform_1d_avx2 col_txfm =
      highbd_txfm_all_1d_zeros_w8_arr[txh_idx][vitx_1d_tab[tx_type]][fun_idx_y];

  assert(col_txfm != NULL);
  assert(row_txfm != NULL);
  int ud_flip, lr_flip;
  get_flip_cfg(tx_type, &ud_flip, &lr_flip);

  // 1st stage: row transform
  for (int i = 0; i < buf_size_nonzero_h_div8; i++) {
    __m256i buf0[64];
    load_buffer_32bit_input(input + i * 8, input_stride, buf0,
                            buf_size_nonzero_w, do_rect_scale);
    row_txfm(buf0, buf0, INV_COS_BIT, 0, bd, -shift[0]);

    __m256i *_buf1 = buf1 + i * 8;
    if (lr_flip) {
      for (int j = 0; j < buf_size_w_div8; ++j) {
        transpose_8x8_flip_avx2(
            &buf0[j * 8], &_buf1[(buf_size_w_div8 - 1 - j) * buf1_stride]);
      }
    } else {
      for (int j = 0; j < buf_size_w_div8; ++j) {
        transpose_8x8_avx2(&buf0[j * 8], &_buf1[j * buf1_stride]);
      }
    }
  }
  // 2nd stage: column transform + fused shift1 + write
  if (txfm_size_row == 64) {
    __m256i col_out[64 * 2];
    for (int i = 0; i < (txfm_size_col >> 4); ++i) {
      __m256i *strip = buf1 + i * 32 * 2;
      col_txfm(strip, col_out, INV_COS_BIT, 1, bd, 0);
      col_txfm(strip + 32, col_out + 64, INV_COS_BIT, 1, bd, 0);
      highbd_shift_write_buffer_16xn_avx2(col_out, output + 16 * i, stride,
                                          ud_flip, 64, bd);
    }
  } else if (txfm_size_col >= 16) {
    for (int i = 0; i < (txfm_size_col >> 4); ++i) {
      __m256i *strip = buf1 + i * txfm_size_row * 2;
      col_txfm(strip, strip, INV_COS_BIT, 1, bd, 0);
      col_txfm(strip + txfm_size_row, strip + txfm_size_row, INV_COS_BIT, 1, bd,
               0);
      highbd_shift_write_buffer_16xn_avx2(strip, output + 16 * i, stride,
                                          ud_flip, txfm_size_row, bd);
    }
  } else {
    col_txfm(buf1, buf1, INV_COS_BIT, 1, bd, 0);
    highbd_shift_write_buffer_8xn_avx2(buf1, output, stride, ud_flip,
                                       txfm_size_row, bd);
  }
}

static inline void av1_highbd_inv_txfm2d_add_universe_avx2(
    const int32_t *input, uint8_t *output, int stride, TX_TYPE tx_type,
    TX_SIZE tx_size, int eob, const int bd) {
  // Non-identity 2D types precede IDTX in TX_TYPE enum.
  if (tx_type < IDTX) {
    highbd_inv_txfm2d_add_no_identity_avx2(input, CONVERT_TO_SHORTPTR(output),
                                           stride, tx_type, tx_size, eob, bd);
  } else {
    av1_highbd_inv_txfm2d_add_universe_sse4_1(input, output, stride, tx_type,
                                              tx_size, eob, bd);
  }
}

void av1_highbd_inv_txfm_add_avx2(const tran_low_t *input, uint8_t *dest,
                                  int stride, const TxfmParam *txfm_param) {
  assert(av1_ext_tx_used[txfm_param->tx_set_type][txfm_param->tx_type]);
  const TX_SIZE tx_size = txfm_param->tx_size;
  const TX_TYPE tx_type = txfm_param->tx_type;
  switch (tx_size) {
    case TX_4X4:
      if (tx_type < IDTX && !txfm_param->lossless) {
        highbd_inv_txfm2d_4x4_no_identity_avx2(input, CONVERT_TO_SHORTPTR(dest),
                                               stride, tx_type, txfm_param->eob,
                                               txfm_param->bd);
      } else {
        av1_highbd_inv_txfm_add_sse4_1(input, dest, stride, txfm_param);
      }
      break;
    case TX_4X8:
      if (tx_type < IDTX) {
        highbd_inv_txfm2d_4x8_no_identity_avx2(input, CONVERT_TO_SHORTPTR(dest),
                                               stride, tx_type, txfm_param->eob,
                                               txfm_param->bd);
      } else {
        av1_highbd_inv_txfm_add_sse4_1(input, dest, stride, txfm_param);
      }
      break;
    case TX_8X4:
      if (tx_type < IDTX) {
        highbd_inv_txfm2d_8x4_no_identity_avx2(input, CONVERT_TO_SHORTPTR(dest),
                                               stride, tx_type, txfm_param->eob,
                                               txfm_param->bd);
      } else {
        av1_highbd_inv_txfm_add_sse4_1(input, dest, stride, txfm_param);
      }
      break;
    case TX_16X4:
    case TX_4X16:
      av1_highbd_inv_txfm_add_sse4_1(input, dest, stride, txfm_param);
      break;
    case TX_8X8:
      if (tx_type < IDTX) {
        highbd_inv_txfm2d_8x8_no_identity_avx2(input, CONVERT_TO_SHORTPTR(dest),
                                               stride, tx_type, txfm_param->eob,
                                               txfm_param->bd);
      } else {
        av1_highbd_inv_txfm2d_add_universe_sse4_1(input, dest, stride, tx_type,
                                                  tx_size, txfm_param->eob,
                                                  txfm_param->bd);
      }
      break;
    default:
      av1_highbd_inv_txfm2d_add_universe_avx2(input, dest, stride, tx_type,
                                              tx_size, txfm_param->eob,
                                              txfm_param->bd);
      break;
  }
}
