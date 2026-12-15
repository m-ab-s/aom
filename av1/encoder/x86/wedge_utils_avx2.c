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

#include "aom_dsp/x86/synonyms.h"
#include "aom/aom_integer.h"

#include "av1/common/reconinter.h"

#define MAX_MASK_VALUE (1 << WEDGE_WEIGHT_BITS)

// Returns the sum of the four 64-bit lanes of acc.
static inline uint64_t wedge_hsum_u64_avx2(__m256i acc) {
  const __m128i lo = _mm256_castsi256_si128(acc);
  const __m128i hi = _mm256_extracti128_si256(acc, 1);
  const __m128i s = _mm_add_epi64(lo, hi);
  const __m128i total = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
#if AOM_ARCH_X86_64
  return (uint64_t)_mm_cvtsi128_si64(total);
#else
  uint64_t tmp;
  xx_storel_64(&tmp, total);
  return tmp;
#endif
}

// Zero-extends adjacent 32-bit lanes of acc32 and sums each pair into 64-bit
// lanes. zext_q must have 0xffffffff in each 64-bit lane.
static inline __m256i wedge_sum_u32_pairs_u64(__m256i acc32, __m256i zext_q) {
  const __m256i even = _mm256_and_si256(acc32, zext_q);
  const __m256i odd = _mm256_srli_epi64(acc32, 32);
  return _mm256_add_epi64(even, odd);
}

// Zero-extends the eight u32 lanes of acc32 and adds them pairwise into the
// four u64 lanes of acc64. zext_q must have 0xffffffff in each 64-bit lane.
static inline __m256i wedge_accum_u32_to_u64(__m256i acc64, __m256i acc32,
                                             __m256i zext_q) {
  return _mm256_add_epi64(acc64, wedge_sum_u32_pairs_u64(acc32, zext_q));
}

// Computes the squared wedge-blended residuals for 32 samples into two
// 8x u32 vectors (v_sq0_d, v_sq1_d), each lane bounded by 2 * 32768^2.
static inline void wedge_sse_32_avx2(const int16_t *r1, const int16_t *d,
                                     const uint8_t *m, __m256i v_mask_max_w,
                                     __m256i *v_sq0_d, __m256i *v_sq1_d) {
  const __m256i v_r0_w = _mm256_loadu_si256((const __m256i *)r1);
  const __m256i v_r1_w = _mm256_loadu_si256((const __m256i *)(r1 + 16));
  const __m256i v_d0_w = _mm256_loadu_si256((const __m256i *)d);
  const __m256i v_d1_w = _mm256_loadu_si256((const __m256i *)(d + 16));
  const __m128i v_m0_b = _mm_loadu_si128((const __m128i *)m);
  const __m128i v_m1_b = _mm_loadu_si128((const __m128i *)(m + 16));

  const __m256i v_m0_w = _mm256_cvtepu8_epi16(v_m0_b);
  const __m256i v_m1_w = _mm256_cvtepu8_epi16(v_m1_b);

  const __m256i v_t0l_d =
      _mm256_madd_epi16(_mm256_unpacklo_epi16(v_d0_w, v_r0_w),
                        _mm256_unpacklo_epi16(v_m0_w, v_mask_max_w));
  const __m256i v_t0h_d =
      _mm256_madd_epi16(_mm256_unpackhi_epi16(v_d0_w, v_r0_w),
                        _mm256_unpackhi_epi16(v_m0_w, v_mask_max_w));
  const __m256i v_t1l_d =
      _mm256_madd_epi16(_mm256_unpacklo_epi16(v_d1_w, v_r1_w),
                        _mm256_unpacklo_epi16(v_m1_w, v_mask_max_w));
  const __m256i v_t1h_d =
      _mm256_madd_epi16(_mm256_unpackhi_epi16(v_d1_w, v_r1_w),
                        _mm256_unpackhi_epi16(v_m1_w, v_mask_max_w));

  const __m256i v_t0_w = _mm256_packs_epi32(v_t0l_d, v_t0h_d);
  const __m256i v_t1_w = _mm256_packs_epi32(v_t1l_d, v_t1h_d);

  *v_sq0_d = _mm256_madd_epi16(v_t0_w, v_t0_w);
  *v_sq1_d = _mm256_madd_epi16(v_t1_w, v_t1_w);
}

/**
 * See av1_wedge_sse_from_residuals_c
 */
uint64_t av1_wedge_sse_from_residuals_avx2(const int16_t *r1, const int16_t *d,
                                           const uint8_t *m, int N) {
  const __m256i v_mask_max_w = _mm256_set1_epi16(MAX_MASK_VALUE);
  const __m256i v_zext_q = _mm256_set1_epi64x(0xffffffff);

  assert(N >= 64);
  assert(N % 64 == 0);

  // Widen each u32 lane pair to u64 before accumulating into dual chains.
  __m256i v_sq0_d, v_sq1_d;
  wedge_sse_32_avx2(r1, d, m, v_mask_max_w, &v_sq0_d, &v_sq1_d);
  __m256i v_acc0_q = wedge_sum_u32_pairs_u64(v_sq0_d, v_zext_q);
  __m256i v_acc1_q = wedge_sum_u32_pairs_u64(v_sq1_d, v_zext_q);

  int n = 32;
  do {
    wedge_sse_32_avx2(r1 + n, d + n, m + n, v_mask_max_w, &v_sq0_d, &v_sq1_d);
    v_acc0_q = wedge_accum_u32_to_u64(v_acc0_q, v_sq0_d, v_zext_q);
    v_acc1_q = wedge_accum_u32_to_u64(v_acc1_q, v_sq1_d, v_zext_q);
    n += 32;
  } while (n < N);

  return ROUND_POWER_OF_TWO(
      wedge_hsum_u64_avx2(_mm256_add_epi64(v_acc0_q, v_acc1_q)),
      2 * WEDGE_WEIGHT_BITS);
}

// Accumulates weighted residual products for 64 samples into pairwise
// 32-bit lane sums (v_p01_d, v_p23_d).
static inline void wedge_sign_64_avx2(const int16_t *ds, const uint8_t *m,
                                      __m256i *v_p01_d, __m256i *v_p23_d) {
  const __m256i v_d0_w = _mm256_loadu_si256((const __m256i *)ds);
  const __m256i v_d1_w = _mm256_loadu_si256((const __m256i *)(ds + 16));
  const __m256i v_d2_w = _mm256_loadu_si256((const __m256i *)(ds + 32));
  const __m256i v_d3_w = _mm256_loadu_si256((const __m256i *)(ds + 48));
  const __m256i v_m0_w =
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)m));
  const __m256i v_m1_w =
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(m + 16)));
  const __m256i v_m2_w =
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(m + 32)));
  const __m256i v_m3_w =
      _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(m + 48)));

  *v_p01_d = _mm256_add_epi32(_mm256_madd_epi16(v_d0_w, v_m0_w),
                              _mm256_madd_epi16(v_d1_w, v_m1_w));
  *v_p23_d = _mm256_add_epi32(_mm256_madd_epi16(v_d2_w, v_m2_w),
                              _mm256_madd_epi16(v_d3_w, v_m3_w));
}

/**
 * See av1_wedge_sign_from_residuals_c
 */
int8_t av1_wedge_sign_from_residuals_avx2(const int16_t *ds, const uint8_t *m,
                                          int N, int64_t limit) {
  // Input size limited to 8192 by the use of 32 bit accumulators and m
  // being between [0, 64]. Overflow might happen at larger sizes,
  // though it is practically impossible on real video input.
  assert(N >= 64);
  assert(N < 8192);
  assert(N % 64 == 0);

  // Accumulate into two independent chains; 32-bit lane wrap is associative
  // mod 2^32.
  __m256i v_acc0_d, v_acc1_d;
  wedge_sign_64_avx2(ds, m, &v_acc0_d, &v_acc1_d);
  while ((N -= 64) > 0) {
    ds += 64;
    m += 64;
    __m256i v_p01_d, v_p23_d;
    wedge_sign_64_avx2(ds, m, &v_p01_d, &v_p23_d);
    v_acc0_d = _mm256_add_epi32(v_acc0_d, v_p01_d);
    v_acc1_d = _mm256_add_epi32(v_acc1_d, v_p23_d);
  }

  // Sign-extend the 32-bit lane sums to 64 bits and reduce horizontally.
  const __m256i v_acc_d = _mm256_add_epi32(v_acc0_d, v_acc1_d);
  const __m256i v_sign_d = _mm256_srai_epi32(v_acc_d, 31);
  __m256i v_acc_q = _mm256_add_epi64(_mm256_unpacklo_epi32(v_acc_d, v_sign_d),
                                     _mm256_unpackhi_epi32(v_acc_d, v_sign_d));
  v_acc_q = _mm256_add_epi64(v_acc_q, _mm256_srli_si256(v_acc_q, 8));
  const __m128i total = _mm_add_epi64(_mm256_castsi256_si128(v_acc_q),
                                      _mm256_extracti128_si256(v_acc_q, 1));
  int64_t acc;
  xx_storel_64(&acc, total);

  return acc > limit;
}

/**
 * av1_wedge_compute_delta_squares_c
 */
void av1_wedge_compute_delta_squares_avx2(int16_t *d, const int16_t *a,
                                          const int16_t *b, int N) {
  const __m256i v_neg_w = _mm256_set1_epi32((int)0xffff0001);

  assert(N % 64 == 0);

  do {
    const __m256i v_a0_w = _mm256_lddqu_si256((__m256i *)(a));
    const __m256i v_b0_w = _mm256_lddqu_si256((__m256i *)(b));
    const __m256i v_a1_w = _mm256_lddqu_si256((__m256i *)(a + 16));
    const __m256i v_b1_w = _mm256_lddqu_si256((__m256i *)(b + 16));
    const __m256i v_a2_w = _mm256_lddqu_si256((__m256i *)(a + 32));
    const __m256i v_b2_w = _mm256_lddqu_si256((__m256i *)(b + 32));
    const __m256i v_a3_w = _mm256_lddqu_si256((__m256i *)(a + 48));
    const __m256i v_b3_w = _mm256_lddqu_si256((__m256i *)(b + 48));

    const __m256i v_ab0l_w = _mm256_unpacklo_epi16(v_a0_w, v_b0_w);
    const __m256i v_ab0h_w = _mm256_unpackhi_epi16(v_a0_w, v_b0_w);
    const __m256i v_ab1l_w = _mm256_unpacklo_epi16(v_a1_w, v_b1_w);
    const __m256i v_ab1h_w = _mm256_unpackhi_epi16(v_a1_w, v_b1_w);
    const __m256i v_ab2l_w = _mm256_unpacklo_epi16(v_a2_w, v_b2_w);
    const __m256i v_ab2h_w = _mm256_unpackhi_epi16(v_a2_w, v_b2_w);
    const __m256i v_ab3l_w = _mm256_unpacklo_epi16(v_a3_w, v_b3_w);
    const __m256i v_ab3h_w = _mm256_unpackhi_epi16(v_a3_w, v_b3_w);

    // Negate top word of pairs
    const __m256i v_abl0n_w = _mm256_sign_epi16(v_ab0l_w, v_neg_w);
    const __m256i v_abh0n_w = _mm256_sign_epi16(v_ab0h_w, v_neg_w);
    const __m256i v_abl1n_w = _mm256_sign_epi16(v_ab1l_w, v_neg_w);
    const __m256i v_abh1n_w = _mm256_sign_epi16(v_ab1h_w, v_neg_w);
    const __m256i v_abl2n_w = _mm256_sign_epi16(v_ab2l_w, v_neg_w);
    const __m256i v_abh2n_w = _mm256_sign_epi16(v_ab2h_w, v_neg_w);
    const __m256i v_abl3n_w = _mm256_sign_epi16(v_ab3l_w, v_neg_w);
    const __m256i v_abh3n_w = _mm256_sign_epi16(v_ab3h_w, v_neg_w);

    const __m256i v_r0l_w = _mm256_madd_epi16(v_ab0l_w, v_abl0n_w);
    const __m256i v_r0h_w = _mm256_madd_epi16(v_ab0h_w, v_abh0n_w);
    const __m256i v_r1l_w = _mm256_madd_epi16(v_ab1l_w, v_abl1n_w);
    const __m256i v_r1h_w = _mm256_madd_epi16(v_ab1h_w, v_abh1n_w);
    const __m256i v_r2l_w = _mm256_madd_epi16(v_ab2l_w, v_abl2n_w);
    const __m256i v_r2h_w = _mm256_madd_epi16(v_ab2h_w, v_abh2n_w);
    const __m256i v_r3l_w = _mm256_madd_epi16(v_ab3l_w, v_abl3n_w);
    const __m256i v_r3h_w = _mm256_madd_epi16(v_ab3h_w, v_abh3n_w);

    const __m256i v_r0_w = _mm256_packs_epi32(v_r0l_w, v_r0h_w);
    const __m256i v_r1_w = _mm256_packs_epi32(v_r1l_w, v_r1h_w);
    const __m256i v_r2_w = _mm256_packs_epi32(v_r2l_w, v_r2h_w);
    const __m256i v_r3_w = _mm256_packs_epi32(v_r3l_w, v_r3h_w);

    _mm256_store_si256((__m256i *)(d), v_r0_w);
    _mm256_store_si256((__m256i *)(d + 16), v_r1_w);
    _mm256_store_si256((__m256i *)(d + 32), v_r2_w);
    _mm256_store_si256((__m256i *)(d + 48), v_r3_w);

    a += 64;
    b += 64;
    d += 64;
    N -= 64;
  } while (N);
}
