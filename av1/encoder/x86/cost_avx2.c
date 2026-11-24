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
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "av1/encoder/cost.h"

// Below this many leftover contexts the vectorized < 8 tail is cheaper than
// one more 8-context gather+transpose SIMD group.
#define MIN_OVERLAP_TAIL 3

// Vector form of av1_cost_symbol_clamped for 8 lanes. Bit-exact with the
// scalar path:
//   p15c  = clamp(p15, EC_MIN_PROB, CDF_PROB_TOP - 1)
//   shift = (CDF_PROB_BITS - 1) - floor(log2(p15c))   // via float exponent
//   idx   = min(((p15c << shift) - 16320) >> 7, 127)  // via float mantissa
//   cost  = av1_prob_cost[idx] + shift * 512
// The scalar path can reach idx 128, which duplicates idx 127, so clamping to
// 127 gives the same cost and keeps the 32-bit gather below within the table.
static inline __m256i cost_symbol_x8(__m256i p15) {
  p15 = _mm256_max_epi32(p15, _mm256_set1_epi32(EC_MIN_PROB));
  p15 = _mm256_min_epi32(p15, _mm256_set1_epi32(CDF_PROB_TOP - 1));
  // Since 0 < p15 < 2^15, float conversion is exact with sign bit 0, biased
  // exponent 127 + floor(log2(p15)), and mantissa ((p15 << shift) - 16384)<<9.
  const __m256i u = _mm256_castps_si256(_mm256_cvtepi32_ps(p15));
  // shift = (CDF_PROB_BITS - 1) - (exp - 127) = 141 - exp.
  const __m256i shift =
      _mm256_sub_epi32(_mm256_set1_epi32(141), _mm256_srli_epi32(u, 23));
  const __m256i mant = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFF));
  __m256i idx =
      _mm256_srli_epi32(_mm256_add_epi32(mant, _mm256_set1_epi32(32768)), 16);
  idx = _mm256_min_epi32(idx, _mm256_set1_epi32(127));
  // 16-bit table read via 32-bit gather; mask off the adjacent entry (idx + 1
  // is at most 128, which is inside the 129-entry table).
  __m256i tbl = _mm256_i32gather_epi32((const int *)av1_prob_cost, idx, 2);
  tbl = _mm256_and_si256(tbl, _mm256_set1_epi32(0xFFFF));
  const __m256i lit = _mm256_slli_epi32(shift, AV1_PROB_COST_SHIFT);
  return _mm256_add_epi32(tbl, lit);
}

// Fills the N=4 costs of 8 CDFs starting at cdf; lane holds their offsets.
static inline void cost_tokens_cdf4_x8(int *costs, int costs_stride,
                                       const uint16_t *cdf, __m256i lane) {
  const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
  const __m256i top = _mm256_set1_epi32(CDF_PROB_TOP);
  // Gather {c0,c1} and {c2,c3} pairs (16-bit values packed in 32-bit lanes).
  const __m256i g01 = _mm256_i32gather_epi32((const int *)cdf, lane, 2);
  const __m256i g23 = _mm256_i32gather_epi32(
      (const int *)cdf, _mm256_add_epi32(lane, _mm256_set1_epi32(2)), 2);
  // ICDF(x) = CDF_PROB_TOP - x; p15[i] = ICDF[i] - ICDF[i-1], ICDF[-1] = 0.
  const __m256i i0 = _mm256_sub_epi32(top, _mm256_and_si256(g01, mask16));
  const __m256i i1 = _mm256_sub_epi32(top, _mm256_srli_epi32(g01, 16));
  const __m256i i2 = _mm256_sub_epi32(top, _mm256_and_si256(g23, mask16));
  const __m256i i3 = _mm256_sub_epi32(top, _mm256_srli_epi32(g23, 16));
  const __m256i r0 = cost_symbol_x8(i0);
  const __m256i r1 = cost_symbol_x8(_mm256_sub_epi32(i1, i0));
  const __m256i r2 = cost_symbol_x8(_mm256_sub_epi32(i2, i1));
  const __m256i r3 = cost_symbol_x8(_mm256_sub_epi32(i3, i2));

  // Transpose the 4 SoA cost vectors (8 ctx each) into 8 AoS rows of 4.
  const __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
  const __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
  const __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
  const __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
  const __m256i q0 = _mm256_unpacklo_epi64(t0, t2);  // ctx 0 | ctx 4
  const __m256i q1 = _mm256_unpackhi_epi64(t0, t2);  // ctx 1 | ctx 5
  const __m256i q2 = _mm256_unpacklo_epi64(t1, t3);  // ctx 2 | ctx 6
  const __m256i q3 = _mm256_unpackhi_epi64(t1, t3);  // ctx 3 | ctx 7

  _mm_storeu_si128((__m128i *)(costs + 0 * costs_stride),
                   _mm256_castsi256_si128(q0));
  _mm_storeu_si128((__m128i *)(costs + 1 * costs_stride),
                   _mm256_castsi256_si128(q1));
  _mm_storeu_si128((__m128i *)(costs + 2 * costs_stride),
                   _mm256_castsi256_si128(q2));
  _mm_storeu_si128((__m128i *)(costs + 3 * costs_stride),
                   _mm256_castsi256_si128(q3));
  _mm_storeu_si128((__m128i *)(costs + 4 * costs_stride),
                   _mm256_extracti128_si256(q0, 1));
  _mm_storeu_si128((__m128i *)(costs + 5 * costs_stride),
                   _mm256_extracti128_si256(q1, 1));
  _mm_storeu_si128((__m128i *)(costs + 6 * costs_stride),
                   _mm256_extracti128_si256(q2, 1));
  _mm_storeu_si128((__m128i *)(costs + 7 * costs_stride),
                   _mm256_extracti128_si256(q3, 1));
}

// 4-lane form of cost_symbol_x8 for odd/short tails.
static inline __m128i cost_symbol_x4(__m128i p15) {
  p15 = _mm_max_epi32(p15, _mm_set1_epi32(EC_MIN_PROB));
  p15 = _mm_min_epi32(p15, _mm_set1_epi32(CDF_PROB_TOP - 1));
  const __m128i u = _mm_castps_si128(_mm_cvtepi32_ps(p15));
  const __m128i shift =
      _mm_sub_epi32(_mm_set1_epi32(141), _mm_srli_epi32(u, 23));
  const __m128i mant = _mm_and_si128(u, _mm_set1_epi32(0x7FFFFF));
  __m128i idx = _mm_srli_epi32(_mm_add_epi32(mant, _mm_set1_epi32(32768)), 16);
  idx = _mm_min_epi32(idx, _mm_set1_epi32(127));
  __m128i tbl = _mm_i32gather_epi32((const int *)av1_prob_cost, idx, 2);
  tbl = _mm_and_si128(tbl, _mm_set1_epi32(0xFFFF));
  const __m128i lit = _mm_slli_epi32(shift, AV1_PROB_COST_SHIFT);
  return _mm_add_epi32(tbl, lit);
}

static inline __m128i load_u16_3(const uint16_t *p) {
  int32_t lo32;
  memcpy(&lo32, p, sizeof(lo32));
  return _mm_insert_epi16(_mm_cvtsi32_si128(lo32), (int16_t)p[2], 2);
}

// Computes symbol costs for one 3- or 4-symbol CDF packed in low 64 bits.
static inline __m128i cost_1_cdf4_from_vec(__m128i c16) {
  const __m128i vc = _mm_cvtepu16_epi32(c16);
  const __m128i prev = _mm_blend_epi32(_mm_slli_si128(vc, 4),
                                       _mm_set1_epi32(CDF_PROB_TOP), 0x01);
  return cost_symbol_x4(_mm_sub_epi32(prev, vc));
}

// Computes symbol costs for two 4-symbol CDFs (reads 8 bytes from each).
static inline __m256i cost_2_cdf4_avx2(const uint16_t *cdf0,
                                       const uint16_t *cdf1) {
  const __m128i c01 =
      _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)cdf0),
                         _mm_loadl_epi64((const __m128i *)cdf1));
  const __m256i vc = _mm256_cvtepu16_epi32(c01);
  const __m256i prev = _mm256_blend_epi32(
      _mm256_slli_si256(vc, 4), _mm256_set1_epi32(CDF_PROB_TOP), 0x11);
  return cost_symbol_x8(_mm256_sub_epi32(prev, vc));
}

// Computes symbol costs for two 3-symbol CDFs (strictly reads 6 bytes each).
static inline __m256i cost_2_cdf3_avx2(const uint16_t *cdf0,
                                       const uint16_t *cdf1) {
  const __m128i c01 = _mm_unpacklo_epi64(load_u16_3(cdf0), load_u16_3(cdf1));
  const __m256i vc = _mm256_cvtepu16_epi32(c01);
  const __m256i prev = _mm256_blend_epi32(
      _mm256_slli_si256(vc, 4), _mm256_set1_epi32(CDF_PROB_TOP), 0x11);
  return cost_symbol_x8(_mm256_sub_epi32(prev, vc));
}

// Computes up to 8 symbol costs from 8 packed uint16_t CDF entries.
static inline __m256i cost_1_cdf8_from_vec(__m128i c16) {
  const __m256i vc = _mm256_cvtepu16_epi32(c16);
  const __m256i vprev =
      _mm256_blend_epi32(_mm256_cvtepu16_epi32(_mm_slli_si128(c16, 2)),
                         _mm256_set1_epi32(CDF_PROB_TOP), 0x01);
  return cost_symbol_x8(_mm256_sub_epi32(vprev, vc));
}

static inline __m128i load_u16_5(const uint16_t *p) {
  const __m128i v = _mm_loadl_epi64((const __m128i *)p);
  return _mm_insert_epi16(v, (int16_t)p[4], 4);
}

static inline __m128i load_u16_6(const uint16_t *p) {
  int32_t hi32;
  memcpy(&hi32, p + 4, sizeof(hi32));
  const __m128i v = _mm_loadl_epi64((const __m128i *)p);
  return _mm_insert_epi32(v, hi32, 2);
}

static inline __m128i load_u16_7(const uint16_t *p) {
  const __m128i v = load_u16_6(p);
  return _mm_insert_epi16(v, (int16_t)p[6], 6);
}

static inline void store_i32_3(int *dst, __m128i v) {
  _mm_storel_epi64((__m128i *)dst, v);
  dst[2] = _mm_extract_epi32(v, 2);
}

static inline void store_i32_5(int *dst, __m256i v) {
  _mm_storeu_si128((__m128i *)dst, _mm256_castsi256_si128(v));
  dst[4] = _mm_cvtsi128_si32(_mm256_extracti128_si256(v, 1));
}

static inline void store_i32_6(int *dst, __m256i v) {
  _mm_storeu_si128((__m128i *)dst, _mm256_castsi256_si128(v));
  _mm_storel_epi64((__m128i *)(dst + 4), _mm256_extracti128_si256(v, 1));
}

static inline void store_i32_7(int *dst, __m256i v) {
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  _mm_storeu_si128((__m128i *)dst, _mm256_castsi256_si128(v));
  _mm_storel_epi64((__m128i *)(dst + 4), hi);
  dst[6] = _mm_extract_epi32(hi, 2);
}

// Computes symbols [nsyms - 8 .. nsyms - 1] for 9 <= nsyms <= 16.
static inline __m256i cost_cdf_tail8_avx2(const uint16_t *cdf, int nsyms) {
  assert(nsyms >= 9 && nsyms <= 16);
  const __m256i vprev = _mm256_cvtepu16_epi32(
      _mm_loadu_si128((const __m128i *)(cdf + nsyms - 9)));
  const __m256i vc = _mm256_cvtepu16_epi32(
      _mm_loadu_si128((const __m128i *)(cdf + nsyms - 8)));
  return cost_symbol_x8(_mm256_sub_epi32(vprev, vc));
}

void av1_cost_tokens_from_cdf_4_batch_avx2(int *costs, int costs_stride,
                                           const uint16_t *cdf, int cdf_stride,
                                           int n) {
  assert(n >= 0);
  if (n == 0) return;
  assert(costs != NULL && cdf != NULL);
  assert(costs_stride >= 4);
  assert(n <= 1 || cdf_stride >= 4);
  int c = 0;
  if (n >= 8) {
    const int s = cdf_stride;
    // Per-lane element offset of the 8 CDFs processed together.
    const __m256i lane =
        _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
    for (; c + 8 <= n; c += 8)
      cost_tokens_cdf4_x8(costs + c * costs_stride, costs_stride, cdf + c * s,
                          lane);
    if (n - c >= MIN_OVERLAP_TAIL) {
      // Redoes the last 8 contexts; the overlapping ones get identical values.
      cost_tokens_cdf4_x8(costs + (n - 8) * costs_stride, costs_stride,
                          cdf + (n - 8) * s, lane);
      return;
    }
  }
  if (costs_stride == 4) {
    for (; c + 2 <= n; c += 2) {
      const uint16_t *const p = cdf + c * cdf_stride;
      const __m256i res = cost_2_cdf4_avx2(p, p + cdf_stride);
      _mm256_storeu_si256((__m256i *)(costs + c * 4), res);
    }
  } else {
    for (; c + 2 <= n; c += 2) {
      const uint16_t *const p = cdf + c * cdf_stride;
      const __m256i res = cost_2_cdf4_avx2(p, p + cdf_stride);
      int *const o = costs + c * costs_stride;
      _mm_storeu_si128((__m128i *)o, _mm256_castsi256_si128(res));
      _mm_storeu_si128((__m128i *)(o + costs_stride),
                       _mm256_extracti128_si256(res, 1));
    }
  }
  if (c < n) {
    const uint16_t *const p = cdf + c * cdf_stride;
    const __m128i res =
        cost_1_cdf4_from_vec(_mm_loadl_epi64((const __m128i *)p));
    _mm_storeu_si128((__m128i *)(costs + c * costs_stride), res);
  }
}

// Computes symbol costs for four 2-symbol CDFs (reads p[0] at cdf_stride).
// Valid 2-symbol AV1 CDFs end with p[1] == AOM_ICDF(CDF_PROB_TOP) == 0, so
// the second symbol probability equals p[0] directly.
static inline __m256i cost_4_cdf2_avx2(const uint16_t *p, int cdf_stride) {
  assert(p[1] == 0 && p[cdf_stride + 1] == 0 && p[2 * cdf_stride + 1] == 0 &&
         p[3 * cdf_stride + 1] == 0);
  const uint32_t pair0 = (uint32_t)p[0] | ((uint32_t)p[cdf_stride] << 16);
  const uint32_t pair1 =
      (uint32_t)p[2 * cdf_stride] | ((uint32_t)p[3 * cdf_stride] << 16);
  const __m128i c0 = _mm_cvtepu16_epi32(
      _mm_insert_epi32(_mm_cvtsi32_si128((int)pair0), (int)pair1, 1));
  const __m128i p0 = _mm_sub_epi32(_mm_set1_epi32(CDF_PROB_TOP), c0);
  // Pack {p0[0], c0[0], p0[1], c0[1] | p0[2], c0[2], p0[3], c0[3]}.
  const __m256i v = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_unpacklo_epi32(p0, c0)),
      _mm_unpackhi_epi32(p0, c0), 1);
  return cost_symbol_x8(v);
}

// Fills the N=2 costs of 8 CDFs starting at cdf; lane holds their offsets.
static inline void cost_tokens_cdf2_x8(int *costs, int costs_stride,
                                       const uint16_t *cdf, __m256i lane) {
  const __m256i top = _mm256_set1_epi32(CDF_PROB_TOP);
  // Only cdf[0] is needed for a 2-symbol CDF; the 32-bit read's high half is
  // the terminator and is masked away.
  const __m256i g = _mm256_i32gather_epi32((const int *)cdf, lane, 2);
  const __m256i c0 = _mm256_and_si256(g, _mm256_set1_epi32(0xFFFF));
  // p15[0] = ICDF[0] = CDF_PROB_TOP - cdf[0]; p15[1] = cdf[0].
  const __m256i r0 = cost_symbol_x8(_mm256_sub_epi32(top, c0));
  const __m256i r1 = cost_symbol_x8(c0);

  // Transpose the 2 SoA cost vectors into 8 AoS pairs and store 2 ints/ctx.
  const __m256i t0 = _mm256_unpacklo_epi32(r0, r1);  // ctx 0,1 | ctx 4,5
  const __m256i t1 = _mm256_unpackhi_epi32(r0, r1);  // ctx 2,3 | ctx 6,7
  const __m128i lo0 = _mm256_castsi256_si128(t0);
  const __m128i hi0 = _mm256_extracti128_si256(t0, 1);
  const __m128i lo1 = _mm256_castsi256_si128(t1);
  const __m128i hi1 = _mm256_extracti128_si256(t1, 1);
  _mm_storel_epi64((__m128i *)(costs + 0 * costs_stride), lo0);
  _mm_storel_epi64((__m128i *)(costs + 1 * costs_stride),
                   _mm_unpackhi_epi64(lo0, lo0));
  _mm_storel_epi64((__m128i *)(costs + 2 * costs_stride), lo1);
  _mm_storel_epi64((__m128i *)(costs + 3 * costs_stride),
                   _mm_unpackhi_epi64(lo1, lo1));
  _mm_storel_epi64((__m128i *)(costs + 4 * costs_stride), hi0);
  _mm_storel_epi64((__m128i *)(costs + 5 * costs_stride),
                   _mm_unpackhi_epi64(hi0, hi0));
  _mm_storel_epi64((__m128i *)(costs + 6 * costs_stride), hi1);
  _mm_storel_epi64((__m128i *)(costs + 7 * costs_stride),
                   _mm_unpackhi_epi64(hi1, hi1));
}

void av1_cost_tokens_from_cdf_2_batch_avx2(int *costs, int costs_stride,
                                           const uint16_t *cdf, int cdf_stride,
                                           int n) {
  assert(n >= 0);
  if (n == 0) return;
  assert(costs != NULL && cdf != NULL);
  assert(costs_stride >= 2);
  assert(n <= 1 || cdf_stride >= 2);
#ifndef NDEBUG
  for (int k = 0; k < n; ++k) assert(cdf[k * cdf_stride + 1] == 0);
#endif
  int c = 0;
  if (n >= 8) {
    const int s = cdf_stride;
    // Per-lane element offset of the 8 CDFs processed together.
    const __m256i lane =
        _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
    for (; c + 8 <= n; c += 8)
      cost_tokens_cdf2_x8(costs + c * costs_stride, costs_stride, cdf + c * s,
                          lane);
    if (n - c >= MIN_OVERLAP_TAIL) {
      // Redoes the last 8 contexts; the overlapping ones get identical values.
      cost_tokens_cdf2_x8(costs + (n - 8) * costs_stride, costs_stride,
                          cdf + (n - 8) * s, lane);
      return;
    }
  }
  if (c + 4 <= n) {
    if (costs_stride == 2) {
      _mm256_storeu_si256((__m256i *)(costs + c * 2),
                          cost_4_cdf2_avx2(cdf + c * cdf_stride, cdf_stride));
    } else {
      const __m256i res = cost_4_cdf2_avx2(cdf + c * cdf_stride, cdf_stride);
      int *const o = costs + c * costs_stride;
      const __m128i lo = _mm256_castsi256_si128(res);
      const __m128i hi = _mm256_extracti128_si256(res, 1);
      _mm_storel_epi64((__m128i *)(o + 0 * costs_stride), lo);
      _mm_storel_epi64((__m128i *)(o + 1 * costs_stride),
                       _mm_unpackhi_epi64(lo, lo));
      _mm_storel_epi64((__m128i *)(o + 2 * costs_stride), hi);
      _mm_storel_epi64((__m128i *)(o + 3 * costs_stride),
                       _mm_unpackhi_epi64(hi, hi));
    }
    c += 4;
  }
  if (c + 2 <= n) {
    const uint16_t *const p = cdf + c * cdf_stride;
    const int c0 = p[0];
    const int c1 = p[cdf_stride];
    const __m128i v =
        _mm_setr_epi32(CDF_PROB_TOP - c0, c0, CDF_PROB_TOP - c1, c1);
    const __m128i res = cost_symbol_x4(v);
    int *const o = costs + c * costs_stride;
    if (costs_stride == 2) {
      _mm_storeu_si128((__m128i *)o, res);
    } else {
      _mm_storel_epi64((__m128i *)o, res);
      _mm_storel_epi64((__m128i *)(o + costs_stride),
                       _mm_unpackhi_epi64(res, res));
    }
    c += 2;
  }
  if (c < n) {
    av1_cost_tokens_from_cdf_2(costs + c * costs_stride, cdf + c * cdf_stride);
  }
}

void av1_cost_tokens_from_cdf_batch_avx2(int *costs, int costs_stride,
                                         const uint16_t *cdf, int cdf_stride,
                                         int nsyms, int n) {
  assert(nsyms >= 2);
  assert(n >= 0);
  if (n == 0) return;
  assert(costs != NULL && cdf != NULL);
  assert(costs_stride >= nsyms);
  assert(n <= 1 || cdf_stride >= nsyms);
  switch (nsyms) {
    case 2:
      av1_cost_tokens_from_cdf_2_batch_avx2(costs, costs_stride, cdf,
                                            cdf_stride, n);
      return;
    case 3: {
      int c = 0;
      for (; c + 2 <= n; c += 2) {
        const uint16_t *const p = cdf + c * cdf_stride;
        const __m256i res = cost_2_cdf3_avx2(p, p + cdf_stride);
        int *const o = costs + c * costs_stride;
        store_i32_3(o, _mm256_castsi256_si128(res));
        store_i32_3(o + costs_stride, _mm256_extracti128_si256(res, 1));
      }
      if (c < n) {
        const uint16_t *const p = cdf + c * cdf_stride;
        store_i32_3(costs + c * costs_stride,
                    cost_1_cdf4_from_vec(load_u16_3(p)));
      }
      return;
    }
    case 4:
      av1_cost_tokens_from_cdf_4_batch_avx2(costs, costs_stride, cdf,
                                            cdf_stride, n);
      return;
    case 5:
      for (int c = 0; c < n; ++c) {
        const __m128i c16 = load_u16_5(cdf + c * cdf_stride);
        store_i32_5(costs + c * costs_stride, cost_1_cdf8_from_vec(c16));
      }
      return;
    case 6:
      for (int c = 0; c < n; ++c) {
        const __m128i c16 = load_u16_6(cdf + c * cdf_stride);
        store_i32_6(costs + c * costs_stride, cost_1_cdf8_from_vec(c16));
      }
      return;
    case 7:
      for (int c = 0; c < n; ++c) {
        const __m128i c16 = load_u16_7(cdf + c * cdf_stride);
        store_i32_7(costs + c * costs_stride, cost_1_cdf8_from_vec(c16));
      }
      return;
    case 8:
      for (int c = 0; c < n; ++c) {
        const __m128i c16 =
            _mm_loadu_si128((const __m128i *)(cdf + c * cdf_stride));
        _mm256_storeu_si256((__m256i *)(costs + c * costs_stride),
                            cost_1_cdf8_from_vec(c16));
      }
      return;
    default:
      if (nsyms >= 9 && nsyms <= 16) {
        for (int c = 0; c < n; ++c) {
          const uint16_t *const p = cdf + c * cdf_stride;
          int *const o = costs + c * costs_stride;
          const __m128i c16 = _mm_loadu_si128((const __m128i *)p);
          _mm256_storeu_si256((__m256i *)o, cost_1_cdf8_from_vec(c16));
          _mm256_storeu_si256((__m256i *)(o + nsyms - 8),
                              cost_cdf_tail8_avx2(p, nsyms));
        }
        return;
      }
      av1_cost_tokens_from_cdf_batch_c(costs, costs_stride, cdf, cdf_stride,
                                       nsyms, n);
      return;
  }
}

void av1_cost_tokens_from_cdf_inv_batch_avx2(int *costs, int costs_stride,
                                             const uint16_t *cdf,
                                             int cdf_stride, const int *inv_map,
                                             int nsyms, int n) {
  assert(nsyms >= 2);
  assert(n >= 0);
  if (n == 0) return;
  assert(costs != NULL && cdf != NULL && inv_map != NULL);
  assert(costs_stride >= nsyms);
  assert(n <= 1 || cdf_stride >= nsyms);
  if (nsyms < 5 || nsyms > 16) {
    av1_cost_tokens_from_cdf_inv_batch_c(costs, costs_stride, cdf, cdf_stride,
                                         inv_map, nsyms, n);
    return;
  }
  int map[16];
  for (int i = 0; i < nsyms; ++i) {
    assert(inv_map[i] >= 0 && inv_map[i] < costs_stride);
    map[i] = inv_map[i];
  }
  int tmp[16];
  switch (nsyms) {
    case 5:
      for (int c = 0; c < n; ++c) {
        const __m128i c16 = load_u16_5(cdf + c * cdf_stride);
        _mm256_storeu_si256((__m256i *)tmp, cost_1_cdf8_from_vec(c16));
        int *const o = costs + c * costs_stride;
        for (int i = 0; i < 5; ++i) o[map[i]] = tmp[i];
      }
      return;
    case 6:
      for (int c = 0; c < n; ++c) {
        const __m128i c16 = load_u16_6(cdf + c * cdf_stride);
        _mm256_storeu_si256((__m256i *)tmp, cost_1_cdf8_from_vec(c16));
        int *const o = costs + c * costs_stride;
        for (int i = 0; i < 6; ++i) o[map[i]] = tmp[i];
      }
      return;
    case 7:
      for (int c = 0; c < n; ++c) {
        const __m128i c16 = load_u16_7(cdf + c * cdf_stride);
        _mm256_storeu_si256((__m256i *)tmp, cost_1_cdf8_from_vec(c16));
        int *const o = costs + c * costs_stride;
        for (int i = 0; i < 7; ++i) o[map[i]] = tmp[i];
      }
      return;
    case 8:
      for (int c = 0; c < n; ++c) {
        const __m128i c16 =
            _mm_loadu_si128((const __m128i *)(cdf + c * cdf_stride));
        _mm256_storeu_si256((__m256i *)tmp, cost_1_cdf8_from_vec(c16));
        int *const o = costs + c * costs_stride;
        for (int i = 0; i < 8; ++i) o[map[i]] = tmp[i];
      }
      return;
    default: {
      assert(nsyms >= 9 && nsyms <= 16);
      const int tail_off = 16 - nsyms;
      for (int c = 0; c < n; ++c) {
        const uint16_t *const p = cdf + c * cdf_stride;
        const __m128i c16 = _mm_loadu_si128((const __m128i *)p);
        _mm256_storeu_si256((__m256i *)tmp, cost_1_cdf8_from_vec(c16));
        _mm256_storeu_si256((__m256i *)(tmp + 8),
                            cost_cdf_tail8_avx2(p, nsyms));
        int *const o = costs + c * costs_stride;
        for (int i = 0; i < 8; ++i) o[map[i]] = tmp[i];
        for (int i = 8; i < nsyms; ++i) o[map[i]] = tmp[tail_off + i];
      }
      return;
    }
  }
}
