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

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include <assert.h>
#include <emmintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "aom_dsp/aom_dsp_common.h"
#include "av1/common/enums.h"
#include "av1/common/reconintra.h"

// Computes the horizontal sum of txwpx 8-bit pixels in above_ref using SSE2
// _mm_sad_epu8 against zero.
static AOM_FORCE_INLINE uint32_t
sum_above_row_lbd_sse2(const uint8_t *above_ref, int txwpx) {
  const __m128i zero = _mm_setzero_si128();
  if (LIKELY(txwpx <= 16)) {
    if (txwpx == 4) {
      uint32_t v;
      memcpy(&v, above_ref, 4);
      const __m128i s = _mm_sad_epu8(_mm_cvtsi32_si128((int)v), zero);
      return (uint32_t)_mm_cvtsi128_si32(s);
    } else if (txwpx == 8) {
      const __m128i s =
          _mm_sad_epu8(_mm_loadl_epi64((const __m128i *)above_ref), zero);
      return (uint32_t)_mm_cvtsi128_si32(s);
    } else {
      assert(txwpx == 16);
      const __m128i v = _mm_loadu_si128((const __m128i *)above_ref);
      const __m128i s = _mm_sad_epu8(v, zero);
      return (uint32_t)_mm_cvtsi128_si32(s) + (uint32_t)_mm_extract_epi16(s, 4);
    }
  }
  // Widths 32/64 kept for full RTCD TX_SIZES_ALL coverage.
  if (txwpx == 32) {
    const __m128i v0 = _mm_loadu_si128((const __m128i *)above_ref);
    const __m128i v1 = _mm_loadu_si128((const __m128i *)(above_ref + 16));
    const __m128i s =
        _mm_add_epi64(_mm_sad_epu8(v0, zero), _mm_sad_epu8(v1, zero));
    return (uint32_t)_mm_cvtsi128_si32(s) + (uint32_t)_mm_extract_epi16(s, 4);
  }
  assert(txwpx == 64);
  const __m128i v0 = _mm_loadu_si128((const __m128i *)above_ref);
  const __m128i v1 = _mm_loadu_si128((const __m128i *)(above_ref + 16));
  const __m128i v2 = _mm_loadu_si128((const __m128i *)(above_ref + 32));
  const __m128i v3 = _mm_loadu_si128((const __m128i *)(above_ref + 48));

  const __m128i s01 =
      _mm_add_epi64(_mm_sad_epu8(v0, zero), _mm_sad_epu8(v1, zero));
  const __m128i s23 =
      _mm_add_epi64(_mm_sad_epu8(v2, zero), _mm_sad_epu8(v3, zero));
  const __m128i s = _mm_add_epi64(s01, s23);
  return (uint32_t)_mm_cvtsi128_si32(s) + (uint32_t)_mm_extract_epi16(s, 4);
}

static AOM_FORCE_INLINE void fill_block_lbd_sse2(uint8_t *dst,
                                                 ptrdiff_t dst_stride,
                                                 uint8_t val, int txwpx,
                                                 int txhpx) {
  assert(txhpx >= 4);
  if (txwpx == 4) {
    assert((txhpx & 3) == 0);
    const uint32_t v = (uint32_t)val * 0x01010101u;
    // Avoid GCC over-unrolling the 4-row fill loop.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      memcpy(dst, &v, 4);
      memcpy(dst + dst_stride, &v, 4);
      dst += dst_stride * 2;
      memcpy(dst, &v, 4);
      memcpy(dst + dst_stride, &v, 4);
      dst += dst_stride * 2;
      txhpx -= 4;
    } while (txhpx != 0);
    return;
  } else if (txwpx == 8) {
    assert((txhpx & 3) == 0);
    const uint64_t v = (uint64_t)val * 0x0101010101010101ULL;
    // Avoid GCC over-unrolling the 4-row fill loop.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      memcpy(dst, &v, 8);
      memcpy(dst + dst_stride, &v, 8);
      dst += dst_stride * 2;
      memcpy(dst, &v, 8);
      memcpy(dst + dst_stride, &v, 8);
      dst += dst_stride * 2;
      txhpx -= 4;
    } while (txhpx != 0);
    return;
  }
  const __m128i v = _mm_set1_epi8((char)val);
  if (LIKELY(txwpx == 16)) {
    assert((txhpx & 3) == 0);
    // Avoid GCC over-unrolling the 4-row fill loop.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      _mm_storeu_si128((__m128i *)dst, v);
      _mm_storeu_si128((__m128i *)(dst + dst_stride), v);
      dst += dst_stride * 2;
      _mm_storeu_si128((__m128i *)dst, v);
      _mm_storeu_si128((__m128i *)(dst + dst_stride), v);
      dst += dst_stride * 2;
      txhpx -= 4;
    } while (txhpx != 0);
  } else if (txwpx == 32) {
    // Widths 32/64 kept for full RTCD TX_SIZES_ALL coverage.
    assert((txhpx & 1) == 0);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      _mm_storeu_si128((__m128i *)dst, v);
      _mm_storeu_si128((__m128i *)(dst + 16), v);
      _mm_storeu_si128((__m128i *)(dst + dst_stride), v);
      _mm_storeu_si128((__m128i *)(dst + dst_stride + 16), v);
      dst += dst_stride * 2;
      txhpx -= 2;
    } while (txhpx != 0);
  } else {
    assert(txwpx == 64);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      _mm_storeu_si128((__m128i *)dst, v);
      _mm_storeu_si128((__m128i *)(dst + 16), v);
      _mm_storeu_si128((__m128i *)(dst + 32), v);
      _mm_storeu_si128((__m128i *)(dst + 48), v);
      dst += dst_stride;
    } while (--txhpx != 0);
  }
}

// Computes 8-bit DC_PRED directly from the reference boundary pixels without
// staging above_row and left_col buffers on the stack.
void av1_predict_dc_block_lbd_sse2(const uint8_t *ref, int ref_stride,
                                   uint8_t *dst, int dst_stride,
                                   TX_SIZE tx_size, int txwpx, int txhpx,
                                   int n_top_px, int n_left_px) {
  assert((unsigned int)tx_size < TX_SIZES_ALL);
  assert(txwpx == tx_size_wide[tx_size] && txhpx == tx_size_high[tx_size]);
  assert(n_top_px >= 0 && n_top_px <= txwpx);
  assert(n_left_px >= 0 && n_left_px <= txhpx);
  uint32_t sum_top = 0;
  if (n_top_px > 0) {
    const uint8_t *const above_ref = ref - ref_stride;
    if (LIKELY(n_top_px == txwpx)) {
      sum_top = sum_above_row_lbd_sse2(above_ref, txwpx);
    } else {
      for (int i = 0; i < n_top_px; ++i) sum_top += above_ref[i];
      sum_top +=
          (uint32_t)above_ref[n_top_px - 1] * (uint32_t)(txwpx - n_top_px);
    }
  }

  uint32_t sum_left = 0;
  if (n_left_px > 0) {
    const uint8_t *const left_ref = ref - 1;
    if (LIKELY(n_left_px == txhpx)) {
      sum_left = av1_sum_left_col_lbd(left_ref, ref_stride, txhpx);
    } else {
      uint8_t last_val = 0;
      for (int i = 0; i < n_left_px; ++i) {
        last_val = left_ref[(ptrdiff_t)i * ref_stride];
        sum_left += last_val;
      }
      sum_left += (uint32_t)last_val * (uint32_t)(txhpx - n_left_px);
    }
  }

  const uint8_t dc_val = av1_dc_val_from_sums_lbd(
      tx_size, txwpx, txhpx, sum_top, sum_left, n_top_px, n_left_px);
  fill_block_lbd_sse2(dst, dst_stride, dc_val, txwpx, txhpx);
}

static AOM_FORCE_INLINE __m128i sse2_bcast8_lbd(uint8_t val) {
  const uint32_t v4 = (uint32_t)val * 0x01010101u;
  return _mm_shuffle_epi32(_mm_cvtsi32_si128((int)v4), 0);
}

static AOM_FORCE_INLINE __m128i sse2_all_ones_lbd(void) {
  const __m128i zero = _mm_setzero_si128();
  return _mm_cmpeq_epi32(zero, zero);
}

static AOM_FORCE_INLINE __m128i shl1_ins0_lbd(__m128i v, uint8_t b0) {
  return _mm_or_si128(_mm_slli_si128(v, 1), _mm_cvtsi32_si128((int)b0));
}

static AOM_FORCE_INLINE __m128i shl1_merge_lbd(__m128i cur, __m128i prev) {
  return _mm_or_si128(_mm_slli_si128(cur, 1), _mm_srli_si128(prev, 15));
}

static AOM_FORCE_INLINE __m128i shl2_merge_lbd(__m128i cur, __m128i prev) {
  return _mm_or_si128(_mm_slli_si128(cur, 2), _mm_srli_si128(prev, 14));
}

static AOM_FORCE_INLINE __m128i shr1_merge_lbd(__m128i lo, __m128i hi) {
  return _mm_or_si128(_mm_srli_si128(lo, 1), _mm_slli_si128(hi, 15));
}

static AOM_FORCE_INLINE __m128i shr2_merge_lbd(__m128i lo, __m128i hi) {
  return _mm_or_si128(_mm_srli_si128(lo, 2), _mm_slli_si128(hi, 14));
}

static AOM_FORCE_INLINE __m128i load_tail_padded_lbd(const uint8_t *src,
                                                     int rem, __m128i v_last) {
  assert(rem == 4 || rem == 8 || rem == 12);
  if (rem == 4) {
    uint32_t u0;
    memcpy(&u0, src, 4);
    return _mm_unpacklo_epi64(
        _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u0), v_last), v_last);
  }
  if (rem == 8) {
    return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)src), v_last);
  }
  uint32_t u2;
  memcpy(&u2, src + 8, 4);
  return _mm_unpacklo_epi64(
      _mm_loadl_epi64((const __m128i *)src),
      _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u2), v_last));
}

static AOM_FORCE_INLINE void store_tail_lbd(uint8_t *dst, __m128i out,
                                            int rem) {
  assert(rem == 4 || rem == 8 || rem == 12);
  if (rem == 8) {
    _mm_storel_epi64((__m128i *)dst, out);
  } else if (rem == 4) {
    const uint32_t u0 = (uint32_t)_mm_cvtsi128_si32(out);
    memcpy(dst, &u0, 4);
  } else {
    _mm_storel_epi64((__m128i *)dst, out);
    const uint32_t u2 = (uint32_t)_mm_cvtsi128_si32(_mm_srli_si128(out, 8));
    memcpy(dst + 8, &u2, 4);
  }
}

// Strength 1: 3-tap kernel {4, 8, 4} / 16 = (a + 2*b + c + 2) >> 2.
// Using pavgb(x, y) = (x + y + 1) >> 1:
//   floor((a + c) / 2) = pavgb(a, c) - ((a ^ c) & 1),
//   pavgb(floor((a + c) / 2), b) = (a + 2*b + c + 2) >> 2 (exact for u8).
static AOM_FORCE_INLINE __m128i filt1_taps_lbd(__m128i a, __m128i b, __m128i c,
                                               const __m128i *one8) {
  const __m128i odd = _mm_and_si128(_mm_xor_si128(a, c), *one8);
  return _mm_avg_epu8(_mm_sub_epi8(_mm_avg_epu8(a, c), odd), b);
}

static AOM_FORCE_INLINE __m128i filt1_vec16_lbd(__m128i cur, __m128i prev,
                                                __m128i next,
                                                const __m128i *one8) {
  return filt1_taps_lbd(shl1_merge_lbd(cur, prev), cur,
                        shr1_merge_lbd(cur, next), one8);
}

// Strength 2: 3-tap kernel {5, 6, 5} / 16:
// (5*a + 6*b + 5*c + 8) >> 4 = (5*(a + b + c) + b + 8) >> 4 (max 4088).
static AOM_FORCE_INLINE __m128i filt2_half_lbd(__m128i a16, __m128i b16,
                                               __m128i c16,
                                               const __m128i *eight) {
  const __m128i abc = _mm_add_epi16(_mm_add_epi16(a16, c16), b16);
  const __m128i sum5 = _mm_add_epi16(_mm_slli_epi16(abc, 2), abc);
  return _mm_srli_epi16(_mm_add_epi16(sum5, _mm_add_epi16(b16, *eight)), 4);
}

// Strength 3: 5-tap kernel {2, 4, 4, 4, 2} / 16:
// (2*(a + e) + 4*(b + c + d) + 8) >> 4 = (a + e + 2*(b + c + d) + 4) >> 3.
static AOM_FORCE_INLINE __m128i
filt3_half_lbd(const __m128i *a16, const __m128i *b16, const __m128i *c16,
               const __m128i *d16, const __m128i *e16, const __m128i *four) {
  const __m128i ae = _mm_add_epi16(*a16, *e16);
  const __m128i bcd = _mm_add_epi16(_mm_add_epi16(*b16, *c16), *d16);
  return _mm_srli_epi16(
      _mm_add_epi16(_mm_add_epi16(ae, *four), _mm_add_epi16(bcd, bcd)), 3);
}

static AOM_FORCE_INLINE __m128i filt2_vec16_lbd(__m128i cur, __m128i prev,
                                                __m128i next,
                                                const __m128i *eight) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i a = shl1_merge_lbd(cur, prev);
  const __m128i c = shr1_merge_lbd(cur, next);
  const __m128i res_lo =
      filt2_half_lbd(_mm_unpacklo_epi8(a, zero), _mm_unpacklo_epi8(cur, zero),
                     _mm_unpacklo_epi8(c, zero), eight);
  const __m128i res_hi =
      filt2_half_lbd(_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(cur, zero),
                     _mm_unpackhi_epi8(c, zero), eight);
  return _mm_packus_epi16(res_lo, res_hi);
}

static AOM_FORCE_INLINE __m128i filt3_vec16_lbd(__m128i cur, __m128i prev,
                                                __m128i next,
                                                const __m128i *four) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i a = shl2_merge_lbd(cur, prev);
  const __m128i b = shl1_merge_lbd(cur, prev);
  const __m128i d = shr1_merge_lbd(cur, next);
  const __m128i e = shr2_merge_lbd(cur, next);
  const __m128i a_lo = _mm_unpacklo_epi8(a, zero);
  const __m128i b_lo = _mm_unpacklo_epi8(b, zero);
  const __m128i c_lo = _mm_unpacklo_epi8(cur, zero);
  const __m128i d_lo = _mm_unpacklo_epi8(d, zero);
  const __m128i e_lo = _mm_unpacklo_epi8(e, zero);
  const __m128i res_lo =
      filt3_half_lbd(&a_lo, &b_lo, &c_lo, &d_lo, &e_lo, four);
  const __m128i a_hi = _mm_unpackhi_epi8(a, zero);
  const __m128i b_hi = _mm_unpackhi_epi8(b, zero);
  const __m128i c_hi = _mm_unpackhi_epi8(cur, zero);
  const __m128i d_hi = _mm_unpackhi_epi8(d, zero);
  const __m128i e_hi = _mm_unpackhi_epi8(e, zero);
  const __m128i res_hi =
      filt3_half_lbd(&a_hi, &b_hi, &c_hi, &d_hi, &e_hi, four);
  return _mm_packus_epi16(res_lo, res_hi);
}

static AOM_FORCE_INLINE void filter_edge_long_lbd(uint8_t *dst,
                                                  const uint8_t *src,
                                                  uint8_t corner, int len,
                                                  int strength,
                                                  const __m128i *k) {
  // Load initial chunk and v_last before writing dst[-1] = corner so dst == src
  // creates no store-to-load aliasing barrier.
  const __m128i v_last = sse2_bcast8_lbd(src[len - 1]);
  __m128i cur = _mm_loadu_si128((const __m128i *)src);
  __m128i prev = sse2_bcast8_lbd(corner);
  dst[-1] = corner;
  int i = 0;
  for (;;) {
    const int rem = len - i;
    // Load lookahead chunk `next` before storing `dst + i` so in-place
    // (dst == src) writes never overwrite src[i + 16] needed for right taps.
    const __m128i next =
        (rem >= 32)  ? _mm_loadu_si128((const __m128i *)(src + i + 16))
        : (rem > 16) ? load_tail_padded_lbd(src + i + 16, rem - 16, v_last)
                     : v_last;
    __m128i out;
    if (strength == 1) {
      out = filt1_vec16_lbd(cur, prev, next, k);
    } else if (strength == 2) {
      out = filt2_vec16_lbd(cur, prev, next, k);
    } else {
      out = filt3_vec16_lbd(cur, prev, next, k);
    }
    if (rem < 16) {
      store_tail_lbd(dst + i, out, rem);
      break;
    }
    _mm_storeu_si128((__m128i *)(dst + i), out);
    if (rem == 16) break;
    prev = cur;
    cur = next;
    i += 16;
  }
}

// Filters src[0 .. len - 1] with seed corner into dst[-1 .. len - 1]
// (writing dst[-1] = corner). dst and src must either alias (dst == src) or
// not overlap.
void av1_filter_intra_edge_from_sse2(uint8_t *dst, const uint8_t *src,
                                     uint8_t corner, int len, int strength) {
  assert(len >= 0 && len <= 128);
  assert(strength >= 0 && strength <= 3);
  if (UNLIKELY(strength == 0 || len <= 0 || (len & 3) != 0)) {
    av1_filter_intra_edge_from_c(dst, src, corner, len, strength);
    return;
  }
  const __m128i zero = _mm_setzero_si128();
  const __m128i ones = sse2_all_ones_lbd();

  if (len <= 8) {
    __m128i c_vec;
    if (len == 8) {
      const __m128i lo = _mm_loadl_epi64((const __m128i *)src);
      const __m128i dup_hi = _mm_unpacklo_epi8(lo, lo);
      const __m128i last_pair = _mm_srli_si128(dup_hi, 14);
      const __m128i v_last = _mm_shufflelo_epi16(last_pair, 0);
      c_vec = _mm_unpacklo_epi64(lo, v_last);
    } else {
      uint32_t u0;
      memcpy(&u0, src, 4);
      const __m128i v_last = sse2_bcast8_lbd((uint8_t)(u0 >> 24));
      c_vec = _mm_unpacklo_epi64(
          _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u0), v_last), v_last);
    }
    const __m128i b_vec = shl1_ins0_lbd(c_vec, corner);
    const __m128i d_vec = _mm_srli_si128(c_vec, 1);
    __m128i out;
    if (strength == 1) {
      const __m128i one8 = _mm_sub_epi8(zero, ones);
      out = filt1_taps_lbd(b_vec, c_vec, d_vec, &one8);
    } else if (strength == 2) {
      const __m128i eight = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 3);
      const __m128i r = filt2_half_lbd(_mm_unpacklo_epi8(b_vec, zero),
                                       _mm_unpacklo_epi8(c_vec, zero),
                                       _mm_unpacklo_epi8(d_vec, zero), &eight);
      out = _mm_packus_epi16(r, r);
    } else {
      const __m128i four = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 2);
      const __m128i a_vec = shl1_ins0_lbd(b_vec, corner);
      const __m128i e_vec = _mm_srli_si128(c_vec, 2);
      const __m128i a_lo = _mm_unpacklo_epi8(a_vec, zero);
      const __m128i b_lo = _mm_unpacklo_epi8(b_vec, zero);
      const __m128i c_lo = _mm_unpacklo_epi8(c_vec, zero);
      const __m128i d_lo = _mm_unpacklo_epi8(d_vec, zero);
      const __m128i e_lo = _mm_unpacklo_epi8(e_vec, zero);
      const __m128i r =
          filt3_half_lbd(&a_lo, &b_lo, &c_lo, &d_lo, &e_lo, &four);
      out = _mm_packus_epi16(r, r);
    }
    dst[-1] = corner;
    if (len == 8) {
      _mm_storel_epi64((__m128i *)dst, out);
    } else {
      const uint32_t u0 = (uint32_t)_mm_cvtsi128_si32(out);
      memcpy(dst, &u0, 4);
    }
    return;
  }

  if (len <= 16) {
    __m128i cur;
    __m128i right_pad;
    if (len == 16) {
      cur = _mm_loadu_si128((const __m128i *)src);
      // shr1_merge_lbd / shr2_merge_lbd only read lanes 0..1 of `right_pad`.
      right_pad = _mm_srli_si128(_mm_unpackhi_epi8(cur, cur), 14);
    } else {
      uint32_t u2;
      memcpy(&u2, src + 8, 4);
      right_pad = sse2_bcast8_lbd((uint8_t)(u2 >> 24));
      cur = _mm_unpacklo_epi64(
          _mm_loadl_epi64((const __m128i *)src),
          _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u2), right_pad));
    }
    // shl1_merge_lbd / shl2_merge_lbd only read lanes 14..15 of `prev`.
    const __m128i prev = _mm_slli_si128(
        _mm_cvtsi32_si128((int)((uint32_t)corner * 0x0101u)), 14);
    __m128i out;
    if (strength == 1) {
      const __m128i one8 = _mm_sub_epi8(zero, ones);
      out = filt1_vec16_lbd(cur, prev, right_pad, &one8);
    } else if (strength == 2) {
      const __m128i eight = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 3);
      out = filt2_vec16_lbd(cur, prev, right_pad, &eight);
    } else {
      const __m128i four = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 2);
      out = filt3_vec16_lbd(cur, prev, right_pad, &four);
    }
    dst[-1] = corner;
    if (len == 16) {
      _mm_storeu_si128((__m128i *)dst, out);
    } else {
      assert(len == 12);
      store_tail_lbd(dst, out, 12);
    }
    return;
  }

  if (strength == 1) {
    const __m128i one8 = _mm_sub_epi8(zero, ones);
    filter_edge_long_lbd(dst, src, corner, len, 1, &one8);
  } else if (strength == 2) {
    const __m128i eight = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 3);
    filter_edge_long_lbd(dst, src, corner, len, 2, &eight);
  } else {
    const __m128i four = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 2);
    filter_edge_long_lbd(dst, src, corner, len, 3, &four);
  }
}

// 4-tap half-sample filter {-1, 9, 9, -1} / 16:
// (-a + 9*(b + c) - d + 8) >> 4, packed via packus_epi16 to clip to [0, 255].
static AOM_FORCE_INLINE __m128i upsample_half_lbd(const __m128i *a16,
                                                  const __m128i *b16,
                                                  const __m128i *c16,
                                                  const __m128i *d16,
                                                  const __m128i *eight) {
  const __m128i bc = _mm_add_epi16(*b16, *c16);
  const __m128i bc9 = _mm_add_epi16(bc, _mm_slli_epi16(bc, 3));
  const __m128i ad = _mm_sub_epi16(*eight, _mm_add_epi16(*a16, *d16));
  return _mm_srai_epi16(_mm_add_epi16(bc9, ad), 4);
}

// Copies/upsamples sz samples from src[0..sz-1] with left boundary `corner`,
// writing 2*sz + 1 output bytes to dst[-2 .. 2*sz - 2]. dst and src must
// either alias (dst == src) or not overlap.
void av1_upsample_intra_edge_from_sse2(uint8_t *dst, const uint8_t *src,
                                       uint8_t corner, int sz) {
  assert(sz >= 4 && sz <= 16);
  if (UNLIKELY(sz != 4 && sz != 8 && sz != 12 && sz != 16)) {
    av1_upsample_intra_edge_from_c(dst, src, corner, sz);
    return;
  }
  const __m128i zero = _mm_setzero_si128();
  const __m128i ones = sse2_all_ones_lbd();
  const __m128i eight = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 3);

  if (sz <= 8) {
    const int tl2 = (int)((uint32_t)corner * 0x0101u);
    __m128i v;
    int last_b;
    if (sz == 4) {
      uint32_t u;
      memcpy(&u, src, 4);
      last_b = (int)(u >> 24);
      const uint32_t pad = (uint32_t)last_b * 0x01010101u;
      v = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u),
                             _mm_cvtsi32_si128((int)pad));
    } else {
      v = _mm_loadl_epi64((const __m128i *)src);
      last_b = _mm_extract_epi16(v, 3) >> 8;
    }
    __m128i ext = _mm_or_si128(_mm_cvtsi32_si128(tl2), _mm_slli_si128(v, 2));
    // ext[10] provides the clamped right-tail sample for lane 7; ext[11] is
    // unread.
    ext = _mm_insert_epi16(ext, (int16_t)last_b, 5);
    const __m128i a16 = _mm_unpacklo_epi8(ext, zero);
    const __m128i b16 = _mm_unpacklo_epi8(_mm_srli_si128(ext, 1), zero);
    const __m128i c16 = _mm_unpacklo_epi8(v, zero);
    const __m128i d16 = _mm_unpacklo_epi8(_mm_srli_si128(ext, 3), zero);
    const __m128i s16 = upsample_half_lbd(&a16, &b16, &c16, &d16, &eight);
    const __m128i s8 = _mm_packus_epi16(s16, s16);
    const __m128i out = _mm_unpacklo_epi8(s8, v);
    // Start the vector store at dst - 2 (including corner in lane 0) so
    // av1_dr_prediction_z2's 16-byte loads at above - 2 / left - 2 forward
    // cleanly without a split-store STLF stall.
    const __m128i out_m2 = shl1_ins0_lbd(out, corner);
    if (sz == 4) {
      _mm_storel_epi64((__m128i *)(dst - 2), out_m2);
      dst[6] = (uint8_t)last_b;
    } else {
      _mm_storeu_si128((__m128i *)(dst - 2), out_m2);
      dst[14] = (uint8_t)last_b;
    }
    return;
  }

  __m128i c;
  if (sz == 12) {
    uint32_t u2;
    memcpy(&u2, src + 8, 4);
    const uint32_t pad = (u2 >> 24) * 0x01010101u;
    const __m128i lo = _mm_loadl_epi64((const __m128i *)src);
    const __m128i hi = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u2),
                                          _mm_cvtsi32_si128((int)pad));
    c = _mm_unpacklo_epi64(lo, hi);
  } else {
    c = _mm_loadu_si128((const __m128i *)src);
  }
  const __m128i b = shl1_ins0_lbd(c, corner);
  const __m128i a = shl1_ins0_lbd(b, corner);
  const __m128i c_sr1 = _mm_srli_si128(c, 1);
  const __m128i d_lo = _mm_unpacklo_epi8(c_sr1, zero);
  // High unpacked words hold [c9..c15, 0]; duplicate c15 (word 6) into word 7.
  const __m128i d_hi = _mm_shufflehi_epi16(_mm_unpackhi_epi8(c_sr1, zero),
                                           _MM_SHUFFLE(2, 2, 1, 0));

  const __m128i a_lo = _mm_unpacklo_epi8(a, zero);
  const __m128i b_lo = _mm_unpacklo_epi8(b, zero);
  const __m128i c_lo = _mm_unpacklo_epi8(c, zero);
  const __m128i s_lo = upsample_half_lbd(&a_lo, &b_lo, &c_lo, &d_lo, &eight);
  const __m128i a_hi = _mm_unpackhi_epi8(a, zero);
  const __m128i b_hi = _mm_unpackhi_epi8(b, zero);
  const __m128i c_hi = _mm_unpackhi_epi8(c, zero);
  const __m128i s_hi = upsample_half_lbd(&a_hi, &b_hi, &c_hi, &d_hi, &eight);
  const __m128i s8 = _mm_packus_epi16(s_lo, s_hi);

  dst[-2] = corner;
  _mm_storeu_si128((__m128i *)(dst - 1), _mm_unpacklo_epi8(s8, c));
  const __m128i out_hi = _mm_unpackhi_epi8(s8, c);
  if (sz == 12) {
    _mm_storel_epi64((__m128i *)(dst + 15), out_hi);
  } else {
    _mm_storeu_si128((__m128i *)(dst + 15), out_hi);
  }
}
