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
#include <immintrin.h>  // AVX2
#include <limits.h>
#include <string.h>

#include "config/aom_dsp_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/blend.h"
#include "aom_dsp/x86/synonyms_avx2.h"

static AOM_FORCE_INLINE void aggregate_and_store_sum(uint32_t res[4],
                                                     const __m256i *sum_ref0,
                                                     const __m256i *sum_ref1,
                                                     const __m256i *sum_ref2,
                                                     const __m256i *sum_ref3) {
  // In sum_ref-i the result is saved in the first 4 bytes and the other 4
  // bytes are zeroed.
  // merge sum_ref0 and sum_ref1 also sum_ref2 and sum_ref3
  // 0, 1, 0, 1 and 2, 3, 2, 3 in each 128-bit lane
  const __m256i s01 =
      _mm256_or_si256(*sum_ref0, _mm256_slli_epi64(*sum_ref1, 32));
  const __m256i s23 =
      _mm256_or_si256(*sum_ref2, _mm256_slli_epi64(*sum_ref3, 32));
  // sum the two 64-bit halves of each 128-bit lane: 0, 1 in the low half of
  // t01 and 2, 3 in the high half of t23
  const __m256i t01 = _mm256_add_epi32(s01, _mm256_srli_si256(s01, 8));
  const __m256i t23 = _mm256_add_epi32(s23, _mm256_slli_si256(s23, 8));
  // 0, 1, 2, 3
  const __m256i all = _mm256_blend_epi32(t01, t23, 0xcc);

  // add the low 128 bit to the high 128 bit
  const __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(all),
                                    _mm256_extracti128_si256(all, 1));

  _mm_storeu_si128((__m128i *)(res), sum);
}

static AOM_FORCE_INLINE void aom_sadMxNx4d_avx2(
    int M, int N, const uint8_t *src, int src_stride,
    const uint8_t *const ref[4], int ref_stride, uint32_t res[4]) {
  __m256i src_reg, ref0_reg, ref1_reg, ref2_reg, ref3_reg;
  __m256i sum_ref0, sum_ref1, sum_ref2, sum_ref3;
  int i, j;
  const uint8_t *ref0, *ref1, *ref2, *ref3;

  ref0 = ref[0];
  ref1 = ref[1];
  ref2 = ref[2];
  ref3 = ref[3];

  src_reg = _mm256_loadu_si256((const __m256i *)src);
  sum_ref0 =
      _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)ref0), src_reg);
  sum_ref1 =
      _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)ref1), src_reg);
  sum_ref2 =
      _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)ref2), src_reg);
  sum_ref3 =
      _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)ref3), src_reg);
  for (j = 32; j < M; j += 32) {
    src_reg = _mm256_loadu_si256((const __m256i *)(src + j));
    ref0_reg = _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(ref0 + j)),
                               src_reg);
    ref1_reg = _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(ref1 + j)),
                               src_reg);
    ref2_reg = _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(ref2 + j)),
                               src_reg);
    ref3_reg = _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(ref3 + j)),
                               src_reg);
    sum_ref0 = _mm256_add_epi32(sum_ref0, ref0_reg);
    sum_ref1 = _mm256_add_epi32(sum_ref1, ref1_reg);
    sum_ref2 = _mm256_add_epi32(sum_ref2, ref2_reg);
    sum_ref3 = _mm256_add_epi32(sum_ref3, ref3_reg);
  }
  src += src_stride;
  ref0 += ref_stride;
  ref1 += ref_stride;
  ref2 += ref_stride;
  ref3 += ref_stride;

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 2
#endif
  for (i = 1; i < N; i++) {
    for (j = 0; j < M; j += 32) {
      // load src and all refs
      src_reg = _mm256_loadu_si256((const __m256i *)(src + j));
      ref0_reg = _mm256_loadu_si256((const __m256i *)(ref0 + j));
      ref1_reg = _mm256_loadu_si256((const __m256i *)(ref1 + j));
      ref2_reg = _mm256_loadu_si256((const __m256i *)(ref2 + j));
      ref3_reg = _mm256_loadu_si256((const __m256i *)(ref3 + j));

      // sum of the absolute differences between every ref-i to src
      ref0_reg = _mm256_sad_epu8(ref0_reg, src_reg);
      ref1_reg = _mm256_sad_epu8(ref1_reg, src_reg);
      ref2_reg = _mm256_sad_epu8(ref2_reg, src_reg);
      ref3_reg = _mm256_sad_epu8(ref3_reg, src_reg);
      // sum every ref-i
      sum_ref0 = _mm256_add_epi32(sum_ref0, ref0_reg);
      sum_ref1 = _mm256_add_epi32(sum_ref1, ref1_reg);
      sum_ref2 = _mm256_add_epi32(sum_ref2, ref2_reg);
      sum_ref3 = _mm256_add_epi32(sum_ref3, ref3_reg);
    }
    src += src_stride;
    ref0 += ref_stride;
    ref1 += ref_stride;
    ref2 += ref_stride;
    ref3 += ref_stride;
  }

  aggregate_and_store_sum(res, &sum_ref0, &sum_ref1, &sum_ref2, &sum_ref3);
}

static AOM_FORCE_INLINE void aom_sadMxNx3d_avx2(
    int M, int N, const uint8_t *src, int src_stride,
    const uint8_t *const ref[4], int ref_stride, uint32_t res[4]) {
  __m256i src_reg, ref0_reg, ref1_reg, ref2_reg;
  __m256i sum_ref0, sum_ref1, sum_ref2;
  int i, j;
  const uint8_t *ref0, *ref1, *ref2;
  const __m256i zero = _mm256_setzero_si256();

  ref0 = ref[0];
  ref1 = ref[1];
  ref2 = ref[2];
  sum_ref0 = _mm256_setzero_si256();
  sum_ref2 = _mm256_setzero_si256();
  sum_ref1 = _mm256_setzero_si256();

  for (i = 0; i < N; i++) {
    for (j = 0; j < M; j += 32) {
      // load src and all refs
      src_reg = _mm256_loadu_si256((const __m256i *)(src + j));
      ref0_reg = _mm256_loadu_si256((const __m256i *)(ref0 + j));
      ref1_reg = _mm256_loadu_si256((const __m256i *)(ref1 + j));
      ref2_reg = _mm256_loadu_si256((const __m256i *)(ref2 + j));

      // sum of the absolute differences between every ref-i to src
      ref0_reg = _mm256_sad_epu8(ref0_reg, src_reg);
      ref1_reg = _mm256_sad_epu8(ref1_reg, src_reg);
      ref2_reg = _mm256_sad_epu8(ref2_reg, src_reg);
      // sum every ref-i
      sum_ref0 = _mm256_add_epi32(sum_ref0, ref0_reg);
      sum_ref1 = _mm256_add_epi32(sum_ref1, ref1_reg);
      sum_ref2 = _mm256_add_epi32(sum_ref2, ref2_reg);
    }
    src += src_stride;
    ref0 += ref_stride;
    ref1 += ref_stride;
    ref2 += ref_stride;
  }
  aggregate_and_store_sum(res, &sum_ref0, &sum_ref1, &sum_ref2, &zero);
}

#define SADMXN_AVX2(m, n)                                                      \
  void aom_sad##m##x##n##x4d_avx2(const uint8_t *src, int src_stride,          \
                                  const uint8_t *const ref[4], int ref_stride, \
                                  uint32_t res[4]) {                           \
    aom_sadMxNx4d_avx2(m, n, src, src_stride, ref, ref_stride, res);           \
  }                                                                            \
  void aom_sad##m##x##n##x3d_avx2(const uint8_t *src, int src_stride,          \
                                  const uint8_t *const ref[4], int ref_stride, \
                                  uint32_t res[4]) {                           \
    aom_sadMxNx3d_avx2(m, n, src, src_stride, ref, ref_stride, res);           \
  }

SADMXN_AVX2(32, 16)
SADMXN_AVX2(32, 32)
SADMXN_AVX2(32, 64)

#if !CONFIG_HIGHWAY
SADMXN_AVX2(64, 32)
SADMXN_AVX2(64, 64)
SADMXN_AVX2(64, 128)

SADMXN_AVX2(128, 64)
SADMXN_AVX2(128, 128)
#endif

#if !CONFIG_REALTIME_ONLY
SADMXN_AVX2(32, 8)
SADMXN_AVX2(64, 16)
#endif  // !CONFIG_REALTIME_ONLY

#define SAD_SKIP_MXN_AVX2(m, n)                                             \
  void aom_sad_skip_##m##x##n##x4d_avx2(const uint8_t *src, int src_stride, \
                                        const uint8_t *const ref[4],        \
                                        int ref_stride, uint32_t res[4]) {  \
    aom_sadMxNx4d_avx2(m, ((n) >> 1), src, 2 * src_stride, ref,             \
                       2 * ref_stride, res);                                \
    res[0] <<= 1;                                                           \
    res[1] <<= 1;                                                           \
    res[2] <<= 1;                                                           \
    res[3] <<= 1;                                                           \
  }

SAD_SKIP_MXN_AVX2(32, 16)
SAD_SKIP_MXN_AVX2(32, 32)
SAD_SKIP_MXN_AVX2(32, 64)

#if !CONFIG_HIGHWAY
SAD_SKIP_MXN_AVX2(64, 32)
SAD_SKIP_MXN_AVX2(64, 64)
SAD_SKIP_MXN_AVX2(64, 128)

SAD_SKIP_MXN_AVX2(128, 64)
SAD_SKIP_MXN_AVX2(128, 128)
#endif

#if !CONFIG_REALTIME_ONLY
SAD_SKIP_MXN_AVX2(64, 16)
#endif  // !CONFIG_REALTIME_ONLY

static AOM_FORCE_INLINE void aom_sad16xNx3d_avx2(int N, const uint8_t *src,
                                                 int src_stride,
                                                 const uint8_t *const ref[4],
                                                 int ref_stride,
                                                 uint32_t res[4]) {
  __m256i src_reg, ref0_reg, ref1_reg, ref2_reg;
  __m256i sum_ref0, sum_ref1, sum_ref2;
  const uint8_t *ref0, *ref1, *ref2;
  const __m256i zero = _mm256_setzero_si256();
  assert(N % 2 == 0);

  ref0 = ref[0];
  ref1 = ref[1];
  ref2 = ref[2];

  src_reg = yy_loadu2_128(src + src_stride, src);
  sum_ref0 = _mm256_sad_epu8(yy_loadu2_128(ref0 + ref_stride, ref0), src_reg);
  sum_ref1 = _mm256_sad_epu8(yy_loadu2_128(ref1 + ref_stride, ref1), src_reg);
  sum_ref2 = _mm256_sad_epu8(yy_loadu2_128(ref2 + ref_stride, ref2), src_reg);
  src += 2 * src_stride;
  ref0 += 2 * ref_stride;
  ref1 += 2 * ref_stride;
  ref2 += 2 * ref_stride;

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 2
#endif
  for (int i = 2; i < N; i += 2) {
    // load src and all refs
    src_reg = yy_loadu2_128(src + src_stride, src);
    ref0_reg = yy_loadu2_128(ref0 + ref_stride, ref0);
    ref1_reg = yy_loadu2_128(ref1 + ref_stride, ref1);
    ref2_reg = yy_loadu2_128(ref2 + ref_stride, ref2);

    // sum of the absolute differences between every ref-i to src
    ref0_reg = _mm256_sad_epu8(ref0_reg, src_reg);
    ref1_reg = _mm256_sad_epu8(ref1_reg, src_reg);
    ref2_reg = _mm256_sad_epu8(ref2_reg, src_reg);

    // sum every ref-i
    sum_ref0 = _mm256_add_epi32(sum_ref0, ref0_reg);
    sum_ref1 = _mm256_add_epi32(sum_ref1, ref1_reg);
    sum_ref2 = _mm256_add_epi32(sum_ref2, ref2_reg);

    src += 2 * src_stride;
    ref0 += 2 * ref_stride;
    ref1 += 2 * ref_stride;
    ref2 += 2 * ref_stride;
  }

  aggregate_and_store_sum(res, &sum_ref0, &sum_ref1, &sum_ref2, &zero);
}

static AOM_FORCE_INLINE void aom_sad16xNx4d_avx2(int N, const uint8_t *src,
                                                 int src_stride,
                                                 const uint8_t *const ref[4],
                                                 int ref_stride,
                                                 uint32_t res[4]) {
  __m256i src_reg, ref0_reg, ref1_reg, ref2_reg, ref3_reg;
  __m256i sum_ref0, sum_ref1, sum_ref2, sum_ref3;
  const uint8_t *ref0, *ref1, *ref2, *ref3;
  assert(N % 2 == 0);

  ref0 = ref[0];
  ref1 = ref[1];
  ref2 = ref[2];
  ref3 = ref[3];

  src_reg = yy_loadu2_128(src + src_stride, src);
  sum_ref0 = _mm256_sad_epu8(yy_loadu2_128(ref0 + ref_stride, ref0), src_reg);
  sum_ref1 = _mm256_sad_epu8(yy_loadu2_128(ref1 + ref_stride, ref1), src_reg);
  sum_ref2 = _mm256_sad_epu8(yy_loadu2_128(ref2 + ref_stride, ref2), src_reg);
  sum_ref3 = _mm256_sad_epu8(yy_loadu2_128(ref3 + ref_stride, ref3), src_reg);
  src += 2 * src_stride;
  ref0 += 2 * ref_stride;
  ref1 += 2 * ref_stride;
  ref2 += 2 * ref_stride;
  ref3 += 2 * ref_stride;
#if defined(__GNUC__) && !defined(__clang__)
  __asm__(""
          : "+r"(src), "+r"(ref0), "+r"(ref1), "+r"(ref2), "+r"(ref3),
            "+x"(sum_ref0), "+x"(sum_ref1), "+x"(sum_ref2), "+x"(sum_ref3));
#pragma GCC unroll 2
#endif
  for (int i = 2; i < N; i += 2) {
    // load src and all refs
    src_reg = yy_loadu2_128(src + src_stride, src);
    ref0_reg = yy_loadu2_128(ref0 + ref_stride, ref0);
    ref1_reg = yy_loadu2_128(ref1 + ref_stride, ref1);
    ref2_reg = yy_loadu2_128(ref2 + ref_stride, ref2);
    ref3_reg = yy_loadu2_128(ref3 + ref_stride, ref3);

    // sum of the absolute differences between every ref-i to src
    ref0_reg = _mm256_sad_epu8(ref0_reg, src_reg);
    ref1_reg = _mm256_sad_epu8(ref1_reg, src_reg);
    ref2_reg = _mm256_sad_epu8(ref2_reg, src_reg);
    ref3_reg = _mm256_sad_epu8(ref3_reg, src_reg);

    // sum every ref-i
    sum_ref0 = _mm256_add_epi32(sum_ref0, ref0_reg);
    sum_ref1 = _mm256_add_epi32(sum_ref1, ref1_reg);
    sum_ref2 = _mm256_add_epi32(sum_ref2, ref2_reg);
    sum_ref3 = _mm256_add_epi32(sum_ref3, ref3_reg);

    src += 2 * src_stride;
    ref0 += 2 * ref_stride;
    ref1 += 2 * ref_stride;
    ref2 += 2 * ref_stride;
    ref3 += 2 * ref_stride;
#if defined(__GNUC__) && !defined(__clang__)
    __asm__(""
            : "+r"(src), "+r"(ref0), "+r"(ref1), "+r"(ref2), "+r"(ref3),
              "+x"(sum_ref0), "+x"(sum_ref1), "+x"(sum_ref2), "+x"(sum_ref3));
#endif
  }

  aggregate_and_store_sum(res, &sum_ref0, &sum_ref1, &sum_ref2, &sum_ref3);
}

#define SAD16XNX3_AVX2(n)                                                   \
  void aom_sad16x##n##x3d_avx2(const uint8_t *src, int src_stride,          \
                               const uint8_t *const ref[4], int ref_stride, \
                               uint32_t res[4]) {                           \
    aom_sad16xNx3d_avx2(n, src, src_stride, ref, ref_stride, res);          \
  }
#define SAD16XNX4_AVX2(n)                                                   \
  void aom_sad16x##n##x4d_avx2(const uint8_t *src, int src_stride,          \
                               const uint8_t *const ref[4], int ref_stride, \
                               uint32_t res[4]) {                           \
    aom_sad16xNx4d_avx2(n, src, src_stride, ref, ref_stride, res);          \
  }

SAD16XNX4_AVX2(32)
SAD16XNX4_AVX2(16)
SAD16XNX4_AVX2(8)

SAD16XNX3_AVX2(32)
SAD16XNX3_AVX2(16)
SAD16XNX3_AVX2(8)

#if !CONFIG_REALTIME_ONLY
SAD16XNX3_AVX2(64)
SAD16XNX3_AVX2(4)

SAD16XNX4_AVX2(64)
SAD16XNX4_AVX2(4)

#endif  // !CONFIG_REALTIME_ONLY

#define SAD_SKIP_16XN_AVX2(n)                                                 \
  void aom_sad_skip_16x##n##x4d_avx2(const uint8_t *src, int src_stride,      \
                                     const uint8_t *const ref[4],             \
                                     int ref_stride, uint32_t res[4]) {       \
    aom_sad16xNx4d_avx2(((n) >> 1), src, 2 * src_stride, ref, 2 * ref_stride, \
                        res);                                                 \
    res[0] <<= 1;                                                             \
    res[1] <<= 1;                                                             \
    res[2] <<= 1;                                                             \
    res[3] <<= 1;                                                             \
  }

SAD_SKIP_16XN_AVX2(32)
SAD_SKIP_16XN_AVX2(16)

#if !CONFIG_REALTIME_ONLY
SAD_SKIP_16XN_AVX2(64)
#endif  // !CONFIG_REALTIME_ONLY

// Reduces 4 _mm256_sad_epu8 accumulators (each holding 4 non-negative uint32s
// at even dwords 0, 2, 4, 6 with odd dwords == 0) into 4 packed uint32s.
static AOM_FORCE_INLINE __m128i sad4d_reduce_256(const __m256i s0,
                                                 const __m256i s1,
                                                 const __m256i s2,
                                                 const __m256i s3) {
  const __m256i s01 = _mm256_or_si256(s0, _mm256_slli_epi64(s1, 32));
  const __m256i s23 = _mm256_or_si256(s2, _mm256_slli_epi64(s3, 32));
  const __m256i t01 = _mm256_add_epi32(s01, _mm256_srli_si256(s01, 8));
  const __m256i t23 = _mm256_add_epi32(s23, _mm256_slli_si256(s23, 8));
  const __m256i all = _mm256_blend_epi32(t01, t23, 0xcc);
  return _mm_add_epi32(_mm256_castsi256_si128(all),
                       _mm256_extracti128_si256(all, 1));
}

static AOM_FORCE_INLINE __m128i sad4d_reduce_128(const __m128i s0,
                                                 const __m128i s1,
                                                 const __m128i s2,
                                                 const __m128i s3) {
  const __m128i s01 = _mm_hadd_epi32(s0, s1);
  const __m128i s23 = _mm_hadd_epi32(s2, s3);
  return _mm_hadd_epi32(s01, s23);
}

// Returns a 4-bit mask with bit k set iff cur[k] < vthresh. Both operands must
// be in [0, INT_MAX].
static AOM_FORCE_INLINE int sad4d_below_mask(const __m128i cur,
                                             const __m128i vthresh) {
  return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(vthresh, cur)));
}

static AOM_FORCE_INLINE int sad4d_finish_256(const __m256i s0, const __m256i s1,
                                             const __m256i s2, const __m256i s3,
                                             const __m128i vthresh,
                                             uint32_t res[4]) {
  const __m128i cur = sad4d_reduce_256(s0, s1, s2, s3);
  const int mask = sad4d_below_mask(cur, vthresh);
  if (mask) _mm_storeu_si128((__m128i *)res, cur);
  return mask;
}

static AOM_FORCE_INLINE int sad4d_finish_128(const __m128i s0, const __m128i s1,
                                             const __m128i s2, const __m128i s3,
                                             const __m128i vthresh,
                                             uint32_t res[4]) {
  const __m128i cur = sad4d_reduce_128(s0, s1, s2, s3);
  const int mask = sad4d_below_mask(cur, vthresh);
  if (mask) _mm_storeu_si128((__m128i *)res, cur);
  return mask;
}

static AOM_FORCE_INLINE __m256i load_2x16_sad(const uint8_t *p, int s) {
  return _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)p)),
      _mm_loadu_si128((const __m128i *)(p + s)), 1);
}

static AOM_FORCE_INLINE __m128i load_2x8_sad(const uint8_t *p, int s) {
  return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)p),
                            _mm_loadl_epi64((const __m128i *)(p + s)));
}

static AOM_FORCE_INLINE __m256i load_4x8_sad(const uint8_t *p, int s) {
  const __m128i lo = load_2x8_sad(p, s);
  const __m128i hi = load_2x8_sad(p + 2 * s, s);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static AOM_FORCE_INLINE __m128i load_4x4_sad(const uint8_t *p, int s) {
  int32_t v0, v1, v2, v3;
  memcpy(&v0, p, 4);
  memcpy(&v1, p + s, 4);
  memcpy(&v2, p + 2 * s, 4);
  memcpy(&v3, p + 3 * s, 4);
  return _mm_setr_epi32(v0, v1, v2, v3);
}

#define SAD4_ROW_32(off)                                                       \
  do {                                                                         \
    const __m256i _sv = _mm256_loadu_si256((const __m256i *)(src + (off)));    \
    s0 = _mm256_add_epi32(                                                     \
        s0, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(r0 + (off))), \
                            _sv));                                             \
    s1 = _mm256_add_epi32(                                                     \
        s1, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(r1 + (off))), \
                            _sv));                                             \
    s2 = _mm256_add_epi32(                                                     \
        s2, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(r2 + (off))), \
                            _sv));                                             \
    s3 = _mm256_add_epi32(                                                     \
        s3, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(r3 + (off))), \
                            _sv));                                             \
  } while (0)

// Fallback for w <= 8 (w == 4 or 8, h a multiple of 4). Small blocks are cheap
// enough that no early termination is attempted.
static AOM_NOINLINE int sad_x4d_thresh_small_avx2(
    const uint8_t *src, int src_stride, const uint8_t *const ref[4],
    int ref_stride, int w, int h, const __m128i vthresh, uint32_t res[4]) {
  const uint8_t *r0 = ref[0], *r1 = ref[1], *r2 = ref[2], *r3 = ref[3];
  if (w == 8) {
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    for (int y = 0; y < h; y += 4) {
      const __m256i sv = load_4x8_sad(src, src_stride);
      s0 = _mm256_add_epi32(s0,
                            _mm256_sad_epu8(load_4x8_sad(r0, ref_stride), sv));
      s1 = _mm256_add_epi32(s1,
                            _mm256_sad_epu8(load_4x8_sad(r1, ref_stride), sv));
      s2 = _mm256_add_epi32(s2,
                            _mm256_sad_epu8(load_4x8_sad(r2, ref_stride), sv));
      s3 = _mm256_add_epi32(s3,
                            _mm256_sad_epu8(load_4x8_sad(r3, ref_stride), sv));
      src += 4 * src_stride;
      r0 += 4 * ref_stride;
      r1 += 4 * ref_stride;
      r2 += 4 * ref_stride;
      r3 += 4 * ref_stride;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }
  __m128i q0 = _mm_setzero_si128(), q1 = _mm_setzero_si128();
  __m128i q2 = _mm_setzero_si128(), q3 = _mm_setzero_si128();
  for (int y = 0; y < h; y += 4) {
    const __m128i sv = load_4x4_sad(src, src_stride);
    q0 = _mm_add_epi32(q0, _mm_sad_epu8(load_4x4_sad(r0, ref_stride), sv));
    q1 = _mm_add_epi32(q1, _mm_sad_epu8(load_4x4_sad(r1, ref_stride), sv));
    q2 = _mm_add_epi32(q2, _mm_sad_epu8(load_4x4_sad(r2, ref_stride), sv));
    q3 = _mm_add_epi32(q3, _mm_sad_epu8(load_4x4_sad(r3, ref_stride), sv));
    src += 4 * src_stride;
    r0 += 4 * ref_stride;
    r1 += 4 * ref_stride;
    r2 += 4 * ref_stride;
    r3 += 4 * ref_stride;
  }
  return sad4d_finish_128(q0, q1, q2, q3, vthresh, res);
}

// Thresholded 4-way SAD with early termination. Supports w in
// {4, 8, 16, 32, 64, 128}, with h a multiple of 4. The threshold is checked
// every 8 rows for w >= 64 and every 16 rows for w <= 32, which keeps the
// reduction overhead small. Because partial SADs never decrease, an early
// exit always agrees with the result of the full computation, so the return
// value and sad_array match aom_sad_x4d_thresh_c() exactly.
int aom_sad_x4d_thresh_avx2(const uint8_t *src, int src_stride,
                            const uint8_t *const ref[4], int ref_stride, int w,
                            int h, unsigned int thresh, uint32_t res[4]) {
  if (thresh == 0) return 0;
  // SADs are far below INT_MAX, so clamping the threshold does not change any
  // comparison and allows a signed 32-bit compare.
  const int t_clamped =
      (thresh > (unsigned int)INT_MAX) ? INT_MAX : (int)thresh;
  const __m128i vthresh = _mm_set1_epi32(t_clamped);
  if (w < 16) {
    return sad_x4d_thresh_small_avx2(src, src_stride, ref, ref_stride, w, h,
                                     vthresh, res);
  }
  const uint8_t *r0 = ref[0], *r1 = ref[1], *r2 = ref[2], *r3 = ref[3];
  __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
  __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

  if (w == 64) {
    int rem = h;
    for (;;) {
      const int chunk = rem >= 8 ? 8 : rem;
      for (int k = 0; k < chunk; ++k) {
        SAD4_ROW_32(0);
        SAD4_ROW_32(32);
        src += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
      }
      rem -= chunk;
      if (rem == 0) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }

  if (w == 128) {
    int rem = h;
    for (;;) {
      const int chunk = rem >= 8 ? 8 : rem;
      for (int k = 0; k < chunk; ++k) {
        SAD4_ROW_32(0);
        SAD4_ROW_32(32);
        SAD4_ROW_32(64);
        SAD4_ROW_32(96);
        src += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
      }
      rem -= chunk;
      if (rem == 0) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }

  if (w == 32) {
    int rem = h;
    for (;;) {
      const int chunk = rem >= 16 ? 16 : rem;
      for (int k = 0; k < chunk; ++k) {
        SAD4_ROW_32(0);
        src += src_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
      }
      rem -= chunk;
      if (rem == 0) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }

  // w == 16: process 2 rows per iteration and check every 16 rows.
  const int ss2 = 2 * src_stride, rs2 = 2 * ref_stride;
  int rem = h;
  for (;;) {
    const int chunk = rem >= 16 ? 16 : rem;
    for (int k = 0; k < chunk; k += 2) {
      const __m256i sv = load_2x16_sad(src, src_stride);
      s0 = _mm256_add_epi32(s0,
                            _mm256_sad_epu8(load_2x16_sad(r0, ref_stride), sv));
      s1 = _mm256_add_epi32(s1,
                            _mm256_sad_epu8(load_2x16_sad(r1, ref_stride), sv));
      s2 = _mm256_add_epi32(s2,
                            _mm256_sad_epu8(load_2x16_sad(r2, ref_stride), sv));
      s3 = _mm256_add_epi32(s3,
                            _mm256_sad_epu8(load_2x16_sad(r3, ref_stride), sv));
      src += ss2;
      r0 += rs2;
      r1 += rs2;
      r2 += rs2;
      r3 += rs2;
    }
    rem -= chunk;
    if (rem == 0) break;
    if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh)) return 0;
  }
  return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
}
#undef SAD4_ROW_32

// Thresholded 4-way compound average SAD: the SAD of src against
// avg(ref[k], second_pred) for each k. second_pred (sp) has a stride of w.
// Return value and sad_array match aom_sad_avg_x4d_thresh_c() exactly.
int aom_sad_avg_x4d_thresh_avx2(const uint8_t *src, int src_stride,
                                const uint8_t *const ref[4], int ref_stride,
                                const uint8_t *sp, int w, int h,
                                unsigned int thresh, uint32_t res[4]) {
  if (thresh == 0) return 0;
  const int t_clamped =
      (thresh > (unsigned int)INT_MAX) ? INT_MAX : (int)thresh;
  const __m128i vthresh = _mm_set1_epi32(t_clamped);
  const uint8_t *r0 = ref[0], *r1 = ref[1], *r2 = ref[2], *r3 = ref[3];
  __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
  __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

  if (w >= 32) {
    const int step = (w >= 64) ? 8 : 16;
    int y = 0;
    for (;;) {
      const int next = y + step;
      const int lim = next < h ? next : h;
      for (; y < lim; ++y) {
        for (int x = 0; x < w; x += 32) {
          const __m256i sv = _mm256_loadu_si256((const __m256i *)(src + x));
          const __m256i pv = _mm256_loadu_si256((const __m256i *)(sp + x));
          s0 = _mm256_add_epi32(
              s0, _mm256_sad_epu8(
                      _mm256_avg_epu8(
                          _mm256_loadu_si256((const __m256i *)(r0 + x)), pv),
                      sv));
          s1 = _mm256_add_epi32(
              s1, _mm256_sad_epu8(
                      _mm256_avg_epu8(
                          _mm256_loadu_si256((const __m256i *)(r1 + x)), pv),
                      sv));
          s2 = _mm256_add_epi32(
              s2, _mm256_sad_epu8(
                      _mm256_avg_epu8(
                          _mm256_loadu_si256((const __m256i *)(r2 + x)), pv),
                      sv));
          s3 = _mm256_add_epi32(
              s3, _mm256_sad_epu8(
                      _mm256_avg_epu8(
                          _mm256_loadu_si256((const __m256i *)(r3 + x)), pv),
                      sv));
        }
        src += src_stride;
        sp += w;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
      }
      if (y >= h) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }

  if (w == 16) {
    const int ss2 = 2 * src_stride, rs2 = 2 * ref_stride;
    int y = 0;
    for (;;) {
      const int lim = (y + 8 < h) ? (y + 8) : h;
      for (; y < lim; y += 2) {
        const __m256i sv = load_2x16_sad(src, src_stride);
        const __m256i pv = _mm256_loadu_si256((const __m256i *)sp);
        s0 = _mm256_add_epi32(
            s0, _mm256_sad_epu8(
                    _mm256_avg_epu8(load_2x16_sad(r0, ref_stride), pv), sv));
        s1 = _mm256_add_epi32(
            s1, _mm256_sad_epu8(
                    _mm256_avg_epu8(load_2x16_sad(r1, ref_stride), pv), sv));
        s2 = _mm256_add_epi32(
            s2, _mm256_sad_epu8(
                    _mm256_avg_epu8(load_2x16_sad(r2, ref_stride), pv), sv));
        s3 = _mm256_add_epi32(
            s3, _mm256_sad_epu8(
                    _mm256_avg_epu8(load_2x16_sad(r3, ref_stride), pv), sv));
        src += ss2;
        sp += 32;
        r0 += rs2;
        r1 += rs2;
        r2 += rs2;
        r3 += rs2;
      }
      if (y >= h) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }

  if (w == 8) {
    const int ss4 = 4 * src_stride, rs4 = 4 * ref_stride;
    int y = 0;
    for (;;) {
      const int lim = (y + 8 < h) ? (y + 8) : h;
      for (; y < lim; y += 4) {
        const __m256i sv = load_4x8_sad(src, src_stride);
        const __m256i pv = _mm256_loadu_si256((const __m256i *)sp);
        s0 = _mm256_add_epi32(
            s0, _mm256_sad_epu8(
                    _mm256_avg_epu8(load_4x8_sad(r0, ref_stride), pv), sv));
        s1 = _mm256_add_epi32(
            s1, _mm256_sad_epu8(
                    _mm256_avg_epu8(load_4x8_sad(r1, ref_stride), pv), sv));
        s2 = _mm256_add_epi32(
            s2, _mm256_sad_epu8(
                    _mm256_avg_epu8(load_4x8_sad(r2, ref_stride), pv), sv));
        s3 = _mm256_add_epi32(
            s3, _mm256_sad_epu8(
                    _mm256_avg_epu8(load_4x8_sad(r3, ref_stride), pv), sv));
        src += ss4;
        sp += 32;
        r0 += rs4;
        r1 += rs4;
        r2 += rs4;
        r3 += rs4;
      }
      if (y >= h) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }

  // w == 4
  __m128i q0 = _mm_setzero_si128(), q1 = _mm_setzero_si128();
  __m128i q2 = _mm_setzero_si128(), q3 = _mm_setzero_si128();
  const int ss4 = 4 * src_stride, rs4 = 4 * ref_stride;
  for (int y = 0; y < h; y += 4) {
    const __m128i sv = load_4x4_sad(src, src_stride);
    const __m128i pv = _mm_loadu_si128((const __m128i *)sp);
    q0 = _mm_add_epi32(
        q0, _mm_sad_epu8(_mm_avg_epu8(load_4x4_sad(r0, ref_stride), pv), sv));
    q1 = _mm_add_epi32(
        q1, _mm_sad_epu8(_mm_avg_epu8(load_4x4_sad(r1, ref_stride), pv), sv));
    q2 = _mm_add_epi32(
        q2, _mm_sad_epu8(_mm_avg_epu8(load_4x4_sad(r2, ref_stride), pv), sv));
    q3 = _mm_add_epi32(
        q3, _mm_sad_epu8(_mm_avg_epu8(load_4x4_sad(r3, ref_stride), pv), sv));
    src += ss4;
    sp += 16;
    r0 += rs4;
    r1 += rs4;
    r2 += rs4;
    r3 += rs4;
  }
  return sad4d_finish_128(q0, q1, q2, q3, vthresh, res);
}

// Returns the SAD of *sv against the A64 blend of *rv and *pv. *ml and *mh
// hold the interleaved (ref weight, pred weight) byte pairs for the low and
// high halves of each 128-bit lane, i.e. (m, 64 - m) when invert_mask is 0 and
// (64 - m, m) when it is 1. maddubs computes the weighted sum exactly (at most
// 64 * 255), and mulhrs by *rscale, 1 << (15 - AOM_BLEND_A64_ROUND_BITS), is a
// rounding shift right by AOM_BLEND_A64_ROUND_BITS, matching AOM_BLEND_A64().
// The vectors are passed by pointer because some ABIs (e.g. 32-bit x86 MSVC)
// cannot pass more than three vectors by value.
static AOM_FORCE_INLINE __m256i
msad_step_256(const __m256i *rv, const __m256i *pv, const __m256i *ml,
              const __m256i *mh, const __m256i *rscale, const __m256i *sv) {
  const __m256i pl = _mm256_mulhrs_epi16(
      _mm256_maddubs_epi16(_mm256_unpacklo_epi8(*rv, *pv), *ml), *rscale);
  const __m256i ph = _mm256_mulhrs_epi16(
      _mm256_maddubs_epi16(_mm256_unpackhi_epi8(*rv, *pv), *mh), *rscale);
  return _mm256_sad_epu8(_mm256_packus_epi16(pl, ph), *sv);
}

// Thresholded 4-way compound masked SAD: the SAD of src against the A64 blend
// of ref[k] and second_pred (sp) for each k. sp has a stride of w. Return value
// and sad_array match aom_masked_sad_x4d_thresh_c() exactly.
int aom_masked_sad_x4d_thresh_avx2(const uint8_t *src, int src_stride,
                                   const uint8_t *const ref[4], int ref_stride,
                                   const uint8_t *sp, const uint8_t *msk,
                                   int msk_stride, int invert_mask, int w,
                                   int h, unsigned int thresh,
                                   uint32_t res[4]) {
  if (thresh == 0) return 0;
  const int t_clamped =
      (thresh > (unsigned int)INT_MAX) ? INT_MAX : (int)thresh;
  const __m128i vthresh = _mm_set1_epi32(t_clamped);
  const __m256i c64 = _mm256_set1_epi8(AOM_BLEND_A64_MAX_ALPHA);
  const __m256i rscale =
      _mm256_set1_epi16(1 << (15 - AOM_BLEND_A64_ROUND_BITS));
  const uint8_t *r0 = ref[0], *r1 = ref[1], *r2 = ref[2], *r3 = ref[3];
  __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
  __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

#define ACC_MSAD4_256(sv, pv, mv, r0v, r1v, r2v, r3v)              \
  do {                                                             \
    const __m256i _sv = (sv);                                      \
    const __m256i _pv = (pv);                                      \
    const __m256i _mv = (mv);                                      \
    const __m256i _r0 = (r0v);                                     \
    const __m256i _r1 = (r1v);                                     \
    const __m256i _r2 = (r2v);                                     \
    const __m256i _r3 = (r3v);                                     \
    const __m256i _im = _mm256_sub_epi8(c64, _mv);                 \
    const __m256i _m0 = invert_mask ? _im : _mv;                   \
    const __m256i _m1 = invert_mask ? _mv : _im;                   \
    const __m256i _ml = _mm256_unpacklo_epi8(_m0, _m1);            \
    const __m256i _mh = _mm256_unpackhi_epi8(_m0, _m1);            \
    s0 = _mm256_add_epi32(                                         \
        s0, msad_step_256(&_r0, &_pv, &_ml, &_mh, &rscale, &_sv)); \
    s1 = _mm256_add_epi32(                                         \
        s1, msad_step_256(&_r1, &_pv, &_ml, &_mh, &rscale, &_sv)); \
    s2 = _mm256_add_epi32(                                         \
        s2, msad_step_256(&_r2, &_pv, &_ml, &_mh, &rscale, &_sv)); \
    s3 = _mm256_add_epi32(                                         \
        s3, msad_step_256(&_r3, &_pv, &_ml, &_mh, &rscale, &_sv)); \
  } while (0)

  if (w >= 32) {
    const int step = (w >= 64) ? 8 : 16;
    int y = 0;
    for (;;) {
      const int next = y + step;
      const int lim = next < h ? next : h;
      for (; y < lim; ++y) {
        for (int x = 0; x < w; x += 32) {
          ACC_MSAD4_256(_mm256_loadu_si256((const __m256i *)(src + x)),
                        _mm256_loadu_si256((const __m256i *)(sp + x)),
                        _mm256_loadu_si256((const __m256i *)(msk + x)),
                        _mm256_loadu_si256((const __m256i *)(r0 + x)),
                        _mm256_loadu_si256((const __m256i *)(r1 + x)),
                        _mm256_loadu_si256((const __m256i *)(r2 + x)),
                        _mm256_loadu_si256((const __m256i *)(r3 + x)));
        }
        src += src_stride;
        sp += w;
        msk += msk_stride;
        r0 += ref_stride;
        r1 += ref_stride;
        r2 += ref_stride;
        r3 += ref_stride;
      }
      if (y >= h) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }

  if (w == 16) {
    const int ss2 = 2 * src_stride, rs2 = 2 * ref_stride, ms2 = 2 * msk_stride;
    int y = 0;
    for (;;) {
      const int lim = (y + 8 < h) ? (y + 8) : h;
      for (; y < lim; y += 2) {
        ACC_MSAD4_256(
            load_2x16_sad(src, src_stride),
            _mm256_loadu_si256((const __m256i *)sp),
            load_2x16_sad(msk, msk_stride), load_2x16_sad(r0, ref_stride),
            load_2x16_sad(r1, ref_stride), load_2x16_sad(r2, ref_stride),
            load_2x16_sad(r3, ref_stride));
        src += ss2;
        sp += 32;
        msk += ms2;
        r0 += rs2;
        r1 += rs2;
        r2 += rs2;
        r3 += rs2;
      }
      if (y >= h) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }

  if (w == 8) {
    const int ss4 = 4 * src_stride, rs4 = 4 * ref_stride, ms4 = 4 * msk_stride;
    int y = 0;
    for (;;) {
      const int lim = (y + 8 < h) ? (y + 8) : h;
      for (; y < lim; y += 4) {
        ACC_MSAD4_256(
            load_4x8_sad(src, src_stride),
            _mm256_loadu_si256((const __m256i *)sp),
            load_4x8_sad(msk, msk_stride), load_4x8_sad(r0, ref_stride),
            load_4x8_sad(r1, ref_stride), load_4x8_sad(r2, ref_stride),
            load_4x8_sad(r3, ref_stride));
        src += ss4;
        sp += 32;
        msk += ms4;
        r0 += rs4;
        r1 += rs4;
        r2 += rs4;
        r3 += rs4;
      }
      if (y >= h) break;
      if (!sad4d_below_mask(sad4d_reduce_256(s0, s1, s2, s3), vthresh))
        return 0;
    }
    return sad4d_finish_256(s0, s1, s2, s3, vthresh, res);
  }
#undef ACC_MSAD4_256

  // w == 4
  const __m128i c64_s = _mm256_castsi256_si128(c64);
  const __m128i rs_s = _mm256_castsi256_si128(rscale);
  __m128i q0 = _mm_setzero_si128(), q1 = _mm_setzero_si128();
  __m128i q2 = _mm_setzero_si128(), q3 = _mm_setzero_si128();
  const int ss4 = 4 * src_stride, rs4 = 4 * ref_stride, ms4 = 4 * msk_stride;
  for (int y = 0; y < h; y += 4) {
    const __m128i sv = load_4x4_sad(src, src_stride);
    const __m128i pv = _mm_loadu_si128((const __m128i *)sp);
    const __m128i mv = load_4x4_sad(msk, msk_stride);
    const __m128i im = _mm_sub_epi8(c64_s, mv);
    const __m128i m0 = invert_mask ? im : mv;
    const __m128i m1 = invert_mask ? mv : im;
    const __m128i ml = _mm_unpacklo_epi8(m0, m1);
    const __m128i mh = _mm_unpackhi_epi8(m0, m1);
#define MSAD128(acc, rptr)                                                  \
  do {                                                                      \
    const __m128i _rv = load_4x4_sad((rptr), ref_stride);                   \
    const __m128i _pl = _mm_mulhrs_epi16(                                   \
        _mm_maddubs_epi16(_mm_unpacklo_epi8(_rv, pv), ml), rs_s);           \
    const __m128i _ph = _mm_mulhrs_epi16(                                   \
        _mm_maddubs_epi16(_mm_unpackhi_epi8(_rv, pv), mh), rs_s);           \
    (acc) =                                                                 \
        _mm_add_epi32((acc), _mm_sad_epu8(_mm_packus_epi16(_pl, _ph), sv)); \
  } while (0)
    MSAD128(q0, r0);
    MSAD128(q1, r1);
    MSAD128(q2, r2);
    MSAD128(q3, r3);
#undef MSAD128
    src += ss4;
    sp += 16;
    msk += ms4;
    r0 += rs4;
    r1 += rs4;
    r2 += rs4;
    r3 += rs4;
  }
  return sad4d_finish_128(q0, q1, q2, q3, vthresh, res);
}

static AOM_FORCE_INLINE __m256i sad8x1x4d_row(const uint8_t *src,
                                              const uint8_t *r0,
                                              const uint8_t *r1,
                                              const uint8_t *r2,
                                              const uint8_t *r3) {
  // ymm = {ref0 row | ref1 row || ref2 row | ref3 row} vs. src row broadcast
  // to all 4 qwords; each _mm256_sad_epu8 qword accumulates one ref's SAD.
  const __m128i r01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)r0),
                                         _mm_loadl_epi64((const __m128i *)r1));
  const __m128i r23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)r2),
                                         _mm_loadl_epi64((const __m128i *)r3));
  const __m256i ref_reg =
      _mm256_inserti128_si256(_mm256_castsi128_si256(r01), r23, 1);
  const __m256i src_reg =
      _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)src));
  return _mm256_sad_epu8(ref_reg, src_reg);
}

static AOM_FORCE_INLINE void aom_sad8xNx4d_avx2(
    int N, const uint8_t *src, int src_stride, const uint8_t *r0,
    const uint8_t *r1, const uint8_t *r2, const uint8_t *r3, int ref_stride,
    uint32_t res[4]) {
  assert(N == 8 || N == 16 || N == 32);

  __m256i sum = sad8x1x4d_row(src, r0, r1, r2, r3);

  for (int i = 1; i < N; ++i) {
    src += src_stride;
    r0 += ref_stride;
    r1 += ref_stride;
    r2 += ref_stride;
    r3 += ref_stride;
    sum = _mm256_add_epi32(sum, sad8x1x4d_row(src, r0, r1, r2, r3));
  }
  // Each 64-bit lane holds one ref's 32-bit SAD in its low dword; pack dwords
  // [0, 2 | 4, 6] into the low 128 bits as [res[0], res[1], res[2], res[3]].
  const __m256i packed = _mm256_permute4x64_epi64(
      _mm256_shuffle_epi32(sum, _MM_SHUFFLE(0, 0, 2, 0)),
      _MM_SHUFFLE(0, 0, 2, 0));
  _mm_storeu_si128((__m128i *)res, _mm256_castsi256_si128(packed));
}

#define SAD8XNX4_AVX2(n)                                                   \
  void aom_sad8x##n##x4d_avx2(const uint8_t *src, int src_stride,          \
                              const uint8_t *const ref[4], int ref_stride, \
                              uint32_t res[4]) {                           \
    aom_sad8xNx4d_avx2(n, src, src_stride, ref[0], ref[1], ref[2], ref[3], \
                       ref_stride, res);                                   \
  }

// No 8x4 AVX2 version: aom_sad8x4x4d_sse2 is faster on 4 rows.
SAD8XNX4_AVX2(8)
SAD8XNX4_AVX2(16)
#if !CONFIG_REALTIME_ONLY
SAD8XNX4_AVX2(32)
#endif  // !CONFIG_REALTIME_ONLY

static AOM_FORCE_INLINE void sad4x4_accum_step(
    const uint8_t *src, int src_stride, const uint8_t *r0, const uint8_t *r1,
    const uint8_t *r2, const uint8_t *r3, int ref_stride, __m128i *q0,
    __m128i *q1, __m128i *q2, __m128i *q3) {
  const __m128i sv = load_4x4_sad(src, src_stride);
  *q0 = _mm_add_epi32(*q0, _mm_sad_epu8(load_4x4_sad(r0, ref_stride), sv));
  *q1 = _mm_add_epi32(*q1, _mm_sad_epu8(load_4x4_sad(r1, ref_stride), sv));
  *q2 = _mm_add_epi32(*q2, _mm_sad_epu8(load_4x4_sad(r2, ref_stride), sv));
  *q3 = _mm_add_epi32(*q3, _mm_sad_epu8(load_4x4_sad(r3, ref_stride), sv));
}

static AOM_FORCE_INLINE void aom_sad4xNx4d_avx2(
    int N, const uint8_t *src, int src_stride, const uint8_t *r0,
    const uint8_t *r1, const uint8_t *r2, const uint8_t *r3, int ref_stride,
    uint32_t res[4]) {
  assert(N == 4 || N == 8 || N == 16);

  // Pure 128-bit VEX steps avoid cross-lane shuffles and vzeroupper: each xmm
  // holds 4 rows x 4 px, yielding two 64-bit partial SADs per ref. Explicitly
  // unroll 4-row chunks so GCC does not emit a dead stride == 1 loop clone.
  const __m128i sv0 = load_4x4_sad(src, src_stride);
  __m128i q0 = _mm_sad_epu8(load_4x4_sad(r0, ref_stride), sv0);
  __m128i q1 = _mm_sad_epu8(load_4x4_sad(r1, ref_stride), sv0);
  __m128i q2 = _mm_sad_epu8(load_4x4_sad(r2, ref_stride), sv0);
  __m128i q3 = _mm_sad_epu8(load_4x4_sad(r3, ref_stride), sv0);

  if (N >= 8) {
    src += 4 * src_stride;
    r0 += 4 * ref_stride;
    r1 += 4 * ref_stride;
    r2 += 4 * ref_stride;
    r3 += 4 * ref_stride;
    sad4x4_accum_step(src, src_stride, r0, r1, r2, r3, ref_stride, &q0, &q1,
                      &q2, &q3);
  }
  if (N == 16) {
    src += 4 * src_stride;
    r0 += 4 * ref_stride;
    r1 += 4 * ref_stride;
    r2 += 4 * ref_stride;
    r3 += 4 * ref_stride;
    sad4x4_accum_step(src, src_stride, r0, r1, r2, r3, ref_stride, &q0, &q1,
                      &q2, &q3);
    src += 4 * src_stride;
    r0 += 4 * ref_stride;
    r1 += 4 * ref_stride;
    r2 += 4 * ref_stride;
    r3 += 4 * ref_stride;
    sad4x4_accum_step(src, src_stride, r0, r1, r2, r3, ref_stride, &q0, &q1,
                      &q2, &q3);
  }
  const __m128i q01 = _mm_or_si128(q0, _mm_slli_epi64(q1, 32));
  const __m128i q23 = _mm_or_si128(q2, _mm_slli_epi64(q3, 32));
  const __m128i lo = _mm_unpacklo_epi64(q01, q23);
  const __m128i hi = _mm_unpackhi_epi64(q01, q23);
  _mm_storeu_si128((__m128i *)res, _mm_add_epi32(lo, hi));
}

#define SAD4XNX4_AVX2(n)                                                   \
  void aom_sad4x##n##x4d_avx2(const uint8_t *src, int src_stride,          \
                              const uint8_t *const ref[4], int ref_stride, \
                              uint32_t res[4]) {                           \
    aom_sad4xNx4d_avx2(n, src, src_stride, ref[0], ref[1], ref[2], ref[3], \
                       ref_stride, res);                                   \
  }

SAD4XNX4_AVX2(4)
SAD4XNX4_AVX2(8)
#if !CONFIG_REALTIME_ONLY
SAD4XNX4_AVX2(16)
#endif  // !CONFIG_REALTIME_ONLY
