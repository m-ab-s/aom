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

#include "aom_dsp/aom_dsp_common.h"

static inline void highbd_block_error_16_avx2(const tran_low_t *coeff,
                                              const tran_low_t *dqcoeff,
                                              __m256i *res_diff,
                                              __m256i *res_sqcoeff) {
  const __m256i c0 = _mm256_loadu_si256((const __m256i *)coeff);
  const __m256i c1 = _mm256_loadu_si256((const __m256i *)(coeff + 8));
  const __m256i d0 = _mm256_loadu_si256((const __m256i *)dqcoeff);
  const __m256i d1 = _mm256_loadu_si256((const __m256i *)(dqcoeff + 8));

  const __m256i diff0 = _mm256_sub_epi32(c0, d0);
  const __m256i diff1 = _mm256_sub_epi32(c1, d1);
  const __m256i diff0h = _mm256_srli_epi64(diff0, 32);
  const __m256i diff1h = _mm256_srli_epi64(diff1, 32);
  const __m256i e0 = _mm256_mul_epi32(diff0, diff0);
  const __m256i e1 = _mm256_mul_epi32(diff0h, diff0h);
  const __m256i e2 = _mm256_mul_epi32(diff1, diff1);
  const __m256i e3 = _mm256_mul_epi32(diff1h, diff1h);
  *res_diff =
      _mm256_add_epi64(_mm256_add_epi64(e0, e1), _mm256_add_epi64(e2, e3));

  const __m256i c0h = _mm256_srli_epi64(c0, 32);
  const __m256i c1h = _mm256_srli_epi64(c1, 32);
  const __m256i s0 = _mm256_mul_epi32(c0, c0);
  const __m256i s1 = _mm256_mul_epi32(c0h, c0h);
  const __m256i s2 = _mm256_mul_epi32(c1, c1);
  const __m256i s3 = _mm256_mul_epi32(c1h, c1h);
  *res_sqcoeff =
      _mm256_add_epi64(_mm256_add_epi64(s0, s1), _mm256_add_epi64(s2, s3));
}

int64_t av1_highbd_block_error_avx2(const tran_low_t *coeff,
                                    const tran_low_t *dqcoeff,
                                    intptr_t block_size, int64_t *ssz,
                                    int bps) {
  assert(coeff != NULL && dqcoeff != NULL && ssz != NULL);
  assert(block_size >= 16 && (block_size % 16) == 0);
  assert(bps == 8 || bps == 10 || bps == 12);
  const int shift = 2 * (bps - 8);
  const int rounding = (1 << shift) >> 1;

  __m256i err_acc, sq_acc;
  highbd_block_error_16_avx2(coeff, dqcoeff, &err_acc, &sq_acc);
  for (intptr_t i = 16; i < block_size; i += 16) {
    __m256i res_diff, res_sqcoeff;
    highbd_block_error_16_avx2(coeff + i, dqcoeff + i, &res_diff, &res_sqcoeff);
    err_acc = _mm256_add_epi64(err_acc, res_diff);
    sq_acc = _mm256_add_epi64(sq_acc, res_sqcoeff);
  }

  const __m128i err_128 = _mm_add_epi64(_mm256_castsi256_si128(err_acc),
                                        _mm256_extracti128_si256(err_acc, 1));
  const __m128i sq_128 = _mm_add_epi64(_mm256_castsi256_si128(sq_acc),
                                       _mm256_extracti128_si256(sq_acc, 1));
  const __m128i err_sum = _mm_add_epi64(err_128, _mm_srli_si128(err_128, 8));
  const __m128i sq_sum = _mm_add_epi64(sq_128, _mm_srli_si128(sq_128, 8));
  int64_t error, sqcoeff;
  _mm_storel_epi64((__m128i *)&error, err_sum);
  _mm_storel_epi64((__m128i *)&sqcoeff, sq_sum);
  *ssz = (sqcoeff + rounding) >> shift;
  return (error + rounding) >> shift;
}
