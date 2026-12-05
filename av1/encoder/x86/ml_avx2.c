/*
 * Copyright (c) 2023, Alliance for Open Media. All rights reserved.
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

#include "config/av1_rtcd.h"
#include "aom_dsp/aom_dsp_common.h"
#include "av1/encoder/ml.h"

enum { kNnOutputPrecBits = 9 };

static AOM_FORCE_INLINE float nn_reduce_prec_scalar(float val) {
  const float prec = (float)(1 << kNnOutputPrecBits);
  const float inv_prec = (float)(1.0 / (1 << kNnOutputPrecBits));
  return ((int)(val * prec + 0.5)) * inv_prec;
}

static AOM_FORCE_INLINE __m256 yy_set_m128(__m128 hi, __m128 lo) {
  return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

static AOM_FORCE_INLINE __m256 yy_broadcast_ps4(const float *p) {
  const __m128 v = _mm_loadu_ps(p);
  return yy_set_m128(v, v);
}

// Vectorized precision reduction matching av1_nn_output_prec_reduce():
// ((int)(x * 512.0f + 0.5)) / 512.0f using double promotion and round-to-zero.
static AOM_FORCE_INLINE __m128 nn_reduce_prec_4_avx2(__m128 v) {
  const __m128 v_prec = _mm_set1_ps((float)(1 << kNnOutputPrecBits));
  const __m128 v_inv_prec =
      _mm_set1_ps((float)(1.0 / (1 << kNnOutputPrecBits)));
  const __m256d vd = _mm256_add_pd(_mm256_cvtps_pd(_mm_mul_ps(v, v_prec)),
                                   _mm256_set1_pd(0.5));
  return _mm_mul_ps(_mm_cvtepi32_ps(_mm256_cvttpd_epi32(vd)), v_inv_prec);
}

static inline void nn_output_prec_reduce_avx2(float *const output,
                                              int num_output) {
  int i = 0;
  for (; i <= num_output - 4; i += 4) {
    _mm_storeu_ps(&output[i], nn_reduce_prec_4_avx2(_mm_loadu_ps(&output[i])));
  }
  for (; i < num_output; i++) {
    output[i] = nn_reduce_prec_scalar(output[i]);
  }
}

// Accumulates a 4-input dot product into the lowest lane of *output.
static AOM_FORCE_INLINE void nn_propagate_4to1_avx2(const float *const inputs,
                                                    const float *const weights,
                                                    __m128 *const output) {
  const __m128 mul = _mm_mul_ps(_mm_loadu_ps(inputs), _mm_loadu_ps(weights));
  const __m128 s1 = _mm_add_ps(mul, _mm_movehdup_ps(mul));
  const __m128 s2 = _mm_add_ss(s1, _mm_movehl_ps(s1, s1));
  *output = _mm_add_ss(*output, s2);
}

// Accumulates 4-input dot products for 4 output rows separated by stride s.
static AOM_FORCE_INLINE void nn_propagate_4to4_avx2(const float *const inputs,
                                                    const float *const weights,
                                                    __m128 *const outputs,
                                                    const ptrdiff_t s) {
  const __m128 inputs128 = _mm_loadu_ps(inputs);
  const __m128 mul0 = _mm_mul_ps(_mm_loadu_ps(&weights[0]), inputs128);
  const __m128 mul1 = _mm_mul_ps(_mm_loadu_ps(&weights[s]), inputs128);
  const __m128 hadd0 = _mm_hadd_ps(mul0, mul1);
  const __m128 mul2 = _mm_mul_ps(_mm_loadu_ps(&weights[2 * s]), inputs128);
  const __m128 mul3 = _mm_mul_ps(_mm_loadu_ps(&weights[3 * s]), inputs128);
  const __m128 hadd1 = _mm_hadd_ps(mul2, mul3);
  *outputs = _mm_add_ps(*outputs, _mm_hadd_ps(hadd0, hadd1));
}

// Computes 4-input dot products for 8 output rows (lo = rows 0..3 at row0 +
// i*stride, hi = rows 4..7 at row4 + i*stride) and packs them into 8 lanes.
static AOM_FORCE_INLINE __m256 nn_dot4_8rows_avx2(__m256 in4, const float *row0,
                                                  const float *row4,
                                                  ptrdiff_t stride) {
  const __m256 w04 = yy_set_m128(_mm_loadu_ps(row4), _mm_loadu_ps(row0));
  const __m256 w15 =
      yy_set_m128(_mm_loadu_ps(row4 + stride), _mm_loadu_ps(row0 + stride));
  const __m256 w26 = yy_set_m128(_mm_loadu_ps(row4 + 2 * stride),
                                 _mm_loadu_ps(row0 + 2 * stride));
  const __m256 w37 = yy_set_m128(_mm_loadu_ps(row4 + 3 * stride),
                                 _mm_loadu_ps(row0 + 3 * stride));
  const __m256 h0 =
      _mm256_hadd_ps(_mm256_mul_ps(in4, w04), _mm256_mul_ps(in4, w15));
  const __m256 h1 =
      _mm256_hadd_ps(_mm256_mul_ps(in4, w26), _mm256_mul_ps(in4, w37));
  return _mm256_hadd_ps(h0, h1);
}

// Propagates arbitrary output counts in chunks of 8 inputs, batching 4 outputs
// at a time when tot_num_inputs is a multiple of 8 before scalar/4-wide tails.
static inline void nn_propagate_8to1(const float *const inputs,
                                     const float *const weights,
                                     const float *const bias,
                                     int tot_num_inputs, int num_outputs,
                                     float *const output_nodes,
                                     bool is_clip_required) {
  const int num_inputs_to_process = tot_num_inputs & ~7;
  const int rem = tot_num_inputs & 7;
  const ptrdiff_t s = tot_num_inputs;
  const float *w_row = weights;
  int out = 0;
  if (rem == 0) {
    assert(num_inputs_to_process > 0);
    const ptrdiff_t s3 = 3 * s;
    const float *const in_end = inputs + num_inputs_to_process;
    for (; out <= num_outputs - 4; out += 4, w_row += 4 * s) {
      __m256 acc0 = _mm256_setzero_ps();
      __m256 acc1 = _mm256_setzero_ps();
      __m256 acc2 = _mm256_setzero_ps();
      __m256 acc3 = _mm256_setzero_ps();
      const float *r0 = w_row;
      const float *in_ptr = inputs;
      do {
        const __m256 inputs256 = _mm256_loadu_ps(in_ptr);
        acc0 = _mm256_add_ps(acc0,
                             _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[0])));
        acc1 = _mm256_add_ps(acc1,
                             _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[s])));
        acc2 = _mm256_add_ps(
            acc2, _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[2 * s])));
        acc3 = _mm256_add_ps(
            acc3, _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[s3])));
        in_ptr += 8;
        r0 += 8;
      } while (in_ptr != in_end);
      // Merge 128-bit halves across row pairs (0,2) and (1,3), then hadd.
      const __m256 s02 =
          _mm256_add_ps(_mm256_permute2f128_ps(acc0, acc2, 0x20),
                        _mm256_permute2f128_ps(acc0, acc2, 0x31));
      const __m256 s13 =
          _mm256_add_ps(_mm256_permute2f128_ps(acc1, acc3, 0x20),
                        _mm256_permute2f128_ps(acc1, acc3, 0x31));
      const __m256 h = _mm256_hadd_ps(s02, s13);
      const __m128 sum_tot =
          _mm_hadd_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
      __m128 v_out = _mm_add_ps(_mm_loadu_ps(&bias[out]), sum_tot);
      if (is_clip_required) v_out = _mm_max_ps(v_out, _mm_setzero_ps());
      _mm_storeu_ps(&output_nodes[out], v_out);
    }
  }
  // Process remaining output rows one at a time.
  for (; out < num_outputs; out++, w_row += s) {
    float bias_val = bias[out];
    if (num_inputs_to_process > 0) {
      __m256 in_result = _mm256_setzero_ps();
      for (int in = 0; in < num_inputs_to_process; in += 8) {
        const __m256 inputs256 = _mm256_loadu_ps(&inputs[in]);
        const __m256 weight0 = _mm256_loadu_ps(&w_row[in]);
        const __m256 mul0 = _mm256_mul_ps(inputs256, weight0);
        in_result = _mm256_add_ps(in_result, mul0);
      }
      const __m128 low_128 = _mm256_castps256_ps128(in_result);
      const __m128 high_128 = _mm256_extractf128_ps(in_result, 1);
      const __m128 sum_par_0 = _mm_add_ps(low_128, high_128);
      const __m128 shuf = _mm_movehdup_ps(sum_par_0);
      const __m128 sums = _mm_add_ps(sum_par_0, shuf);
      const __m128 high = _mm_movehl_ps(sums, sums);
      const __m128 sum_tot = _mm_add_ss(high, sums);

      bias_val += _mm_cvtss_f32(sum_tot);
    }
    // rem == 4 matches prior av1_nn_propagate_4to1_sse3() order; rem != 4
    // accumulates column-by-column to match prior scalar path bit-for-bit.
    if (rem == 4) {
      __m128 out_ss = _mm_set_ss(bias_val);
      nn_propagate_4to1_avx2(&inputs[num_inputs_to_process],
                             &w_row[num_inputs_to_process], &out_ss);
      bias_val = _mm_cvtss_f32(out_ss);
    } else if (rem != 0) {
      const float *const in_rem = &inputs[num_inputs_to_process];
      const float *const w_rem = &w_row[num_inputs_to_process];
      for (int i = 0; i < rem; ++i) {
        bias_val += in_rem[i] * w_rem[i];
      }
    }
    if (is_clip_required) bias_val = AOMMAX(bias_val, 0);
    output_nodes[out] = bias_val;
  }
}

// Propagates 4 outputs simultaneously across 8-input chunks, handling any
// remaining (tot_num_inputs & 7) tail via transposed 4/2/1-input updates.
static inline void nn_propagate_8to4(const float *const inputs,
                                     const float *const weights,
                                     const float *const bias,
                                     int tot_num_inputs, int num_outputs,
                                     float *const output_nodes,
                                     bool is_clip_required) {
  const int num_inputs_to_process = tot_num_inputs & ~7;
  const int rem = tot_num_inputs & 7;
  const ptrdiff_t s = tot_num_inputs;
  const ptrdiff_t s3 = 3 * s;
  const float *w0 = weights;
  for (int out = 0; out < num_outputs; out += 4, w0 += 4 * s) {
    __m128 in_result = _mm_loadu_ps(&bias[out]);
    const float *r0 = w0;
    const float *in_ptr = inputs;
    if (num_inputs_to_process > 0) {
      __m128 acc = _mm_setzero_ps();
      const float *const in_end = inputs + num_inputs_to_process;
      do {
        const __m256 inputs256 = _mm256_loadu_ps(in_ptr);
        const __m256 hadd0 =
            _mm256_hadd_ps(_mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[0])),
                           _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[s])));
        const __m256 hadd1 = _mm256_hadd_ps(
            _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[2 * s])),
            _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[s3])));

        const __m256 sum_par = _mm256_hadd_ps(hadd0, hadd1);
        const __m128 low_128 = _mm256_castps256_ps128(sum_par);
        const __m128 high_128 = _mm256_extractf128_ps(sum_par, 1);
        const __m128 result = _mm_add_ps(low_128, high_128);

        acc = _mm_add_ps(acc, result);
        in_ptr += 8;
        r0 += 8;
      } while (in_ptr != in_end);
      in_result = _mm_add_ps(acc, in_result);
    }
    // rem == 4 matches prior av1_nn_propagate_4to4_sse3(); other tails
    // transpose into sequential column updates to match prior scalar order.
    if (rem == 4) {
      nn_propagate_4to4_avx2(in_ptr, r0, &in_result, s);
    } else if (rem != 0) {
      if (rem & 4) {
        const __m128 row0 = _mm_loadu_ps(&r0[0]);
        const __m128 row1 = _mm_loadu_ps(&r0[s]);
        const __m128 row2 = _mm_loadu_ps(&r0[2 * s]);
        const __m128 row3 = _mm_loadu_ps(&r0[s3]);
        const __m128 t0 = _mm_unpacklo_ps(row0, row1);
        const __m128 t1 = _mm_unpackhi_ps(row0, row1);
        const __m128 t2 = _mm_unpacklo_ps(row2, row3);
        const __m128 t3 = _mm_unpackhi_ps(row2, row3);
        const __m128 w_col0 = _mm_movelh_ps(t0, t2);
        const __m128 w_col1 = _mm_movehl_ps(t2, t0);
        const __m128 w_col2 = _mm_movelh_ps(t1, t3);
        const __m128 w_col3 = _mm_movehl_ps(t3, t1);
        in_result =
            _mm_add_ps(in_result, _mm_mul_ps(_mm_set1_ps(in_ptr[0]), w_col0));
        in_result =
            _mm_add_ps(in_result, _mm_mul_ps(_mm_set1_ps(in_ptr[1]), w_col1));
        in_result =
            _mm_add_ps(in_result, _mm_mul_ps(_mm_set1_ps(in_ptr[2]), w_col2));
        in_result =
            _mm_add_ps(in_result, _mm_mul_ps(_mm_set1_ps(in_ptr[3]), w_col3));
        in_ptr += 4;
        r0 += 4;
      }
      if (rem & 2) {
        const __m128 p01 = _mm_setr_ps(r0[0], r0[1], r0[s], r0[s + 1]);
        const __m128 p23 =
            _mm_setr_ps(r0[2 * s], r0[2 * s + 1], r0[s3], r0[s3 + 1]);
        // 0x88 picks even elements (col 0); 0xdd picks odd elements (col 1).
        const __m128 w_col0 = _mm_shuffle_ps(p01, p23, 0x88);
        const __m128 w_col1 = _mm_shuffle_ps(p01, p23, 0xdd);
        in_result =
            _mm_add_ps(in_result, _mm_mul_ps(_mm_set1_ps(in_ptr[0]), w_col0));
        in_result =
            _mm_add_ps(in_result, _mm_mul_ps(_mm_set1_ps(in_ptr[1]), w_col1));
        in_ptr += 2;
        r0 += 2;
      }
      if (rem & 1) {
        const __m128 w_col = _mm_setr_ps(r0[0], r0[s], r0[2 * s], r0[s3]);
        in_result =
            _mm_add_ps(in_result, _mm_mul_ps(_mm_set1_ps(in_ptr[0]), w_col));
      }
    }

    if (is_clip_required) in_result = _mm_max_ps(in_result, _mm_setzero_ps());
    _mm_storeu_ps(&output_nodes[out], in_result);
  }
}

// Propagates 8 outputs simultaneously across 8-input chunks, reducing
// 8-wide horizontal dot products before any (tot_num_inputs & 7) tail.
static inline void nn_propagate_8to8(const float *const inputs,
                                     const float *const weights,
                                     const float *const bias,
                                     int tot_num_inputs, int num_outputs,
                                     float *const output_nodes,
                                     bool is_clip_required) {
  const int num_inputs_to_process = tot_num_inputs & ~7;
  const int rem = tot_num_inputs & 7;
  const ptrdiff_t s = tot_num_inputs;
  const ptrdiff_t s3 = 3 * s;
  const float *w0 = weights;
  for (int out = 0; out < num_outputs; out += 8, w0 += 8 * s) {
    __m256 in_result = _mm256_loadu_ps(&bias[out]);
    const float *r0 = w0;
    const float *r4 = r0 + 4 * s;
    const float *in_ptr = inputs;
    if (num_inputs_to_process > 0) {
      __m256 acc = _mm256_setzero_ps();
      const float *const in_end = inputs + num_inputs_to_process;
      do {
        const __m256 inputs256 = _mm256_loadu_ps(in_ptr);
        const __m256 hadd0 =
            _mm256_hadd_ps(_mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[0])),
                           _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[s])));
        const __m256 hadd1 = _mm256_hadd_ps(
            _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[2 * s])),
            _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r0[s3])));
        const __m256 hadd2 =
            _mm256_hadd_ps(_mm256_mul_ps(inputs256, _mm256_loadu_ps(&r4[0])),
                           _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r4[s])));
        const __m256 hadd3 = _mm256_hadd_ps(
            _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r4[2 * s])),
            _mm256_mul_ps(inputs256, _mm256_loadu_ps(&r4[s3])));
        const __m256 hh0 = _mm256_hadd_ps(hadd0, hadd1);
        const __m256 hh1 = _mm256_hadd_ps(hadd2, hadd3);

        const __m256 ht_0 = _mm256_permute2f128_ps(hh0, hh1, 0x20);
        const __m256 ht_1 = _mm256_permute2f128_ps(hh0, hh1, 0x31);

        const __m256 result = _mm256_add_ps(ht_0, ht_1);
        acc = _mm256_add_ps(acc, result);
        in_ptr += 8;
        r0 += 8;
        r4 += 8;
      } while (in_ptr != in_end);
      in_result = _mm256_add_ps(acc, in_result);
    }
    // rem == 4 matches prior av1_nn_propagate_4to8_sse3(); other tails
    // transpose into sequential column updates to match prior scalar order.
    if (rem == 4) {
      in_result = _mm256_add_ps(
          in_result, nn_dot4_8rows_avx2(yy_broadcast_ps4(in_ptr), r0, r4, s));
    } else if (rem != 0) {
      if (rem & 4) {
        const __m256 row0 =
            yy_set_m128(_mm_loadu_ps(&r4[0]), _mm_loadu_ps(&r0[0]));
        const __m256 row1 =
            yy_set_m128(_mm_loadu_ps(&r4[s]), _mm_loadu_ps(&r0[s]));
        const __m256 row2 =
            yy_set_m128(_mm_loadu_ps(&r4[2 * s]), _mm_loadu_ps(&r0[2 * s]));
        const __m256 row3 =
            yy_set_m128(_mm_loadu_ps(&r4[s3]), _mm_loadu_ps(&r0[s3]));
        const __m256 t0 = _mm256_unpacklo_ps(row0, row1);
        const __m256 t1 = _mm256_unpackhi_ps(row0, row1);
        const __m256 t2 = _mm256_unpacklo_ps(row2, row3);
        const __m256 t3 = _mm256_unpackhi_ps(row2, row3);
        const __m256 w_col0 =
            _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
        const __m256 w_col1 =
            _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
        const __m256 w_col2 =
            _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
        const __m256 w_col3 =
            _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
        in_result = _mm256_add_ps(
            in_result, _mm256_mul_ps(_mm256_set1_ps(in_ptr[0]), w_col0));
        in_result = _mm256_add_ps(
            in_result, _mm256_mul_ps(_mm256_set1_ps(in_ptr[1]), w_col1));
        in_result = _mm256_add_ps(
            in_result, _mm256_mul_ps(_mm256_set1_ps(in_ptr[2]), w_col2));
        in_result = _mm256_add_ps(
            in_result, _mm256_mul_ps(_mm256_set1_ps(in_ptr[3]), w_col3));
        in_ptr += 4;
        r0 += 4;
        r4 += 4;
      }
      if (rem & 2) {
        const __m256 p01 =
            yy_set_m128(_mm_setr_ps(r4[0], r4[1], r4[s], r4[s + 1]),
                        _mm_setr_ps(r0[0], r0[1], r0[s], r0[s + 1]));
        const __m256 p23 = yy_set_m128(
            _mm_setr_ps(r4[2 * s], r4[2 * s + 1], r4[s3], r4[s3 + 1]),
            _mm_setr_ps(r0[2 * s], r0[2 * s + 1], r0[s3], r0[s3 + 1]));
        // 0x88 picks even elements (col 0); 0xdd picks odd elements (col 1).
        const __m256 w_col0 = _mm256_shuffle_ps(p01, p23, 0x88);
        const __m256 w_col1 = _mm256_shuffle_ps(p01, p23, 0xdd);
        in_result = _mm256_add_ps(
            in_result, _mm256_mul_ps(_mm256_set1_ps(in_ptr[0]), w_col0));
        in_result = _mm256_add_ps(
            in_result, _mm256_mul_ps(_mm256_set1_ps(in_ptr[1]), w_col1));
        in_ptr += 2;
        r0 += 2;
        r4 += 2;
      }
      if (rem & 1) {
        const __m256 w_col = _mm256_setr_ps(r0[0], r0[s], r0[2 * s], r0[s3],
                                            r4[0], r4[s], r4[2 * s], r4[s3]);
        in_result = _mm256_add_ps(
            in_result, _mm256_mul_ps(_mm256_set1_ps(in_ptr[0]), w_col));
      }
    }
    if (is_clip_required)
      in_result = _mm256_max_ps(in_result, _mm256_setzero_ps());
    _mm256_storeu_ps(&output_nodes[out], in_result);
  }
}

static inline void nn_propagate_layer_avx2(
    const float *const inputs, const float *const weights,
    const float *const bias, int tot_num_inputs, bool is_output_layer,
    int num_outputs, float *const output_nodes) {
  const bool is_clip_required = !is_output_layer;
  if (num_outputs % 8 == 0) {
    nn_propagate_8to8(inputs, weights, bias, tot_num_inputs, num_outputs,
                      output_nodes, is_clip_required);
  } else if (num_outputs % 4 == 0) {
    nn_propagate_8to4(inputs, weights, bias, tot_num_inputs, num_outputs,
                      output_nodes, is_clip_required);
  } else {
    nn_propagate_8to1(inputs, weights, bias, tot_num_inputs, num_outputs,
                      output_nodes, is_clip_required);
  }
}

// Computes a 4-input -> 8-output dense layer with ReLU in AVX2 registers.
static AOM_FORCE_INLINE __m256 nn_layer_4to8_relu_avx2(__m256 in4,
                                                       const float *weights,
                                                       const float *bias) {
  const __m256 sum = nn_dot4_8rows_avx2(in4, weights, weights + 16, 4);
  return _mm256_max_ps(_mm256_add_ps(sum, _mm256_loadu_ps(bias)),
                       _mm256_setzero_ps());
}

// Computes an 8-input -> 8-output dense layer with ReLU in AVX2 registers.
static AOM_FORCE_INLINE __m256 nn_layer_8to8_relu_avx2(__m256 inputs256,
                                                       const float *weights,
                                                       const float *bias) {
  __m256 hadd[4];
  for (int i = 0; i < 4; i++) {
    const __m256 weight0 = _mm256_loadu_ps(&weights[16 * i]);
    const __m256 weight1 = _mm256_loadu_ps(&weights[16 * i + 8]);
    hadd[i] = _mm256_hadd_ps(_mm256_mul_ps(inputs256, weight0),
                             _mm256_mul_ps(inputs256, weight1));
  }
  const __m256 hh0 = _mm256_hadd_ps(hadd[0], hadd[1]);
  const __m256 hh1 = _mm256_hadd_ps(hadd[2], hadd[3]);
  const __m256 res = _mm256_add_ps(_mm256_permute2f128_ps(hh0, hh1, 0x20),
                                   _mm256_permute2f128_ps(hh0, hh1, 0x31));
  return _mm256_max_ps(_mm256_add_ps(res, _mm256_loadu_ps(bias)),
                       _mm256_setzero_ps());
}

// Keep the 1 KiB ping-pong buffer (buf[2][NN_MAX_NODES_PER_LAYER]) out of the
// fast-path av1_nn_predict_avx2 stack frame.
static AOM_NOINLINE void nn_predict_multi_layer_avx2(
    const float *input_nodes, const NN_CONFIG *const nn_config, int reduce_prec,
    float *const output) {
  int num_inputs = nn_config->num_inputs;
  float buf[2][NN_MAX_NODES_PER_LAYER];
  int buf_index = 0;

  for (int layer = 0; layer <= nn_config->num_hidden_layers; layer++) {
    const float *layer_weights = nn_config->weights[layer];
    const float *layer_bias = nn_config->bias[layer];
    bool is_output_layer = layer == nn_config->num_hidden_layers;
    float *const output_nodes = is_output_layer ? output : &buf[buf_index][0];
    const int num_outputs = is_output_layer
                                ? nn_config->num_outputs
                                : nn_config->num_hidden_nodes[layer];
    assert(num_outputs > 0 && num_outputs <= NN_MAX_NODES_PER_LAYER);

    nn_propagate_layer_avx2(input_nodes, layer_weights, layer_bias, num_inputs,
                            is_output_layer, num_outputs, output_nodes);
    input_nodes = output_nodes;
    num_inputs = num_outputs;
    buf_index = 1 - buf_index;
  }
  if (reduce_prec) nn_output_prec_reduce_avx2(output, nn_config->num_outputs);
}

void av1_nn_predict_avx2(const float *input_nodes,
                         const NN_CONFIG *const nn_config, int reduce_prec,
                         float *const output) {
  assert(input_nodes != NULL && nn_config != NULL && output != NULL);
  const int num_inputs = nn_config->num_inputs;
  const int num_outputs = nn_config->num_outputs;
  const int num_hidden_layers = nn_config->num_hidden_layers;
  assert(num_inputs > 0 && num_inputs <= NN_MAX_NODES_PER_LAYER);
  assert(num_outputs > 0 && num_outputs <= NN_MAX_NODES_PER_LAYER);
  assert(num_hidden_layers >= 0 && num_hidden_layers <= NN_MAX_HIDDEN_LAYERS);
  if (num_hidden_layers > 0) {
    assert(nn_config->num_hidden_nodes[0] > 0 &&
           nn_config->num_hidden_nodes[0] <= NN_MAX_NODES_PER_LAYER);
  }
  // Specialize av1_intra_hog_model_nnconfig (32->8, 0 hidden layers).
  if (num_hidden_layers == 0 && num_outputs == 8 && num_inputs == 32) {
    const float *r0 = nn_config->weights[0];
    const float *in_ptr = input_nodes;
    __m256 acc = _mm256_setzero_ps();
    int k = 4;
    do {
      const __m256 in = _mm256_loadu_ps(in_ptr);
      const __m256 h0 =
          _mm256_hadd_ps(_mm256_mul_ps(in, _mm256_loadu_ps(&r0[0])),
                         _mm256_mul_ps(in, _mm256_loadu_ps(&r0[32])));
      const __m256 h1 =
          _mm256_hadd_ps(_mm256_mul_ps(in, _mm256_loadu_ps(&r0[64])),
                         _mm256_mul_ps(in, _mm256_loadu_ps(&r0[96])));
      const __m256 h2 =
          _mm256_hadd_ps(_mm256_mul_ps(in, _mm256_loadu_ps(&r0[128])),
                         _mm256_mul_ps(in, _mm256_loadu_ps(&r0[160])));
      const __m256 h3 =
          _mm256_hadd_ps(_mm256_mul_ps(in, _mm256_loadu_ps(&r0[192])),
                         _mm256_mul_ps(in, _mm256_loadu_ps(&r0[224])));
      const __m256 hh0 = _mm256_hadd_ps(h0, h1);
      const __m256 hh1 = _mm256_hadd_ps(h2, h3);
      acc = _mm256_add_ps(
          acc, _mm256_add_ps(_mm256_permute2f128_ps(hh0, hh1, 0x20),
                             _mm256_permute2f128_ps(hh0, hh1, 0x31)));
      in_ptr += 8;
      r0 += 8;
    } while (--k);
    const __m256 out_v =
        _mm256_add_ps(acc, _mm256_loadu_ps(nn_config->bias[0]));
    __m128 out_lo = _mm256_castps256_ps128(out_v);
    __m128 out_hi = _mm256_extractf128_ps(out_v, 1);
    if (reduce_prec) {
      out_lo = nn_reduce_prec_4_avx2(out_lo);
      out_hi = nn_reduce_prec_4_avx2(out_hi);
    }
    _mm_storeu_ps(&output[0], out_lo);
    _mm_storeu_ps(&output[4], out_hi);
    return;
  }
  // Specialize av1_tx_type_nnconfig_* (4->8->4 and 8->16->4) in registers,
  // avoiding the 1 KiB ping-pong buffer.
  if (num_hidden_layers == 1 && num_outputs == 4) {
    const int num_hidden = nn_config->num_hidden_nodes[0];
    if ((num_inputs == 4 && num_hidden == 8) ||
        (num_inputs == 8 && num_hidden == 16)) {
      __m128 out_v;
      if (num_inputs == 4) {
        const __m256 hidden =
            nn_layer_4to8_relu_avx2(yy_broadcast_ps4(input_nodes),
                                    nn_config->weights[0], nn_config->bias[0]);

        const float *const w1 = nn_config->weights[1];
        const __m256 m0 =
            _mm256_hadd_ps(_mm256_mul_ps(hidden, _mm256_loadu_ps(&w1[0])),
                           _mm256_mul_ps(hidden, _mm256_loadu_ps(&w1[8])));
        const __m256 m1 =
            _mm256_hadd_ps(_mm256_mul_ps(hidden, _mm256_loadu_ps(&w1[16])),
                           _mm256_mul_ps(hidden, _mm256_loadu_ps(&w1[24])));
        const __m256 sum_par = _mm256_hadd_ps(m0, m1);
        out_v = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(sum_par),
                                      _mm256_extractf128_ps(sum_par, 1)),
                           _mm_loadu_ps(nn_config->bias[1]));
      } else {
        assert(num_inputs == 8 && num_hidden == 16);
        const float *const w0 = nn_config->weights[0];
        const float *const b0 = nn_config->bias[0];
        const __m256 in0 = _mm256_loadu_ps(input_nodes);
        const __m256 hidden0 = nn_layer_8to8_relu_avx2(in0, &w0[0], &b0[0]);
        const __m256 hidden1 = nn_layer_8to8_relu_avx2(in0, &w0[64], &b0[8]);

        const float *const w1 = nn_config->weights[1];
        const __m256 m0_0 =
            _mm256_hadd_ps(_mm256_mul_ps(hidden0, _mm256_loadu_ps(&w1[0])),
                           _mm256_mul_ps(hidden0, _mm256_loadu_ps(&w1[16])));
        const __m256 m0_1 =
            _mm256_hadd_ps(_mm256_mul_ps(hidden0, _mm256_loadu_ps(&w1[32])),
                           _mm256_mul_ps(hidden0, _mm256_loadu_ps(&w1[48])));
        const __m256 sum_par0 = _mm256_hadd_ps(m0_0, m0_1);
        const __m128 res0 = _mm_add_ps(_mm256_castps256_ps128(sum_par0),
                                       _mm256_extractf128_ps(sum_par0, 1));

        const __m256 m1_0 =
            _mm256_hadd_ps(_mm256_mul_ps(hidden1, _mm256_loadu_ps(&w1[8])),
                           _mm256_mul_ps(hidden1, _mm256_loadu_ps(&w1[24])));
        const __m256 m1_1 =
            _mm256_hadd_ps(_mm256_mul_ps(hidden1, _mm256_loadu_ps(&w1[40])),
                           _mm256_mul_ps(hidden1, _mm256_loadu_ps(&w1[56])));
        const __m256 sum_par1 = _mm256_hadd_ps(m1_0, m1_1);
        const __m128 res1 = _mm_add_ps(_mm256_castps256_ps128(sum_par1),
                                       _mm256_extractf128_ps(sum_par1, 1));

        out_v = _mm_add_ps(_mm_add_ps(res0, res1),
                           _mm_loadu_ps(nn_config->bias[1]));
      }
      if (reduce_prec) out_v = nn_reduce_prec_4_avx2(out_v);
      _mm_storeu_ps(output, out_v);
      return;
    }
  }
  // Specialize single-output 1-hidden-layer models (4/8/12->8k->1 for
  // av1_tx_split_nnconfig_* and 14->16->1 for intra 8x8 tx-split) by fusing
  // register-resident hidden activations into the final scalar dot product.
  if (num_hidden_layers == 1 && num_outputs == 1) {
    const int num_hidden = nn_config->num_hidden_nodes[0];
    if (((num_inputs == 8 || num_inputs == 4 || num_inputs == 12) &&
         (num_hidden & 7) == 0) ||
        (num_inputs == 14 && num_hidden == 16)) {
      const float *r0 = nn_config->weights[0];
      const float *b0 = nn_config->bias[0];
      const float *w1 = nn_config->weights[1];
      __m256 in_result = _mm256_setzero_ps();
      if (num_inputs == 8) {
        const __m256 in0 = _mm256_loadu_ps(input_nodes);
        for (int h = 0; h < num_hidden; h += 8) {
          const __m256 hidden =
              nn_layer_8to8_relu_avx2(in0, &r0[h * 8], &b0[h]);
          in_result = _mm256_add_ps(
              in_result, _mm256_mul_ps(hidden, _mm256_loadu_ps(&w1[h])));
        }
      } else if (num_inputs == 4) {
        const __m256 in4 = yy_broadcast_ps4(input_nodes);
        for (int h = 0; h < num_hidden; h += 8, r0 += 32) {
          const __m256 hidden = nn_layer_4to8_relu_avx2(in4, r0, &b0[h]);
          in_result = _mm256_add_ps(
              in_result, _mm256_mul_ps(hidden, _mm256_loadu_ps(&w1[h])));
        }
      } else if (num_inputs == 12) {
        const int kStride = 12;
        const int kRow4 = 4 * kStride;
        const __m256 in0 = _mm256_loadu_ps(input_nodes);
        const __m256 in4 = yy_broadcast_ps4(input_nodes + 8);
        for (int h = 0; h < num_hidden; h += 8, r0 += 8 * kStride) {
          const float *const r4 = r0 + kRow4;
          const __m256 hadd0 =
              _mm256_hadd_ps(_mm256_mul_ps(in0, _mm256_loadu_ps(&r0[0])),
                             _mm256_mul_ps(in0, _mm256_loadu_ps(&r0[kStride])));
          const __m256 hadd1 = _mm256_hadd_ps(
              _mm256_mul_ps(in0, _mm256_loadu_ps(&r0[2 * kStride])),
              _mm256_mul_ps(in0, _mm256_loadu_ps(&r0[3 * kStride])));
          const __m256 hadd2 =
              _mm256_hadd_ps(_mm256_mul_ps(in0, _mm256_loadu_ps(&r4[0])),
                             _mm256_mul_ps(in0, _mm256_loadu_ps(&r4[kStride])));
          const __m256 hadd3 = _mm256_hadd_ps(
              _mm256_mul_ps(in0, _mm256_loadu_ps(&r4[2 * kStride])),
              _mm256_mul_ps(in0, _mm256_loadu_ps(&r4[3 * kStride])));
          const __m256 hh0 = _mm256_hadd_ps(hadd0, hadd1);
          const __m256 hh1 = _mm256_hadd_ps(hadd2, hadd3);
          const __m256 res0 =
              _mm256_add_ps(_mm256_permute2f128_ps(hh0, hh1, 0x20),
                            _mm256_permute2f128_ps(hh0, hh1, 0x31));
          // lo lanes accumulate rows h..h+3, hi lanes accumulate rows h+4..h+7.
          const __m256 res4 = nn_dot4_8rows_avx2(in4, r0 + 8, r4 + 8, kStride);
          const __m256 hidden = _mm256_max_ps(
              _mm256_add_ps(_mm256_add_ps(res0, _mm256_loadu_ps(&b0[h])), res4),
              _mm256_setzero_ps());
          in_result = _mm256_add_ps(
              in_result, _mm256_mul_ps(hidden, _mm256_loadu_ps(&w1[h])));
        }
      } else {
        assert(num_inputs == 14 && num_hidden == 16);
        const int kStride = 14;
        const int kRow4 = 4 * kStride;
        const __m256 in0 = _mm256_loadu_ps(input_nodes);
        const float *const in_rem = input_nodes + 8;
        int h_end = 2;
        do {
          const float *const r4 = r0 + kRow4;
          const __m256 hadd0 =
              _mm256_hadd_ps(_mm256_mul_ps(in0, _mm256_loadu_ps(&r0[0])),
                             _mm256_mul_ps(in0, _mm256_loadu_ps(&r0[kStride])));
          const __m256 hadd1 = _mm256_hadd_ps(
              _mm256_mul_ps(in0, _mm256_loadu_ps(&r0[2 * kStride])),
              _mm256_mul_ps(in0, _mm256_loadu_ps(&r0[3 * kStride])));
          const __m256 hadd2 =
              _mm256_hadd_ps(_mm256_mul_ps(in0, _mm256_loadu_ps(&r4[0])),
                             _mm256_mul_ps(in0, _mm256_loadu_ps(&r4[kStride])));
          const __m256 hadd3 = _mm256_hadd_ps(
              _mm256_mul_ps(in0, _mm256_loadu_ps(&r4[2 * kStride])),
              _mm256_mul_ps(in0, _mm256_loadu_ps(&r4[3 * kStride])));
          const __m256 hh0 = _mm256_hadd_ps(hadd0, hadd1);
          const __m256 hh1 = _mm256_hadd_ps(hadd2, hadd3);
          __m256 hidden = _mm256_add_ps(
              _mm256_add_ps(_mm256_permute2f128_ps(hh0, hh1, 0x20),
                            _mm256_permute2f128_ps(hh0, hh1, 0x31)),
              _mm256_loadu_ps(b0));
          // Accumulate the 6-input tail [8..13] sequentially to match scalar
          // addition order (lo lanes = rows h..h+3, hi lanes = rows h+4..h+7).
          for (int j = 0; j < 6; j += 2) {
            const __m256 p01 = yy_set_m128(
                _mm_setr_ps(r4[j + 8], r4[j + 9], r4[j + 8 + kStride],
                            r4[j + 9 + kStride]),
                _mm_setr_ps(r0[j + 8], r0[j + 9], r0[j + 8 + kStride],
                            r0[j + 9 + kStride]));
            const __m256 p23 = yy_set_m128(
                _mm_setr_ps(r4[j + 8 + 2 * kStride], r4[j + 9 + 2 * kStride],
                            r4[j + 8 + 3 * kStride], r4[j + 9 + 3 * kStride]),
                _mm_setr_ps(r0[j + 8 + 2 * kStride], r0[j + 9 + 2 * kStride],
                            r0[j + 8 + 3 * kStride], r0[j + 9 + 3 * kStride]));
            hidden = _mm256_add_ps(
                hidden, _mm256_mul_ps(_mm256_set1_ps(in_rem[j]),
                                      _mm256_shuffle_ps(p01, p23, 0x88)));
            hidden = _mm256_add_ps(
                hidden, _mm256_mul_ps(_mm256_set1_ps(in_rem[j + 1]),
                                      _mm256_shuffle_ps(p01, p23, 0xdd)));
          }
          hidden = _mm256_max_ps(hidden, _mm256_setzero_ps());
          in_result = _mm256_add_ps(in_result,
                                    _mm256_mul_ps(hidden, _mm256_loadu_ps(w1)));
          r0 += 8 * kStride;
          b0 += 8;
          w1 += 8;
        } while (--h_end);
      }
      const __m128 low_128 = _mm256_castps256_ps128(in_result);
      const __m128 high_128 = _mm256_extractf128_ps(in_result, 1);
      const __m128 sum_par_0 = _mm_add_ps(low_128, high_128);
      const __m128 sum_par_1 =
          _mm_add_ps(sum_par_0, _mm_movehdup_ps(sum_par_0));
      const __m128 sum_tot =
          _mm_add_ss(sum_par_1, _mm_movehl_ps(sum_par_1, sum_par_1));
      float out_val = nn_config->bias[1][0] + _mm_cvtss_f32(sum_tot);
      if (reduce_prec) out_val = nn_reduce_prec_scalar(out_val);
      output[0] = out_val;
      return;
    }
  }
  nn_predict_multi_layer_avx2(input_nodes, nn_config, reduce_prec, output);
}
