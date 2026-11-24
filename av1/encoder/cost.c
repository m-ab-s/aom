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

#include "config/av1_rtcd.h"

#include "aom_dsp/entcode.h"
#include "aom_ports/aom_once.h"
#include "aom_ports/mem.h"
#include "av1/encoder/cost.h"
#include "av1/common/entropy.h"

// round(-log2(i/256.) * (1 << AV1_PROB_COST_SHIFT)); i = 128~255 (plus 128th
// duplicate for 256).
DECLARE_ALIGNED(32, const uint16_t, av1_prob_cost[129]) = {
  512, 506, 501, 495, 489, 484, 478, 473, 467, 462, 456, 451, 446, 441, 435,
  430, 425, 420, 415, 410, 405, 400, 395, 390, 385, 380, 375, 371, 366, 361,
  356, 352, 347, 343, 338, 333, 329, 324, 320, 316, 311, 307, 302, 298, 294,
  289, 285, 281, 277, 273, 268, 264, 260, 256, 252, 248, 244, 240, 236, 232,
  228, 224, 220, 216, 212, 209, 205, 201, 197, 194, 190, 186, 182, 179, 175,
  171, 168, 164, 161, 157, 153, 150, 146, 143, 139, 136, 132, 129, 125, 122,
  119, 115, 112, 109, 105, 102, 99,  95,  92,  89,  86,  82,  79,  76,  73,
  70,  66,  63,  60,  57,  54,  51,  48,  45,  42,  38,  35,  32,  29,  26,
  23,  20,  18,  15,  12,  9,   6,   3,   3,
};

uint16_t av1_cost_lut_low[COST_LUT_LOW];

static void init_cost_luts(void) {
  for (int p = 1; p < COST_LUT_LOW; ++p)
    av1_cost_lut_low[p] = (uint16_t)av1_cost_symbol((aom_cdf_prob)p);
}

void av1_init_cost_luts(void) { aom_once(init_cost_luts); }

void av1_cost_tokens_from_cdf(int *costs, const aom_cdf_prob *cdf,
                              const int *inv_map) {
  int prev_icdf = CDF_PROB_TOP;
  if (inv_map) {
    for (int i = 0;; ++i) {
      const int cur_icdf = cdf[i];
      const int p15 =
          clamp(prev_icdf - cur_icdf, EC_MIN_PROB, CDF_PROB_TOP - 1);
      prev_icdf = cur_icdf;
      costs[inv_map[i]] = av1_cost_symbol_clamped(p15);
      if (cur_icdf == 0) break;
    }
  } else {
    for (int i = 0;; ++i) {
      const int cur_icdf = cdf[i];
      const int p15 =
          clamp(prev_icdf - cur_icdf, EC_MIN_PROB, CDF_PROB_TOP - 1);
      prev_icdf = cur_icdf;
      costs[i] = av1_cost_symbol_clamped(p15);
      if (cur_icdf == 0) break;
    }
  }
}

// Fills N=2 costs for `n` CDFs: costs[k*costs_stride + 0..1] gets the two
// symbol costs of cdf[k*cdf_stride + 0..1]. inv_map is implicitly NULL.
void av1_cost_tokens_from_cdf_2_batch_c(int *costs, int costs_stride,
                                        const uint16_t *cdf, int cdf_stride,
                                        int n) {
  assert(n >= 0);
  if (n == 0) return;
  assert(costs != NULL && cdf != NULL);
  assert(costs_stride >= 2);
  assert(n <= 1 || cdf_stride >= 2);
  for (int i = 0; i < n; ++i) {
    assert(cdf[i * cdf_stride + 1] == 0);
    av1_cost_tokens_from_cdf_2(costs + i * costs_stride, cdf + i * cdf_stride);
  }
}

// Fills N=4 costs for `n` CDFs: costs[k*costs_stride + 0..3] gets the four
// symbol costs of cdf[k*cdf_stride + 0..3]. inv_map is implicitly NULL.
void av1_cost_tokens_from_cdf_4_batch_c(int *costs, int costs_stride,
                                        const uint16_t *cdf, int cdf_stride,
                                        int n) {
  assert(n >= 0);
  if (n == 0) return;
  assert(costs != NULL && cdf != NULL);
  assert(costs_stride >= 4);
  assert(n <= 1 || cdf_stride >= 4);
  for (int i = 0; i < n; ++i)
    av1_cost_tokens_from_cdf_4(costs + i * costs_stride, cdf + i * cdf_stride);
}

// Fills `nsyms` symbol costs for `n` CDFs (inv_map is implicitly NULL).
void av1_cost_tokens_from_cdf_batch_c(int *costs, int costs_stride,
                                      const uint16_t *cdf, int cdf_stride,
                                      int nsyms, int n) {
  assert(nsyms >= 2);
  assert(n >= 0);
  if (n == 0) return;
  assert(costs != NULL && cdf != NULL);
  assert(costs_stride >= nsyms);
  assert(n <= 1 || cdf_stride >= nsyms);
  for (int c = 0; c < n; ++c) {
    int *const dst = costs + c * costs_stride;
    const uint16_t *const src = cdf + c * cdf_stride;
    assert(nsyms != 2 || src[1] == 0);
    int prev_icdf = CDF_PROB_TOP;
    int i = 0;
    do {
      const int cur_icdf = src[i];
      const int p15 =
          clamp(prev_icdf - cur_icdf, EC_MIN_PROB, CDF_PROB_TOP - 1);
      prev_icdf = cur_icdf;
      dst[i] = av1_cost_symbol_clamped(p15);
    } while (++i != nsyms);
  }
}

// Fills `nsyms` symbol costs for `n` CDFs, scattering output via `inv_map`.
// Caller guarantees 0 <= inv_map[i] < costs_stride for all 0 <= i < nsyms.
void av1_cost_tokens_from_cdf_inv_batch_c(int *costs, int costs_stride,
                                          const uint16_t *cdf, int cdf_stride,
                                          const int *inv_map, int nsyms,
                                          int n) {
  assert(nsyms >= 2);
  assert(n >= 0);
  if (n == 0) return;
  assert(costs != NULL && cdf != NULL && inv_map != NULL);
  assert(costs_stride >= nsyms);
  assert(n <= 1 || cdf_stride >= nsyms);
  for (int c = 0; c < n; ++c) {
    int *const dst = costs + c * costs_stride;
    const uint16_t *const src = cdf + c * cdf_stride;
    int prev_icdf = CDF_PROB_TOP;
    int i = 0;
    do {
      const int cur_icdf = src[i];
      const int p15 =
          clamp(prev_icdf - cur_icdf, EC_MIN_PROB, CDF_PROB_TOP - 1);
      prev_icdf = cur_icdf;
      assert(inv_map[i] >= 0 && inv_map[i] < costs_stride);
      dst[inv_map[i]] = av1_cost_symbol_clamped(p15);
    } while (++i != nsyms);
  }
}
