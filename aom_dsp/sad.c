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

#include <stdlib.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_ports/mem.h"
#include "aom_dsp/blend.h"

/* Sum the difference between every corresponding element of the buffers. */
static inline unsigned int sad(const uint8_t *a, int a_stride, const uint8_t *b,
                               int b_stride, int width, int height) {
  int y, x;
  unsigned int sad = 0;

  for (y = 0; y < height; y++) {
    for (x = 0; x < width; x++) {
      sad += abs(a[x] - b[x]);
    }

    a += a_stride;
    b += b_stride;
  }
  return sad;
}

#define SADMXN(m, n)                                                      \
  unsigned int aom_sad##m##x##n##_c(const uint8_t *src, int src_stride,   \
                                    const uint8_t *ref, int ref_stride) { \
    return sad(src, src_stride, ref, ref_stride, m, n);                   \
  }

#define SADMXN_AVG(m, n)                                                    \
  unsigned int aom_sad##m##x##n##_avg_c(const uint8_t *src, int src_stride, \
                                        const uint8_t *ref, int ref_stride, \
                                        const uint8_t *second_pred) {       \
    uint8_t comp_pred[m * n];                                               \
    aom_comp_avg_pred(comp_pred, second_pred, m, n, ref, ref_stride);       \
    return sad(src, src_stride, comp_pred, m, m, n);                        \
  }

#define SADMXN_SKIP(m, n)                                                     \
  unsigned int aom_sad_skip_##m##x##n##_c(const uint8_t *src, int src_stride, \
                                          const uint8_t *ref,                 \
                                          int ref_stride) {                   \
    return 2 * sad(src, 2 * src_stride, ref, 2 * ref_stride, (m), (n / 2));   \
  }

#define SADMXN_NO_SKIP(m, n) \
  SADMXN(m, n)               \
  SADMXN_AVG(m, n)

#define SADMXN_NO_AVG(m, n) \
  SADMXN(m, n)              \
  SADMXN_SKIP(m, n)

#define SADMXN_ALL(m, n) \
  SADMXN(m, n)           \
  SADMXN_AVG(m, n)       \
  SADMXN_SKIP(m, n)

// Calculate sad against 4 reference locations and store each in sad_array
#define SAD_MXNX4D_NO_SKIP(m, n)                                           \
  void aom_sad##m##x##n##x4d_c(const uint8_t *src, int src_stride,         \
                               const uint8_t *const ref_array[4],          \
                               int ref_stride, uint32_t sad_array[4]) {    \
    int i;                                                                 \
    for (i = 0; i < 4; ++i) {                                              \
      sad_array[i] =                                                       \
          aom_sad##m##x##n##_c(src, src_stride, ref_array[i], ref_stride); \
    }                                                                      \
  }

#define SAD_MXNX4D(m, n)                                                      \
  SAD_MXNX4D_NO_SKIP(m, n)                                                    \
  void aom_sad_skip_##m##x##n##x4d_c(const uint8_t *src, int src_stride,      \
                                     const uint8_t *const ref_array[4],       \
                                     int ref_stride, uint32_t sad_array[4]) { \
    int i;                                                                    \
    for (i = 0; i < 4; ++i) {                                                 \
      sad_array[i] = 2 * sad(src, 2 * src_stride, ref_array[i],               \
                             2 * ref_stride, (m), (n / 2));                   \
    }                                                                         \
  }
// Call SIMD version of aom_sad_mxnx4d if the 3d version is unavailable.
#define SAD_MXNX3D(m, n)                                                      \
  void aom_sad##m##x##n##x3d_c(const uint8_t *src, int src_stride,            \
                               const uint8_t *const ref_array[4],             \
                               int ref_stride, uint32_t sad_array[4]) {       \
    aom_sad##m##x##n##x4d(src, src_stride, ref_array, ref_stride, sad_array); \
  }

// 128x128
SADMXN_ALL(128, 128)
SAD_MXNX4D(128, 128)
SAD_MXNX3D(128, 128)

// 128x64
SADMXN_ALL(128, 64)
SAD_MXNX4D(128, 64)
SAD_MXNX3D(128, 64)

// 64x128
SADMXN_ALL(64, 128)
SAD_MXNX4D(64, 128)
SAD_MXNX3D(64, 128)

// 64x64
SADMXN_ALL(64, 64)
SAD_MXNX4D(64, 64)
SAD_MXNX3D(64, 64)

// 64x32
SADMXN_ALL(64, 32)
SAD_MXNX4D(64, 32)
SAD_MXNX3D(64, 32)

// 32x64
SADMXN_ALL(32, 64)
SAD_MXNX4D(32, 64)
SAD_MXNX3D(32, 64)

// 32x32
SADMXN_ALL(32, 32)
SAD_MXNX4D(32, 32)
SAD_MXNX3D(32, 32)

// 32x16
SADMXN_ALL(32, 16)
SAD_MXNX4D(32, 16)
SAD_MXNX3D(32, 16)

// 16x32
SADMXN_ALL(16, 32)
SAD_MXNX4D(16, 32)
SAD_MXNX3D(16, 32)

// 16x16
SADMXN_ALL(16, 16)
SAD_MXNX4D(16, 16)
SAD_MXNX3D(16, 16)

// 16x8
SADMXN_NO_SKIP(16, 8)
SAD_MXNX4D_NO_SKIP(16, 8)
SAD_MXNX3D(16, 8)

// 8x16
SADMXN_ALL(8, 16)
SAD_MXNX4D(8, 16)
SAD_MXNX3D(8, 16)

// 8x8
SADMXN_NO_SKIP(8, 8)
SAD_MXNX4D_NO_SKIP(8, 8)
SAD_MXNX3D(8, 8)

// 8x4
SADMXN(8, 4)
SAD_MXNX4D_NO_SKIP(8, 4)
SAD_MXNX3D(8, 4)

// 4x8
SADMXN(4, 8)
SAD_MXNX4D_NO_SKIP(4, 8)
SAD_MXNX3D(4, 8)

// 4x4
SADMXN(4, 4)
SAD_MXNX4D_NO_SKIP(4, 4)
SAD_MXNX3D(4, 4)

#if !CONFIG_REALTIME_ONLY
SADMXN_NO_AVG(4, 16)
SAD_MXNX4D(4, 16)
SADMXN(16, 4)
SAD_MXNX4D_NO_SKIP(16, 4)
SADMXN_ALL(8, 32)
SAD_MXNX4D(8, 32)
SADMXN_NO_SKIP(32, 8)
SAD_MXNX4D_NO_SKIP(32, 8)
SADMXN_ALL(16, 64)
SAD_MXNX4D(16, 64)
SADMXN_ALL(64, 16)
SAD_MXNX4D(64, 16)
SAD_MXNX3D(4, 16)
SAD_MXNX3D(16, 4)
SAD_MXNX3D(8, 32)
SAD_MXNX3D(32, 8)
SAD_MXNX3D(16, 64)
SAD_MXNX3D(64, 16)
#endif  // !CONFIG_REALTIME_ONLY

#if CONFIG_AV1_HIGHBITDEPTH
static inline unsigned int highbd_sad(const uint8_t *a8, int a_stride,
                                      const uint8_t *b8, int b_stride,
                                      int width, int height) {
  int y, x;
  unsigned int sad = 0;
  const uint16_t *a = CONVERT_TO_SHORTPTR(a8);
  const uint16_t *b = CONVERT_TO_SHORTPTR(b8);
  for (y = 0; y < height; y++) {
    for (x = 0; x < width; x++) {
      sad += abs(a[x] - b[x]);
    }

    a += a_stride;
    b += b_stride;
  }
  return sad;
}

static inline unsigned int highbd_sadb(const uint8_t *a8, int a_stride,
                                       const uint8_t *b8, int b_stride,
                                       int width, int height) {
  int y, x;
  unsigned int sad = 0;
  const uint16_t *a = CONVERT_TO_SHORTPTR(a8);
  const uint16_t *b = CONVERT_TO_SHORTPTR(b8);
  for (y = 0; y < height; y++) {
    for (x = 0; x < width; x++) {
      sad += abs(a[x] - b[x]);
    }

    a += a_stride;
    b += b_stride;
  }
  return sad;
}

#define HIGHBD_SADMXN(m, n)                                                    \
  unsigned int aom_highbd_sad##m##x##n##_c(const uint8_t *src, int src_stride, \
                                           const uint8_t *ref,                 \
                                           int ref_stride) {                   \
    return highbd_sad(src, src_stride, ref, ref_stride, m, n);                 \
  }

#define HIGHBD_SADMXN_AVG(m, n)                                               \
  unsigned int aom_highbd_sad##m##x##n##_avg_c(                               \
      const uint8_t *src, int src_stride, const uint8_t *ref, int ref_stride, \
      const uint8_t *second_pred) {                                           \
    uint16_t comp_pred[m * n];                                                \
    uint8_t *const comp_pred8 = CONVERT_TO_BYTEPTR(comp_pred);                \
    aom_highbd_comp_avg_pred(comp_pred8, second_pred, m, n, ref, ref_stride); \
    return highbd_sadb(src, src_stride, comp_pred8, m, m, n);                 \
  }

#define HIGHBD_SADMXN_SKIP(m, n)                                               \
  unsigned int aom_highbd_sad_skip_##m##x##n##_c(                              \
      const uint8_t *src, int src_stride, const uint8_t *ref,                  \
      int ref_stride) {                                                        \
    return 2 *                                                                 \
           highbd_sad(src, 2 * src_stride, ref, 2 * ref_stride, (m), (n / 2)); \
  }

#define HIGHBD_SADMXN_NO_SKIP(m, n) \
  HIGHBD_SADMXN(m, n)               \
  HIGHBD_SADMXN_AVG(m, n)

#define HIGHBD_SADMXN_NO_AVG(m, n) \
  HIGHBD_SADMXN(m, n)              \
  HIGHBD_SADMXN_SKIP(m, n)

#define HIGHBD_SADMXN_ALL(m, n) \
  HIGHBD_SADMXN(m, n)           \
  HIGHBD_SADMXN_AVG(m, n)       \
  HIGHBD_SADMXN_SKIP(m, n)

#define HIGHBD_SAD_MXNX4D_NO_SKIP(m, n)                                        \
  void aom_highbd_sad##m##x##n##x4d_c(const uint8_t *src, int src_stride,      \
                                      const uint8_t *const ref_array[4],       \
                                      int ref_stride, uint32_t sad_array[4]) { \
    int i;                                                                     \
    for (i = 0; i < 4; ++i) {                                                  \
      sad_array[i] = aom_highbd_sad##m##x##n##_c(src, src_stride,              \
                                                 ref_array[i], ref_stride);    \
    }                                                                          \
  }

#define HIGHBD_SAD_MXNX4D(m, n)                                              \
  HIGHBD_SAD_MXNX4D_NO_SKIP(m, n)                                            \
  void aom_highbd_sad_skip_##m##x##n##x4d_c(                                 \
      const uint8_t *src, int src_stride, const uint8_t *const ref_array[4], \
      int ref_stride, uint32_t sad_array[4]) {                               \
    int i;                                                                   \
    for (i = 0; i < 4; ++i) {                                                \
      sad_array[i] = 2 * highbd_sad(src, 2 * src_stride, ref_array[i],       \
                                    2 * ref_stride, (m), (n / 2));           \
    }                                                                        \
  }
// Call SIMD version of aom_highbd_sad_mxnx4d if the 3d version is unavailable.
#define HIGHBD_SAD_MXNX3D(m, n)                                                \
  void aom_highbd_sad##m##x##n##x3d_c(const uint8_t *src, int src_stride,      \
                                      const uint8_t *const ref_array[4],       \
                                      int ref_stride, uint32_t sad_array[4]) { \
    aom_highbd_sad##m##x##n##x4d(src, src_stride, ref_array, ref_stride,       \
                                 sad_array);                                   \
  }

// 128x128
HIGHBD_SADMXN_ALL(128, 128)
HIGHBD_SAD_MXNX4D(128, 128)
HIGHBD_SAD_MXNX3D(128, 128)

// 128x64
HIGHBD_SADMXN_ALL(128, 64)
HIGHBD_SAD_MXNX4D(128, 64)
HIGHBD_SAD_MXNX3D(128, 64)

// 64x128
HIGHBD_SADMXN_ALL(64, 128)
HIGHBD_SAD_MXNX4D(64, 128)
HIGHBD_SAD_MXNX3D(64, 128)

// 64x64
HIGHBD_SADMXN_ALL(64, 64)
HIGHBD_SAD_MXNX4D(64, 64)
HIGHBD_SAD_MXNX3D(64, 64)

// 64x32
HIGHBD_SADMXN_ALL(64, 32)
HIGHBD_SAD_MXNX4D(64, 32)
HIGHBD_SAD_MXNX3D(64, 32)

// 32x64
HIGHBD_SADMXN_ALL(32, 64)
HIGHBD_SAD_MXNX4D(32, 64)
HIGHBD_SAD_MXNX3D(32, 64)

// 32x32
HIGHBD_SADMXN_ALL(32, 32)
HIGHBD_SAD_MXNX4D(32, 32)
HIGHBD_SAD_MXNX3D(32, 32)

// 32x16
HIGHBD_SADMXN_ALL(32, 16)
HIGHBD_SAD_MXNX4D(32, 16)
HIGHBD_SAD_MXNX3D(32, 16)

// 16x32
HIGHBD_SADMXN_ALL(16, 32)
HIGHBD_SAD_MXNX4D(16, 32)
HIGHBD_SAD_MXNX3D(16, 32)

// 16x16
HIGHBD_SADMXN_ALL(16, 16)
HIGHBD_SAD_MXNX4D(16, 16)
HIGHBD_SAD_MXNX3D(16, 16)

// 16x8
HIGHBD_SADMXN_NO_SKIP(16, 8)
HIGHBD_SAD_MXNX4D_NO_SKIP(16, 8)
HIGHBD_SAD_MXNX3D(16, 8)

// 8x16
HIGHBD_SADMXN_ALL(8, 16)
HIGHBD_SAD_MXNX4D(8, 16)
HIGHBD_SAD_MXNX3D(8, 16)

// 8x8
HIGHBD_SADMXN_NO_SKIP(8, 8)
HIGHBD_SAD_MXNX4D_NO_SKIP(8, 8)
HIGHBD_SAD_MXNX3D(8, 8)

// 8x4
HIGHBD_SADMXN(8, 4)
HIGHBD_SAD_MXNX4D_NO_SKIP(8, 4)
HIGHBD_SAD_MXNX3D(8, 4)

// 4x8
HIGHBD_SADMXN(4, 8)
HIGHBD_SAD_MXNX4D_NO_SKIP(4, 8)
HIGHBD_SAD_MXNX3D(4, 8)

// 4x4
HIGHBD_SADMXN(4, 4)
HIGHBD_SAD_MXNX4D_NO_SKIP(4, 4)
HIGHBD_SAD_MXNX3D(4, 4)

#if !CONFIG_REALTIME_ONLY
HIGHBD_SADMXN_NO_AVG(4, 16)
HIGHBD_SAD_MXNX4D(4, 16)
HIGHBD_SADMXN(16, 4)
HIGHBD_SAD_MXNX4D_NO_SKIP(16, 4)
HIGHBD_SADMXN_ALL(8, 32)
HIGHBD_SAD_MXNX4D(8, 32)
HIGHBD_SADMXN_NO_SKIP(32, 8)
HIGHBD_SAD_MXNX4D_NO_SKIP(32, 8)
HIGHBD_SADMXN_ALL(16, 64)
HIGHBD_SAD_MXNX4D(16, 64)
HIGHBD_SADMXN_ALL(64, 16)
HIGHBD_SAD_MXNX4D(64, 16)

HIGHBD_SAD_MXNX3D(4, 16)
HIGHBD_SAD_MXNX3D(16, 4)
HIGHBD_SAD_MXNX3D(8, 32)
HIGHBD_SAD_MXNX3D(32, 8)
HIGHBD_SAD_MXNX3D(16, 64)
HIGHBD_SAD_MXNX3D(64, 16)
#endif  // !CONFIG_REALTIME_ONLY
#endif  // CONFIG_AV1_HIGHBITDEPTH

// Computes the SAD of a width x height block against four references and
// returns a 4-bit mask with bit k set iff SAD_k < thresh. Returns 0 as soon as
// all four partial SADs reach thresh, since partial sums never decrease.
// sad_array is only written when the returned mask is non-zero, in which case
// it holds the full SADs of all four references.
int aom_sad_x4d_thresh_c(const uint8_t *src_ptr, int src_stride,
                         const uint8_t *const ref_ptr[4], int ref_stride,
                         int width, int height, unsigned int thresh,
                         uint32_t sad_array[4]) {
  if (thresh == 0) return 0;
  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  const uint8_t *r0 = ref_ptr[0], *r1 = ref_ptr[1];
  const uint8_t *r2 = ref_ptr[2], *r3 = ref_ptr[3];
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int sv = src_ptr[x];
      s0 += (uint32_t)abs(sv - r0[x]);
      s1 += (uint32_t)abs(sv - r1[x]);
      s2 += (uint32_t)abs(sv - r2[x]);
      s3 += (uint32_t)abs(sv - r3[x]);
    }
    if ((s0 >= thresh) & (s1 >= thresh) & (s2 >= thresh) & (s3 >= thresh))
      return 0;
    src_ptr += src_stride;
    r0 += ref_stride;
    r1 += ref_stride;
    r2 += ref_stride;
    r3 += ref_stride;
  }
  const int mask = (s0 < thresh) | ((s1 < thresh) << 1) | ((s2 < thresh) << 2) |
                   ((s3 < thresh) << 3);
  if (mask) {
    sad_array[0] = s0;
    sad_array[1] = s1;
    sad_array[2] = s2;
    sad_array[3] = s3;
  }
  return mask;
}

// Same as aom_sad_x4d_thresh_c(), but the SAD is computed against the compound
// average of ref_ptr[k] and second_pred, rounded as in aom_comp_avg_pred().
// second_pred has a stride of width.
int aom_sad_avg_x4d_thresh_c(const uint8_t *src_ptr, int src_stride,
                             const uint8_t *const ref_ptr[4], int ref_stride,
                             const uint8_t *second_pred, int width, int height,
                             unsigned int thresh, uint32_t sad_array[4]) {
  if (thresh == 0) return 0;
  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  const uint8_t *r0 = ref_ptr[0], *r1 = ref_ptr[1];
  const uint8_t *r2 = ref_ptr[2], *r3 = ref_ptr[3];
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int sv = src_ptr[x];
      const int pv = second_pred[x];
      s0 += (uint32_t)abs(sv - ((r0[x] + pv + 1) >> 1));
      s1 += (uint32_t)abs(sv - ((r1[x] + pv + 1) >> 1));
      s2 += (uint32_t)abs(sv - ((r2[x] + pv + 1) >> 1));
      s3 += (uint32_t)abs(sv - ((r3[x] + pv + 1) >> 1));
    }
    if ((s0 >= thresh) & (s1 >= thresh) & (s2 >= thresh) & (s3 >= thresh))
      return 0;
    src_ptr += src_stride;
    second_pred += width;
    r0 += ref_stride;
    r1 += ref_stride;
    r2 += ref_stride;
    r3 += ref_stride;
  }
  const int mask = (s0 < thresh) | ((s1 < thresh) << 1) | ((s2 < thresh) << 2) |
                   ((s3 < thresh) << 3);
  if (mask) {
    sad_array[0] = s0;
    sad_array[1] = s1;
    sad_array[2] = s2;
    sad_array[3] = s3;
  }
  return mask;
}

// Same as aom_sad_x4d_thresh_c(), but the SAD is computed against the A64 blend
// of ref_ptr[k] and second_pred, as in aom_masked_sad(). The mask weights
// ref_ptr[k] when invert_mask is 0 and second_pred when it is 1. second_pred
// has a stride of width.
int aom_masked_sad_x4d_thresh_c(const uint8_t *src_ptr, int src_stride,
                                const uint8_t *const ref_ptr[4], int ref_stride,
                                const uint8_t *second_pred, const uint8_t *msk,
                                int msk_stride, int invert_mask, int width,
                                int height, unsigned int thresh,
                                uint32_t sad_array[4]) {
  if (thresh == 0) return 0;
  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  const uint8_t *r0 = ref_ptr[0], *r1 = ref_ptr[1];
  const uint8_t *r2 = ref_ptr[2], *r3 = ref_ptr[3];
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int sv = src_ptr[x];
      const int pv = second_pred[x];
      const int mv = msk[x];
      const int w_r = invert_mask ? (AOM_BLEND_A64_MAX_ALPHA - mv) : mv;
      const int w_p = AOM_BLEND_A64_MAX_ALPHA - w_r;
      const int base = w_p * pv + (1 << (AOM_BLEND_A64_ROUND_BITS - 1));
      s0 += (uint32_t)abs(sv -
                          ((w_r * r0[x] + base) >> AOM_BLEND_A64_ROUND_BITS));
      s1 += (uint32_t)abs(sv -
                          ((w_r * r1[x] + base) >> AOM_BLEND_A64_ROUND_BITS));
      s2 += (uint32_t)abs(sv -
                          ((w_r * r2[x] + base) >> AOM_BLEND_A64_ROUND_BITS));
      s3 += (uint32_t)abs(sv -
                          ((w_r * r3[x] + base) >> AOM_BLEND_A64_ROUND_BITS));
    }
    if ((s0 >= thresh) & (s1 >= thresh) & (s2 >= thresh) & (s3 >= thresh))
      return 0;
    src_ptr += src_stride;
    second_pred += width;
    msk += msk_stride;
    r0 += ref_stride;
    r1 += ref_stride;
    r2 += ref_stride;
    r3 += ref_stride;
  }
  const int mask = (s0 < thresh) | ((s1 < thresh) << 1) | ((s2 < thresh) << 2) |
                   ((s3 < thresh) << 3);
  if (mask) {
    sad_array[0] = s0;
    sad_array[1] = s1;
    sad_array[2] = s2;
    sad_array[3] = s3;
  }
  return mask;
}
