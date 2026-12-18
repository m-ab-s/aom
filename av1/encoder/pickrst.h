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
#ifndef AOM_AV1_ENCODER_PICKRST_H_
#define AOM_AV1_ENCODER_PICKRST_H_

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "config/aom_config.h"

#ifdef __cplusplus
extern "C" {
#endif

#if !CONFIG_REALTIME_ONLY
#include "av1/common/restoration.h"
#endif
#include "av1/encoder/encoder.h"

struct yv12_buffer_config;
struct AV1_COMP;

// Enable extra debugging for loop restoration costing?
//
// If this is set to 1, then we record not just the selected LR parameters, but
// also the values which the search process thinks they should be delta-coded
// against. Then, when writing out the bitstream, we verify this information,
// to help ensure that the search code is costing things properly
#define DEBUG_LR_COSTING 0

#if DEBUG_LR_COSTING
#define MAX_LR_UNITS_W 64
#define MAX_LR_UNITS_H 64

// Storage for reference parameters.
//
// The storage size is determined by:
// * This is always written and then checked within the same frame encode pass,
//   so we do not need to buffer multiple frames of data
// * The parameters can be different per plane within one frame
// * The relevant set of ref parameters can differ between the search where
//   we set the frame restoration mode to RESTORE_WIENER, and the search where
//   we set it to RESTORE_SWITCHABLE.
//   So we need to store at least two sets of Wiener params and two sets of
//   SGR params, and the easiest way to do this is to index by
//   frame_restoration_type
extern RestorationUnitInfo lr_ref_params[RESTORE_TYPES][MAX_MB_PLANE]
                                        [MAX_LR_UNITS_W * MAX_LR_UNITS_H];
#endif  // DEBUG_LR_COSTING

static const uint8_t g_shuffle_stats_data[16] = {
  0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8,
};

static const uint8_t g_shuffle_stats_highbd_data[32] = {
  0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9,
  0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9,
};

static inline uint8_t find_average(const uint8_t *src, int h_start, int h_end,
                                   int v_start, int v_end, int stride) {
  uint64_t sum = 0;
  for (int i = v_start; i < v_end; i++) {
    for (int j = h_start; j < h_end; j++) {
      sum += src[i * stride + j];
    }
  }
  uint64_t avg = sum / ((v_end - v_start) * (h_end - h_start));
  return (uint8_t)avg;
}

#if CONFIG_AV1_HIGHBITDEPTH
static inline uint16_t find_average_highbd(const uint16_t *src, int h_start,
                                           int h_end, int v_start, int v_end,
                                           int stride) {
  uint64_t sum = 0;
  for (int i = v_start; i < v_end; i++) {
    for (int j = h_start; j < h_end; j++) {
      sum += src[i * stride + j];
    }
  }
  uint64_t avg = sum / ((v_end - v_start) * (h_end - h_start));
  return (uint16_t)avg;
}
#endif

#if !CONFIG_REALTIME_ONLY
/*!\cond */
typedef struct SgrSearchStats {
  int width;
  int height;
  int stride;
  int r0_rows;
  int r1_rows;
  int bit_depth;
  uint32_t *p_r0;
  void *sum1_r0;
  uint32_t *p_r1;
  uint16_t *sum1_r1;
  void *prep_scratch;
  size_t prep_scratch_size;
} SgrSearchStats;

static inline size_t av1_sgr_align_size(size_t size) {
  return (size + (size_t)(SGRPROJ_SGR_BUF_ALIGN - 1)) &
         ~(size_t)(SGRPROJ_SGR_BUF_ALIGN - 1);
}

static inline int av1_sgr_add_aligned_bytes(size_t count, size_t elem_size,
                                            size_t *chunk_bytes,
                                            size_t *total_bytes) {
  if (count > SIZE_MAX / elem_size) return -1;
  const size_t raw = count * elem_size;
  if (raw > SIZE_MAX - (size_t)(SGRPROJ_SGR_BUF_ALIGN - 1)) return -1;
  const size_t aligned = av1_sgr_align_size(raw);
  if (aligned > SIZE_MAX - *total_bytes) return -1;
  if (chunk_bytes != NULL) *chunk_bytes = aligned;
  *total_bytes += aligned;
  return 0;
}

static inline size_t av1_sgr_prep_scratch_bytes(int max_w) {
  if (max_w <= 0 || max_w > INT_MAX - 48) return 0;
  const size_t tmp_stride = ((size_t)max_w + 48 + 15) & ~(size_t)15;
  const size_t ring_stride = ((size_t)max_w + 32 + 15) & ~(size_t)15;
  if (ring_stride > SIZE_MAX / 5) return 0;
  size_t total = 0;
  if (av1_sgr_add_aligned_bytes(tmp_stride, sizeof(uint16_t), NULL, &total) !=
          0 ||
      av1_sgr_add_aligned_bytes(tmp_stride, sizeof(int32_t), NULL, &total) !=
          0 ||
      av1_sgr_add_aligned_bytes(3 * ring_stride, sizeof(uint16_t), NULL,
                                &total) != 0 ||
      av1_sgr_add_aligned_bytes(5 * ring_stride, sizeof(uint16_t), NULL,
                                &total) != 0 ||
      av1_sgr_add_aligned_bytes(3 * ring_stride, sizeof(int32_t), NULL,
                                &total) != 0 ||
      av1_sgr_add_aligned_bytes(5 * ring_stride, sizeof(int32_t), NULL,
                                &total) != 0) {
    return 0;
  }
  return total;
}

static inline int av1_sgr_calc_layout_sizes(
    int width, int height, int bit_depth, size_t *stride_out,
    size_t *r0_rows_out, size_t *r1_rows_out, size_t *p_r0_bytes_out,
    size_t *sum1_r0_bytes_out, size_t *p_r1_bytes_out,
    size_t *sum1_r1_bytes_out, size_t *prep_bytes_out, size_t *needed_out) {
  if (width <= 0 || height <= 0 || width > INT_MAX - 64 ||
      height > INT_MAX - 3) {
    return -1;
  }
  if (bit_depth != 8 && bit_depth != 10 && bit_depth != 12) return -1;

  const size_t stride = ((size_t)width + 2 + 7) & ~(size_t)7;
  const size_t r0_rows = ((size_t)height + 3) >> 1;
  const size_t r1_rows = (size_t)height + 2;
  if (r0_rows > SIZE_MAX / stride || r1_rows > SIZE_MAX / stride) return -1;

  const size_t r0_pels = r0_rows * stride;
  const size_t r1_pels = r1_rows * stride;
  const size_t sum1_r0_elem =
      (bit_depth > 10) ? sizeof(int32_t) : sizeof(uint16_t);
  size_t needed = 0;
  size_t p_r0_bytes = 0, sum1_r0_bytes = 0, p_r1_bytes = 0, sum1_r1_bytes = 0;
  if (av1_sgr_add_aligned_bytes(r0_pels, sizeof(uint32_t), &p_r0_bytes,
                                &needed) != 0 ||
      av1_sgr_add_aligned_bytes(r0_pels, sum1_r0_elem, &sum1_r0_bytes,
                                &needed) != 0 ||
      av1_sgr_add_aligned_bytes(r1_pels, sizeof(uint32_t), &p_r1_bytes,
                                &needed) != 0 ||
      av1_sgr_add_aligned_bytes(r1_pels, sizeof(uint16_t), &sum1_r1_bytes,
                                &needed) != 0) {
    return -1;
  }
  const size_t prep_bytes = av1_sgr_prep_scratch_bytes(width);
  if (prep_bytes == 0 || prep_bytes > SIZE_MAX - needed) return -1;
  needed += prep_bytes;

  if (stride_out != NULL) *stride_out = stride;
  if (r0_rows_out != NULL) *r0_rows_out = r0_rows;
  if (r1_rows_out != NULL) *r1_rows_out = r1_rows;
  if (p_r0_bytes_out != NULL) *p_r0_bytes_out = p_r0_bytes;
  if (sum1_r0_bytes_out != NULL) *sum1_r0_bytes_out = sum1_r0_bytes;
  if (p_r1_bytes_out != NULL) *p_r1_bytes_out = p_r1_bytes;
  if (sum1_r1_bytes_out != NULL) *sum1_r1_bytes_out = sum1_r1_bytes;
  if (prep_bytes_out != NULL) *prep_bytes_out = prep_bytes;
  if (needed_out != NULL) *needed_out = needed;
  return 0;
}

static inline size_t av1_sgr_search_stats_buf_size(int max_w, int max_h,
                                                   int bit_depth) {
  size_t needed = 0;
  if (av1_sgr_calc_layout_sizes(max_w, max_h, bit_depth, NULL, NULL, NULL, NULL,
                                NULL, NULL, NULL, NULL, &needed) != 0) {
    return 0;
  }
  if (needed > SIZE_MAX - (size_t)(SGRPROJ_SGR_BUF_ALIGN - 1)) return 0;
  return (size_t)(SGRPROJ_SGR_BUF_ALIGN - 1) + needed;
}

static inline int av1_sgr_init_search_stats_ptrs(int width, int height,
                                                 int bit_depth, void *buf,
                                                 size_t buf_size,
                                                 SgrSearchStats *stats) {
  if (buf == NULL || stats == NULL) return -1;

  size_t stride = 0, r0_rows = 0, r1_rows = 0;
  size_t p_r0_bytes = 0, sum1_r0_bytes = 0, p_r1_bytes = 0, sum1_r1_bytes = 0;
  size_t prep_bytes = 0, needed = 0;
  if (av1_sgr_calc_layout_sizes(width, height, bit_depth, &stride, &r0_rows,
                                &r1_rows, &p_r0_bytes, &sum1_r0_bytes,
                                &p_r1_bytes, &sum1_r1_bytes, &prep_bytes,
                                &needed) != 0) {
    return -1;
  }

  const size_t align_mask = (size_t)(SGRPROJ_SGR_BUF_ALIGN - 1);
  const size_t align_rem = (size_t)((uintptr_t)buf & (uintptr_t)align_mask);
  const size_t align_pad =
      (align_rem == 0) ? 0 : (size_t)SGRPROJ_SGR_BUF_ALIGN - align_rem;
  if (buf_size < align_pad || buf_size - align_pad < needed) return -1;

  uint8_t *ptr = (uint8_t *)buf + align_pad;
  stats->width = width;
  stats->height = height;
  stats->stride = (int)stride;
  stats->r0_rows = (int)r0_rows;
  stats->r1_rows = (int)r1_rows;
  stats->bit_depth = bit_depth;
  stats->p_r0 = (uint32_t *)ptr;
  ptr += p_r0_bytes;
  stats->sum1_r0 = (void *)ptr;
  ptr += sum1_r0_bytes;
  stats->p_r1 = (uint32_t *)ptr;
  ptr += p_r1_bytes;
  stats->sum1_r1 = (uint16_t *)ptr;
  ptr += sum1_r1_bytes;
  stats->prep_scratch = (void *)ptr;
  stats->prep_scratch_size = prep_bytes;
  return 0;
}

static inline void av1_sgr_unpack_prep_scratch(
    const SgrSearchStats *stats, uint16_t **row_d, int32_t **row_d2,
    uint16_t *h1_d[3], uint16_t *h2_d[5], int32_t *h1_d2[3], int32_t *h2_d2[5],
    int *ring_stride_out) {
  const size_t tmp_stride = ((size_t)stats->width + 48 + 15) & ~(size_t)15;
  const size_t ring_stride = ((size_t)stats->width + 32 + 15) & ~(size_t)15;
  uint8_t *ptr = (uint8_t *)stats->prep_scratch;

  *row_d = (uint16_t *)ptr + 16;
  ptr += av1_sgr_align_size(tmp_stride * sizeof(uint16_t));

  *row_d2 = (int32_t *)ptr + 16;
  ptr += av1_sgr_align_size(tmp_stride * sizeof(int32_t));

  uint16_t *const h1_d_base = (uint16_t *)ptr;
  ptr += av1_sgr_align_size(3 * ring_stride * sizeof(uint16_t));
  for (int i = 0; i < 3; ++i) h1_d[i] = h1_d_base + (size_t)i * ring_stride;

  uint16_t *const h2_d_base = (uint16_t *)ptr;
  ptr += av1_sgr_align_size(5 * ring_stride * sizeof(uint16_t));
  for (int i = 0; i < 5; ++i) h2_d[i] = h2_d_base + (size_t)i * ring_stride;

  int32_t *const h1_d2_base = (int32_t *)ptr;
  ptr += av1_sgr_align_size(3 * ring_stride * sizeof(int32_t));
  for (int i = 0; i < 3; ++i) h1_d2[i] = h1_d2_base + (size_t)i * ring_stride;

  int32_t *const h2_d2_base = (int32_t *)ptr;
  for (int i = 0; i < 5; ++i) h2_d2[i] = h2_d2_base + (size_t)i * ring_stride;

  if (ring_stride_out != NULL) *ring_stride_out = (int)ring_stride;
}
/*!\endcond */
#endif  // !CONFIG_REALTIME_ONLY

/*!\brief Algorithm for AV1 loop restoration search and estimation.
 *
 * \ingroup in_loop_restoration
 * This function determines proper restoration filter types and
 * associated parameters for each restoration unit in a frame.
 *
 * \param[in]       sd           Source frame buffer
 * \param[in,out]   cpi          Top-level encoder structure
 *
 * \remark Nothing is returned. Instead, chosen restoration filter
 * types and parameters are stored per plane in the \c rst_info structure
 * of type \ref RestorationInfo inside \c cpi->common:
 * \arg \c rst_info[ \c 0 ]: Chosen parameters for Y plane
 * \arg \c rst_info[ \c 1 ]: Chosen parameters for U plane if it exists
 * \arg \c rst_info[ \c 2 ]: Chosen parameters for V plane if it exists
 * \par
 * The following fields in each \c rst_info[ \c p], \c p = 0, 1, 2
 * are populated:
 * \arg \c rst_info[ \c p ].\c frame_restoration_type
 * \arg \c rst_info[ \c p ].\c unit_info[ \c u ],
 * for each \c u in 0, 1, ..., \c n( \c p ) - 1,
 * where \c n( \c p ) is the number of restoration units in plane \c p.
 * \par
 * The following fields in each \c rst_info[ \c p ].\c unit_info[ \c u ],
 * \c p = 0, 1, 2 and \c u = 0, 1, ..., \c n( \c p ) - 1, of type
 * \ref RestorationUnitInfo are populated:
 * \arg \c rst_info[ \c p ].\c unit_info[ \c u ].\c restoration_type
 * \arg \c rst_info[ \c p ].\c unit_info[ \c u ].\c wiener_info OR
 *      \c rst_info[ \c p ].\c unit_info[ \c u ].\c sgrproj_info OR
 *      neither, depending on
 *      \c rst_info[ \c p ].\c unit_info[ \c u ].\c restoration_type
 *
 */
void av1_pick_filter_restoration(const YV12_BUFFER_CONFIG *sd, AV1_COMP *cpi);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AOM_AV1_ENCODER_PICKRST_H_
