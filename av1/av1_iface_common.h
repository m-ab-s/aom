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
#ifndef AOM_AV1_AV1_IFACE_COMMON_H_
#define AOM_AV1_AV1_IFACE_COMMON_H_

#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "aom_ports/mem.h"
#include "aom_scale/yv12config.h"

extern aom_codec_iface_t aom_codec_av1_inspect_algo;

static inline void yuvconfig2image(aom_image_t *img,
                                   const YV12_BUFFER_CONFIG *yv12,
                                   void *user_priv) {
  /* aom_img_wrap() doesn't allow specifying independent strides for
   * the Y, U, and V planes, nor other alignment adjustments that
   * might be representable by a YV12_BUFFER_CONFIG, so we just
   * initialize all the fields.
   */
  int bps;
  if (!yv12->subsampling_y) {
    if (!yv12->subsampling_x) {
      img->fmt = AOM_IMG_FMT_I444;
      bps = 24;
    } else {
      img->fmt = AOM_IMG_FMT_I422;
      bps = 16;
    }
  } else {
    img->fmt = AOM_IMG_FMT_I420;
    bps = 12;
  }
  img->cp = yv12->color_primaries;
  img->tc = yv12->transfer_characteristics;
  img->mc = yv12->matrix_coefficients;
  img->monochrome = yv12->monochrome;
  img->csp = yv12->chroma_sample_position;
  img->range = yv12->color_range;
  img->bit_depth = 8;
  img->w = yv12->y_width;
  img->h = yv12->y_height;
  img->d_w = yv12->y_crop_width;
  img->d_h = yv12->y_crop_height;
  img->r_w = yv12->render_width;
  img->r_h = yv12->render_height;
  img->x_chroma_shift = yv12->subsampling_x;
  img->y_chroma_shift = yv12->subsampling_y;
  img->planes[AOM_PLANE_Y] = yv12->y_buffer;
  img->planes[AOM_PLANE_U] = yv12->u_buffer;
  img->planes[AOM_PLANE_V] = yv12->v_buffer;
  img->stride[AOM_PLANE_Y] = yv12->y_stride;
  img->stride[AOM_PLANE_U] = yv12->uv_stride;
  img->stride[AOM_PLANE_V] = yv12->uv_stride;
  if (yv12->flags & YV12_FLAG_HIGHBITDEPTH) {
    bps *= 2;
    // aom_image_t uses byte strides and a pointer to the first byte
    // of the image.
    img->fmt = (aom_img_fmt_t)(img->fmt | AOM_IMG_FMT_HIGHBITDEPTH);
    img->bit_depth = yv12->bit_depth;
    img->planes[AOM_PLANE_Y] = (uint8_t *)CONVERT_TO_SHORTPTR(yv12->y_buffer);
    img->planes[AOM_PLANE_U] = (uint8_t *)CONVERT_TO_SHORTPTR(yv12->u_buffer);
    img->planes[AOM_PLANE_V] = (uint8_t *)CONVERT_TO_SHORTPTR(yv12->v_buffer);
    img->stride[AOM_PLANE_Y] = 2 * yv12->y_stride;
    img->stride[AOM_PLANE_U] = 2 * yv12->uv_stride;
    img->stride[AOM_PLANE_V] = 2 * yv12->uv_stride;
  }
  img->bps = bps;
  img->user_priv = user_priv;
  img->img_data = yv12->buffer_alloc;
  img->img_data_owner = 0;
  img->self_allocd = 0;
  img->sz = yv12->frame_size;
  assert(!yv12->metadata);
  img->metadata = NULL;
}

static inline int image_plane_in_bounds(
    const uint8_t *buf_start, size_t buf_size, const uint8_t *plane_ptr,
    int stride_bytes, size_t width, size_t height, size_t border_x,
    size_t border_y, size_t bps, uintptr_t *out_start, uintptr_t *out_end) {
  if (plane_ptr == NULL || stride_bytes <= 0 || width == 0 || height == 0) {
    return 0;
  }
  const size_t stride = (size_t)stride_bytes;
  if ((uintptr_t)plane_ptr % bps != 0 || stride % bps != 0) return 0;
  if (width > SIZE_MAX / 2 || border_x > SIZE_MAX / 4) return 0;
  if (width + 2 * border_x > stride / bps) return 0;
  if (border_y > (SIZE_MAX - height) / 2) return 0;
  const size_t total_rows = height + 2 * border_y;
  if (total_rows > SIZE_MAX / stride) return 0;

  // Extending borders accesses [plane_ptr - before, plane_ptr + after).
  const size_t before = border_y * stride + border_x * bps;
  const size_t after =
      (height + border_y - 1) * stride + (width + border_x) * bps;

  const uintptr_t base = (uintptr_t)buf_start;
  const uintptr_t limit = base + buf_size;
  if (limit < base) return 0;
  const uintptr_t ptr = (uintptr_t)plane_ptr;
  if (ptr < base || ptr > limit) return 0;
  if ((size_t)(ptr - base) < before) return 0;
  if ((size_t)(limit - ptr) < after) return 0;

  *out_start = ptr - before;
  *out_end = ptr + after;
  return 1;
}

// Verifies that |img|'s backing allocation [img->img_data, img->img_data +
// img->sz) contains non-overlapping space for |border| pixels around every
// active plane.
static inline int image_has_border_space(const aom_image_t *img,
                                         const YV12_BUFFER_CONFIG *yv12,
                                         int border) {
  if (border <= 0 || img->img_data == NULL || img->sz == 0) return 0;
  if (!(img->fmt & AOM_IMG_FMT_PLANAR) || img->fmt == AOM_IMG_FMT_NV12) {
    return 0;
  }
  if (img->x_chroma_shift > 1 || img->y_chroma_shift > 1) return 0;
  const size_t bps = (img->fmt & AOM_IMG_FMT_HIGHBITDEPTH) ? 2 : 1;

  uintptr_t starts[3];
  uintptr_t ends[3];
  if (!image_plane_in_bounds(img->img_data, img->sz, img->planes[AOM_PLANE_Y],
                             img->stride[AOM_PLANE_Y], img->w, img->h,
                             (size_t)border, (size_t)border, bps, &starts[0],
                             &ends[0])) {
    return 0;
  }

  if (img->monochrome && img->planes[AOM_PLANE_U] == NULL &&
      img->planes[AOM_PLANE_V] == NULL) {
    return 1;
  }

  if (img->stride[AOM_PLANE_U] != img->stride[AOM_PLANE_V]) return 0;

  const size_t uv_border_x = (size_t)border >> img->x_chroma_shift;
  const size_t uv_border_y = (size_t)border >> img->y_chroma_shift;
  if (yv12->uv_width <= 0 || yv12->uv_height <= 0) return 0;
  if (!image_plane_in_bounds(img->img_data, img->sz, img->planes[AOM_PLANE_U],
                             img->stride[AOM_PLANE_U], (size_t)yv12->uv_width,
                             (size_t)yv12->uv_height, uv_border_x, uv_border_y,
                             bps, &starts[1], &ends[1])) {
    return 0;
  }
  if (!image_plane_in_bounds(img->img_data, img->sz, img->planes[AOM_PLANE_V],
                             img->stride[AOM_PLANE_V], (size_t)yv12->uv_width,
                             (size_t)yv12->uv_height, uv_border_x, uv_border_y,
                             bps, &starts[2], &ends[2])) {
    return 0;
  }

  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      if (starts[i] < ends[j] && starts[j] < ends[i]) return 0;
    }
  }
  return 1;
}

static inline aom_codec_err_t image2yuvconfig(const aom_image_t *img,
                                              YV12_BUFFER_CONFIG *yv12) {
  if (img->x_chroma_shift > 1 || img->y_chroma_shift > 1) {
    memset(yv12, 0, sizeof(*yv12));
    return AOM_CODEC_INVALID_PARAM;
  }

  yv12->y_buffer = img->planes[AOM_PLANE_Y];
  yv12->u_buffer = img->planes[AOM_PLANE_U];
  yv12->v_buffer = img->planes[AOM_PLANE_V];

  yv12->y_crop_width = img->d_w;
  yv12->y_crop_height = img->d_h;
  yv12->render_width = img->r_w;
  yv12->render_height = img->r_h;
  yv12->y_width = img->w;
  yv12->y_height = img->h;

  yv12->uv_width = (yv12->y_width + img->x_chroma_shift) >> img->x_chroma_shift;
  yv12->uv_height =
      (yv12->y_height + img->y_chroma_shift) >> img->y_chroma_shift;
  yv12->uv_crop_width =
      (yv12->y_crop_width + img->x_chroma_shift) >> img->x_chroma_shift;
  yv12->uv_crop_height =
      (yv12->y_crop_height + img->y_chroma_shift) >> img->y_chroma_shift;

  yv12->y_stride = img->stride[AOM_PLANE_Y];
  yv12->uv_stride = img->stride[AOM_PLANE_U];
  if (img->fmt == AOM_IMG_FMT_NV12) {
    yv12->v_buffer = NULL;
  } else if (img->stride[AOM_PLANE_U] != img->stride[AOM_PLANE_V]) {
    yv12->u_buffer = NULL;
    yv12->v_buffer = NULL;
    yv12->uv_stride = 0;
  }
  yv12->color_primaries = img->cp;
  yv12->transfer_characteristics = img->tc;
  yv12->matrix_coefficients = img->mc;
  yv12->monochrome = img->monochrome;
  yv12->chroma_sample_position = img->csp;
  yv12->color_range = img->range;

  if (img->fmt & AOM_IMG_FMT_HIGHBITDEPTH) {
    // In aom_image_t
    //     planes point to uint8 address of start of data
    //     stride counts uint8s to reach next row
    // In YV12_BUFFER_CONFIG
    //     y_buffer, u_buffer, v_buffer point to uint16 address of data
    //     stride and border counts in uint16s
    // This means that all the address calculations in the main body of code
    // should work correctly.
    // However, before we do any pixel operations we need to cast the address
    // to a uint16 ponter and double its value.
    if ((((uintptr_t)yv12->y_buffer) & 1) || (yv12->y_stride & 1)) {
      yv12->y_buffer = NULL;
      yv12->y_stride = 0;
    } else {
      yv12->y_buffer = CONVERT_TO_BYTEPTR(yv12->y_buffer);
      yv12->y_stride >>= 1;
    }
    if ((((uintptr_t)yv12->u_buffer) & 1) ||
        (((uintptr_t)yv12->v_buffer) & 1) || (yv12->uv_stride & 1)) {
      yv12->u_buffer = NULL;
      yv12->v_buffer = NULL;
      yv12->uv_stride = 0;
    } else {
      yv12->u_buffer = CONVERT_TO_BYTEPTR(yv12->u_buffer);
      yv12->v_buffer = CONVERT_TO_BYTEPTR(yv12->v_buffer);
      yv12->uv_stride >>= 1;
    }
    yv12->flags = YV12_FLAG_HIGHBITDEPTH;
  } else {
    yv12->flags = 0;
  }

  // Note(yunqing): if img is allocated the same as the frame buffer, y_stride
  // is 32-byte aligned. Also verify that the backing buffer actually has space
  // for this border around every plane so stride padding alone is not mistaken
  // for an allocated border.
  const int64_t aligned_w = ((int64_t)img->w + 31) & ~(int64_t)31;
  const int64_t border64 = ((int64_t)yv12->y_stride - aligned_w) / 2;
  const int border = (border64 > 0 && border64 <= INT_MAX) ? (int)border64 : 0;
  yv12->border = image_has_border_space(img, yv12, border) ? border : 0;
  yv12->subsampling_x = img->x_chroma_shift;
  yv12->subsampling_y = img->y_chroma_shift;
  yv12->metadata = img->metadata;
  return AOM_CODEC_OK;
}

#endif  // AOM_AV1_AV1_IFACE_COMMON_H_
