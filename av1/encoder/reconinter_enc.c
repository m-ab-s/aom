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
#include <stdbool.h>
#include <stdio.h>
#include <limits.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/aom_scale_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom/aom_integer.h"
#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/blend.h"

#include "av1/common/av1_common_int.h"
#include "av1/common/blockd.h"
#include "av1/common/mvref_common.h"
#include "av1/common/obmc.h"
#include "av1/common/reconinter.h"
#include "av1/common/reconintra.h"
#include "av1/encoder/reconinter_enc.h"

// Single-reference av1_*_convolve_{x,2d}_sr* implementations only read round_0
// and round_1.
static const ConvolveParams kSingleConvParams = {
  .round_0 = ROUND0_BITS,
  .round_1 = 2 * FILTER_BITS - ROUND0_BITS,
};
#if CONFIG_AV1_HIGHBITDEPTH
static const ConvolveParams kSingle12BitConvParams = {
  .round_0 = ROUND0_BITS + 2,
  .round_1 = 2 * FILTER_BITS - ROUND0_BITS - 2,
};
#endif  // CONFIG_AV1_HIGHBITDEPTH

static const int kLeftTopMarginQ4[2] = {
  -(AOM_LEFT_TOP_MARGIN_PX(0) << SUBPEL_BITS),
  -(AOM_LEFT_TOP_MARGIN_PX(1) << SUBPEL_BITS),
};

static inline bool is_identity_scale(const struct scale_factors *sf) {
  assert(sf != NULL);
  return ((sf->x_scale_fp ^ REF_NO_SCALE) | (sf->y_scale_fp ^ REF_NO_SCALE) |
          (sf->x_step_q4 ^ SCALE_SUBPEL_SHIFTS) |
          (sf->y_step_q4 ^ SCALE_SUBPEL_SHIFTS)) == 0;
}

static AOM_FORCE_INLINE void enc_calc_unscaled_subpel_pos(
    const struct buf_2d *pre_buf, int pre_x, int pre_y, int ss_x, int ss_y,
    const MV *mv, const uint8_t **src_out, int *subpel_x_out,
    int *subpel_y_out) {
  assert(ss_x == 0 || ss_x == 1);
  assert(ss_y == 0 || ss_y == 1);
  const int mv_y = ss_y ? mv->row : (mv->row + mv->row);
  const int mv_x = ss_x ? mv->col : (mv->col + mv->col);
  const int orig_pos_y = (pre_y << SUBPEL_BITS) + mv_y;
  const int orig_pos_x = (pre_x << SUBPEL_BITS) + mv_x;
  const int top = kLeftTopMarginQ4[ss_y & 1];
  const int left = kLeftTopMarginQ4[ss_x & 1];
  const int bottom = (pre_buf->height + AOM_INTERP_EXTEND) << SUBPEL_BITS;
  const int right = (pre_buf->width + AOM_INTERP_EXTEND) << SUBPEL_BITS;
  const int pos_y = clamp(orig_pos_y, top, bottom);
  const int pos_x = clamp(orig_pos_x, left, right);
  *src_out = pre_buf->buf0 + (pos_y >> SUBPEL_BITS) * pre_buf->stride +
             (pos_x >> SUBPEL_BITS);
  *subpel_x_out = pos_x & SUBPEL_MASK;
  *subpel_y_out = pos_y & SUBPEL_MASK;
}

static inline void enc_calc_subpel_params(
    const MV *const src_mv, InterPredParams *const inter_pred_params,
    uint8_t **pre, SubpelParams *subpel_params, int *src_stride) {
  struct buf_2d *pre_buf = &inter_pred_params->ref_frame_buf;
  init_subpel_params(src_mv, inter_pred_params, subpel_params, pre_buf->width,
                     pre_buf->height);
  *pre = pre_buf->buf0 +
         (subpel_params->pos_y >> SCALE_SUBPEL_BITS) * pre_buf->stride +
         (subpel_params->pos_x >> SCALE_SUBPEL_BITS);
  *src_stride = pre_buf->stride;
}

#define IS_DEC 0
#include "av1/common/reconinter_template.inc"
#undef IS_DEC

// Kept out of line so the cold warp/scaled/compound path does not bloat
// av1_enc_build_one_inter_predictor().
static AOM_NOINLINE void enc_build_one_inter_predictor_slow(
    uint8_t *dst, int dst_stride, const MV *src_mv,
    InterPredParams *inter_pred_params) {
  build_one_inter_predictor(dst, dst_stride, src_mv, inter_pred_params);
}

// Keep out of line so same-TU callers (e.g. build_obmc_prediction) avoid code
// bloat without needing a separate trampoline wrapper.
AOM_NOINLINE void av1_enc_build_one_inter_predictor(
    uint8_t *dst, int dst_stride, const MV *src_mv,
    InterPredParams *inter_pred_params) {
  const struct scale_factors *const sf = inter_pred_params->scale_factors;
  if ((((int)inter_pred_params->mode ^ TRANSLATION_PRED) |
       ((int)inter_pred_params->comp_mode ^ UNIFORM_SINGLE) |
       inter_pred_params->conv_params.is_compound |
       inter_pred_params->is_intrabc) == 0 &&
      is_identity_scale(sf)) {
    const InterpFilterParams *const filter_x =
        inter_pred_params->interp_filter_params[0];
    const InterpFilterParams *const filter_y =
        inter_pred_params->interp_filter_params[1];
    if (LIKELY(filter_x->taps != 2 && filter_y->taps != 2)) {
      const int ss_x = inter_pred_params->subsampling_x;
      const int ss_y = inter_pred_params->subsampling_y;
      assert(inter_pred_params->top == -AOM_LEFT_TOP_MARGIN_SCALED(ss_y));
      assert(inter_pred_params->left == -AOM_LEFT_TOP_MARGIN_SCALED(ss_x));
      const struct buf_2d *const pre_buf = &inter_pred_params->ref_frame_buf;
      const uint8_t *src;
      int subpel_x, subpel_y;
      enc_calc_unscaled_subpel_pos(pre_buf, inter_pred_params->pix_col,
                                   inter_pred_params->pix_row, ss_x, ss_y,
                                   src_mv, &src, &subpel_x, &subpel_y);
      const int src_stride = pre_buf->stride;
      const int bw = inter_pred_params->block_width;
      const int bh = inter_pred_params->block_height;
      ConvolveParams *const conv_params = &inter_pred_params->conv_params;
      assert(conv_params->do_average == 0 || conv_params->do_average == 1);
#if CONFIG_AV1_HIGHBITDEPTH
      if (inter_pred_params->use_hbd_buf) {
        const uint16_t *const src16 = CONVERT_TO_SHORTPTR(src);
        uint16_t *const dst16 = CONVERT_TO_SHORTPTR(dst);
        const int bd = inter_pred_params->bit_depth;
        if ((subpel_x | subpel_y) == 0) {
          aom_highbd_convolve_copy(src16, src_stride, dst16, dst_stride, bw,
                                   bh);
        } else if (!subpel_y) {
          av1_highbd_convolve_x_sr(src16, src_stride, dst16, dst_stride, bw, bh,
                                   filter_x, subpel_x, conv_params, bd);
        } else if (!subpel_x) {
          av1_highbd_convolve_y_sr(src16, src_stride, dst16, dst_stride, bw, bh,
                                   filter_y, subpel_y, bd);
        } else {
          av1_highbd_convolve_2d_sr(src16, src_stride, dst16, dst_stride, bw,
                                    bh, filter_x, filter_y, subpel_x, subpel_y,
                                    conv_params, bd);
        }
        return;
      }
#endif  // CONFIG_AV1_HIGHBITDEPTH
      if ((subpel_x | subpel_y) == 0) {
        aom_convolve_copy(src, src_stride, dst, dst_stride, bw, bh);
      } else if (!subpel_y) {
        av1_convolve_x_sr(src, src_stride, dst, dst_stride, bw, bh, filter_x,
                          subpel_x, conv_params);
      } else if (!subpel_x) {
        av1_convolve_y_sr(src, src_stride, dst, dst_stride, bw, bh, filter_y,
                          subpel_y);
      } else {
        av1_convolve_2d_sr(src, src_stride, dst, dst_stride, bw, bh, filter_x,
                           filter_y, subpel_x, subpel_y, conv_params);
      }
      return;
    }
  }
  enc_build_one_inter_predictor_slow(dst, dst_stride, src_mv,
                                     inter_pred_params);
}

static AOM_FORCE_INLINE void enc_build_unscaled_single_pred(
    const MACROBLOCKD *xd, int bw, int bh, int pre_x, int pre_y, int ss_x,
    int ss_y, const struct buf_2d *pre_buf, uint8_t *dst, int dst_stride,
    const MV *mv, const InterpFilterParams *filter_x,
    const InterpFilterParams *filter_y, bool is_hbd) {
  assert(filter_x->taps != 2 && filter_y->taps != 2);
  const uint8_t *src;
  int subpel_x, subpel_y;
  enc_calc_unscaled_subpel_pos(pre_buf, pre_x, pre_y, ss_x, ss_y, mv, &src,
                               &subpel_x, &subpel_y);
  const int src_stride = pre_buf->stride;

  if ((subpel_x | subpel_y) == 0) {
#if CONFIG_AV1_HIGHBITDEPTH
    if (is_hbd) {
      aom_highbd_convolve_copy(CONVERT_TO_SHORTPTR(src), src_stride,
                               CONVERT_TO_SHORTPTR(dst), dst_stride, bw, bh);
      return;
    }
#else
    (void)xd;
    (void)is_hbd;
#endif  // CONFIG_AV1_HIGHBITDEPTH
    aom_convolve_copy(src, src_stride, dst, dst_stride, bw, bh);
    return;
  }

  if (!subpel_x) {
#if CONFIG_AV1_HIGHBITDEPTH
    if (is_hbd) {
      av1_highbd_convolve_y_sr(CONVERT_TO_SHORTPTR(src), src_stride,
                               CONVERT_TO_SHORTPTR(dst), dst_stride, bw, bh,
                               filter_y, subpel_y, xd->bd);
      return;
    }
#endif  // CONFIG_AV1_HIGHBITDEPTH
    av1_convolve_y_sr(src, src_stride, dst, dst_stride, bw, bh, filter_y,
                      subpel_y);
    return;
  }

#if CONFIG_AV1_HIGHBITDEPTH
  if (is_hbd) {
    const int bd = xd->bd;
    assert(bd == 8 || bd == 10 || bd == 12);
    ConvolveParams conv_params =
        (bd <= 10) ? kSingleConvParams : kSingle12BitConvParams;
    if (!subpel_y) {
      av1_highbd_convolve_x_sr(CONVERT_TO_SHORTPTR(src), src_stride,
                               CONVERT_TO_SHORTPTR(dst), dst_stride, bw, bh,
                               filter_x, subpel_x, &conv_params, bd);
    } else {
      av1_highbd_convolve_2d_sr(CONVERT_TO_SHORTPTR(src), src_stride,
                                CONVERT_TO_SHORTPTR(dst), dst_stride, bw, bh,
                                filter_x, filter_y, subpel_x, subpel_y,
                                &conv_params, bd);
    }
    return;
  }
#endif  // CONFIG_AV1_HIGHBITDEPTH
  assert(xd->bd == 8);
  ConvolveParams conv_params = kSingleConvParams;
  if (!subpel_y) {
    av1_convolve_x_sr(src, src_stride, dst, dst_stride, bw, bh, filter_x,
                      subpel_x, &conv_params);
  } else {
    av1_convolve_2d_sr(src, src_stride, dst, dst_stride, bw, bh, filter_x,
                       filter_y, subpel_x, subpel_y, &conv_params);
  }
}

static AOM_FORCE_INLINE void enc_build_unscaled_compound_pred(
    const MACROBLOCKD *xd, int bw, int bh, int pre_x, int pre_y, int ss_x,
    int ss_y, const struct buf_2d *pre_buf, uint8_t *dst, int dst_stride,
    const MV *mv, const InterpFilterParams *filter_x,
    const InterpFilterParams *filter_y, ConvolveParams *comp_conv_params,
    bool is_hbd) {
  assert(filter_x->taps != 2 && filter_y->taps != 2);
  const uint8_t *src;
  int subpel_x, subpel_y;
  enc_calc_unscaled_subpel_pos(pre_buf, pre_x, pre_y, ss_x, ss_y, mv, &src,
                               &subpel_x, &subpel_y);
  const int src_stride = pre_buf->stride;

#if CONFIG_AV1_HIGHBITDEPTH
  if (is_hbd) {
    const uint16_t *const src16 = CONVERT_TO_SHORTPTR(src);
    uint16_t *const dst16 = CONVERT_TO_SHORTPTR(dst);
    const int bd = xd->bd;
    if ((subpel_x | subpel_y) == 0) {
      av1_highbd_dist_wtd_convolve_2d_copy(src16, src_stride, dst16, dst_stride,
                                           bw, bh, comp_conv_params, bd);
    } else if (!subpel_y) {
      av1_highbd_dist_wtd_convolve_x(src16, src_stride, dst16, dst_stride, bw,
                                     bh, filter_x, subpel_x, comp_conv_params,
                                     bd);
    } else if (!subpel_x) {
      av1_highbd_dist_wtd_convolve_y(src16, src_stride, dst16, dst_stride, bw,
                                     bh, filter_y, subpel_y, comp_conv_params,
                                     bd);
    } else {
      av1_highbd_dist_wtd_convolve_2d(src16, src_stride, dst16, dst_stride, bw,
                                      bh, filter_x, filter_y, subpel_x,
                                      subpel_y, comp_conv_params, bd);
    }
    return;
  }
#else   // !CONFIG_AV1_HIGHBITDEPTH
  (void)xd;
  (void)is_hbd;
#endif  // CONFIG_AV1_HIGHBITDEPTH
  if ((subpel_x | subpel_y) == 0) {
    av1_dist_wtd_convolve_2d_copy(src, src_stride, dst, dst_stride, bw, bh,
                                  comp_conv_params);
  } else if (!subpel_y) {
    av1_dist_wtd_convolve_x(src, src_stride, dst, dst_stride, bw, bh, filter_x,
                            subpel_x, comp_conv_params);
  } else if (!subpel_x) {
    av1_dist_wtd_convolve_y(src, src_stride, dst, dst_stride, bw, bh, filter_y,
                            subpel_y, comp_conv_params);
  } else {
    av1_dist_wtd_convolve_2d(src, src_stride, dst, dst_stride, bw, bh, filter_x,
                             filter_y, subpel_x, subpel_y, comp_conv_params);
  }
}

// Cold fallback for warped, intrabc, scaled, or masked-compound ref 1.
// Mirrors the per-ref body of build_inter_predictors_8x8_and_bigger() in
// av1/common/reconinter_template.inc; kept out of line so
// av1_enc_build_inter_predictor avoids the 224B InterPredParams stack frame
// and register spills on the unscaled translation path.
static AOM_NOINLINE void enc_build_inter_predictor_fallback(
    const AV1_COMMON *cm, MACROBLOCKD *xd, int plane, int ref, int pre_x,
    int pre_y) {
  const MB_MODE_INFO *const mi = xd->mi[0];
  const bool is_compound = has_second_ref(mi) != 0;
  const bool is_intrabc = is_intrabc_block(mi) != 0;
  struct macroblockd_plane *const pd = &xd->plane[plane];
  struct buf_2d *const dst_buf = &pd->dst;
  const int bw = pd->width;
  const int bh = pd->height;
  const int ss_x = pd->subsampling_x;
  const int ss_y = pd->subsampling_y;
  const bool is_hbd = is_cur_buf_hbd(xd) != 0;
  const struct scale_factors *const sf =
      is_intrabc ? &cm->sf_identity : xd->block_ref_scale_factors[ref];
  struct buf_2d *const pre_buf = is_intrabc ? dst_buf : &pd->pre[ref];
  const MV mv = mi->mv[ref].as_mv;
  const WarpTypesAllowed warp_types = {
    is_global_mv_block(mi, xd->global_motion[mi->ref_frame[ref]].wmtype),
    mi->motion_mode == WARPED_CAUSAL
  };

  InterPredParams inter_pred_params;
  av1_init_inter_params(&inter_pred_params, bw, bh, pre_y, pre_x, ss_x, ss_y,
                        xd->bd, is_hbd, mi->use_intrabc, sf, pre_buf,
                        mi->interp_filters);
  if (is_compound) av1_init_comp_mode(&inter_pred_params);
  inter_pred_params.conv_params = get_conv_params_no_round(
      ref, plane, xd->tmp_conv_dst, MAX_SB_SIZE, is_compound, xd->bd);

  av1_dist_wtd_comp_weight_assign(
      cm, mi, &inter_pred_params.conv_params.fwd_offset,
      &inter_pred_params.conv_params.bck_offset,
      &inter_pred_params.conv_params.use_dist_wtd_comp_avg, is_compound);

  av1_init_warp_params(&inter_pred_params, &warp_types, ref, xd, mi);

  if (is_compound && is_masked_compound_type(mi->interinter_comp.type)) {
    inter_pred_params.sb_type = mi->bsize;
    inter_pred_params.mask_comp = mi->interinter_comp;
    if (ref == 1) {
      inter_pred_params.conv_params.do_average = 0;
      inter_pred_params.comp_mode = MASK_COMP;
    }
    // Assign physical buffer.
    inter_pred_params.mask_comp.seg_mask = xd->seg_mask;
  }

  build_one_inter_predictor(dst_buf->buf, dst_buf->stride, &mv,
                            &inter_pred_params);
}

// Cold sub8x8 chroma inter predictor path (~2 KB), kept out of line to keep
// enc_build_single_inter_predictors() compact and spill-free.
static AOM_NOINLINE bool enc_try_build_inter_predictors_sub8x8(
    const AV1_COMMON *cm, MACROBLOCKD *xd, int plane, const MB_MODE_INFO *mi,
    int mi_x, int mi_y) {
  if (!is_sub8x8_inter(xd, plane, mi->bsize, /*is_intrabc=*/false,
                       /*build_for_obmc=*/false)) {
    return false;
  }
  assert(xd->plane[plane].width < 8 || xd->plane[plane].height < 8);
  build_inter_predictors_sub8x8(cm, xd, plane, mi, mi_x, mi_y);
  return true;
}

void av1_enc_build_inter_predictor_y(MACROBLOCKD *xd, int mi_row, int mi_col) {
  const int mi_x = mi_col * MI_SIZE;
  const int mi_y = mi_row * MI_SIZE;
  struct macroblockd_plane *const pd = &xd->plane[AOM_PLANE_Y];
  InterPredParams inter_pred_params;

  struct buf_2d *const dst_buf = &pd->dst;
  uint8_t *const dst = dst_buf->buf;
  const MV mv = xd->mi[0]->mv[0].as_mv;
  const struct scale_factors *const sf = xd->block_ref_scale_factors[0];

  av1_init_inter_params(&inter_pred_params, pd->width, pd->height, mi_y, mi_x,
                        pd->subsampling_x, pd->subsampling_y, xd->bd,
                        is_cur_buf_hbd(xd), false, sf, pd->pre,
                        xd->mi[0]->interp_filters);

  inter_pred_params.conv_params = get_conv_params_no_round(
      0, AOM_PLANE_Y, xd->tmp_conv_dst, MAX_SB_SIZE, false, xd->bd);

  inter_pred_params.conv_params.use_dist_wtd_comp_avg = 0;
  av1_enc_build_one_inter_predictor(dst, dst_buf->stride, &mv,
                                    &inter_pred_params);
}

void av1_enc_build_inter_predictor_y_nonrd(MACROBLOCKD *xd,
                                           InterPredParams *inter_pred_params,
                                           const SubpelParams *subpel_params) {
  struct macroblockd_plane *const pd = &xd->plane[AOM_PLANE_Y];

  const MB_MODE_INFO *mbmi = xd->mi[0];
  struct buf_2d *const dst_buf = &pd->dst;
  const struct buf_2d *pre_buf = &pd->pre[0];
  const uint8_t *src =
      pre_buf->buf0 +
      (subpel_params->pos_y >> SCALE_SUBPEL_BITS) * pre_buf->stride +
      (subpel_params->pos_x >> SCALE_SUBPEL_BITS);
  uint8_t *const dst = dst_buf->buf;
  int src_stride = pre_buf->stride;
  int dst_stride = dst_buf->stride;
  inter_pred_params->ref_frame_buf = *pre_buf;

  // Initialize interp filter for single reference mode.
  init_interp_filter_params(inter_pred_params->interp_filter_params,
                            &mbmi->interp_filters.as_filters, pd->width,
                            pd->height, /*is_intrabc=*/0);

  av1_make_inter_predictor(src, src_stride, dst, dst_stride, inter_pred_params,
                           subpel_params);
}

// Kept out of line so single-ref and compound predictor paths keep separate
// compact stack frames in av1_enc_build_inter_predictor().
static AOM_NOINLINE void enc_build_compound_inter_predictors(
    const AV1_COMMON *cm, MACROBLOCKD *xd, int mi_row, int mi_col,
    int plane_from, int plane_to) {
  if (plane_from > plane_to) return;
  assert(plane_from >= 0 && plane_to < MAX_MB_PLANE);
  // Keep runtime guard under -DNDEBUG to avoid -Warray-bounds on xd->plane[].
  if (UNLIKELY(plane_from < 0 || plane_to >= MAX_MB_PLANE)) return;
  const MB_MODE_INFO *const mi = xd->mi[0];
  assert(has_second_ref(mi));
  assert(!is_intrabc_block(mi));
  assert(!is_interintra_pred(mi));
  assert(is_comp_ref_allowed(mi->bsize));

  ConvolveParams comp_conv_params = get_conv_params_no_round(
      0, plane_from, xd->tmp_conv_dst, MAX_SB_SIZE, 1, xd->bd);
  if (mi->compound_idx) {
    comp_conv_params.fwd_offset = 8;
    comp_conv_params.bck_offset = 8;
    comp_conv_params.use_dist_wtd_comp_avg = 0;
  } else {
    av1_dist_wtd_comp_weight_assign(cm, mi, &comp_conv_params.fwd_offset,
                                    &comp_conv_params.bck_offset,
                                    &comp_conv_params.use_dist_wtd_comp_avg, 1);
  }

  const int mi_x = mi_col * MI_SIZE;
  const int mi_y = mi_row * MI_SIZE;
  const bool is_hbd = is_cur_buf_hbd(xd) != 0;
  const bool is_masked = is_masked_compound_type(mi->interinter_comp.type) != 0;
  bool fast_ref[2];
  bool can_warp_ref[2] = { false, false };
  fast_ref[0] = is_identity_scale(xd->block_ref_scale_factors[0]);
  fast_ref[1] = !is_masked && is_identity_scale(xd->block_ref_scale_factors[1]);

  const bool local_warp_allowed = (mi->motion_mode == WARPED_CAUSAL);
  // Match is_global_mv_block(): check both GLOBALMV and GLOBAL_GLOBALMV in
  // case a caller leaves mi->mode stale across single/compound switches.
  if ((local_warp_allowed || mi->mode == GLOBALMV ||
       mi->mode == GLOBAL_GLOBALMV) &&
      !xd->cur_frame_force_integer_mv) {
    const bool local_warp = local_warp_allowed && !mi->wm_params.invalid;
    for (int ref = 0; ref < 2; ++ref) {
      const WarpedMotionParams *const wm =
          &xd->global_motion[mi->ref_frame[ref]];
      const bool global_warp =
          is_global_mv_block(mi, wm->wmtype) && !wm->invalid;
      can_warp_ref[ref] = local_warp || global_warp;
    }
  }
  const int_interpfilters interp_filters = mi->interp_filters;
  const InterpFilter x_filter =
      (InterpFilter)interp_filters.as_filters.x_filter;
  const InterpFilter y_filter =
      (InterpFilter)interp_filters.as_filters.y_filter;

  for (int plane = plane_from; plane <= plane_to; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    struct macroblockd_plane *const pd = &xd->plane[plane];
    const int bw = pd->width;
    const int bh = pd->height;
    const int ss_x = pd->subsampling_x;
    const int ss_y = pd->subsampling_y;
    const int pre_x = ss_x ? (mi_x >> 1) : mi_x;
    const int pre_y = ss_y ? (mi_y >> 1) : mi_y;
    const bool allow_plane_warp = (bw >= 8 && bh >= 8);
    assert(x_filter <= MULTITAP_SHARP2 && y_filter <= MULTITAP_SHARP2);
    const InterpFilterParams *const filter_x =
        av1_get_interp_filter_params_with_block_size(x_filter, bw);
    const InterpFilterParams *const filter_y =
        av1_get_interp_filter_params_with_block_size(y_filter, bh);
    comp_conv_params.plane = plane;

    for (int ref = 0; ref < 2; ++ref) {
      if (fast_ref[ref] && !(can_warp_ref[ref] && allow_plane_warp)) {
        const MV mv = mi->mv[ref].as_mv;
        comp_conv_params.do_average = ref;
        enc_build_unscaled_compound_pred(
            xd, bw, bh, pre_x, pre_y, ss_x, ss_y, &pd->pre[ref], pd->dst.buf,
            pd->dst.stride, &mv, filter_x, filter_y, &comp_conv_params, is_hbd);
      } else {
        enc_build_inter_predictor_fallback(cm, xd, plane, ref, pre_x, pre_y);
      }
    }
  }
}

// Kept out of line so av1_enc_build_inter_predictor() tail-dispatches with a
// compact stack frame for the common single-ref unscaled path.
static AOM_NOINLINE void enc_build_single_inter_predictors(
    const AV1_COMMON *cm, MACROBLOCKD *xd, int mi_row, int mi_col,
    int plane_from, int plane_to) {
  if (plane_from > plane_to) return;
  assert(plane_from >= 0 && plane_to < MAX_MB_PLANE);
  // Keep runtime guard under -DNDEBUG to avoid -Warray-bounds on xd->plane[].
  if (UNLIKELY(plane_from < 0 || plane_to >= MAX_MB_PLANE)) return;
  const int mi_x = mi_col * MI_SIZE;
  const int mi_y = mi_row * MI_SIZE;
  const MB_MODE_INFO *const mi = xd->mi[0];
  assert(mi->bsize < BLOCK_SIZES_ALL);
  static_assert(BLOCK_SIZES_ALL <= 32,
                "bsize_bit bitmask assumes BLOCK_SIZES_ALL <= 32");
  // Checking ref_frame[0] > INTRA_FRAME avoids loading use_intrabc from a
  // distant MB_MODE_INFO cache line on normal inter blocks.
  const bool is_inter_ref0 = mi->ref_frame[0] > INTRA_FRAME;
  const bool is_intrabc = !is_inter_ref0 && is_intrabc_block(mi);
  assert(is_intrabc == (is_intrabc_block(mi) != 0));
  const uint32_t bsize_bit = 1U << mi->bsize;
  const uint32_t kWidth4Mask =
      (1U << BLOCK_4X4) | (1U << BLOCK_4X8) | (1U << BLOCK_4X16);
  const uint32_t kHeight4Mask =
      (1U << BLOCK_4X4) | (1U << BLOCK_8X4) | (1U << BLOCK_16X4);
  const bool is_hbd = is_cur_buf_hbd(xd) != 0;
  const bool fast_scale =
      !is_intrabc && is_identity_scale(xd->block_ref_scale_factors[0]);
  const bool local_warp_allowed = (mi->motion_mode == WARPED_CAUSAL);
  bool can_warp_base = false;
  // Match is_global_mv_block(): callers such as
  // av1_simple_motion_search_sse_var() leave mi->mode unchanged when setting
  // single-ref, so GLOBAL_GLOBALMV can reach this single-ref path.
  if ((local_warp_allowed || mi->mode == GLOBALMV ||
       mi->mode == GLOBAL_GLOBALMV) &&
      !xd->cur_frame_force_integer_mv) {
    if (fast_scale) {
      const WarpedMotionParams *const wm = &xd->global_motion[mi->ref_frame[0]];
      const bool global_warp =
          is_global_mv_block(mi, wm->wmtype) && !wm->invalid;
      can_warp_base =
          (local_warp_allowed && !mi->wm_params.invalid) || global_warp;
    }
  }
  const MV mv = mi->mv[0].as_mv;
  const int_interpfilters interp_filters = mi->interp_filters;
  const InterpFilter x_filter =
      (InterpFilter)interp_filters.as_filters.x_filter;
  const InterpFilter y_filter =
      (InterpFilter)interp_filters.as_filters.y_filter;

  for (int plane = plane_from; plane <= plane_to; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    struct macroblockd_plane *const pd = &xd->plane[plane];
    const int ss_x = pd->subsampling_x;
    const int ss_y = pd->subsampling_y;
    if (UNLIKELY(plane > AOM_PLANE_Y && !is_intrabc &&
                 (((bsize_bit & kWidth4Mask) != 0 && ss_x) ||
                  ((bsize_bit & kHeight4Mask) != 0 && ss_y))) &&
        enc_try_build_inter_predictors_sub8x8(cm, xd, plane, mi, mi_x, mi_y)) {
      continue;
    }

    const int bw = pd->width;
    const int bh = pd->height;
    int pre_x = mi_x;
    int pre_y = mi_y;
    if (ss_x) {
      pre_x = (mi_x - ((bsize_bit & kWidth4Mask) != 0 ? MI_SIZE : 0)) >> 1;
    }
    if (ss_y) {
      pre_y = (mi_y - ((bsize_bit & kHeight4Mask) != 0 ? MI_SIZE : 0)) >> 1;
    }

    if (fast_scale && !(can_warp_base && bw >= 8 && bh >= 8)) {
      assert(x_filter <= MULTITAP_SHARP2 && y_filter <= MULTITAP_SHARP2);
      const InterpFilterParams *const filter_x =
          av1_get_interp_filter_params_with_block_size(x_filter, bw);
      const InterpFilterParams *const filter_y =
          av1_get_interp_filter_params_with_block_size(y_filter, bh);
      enc_build_unscaled_single_pred(xd, bw, bh, pre_x, pre_y, ss_x, ss_y,
                                     &pd->pre[0], pd->dst.buf, pd->dst.stride,
                                     &mv, filter_x, filter_y, is_hbd);
    } else {
      enc_build_inter_predictor_fallback(cm, xd, plane, /*ref=*/0, pre_x,
                                         pre_y);
    }
  }
}

// Kept out of line so BUFFER_SET default_ctx stays off the hot inter path.
static AOM_NOINLINE void enc_build_interintra_inter_predictors(
    const AV1_COMMON *cm, MACROBLOCKD *xd, int mi_row, int mi_col,
    const BUFFER_SET *ctx, BLOCK_SIZE bsize, int plane_from, int plane_to) {
  if (plane_from > plane_to) return;
  assert(plane_from >= 0 && plane_to < MAX_MB_PLANE);
  // Keep runtime guard under -DNDEBUG to avoid -Warray-bounds on xd->plane[].
  if (UNLIKELY(plane_from < 0 || plane_to >= MAX_MB_PLANE)) return;
  const bool is_interintra = is_interintra_pred(xd->mi[0]) != 0;
  BUFFER_SET default_ctx;
  if (is_interintra && !ctx) {
    for (int i = 0; i < MAX_MB_PLANE; ++i) {
      default_ctx.plane[i] = xd->plane[i].dst.buf;
      default_ctx.stride[i] = xd->plane[i].dst.stride;
    }
    ctx = &default_ctx;
  }
  for (int plane = plane_from; plane <= plane_to; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    enc_build_single_inter_predictors(cm, xd, mi_row, mi_col, plane, plane);
    if (is_interintra) {
      av1_build_interintra_predictor(cm, xd, xd->plane[plane].dst.buf,
                                     xd->plane[plane].dst.stride, ctx, plane,
                                     bsize);
    }
  }
}

void av1_enc_build_inter_predictor(const AV1_COMMON *cm, MACROBLOCKD *xd,
                                   int mi_row, int mi_col,
                                   const BUFFER_SET *ctx, BLOCK_SIZE bsize,
                                   int plane_from, int plane_to) {
  const MB_MODE_INFO *const mi = xd->mi[0];
  if (has_second_ref(mi)) {
    enc_build_compound_inter_predictors(cm, xd, mi_row, mi_col, plane_from,
                                        plane_to);
    return;
  }
  if (LIKELY(mi->ref_frame[1] != INTRA_FRAME)) {
    enc_build_single_inter_predictors(cm, xd, mi_row, mi_col, plane_from,
                                      plane_to);
    return;
  }
  enc_build_interintra_inter_predictors(cm, xd, mi_row, mi_col, ctx, bsize,
                                        plane_from, plane_to);
}

static void setup_address_for_obmc(MACROBLOCKD *xd, int mi_row_offset,
                                   int mi_col_offset, MB_MODE_INFO *ref_mbmi,
                                   struct build_prediction_ctxt *ctxt,
                                   const int num_planes) {
  const BLOCK_SIZE ref_bsize = AOMMAX(BLOCK_8X8, ref_mbmi->bsize);
  const int ref_mi_row = xd->mi_row + mi_row_offset;
  const int ref_mi_col = xd->mi_col + mi_col_offset;

  for (int plane = 0; plane < num_planes; ++plane) {
    struct macroblockd_plane *const pd = &xd->plane[plane];
    setup_pred_plane(&pd->dst, ref_bsize, ctxt->tmp_buf[plane],
                     ctxt->tmp_width[plane], ctxt->tmp_height[plane],
                     ctxt->tmp_stride[plane], mi_row_offset, mi_col_offset,
                     NULL, pd->subsampling_x, pd->subsampling_y);
  }

  const MV_REFERENCE_FRAME frame = ref_mbmi->ref_frame[0];

  const RefCntBuffer *const ref_buf = get_ref_frame_buf(ctxt->cm, frame);
  const struct scale_factors *const sf =
      get_ref_scale_factors_const(ctxt->cm, frame);

  xd->block_ref_scale_factors[0] = sf;
  if (!av1_is_valid_scale(sf))
    aom_internal_error(xd->error_info, AOM_CODEC_UNSUP_BITSTREAM,
                       "Reference frame has invalid dimensions");

  av1_setup_pre_planes(xd, 0, &ref_buf->buf, ref_mi_row, ref_mi_col, sf,
                       num_planes);
}

static inline void build_obmc_prediction(MACROBLOCKD *xd, int rel_mi_row,
                                         int rel_mi_col, uint8_t op_mi_size,
                                         int dir, MB_MODE_INFO *above_mbmi,
                                         void *fun_ctxt, const int num_planes) {
  struct build_prediction_ctxt *ctxt = (struct build_prediction_ctxt *)fun_ctxt;
  setup_address_for_obmc(xd, rel_mi_row, rel_mi_col, above_mbmi, ctxt,
                         num_planes);

  const int mi_x = (xd->mi_col + rel_mi_col) << MI_SIZE_LOG2;
  const int mi_y = (xd->mi_row + rel_mi_row) << MI_SIZE_LOG2;

  const BLOCK_SIZE bsize = xd->mi[0]->bsize;

  InterPredParams inter_pred_params;

  for (int j = 0; j < num_planes; ++j) {
    const struct macroblockd_plane *pd = &xd->plane[j];
    int bw = 0, bh = 0;

    if (dir) {
      // prepare left reference block size
      bw = clamp(block_size_wide[bsize] >> (pd->subsampling_x + 1), 4,
                 block_size_wide[BLOCK_64X64] >> (pd->subsampling_x + 1));
      bh = (op_mi_size << MI_SIZE_LOG2) >> pd->subsampling_y;
    } else {
      // prepare above reference block size
      bw = (op_mi_size * MI_SIZE) >> pd->subsampling_x;
      bh = clamp(block_size_high[bsize] >> (pd->subsampling_y + 1), 4,
                 block_size_high[BLOCK_64X64] >> (pd->subsampling_y + 1));
    }

    if (av1_skip_u4x4_pred_in_obmc(bsize, pd, dir)) continue;

    const struct buf_2d *const pre_buf = &pd->pre[0];
    const MV mv = above_mbmi->mv[0].as_mv;

    av1_init_inter_params(&inter_pred_params, bw, bh, mi_y >> pd->subsampling_y,
                          mi_x >> pd->subsampling_x, pd->subsampling_x,
                          pd->subsampling_y, xd->bd, is_cur_buf_hbd(xd), 0,
                          xd->block_ref_scale_factors[0], pre_buf,
                          above_mbmi->interp_filters);
    inter_pred_params.conv_params = get_conv_params(0, j, xd->bd);

    av1_enc_build_one_inter_predictor(pd->dst.buf, pd->dst.stride, &mv,
                                      &inter_pred_params);
  }
}

void av1_build_prediction_by_above_preds(const AV1_COMMON *cm, MACROBLOCKD *xd,
                                         uint8_t *tmp_buf[MAX_MB_PLANE],
                                         int tmp_width[MAX_MB_PLANE],
                                         int tmp_height[MAX_MB_PLANE],
                                         int tmp_stride[MAX_MB_PLANE]) {
  if (!xd->up_available) return;
  struct build_prediction_ctxt ctxt = {
    cm, tmp_buf, tmp_width, tmp_height, tmp_stride, xd->mb_to_right_edge, NULL
  };
  BLOCK_SIZE bsize = xd->mi[0]->bsize;
  foreach_overlappable_nb_above(cm, xd,
                                max_neighbor_obmc[mi_size_wide_log2[bsize]],
                                build_obmc_prediction, &ctxt);
}

void av1_build_prediction_by_left_preds(const AV1_COMMON *cm, MACROBLOCKD *xd,
                                        uint8_t *tmp_buf[MAX_MB_PLANE],
                                        int tmp_width[MAX_MB_PLANE],
                                        int tmp_height[MAX_MB_PLANE],
                                        int tmp_stride[MAX_MB_PLANE]) {
  if (!xd->left_available) return;
  struct build_prediction_ctxt ctxt = {
    cm, tmp_buf, tmp_width, tmp_height, tmp_stride, xd->mb_to_bottom_edge, NULL
  };
  BLOCK_SIZE bsize = xd->mi[0]->bsize;
  foreach_overlappable_nb_left(cm, xd,
                               max_neighbor_obmc[mi_size_high_log2[bsize]],
                               build_obmc_prediction, &ctxt);
}

void av1_build_obmc_inter_predictors_sb(const AV1_COMMON *cm, MACROBLOCKD *xd) {
  const int num_planes = av1_num_planes(cm);
  uint8_t *dst_buf1[MAX_MB_PLANE], *dst_buf2[MAX_MB_PLANE];
  int dst_stride1[MAX_MB_PLANE] = { MAX_SB_SIZE, MAX_SB_SIZE, MAX_SB_SIZE };
  int dst_stride2[MAX_MB_PLANE] = { MAX_SB_SIZE, MAX_SB_SIZE, MAX_SB_SIZE };
  int dst_width1[MAX_MB_PLANE] = { MAX_SB_SIZE, MAX_SB_SIZE, MAX_SB_SIZE };
  int dst_width2[MAX_MB_PLANE] = { MAX_SB_SIZE, MAX_SB_SIZE, MAX_SB_SIZE };
  int dst_height1[MAX_MB_PLANE] = { MAX_SB_SIZE, MAX_SB_SIZE, MAX_SB_SIZE };
  int dst_height2[MAX_MB_PLANE] = { MAX_SB_SIZE, MAX_SB_SIZE, MAX_SB_SIZE };

  av1_setup_obmc_dst_bufs(xd, dst_buf1, dst_buf2);

  const int mi_row = xd->mi_row;
  const int mi_col = xd->mi_col;
  av1_build_prediction_by_above_preds(cm, xd, dst_buf1, dst_width1, dst_height1,
                                      dst_stride1);
  av1_build_prediction_by_left_preds(cm, xd, dst_buf2, dst_width2, dst_height2,
                                     dst_stride2);
  av1_setup_dst_planes(xd->plane, xd->mi[0]->bsize, &cm->cur_frame->buf, mi_row,
                       mi_col, 0, num_planes);
  av1_build_obmc_inter_prediction(cm, xd, dst_buf1, dst_stride1, dst_buf2,
                                  dst_stride2);
}

void av1_build_inter_predictors_for_planes_single_buf(
    MACROBLOCKD *xd, BLOCK_SIZE bsize, int plane_from, int plane_to, int ref,
    uint8_t *ext_dst[], int ext_dst_stride[]) {
  assert(bsize < BLOCK_SIZES_ALL);
  const MB_MODE_INFO *mi = xd->mi[0];
  const int mi_x = xd->mi_col * MI_SIZE;
  const int mi_y = xd->mi_row * MI_SIZE;
  const bool local_warp_allowed = (mi->motion_mode == WARPED_CAUSAL);
  const bool global_warp_allowed =
      is_global_mv_block(mi, xd->global_motion[mi->ref_frame[ref]].wmtype);
  const bool maybe_warp = (local_warp_allowed || global_warp_allowed) &&
                          !xd->cur_frame_force_integer_mv;
  const WarpTypesAllowed warp_types = { global_warp_allowed,
                                        local_warp_allowed };
  const struct scale_factors *const sf = xd->block_ref_scale_factors[ref];
  const bool is_hbd = is_cur_buf_hbd(xd) != 0;
  const MV mv = mi->mv[ref].as_mv;
  const int_interpfilters interp_filters = mi->interp_filters;

  for (int plane = plane_from; plane <= plane_to; ++plane) {
    const struct macroblockd_plane *pd = &xd->plane[plane];
    const BLOCK_SIZE plane_bsize =
        get_plane_block_size(bsize, pd->subsampling_x, pd->subsampling_y);
    const int bw = block_size_wide[plane_bsize];
    const int bh = block_size_high[plane_bsize];

    InterPredParams inter_pred_params;
    av1_init_inter_params(&inter_pred_params, bw, bh, mi_y >> pd->subsampling_y,
                          mi_x >> pd->subsampling_x, pd->subsampling_x,
                          pd->subsampling_y, xd->bd, is_hbd, 0, sf,
                          &pd->pre[ref], interp_filters);
    inter_pred_params.conv_params = get_conv_params(0, plane, xd->bd);
    if (UNLIKELY(maybe_warp)) {
      av1_init_warp_params(&inter_pred_params, &warp_types, ref, xd, mi);
    }

    uint8_t *const dst = get_buf_by_bd(xd, ext_dst[plane]);
    av1_enc_build_one_inter_predictor(dst, ext_dst_stride[plane], &mv,
                                      &inter_pred_params);
  }
}

static void build_masked_compound(
    uint8_t *dst, int dst_stride, const uint8_t *src0, int src0_stride,
    const uint8_t *src1, int src1_stride,
    const INTERINTER_COMPOUND_DATA *const comp_data, BLOCK_SIZE sb_type, int h,
    int w) {
  // Derive subsampling from h and w passed in. May be refactored to
  // pass in subsampling factors directly.
  const int subh = (2 << mi_size_high_log2[sb_type]) == h;
  const int subw = (2 << mi_size_wide_log2[sb_type]) == w;
  const uint8_t *mask = av1_get_compound_type_mask(comp_data, sb_type);
  aom_blend_a64_mask(dst, dst_stride, src0, src0_stride, src1, src1_stride,
                     mask, block_size_wide[sb_type], w, h, subw, subh);
}

#if CONFIG_AV1_HIGHBITDEPTH
static void build_masked_compound_highbd(
    uint8_t *dst_8, int dst_stride, const uint8_t *src0_8, int src0_stride,
    const uint8_t *src1_8, int src1_stride,
    const INTERINTER_COMPOUND_DATA *const comp_data, BLOCK_SIZE sb_type, int h,
    int w, int bd) {
  // Derive subsampling from h and w passed in. May be refactored to
  // pass in subsampling factors directly.
  const int subh = (2 << mi_size_high_log2[sb_type]) == h;
  const int subw = (2 << mi_size_wide_log2[sb_type]) == w;
  const uint8_t *mask = av1_get_compound_type_mask(comp_data, sb_type);
  // const uint8_t *mask =
  //     av1_get_contiguous_soft_mask(wedge_index, wedge_sign, sb_type);
  aom_highbd_blend_a64_mask(dst_8, dst_stride, src0_8, src0_stride, src1_8,
                            src1_stride, mask, block_size_wide[sb_type], w, h,
                            subw, subh, bd);
}
#endif

static void build_wedge_inter_predictor_from_buf(
    MACROBLOCKD *xd, int plane, int x, int y, int w, int h, uint8_t *ext_dst0,
    int ext_dst_stride0, uint8_t *ext_dst1, int ext_dst_stride1) {
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const int is_compound = has_second_ref(mbmi);
  MACROBLOCKD_PLANE *const pd = &xd->plane[plane];
  struct buf_2d *const dst_buf = &pd->dst;
  uint8_t *const dst = dst_buf->buf + dst_buf->stride * y + x;
  mbmi->interinter_comp.seg_mask = xd->seg_mask;
  const INTERINTER_COMPOUND_DATA *comp_data = &mbmi->interinter_comp;
  const int is_hbd = is_cur_buf_hbd(xd);

  if (is_compound && is_masked_compound_type(comp_data->type)) {
    if (!plane && comp_data->type == COMPOUND_DIFFWTD) {
#if CONFIG_AV1_HIGHBITDEPTH
      if (is_hbd) {
        av1_build_compound_diffwtd_mask_highbd(
            comp_data->seg_mask, comp_data->mask_type,
            CONVERT_TO_BYTEPTR(ext_dst0), ext_dst_stride0,
            CONVERT_TO_BYTEPTR(ext_dst1), ext_dst_stride1, h, w, xd->bd);
      } else {
        av1_build_compound_diffwtd_mask(
            comp_data->seg_mask, comp_data->mask_type, ext_dst0,
            ext_dst_stride0, ext_dst1, ext_dst_stride1, h, w);
      }
#else
      (void)is_hbd;
      av1_build_compound_diffwtd_mask(comp_data->seg_mask, comp_data->mask_type,
                                      ext_dst0, ext_dst_stride0, ext_dst1,
                                      ext_dst_stride1, h, w);
#endif  // CONFIG_AV1_HIGHBITDEPTH
    }
#if CONFIG_AV1_HIGHBITDEPTH
    if (is_hbd) {
      build_masked_compound_highbd(
          dst, dst_buf->stride, CONVERT_TO_BYTEPTR(ext_dst0), ext_dst_stride0,
          CONVERT_TO_BYTEPTR(ext_dst1), ext_dst_stride1, comp_data, mbmi->bsize,
          h, w, xd->bd);
    } else {
      build_masked_compound(dst, dst_buf->stride, ext_dst0, ext_dst_stride0,
                            ext_dst1, ext_dst_stride1, comp_data, mbmi->bsize,
                            h, w);
    }
#else
    build_masked_compound(dst, dst_buf->stride, ext_dst0, ext_dst_stride0,
                          ext_dst1, ext_dst_stride1, comp_data, mbmi->bsize, h,
                          w);
#endif
  } else {
#if CONFIG_AV1_HIGHBITDEPTH
    if (is_hbd) {
      aom_highbd_convolve_copy(CONVERT_TO_SHORTPTR(ext_dst0), ext_dst_stride0,
                               CONVERT_TO_SHORTPTR(dst), dst_buf->stride, w, h);
    } else {
      aom_convolve_copy(ext_dst0, ext_dst_stride0, dst, dst_buf->stride, w, h);
    }
#else
    aom_convolve_copy(ext_dst0, ext_dst_stride0, dst, dst_buf->stride, w, h);
#endif
  }
}

void av1_build_wedge_inter_predictor_from_buf(MACROBLOCKD *xd, BLOCK_SIZE bsize,
                                              int plane_from, int plane_to,
                                              uint8_t *ext_dst0[],
                                              int ext_dst_stride0[],
                                              uint8_t *ext_dst1[],
                                              int ext_dst_stride1[]) {
  int plane;
  assert(bsize < BLOCK_SIZES_ALL);
  for (plane = plane_from; plane <= plane_to; ++plane) {
    const BLOCK_SIZE plane_bsize = get_plane_block_size(
        bsize, xd->plane[plane].subsampling_x, xd->plane[plane].subsampling_y);
    const int bw = block_size_wide[plane_bsize];
    const int bh = block_size_high[plane_bsize];
    build_wedge_inter_predictor_from_buf(
        xd, plane, 0, 0, bw, bh, ext_dst0[plane], ext_dst_stride0[plane],
        ext_dst1[plane], ext_dst_stride1[plane]);
  }
}

bool aom_upsampled_pred_scaled(MACROBLOCKD *xd, const AV1_COMMON *const cm,
                               int mi_row, int mi_col, const MV *const mv,
                               uint8_t *comp_pred, int width, int height) {
  // expect xd == NULL only in tests
  if (xd != NULL) {
    const MB_MODE_INFO *mi = xd->mi[0];
    const int ref_num = 0;
    const int is_intrabc = is_intrabc_block(mi);
    const struct scale_factors *const sf =
        is_intrabc ? &cm->sf_identity : xd->block_ref_scale_factors[ref_num];
    const int is_scaled = av1_is_scaled(sf);

    if (is_scaled) {
      int plane = 0;
      const int mi_x = mi_col * MI_SIZE;
      const int mi_y = mi_row * MI_SIZE;
      const struct macroblockd_plane *const pd = &xd->plane[plane];
      const struct buf_2d *const dst_buf = &pd->dst;
      const struct buf_2d *const pre_buf =
          is_intrabc ? dst_buf : &pd->pre[ref_num];

      InterPredParams inter_pred_params;
      inter_pred_params.conv_params = get_conv_params(0, plane, xd->bd);
      const int_interpfilters filters =
          av1_broadcast_interp_filter(EIGHTTAP_REGULAR);
      av1_init_inter_params(
          &inter_pred_params, width, height, mi_y >> pd->subsampling_y,
          mi_x >> pd->subsampling_x, pd->subsampling_x, pd->subsampling_y,
          xd->bd, is_cur_buf_hbd(xd), is_intrabc, sf, pre_buf, filters);
      av1_enc_build_one_inter_predictor(comp_pred, width, mv,
                                        &inter_pred_params);
      return true;
    }
  }
  return false;
}

// Get pred block from up-sampled reference.
void aom_upsampled_pred_c(MACROBLOCKD *xd, const AV1_COMMON *const cm,
                          int mi_row, int mi_col, const MV *const mv,
                          uint8_t *comp_pred, int width, int height,
                          int subpel_x_q3, int subpel_y_q3, const uint8_t *ref,
                          int ref_stride, int subpel_search) {
  if (aom_upsampled_pred_scaled(xd, cm, mi_row, mi_col, mv, comp_pred, width,
                                height)) {
    return;
  }

  const InterpFilterParams *filter = av1_get_filter(subpel_search);

  if (!subpel_x_q3 && !subpel_y_q3) {
    aom_convolve_copy_c(ref, ref_stride, comp_pred, width, width, height);
  } else if (!subpel_y_q3) {
    const int16_t *const kernel =
        av1_get_interp_filter_subpel_kernel(filter, subpel_x_q3 << 1);
    aom_convolve8_horiz_c(ref, ref_stride, comp_pred, width, kernel, 16, NULL,
                          -1, width, height);
  } else if (!subpel_x_q3) {
    const int16_t *const kernel =
        av1_get_interp_filter_subpel_kernel(filter, subpel_y_q3 << 1);
    aom_convolve8_vert_c(ref, ref_stride, comp_pred, width, NULL, -1, kernel,
                         16, width, height);
  } else {
    uint8_t *temp = comp_pred;
    const int16_t *const kernel_x =
        av1_get_interp_filter_subpel_kernel(filter, subpel_x_q3 << 1);
    const int16_t *const kernel_y =
        av1_get_interp_filter_subpel_kernel(filter, subpel_y_q3 << 1);
    const int intermediate_height =
        (((height - 1) * 8 + subpel_y_q3) >> 3) + filter->taps;
    assert(intermediate_height < (MAX_SB_SIZE + SUBPEL_TAPS));
    aom_convolve8_horiz_c(ref - ref_stride * ((filter->taps >> 1) - 1),
                          ref_stride, temp, MAX_SB_SIZE, kernel_x, 16, NULL, -1,
                          width, intermediate_height);
    aom_convolve8_vert_c(temp + MAX_SB_SIZE * ((filter->taps >> 1) - 1),
                         MAX_SB_SIZE, comp_pred, width, NULL, -1, kernel_y, 16,
                         width, height);
  }
}

void aom_comp_avg_upsampled_pred_c(MACROBLOCKD *xd, const AV1_COMMON *const cm,
                                   int mi_row, int mi_col, const MV *const mv,
                                   uint8_t *comp_pred, const uint8_t *pred,
                                   int width, int height, int subpel_x_q3,
                                   int subpel_y_q3, const uint8_t *ref,
                                   int ref_stride, int subpel_search) {
  int i, j;

  aom_upsampled_pred_c(xd, cm, mi_row, mi_col, mv, comp_pred, width, height,
                       subpel_x_q3, subpel_y_q3, ref, ref_stride,
                       subpel_search);
  for (i = 0; i < height; i++) {
    for (j = 0; j < width; j++) {
      comp_pred[j] = ROUND_POWER_OF_TWO(comp_pred[j] + pred[j], 1);
    }
    comp_pred += width;
    pred += width;
  }
}

void aom_comp_mask_upsampled_pred(MACROBLOCKD *xd, const AV1_COMMON *const cm,
                                  int mi_row, int mi_col, const MV *const mv,
                                  uint8_t *comp_pred, const uint8_t *pred,
                                  int width, int height, int subpel_x_q3,
                                  int subpel_y_q3, const uint8_t *ref,
                                  int ref_stride, const uint8_t *mask,
                                  int mask_stride, int invert_mask,
                                  int subpel_search) {
  aom_upsampled_pred(xd, cm, mi_row, mi_col, mv, comp_pred, width, height,
                     subpel_x_q3, subpel_y_q3, ref, ref_stride, subpel_search);
  aom_comp_mask_pred(comp_pred, pred, width, height, comp_pred, width, mask,
                     mask_stride, invert_mask);
}

#if CONFIG_AV1_HIGHBITDEPTH
void aom_highbd_upsampled_pred_c(MACROBLOCKD *xd,
                                 const struct AV1Common *const cm, int mi_row,
                                 int mi_col, const MV *const mv,
                                 uint8_t *comp_pred8, int width, int height,
                                 int subpel_x_q3, int subpel_y_q3,
                                 const uint8_t *ref8, int ref_stride, int bd,
                                 int subpel_search) {
  if (aom_upsampled_pred_scaled(xd, cm, mi_row, mi_col, mv, comp_pred8, width,
                                height)) {
    return;
  }

  const InterpFilterParams *filter = av1_get_filter(subpel_search);

  if (!subpel_x_q3 && !subpel_y_q3) {
    const uint16_t *ref = CONVERT_TO_SHORTPTR(ref8);
    uint16_t *comp_pred = CONVERT_TO_SHORTPTR(comp_pred8);
    aom_highbd_convolve_copy_c(ref, ref_stride, comp_pred, width, width,
                               height);
  } else if (!subpel_y_q3) {
    const int16_t *const kernel =
        av1_get_interp_filter_subpel_kernel(filter, subpel_x_q3 << 1);
    aom_highbd_convolve8_horiz_c(ref8, ref_stride, comp_pred8, width, kernel,
                                 16, NULL, -1, width, height, bd);
  } else if (!subpel_x_q3) {
    const int16_t *const kernel =
        av1_get_interp_filter_subpel_kernel(filter, subpel_y_q3 << 1);
    aom_highbd_convolve8_vert_c(ref8, ref_stride, comp_pred8, width, NULL, -1,
                                kernel, 16, width, height, bd);
  } else {
    uint16_t *temp = CONVERT_TO_SHORTPTR(comp_pred8);
    const uint16_t *ref = CONVERT_TO_SHORTPTR(ref8);
    const int16_t *const kernel_x =
        av1_get_interp_filter_subpel_kernel(filter, subpel_x_q3 << 1);
    const int16_t *const kernel_y =
        av1_get_interp_filter_subpel_kernel(filter, subpel_y_q3 << 1);
    const int intermediate_height =
        (((height - 1) * 8 + subpel_y_q3) >> 3) + filter->taps;
    assert(intermediate_height < (MAX_SB_SIZE + SUBPEL_TAPS));
    aom_highbd_convolve8_horiz_c(
        CONVERT_TO_BYTEPTR(ref - ref_stride * ((filter->taps >> 1) - 1)),
        ref_stride, CONVERT_TO_BYTEPTR(temp), MAX_SB_SIZE, kernel_x, 16, NULL,
        -1, width, intermediate_height, bd);
    aom_highbd_convolve8_vert_c(
        CONVERT_TO_BYTEPTR(temp + MAX_SB_SIZE * ((filter->taps >> 1) - 1)),
        MAX_SB_SIZE, comp_pred8, width, NULL, -1, kernel_y, 16, width, height,
        bd);
  }
}

void aom_highbd_comp_avg_upsampled_pred_c(
    MACROBLOCKD *xd, const struct AV1Common *const cm, int mi_row, int mi_col,
    const MV *const mv, uint8_t *comp_pred8, const uint8_t *pred8, int width,
    int height, int subpel_x_q3, int subpel_y_q3, const uint8_t *ref8,
    int ref_stride, int bd, int subpel_search) {
  int i, j;

  const uint16_t *pred = CONVERT_TO_SHORTPTR(pred8);
  uint16_t *comp_pred = CONVERT_TO_SHORTPTR(comp_pred8);
  aom_highbd_upsampled_pred(xd, cm, mi_row, mi_col, mv, comp_pred8, width,
                            height, subpel_x_q3, subpel_y_q3, ref8, ref_stride,
                            bd, subpel_search);
  for (i = 0; i < height; ++i) {
    for (j = 0; j < width; ++j) {
      comp_pred[j] = ROUND_POWER_OF_TWO(pred[j] + comp_pred[j], 1);
    }
    comp_pred += width;
    pred += width;
  }
}

void aom_highbd_comp_mask_upsampled_pred(
    MACROBLOCKD *xd, const struct AV1Common *const cm, int mi_row, int mi_col,
    const MV *const mv, uint8_t *comp_pred8, const uint8_t *pred8, int width,
    int height, int subpel_x_q3, int subpel_y_q3, const uint8_t *ref8,
    int ref_stride, const uint8_t *mask, int mask_stride, int invert_mask,
    int bd, int subpel_search) {
  aom_highbd_upsampled_pred(xd, cm, mi_row, mi_col, mv, comp_pred8, width,
                            height, subpel_x_q3, subpel_y_q3, ref8, ref_stride,
                            bd, subpel_search);
  aom_highbd_comp_mask_pred(comp_pred8, pred8, width, height, comp_pred8, width,
                            mask, mask_stride, invert_mask);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH
