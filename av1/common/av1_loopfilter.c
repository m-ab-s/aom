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
#include <math.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_mem/aom_mem.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/av1_loopfilter.h"
#include "av1/common/reconinter.h"
#include "av1/common/seg_common.h"

enum {
  USE_SINGLE,
  USE_DUAL,
  USE_QUAD,
} UENUM1BYTE(USE_FILTER_TYPE);

static const SEG_LVL_FEATURES seg_lvl_lf_lut[MAX_MB_PLANE][2] = {
  { SEG_LVL_ALT_LF_Y_V, SEG_LVL_ALT_LF_Y_H },
  { SEG_LVL_ALT_LF_U, SEG_LVL_ALT_LF_U },
  { SEG_LVL_ALT_LF_V, SEG_LVL_ALT_LF_V }
};

static const int delta_lf_id_lut[MAX_MB_PLANE][2] = { { 0, 1 },
                                                      { 2, 2 },
                                                      { 3, 3 } };

static const int mode_lf_lut[] = {
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  // INTRA_MODES
  1, 1, 0, 1,                             // INTER_MODES (GLOBALMV == 0)
  1, 1, 1, 1, 1, 1, 0, 1  // INTER_COMPOUND_MODES (GLOBAL_GLOBALMV == 0)
};

static void update_sharpness(loop_filter_info_n *lfi, int sharpness_lvl) {
  int lvl;

  // For each possible value for the loop filter fill out limits
  for (lvl = 0; lvl <= MAX_LOOP_FILTER; lvl++) {
    // Set loop filter parameters that control sharpness.
    int block_inside_limit = lvl >> ((sharpness_lvl > 0) + (sharpness_lvl > 4));

    if (sharpness_lvl > 0) {
      if (block_inside_limit > (9 - sharpness_lvl))
        block_inside_limit = (9 - sharpness_lvl);
    }

    if (block_inside_limit < 1) block_inside_limit = 1;

    memset(lfi->lfthr[lvl].lim, block_inside_limit, SIMD_WIDTH);
    memset(lfi->lfthr[lvl].mblim, (2 * (lvl + 2) + block_inside_limit),
           SIMD_WIDTH);
  }
}

static uint8_t get_filter_level(const AV1_COMMON *cm,
                                const loop_filter_info_n *lfi_n,
                                const int dir_idx, int plane,
                                const MB_MODE_INFO *mbmi) {
  const int segment_id = mbmi->segment_id;
  if (cm->delta_q_info.delta_lf_present_flag) {
    int8_t delta_lf;
    if (cm->delta_q_info.delta_lf_multi) {
      const int delta_lf_idx = delta_lf_id_lut[plane][dir_idx];
      delta_lf = mbmi->delta_lf[delta_lf_idx];
    } else {
      delta_lf = mbmi->delta_lf_from_base;
    }
    int base_level;
    if (plane == 0)
      base_level = cm->lf.filter_level[dir_idx];
    else if (plane == 1)
      base_level = cm->lf.filter_level_u;
    else
      base_level = cm->lf.filter_level_v;
    int lvl_seg = clamp(delta_lf + base_level, 0, MAX_LOOP_FILTER);
    assert(plane >= 0 && plane <= 2);
    const int seg_lf_feature_id = seg_lvl_lf_lut[plane][dir_idx];
    if (segfeature_active(&cm->seg, segment_id, seg_lf_feature_id)) {
      const int data = get_segdata(&cm->seg, segment_id, seg_lf_feature_id);
      lvl_seg = clamp(lvl_seg + data, 0, MAX_LOOP_FILTER);
    }

    if (cm->lf.mode_ref_delta_enabled) {
      const int scale = 1 << (lvl_seg >> 5);
      lvl_seg += cm->lf.ref_deltas[mbmi->ref_frame[0]] * scale;
      if (mbmi->ref_frame[0] > INTRA_FRAME)
        lvl_seg += cm->lf.mode_deltas[mode_lf_lut[mbmi->mode]] * scale;
      lvl_seg = clamp(lvl_seg, 0, MAX_LOOP_FILTER);
    }
    return lvl_seg;
  } else {
    return lfi_n->lvl[plane][segment_id][dir_idx][mbmi->ref_frame[0]]
                     [mode_lf_lut[mbmi->mode]];
  }
}

void av1_loop_filter_init(AV1_COMMON *cm) {
  assert(MB_MODE_COUNT == NELEMENTS(mode_lf_lut));
  loop_filter_info_n *lfi = &cm->lf_info;
  struct loopfilter *lf = &cm->lf;
  int lvl;

  // init limits for given sharpness
  update_sharpness(lfi, lf->sharpness_level);

  // init hev threshold const vectors
  for (lvl = 0; lvl <= MAX_LOOP_FILTER; lvl++)
    memset(lfi->lfthr[lvl].hev_thr, (lvl >> 4), SIMD_WIDTH);
}

// Update the loop filter for the current frame.
// This should be called before loop_filter_rows(),
// av1_loop_filter_frame() calls this function directly.
void av1_loop_filter_frame_init(AV1_COMMON *cm, int plane_start,
                                int plane_end) {
  int filt_lvl[MAX_MB_PLANE], filt_lvl_r[MAX_MB_PLANE];
  int plane;
  int seg_id;
  // n_shift is the multiplier for lf_deltas
  // the multiplier is 1 for when filter_lvl is between 0 and 31;
  // 2 when filter_lvl is between 32 and 63
  loop_filter_info_n *const lfi = &cm->lf_info;
  struct loopfilter *const lf = &cm->lf;
  const struct segmentation *const seg = &cm->seg;

  // update sharpness limits
  update_sharpness(lfi, lf->sharpness_level);

  filt_lvl[0] = cm->lf.filter_level[0];
  filt_lvl[1] = cm->lf.filter_level_u;
  filt_lvl[2] = cm->lf.filter_level_v;

  filt_lvl_r[0] = cm->lf.filter_level[1];
  filt_lvl_r[1] = cm->lf.filter_level_u;
  filt_lvl_r[2] = cm->lf.filter_level_v;

  assert(plane_start >= AOM_PLANE_Y);
  assert(plane_end <= MAX_MB_PLANE);

  for (plane = plane_start; plane < plane_end; plane++) {
    if (plane == 0 && !filt_lvl[0] && !filt_lvl_r[0])
      break;
    else if (plane == 1 && !filt_lvl[1])
      continue;
    else if (plane == 2 && !filt_lvl[2])
      continue;

    for (seg_id = 0; seg_id < MAX_SEGMENTS; seg_id++) {
      for (int dir = 0; dir < 2; ++dir) {
        int lvl_seg = (dir == 0) ? filt_lvl[plane] : filt_lvl_r[plane];
        const int seg_lf_feature_id = seg_lvl_lf_lut[plane][dir];
        if (segfeature_active(seg, seg_id, seg_lf_feature_id)) {
          const int data = get_segdata(&cm->seg, seg_id, seg_lf_feature_id);
          lvl_seg = clamp(lvl_seg + data, 0, MAX_LOOP_FILTER);
        }

        if (!lf->mode_ref_delta_enabled) {
          // we could get rid of this if we assume that deltas are set to
          // zero when not in use; encoder always uses deltas
          memset(lfi->lvl[plane][seg_id][dir], lvl_seg,
                 sizeof(lfi->lvl[plane][seg_id][dir]));
        } else {
          int ref, mode;
          const int scale = 1 << (lvl_seg >> 5);
          const int intra_lvl = lvl_seg + lf->ref_deltas[INTRA_FRAME] * scale;
          lfi->lvl[plane][seg_id][dir][INTRA_FRAME][0] =
              clamp(intra_lvl, 0, MAX_LOOP_FILTER);

          for (ref = LAST_FRAME; ref < REF_FRAMES; ++ref) {
            for (mode = 0; mode < MAX_MODE_LF_DELTAS; ++mode) {
              const int inter_lvl = lvl_seg + lf->ref_deltas[ref] * scale +
                                    lf->mode_deltas[mode] * scale;
              lfi->lvl[plane][seg_id][dir][ref][mode] =
                  clamp(inter_lvl, 0, MAX_LOOP_FILTER);
            }
          }
        }
      }
    }
  }
}

static const uint8_t kMaxUvTxSize[2][2][BLOCK_SIZES_ALL] = {
  {
      // ss_x = 0, ss_y = 0 (4:4:4)
      {
          TX_4X4,   TX_4X8,   TX_8X4,   TX_8X8,   TX_8X16,  TX_16X8,
          TX_16X16, TX_16X32, TX_32X16, TX_32X32, TX_32X32, TX_32X32,
          TX_32X32, TX_32X32, TX_32X32, TX_32X32, TX_4X16,  TX_16X4,
          TX_8X32,  TX_32X8,  TX_16X32, TX_32X16,
      },
      // ss_x = 0, ss_y = 1 (unreachable in AV1; 4:4:0 is unsupported)
      {
          TX_4X4,   TX_4X4,     TX_INVALID, TX_8X4,     TX_8X8,   TX_INVALID,
          TX_16X8,  TX_16X16,   TX_INVALID, TX_32X16,   TX_32X32, TX_INVALID,
          TX_32X32, TX_32X32,   TX_INVALID, TX_32X32,   TX_4X8,   TX_INVALID,
          TX_8X16,  TX_INVALID, TX_16X32,   TX_INVALID,
      },
  },
  {
      // ss_x = 1, ss_y = 0 (4:2:2)
      {
          TX_4X4,     TX_INVALID, TX_4X4,     TX_4X8,   TX_INVALID, TX_8X8,
          TX_8X16,    TX_INVALID, TX_16X16,   TX_16X32, TX_INVALID, TX_32X32,
          TX_32X32,   TX_INVALID, TX_32X32,   TX_32X32, TX_INVALID, TX_8X4,
          TX_INVALID, TX_16X8,    TX_INVALID, TX_32X16,
      },
      // ss_x = 1, ss_y = 1 (4:2:0)
      {
          TX_4X4,   TX_4X4,   TX_4X4,   TX_4X4,   TX_4X8,   TX_8X4,
          TX_8X8,   TX_8X16,  TX_16X8,  TX_16X16, TX_16X32, TX_32X16,
          TX_32X32, TX_32X32, TX_32X32, TX_32X32, TX_4X8,   TX_8X4,
          TX_4X16,  TX_16X4,  TX_8X32,  TX_32X8,
      },
  },
};

// Filter length across an edge is AOMMIN(curr_flen, prev_flen) per direction.
// *_unit fields are in 4x4 MI units; *_px fields are in pixels.
typedef struct {
  uint8_t wide_unit;
  uint8_t high_unit;
  uint8_t vert_flen_luma;
  uint8_t horz_flen_luma;
  uint8_t vert_flen_chroma;
  uint8_t horz_flen_chroma;
  uint8_t wide_px;
  uint8_t high_px;
} TxLpfInfo;

// mi_* fields are in 4x4 MI units; px_* fields are in pixels.
typedef struct {
  uint8_t mi_wide;
  uint8_t mi_high;
  uint8_t px_wide;
  uint8_t px_high;
} BlockLpfInfo;

static_assert(TX_SIZES_ALL == 19, "kTxLpfInfo must match TX_SIZES_ALL");
static_assert(BLOCK_SIZES_ALL == 22,
              "kBlockLpfInfo and kMaxUvTxSize must match BLOCK_SIZES_ALL");

static const TxLpfInfo kTxLpfInfo[TX_SIZES_ALL] = {
  { 1, 1, 4, 4, 4, 4, 4, 4 },        // TX_4X4
  { 2, 2, 8, 8, 6, 6, 8, 8 },        // TX_8X8
  { 4, 4, 14, 14, 6, 6, 16, 16 },    // TX_16X16
  { 8, 8, 14, 14, 6, 6, 32, 32 },    // TX_32X32
  { 16, 16, 14, 14, 6, 6, 64, 64 },  // TX_64X64
  { 1, 2, 4, 8, 4, 6, 4, 8 },        // TX_4X8
  { 2, 1, 8, 4, 6, 4, 8, 4 },        // TX_8X4
  { 2, 4, 8, 14, 6, 6, 8, 16 },      // TX_8X16
  { 4, 2, 14, 8, 6, 6, 16, 8 },      // TX_16X8
  { 4, 8, 14, 14, 6, 6, 16, 32 },    // TX_16X32
  { 8, 4, 14, 14, 6, 6, 32, 16 },    // TX_32X16
  { 8, 16, 14, 14, 6, 6, 32, 64 },   // TX_32X64
  { 16, 8, 14, 14, 6, 6, 64, 32 },   // TX_64X32
  { 1, 4, 4, 14, 4, 6, 4, 16 },      // TX_4X16
  { 4, 1, 14, 4, 6, 4, 16, 4 },      // TX_16X4
  { 2, 8, 8, 14, 6, 6, 8, 32 },      // TX_8X32
  { 8, 2, 14, 8, 6, 6, 32, 8 },      // TX_32X8
  { 4, 16, 14, 14, 6, 6, 16, 64 },   // TX_16X64
  { 16, 4, 14, 14, 6, 6, 64, 16 },   // TX_64X16
};

static const BlockLpfInfo kBlockLpfInfo[BLOCK_SIZES_ALL] = {
  { 1, 1, 4, 4 },        // BLOCK_4X4
  { 1, 2, 4, 8 },        // BLOCK_4X8
  { 2, 1, 8, 4 },        // BLOCK_8X4
  { 2, 2, 8, 8 },        // BLOCK_8X8
  { 2, 4, 8, 16 },       // BLOCK_8X16
  { 4, 2, 16, 8 },       // BLOCK_16X8
  { 4, 4, 16, 16 },      // BLOCK_16X16
  { 4, 8, 16, 32 },      // BLOCK_16X32
  { 8, 4, 32, 16 },      // BLOCK_32X16
  { 8, 8, 32, 32 },      // BLOCK_32X32
  { 8, 16, 32, 64 },     // BLOCK_32X64
  { 16, 8, 64, 32 },     // BLOCK_64X32
  { 16, 16, 64, 64 },    // BLOCK_64X64
  { 16, 32, 64, 128 },   // BLOCK_64X128
  { 32, 16, 128, 64 },   // BLOCK_128X64
  { 32, 32, 128, 128 },  // BLOCK_128X128
  { 1, 4, 4, 16 },       // BLOCK_4X16
  { 4, 1, 16, 4 },       // BLOCK_16X4
  { 2, 8, 8, 32 },       // BLOCK_8X32
  { 8, 2, 32, 8 },       // BLOCK_32X8
  { 4, 16, 16, 64 },     // BLOCK_16X64
  { 16, 4, 64, 16 },     // BLOCK_64X16
};

static AOM_FORCE_INLINE TX_SIZE
get_transform_size(const MACROBLOCKD *const xd, const MB_MODE_INFO *const mbmi,
                   const int mi_row, const int mi_col, const int plane,
                   const int ss_x, const int ss_y) {
  assert(mbmi != NULL);
  if (xd && xd->lossless[mbmi->segment_id]) return TX_4X4;

  assert((unsigned)mbmi->bsize < BLOCK_SIZES_ALL);
  assert(plane == AOM_PLANE_Y || ((unsigned)ss_x < 2 && (unsigned)ss_y < 2));
  TX_SIZE tx_size = (plane == AOM_PLANE_Y)
                        ? mbmi->tx_size
                        : (TX_SIZE)kMaxUvTxSize[ss_x][ss_y][mbmi->bsize];
  assert(plane == AOM_PLANE_Y ||
         tx_size == av1_get_max_uv_txsize(mbmi->bsize, ss_x, ss_y));
  assert(tx_size < TX_SIZES_ALL);
  if ((plane == AOM_PLANE_Y) && is_inter_block(mbmi) && !mbmi->skip_txfm) {
    const BLOCK_SIZE sb_type = mbmi->bsize;
    const BlockLpfInfo binfo = kBlockLpfInfo[sb_type];
    const int blk_row = mi_row & (binfo.mi_high - 1);
    const int blk_col = mi_col & (binfo.mi_wide - 1);
    const TX_SIZE mb_tx_size =
        mbmi->inter_tx_size[av1_get_txb_size_index(sb_type, blk_row, blk_col)];
    assert(mb_tx_size < TX_SIZES_ALL);
    tx_size = mb_tx_size;
  }

  return tx_size;
}

static const int tx_dim_to_filter_length[TX_SIZES] = { 4, 8, 14, 14, 14 };

// Return TX_SIZE from get_transform_size(), so it is plane and direction
// aware
static TX_SIZE set_lpf_parameters(
    AV1_DEBLOCKING_PARAMETERS *const params, const ptrdiff_t mode_step,
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const EDGE_DIR edge_dir, const uint32_t x, const uint32_t y,
    const int plane, const struct macroblockd_plane *const plane_ptr) {
  // reset to initial values
  params->filter_length = 0;

  // no deblocking is required
  const uint32_t width = plane_ptr->dst.width;
  const uint32_t height = plane_ptr->dst.height;
  if ((width <= x) || (height <= y)) {
    // just return the smallest transform unit size
    return TX_4X4;
  }

  const uint32_t scale_horz = plane_ptr->subsampling_x;
  const uint32_t scale_vert = plane_ptr->subsampling_y;
  // for sub8x8 block, chroma prediction mode is obtained from the bottom/right
  // mi structure of the co-located 8x8 luma block. so for chroma plane, mi_row
  // and mi_col should map to the bottom/right mi structure, i.e, both mi_row
  // and mi_col should be odd number for chroma plane.
  const int mi_row = scale_vert | ((y << scale_vert) >> MI_SIZE_LOG2);
  const int mi_col = scale_horz | ((x << scale_horz) >> MI_SIZE_LOG2);
  MB_MODE_INFO **mi =
      cm->mi_params.mi_grid_base + mi_row * cm->mi_params.mi_stride + mi_col;
  const MB_MODE_INFO *mbmi = mi[0];
  // If current mbmi is not correctly setup, return an invalid value to stop
  // filtering. One example is that if this tile is not coded, then its mbmi
  // it not set up.
  if (mbmi == NULL) return TX_INVALID;

  const TX_SIZE ts = get_transform_size(xd, mi[0], mi_row, mi_col, plane,
                                        scale_horz, scale_vert);

  {
    const uint32_t coord = (VERT_EDGE == edge_dir) ? (x) : (y);
    const uint32_t transform_masks =
        edge_dir == VERT_EDGE ? tx_size_wide[ts] - 1 : tx_size_high[ts] - 1;
    const int32_t tu_edge = (coord & transform_masks) ? (0) : (1);

    if (!tu_edge) return ts;

    // prepare outer edge parameters. deblock the edge if it's an edge of a TU
    {
      const uint32_t curr_level =
          get_filter_level(cm, &cm->lf_info, edge_dir, plane, mbmi);
      const int curr_skipped = mbmi->skip_txfm && is_inter_block(mbmi);
      uint32_t level = curr_level;
      if (coord) {
        {
          const MB_MODE_INFO *const mi_prev = *(mi - mode_step);
          if (mi_prev == NULL) return TX_INVALID;
          const int pv_row =
              (VERT_EDGE == edge_dir) ? (mi_row) : (mi_row - (1 << scale_vert));
          const int pv_col =
              (VERT_EDGE == edge_dir) ? (mi_col - (1 << scale_horz)) : (mi_col);
          const TX_SIZE pv_ts = get_transform_size(
              xd, mi_prev, pv_row, pv_col, plane, scale_horz, scale_vert);

          const uint32_t pv_lvl =
              get_filter_level(cm, &cm->lf_info, edge_dir, plane, mi_prev);

          const int pv_skip_txfm =
              mi_prev->skip_txfm && is_inter_block(mi_prev);
          const BLOCK_SIZE bsize = get_plane_block_size(
              mbmi->bsize, plane_ptr->subsampling_x, plane_ptr->subsampling_y);
          assert(bsize < BLOCK_SIZES_ALL);
          const int prediction_masks = edge_dir == VERT_EDGE
                                           ? block_size_wide[bsize] - 1
                                           : block_size_high[bsize] - 1;
          const int32_t pu_edge = !(coord & prediction_masks);
          // if the current and the previous blocks are skipped,
          // deblock the edge if the edge belongs to a PU's edge only.
          if ((curr_level || pv_lvl) &&
              (!pv_skip_txfm || !curr_skipped || pu_edge)) {
            const int dim = (VERT_EDGE == edge_dir)
                                ? AOMMIN(tx_size_wide_unit_log2[ts],
                                         tx_size_wide_unit_log2[pv_ts])
                                : AOMMIN(tx_size_high_unit_log2[ts],
                                         tx_size_high_unit_log2[pv_ts]);
            if (plane) {
              params->filter_length = (dim == 0) ? 4 : 6;
            } else {
              assert(dim < TX_SIZES);
              assert(dim >= 0);
              params->filter_length = tx_dim_to_filter_length[dim];
            }

            // update the level if the current block is skipped,
            // but the previous one is not
            level = (curr_level) ? (curr_level) : (pv_lvl);
          }
        }
      }
      // prepare common parameters
      if (params->filter_length) {
        assert(level <= MAX_LOOP_FILTER);
        const loop_filter_thresh *const limits = cm->lf_info.lfthr + level;
        params->lfthr = limits;
      }
    }
  }

  return ts;
}

static AOM_FORCE_INLINE void set_one_param_for_line_luma(
    AV1_DEBLOCKING_PARAMETERS *const params, TX_SIZE *tx_size,
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const EDGE_DIR edge_dir, uint32_t mi_col, uint32_t mi_row,
    const struct macroblockd_plane *const plane_ptr, int coord,
    bool is_first_block, TX_SIZE prev_tx_size, const ptrdiff_t mode_step,
    bool check_params, int *min_dim) {
  (void)plane_ptr;
  (void)check_params;
  assert(mi_col << MI_SIZE_LOG2 < (uint32_t)plane_ptr->dst.width &&
         mi_row << MI_SIZE_LOG2 < (uint32_t)plane_ptr->dst.height);
  const int is_vert = edge_dir == VERT_EDGE;
  // reset to initial values
  params->filter_length = 0;

  MB_MODE_INFO **mi =
      cm->mi_params.mi_grid_base + mi_row * cm->mi_params.mi_stride + mi_col;
  const MB_MODE_INFO *mbmi = mi[0];
  if (mbmi == NULL) {
    // Not TX_INVALID: the caller indexes tx_size_{wide,high}_unit with the
    // returned size. The single-edge path also uses TX_4X4 with no filtering.
    // MI_SIZE keeps this line on the single-edge filter.
    *tx_size = TX_4X4;
    *min_dim = MI_SIZE;
    return;
  }

  const TX_SIZE ts =
      get_transform_size(xd, mi[0], mi_row, mi_col, AOM_PLANE_Y, 0, 0);
  assert(ts < TX_SIZES_ALL);
  const TxLpfInfo tx_info = kTxLpfInfo[ts];

#ifndef NDEBUG
  const uint32_t transform_masks =
      is_vert ? tx_info.wide_px - 1 : tx_info.high_px - 1;
  const int32_t tu_edge = ((coord * MI_SIZE) & transform_masks) ? (0) : (1);
  assert(tu_edge);
#endif  // NDEBUG
  // If we are not the first block, then coord is always true, so
  // !is_first_block is technically redundant. But we are keeping it here so the
  // compiler can compile away this conditional if we pass in is_first_block :=
  // false
  bool curr_skipped = false;
  const MB_MODE_INFO *const mi_prev =
      (!is_first_block || coord) ? *(mi - mode_step) : NULL;
  if ((!is_first_block || coord) && mi_prev != NULL) {
    const int pv_row = is_vert ? mi_row : (mi_row - 1);
    const int pv_col = is_vert ? (mi_col - 1) : mi_col;
    const TX_SIZE pv_ts =
        is_first_block
            ? get_transform_size(xd, mi_prev, pv_row, pv_col, AOM_PLANE_Y, 0, 0)
            : prev_tx_size;
    assert(pv_ts < TX_SIZES_ALL);
    if (is_first_block) {
      assert((unsigned)mi_prev->bsize < BLOCK_SIZES_ALL);
      const BlockLpfInfo prev_binfo = kBlockLpfInfo[mi_prev->bsize];
      *min_dim = is_vert ? prev_binfo.px_high : prev_binfo.px_wide;
    }
    uint8_t level =
        get_filter_level(cm, &cm->lf_info, edge_dir, AOM_PLANE_Y, mbmi);
    if (!level) {
      level =
          get_filter_level(cm, &cm->lf_info, edge_dir, AOM_PLANE_Y, mi_prev);
    }

    const int32_t pu_edge = mi_prev != mbmi;

#ifndef NDEBUG
    // The batch assumes uniform transform sizes within an 8x16/16x8/16x16
    // block, guaranteed by the encoder but not the decoder (which instead
    // verifies params via lpf_lines_match_luma).
    if (!check_params) {
      assert(IMPLIES(
          !pu_edge && (mbmi->bsize >= BLOCK_8X16 && mbmi->bsize <= BLOCK_16X16),
          pv_ts == ts));
    }
#endif  // NDEBUG

    if (!pu_edge) {
      curr_skipped = mbmi->skip_txfm && is_inter_block(mbmi);
    }
    if ((pu_edge || !curr_skipped) && level) {
      const TxLpfInfo pv_info = kTxLpfInfo[pv_ts];
      params->filter_length =
          is_vert ? AOMMIN(tx_info.vert_flen_luma, pv_info.vert_flen_luma)
                  : AOMMIN(tx_info.horz_flen_luma, pv_info.horz_flen_luma);

      // prepare common parameters
      assert(level <= MAX_LOOP_FILTER);
      const loop_filter_thresh *const limits = cm->lf_info.lfthr + level;
      params->lfthr = limits;
    }
  } else if (coord) {
    // The previous block has no mode info, so this edge is left unfiltered.
    // Keep the line on the single-edge filter.
    *min_dim = MI_SIZE;
  }
  assert((unsigned)mbmi->bsize < BLOCK_SIZES_ALL);
  const BlockLpfInfo binfo = kBlockLpfInfo[mbmi->bsize];
  const int block_dim = is_vert ? binfo.px_high : binfo.px_wide;
  *min_dim = AOMMIN(*min_dim, block_dim);

  *tx_size = ts;
}

// Similar to set_lpf_parameters, but does so one row/col at a time to reduce
// calls to \ref get_transform_size and \ref get_filter_level
static AOM_FORCE_INLINE void set_lpf_parameters_for_line_luma(
    AV1_DEBLOCKING_PARAMETERS *const params_buf, TX_SIZE *tx_buf,
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const EDGE_DIR edge_dir, uint32_t mi_col, uint32_t mi_row,
    const struct macroblockd_plane *const plane_ptr, const uint32_t mi_range,
    const ptrdiff_t mode_step, bool check_params, int *min_dim) {
  const int is_vert = edge_dir == VERT_EDGE;

  AV1_DEBLOCKING_PARAMETERS *params = params_buf;
  TX_SIZE *tx_size = tx_buf;
  uint32_t *counter_ptr = is_vert ? &mi_col : &mi_row;
  TX_SIZE prev_tx_size = TX_INVALID;

  // Unroll the first iteration of the loop
  set_one_param_for_line_luma(params, tx_size, cm, xd, edge_dir, mi_col, mi_row,
                              plane_ptr, *counter_ptr, true, prev_tx_size,
                              mode_step, check_params, min_dim);

  // Advance
  assert(*tx_size < TX_SIZES_ALL);
  int advance_units =
      is_vert ? kTxLpfInfo[*tx_size].wide_unit : kTxLpfInfo[*tx_size].high_unit;
  prev_tx_size = *tx_size;
  *counter_ptr += advance_units;
  params += advance_units;
  tx_size += advance_units;

  while (*counter_ptr < mi_range) {
    set_one_param_for_line_luma(params, tx_size, cm, xd, edge_dir, mi_col,
                                mi_row, plane_ptr, *counter_ptr, false,
                                prev_tx_size, mode_step, check_params, min_dim);

    // Advance
    assert(*tx_size < TX_SIZES_ALL);
    advance_units = is_vert ? kTxLpfInfo[*tx_size].wide_unit
                            : kTxLpfInfo[*tx_size].high_unit;
    prev_tx_size = *tx_size;
    *counter_ptr += advance_units;
    params += advance_units;
    tx_size += advance_units;
  }
}

// Returns how many lines, up to num_lines and starting with the line in
// params_buf/tx_buf, have the same filter parameters, so one dual/quad filter
// can cover them.
static int lpf_lines_match_luma(
    const AV1_DEBLOCKING_PARAMETERS *params_buf, const TX_SIZE *tx_buf,
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const EDGE_DIR edge_dir, uint32_t mi_col, uint32_t mi_row,
    const struct macroblockd_plane *plane_ptr, const uint32_t mi_range,
    const ptrdiff_t mode_step, int num_lines) {
  const int is_vert = edge_dir == VERT_EDGE;
  const int range = (int)mi_range - (int)(is_vert ? mi_col : mi_row);
  AV1_DEBLOCKING_PARAMETERS line_params[MAX_MIB_SIZE] = { { 0 } };
  TX_SIZE line_tx[MAX_MIB_SIZE] = { 0 };

  for (int line = 1; line < num_lines; ++line) {
    int min_dim = block_size_high[BLOCK_128X128];
    set_lpf_parameters_for_line_luma(
        line_params, line_tx, cm, xd, edge_dir, mi_col + (is_vert ? 0 : line),
        mi_row + (is_vert ? line : 0), plane_ptr, mi_range, mode_step,
        /*check_params=*/true, &min_dim);
    for (int i = 0; i < range;) {
      if (line_tx[i] != tx_buf[i] ||
          line_params[i].filter_length != params_buf[i].filter_length ||
          (params_buf[i].filter_length &&
           line_params[i].lfthr != params_buf[i].lfthr)) {
        return line;
      }
      const TX_SIZE ts = tx_buf[i] == TX_INVALID ? TX_4X4 : tx_buf[i];
      i += is_vert ? tx_size_wide_unit[ts] : tx_size_high_unit[ts];
    }
  }
  return num_lines;
}

static AOM_FORCE_INLINE void set_one_param_for_line_chroma(
    AV1_DEBLOCKING_PARAMETERS *const params, TX_SIZE *tx_size,
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const EDGE_DIR edge_dir, uint32_t mi_col, uint32_t mi_row, int coord,
    bool is_first_block, TX_SIZE prev_tx_size,
    const struct macroblockd_plane *const plane_ptr, const ptrdiff_t mode_step,
    const int scale_horz, const int scale_vert, int *min_dim, int plane,
    int joint_filter_chroma) {
  const int is_vert = edge_dir == VERT_EDGE;
  (void)plane_ptr;
  assert((mi_col << MI_SIZE_LOG2) <
             (uint32_t)(plane_ptr->dst.width << scale_horz) &&
         (mi_row << MI_SIZE_LOG2) <
             (uint32_t)(plane_ptr->dst.height << scale_vert));
  // reset to initial values
  params->filter_length = 0;

  // for sub8x8 block, chroma prediction mode is obtained from the
  // bottom/right mi structure of the co-located 8x8 luma block. so for chroma
  // plane, mi_row and mi_col should map to the bottom/right mi structure,
  // i.e, both mi_row and mi_col should be odd number for chroma plane.
  mi_row |= scale_vert;
  mi_col |= scale_horz;
  MB_MODE_INFO **mi =
      cm->mi_params.mi_grid_base + mi_row * cm->mi_params.mi_stride + mi_col;
  const MB_MODE_INFO *mbmi = mi[0];
  if (mbmi == NULL) {
    // Not TX_INVALID: the caller indexes tx_size_{wide,high}_unit with the
    // returned size. The single-edge path also uses TX_4X4 with no filtering.
    // MI_SIZE keeps this line on the single-edge filter.
    *tx_size = TX_4X4;
    *min_dim = MI_SIZE;
    return;
  }

  const TX_SIZE ts = get_transform_size(xd, mi[0], mi_row, mi_col, plane,
                                        scale_horz, scale_vert);
  assert(ts < TX_SIZES_ALL);
  const TxLpfInfo tx_info = kTxLpfInfo[ts];
  *tx_size = ts;

#ifndef NDEBUG
  const uint32_t transform_masks =
      is_vert ? tx_info.wide_px - 1 : tx_info.high_px - 1;
  const int32_t tu_edge = ((coord * MI_SIZE) & transform_masks) ? (0) : (1);
  assert(tu_edge);
#endif  // NDEBUG

  // If we are not the first block, then coord is always true, so
  // !is_first_block is technically redundant. But we are keeping it here so the
  // compiler can compile away this conditional if we pass in is_first_block :=
  // false
  bool curr_skipped = false;
  const MB_MODE_INFO *const mi_prev =
      (!is_first_block || coord) ? *(mi - mode_step) : NULL;
  if ((!is_first_block || coord) && mi_prev != NULL) {
    const int pv_row = is_vert ? (mi_row) : (mi_row - (1 << scale_vert));
    const int pv_col = is_vert ? (mi_col - (1 << scale_horz)) : (mi_col);
    const TX_SIZE pv_ts =
        is_first_block ? get_transform_size(xd, mi_prev, pv_row, pv_col, plane,
                                            scale_horz, scale_vert)
                       : prev_tx_size;
    assert(pv_ts < TX_SIZES_ALL);
    const TxLpfInfo pv_info = kTxLpfInfo[pv_ts];
    if (is_first_block) {
      *min_dim = is_vert ? pv_info.high_px : pv_info.wide_px;
    }

    uint8_t level = get_filter_level(cm, &cm->lf_info, edge_dir, plane, mbmi);
    if (!level) {
      level = get_filter_level(cm, &cm->lf_info, edge_dir, plane, mi_prev);
    }
#ifndef NDEBUG
    if (joint_filter_chroma) {
      uint8_t v_level =
          get_filter_level(cm, &cm->lf_info, edge_dir, AOM_PLANE_V, mbmi);
      if (!v_level) {
        v_level =
            get_filter_level(cm, &cm->lf_info, edge_dir, AOM_PLANE_V, mi_prev);
      }
      assert(level == v_level);
    }
#else
    (void)joint_filter_chroma;
#endif  // NDEBUG
    const int32_t pu_edge = mi_prev != mbmi;

    if (!pu_edge) {
      curr_skipped = mbmi->skip_txfm && is_inter_block(mbmi);
    }
    // For realtime mode, u and v have the same level
    if ((!curr_skipped || pu_edge) && level) {
      params->filter_length =
          is_vert ? AOMMIN(tx_info.vert_flen_chroma, pv_info.vert_flen_chroma)
                  : AOMMIN(tx_info.horz_flen_chroma, pv_info.horz_flen_chroma);

      assert(level <= MAX_LOOP_FILTER);
      const loop_filter_thresh *const limits = cm->lf_info.lfthr;
      params->lfthr = limits + level;
    }
  } else if (coord) {
    // The previous block has no mode info, so this edge is left unfiltered.
    // Keep the line on the single-edge filter.
    *min_dim = MI_SIZE;
  }
  const int tx_dim = is_vert ? tx_info.high_px : tx_info.wide_px;
  *min_dim = AOMMIN(*min_dim, tx_dim);
}

static AOM_FORCE_INLINE void set_lpf_parameters_for_line_chroma(
    AV1_DEBLOCKING_PARAMETERS *const params_buf, TX_SIZE *tx_buf,
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const EDGE_DIR edge_dir, uint32_t mi_col, uint32_t mi_row,
    const struct macroblockd_plane *const plane_ptr, const uint32_t mi_range,
    const ptrdiff_t mode_step, const int scale_horz, const int scale_vert,
    int *min_dim, int plane, int joint_filter_chroma) {
  const int is_vert = edge_dir == VERT_EDGE;

  AV1_DEBLOCKING_PARAMETERS *params = params_buf;
  TX_SIZE *tx_size = tx_buf;
  uint32_t *counter_ptr = is_vert ? &mi_col : &mi_row;
  const uint32_t scale = is_vert ? scale_horz : scale_vert;
  TX_SIZE prev_tx_size = TX_INVALID;

  // Unroll the first iteration of the loop
  set_one_param_for_line_chroma(params, tx_size, cm, xd, edge_dir, mi_col,
                                mi_row, *counter_ptr, true, prev_tx_size,
                                plane_ptr, mode_step, scale_horz, scale_vert,
                                min_dim, plane, joint_filter_chroma);

  // Advance
  assert(*tx_size < TX_SIZES_ALL);
  int advance_units =
      is_vert ? kTxLpfInfo[*tx_size].wide_unit : kTxLpfInfo[*tx_size].high_unit;
  prev_tx_size = *tx_size;
  *counter_ptr += advance_units << scale;
  params += advance_units;
  tx_size += advance_units;

  while (*counter_ptr < mi_range) {
    set_one_param_for_line_chroma(params, tx_size, cm, xd, edge_dir, mi_col,
                                  mi_row, *counter_ptr, false, prev_tx_size,
                                  plane_ptr, mode_step, scale_horz, scale_vert,
                                  min_dim, plane, joint_filter_chroma);

    // Advance
    assert(*tx_size < TX_SIZES_ALL);
    advance_units = is_vert ? kTxLpfInfo[*tx_size].wide_unit
                            : kTxLpfInfo[*tx_size].high_unit;
    prev_tx_size = *tx_size;
    *counter_ptr += advance_units << scale;
    params += advance_units;
    tx_size += advance_units;
  }
}

static inline void filter_vert(uint8_t *dst, int dst_stride,
                               const AV1_DEBLOCKING_PARAMETERS *params,
                               const SequenceHeader *seq_params,
                               USE_FILTER_TYPE use_filter_type) {
  const loop_filter_thresh *limits = params->lfthr;
#if CONFIG_AV1_HIGHBITDEPTH
  const int use_highbitdepth = seq_params->use_highbitdepth;
  const aom_bit_depth_t bit_depth = seq_params->bit_depth;
  if (use_highbitdepth) {
    uint16_t *dst_shortptr = CONVERT_TO_SHORTPTR(dst);
    if (use_filter_type == USE_QUAD) {
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_vertical_4_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          aom_highbd_lpf_vertical_4_dual(
              dst_shortptr + (2 * MI_SIZE * dst_stride), dst_stride,
              limits->mblim, limits->lim, limits->hev_thr, limits->mblim,
              limits->lim, limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_vertical_6_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          aom_highbd_lpf_vertical_6_dual(
              dst_shortptr + (2 * MI_SIZE * dst_stride), dst_stride,
              limits->mblim, limits->lim, limits->hev_thr, limits->mblim,
              limits->lim, limits->hev_thr, bit_depth);
          break;
        // apply 8-tap filtering
        case 8:
          aom_highbd_lpf_vertical_8_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          aom_highbd_lpf_vertical_8_dual(
              dst_shortptr + (2 * MI_SIZE * dst_stride), dst_stride,
              limits->mblim, limits->lim, limits->hev_thr, limits->mblim,
              limits->lim, limits->hev_thr, bit_depth);
          break;
        // apply 14-tap filtering
        case 14:
          aom_highbd_lpf_vertical_14_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          aom_highbd_lpf_vertical_14_dual(
              dst_shortptr + (2 * MI_SIZE * dst_stride), dst_stride,
              limits->mblim, limits->lim, limits->hev_thr, limits->mblim,
              limits->lim, limits->hev_thr, bit_depth);
          break;
        // no filtering
        default: break;
      }
    } else if (use_filter_type == USE_DUAL) {
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_vertical_4_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_vertical_6_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          break;
        // apply 8-tap filtering
        case 8:
          aom_highbd_lpf_vertical_8_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          break;
        // apply 14-tap filtering
        case 14:
          aom_highbd_lpf_vertical_14_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          break;
        // no filtering
        default: break;
      }
    } else {
      assert(use_filter_type == USE_SINGLE);
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_vertical_4(dst_shortptr, dst_stride, limits->mblim,
                                    limits->lim, limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_vertical_6(dst_shortptr, dst_stride, limits->mblim,
                                    limits->lim, limits->hev_thr, bit_depth);
          break;
        // apply 8-tap filtering
        case 8:
          aom_highbd_lpf_vertical_8(dst_shortptr, dst_stride, limits->mblim,
                                    limits->lim, limits->hev_thr, bit_depth);
          break;
        // apply 14-tap filtering
        case 14:
          aom_highbd_lpf_vertical_14(dst_shortptr, dst_stride, limits->mblim,
                                     limits->lim, limits->hev_thr, bit_depth);
          break;
        // no filtering
        default: break;
      }
    }
    return;
  }
#endif  // CONFIG_AV1_HIGHBITDEPTH
  if (use_filter_type == USE_QUAD) {
    // Only one set of loop filter parameters (mblim, lim and hev_thr) is
    // passed as argument to quad loop filter because quad loop filter is
    // called for those cases where all the 4 set of loop filter parameters
    // are equal.
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_vertical_4_quad(dst, dst_stride, limits->mblim, limits->lim,
                                limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_vertical_6_quad(dst, dst_stride, limits->mblim, limits->lim,
                                limits->hev_thr);
        break;
      // apply 8-tap filtering
      case 8:
        aom_lpf_vertical_8_quad(dst, dst_stride, limits->mblim, limits->lim,
                                limits->hev_thr);
        break;
      // apply 14-tap filtering
      case 14:
        aom_lpf_vertical_14_quad(dst, dst_stride, limits->mblim, limits->lim,
                                 limits->hev_thr);
        break;
      // no filtering
      default: break;
    }
  } else if (use_filter_type == USE_DUAL) {
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_vertical_4_dual(dst, dst_stride, limits->mblim, limits->lim,
                                limits->hev_thr, limits->mblim, limits->lim,
                                limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_vertical_6_dual(dst, dst_stride, limits->mblim, limits->lim,
                                limits->hev_thr, limits->mblim, limits->lim,
                                limits->hev_thr);
        break;
      // apply 8-tap filtering
      case 8:
        aom_lpf_vertical_8_dual(dst, dst_stride, limits->mblim, limits->lim,
                                limits->hev_thr, limits->mblim, limits->lim,
                                limits->hev_thr);
        break;
      // apply 14-tap filtering
      case 14:
        aom_lpf_vertical_14_dual(dst, dst_stride, limits->mblim, limits->lim,
                                 limits->hev_thr, limits->mblim, limits->lim,
                                 limits->hev_thr);
        break;
      // no filtering
      default: break;
    }
  } else {
    assert(use_filter_type == USE_SINGLE);
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_vertical_4(dst, dst_stride, limits->mblim, limits->lim,
                           limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_vertical_6(dst, dst_stride, limits->mblim, limits->lim,
                           limits->hev_thr);
        break;
      // apply 8-tap filtering
      case 8:
        aom_lpf_vertical_8(dst, dst_stride, limits->mblim, limits->lim,
                           limits->hev_thr);
        break;
      // apply 14-tap filtering
      case 14:
        aom_lpf_vertical_14(dst, dst_stride, limits->mblim, limits->lim,
                            limits->hev_thr);
        break;
      // no filtering
      default: break;
    }
  }
#if !CONFIG_AV1_HIGHBITDEPTH
  (void)seq_params;
#endif  // !CONFIG_AV1_HIGHBITDEPTH
}

static inline void filter_vert_chroma(uint8_t *u_dst, uint8_t *v_dst,
                                      int dst_stride,
                                      const AV1_DEBLOCKING_PARAMETERS *params,
                                      const SequenceHeader *seq_params,
                                      USE_FILTER_TYPE use_filter_type) {
  const loop_filter_thresh *u_limits = params->lfthr;
  const loop_filter_thresh *v_limits = params->lfthr;
#if CONFIG_AV1_HIGHBITDEPTH
  const int use_highbitdepth = seq_params->use_highbitdepth;
  const aom_bit_depth_t bit_depth = seq_params->bit_depth;
  if (use_highbitdepth) {
    uint16_t *u_dst_shortptr = CONVERT_TO_SHORTPTR(u_dst);
    uint16_t *v_dst_shortptr = CONVERT_TO_SHORTPTR(v_dst);
    if (use_filter_type == USE_QUAD) {
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_vertical_4_dual(
              u_dst_shortptr, dst_stride, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_vertical_4_dual(
              u_dst_shortptr + (2 * MI_SIZE * dst_stride), dst_stride,
              u_limits->mblim, u_limits->lim, u_limits->hev_thr,
              u_limits->mblim, u_limits->lim, u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_vertical_4_dual(
              v_dst_shortptr, dst_stride, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          aom_highbd_lpf_vertical_4_dual(
              v_dst_shortptr + (2 * MI_SIZE * dst_stride), dst_stride,
              v_limits->mblim, v_limits->lim, v_limits->hev_thr,
              v_limits->mblim, v_limits->lim, v_limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_vertical_6_dual(
              u_dst_shortptr, dst_stride, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_vertical_6_dual(
              u_dst_shortptr + (2 * MI_SIZE * dst_stride), dst_stride,
              u_limits->mblim, u_limits->lim, u_limits->hev_thr,
              u_limits->mblim, u_limits->lim, u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_vertical_6_dual(
              v_dst_shortptr, dst_stride, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          aom_highbd_lpf_vertical_6_dual(
              v_dst_shortptr + (2 * MI_SIZE * dst_stride), dst_stride,
              v_limits->mblim, v_limits->lim, v_limits->hev_thr,
              v_limits->mblim, v_limits->lim, v_limits->hev_thr, bit_depth);
          break;
        case 8:
        case 14: assert(0);
        // no filtering
        default: break;
      }
    } else if (use_filter_type == USE_DUAL) {
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_vertical_4_dual(
              u_dst_shortptr, dst_stride, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_vertical_4_dual(
              v_dst_shortptr, dst_stride, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_vertical_6_dual(
              u_dst_shortptr, dst_stride, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_vertical_6_dual(
              v_dst_shortptr, dst_stride, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          break;
        case 8:
        case 14: assert(0);
        // no filtering
        default: break;
      }
    } else {
      assert(use_filter_type == USE_SINGLE);
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_vertical_4(u_dst_shortptr, dst_stride, u_limits->mblim,
                                    u_limits->lim, u_limits->hev_thr,
                                    bit_depth);
          aom_highbd_lpf_vertical_4(v_dst_shortptr, dst_stride, v_limits->mblim,
                                    v_limits->lim, v_limits->hev_thr,
                                    bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_vertical_6(u_dst_shortptr, dst_stride, u_limits->mblim,
                                    u_limits->lim, u_limits->hev_thr,
                                    bit_depth);
          aom_highbd_lpf_vertical_6(v_dst_shortptr, dst_stride, v_limits->mblim,
                                    v_limits->lim, v_limits->hev_thr,
                                    bit_depth);
          break;
        case 8:
        case 14: assert(0); break;
        // no filtering
        default: break;
      }
    }
    return;
  }
#endif  // CONFIG_AV1_HIGHBITDEPTH
  if (use_filter_type == USE_QUAD) {
    // Only one set of loop filter parameters (mblim, lim and hev_thr) is
    // passed as argument to quad loop filter because quad loop filter is
    // called for those cases where all the 4 set of loop filter parameters
    // are equal.
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_vertical_4_quad(u_dst, dst_stride, u_limits->mblim,
                                u_limits->lim, u_limits->hev_thr);
        aom_lpf_vertical_4_quad(v_dst, dst_stride, v_limits->mblim,
                                v_limits->lim, v_limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_vertical_6_quad(u_dst, dst_stride, u_limits->mblim,
                                u_limits->lim, u_limits->hev_thr);
        aom_lpf_vertical_6_quad(v_dst, dst_stride, v_limits->mblim,
                                v_limits->lim, v_limits->hev_thr);
        break;
      case 8:
      case 14: assert(0);
      // no filtering
      default: break;
    }
  } else if (use_filter_type == USE_DUAL) {
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_vertical_4_dual(u_dst, dst_stride, u_limits->mblim,
                                u_limits->lim, u_limits->hev_thr,
                                u_limits->mblim, u_limits->lim,
                                u_limits->hev_thr);
        aom_lpf_vertical_4_dual(v_dst, dst_stride, v_limits->mblim,
                                v_limits->lim, v_limits->hev_thr,
                                v_limits->mblim, v_limits->lim,
                                v_limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_vertical_6_dual(u_dst, dst_stride, u_limits->mblim,
                                u_limits->lim, u_limits->hev_thr,
                                u_limits->mblim, u_limits->lim,
                                u_limits->hev_thr);
        aom_lpf_vertical_6_dual(v_dst, dst_stride, v_limits->mblim,
                                v_limits->lim, v_limits->hev_thr,
                                v_limits->mblim, v_limits->lim,
                                v_limits->hev_thr);
        break;
      case 8:
      case 14: assert(0);
      // no filtering
      default: break;
    }
  } else {
    assert(use_filter_type == USE_SINGLE);
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_vertical_4(u_dst, dst_stride, u_limits->mblim, u_limits->lim,
                           u_limits->hev_thr);
        aom_lpf_vertical_4(v_dst, dst_stride, v_limits->mblim, v_limits->lim,
                           u_limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_vertical_6(u_dst, dst_stride, u_limits->mblim, u_limits->lim,
                           u_limits->hev_thr);
        aom_lpf_vertical_6(v_dst, dst_stride, v_limits->mblim, v_limits->lim,
                           v_limits->hev_thr);
        break;
      case 8:
      case 14: assert(0); break;
      // no filtering
      default: break;
    }
  }
#if !CONFIG_AV1_HIGHBITDEPTH
  (void)seq_params;
#endif  // !CONFIG_AV1_HIGHBITDEPTH
}

void av1_filter_block_plane_vert(const AV1_COMMON *const cm,
                                 const MACROBLOCKD *const xd, const int plane,
                                 const MACROBLOCKD_PLANE *const plane_ptr,
                                 const uint32_t mi_row, const uint32_t mi_col) {
  const uint32_t scale_horz = plane_ptr->subsampling_x;
  const uint32_t scale_vert = plane_ptr->subsampling_y;
  uint8_t *const dst_ptr = plane_ptr->dst.buf;
  const int dst_stride = plane_ptr->dst.stride;
  const int plane_mi_rows =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_rows, scale_vert);
  const int plane_mi_cols =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_cols, scale_horz);
  const int y_range = AOMMIN((int)(plane_mi_rows - (mi_row >> scale_vert)),
                             (MAX_MIB_SIZE >> scale_vert));
  const int x_range = AOMMIN((int)(plane_mi_cols - (mi_col >> scale_horz)),
                             (MAX_MIB_SIZE >> scale_horz));

  for (int y = 0; y < y_range; y++) {
    uint8_t *p = dst_ptr + y * MI_SIZE * dst_stride;
    for (int x = 0; x < x_range;) {
      // inner loop always filter vertical edges in a MI block. If MI size
      // is 8x8, it will filter the vertical edge aligned with a 8x8 block.
      // If 4x4 transform is used, it will then filter the internal edge
      //  aligned with a 4x4 block
      const uint32_t curr_x = ((mi_col * MI_SIZE) >> scale_horz) + x * MI_SIZE;
      const uint32_t curr_y = ((mi_row * MI_SIZE) >> scale_vert) + y * MI_SIZE;
      uint32_t advance_units;
      TX_SIZE tx_size;
      AV1_DEBLOCKING_PARAMETERS params;
      memset(&params, 0, sizeof(params));

      tx_size =
          set_lpf_parameters(&params, ((ptrdiff_t)1 << scale_horz), cm, xd,
                             VERT_EDGE, curr_x, curr_y, plane, plane_ptr);
      if (tx_size == TX_INVALID) {
        params.filter_length = 0;
        tx_size = TX_4X4;
      }

      filter_vert(p, dst_stride, &params, cm->seq_params, USE_SINGLE);

      // advance the destination pointer
      advance_units = tx_size_wide_unit[tx_size];
      x += advance_units;
      p += advance_units * MI_SIZE;
    }
  }
}

#if CONFIG_AV1_ENCODER
static AOM_FORCE_INLINE bool is_fast_intra_uniform(
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd) {
#if CONFIG_AV1_HIGHBITDEPTH
  if (cm->seq_params->use_highbitdepth) return false;
#endif
  return frame_is_intra_only(cm) && !cm->seg.enabled &&
         !cm->delta_q_info.delta_lf_present_flag &&
         !cm->features.allow_intrabc && (!xd || !xd->lossless[0]);
}

static AOM_FORCE_INLINE int lpf_ctz32(uint32_t v) {
  assert(v != 0);
#if defined(__GNUC__)
  return __builtin_ctz(v);
#else
  return get_msb(v & (0u - v));
#endif
}

// Bit x of all/m8/m14 marks an active edge at MI offset x (m4 = all ^ m8 ^ m14;
// m8/m14 select 8/14-tap filters). Across a 4-line group, min_dim >= 8 or 16 px
// guarantees adjacent lines share identical edges, enabling line copy or
// dual/quad dispatch.
static AOM_FORCE_INLINE void scan_vert_luma_line(
    MB_MODE_INFO *const *const mi_line, uint32_t mi_col, int x_range,
    uint32_t *const all_out, uint32_t *const m8_out, uint32_t *const m14_out,
    int *const min_bh_out) {
  uint32_t all = 0, m8 = 0, m14 = 0;
  int min_block_height = kBlockLpfInfo[BLOCK_128X128].px_high;
  uint8_t pv_flen = 4;
  int x = 0;

  if (mi_col > 0) {
    const MB_MODE_INFO *const mi_prev = mi_line[-1];
    assert(mi_prev);
    assert(mi_prev->tx_size < TX_SIZES_ALL);
    assert((unsigned)mi_prev->bsize < BLOCK_SIZES_ALL);
    pv_flen = kTxLpfInfo[mi_prev->tx_size].vert_flen_luma;
    min_block_height = kBlockLpfInfo[mi_prev->bsize].px_high;
  }

  while (x < x_range) {
    const MB_MODE_INFO *const mbmi = mi_line[x];
    assert(mbmi);
    const BLOCK_SIZE bsize = mbmi->bsize;
    const TX_SIZE ts = mbmi->tx_size;
    assert((unsigned)bsize < BLOCK_SIZES_ALL);
    assert(ts < TX_SIZES_ALL);
    const TxLpfInfo tx_info = kTxLpfInfo[ts];
    const BlockLpfInfo blk_info = kBlockLpfInfo[bsize];
    const int txw_mi = tx_info.wide_unit;
    const int bw_mi = blk_info.mi_wide;
    const int blk_end = AOMMIN(x + bw_mi, x_range);
    const uint8_t self_flen = tx_info.vert_flen_luma;
    min_block_height = AOMMIN(min_block_height, (int)blk_info.px_high);

    if (x > 0 || mi_col > 0) {
      assert((unsigned)x < MAX_MIB_SIZE);
      const uint8_t flen = AOMMIN(self_flen, pv_flen);
      const uint32_t bit = 1u << (unsigned)x;
      all |= bit;
      if (flen == 8) m8 |= bit;
      if (flen == 14) m14 |= bit;
    }
    x += txw_mi;

    if (x < blk_end) {
      uint32_t inner_bits = 0;
#if defined(__clang__)
// Short runtime-bounded mask loop; vector setup and unrolling increase size.
#pragma clang loop vectorize(disable) unroll(disable)
#endif
      do {
        assert((unsigned)x < MAX_MIB_SIZE);
        inner_bits |= 1u << (unsigned)x;
        x += txw_mi;
      } while (x < blk_end);
      all |= inner_bits;
      if (self_flen == 8) m8 |= inner_bits;
      if (self_flen == 14) m14 |= inner_bits;
    }
    pv_flen = self_flen;
  }

  *all_out = all;
  *m8_out = m8;
  *m14_out = m14;
  if (min_bh_out != NULL) *min_bh_out = min_block_height;
}

static AOM_FORCE_INLINE void filter_vert_luma_single(
    uint8_t *const ep, int dst_stride, uint32_t bit, uint32_t m8, uint32_t m14,
    const uint8_t *const mblim, const uint8_t *const lim,
    const uint8_t *const hev_thr) {
  if (m8 & bit) {
    aom_lpf_vertical_8(ep, dst_stride, mblim, lim, hev_thr);
  } else if (m14 & bit) {
    aom_lpf_vertical_14(ep, dst_stride, mblim, lim, hev_thr);
  } else {
    aom_lpf_vertical_4(ep, dst_stride, mblim, lim, hev_thr);
  }
}

static AOM_FORCE_INLINE void dispatch_vert_luma_quad_only(
    uint8_t *const row_p, int dst_stride, uint32_t all, uint32_t m8,
    uint32_t m14, const uint8_t *const mblim, const uint8_t *const lim,
    const uint8_t *const hev_thr) {
  assert(all != 0);
  do {
    const int b = lpf_ctz32(all);
    all &= all - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    uint8_t *const ep = row_p + (b << MI_SIZE_LOG2);
    if (m8 & bit) {
      aom_lpf_vertical_8_quad(ep, dst_stride, mblim, lim, hev_thr);
    } else if (m14 & bit) {
      aom_lpf_vertical_14_quad(ep, dst_stride, mblim, lim, hev_thr);
    } else {
      aom_lpf_vertical_4_quad(ep, dst_stride, mblim, lim, hev_thr);
    }
  } while (all != 0);
}

static AOM_FORCE_INLINE void dispatch_vert_luma_group(
    uint8_t *const row_p, int dst_stride, const uint32_t all[4],
    const uint32_t m8[4], const uint32_t m14[4], const uint8_t *const mblim,
    const uint8_t *const lim, const uint8_t *const hev_thr) {
  uint32_t any = all[0] | all[1] | all[2] | all[3];
  if (any == 0) return;

  const uint32_t m4_0 = all[0] ^ m8[0] ^ m14[0];
  const uint32_t m4_1 = all[1] ^ m8[1] ^ m14[1];
  const uint32_t m4_2 = all[2] ^ m8[2] ^ m14[2];
  const uint32_t m4_3 = all[3] ^ m8[3] ^ m14[3];

  const uint32_t q4 = m4_0 & m4_1 & m4_2 & m4_3;
  const uint32_t q8 = m8[0] & m8[1] & m8[2] & m8[3];
  const uint32_t q14 = m14[0] & m14[1] & m14[2] & m14[3];
  const uint32_t quad_any = q4 | q8 | q14;

  const uint32_t d4_01 = m4_0 & m4_1;
  const uint32_t d8_01 = m8[0] & m8[1];
  const uint32_t d14_01 = m14[0] & m14[1];
  const uint32_t dual01_any = d4_01 | d8_01 | d14_01;

  const uint32_t d4_23 = m4_2 & m4_3;
  const uint32_t d8_23 = m8[2] & m8[3];
  const uint32_t d14_23 = m14[2] & m14[3];
  const uint32_t dual23_any = d4_23 | d8_23 | d14_23;

  const ptrdiff_t row_step = (ptrdiff_t)MI_SIZE * dst_stride;

  do {
    const int b = lpf_ctz32(any);
    any &= any - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    uint8_t *const ep0 = row_p + (b << MI_SIZE_LOG2);

    if (quad_any & bit) {
      if (q4 & bit) {
        aom_lpf_vertical_4_quad(ep0, dst_stride, mblim, lim, hev_thr);
      } else if (q8 & bit) {
        aom_lpf_vertical_8_quad(ep0, dst_stride, mblim, lim, hev_thr);
      } else {
        aom_lpf_vertical_14_quad(ep0, dst_stride, mblim, lim, hev_thr);
      }
      continue;
    }

    if (dual01_any & bit) {
      if (d4_01 & bit) {
        aom_lpf_vertical_4_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      } else if (d8_01 & bit) {
        aom_lpf_vertical_8_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      } else {
        aom_lpf_vertical_14_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                 lim, hev_thr);
      }
    } else {
      if (all[0] & bit) {
        filter_vert_luma_single(ep0, dst_stride, bit, m8[0], m14[0], mblim, lim,
                                hev_thr);
      }
      if (all[1] & bit) {
        filter_vert_luma_single(ep0 + row_step, dst_stride, bit, m8[1], m14[1],
                                mblim, lim, hev_thr);
      }
    }

    uint8_t *const ep2 = ep0 + 2 * row_step;
    if (dual23_any & bit) {
      if (d4_23 & bit) {
        aom_lpf_vertical_4_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      } else if (d8_23 & bit) {
        aom_lpf_vertical_8_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      } else {
        aom_lpf_vertical_14_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                 lim, hev_thr);
      }
    } else {
      if (all[2] & bit) {
        filter_vert_luma_single(ep2, dst_stride, bit, m8[2], m14[2], mblim, lim,
                                hev_thr);
      }
      if (all[3] & bit) {
        filter_vert_luma_single(ep2 + row_step, dst_stride, bit, m8[3], m14[3],
                                mblim, lim, hev_thr);
      }
    }
  } while (any != 0);
}

static AOM_FORCE_INLINE void scan_vert_chroma_line(
    MB_MODE_INFO *const *const mi_line, int scale_horz, uint32_t mi_col,
    int x_range, const uint8_t *const uv_tx_tbl, uint32_t *const all_out,
    uint32_t *const m6_out, int *const min_h_out) {
  uint32_t all = 0, m6 = 0;
  int min_height = kTxLpfInfo[TX_64X64].high_px;
  uint8_t pv_flen = 4;

  if (mi_col > 0) {
    const MB_MODE_INFO *const mi_prev = mi_line[-((ptrdiff_t)1 << scale_horz)];
    assert(mi_prev);
    assert((unsigned)mi_prev->bsize < BLOCK_SIZES_ALL);
    const TX_SIZE pv_ts = (TX_SIZE)uv_tx_tbl[mi_prev->bsize];
    assert(pv_ts < TX_SIZES_ALL);
    const TxLpfInfo pv_info = kTxLpfInfo[pv_ts];
    pv_flen = pv_info.vert_flen_chroma;
    min_height = pv_info.high_px;
  }

  for (int x = 0; x < x_range;) {
    const MB_MODE_INFO *const mbmi = mi_line[(ptrdiff_t)x << scale_horz];
    assert(mbmi);
    assert((unsigned)mbmi->bsize < BLOCK_SIZES_ALL);
    const TX_SIZE ts = (TX_SIZE)uv_tx_tbl[mbmi->bsize];
    assert(ts < TX_SIZES_ALL);
    const TxLpfInfo tx_info = kTxLpfInfo[ts];
    const uint8_t self_flen = tx_info.vert_flen_chroma;
    min_height = AOMMIN(min_height, (int)tx_info.high_px);

    if (x > 0 || mi_col > 0) {
      assert((unsigned)x < MAX_MIB_SIZE);
      const uint32_t bit = 1u << (unsigned)x;
      all |= bit;
      if (AOMMIN(self_flen, pv_flen) == 6) m6 |= bit;
    }
    pv_flen = self_flen;
    x += tx_info.wide_unit;
  }

  *all_out = all;
  *m6_out = m6;
  if (min_h_out != NULL) *min_h_out = min_height;
}

static AOM_FORCE_INLINE void dispatch_vert_chroma_joint_quad_only(
    uint8_t *const u_row_p, uint8_t *const v_row_p, int dst_stride,
    uint32_t all, uint32_t m6, const uint8_t *const mblim,
    const uint8_t *const lim, const uint8_t *const hev_thr) {
  assert(all != 0);
  do {
    const int b = lpf_ctz32(all);
    all &= all - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    const int x_off = b << MI_SIZE_LOG2;
    uint8_t *const u_ep = u_row_p + x_off;
    uint8_t *const v_ep = v_row_p + x_off;
    if (m6 & bit) {
      aom_lpf_vertical_6_quad(u_ep, dst_stride, mblim, lim, hev_thr);
      aom_lpf_vertical_6_quad(v_ep, dst_stride, mblim, lim, hev_thr);
    } else {
      aom_lpf_vertical_4_quad(u_ep, dst_stride, mblim, lim, hev_thr);
      aom_lpf_vertical_4_quad(v_ep, dst_stride, mblim, lim, hev_thr);
    }
  } while (all != 0);
}

static AOM_FORCE_INLINE void dispatch_vert_chroma_joint_group(
    uint8_t *const u_row_p, uint8_t *const v_row_p, int dst_stride,
    const uint32_t all[4], const uint32_t m6[4], const uint8_t *const mblim,
    const uint8_t *const lim, const uint8_t *const hev_thr) {
  uint32_t any = all[0] | all[1] | all[2] | all[3];
  if (any == 0) return;

  const uint32_t m4_0 = all[0] ^ m6[0];
  const uint32_t m4_1 = all[1] ^ m6[1];
  const uint32_t m4_2 = all[2] ^ m6[2];
  const uint32_t m4_3 = all[3] ^ m6[3];

  const uint32_t q4 = m4_0 & m4_1 & m4_2 & m4_3;
  const uint32_t q6 = m6[0] & m6[1] & m6[2] & m6[3];
  const uint32_t quad_any = q4 | q6;

  const uint32_t d4_01 = m4_0 & m4_1;
  const uint32_t d6_01 = m6[0] & m6[1];
  const uint32_t dual01_any = d4_01 | d6_01;

  const uint32_t d4_23 = m4_2 & m4_3;
  const uint32_t d6_23 = m6[2] & m6[3];
  const uint32_t dual23_any = d4_23 | d6_23;

  const ptrdiff_t row_step = (ptrdiff_t)MI_SIZE * dst_stride;

  do {
    const int b = lpf_ctz32(any);
    any &= any - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    const int x_off = b << MI_SIZE_LOG2;
    uint8_t *const u_ep0 = u_row_p + x_off;
    uint8_t *const v_ep0 = v_row_p + x_off;

    if (quad_any & bit) {
      if (q4 & bit) {
        aom_lpf_vertical_4_quad(u_ep0, dst_stride, mblim, lim, hev_thr);
        aom_lpf_vertical_4_quad(v_ep0, dst_stride, mblim, lim, hev_thr);
      } else {
        aom_lpf_vertical_6_quad(u_ep0, dst_stride, mblim, lim, hev_thr);
        aom_lpf_vertical_6_quad(v_ep0, dst_stride, mblim, lim, hev_thr);
      }
      continue;
    }

    if (dual01_any & bit) {
      if (d4_01 & bit) {
        aom_lpf_vertical_4_dual(u_ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
        aom_lpf_vertical_4_dual(v_ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      } else {
        aom_lpf_vertical_6_dual(u_ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
        aom_lpf_vertical_6_dual(v_ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      }
    } else {
      if (all[0] & bit) {
        if (m6[0] & bit) {
          aom_lpf_vertical_6(u_ep0, dst_stride, mblim, lim, hev_thr);
          aom_lpf_vertical_6(v_ep0, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_vertical_4(u_ep0, dst_stride, mblim, lim, hev_thr);
          aom_lpf_vertical_4(v_ep0, dst_stride, mblim, lim, hev_thr);
        }
      }
      if (all[1] & bit) {
        uint8_t *const u_ep1 = u_ep0 + row_step;
        uint8_t *const v_ep1 = v_ep0 + row_step;
        if (m6[1] & bit) {
          aom_lpf_vertical_6(u_ep1, dst_stride, mblim, lim, hev_thr);
          aom_lpf_vertical_6(v_ep1, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_vertical_4(u_ep1, dst_stride, mblim, lim, hev_thr);
          aom_lpf_vertical_4(v_ep1, dst_stride, mblim, lim, hev_thr);
        }
      }
    }

    uint8_t *const u_ep2 = u_ep0 + 2 * row_step;
    uint8_t *const v_ep2 = v_ep0 + 2 * row_step;
    if (dual23_any & bit) {
      if (d4_23 & bit) {
        aom_lpf_vertical_4_dual(u_ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
        aom_lpf_vertical_4_dual(v_ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      } else {
        aom_lpf_vertical_6_dual(u_ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
        aom_lpf_vertical_6_dual(v_ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      }
    } else {
      if (all[2] & bit) {
        if (m6[2] & bit) {
          aom_lpf_vertical_6(u_ep2, dst_stride, mblim, lim, hev_thr);
          aom_lpf_vertical_6(v_ep2, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_vertical_4(u_ep2, dst_stride, mblim, lim, hev_thr);
          aom_lpf_vertical_4(v_ep2, dst_stride, mblim, lim, hev_thr);
        }
      }
      if (all[3] & bit) {
        uint8_t *const u_ep3 = u_ep2 + row_step;
        uint8_t *const v_ep3 = v_ep2 + row_step;
        if (m6[3] & bit) {
          aom_lpf_vertical_6(u_ep3, dst_stride, mblim, lim, hev_thr);
          aom_lpf_vertical_6(v_ep3, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_vertical_4(u_ep3, dst_stride, mblim, lim, hev_thr);
          aom_lpf_vertical_4(v_ep3, dst_stride, mblim, lim, hev_thr);
        }
      }
    }
  } while (any != 0);
}

// Keep split-level / single-plane chroma dispatch out of the hot joint path.
static AOM_NOINLINE void dispatch_vert_chroma_single_quad_only(
    uint8_t *const row_p, int dst_stride, uint32_t all, uint32_t m6,
    const uint8_t *const mblim, const uint8_t *const lim,
    const uint8_t *const hev_thr) {
  assert(all != 0);
  do {
    const int b = lpf_ctz32(all);
    all &= all - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    uint8_t *const ep = row_p + (b << MI_SIZE_LOG2);
    if (m6 & bit) {
      aom_lpf_vertical_6_quad(ep, dst_stride, mblim, lim, hev_thr);
    } else {
      aom_lpf_vertical_4_quad(ep, dst_stride, mblim, lim, hev_thr);
    }
  } while (all != 0);
}

// Keep split-level / single-plane chroma dispatch out of the hot joint path.
static AOM_NOINLINE void dispatch_vert_chroma_single_group(
    uint8_t *const row_p, int dst_stride, const uint32_t all[4],
    const uint32_t m6[4], const uint8_t *const mblim, const uint8_t *const lim,
    const uint8_t *const hev_thr) {
  uint32_t any = all[0] | all[1] | all[2] | all[3];
  if (any == 0) return;

  const uint32_t m4_0 = all[0] ^ m6[0];
  const uint32_t m4_1 = all[1] ^ m6[1];
  const uint32_t m4_2 = all[2] ^ m6[2];
  const uint32_t m4_3 = all[3] ^ m6[3];

  const uint32_t q4 = m4_0 & m4_1 & m4_2 & m4_3;
  const uint32_t q6 = m6[0] & m6[1] & m6[2] & m6[3];
  const uint32_t quad_any = q4 | q6;

  const uint32_t d4_01 = m4_0 & m4_1;
  const uint32_t d6_01 = m6[0] & m6[1];
  const uint32_t dual01_any = d4_01 | d6_01;

  const uint32_t d4_23 = m4_2 & m4_3;
  const uint32_t d6_23 = m6[2] & m6[3];
  const uint32_t dual23_any = d4_23 | d6_23;

  const ptrdiff_t row_step = (ptrdiff_t)MI_SIZE * dst_stride;

  do {
    const int b = lpf_ctz32(any);
    any &= any - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    uint8_t *const ep0 = row_p + (b << MI_SIZE_LOG2);

    if (quad_any & bit) {
      if (q4 & bit) {
        aom_lpf_vertical_4_quad(ep0, dst_stride, mblim, lim, hev_thr);
      } else {
        aom_lpf_vertical_6_quad(ep0, dst_stride, mblim, lim, hev_thr);
      }
      continue;
    }

    if (dual01_any & bit) {
      if (d4_01 & bit) {
        aom_lpf_vertical_4_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      } else {
        aom_lpf_vertical_6_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      }
    } else {
      if (all[0] & bit) {
        if (m6[0] & bit) {
          aom_lpf_vertical_6(ep0, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_vertical_4(ep0, dst_stride, mblim, lim, hev_thr);
        }
      }
      if (all[1] & bit) {
        uint8_t *const ep1 = ep0 + row_step;
        if (m6[1] & bit) {
          aom_lpf_vertical_6(ep1, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_vertical_4(ep1, dst_stride, mblim, lim, hev_thr);
        }
      }
    }

    uint8_t *const ep2 = ep0 + 2 * row_step;
    if (dual23_any & bit) {
      if (d4_23 & bit) {
        aom_lpf_vertical_4_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      } else {
        aom_lpf_vertical_6_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                lim, hev_thr);
      }
    } else {
      if (all[2] & bit) {
        if (m6[2] & bit) {
          aom_lpf_vertical_6(ep2, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_vertical_4(ep2, dst_stride, mblim, lim, hev_thr);
        }
      }
      if (all[3] & bit) {
        uint8_t *const ep3 = ep2 + row_step;
        if (m6[3] & bit) {
          aom_lpf_vertical_6(ep3, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_vertical_4(ep3, dst_stride, mblim, lim, hev_thr);
        }
      }
    }
  } while (any != 0);
}

// Keep the uniform intra fast path out-of-line so generic/inter callers keep
// their compact stack frame and instruction footprint.
static AOM_NOINLINE void filter_block_plane_vert_intra_fast(
    const AV1_COMMON *const cm, const MACROBLOCKD_PLANE *const plane_ptr,
    uint32_t mi_row, uint32_t mi_col, int plane_mi_cols, int y_range,
    int x_range) {
  const uint8_t level =
      cm->lf_info.lvl[AOM_PLANE_Y][0][VERT_EDGE][INTRA_FRAME][0];
  if (level == 0) return;

  assert(level <= MAX_LOOP_FILTER);
  const loop_filter_thresh *const limits = cm->lf_info.lfthr + level;
  const uint8_t *const mblim = limits->mblim;
  const uint8_t *const lim = limits->lim;
  const uint8_t *const hev_thr = limits->hev_thr;
  uint8_t *const dst_ptr = plane_ptr->dst.buf;
  const int dst_stride = plane_ptr->dst.stride;
  const int mi_stride = cm->mi_params.mi_stride;
  MB_MODE_INFO **const mi_row_base =
      cm->mi_params.mi_grid_base + (ptrdiff_t)mi_row * mi_stride + mi_col;

  for (int base_y = 0; base_y < y_range; base_y += 4) {
    const int group_n = AOMMIN(4, y_range - base_y);
    uint32_t all[4] = { 0, 0, 0, 0 };
    uint32_t m8[4] = { 0, 0, 0, 0 };
    uint32_t m14[4] = { 0, 0, 0, 0 };
    int min_bh0 = kBlockLpfInfo[BLOCK_128X128].px_high;

    scan_vert_luma_line(mi_row_base + (ptrdiff_t)base_y * mi_stride, mi_col,
                        x_range, &all[0], &m8[0], &m14[0], &min_bh0);
    uint8_t *const row_p = dst_ptr + (ptrdiff_t)base_y * MI_SIZE * dst_stride;
#if defined(__GNUC__)
    MB_MODE_INFO **next_mi = NULL;
    int next_w = 0;
    const uint8_t *const nd_base =
        (base_y + 4 < y_range) ? (row_p + 4 * MI_SIZE * (ptrdiff_t)dst_stride)
                               : (dst_ptr + (ptrdiff_t)x_range * MI_SIZE);
    if (base_y + 4 < y_range) {
      next_mi = mi_row_base + (ptrdiff_t)(base_y + 4) * mi_stride;
      next_w = x_range;
    } else if ((int)mi_col + x_range < plane_mi_cols) {
      next_mi = mi_row_base + x_range;
      next_w = AOMMIN(x_range, plane_mi_cols - ((int)mi_col + x_range));
    }
    MB_MODE_INFO **const next_mi2 =
        (min_bh0 < 16 && base_y + 2 < y_range)
            ? (mi_row_base + (ptrdiff_t)(base_y + 2) * mi_stride)
            : NULL;
#if defined(__clang__)
// Short stride-2 prefetch loop; vectorization/unrolling bloats code size.
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (int px = 0; px < next_w; px += 2) {
      // px < 8 prefetches 4 pixel rows (next group); +64 covers right half of
      // superblocks wider than 64 luma pixels (next_w > 16 MI units).
      if (px < 8) {
        const uint8_t *const nd = nd_base + ((ptrdiff_t)px << 1) * dst_stride;
        __builtin_prefetch(nd, 0, 1);
        if (next_w > 16) __builtin_prefetch(nd + 64, 0, 1);
      }
      const MB_MODE_INFO *const m = next_mi[px];
      if (m != NULL) {
        __builtin_prefetch(m);
        __builtin_prefetch(&m->tx_size);
      }
      if (next_mi2 != NULL) {
        const MB_MODE_INFO *const m2 = next_mi2[px];
        if (m2 != NULL) {
          __builtin_prefetch(m2);
          __builtin_prefetch(&m2->tx_size);
        }
      }
    }
#endif

    if (group_n == 4 && min_bh0 >= 16) {
      if (all[0] != 0) {
        dispatch_vert_luma_quad_only(row_p, dst_stride, all[0], m8[0], m14[0],
                                     mblim, lim, hev_thr);
      }
      continue;
    }

    if (group_n >= 2) {
      if (min_bh0 >= 8) {
        all[1] = all[0];
        m8[1] = m8[0];
        m14[1] = m14[0];
      } else {
        scan_vert_luma_line(mi_row_base + (ptrdiff_t)(base_y + 1) * mi_stride,
                            mi_col, x_range, &all[1], &m8[1], &m14[1], NULL);
      }
    }
    if (group_n >= 3) {
      int min_bh2 = kBlockLpfInfo[BLOCK_128X128].px_high;
      scan_vert_luma_line(mi_row_base + (ptrdiff_t)(base_y + 2) * mi_stride,
                          mi_col, x_range, &all[2], &m8[2], &m14[2], &min_bh2);
      if (group_n == 4) {
        if (min_bh2 >= 8) {
          all[3] = all[2];
          m8[3] = m8[2];
          m14[3] = m14[2];
        } else {
          scan_vert_luma_line(mi_row_base + (ptrdiff_t)(base_y + 3) * mi_stride,
                              mi_col, x_range, &all[3], &m8[3], &m14[3], NULL);
        }
      }
    }

    dispatch_vert_luma_group(row_p, dst_stride, all, m8, m14, mblim, lim,
                             hev_thr);
  }
}

static AOM_NOINLINE void filter_block_plane_vert_chroma_intra_fast(
    const AV1_COMMON *const cm, const MACROBLOCKD_PLANE *const plane_ptr,
    uint32_t mi_row, uint32_t mi_col, int plane, bool joint_filter_chroma,
    int plane_mi_cols, int y_range, int x_range, uint32_t scale_horz,
    uint32_t scale_vert) {
  assert(plane == AOM_PLANE_U || plane == AOM_PLANE_V);
  const uint8_t level =
      (plane == AOM_PLANE_U)
          ? cm->lf_info.lvl[AOM_PLANE_U][0][VERT_EDGE][INTRA_FRAME][0]
          : cm->lf_info.lvl[AOM_PLANE_V][0][VERT_EDGE][INTRA_FRAME][0];
  if (level == 0) return;

  assert(level <= MAX_LOOP_FILTER);
  const loop_filter_thresh *const limits = cm->lf_info.lfthr + level;
  const uint8_t *const mblim = limits->mblim;
  const uint8_t *const lim = limits->lim;
  const uint8_t *const hev_thr = limits->hev_thr;
  assert(scale_horz < 2 && scale_vert < 2);
  const uint8_t *const uv_tx_tbl = kMaxUvTxSize[scale_horz][scale_vert];
  const int dst_stride = plane_ptr->dst.stride;
  const int mi_stride = cm->mi_params.mi_stride;
  const int row_base_mi = (int)mi_row | (int)scale_vert;
  const int col_base_mi = (int)mi_col | (int)scale_horz;
  MB_MODE_INFO **const mi_row_base = cm->mi_params.mi_grid_base +
                                     (ptrdiff_t)row_base_mi * mi_stride +
                                     col_base_mi;
  const ptrdiff_t mi_step = (ptrdiff_t)mi_stride << scale_vert;
  uint8_t *const plane0_buf = plane_ptr[0].dst.buf;
  uint8_t *const v_buf = joint_filter_chroma ? plane_ptr[1].dst.buf : NULL;

  for (int base_y = 0; base_y < y_range; base_y += 4) {
    const int group_n = AOMMIN(4, y_range - base_y);
    uint32_t all[4] = { 0, 0, 0, 0 };
    uint32_t m6[4] = { 0, 0, 0, 0 };
    int min_h0 = kTxLpfInfo[TX_64X64].high_px;

    scan_vert_chroma_line(mi_row_base + (ptrdiff_t)base_y * mi_step,
                          (int)scale_horz, mi_col, x_range, uv_tx_tbl, &all[0],
                          &m6[0], &min_h0);
    const ptrdiff_t row_off = (ptrdiff_t)base_y * MI_SIZE * dst_stride;
#if defined(__GNUC__)
    {
      MB_MODE_INFO **next_mi = NULL;
      int next_w = 0;
      ptrdiff_t next_off = 0;
      if (base_y + 4 < y_range) {
        next_mi = mi_row_base + (ptrdiff_t)(base_y + 4) * mi_step;
        next_w = x_range;
        next_off = row_off + 4 * MI_SIZE * (ptrdiff_t)dst_stride;
      } else if ((int)(mi_col >> scale_horz) + x_range < plane_mi_cols) {
        next_mi = mi_row_base + MAX_MIB_SIZE;
        next_w = AOMMIN(x_range,
                        plane_mi_cols - (int)(mi_col >> scale_horz) - x_range);
        next_off = (ptrdiff_t)x_range * MI_SIZE;
      }
      if (next_w > 0) {
        const uint8_t *const u0 = plane0_buf + next_off;
        const uint8_t *const v0 = v_buf != NULL ? (v_buf + next_off) : NULL;
#if defined(__clang__)
// Short stride-2 prefetch loop; vectorization/unrolling bloats code size.
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (int px = 0; px < next_w; px += 2) {
          if (px < 8) {
            const ptrdiff_t ro = ((ptrdiff_t)px << 1) * dst_stride;
            const uint8_t *const up = u0 + ro;
            __builtin_prefetch(up, 0, 1);
            if (next_w > 16) __builtin_prefetch(up + 64, 0, 1);
            if (v0 != NULL) {
              const uint8_t *const vp = v0 + ro;
              __builtin_prefetch(vp, 0, 1);
              if (next_w > 16) __builtin_prefetch(vp + 64, 0, 1);
            }
          }
          const MB_MODE_INFO *const m = next_mi[(ptrdiff_t)px << scale_horz];
          if (m != NULL) __builtin_prefetch(m);
        }
      }
    }
#endif

    if (group_n == 4 && min_h0 >= 16) {
      if (all[0] != 0) {
        if (joint_filter_chroma) {
          dispatch_vert_chroma_joint_quad_only(
              plane0_buf + row_off, v_buf + row_off, dst_stride, all[0], m6[0],
              mblim, lim, hev_thr);
        } else {
          dispatch_vert_chroma_single_quad_only(plane0_buf + row_off,
                                                dst_stride, all[0], m6[0],
                                                mblim, lim, hev_thr);
        }
      }
      continue;
    }

    if (group_n >= 2) {
      if (min_h0 >= 8) {
        all[1] = all[0];
        m6[1] = m6[0];
      } else {
        scan_vert_chroma_line(mi_row_base + (ptrdiff_t)(base_y + 1) * mi_step,
                              (int)scale_horz, mi_col, x_range, uv_tx_tbl,
                              &all[1], &m6[1], NULL);
      }
    }
    if (group_n >= 3) {
      int min_h2 = kTxLpfInfo[TX_64X64].high_px;
      scan_vert_chroma_line(mi_row_base + (ptrdiff_t)(base_y + 2) * mi_step,
                            (int)scale_horz, mi_col, x_range, uv_tx_tbl,
                            &all[2], &m6[2], &min_h2);
      if (group_n == 4) {
        if (min_h2 >= 8) {
          all[3] = all[2];
          m6[3] = m6[2];
        } else {
          scan_vert_chroma_line(mi_row_base + (ptrdiff_t)(base_y + 3) * mi_step,
                                (int)scale_horz, mi_col, x_range, uv_tx_tbl,
                                &all[3], &m6[3], NULL);
        }
      }
    }

    if (joint_filter_chroma) {
      dispatch_vert_chroma_joint_group(plane0_buf + row_off, v_buf + row_off,
                                       dst_stride, all, m6, mblim, lim,
                                       hev_thr);
    } else {
      dispatch_vert_chroma_single_group(plane0_buf + row_off, dst_stride, all,
                                        m6, mblim, lim, hev_thr);
    }
  }
}
#endif  // CONFIG_AV1_ENCODER

void av1_filter_block_plane_vert_opt(
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const MACROBLOCKD_PLANE *const plane_ptr, const uint32_t mi_row,
    const uint32_t mi_col, AV1_DEBLOCKING_PARAMETERS *params_buf,
    TX_SIZE *tx_buf, bool check_params, int num_mis_in_lpf_unit_height_log2) {
  uint8_t *const dst_ptr = plane_ptr->dst.buf;
  const int dst_stride = plane_ptr->dst.stride;
  // Ensure that mi_cols/mi_rows are calculated based on frame dimension aligned
  // to MI_SIZE.
  const int plane_mi_cols =
      CEIL_POWER_OF_TWO(plane_ptr->dst.width, MI_SIZE_LOG2);
  const int plane_mi_rows =
      CEIL_POWER_OF_TWO(plane_ptr->dst.height, MI_SIZE_LOG2);
  // Whenever 'pipeline_lpf_mt_with_enc' is enabled, height of the unit to
  // filter (i.e., y_range) is calculated based on the size of the superblock
  // used.
  const int y_range = AOMMIN((int)(plane_mi_rows - mi_row),
                             (1 << num_mis_in_lpf_unit_height_log2));
  // Width of the unit to filter (i.e., x_range) should always be calculated
  // based on maximum superblock size as this function is called for mi_col = 0,
  // MAX_MIB_SIZE, 2 * MAX_MIB_SIZE etc.
  const int x_range = AOMMIN((int)(plane_mi_cols - mi_col), MAX_MIB_SIZE);
#if CONFIG_AV1_ENCODER
  if (is_fast_intra_uniform(cm, xd) &&
      (cm->lf.filter_level[0] || cm->lf.filter_level[1])) {
    filter_block_plane_vert_intra_fast(cm, plane_ptr, mi_row, mi_col,
                                       plane_mi_cols, y_range, x_range);
    return;
  }
#endif
  const ptrdiff_t mode_step = 1;
  for (int y = 0; y < y_range; y++) {
    const uint32_t curr_y = mi_row + y;
    const uint32_t x_start = mi_col;
    const uint32_t x_end = mi_col + x_range;
    int min_block_height = block_size_high[BLOCK_128X128];
    set_lpf_parameters_for_line_luma(
        params_buf, tx_buf, cm, xd, VERT_EDGE, x_start, curr_y, plane_ptr,
        x_end, mode_step, check_params, &min_block_height);

    AV1_DEBLOCKING_PARAMETERS *params = params_buf;
    TX_SIZE *tx_size = tx_buf;
    USE_FILTER_TYPE use_filter_type = USE_SINGLE;

    uint8_t *p = dst_ptr + y * MI_SIZE * dst_stride;

    // If we are on a row which is a multiple of 4, and the minimum height is
    // 16 pixels, then the current and right 3 cols must contain the same
    // prediction block. This is because dim 16 can only happen every unit of
    // 4 mi's.
    int num_lines = 1;
    if ((y & 3) == 0 && (y + 3) < y_range && min_block_height >= 16) {
      num_lines = 4;
    } else if ((y + 1) < y_range && min_block_height >= 8) {
      num_lines = 2;
    }
    if (check_params && num_lines > 1) {
      num_lines =
          lpf_lines_match_luma(params_buf, tx_buf, cm, xd, VERT_EDGE, x_start,
                               curr_y, plane_ptr, x_end, mode_step, num_lines);
    }
    if (num_lines == 4) {
      use_filter_type = USE_QUAD;
      y += 3;
    } else if (num_lines >= 2) {
      use_filter_type = USE_DUAL;
      y += 1;
    }

    for (int x = 0; x < x_range;) {
      if (*tx_size == TX_INVALID) {
        params->filter_length = 0;
        *tx_size = TX_4X4;
      }

      filter_vert(p, dst_stride, params, cm->seq_params, use_filter_type);

      // advance the destination pointer
      const uint32_t advance_units = tx_size_wide_unit[*tx_size];
      x += advance_units;
      p += advance_units * MI_SIZE;
      params += advance_units;
      tx_size += advance_units;
    }
  }
}

void av1_filter_block_plane_vert_opt_chroma(
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const MACROBLOCKD_PLANE *const plane_ptr, const uint32_t mi_row,
    const uint32_t mi_col, AV1_DEBLOCKING_PARAMETERS *params_buf,
    TX_SIZE *tx_buf, int plane, bool joint_filter_chroma,
    int num_mis_in_lpf_unit_height_log2) {
  const uint32_t scale_horz = plane_ptr->subsampling_x;
  const uint32_t scale_vert = plane_ptr->subsampling_y;
  const int dst_stride = plane_ptr->dst.stride;
  // Ensure that mi_cols/mi_rows are calculated based on frame dimension aligned
  // to MI_SIZE.
  const int mi_cols =
      ((plane_ptr->dst.width << scale_horz) + MI_SIZE - 1) >> MI_SIZE_LOG2;
  const int mi_rows =
      ((plane_ptr->dst.height << scale_vert) + MI_SIZE - 1) >> MI_SIZE_LOG2;
  const int plane_mi_rows = ROUND_POWER_OF_TWO(mi_rows, scale_vert);
  const int plane_mi_cols = ROUND_POWER_OF_TWO(mi_cols, scale_horz);
  const int y_range =
      AOMMIN((int)(plane_mi_rows - (mi_row >> scale_vert)),
             ((1 << num_mis_in_lpf_unit_height_log2) >> scale_vert));
  const int x_range = AOMMIN((int)(plane_mi_cols - (mi_col >> scale_horz)),
                             (MAX_MIB_SIZE >> scale_horz));
#if CONFIG_AV1_ENCODER
  if (is_fast_intra_uniform(cm, xd) &&
      (!joint_filter_chroma
           ? (plane == AOM_PLANE_U ? cm->lf.filter_level_u
                                   : cm->lf.filter_level_v) != 0
           : (cm->lf.filter_level_u != 0 &&
              cm->lf.filter_level_u == cm->lf.filter_level_v &&
              cm->lf_info.lvl[AOM_PLANE_U][0][VERT_EDGE][INTRA_FRAME][0] ==
                  cm->lf_info
                      .lvl[AOM_PLANE_V][0][VERT_EDGE][INTRA_FRAME][0]))) {
    filter_block_plane_vert_chroma_intra_fast(
        cm, plane_ptr, mi_row, mi_col, plane, joint_filter_chroma,
        plane_mi_cols, y_range, x_range, scale_horz, scale_vert);
    return;
  }
#endif
  const ptrdiff_t mode_step = (ptrdiff_t)1 << scale_horz;

  for (int y = 0; y < y_range; y++) {
    const uint32_t curr_y = mi_row + (y << scale_vert);
    const uint32_t x_start = mi_col + (0 << scale_horz);
    const uint32_t x_end = mi_col + (x_range << scale_horz);
    int min_height = tx_size_high[TX_64X64];
    set_lpf_parameters_for_line_chroma(params_buf, tx_buf, cm, xd, VERT_EDGE,
                                       x_start, curr_y, plane_ptr, x_end,
                                       mode_step, scale_horz, scale_vert,
                                       &min_height, plane, joint_filter_chroma);

    AV1_DEBLOCKING_PARAMETERS *params = params_buf;
    TX_SIZE *tx_size = tx_buf;
    int use_filter_type = USE_SINGLE;
    int y_inc = 0;

    if ((y & 3) == 0 && (y + 3) < y_range && min_height >= 16) {
      // If we are on a row which is a multiple of 4, and the minimum height is
      // 16 pixels, then the current and below 3 rows must contain the same tx
      // block. This is because dim 16 can only happen every unit of 4 mi's.
      use_filter_type = USE_QUAD;
      y_inc = 3;
    } else if (y % 2 == 0 && (y + 1) < y_range && min_height >= 8) {
      // If we are on an even row, and the minimum height is 8 pixels, then the
      // current and below rows must contain the same tx block. This is because
      // dim 4 can only happen every unit of 2**0, and 8 every unit of 2**1,
      // etc.
      use_filter_type = USE_DUAL;
      y_inc = 1;
    }

    for (int x = 0; x < x_range;) {
      // inner loop always filter vertical edges in a MI block. If MI size
      // is 8x8, it will filter the vertical edge aligned with a 8x8 block.
      // If 4x4 transform is used, it will then filter the internal edge
      //  aligned with a 4x4 block
      if (*tx_size == TX_INVALID) {
        params->filter_length = 0;
        *tx_size = TX_4X4;
      }

      const int offset = y * MI_SIZE * dst_stride + x * MI_SIZE;
      if (joint_filter_chroma) {
        uint8_t *u_dst = plane_ptr[0].dst.buf + offset;
        uint8_t *v_dst = plane_ptr[1].dst.buf + offset;
        filter_vert_chroma(u_dst, v_dst, dst_stride, params, cm->seq_params,
                           use_filter_type);
      } else {
        uint8_t *dst_ptr = plane_ptr->dst.buf + offset;
        filter_vert(dst_ptr, dst_stride, params, cm->seq_params,
                    use_filter_type);
      }

      // advance the destination pointer
      const uint32_t advance_units = tx_size_wide_unit[*tx_size];
      x += advance_units;
      params += advance_units;
      tx_size += advance_units;
    }
    y += y_inc;
  }
}

static inline void filter_horz(uint8_t *dst, int dst_stride,
                               const AV1_DEBLOCKING_PARAMETERS *params,
                               const SequenceHeader *seq_params,
                               USE_FILTER_TYPE use_filter_type) {
  const loop_filter_thresh *limits = params->lfthr;
#if CONFIG_AV1_HIGHBITDEPTH
  const int use_highbitdepth = seq_params->use_highbitdepth;
  const aom_bit_depth_t bit_depth = seq_params->bit_depth;
  if (use_highbitdepth) {
    uint16_t *dst_shortptr = CONVERT_TO_SHORTPTR(dst);
    if (use_filter_type == USE_QUAD) {
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_horizontal_4_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          aom_highbd_lpf_horizontal_4_dual(
              dst_shortptr + (2 * MI_SIZE), dst_stride, limits->mblim,
              limits->lim, limits->hev_thr, limits->mblim, limits->lim,
              limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_horizontal_6_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          aom_highbd_lpf_horizontal_6_dual(
              dst_shortptr + (2 * MI_SIZE), dst_stride, limits->mblim,
              limits->lim, limits->hev_thr, limits->mblim, limits->lim,
              limits->hev_thr, bit_depth);
          break;
        // apply 8-tap filtering
        case 8:
          aom_highbd_lpf_horizontal_8_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          aom_highbd_lpf_horizontal_8_dual(
              dst_shortptr + (2 * MI_SIZE), dst_stride, limits->mblim,
              limits->lim, limits->hev_thr, limits->mblim, limits->lim,
              limits->hev_thr, bit_depth);
          break;
        // apply 14-tap filtering
        case 14:
          aom_highbd_lpf_horizontal_14_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          aom_highbd_lpf_horizontal_14_dual(
              dst_shortptr + (2 * MI_SIZE), dst_stride, limits->mblim,
              limits->lim, limits->hev_thr, limits->mblim, limits->lim,
              limits->hev_thr, bit_depth);
          break;
        // no filtering
        default: break;
      }
    } else if (use_filter_type == USE_DUAL) {
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_horizontal_4_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_horizontal_6_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          break;
        // apply 8-tap filtering
        case 8:
          aom_highbd_lpf_horizontal_8_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          break;
        // apply 14-tap filtering
        case 14:
          aom_highbd_lpf_horizontal_14_dual(
              dst_shortptr, dst_stride, limits->mblim, limits->lim,
              limits->hev_thr, limits->mblim, limits->lim, limits->hev_thr,
              bit_depth);
          break;
        // no filtering
        default: break;
      }
    } else {
      assert(use_filter_type == USE_SINGLE);
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_horizontal_4(dst_shortptr, dst_stride, limits->mblim,
                                      limits->lim, limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_horizontal_6(dst_shortptr, dst_stride, limits->mblim,
                                      limits->lim, limits->hev_thr, bit_depth);
          break;
        // apply 8-tap filtering
        case 8:
          aom_highbd_lpf_horizontal_8(dst_shortptr, dst_stride, limits->mblim,
                                      limits->lim, limits->hev_thr, bit_depth);
          break;
        // apply 14-tap filtering
        case 14:
          aom_highbd_lpf_horizontal_14(dst_shortptr, dst_stride, limits->mblim,
                                       limits->lim, limits->hev_thr, bit_depth);
          break;
        // no filtering
        default: break;
      }
    }
    return;
  }
#endif  // CONFIG_AV1_HIGHBITDEPTH
  if (use_filter_type == USE_QUAD) {
    // Only one set of loop filter parameters (mblim, lim and hev_thr) is
    // passed as argument to quad loop filter because quad loop filter is
    // called for those cases where all the 4 set of loop filter parameters
    // are equal.
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_horizontal_4_quad(dst, dst_stride, limits->mblim, limits->lim,
                                  limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_horizontal_6_quad(dst, dst_stride, limits->mblim, limits->lim,
                                  limits->hev_thr);
        break;
      // apply 8-tap filtering
      case 8:
        aom_lpf_horizontal_8_quad(dst, dst_stride, limits->mblim, limits->lim,
                                  limits->hev_thr);
        break;
      // apply 14-tap filtering
      case 14:
        aom_lpf_horizontal_14_quad(dst, dst_stride, limits->mblim, limits->lim,
                                   limits->hev_thr);
        break;
      // no filtering
      default: break;
    }
  } else if (use_filter_type == USE_DUAL) {
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_horizontal_4_dual(dst, dst_stride, limits->mblim, limits->lim,
                                  limits->hev_thr, limits->mblim, limits->lim,
                                  limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_horizontal_6_dual(dst, dst_stride, limits->mblim, limits->lim,
                                  limits->hev_thr, limits->mblim, limits->lim,
                                  limits->hev_thr);
        break;
      // apply 8-tap filtering
      case 8:
        aom_lpf_horizontal_8_dual(dst, dst_stride, limits->mblim, limits->lim,
                                  limits->hev_thr, limits->mblim, limits->lim,
                                  limits->hev_thr);
        break;
      // apply 14-tap filtering
      case 14:
        aom_lpf_horizontal_14_dual(dst, dst_stride, limits->mblim, limits->lim,
                                   limits->hev_thr, limits->mblim, limits->lim,
                                   limits->hev_thr);
        break;
      // no filtering
      default: break;
    }
  } else {
    assert(use_filter_type == USE_SINGLE);
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_horizontal_4(dst, dst_stride, limits->mblim, limits->lim,
                             limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_horizontal_6(dst, dst_stride, limits->mblim, limits->lim,
                             limits->hev_thr);
        break;
      // apply 8-tap filtering
      case 8:
        aom_lpf_horizontal_8(dst, dst_stride, limits->mblim, limits->lim,
                             limits->hev_thr);
        break;
      // apply 14-tap filtering
      case 14:
        aom_lpf_horizontal_14(dst, dst_stride, limits->mblim, limits->lim,
                              limits->hev_thr);
        break;
      // no filtering
      default: break;
    }
  }
#if !CONFIG_AV1_HIGHBITDEPTH
  (void)seq_params;
#endif  // !CONFIG_AV1_HIGHBITDEPTH
}

static inline void filter_horz_chroma(uint8_t *u_dst, uint8_t *v_dst,
                                      int dst_stride,
                                      const AV1_DEBLOCKING_PARAMETERS *params,
                                      const SequenceHeader *seq_params,
                                      USE_FILTER_TYPE use_filter_type) {
  const loop_filter_thresh *u_limits = params->lfthr;
  const loop_filter_thresh *v_limits = params->lfthr;
#if CONFIG_AV1_HIGHBITDEPTH
  const int use_highbitdepth = seq_params->use_highbitdepth;
  const aom_bit_depth_t bit_depth = seq_params->bit_depth;
  if (use_highbitdepth) {
    uint16_t *u_dst_shortptr = CONVERT_TO_SHORTPTR(u_dst);
    uint16_t *v_dst_shortptr = CONVERT_TO_SHORTPTR(v_dst);
    if (use_filter_type == USE_QUAD) {
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_horizontal_4_dual(
              u_dst_shortptr, dst_stride, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_4_dual(
              u_dst_shortptr + (2 * MI_SIZE), dst_stride, u_limits->mblim,
              u_limits->lim, u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_4_dual(
              v_dst_shortptr, dst_stride, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_4_dual(
              v_dst_shortptr + (2 * MI_SIZE), dst_stride, v_limits->mblim,
              v_limits->lim, v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_horizontal_6_dual(
              u_dst_shortptr, dst_stride, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_6_dual(
              u_dst_shortptr + (2 * MI_SIZE), dst_stride, u_limits->mblim,
              u_limits->lim, u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_6_dual(
              v_dst_shortptr, dst_stride, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_6_dual(
              v_dst_shortptr + (2 * MI_SIZE), dst_stride, v_limits->mblim,
              v_limits->lim, v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          break;
        case 8:
        case 14: assert(0);
        // no filtering
        default: break;
      }
    } else if (use_filter_type == USE_DUAL) {
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_horizontal_4_dual(
              u_dst_shortptr, dst_stride, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_4_dual(
              v_dst_shortptr, dst_stride, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_horizontal_6_dual(
              u_dst_shortptr, dst_stride, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, u_limits->mblim, u_limits->lim,
              u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_6_dual(
              v_dst_shortptr, dst_stride, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, v_limits->mblim, v_limits->lim,
              v_limits->hev_thr, bit_depth);
          break;
        case 8:
        case 14: assert(0);
        // no filtering
        default: break;
      }
    } else {
      assert(use_filter_type == USE_SINGLE);
      switch (params->filter_length) {
        // apply 4-tap filtering
        case 4:
          aom_highbd_lpf_horizontal_4(u_dst_shortptr, dst_stride,
                                      u_limits->mblim, u_limits->lim,
                                      u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_4(v_dst_shortptr, dst_stride,
                                      v_limits->mblim, v_limits->lim,
                                      v_limits->hev_thr, bit_depth);
          break;
        case 6:  // apply 6-tap filter for chroma plane only
          aom_highbd_lpf_horizontal_6(u_dst_shortptr, dst_stride,
                                      u_limits->mblim, u_limits->lim,
                                      u_limits->hev_thr, bit_depth);
          aom_highbd_lpf_horizontal_6(v_dst_shortptr, dst_stride,
                                      v_limits->mblim, v_limits->lim,
                                      v_limits->hev_thr, bit_depth);
          break;
        case 8:
        case 14: assert(0); break;
        // no filtering
        default: break;
      }
    }
    return;
  }
#endif  // CONFIG_AV1_HIGHBITDEPTH
  if (use_filter_type == USE_QUAD) {
    // Only one set of loop filter parameters (mblim, lim and hev_thr) is
    // passed as argument to quad loop filter because quad loop filter is
    // called for those cases where all the 4 set of loop filter parameters
    // are equal.
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_horizontal_4_quad(u_dst, dst_stride, u_limits->mblim,
                                  u_limits->lim, u_limits->hev_thr);
        aom_lpf_horizontal_4_quad(v_dst, dst_stride, v_limits->mblim,
                                  v_limits->lim, v_limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_horizontal_6_quad(u_dst, dst_stride, u_limits->mblim,
                                  u_limits->lim, u_limits->hev_thr);
        aom_lpf_horizontal_6_quad(v_dst, dst_stride, v_limits->mblim,
                                  v_limits->lim, v_limits->hev_thr);
        break;
      case 8:
      case 14: assert(0);
      // no filtering
      default: break;
    }
  } else if (use_filter_type == USE_DUAL) {
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_horizontal_4_dual(u_dst, dst_stride, u_limits->mblim,
                                  u_limits->lim, u_limits->hev_thr,
                                  u_limits->mblim, u_limits->lim,
                                  u_limits->hev_thr);
        aom_lpf_horizontal_4_dual(v_dst, dst_stride, v_limits->mblim,
                                  v_limits->lim, v_limits->hev_thr,
                                  v_limits->mblim, v_limits->lim,
                                  v_limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_horizontal_6_dual(u_dst, dst_stride, u_limits->mblim,
                                  u_limits->lim, u_limits->hev_thr,
                                  u_limits->mblim, u_limits->lim,
                                  u_limits->hev_thr);
        aom_lpf_horizontal_6_dual(v_dst, dst_stride, v_limits->mblim,
                                  v_limits->lim, v_limits->hev_thr,
                                  v_limits->mblim, v_limits->lim,
                                  v_limits->hev_thr);
        break;
      case 8:
      case 14: assert(0);
      // no filtering
      default: break;
    }
  } else {
    assert(use_filter_type == USE_SINGLE);
    switch (params->filter_length) {
      // apply 4-tap filtering
      case 4:
        aom_lpf_horizontal_4(u_dst, dst_stride, u_limits->mblim, u_limits->lim,
                             u_limits->hev_thr);
        aom_lpf_horizontal_4(v_dst, dst_stride, v_limits->mblim, v_limits->lim,
                             u_limits->hev_thr);
        break;
      case 6:  // apply 6-tap filter for chroma plane only
        aom_lpf_horizontal_6(u_dst, dst_stride, u_limits->mblim, u_limits->lim,
                             u_limits->hev_thr);
        aom_lpf_horizontal_6(v_dst, dst_stride, v_limits->mblim, v_limits->lim,
                             v_limits->hev_thr);
        break;
      case 8:
      case 14: assert(0); break;
      // no filtering
      default: break;
    }
  }
#if !CONFIG_AV1_HIGHBITDEPTH
  (void)seq_params;
#endif  // !CONFIG_AV1_HIGHBITDEPTH
}

void av1_filter_block_plane_horz(const AV1_COMMON *const cm,
                                 const MACROBLOCKD *const xd, const int plane,
                                 const MACROBLOCKD_PLANE *const plane_ptr,
                                 const uint32_t mi_row, const uint32_t mi_col) {
  const uint32_t scale_horz = plane_ptr->subsampling_x;
  const uint32_t scale_vert = plane_ptr->subsampling_y;
  uint8_t *const dst_ptr = plane_ptr->dst.buf;
  const int dst_stride = plane_ptr->dst.stride;
  const int plane_mi_rows =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_rows, scale_vert);
  const int plane_mi_cols =
      ROUND_POWER_OF_TWO(cm->mi_params.mi_cols, scale_horz);
  const int y_range = AOMMIN((int)(plane_mi_rows - (mi_row >> scale_vert)),
                             (MAX_MIB_SIZE >> scale_vert));
  const int x_range = AOMMIN((int)(plane_mi_cols - (mi_col >> scale_horz)),
                             (MAX_MIB_SIZE >> scale_horz));
  for (int x = 0; x < x_range; x++) {
    uint8_t *p = dst_ptr + x * MI_SIZE;
    for (int y = 0; y < y_range;) {
      // inner loop always filter vertical edges in a MI block. If MI size
      // is 8x8, it will first filter the vertical edge aligned with a 8x8
      // block. If 4x4 transform is used, it will then filter the internal
      // edge aligned with a 4x4 block
      const uint32_t curr_x = ((mi_col * MI_SIZE) >> scale_horz) + x * MI_SIZE;
      const uint32_t curr_y = ((mi_row * MI_SIZE) >> scale_vert) + y * MI_SIZE;
      uint32_t advance_units;
      TX_SIZE tx_size;
      AV1_DEBLOCKING_PARAMETERS params;
      memset(&params, 0, sizeof(params));

      tx_size = set_lpf_parameters(
          &params, (cm->mi_params.mi_stride << scale_vert), cm, xd, HORZ_EDGE,
          curr_x, curr_y, plane, plane_ptr);
      if (tx_size == TX_INVALID) {
        params.filter_length = 0;
        tx_size = TX_4X4;
      }

      filter_horz(p, dst_stride, &params, cm->seq_params, USE_SINGLE);

      // advance the destination pointer
      advance_units = tx_size_high_unit[tx_size];
      y += advance_units;
      p += advance_units * dst_stride * MI_SIZE;
    }
  }
}

#if CONFIG_AV1_ENCODER
static AOM_FORCE_INLINE void scan_horz_luma_line(
    MB_MODE_INFO *const *const mi_col_ptr, int mi_stride, uint32_t mi_row,
    int y_range, uint32_t *const all_out, uint32_t *const m8_out,
    uint32_t *const m14_out, int *const min_bw_out) {
  uint32_t all = 0, m8 = 0, m14 = 0;
  int min_block_width = kBlockLpfInfo[BLOCK_128X128].px_wide;
  uint8_t pv_flen = 4;
  int y = 0;

  if (mi_row > 0) {
    const MB_MODE_INFO *const mi_prev = mi_col_ptr[-mi_stride];
    assert(mi_prev);
    assert(mi_prev->tx_size < TX_SIZES_ALL);
    assert((unsigned)mi_prev->bsize < BLOCK_SIZES_ALL);
    pv_flen = kTxLpfInfo[mi_prev->tx_size].horz_flen_luma;
    min_block_width = kBlockLpfInfo[mi_prev->bsize].px_wide;
  }

  while (y < y_range) {
    const MB_MODE_INFO *const mbmi = mi_col_ptr[(ptrdiff_t)y * mi_stride];
    assert(mbmi);
    const BLOCK_SIZE bsize = mbmi->bsize;
    const TX_SIZE ts = mbmi->tx_size;
    assert((unsigned)bsize < BLOCK_SIZES_ALL);
    assert(ts < TX_SIZES_ALL);
    const TxLpfInfo tx_info = kTxLpfInfo[ts];
    const BlockLpfInfo blk_info = kBlockLpfInfo[bsize];
    const int txh_mi = tx_info.high_unit;
    const int bh_mi = blk_info.mi_high;
    // Handle partial/subimage start offsets that may be < bh_mi aligned.
    const int rem_bh =
        (y == 0) ? (bh_mi - (int)(mi_row & (uint32_t)(bh_mi - 1))) : bh_mi;
    const int blk_end = AOMMIN(y + rem_bh, y_range);
    const uint8_t self_flen = tx_info.horz_flen_luma;
    min_block_width = AOMMIN(min_block_width, (int)blk_info.px_wide);

    if (y > 0 || mi_row > 0) {
      assert((unsigned)y < MAX_MIB_SIZE);
      const uint8_t flen = AOMMIN(self_flen, pv_flen);
      const uint32_t bit = 1u << (unsigned)y;
      all |= bit;
      if (flen == 8) m8 |= bit;
      if (flen == 14) m14 |= bit;
    }
    y += txh_mi;

    if (y < blk_end) {
      uint32_t inner_bits = 0;
#if defined(__clang__)
// Short runtime-bounded mask loop; vector setup and unrolling increase size.
#pragma clang loop vectorize(disable) unroll(disable)
#endif
      do {
        assert((unsigned)y < MAX_MIB_SIZE);
        inner_bits |= 1u << (unsigned)y;
        y += txh_mi;
      } while (y < blk_end);
      all |= inner_bits;
      if (self_flen == 8) m8 |= inner_bits;
      if (self_flen == 14) m14 |= inner_bits;
    }
    pv_flen = self_flen;
  }

  *all_out = all;
  *m8_out = m8;
  *m14_out = m14;
  if (min_bw_out != NULL) *min_bw_out = min_block_width;
}

static AOM_FORCE_INLINE void filter_horz_luma_single(
    uint8_t *const ep, int dst_stride, uint32_t bit, uint32_t m8, uint32_t m14,
    const uint8_t *const mblim, const uint8_t *const lim,
    const uint8_t *const hev_thr) {
  if (m8 & bit) {
    aom_lpf_horizontal_8(ep, dst_stride, mblim, lim, hev_thr);
  } else if (m14 & bit) {
    aom_lpf_horizontal_14(ep, dst_stride, mblim, lim, hev_thr);
  } else {
    aom_lpf_horizontal_4(ep, dst_stride, mblim, lim, hev_thr);
  }
}

static AOM_FORCE_INLINE void dispatch_horz_luma_quad_only(
    uint8_t *const col_p, int dst_stride, uint32_t all, uint32_t m8,
    uint32_t m14, const uint8_t *const mblim, const uint8_t *const lim,
    const uint8_t *const hev_thr) {
  assert(all != 0);
  do {
    const int b = lpf_ctz32(all);
    all &= all - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    uint8_t *const ep = col_p + ((ptrdiff_t)b << MI_SIZE_LOG2) * dst_stride;
    if (m8 & bit) {
      aom_lpf_horizontal_8_quad(ep, dst_stride, mblim, lim, hev_thr);
    } else if (m14 & bit) {
      aom_lpf_horizontal_14_quad(ep, dst_stride, mblim, lim, hev_thr);
    } else {
      aom_lpf_horizontal_4_quad(ep, dst_stride, mblim, lim, hev_thr);
    }
  } while (all != 0);
}

static AOM_FORCE_INLINE void dispatch_horz_luma_group(
    uint8_t *const col_p, int dst_stride, const uint32_t all[4],
    const uint32_t m8[4], const uint32_t m14[4], const uint8_t *const mblim,
    const uint8_t *const lim, const uint8_t *const hev_thr) {
  uint32_t any = all[0] | all[1] | all[2] | all[3];
  if (any == 0) return;

  const uint32_t m4_0 = all[0] ^ m8[0] ^ m14[0];
  const uint32_t m4_1 = all[1] ^ m8[1] ^ m14[1];
  const uint32_t m4_2 = all[2] ^ m8[2] ^ m14[2];
  const uint32_t m4_3 = all[3] ^ m8[3] ^ m14[3];

  const uint32_t q4 = m4_0 & m4_1 & m4_2 & m4_3;
  const uint32_t q8 = m8[0] & m8[1] & m8[2] & m8[3];
  const uint32_t q14 = m14[0] & m14[1] & m14[2] & m14[3];
  const uint32_t quad_any = q4 | q8 | q14;

  const uint32_t d4_01 = m4_0 & m4_1;
  const uint32_t d8_01 = m8[0] & m8[1];
  const uint32_t d14_01 = m14[0] & m14[1];
  const uint32_t dual01_any = d4_01 | d8_01 | d14_01;

  const uint32_t d4_23 = m4_2 & m4_3;
  const uint32_t d8_23 = m8[2] & m8[3];
  const uint32_t d14_23 = m14[2] & m14[3];
  const uint32_t dual23_any = d4_23 | d8_23 | d14_23;

  do {
    const int b = lpf_ctz32(any);
    any &= any - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    uint8_t *const ep0 = col_p + ((ptrdiff_t)b << MI_SIZE_LOG2) * dst_stride;

    if (quad_any & bit) {
      if (q4 & bit) {
        aom_lpf_horizontal_4_quad(ep0, dst_stride, mblim, lim, hev_thr);
      } else if (q8 & bit) {
        aom_lpf_horizontal_8_quad(ep0, dst_stride, mblim, lim, hev_thr);
      } else {
        aom_lpf_horizontal_14_quad(ep0, dst_stride, mblim, lim, hev_thr);
      }
      continue;
    }

    if (dual01_any & bit) {
      if (d4_01 & bit) {
        aom_lpf_horizontal_4_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      } else if (d8_01 & bit) {
        aom_lpf_horizontal_8_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      } else {
        aom_lpf_horizontal_14_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                   lim, hev_thr);
      }
    } else {
      if (all[0] & bit) {
        filter_horz_luma_single(ep0, dst_stride, bit, m8[0], m14[0], mblim, lim,
                                hev_thr);
      }
      if (all[1] & bit) {
        filter_horz_luma_single(ep0 + MI_SIZE, dst_stride, bit, m8[1], m14[1],
                                mblim, lim, hev_thr);
      }
    }

    uint8_t *const ep2 = ep0 + 2 * MI_SIZE;
    if (dual23_any & bit) {
      if (d4_23 & bit) {
        aom_lpf_horizontal_4_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      } else if (d8_23 & bit) {
        aom_lpf_horizontal_8_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      } else {
        aom_lpf_horizontal_14_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                   lim, hev_thr);
      }
    } else {
      if (all[2] & bit) {
        filter_horz_luma_single(ep2, dst_stride, bit, m8[2], m14[2], mblim, lim,
                                hev_thr);
      }
      if (all[3] & bit) {
        filter_horz_luma_single(ep2 + MI_SIZE, dst_stride, bit, m8[3], m14[3],
                                mblim, lim, hev_thr);
      }
    }
  } while (any != 0);
}

static AOM_FORCE_INLINE void scan_horz_chroma_line(
    MB_MODE_INFO *const *const mi_col_ptr, int mi_stride, int scale_vert,
    uint32_t mi_row, int y_range, const uint8_t *const uv_tx_tbl,
    uint32_t *const all_out, uint32_t *const m6_out, int *const min_w_out) {
  uint32_t all = 0, m6 = 0;
  int min_width = kTxLpfInfo[TX_64X64].wide_px;
  uint8_t pv_flen = 4;
  const ptrdiff_t y_step_mi = (ptrdiff_t)mi_stride << scale_vert;

  if (mi_row > 0) {
    const MB_MODE_INFO *const mi_prev = mi_col_ptr[-y_step_mi];
    assert(mi_prev);
    assert((unsigned)mi_prev->bsize < BLOCK_SIZES_ALL);
    const TX_SIZE pv_ts = (TX_SIZE)uv_tx_tbl[mi_prev->bsize];
    assert(pv_ts < TX_SIZES_ALL);
    const TxLpfInfo pv_info = kTxLpfInfo[pv_ts];
    pv_flen = pv_info.horz_flen_chroma;
    min_width = pv_info.wide_px;
  }

  for (int y = 0; y < y_range;) {
    const MB_MODE_INFO *const mbmi =
        mi_col_ptr[((ptrdiff_t)y << scale_vert) * mi_stride];
    assert(mbmi);
    assert((unsigned)mbmi->bsize < BLOCK_SIZES_ALL);
    const TX_SIZE ts = (TX_SIZE)uv_tx_tbl[mbmi->bsize];
    assert(ts < TX_SIZES_ALL);
    const TxLpfInfo tx_info = kTxLpfInfo[ts];
    const uint8_t self_flen = tx_info.horz_flen_chroma;
    min_width = AOMMIN(min_width, (int)tx_info.wide_px);

    if (y > 0 || mi_row > 0) {
      assert((unsigned)y < MAX_MIB_SIZE);
      const uint32_t bit = 1u << (unsigned)y;
      all |= bit;
      if (AOMMIN(self_flen, pv_flen) == 6) m6 |= bit;
    }
    pv_flen = self_flen;
    y += tx_info.high_unit;
  }

  *all_out = all;
  *m6_out = m6;
  if (min_w_out != NULL) *min_w_out = min_width;
}

static AOM_FORCE_INLINE void dispatch_horz_chroma_joint_quad_only(
    uint8_t *const u_col_p, uint8_t *const v_col_p, int dst_stride,
    uint32_t all, uint32_t m6, const uint8_t *const mblim,
    const uint8_t *const lim, const uint8_t *const hev_thr) {
  assert(all != 0);
  do {
    const int b = lpf_ctz32(all);
    all &= all - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    const ptrdiff_t y_off = ((ptrdiff_t)b << MI_SIZE_LOG2) * dst_stride;
    uint8_t *const u_ep = u_col_p + y_off;
    uint8_t *const v_ep = v_col_p + y_off;
    if (m6 & bit) {
      aom_lpf_horizontal_6_quad(u_ep, dst_stride, mblim, lim, hev_thr);
      aom_lpf_horizontal_6_quad(v_ep, dst_stride, mblim, lim, hev_thr);
    } else {
      aom_lpf_horizontal_4_quad(u_ep, dst_stride, mblim, lim, hev_thr);
      aom_lpf_horizontal_4_quad(v_ep, dst_stride, mblim, lim, hev_thr);
    }
  } while (all != 0);
}

static AOM_FORCE_INLINE void dispatch_horz_chroma_joint_group(
    uint8_t *const u_col_p, uint8_t *const v_col_p, int dst_stride,
    const uint32_t all[4], const uint32_t m6[4], const uint8_t *const mblim,
    const uint8_t *const lim, const uint8_t *const hev_thr) {
  uint32_t any = all[0] | all[1] | all[2] | all[3];
  if (any == 0) return;

  const uint32_t m4_0 = all[0] ^ m6[0];
  const uint32_t m4_1 = all[1] ^ m6[1];
  const uint32_t m4_2 = all[2] ^ m6[2];
  const uint32_t m4_3 = all[3] ^ m6[3];

  const uint32_t q4 = m4_0 & m4_1 & m4_2 & m4_3;
  const uint32_t q6 = m6[0] & m6[1] & m6[2] & m6[3];
  const uint32_t quad_any = q4 | q6;

  const uint32_t d4_01 = m4_0 & m4_1;
  const uint32_t d6_01 = m6[0] & m6[1];
  const uint32_t dual01_any = d4_01 | d6_01;

  const uint32_t d4_23 = m4_2 & m4_3;
  const uint32_t d6_23 = m6[2] & m6[3];
  const uint32_t dual23_any = d4_23 | d6_23;

  do {
    const int b = lpf_ctz32(any);
    any &= any - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    const ptrdiff_t y_off = ((ptrdiff_t)b << MI_SIZE_LOG2) * dst_stride;
    uint8_t *const u_ep0 = u_col_p + y_off;
    uint8_t *const v_ep0 = v_col_p + y_off;

    if (quad_any & bit) {
      if (q4 & bit) {
        aom_lpf_horizontal_4_quad(u_ep0, dst_stride, mblim, lim, hev_thr);
        aom_lpf_horizontal_4_quad(v_ep0, dst_stride, mblim, lim, hev_thr);
      } else {
        aom_lpf_horizontal_6_quad(u_ep0, dst_stride, mblim, lim, hev_thr);
        aom_lpf_horizontal_6_quad(v_ep0, dst_stride, mblim, lim, hev_thr);
      }
      continue;
    }

    if (dual01_any & bit) {
      if (d4_01 & bit) {
        aom_lpf_horizontal_4_dual(u_ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
        aom_lpf_horizontal_4_dual(v_ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      } else {
        aom_lpf_horizontal_6_dual(u_ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
        aom_lpf_horizontal_6_dual(v_ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      }
    } else {
      if (all[0] & bit) {
        if (m6[0] & bit) {
          aom_lpf_horizontal_6(u_ep0, dst_stride, mblim, lim, hev_thr);
          aom_lpf_horizontal_6(v_ep0, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_horizontal_4(u_ep0, dst_stride, mblim, lim, hev_thr);
          aom_lpf_horizontal_4(v_ep0, dst_stride, mblim, lim, hev_thr);
        }
      }
      if (all[1] & bit) {
        uint8_t *const u_ep1 = u_ep0 + MI_SIZE;
        uint8_t *const v_ep1 = v_ep0 + MI_SIZE;
        if (m6[1] & bit) {
          aom_lpf_horizontal_6(u_ep1, dst_stride, mblim, lim, hev_thr);
          aom_lpf_horizontal_6(v_ep1, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_horizontal_4(u_ep1, dst_stride, mblim, lim, hev_thr);
          aom_lpf_horizontal_4(v_ep1, dst_stride, mblim, lim, hev_thr);
        }
      }
    }

    uint8_t *const u_ep2 = u_ep0 + 2 * MI_SIZE;
    uint8_t *const v_ep2 = v_ep0 + 2 * MI_SIZE;
    if (dual23_any & bit) {
      if (d4_23 & bit) {
        aom_lpf_horizontal_4_dual(u_ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
        aom_lpf_horizontal_4_dual(v_ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      } else {
        aom_lpf_horizontal_6_dual(u_ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
        aom_lpf_horizontal_6_dual(v_ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      }
    } else {
      if (all[2] & bit) {
        if (m6[2] & bit) {
          aom_lpf_horizontal_6(u_ep2, dst_stride, mblim, lim, hev_thr);
          aom_lpf_horizontal_6(v_ep2, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_horizontal_4(u_ep2, dst_stride, mblim, lim, hev_thr);
          aom_lpf_horizontal_4(v_ep2, dst_stride, mblim, lim, hev_thr);
        }
      }
      if (all[3] & bit) {
        uint8_t *const u_ep3 = u_ep2 + MI_SIZE;
        uint8_t *const v_ep3 = v_ep2 + MI_SIZE;
        if (m6[3] & bit) {
          aom_lpf_horizontal_6(u_ep3, dst_stride, mblim, lim, hev_thr);
          aom_lpf_horizontal_6(v_ep3, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_horizontal_4(u_ep3, dst_stride, mblim, lim, hev_thr);
          aom_lpf_horizontal_4(v_ep3, dst_stride, mblim, lim, hev_thr);
        }
      }
    }
  } while (any != 0);
}

// Keep split-level / single-plane chroma dispatch out of the hot joint path.
static AOM_NOINLINE void dispatch_horz_chroma_single_quad_only(
    uint8_t *const col_p, int dst_stride, uint32_t all, uint32_t m6,
    const uint8_t *const mblim, const uint8_t *const lim,
    const uint8_t *const hev_thr) {
  assert(all != 0);
  do {
    const int b = lpf_ctz32(all);
    all &= all - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    uint8_t *const ep = col_p + ((ptrdiff_t)b << MI_SIZE_LOG2) * dst_stride;
    if (m6 & bit) {
      aom_lpf_horizontal_6_quad(ep, dst_stride, mblim, lim, hev_thr);
    } else {
      aom_lpf_horizontal_4_quad(ep, dst_stride, mblim, lim, hev_thr);
    }
  } while (all != 0);
}

// Keep split-level / single-plane chroma dispatch out of the hot joint path.
static AOM_NOINLINE void dispatch_horz_chroma_single_group(
    uint8_t *const col_p, int dst_stride, const uint32_t all[4],
    const uint32_t m6[4], const uint8_t *const mblim, const uint8_t *const lim,
    const uint8_t *const hev_thr) {
  uint32_t any = all[0] | all[1] | all[2] | all[3];
  if (any == 0) return;

  const uint32_t m4_0 = all[0] ^ m6[0];
  const uint32_t m4_1 = all[1] ^ m6[1];
  const uint32_t m4_2 = all[2] ^ m6[2];
  const uint32_t m4_3 = all[3] ^ m6[3];

  const uint32_t q4 = m4_0 & m4_1 & m4_2 & m4_3;
  const uint32_t q6 = m6[0] & m6[1] & m6[2] & m6[3];
  const uint32_t quad_any = q4 | q6;

  const uint32_t d4_01 = m4_0 & m4_1;
  const uint32_t d6_01 = m6[0] & m6[1];
  const uint32_t dual01_any = d4_01 | d6_01;

  const uint32_t d4_23 = m4_2 & m4_3;
  const uint32_t d6_23 = m6[2] & m6[3];
  const uint32_t dual23_any = d4_23 | d6_23;

  do {
    const int b = lpf_ctz32(any);
    any &= any - 1u;
    const uint32_t bit = 1u << (unsigned)b;
    uint8_t *const ep0 = col_p + ((ptrdiff_t)b << MI_SIZE_LOG2) * dst_stride;

    if (quad_any & bit) {
      if (q4 & bit) {
        aom_lpf_horizontal_4_quad(ep0, dst_stride, mblim, lim, hev_thr);
      } else {
        aom_lpf_horizontal_6_quad(ep0, dst_stride, mblim, lim, hev_thr);
      }
      continue;
    }

    if (dual01_any & bit) {
      if (d4_01 & bit) {
        aom_lpf_horizontal_4_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      } else {
        aom_lpf_horizontal_6_dual(ep0, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      }
    } else {
      if (all[0] & bit) {
        if (m6[0] & bit) {
          aom_lpf_horizontal_6(ep0, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_horizontal_4(ep0, dst_stride, mblim, lim, hev_thr);
        }
      }
      if (all[1] & bit) {
        uint8_t *const ep1 = ep0 + MI_SIZE;
        if (m6[1] & bit) {
          aom_lpf_horizontal_6(ep1, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_horizontal_4(ep1, dst_stride, mblim, lim, hev_thr);
        }
      }
    }

    uint8_t *const ep2 = ep0 + 2 * MI_SIZE;
    if (dual23_any & bit) {
      if (d4_23 & bit) {
        aom_lpf_horizontal_4_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      } else {
        aom_lpf_horizontal_6_dual(ep2, dst_stride, mblim, lim, hev_thr, mblim,
                                  lim, hev_thr);
      }
    } else {
      if (all[2] & bit) {
        if (m6[2] & bit) {
          aom_lpf_horizontal_6(ep2, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_horizontal_4(ep2, dst_stride, mblim, lim, hev_thr);
        }
      }
      if (all[3] & bit) {
        uint8_t *const ep3 = ep2 + MI_SIZE;
        if (m6[3] & bit) {
          aom_lpf_horizontal_6(ep3, dst_stride, mblim, lim, hev_thr);
        } else {
          aom_lpf_horizontal_4(ep3, dst_stride, mblim, lim, hev_thr);
        }
      }
    }
  } while (any != 0);
}

// Keep the uniform intra fast path out-of-line so generic/inter callers keep
// their compact stack frame and instruction footprint.
static AOM_NOINLINE void filter_block_plane_horz_intra_fast(
    const AV1_COMMON *const cm, const MACROBLOCKD_PLANE *const plane_ptr,
    uint32_t mi_row, uint32_t mi_col, int y_range, int x_range) {
  const uint8_t level =
      cm->lf_info.lvl[AOM_PLANE_Y][0][HORZ_EDGE][INTRA_FRAME][0];
  if (level == 0) return;
  assert(y_range <= MAX_MIB_SIZE);

  assert(level <= MAX_LOOP_FILTER);
  const loop_filter_thresh *const limits = cm->lf_info.lfthr + level;
  const uint8_t *const mblim = limits->mblim;
  const uint8_t *const lim = limits->lim;
  const uint8_t *const hev_thr = limits->hev_thr;
  uint8_t *const dst_ptr = plane_ptr->dst.buf;
  const int dst_stride = plane_ptr->dst.stride;
  const int mi_stride = cm->mi_params.mi_stride;
  MB_MODE_INFO **const mi_row_base =
      cm->mi_params.mi_grid_base + (ptrdiff_t)mi_row * mi_stride + mi_col;

  for (int base_x = 0; base_x < x_range; base_x += 4) {
    const int group_n = AOMMIN(4, x_range - base_x);
    uint32_t all[4] = { 0, 0, 0, 0 };
    uint32_t m8[4] = { 0, 0, 0, 0 };
    uint32_t m14[4] = { 0, 0, 0, 0 };
    int min_bw0 = kBlockLpfInfo[BLOCK_128X128].px_wide;

    scan_horz_luma_line(mi_row_base + base_x, mi_stride, mi_row, y_range,
                        &all[0], &m8[0], &m14[0], &min_bw0);
    uint8_t *const col_p = dst_ptr + (ptrdiff_t)base_x * MI_SIZE;

    if (group_n == 4 && min_bw0 >= 16) {
      if (all[0] != 0) {
        dispatch_horz_luma_quad_only(col_p, dst_stride, all[0], m8[0], m14[0],
                                     mblim, lim, hev_thr);
      }
      continue;
    }

    if (group_n >= 2) {
      if (min_bw0 >= 8) {
        all[1] = all[0];
        m8[1] = m8[0];
        m14[1] = m14[0];
      } else {
        scan_horz_luma_line(mi_row_base + base_x + 1, mi_stride, mi_row,
                            y_range, &all[1], &m8[1], &m14[1], NULL);
      }
    }
    if (group_n >= 3) {
      int min_bw2 = kBlockLpfInfo[BLOCK_128X128].px_wide;
      scan_horz_luma_line(mi_row_base + base_x + 2, mi_stride, mi_row, y_range,
                          &all[2], &m8[2], &m14[2], &min_bw2);
      if (group_n == 4) {
        if (min_bw2 >= 8) {
          all[3] = all[2];
          m8[3] = m8[2];
          m14[3] = m14[2];
        } else {
          scan_horz_luma_line(mi_row_base + base_x + 3, mi_stride, mi_row,
                              y_range, &all[3], &m8[3], &m14[3], NULL);
        }
      }
    }

    dispatch_horz_luma_group(col_p, dst_stride, all, m8, m14, mblim, lim,
                             hev_thr);
  }
}

static AOM_NOINLINE void filter_block_plane_horz_chroma_intra_fast(
    const AV1_COMMON *const cm, const MACROBLOCKD_PLANE *const plane_ptr,
    uint32_t mi_row, uint32_t mi_col, int plane, bool joint_filter_chroma,
    int y_range, int x_range, uint32_t scale_horz, uint32_t scale_vert) {
  assert(plane == AOM_PLANE_U || plane == AOM_PLANE_V);
  const uint8_t level =
      (plane == AOM_PLANE_U)
          ? cm->lf_info.lvl[AOM_PLANE_U][0][HORZ_EDGE][INTRA_FRAME][0]
          : cm->lf_info.lvl[AOM_PLANE_V][0][HORZ_EDGE][INTRA_FRAME][0];
  if (level == 0) return;
  assert(y_range <= MAX_MIB_SIZE);

  assert(level <= MAX_LOOP_FILTER);
  const loop_filter_thresh *const limits = cm->lf_info.lfthr + level;
  const uint8_t *const mblim = limits->mblim;
  const uint8_t *const lim = limits->lim;
  const uint8_t *const hev_thr = limits->hev_thr;
  assert(scale_horz < 2 && scale_vert < 2);
  const uint8_t *const uv_tx_tbl = kMaxUvTxSize[scale_horz][scale_vert];
  const int dst_stride = plane_ptr->dst.stride;
  const int mi_stride = cm->mi_params.mi_stride;
  const int row_base_mi = (int)mi_row | (int)scale_vert;
  const int col_base_mi = (int)mi_col | (int)scale_horz;
  MB_MODE_INFO **const mi_row_base =
      cm->mi_params.mi_grid_base + (ptrdiff_t)row_base_mi * mi_stride;

  for (int base_x = 0; base_x < x_range; base_x += 4) {
    const int group_n = AOMMIN(4, x_range - base_x);
    uint32_t all[4] = { 0, 0, 0, 0 };
    uint32_t m6[4] = { 0, 0, 0, 0 };
    int min_w0 = kTxLpfInfo[TX_64X64].wide_px;

    scan_horz_chroma_line(
        mi_row_base + col_base_mi + ((ptrdiff_t)base_x << scale_horz),
        mi_stride, (int)scale_vert, mi_row, y_range, uv_tx_tbl, &all[0], &m6[0],
        &min_w0);
    const ptrdiff_t col_off = (ptrdiff_t)base_x * MI_SIZE;

    if (group_n == 4 && min_w0 >= 16) {
      if (all[0] != 0) {
        if (joint_filter_chroma) {
          dispatch_horz_chroma_joint_quad_only(
              plane_ptr[0].dst.buf + col_off, plane_ptr[1].dst.buf + col_off,
              dst_stride, all[0], m6[0], mblim, lim, hev_thr);
        } else {
          dispatch_horz_chroma_single_quad_only(plane_ptr->dst.buf + col_off,
                                                dst_stride, all[0], m6[0],
                                                mblim, lim, hev_thr);
        }
      }
      continue;
    }

    if (group_n >= 2) {
      if (min_w0 >= 8) {
        all[1] = all[0];
        m6[1] = m6[0];
      } else {
        scan_horz_chroma_line(
            mi_row_base + col_base_mi + ((ptrdiff_t)(base_x + 1) << scale_horz),
            mi_stride, (int)scale_vert, mi_row, y_range, uv_tx_tbl, &all[1],
            &m6[1], NULL);
      }
    }
    if (group_n >= 3) {
      int min_w2 = kTxLpfInfo[TX_64X64].wide_px;
      scan_horz_chroma_line(
          mi_row_base + col_base_mi + ((ptrdiff_t)(base_x + 2) << scale_horz),
          mi_stride, (int)scale_vert, mi_row, y_range, uv_tx_tbl, &all[2],
          &m6[2], &min_w2);
      if (group_n == 4) {
        if (min_w2 >= 8) {
          all[3] = all[2];
          m6[3] = m6[2];
        } else {
          scan_horz_chroma_line(mi_row_base + col_base_mi +
                                    ((ptrdiff_t)(base_x + 3) << scale_horz),
                                mi_stride, (int)scale_vert, mi_row, y_range,
                                uv_tx_tbl, &all[3], &m6[3], NULL);
        }
      }
    }

    if (joint_filter_chroma) {
      dispatch_horz_chroma_joint_group(
          plane_ptr[0].dst.buf + col_off, plane_ptr[1].dst.buf + col_off,
          dst_stride, all, m6, mblim, lim, hev_thr);
    } else {
      dispatch_horz_chroma_single_group(plane_ptr->dst.buf + col_off,
                                        dst_stride, all, m6, mblim, lim,
                                        hev_thr);
    }
  }
}
#endif  // CONFIG_AV1_ENCODER

void av1_filter_block_plane_horz_opt(
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const MACROBLOCKD_PLANE *const plane_ptr, const uint32_t mi_row,
    const uint32_t mi_col, AV1_DEBLOCKING_PARAMETERS *params_buf,
    TX_SIZE *tx_buf, bool check_params, int num_mis_in_lpf_unit_height_log2) {
  uint8_t *const dst_ptr = plane_ptr->dst.buf;
  const int dst_stride = plane_ptr->dst.stride;
  // Ensure that mi_cols/mi_rows are calculated based on frame dimension aligned
  // to MI_SIZE.
  const int plane_mi_cols =
      CEIL_POWER_OF_TWO(plane_ptr->dst.width, MI_SIZE_LOG2);
  const int plane_mi_rows =
      CEIL_POWER_OF_TWO(plane_ptr->dst.height, MI_SIZE_LOG2);
  const int y_range = AOMMIN((int)(plane_mi_rows - mi_row),
                             (1 << num_mis_in_lpf_unit_height_log2));
  const int x_range = AOMMIN((int)(plane_mi_cols - mi_col), MAX_MIB_SIZE);
#if CONFIG_AV1_ENCODER
  if (is_fast_intra_uniform(cm, xd) &&
      (cm->lf.filter_level[0] || cm->lf.filter_level[1])) {
    filter_block_plane_horz_intra_fast(cm, plane_ptr, mi_row, mi_col, y_range,
                                       x_range);
    return;
  }
#endif
  const ptrdiff_t mode_step = cm->mi_params.mi_stride;
  for (int x = 0; x < x_range; x++) {
    const uint32_t curr_x = mi_col + x;
    const uint32_t y_start = mi_row;
    const uint32_t y_end = mi_row + y_range;
    int min_block_width = block_size_high[BLOCK_128X128];
    set_lpf_parameters_for_line_luma(params_buf, tx_buf, cm, xd, HORZ_EDGE,
                                     curr_x, y_start, plane_ptr, y_end,
                                     mode_step, check_params, &min_block_width);

    AV1_DEBLOCKING_PARAMETERS *params = params_buf;
    TX_SIZE *tx_size = tx_buf;
    USE_FILTER_TYPE filter_type = USE_SINGLE;

    uint8_t *p = dst_ptr + x * MI_SIZE;

    // If we are on a col which is a multiple of 4, and the minimum width is
    // 16 pixels, then the current and right 3 cols must contain the same
    // prediction block. This is because dim 16 can only happen every unit of
    // 4 mi's.
    int num_lines = 1;
    if ((x & 3) == 0 && (x + 3) < x_range && min_block_width >= 16) {
      num_lines = 4;
    } else if ((x + 1) < x_range && min_block_width >= 8) {
      num_lines = 2;
    }
    if (check_params && num_lines > 1) {
      num_lines =
          lpf_lines_match_luma(params_buf, tx_buf, cm, xd, HORZ_EDGE, curr_x,
                               y_start, plane_ptr, y_end, mode_step, num_lines);
    }
    if (num_lines == 4) {
      filter_type = USE_QUAD;
      x += 3;
    } else if (num_lines >= 2) {
      filter_type = USE_DUAL;
      x += 1;
    }

    for (int y = 0; y < y_range;) {
      if (*tx_size == TX_INVALID) {
        params->filter_length = 0;
        *tx_size = TX_4X4;
      }

      filter_horz(p, dst_stride, params, cm->seq_params, filter_type);

      // advance the destination pointer
      const uint32_t advance_units = tx_size_high_unit[*tx_size];
      y += advance_units;
      p += advance_units * dst_stride * MI_SIZE;
      params += advance_units;
      tx_size += advance_units;
    }
  }
}

void av1_filter_block_plane_horz_opt_chroma(
    const AV1_COMMON *const cm, const MACROBLOCKD *const xd,
    const MACROBLOCKD_PLANE *const plane_ptr, const uint32_t mi_row,
    const uint32_t mi_col, AV1_DEBLOCKING_PARAMETERS *params_buf,
    TX_SIZE *tx_buf, int plane, bool joint_filter_chroma,
    int num_mis_in_lpf_unit_height_log2) {
  const uint32_t scale_horz = plane_ptr->subsampling_x;
  const uint32_t scale_vert = plane_ptr->subsampling_y;
  const int dst_stride = plane_ptr->dst.stride;
  // Ensure that mi_cols/mi_rows are calculated based on frame dimension aligned
  // to MI_SIZE.
  const int mi_cols =
      ((plane_ptr->dst.width << scale_horz) + MI_SIZE - 1) >> MI_SIZE_LOG2;
  const int mi_rows =
      ((plane_ptr->dst.height << scale_vert) + MI_SIZE - 1) >> MI_SIZE_LOG2;
  const int plane_mi_rows = ROUND_POWER_OF_TWO(mi_rows, scale_vert);
  const int plane_mi_cols = ROUND_POWER_OF_TWO(mi_cols, scale_horz);
  const int y_range =
      AOMMIN((int)(plane_mi_rows - (mi_row >> scale_vert)),
             ((1 << num_mis_in_lpf_unit_height_log2) >> scale_vert));
  const int x_range = AOMMIN((int)(plane_mi_cols - (mi_col >> scale_horz)),
                             (MAX_MIB_SIZE >> scale_horz));
#if CONFIG_AV1_ENCODER
  if (is_fast_intra_uniform(cm, xd) &&
      (!joint_filter_chroma
           ? (plane == AOM_PLANE_U ? cm->lf.filter_level_u
                                   : cm->lf.filter_level_v) != 0
           : (cm->lf.filter_level_u != 0 &&
              cm->lf.filter_level_u == cm->lf.filter_level_v &&
              cm->lf_info.lvl[AOM_PLANE_U][0][HORZ_EDGE][INTRA_FRAME][0] ==
                  cm->lf_info
                      .lvl[AOM_PLANE_V][0][HORZ_EDGE][INTRA_FRAME][0]))) {
    filter_block_plane_horz_chroma_intra_fast(
        cm, plane_ptr, mi_row, mi_col, plane, joint_filter_chroma, y_range,
        x_range, scale_horz, scale_vert);
    return;
  }
#endif
  const ptrdiff_t mode_step = cm->mi_params.mi_stride << scale_vert;
  for (int x = 0; x < x_range; x++) {
    const uint32_t y_start = mi_row + (0 << scale_vert);
    const uint32_t curr_x = mi_col + (x << scale_horz);
    const uint32_t y_end = mi_row + (y_range << scale_vert);
    int min_width = tx_size_wide[TX_64X64];
    set_lpf_parameters_for_line_chroma(params_buf, tx_buf, cm, xd, HORZ_EDGE,
                                       curr_x, y_start, plane_ptr, y_end,
                                       mode_step, scale_horz, scale_vert,
                                       &min_width, plane, joint_filter_chroma);

    AV1_DEBLOCKING_PARAMETERS *params = params_buf;
    TX_SIZE *tx_size = tx_buf;
    USE_FILTER_TYPE use_filter_type = USE_SINGLE;
    int x_inc = 0;

    if ((x & 3) == 0 && (x + 3) < x_range && min_width >= 16) {
      // If we are on a col which is a multiple of 4, and the minimum width is
      // 16 pixels, then the current and right 3 cols must contain the same tx
      // block. This is because dim 16 can only happen every unit of 4 mi's.
      use_filter_type = USE_QUAD;
      x_inc = 3;
    } else if (x % 2 == 0 && (x + 1) < x_range && min_width >= 8) {
      // If we are on an even col, and the minimum width is 8 pixels, then the
      // current and left cols must contain the same tx block. This is because
      // dim 4 can only happen every unit of 2**0, and 8 every unit of 2**1,
      // etc.
      use_filter_type = USE_DUAL;
      x_inc = 1;
    }

    for (int y = 0; y < y_range;) {
      // inner loop always filter vertical edges in a MI block. If MI size
      // is 8x8, it will filter the vertical edge aligned with a 8x8 block.
      // If 4x4 transform is used, it will then filter the internal
      // edge aligned with a 4x4 block
      if (*tx_size == TX_INVALID) {
        params->filter_length = 0;
        *tx_size = TX_4X4;
      }

      const int offset = y * MI_SIZE * dst_stride + x * MI_SIZE;
      if (joint_filter_chroma) {
        uint8_t *u_dst = plane_ptr[0].dst.buf + offset;
        uint8_t *v_dst = plane_ptr[1].dst.buf + offset;
        filter_horz_chroma(u_dst, v_dst, dst_stride, params, cm->seq_params,
                           use_filter_type);
      } else {
        uint8_t *dst_ptr = plane_ptr->dst.buf + offset;
        filter_horz(dst_ptr, dst_stride, params, cm->seq_params,
                    use_filter_type);
      }

      // advance the destination pointer
      const int advance_units = tx_size_high_unit[*tx_size];
      y += advance_units;
      params += advance_units;
      tx_size += advance_units;
    }
    x += x_inc;
  }
}
