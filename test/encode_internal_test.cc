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

#include <algorithm>
#include <climits>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom/aom_encoder.h"
#include "aom/aom_image.h"
#include "aom/aomcx.h"
#if CONFIG_AV1_DECODER
#include "aom/aom_decoder.h"
#include "aom/aomdx.h"
#endif
#include "aom_dsp/aom_dsp_common.h"
#include "aom_mem/aom_mem.h"
#include "aom_ports/mem.h"
#include "aom_scale/yv12config.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/blockd.h"
#include "av1/common/common_data.h"
#include "av1/common/enums.h"
#include "av1/common/reconintra.h"
#include "av1/encoder/allintra_vis.h"
#include "av1/encoder/aq_cyclicrefresh.h"
#include "av1/encoder/block.h"
#include "av1/encoder/context_tree.h"
#include "av1/encoder/encodeframe.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/encoder_utils.h"
#include "av1/encoder/intra_mode_search.h"
#include "av1/encoder/ratectrl.h"
#include "test/acm_random.h"

namespace {

TEST(EncodeInternal, Buganizer558446054) {
  av1_init_intra_predictors();

  MACROBLOCKD xd = {};
  YV12_BUFFER_CONFIG cur_buf = {};
  xd.cur_buf = &cur_buf;
  MB_MODE_INFO mbmi = {};
  mbmi.bsize = BLOCK_8X8;
  mbmi.partition = PARTITION_NONE;
  mbmi.mode = D45_PRED;
  MB_MODE_INFO *mbmi_ptr = &mbmi;
  xd.mi = &mbmi_ptr;
  xd.bd = 8;
  xd.left_available = 1;
  xd.up_available = 1;
  xd.tile.mi_row_end = 100;
  xd.tile.mi_col_end = 100;
  // Set mb_to_bottom_edge and mb_to_right_edge such that
  // yd + txhpx < 0 and xr < 0:
  // yd + txhpx = (mb_to_bottom_edge >> 3) + hpx - y = -16 + 8 - 0 = -8 < 0
  // xr = (mb_to_right_edge >> 3) + wpx - x - txwpx = -5 + 8 - 0 - 4 = -1 < 0
  // xr + txwpx = 3 > 0 (so n_top_px = 3).
  xd.mb_to_bottom_edge = -16 * 8;
  xd.mb_to_right_edge = -5 * 8;

  uint8_t ref_buf[64 * 64];
  memset(ref_buf, 200, sizeof(ref_buf));
  uint8_t dst_buf[64 * 64] = { 0 };
  av1_predict_intra_block(&xd, BLOCK_64X64, /*enable_intra_edge_filter=*/0,
                          /*wpx=*/8, /*hpx=*/8, TX_4X4, D45_PRED,
                          /*angle_delta=*/0, /*use_palette=*/0,
                          FILTER_INTRA_MODES, ref_buf + 64 * 8 + 8, 64, dst_buf,
                          64, /*col_off=*/0, /*row_off=*/0, /*plane=*/0);
  // In Debug builds (-UNDEBUG), reverting clamp() triggers:
  //   Assertion `n_left_px >= 0' failed.
  // In Release builds (-DNDEBUG), reverting clamp() causes n_topright_px < 0
  // (-4 < 0), skipping top-right extension of above_row[3]=200 into
  // above_row[4..7] and leaving dst_buf[3] == 127 instead of 200.
  ASSERT_EQ(dst_buf[3], 200);
}

// Every 4x4 block takes the value of its 16x16 block, also in the partial 16x16
// blocks at the right and bottom frame edges.
TEST(EncodeInternal, SetActiveMapFillsAll4x4Blocks) {
  // mi_rows and mi_cols.
  constexpr int kSizes[][2] = { { 34, 50 }, { 36, 50 }, { 34, 52 }, { 36, 52 },
                                { 2, 50 },  { 34, 2 },  { 2, 2 } };
  constexpr uint8_t kGuard = 0xee;
  libaom_test::ACMRandom rnd(libaom_test::ACMRandom::DeterministicSeed());
  std::unique_ptr<AV1_COMP> cpi_test(new AV1_COMP());
  CommonModeInfoParams *const mi_params = &cpi_test->common.mi_params;

  for (const auto &size : kSizes) {
    const int mi_rows = size[0];
    const int mi_cols = size[1];
    SCOPED_TRACE(testing::Message() << mi_rows << "x" << mi_cols);
    const int rows = ROUND_POWER_OF_TWO(mi_rows, 2);
    const int cols = ROUND_POWER_OF_TWO(mi_cols, 2);
    mi_params->mi_rows = mi_rows;
    mi_params->mi_cols = mi_cols;
    mi_params->mb_rows = rows;
    mi_params->mb_cols = cols;

    std::vector<uint8_t> map_16x16(rows * cols);
    int num_inactive = 0;
    for (auto &active : map_16x16) {
      active = rnd.Rand8() & 1;
      num_inactive += !active;
    }

    const size_t map_size = mi_rows * mi_cols;
    std::vector<uint8_t> map_4x4(map_size + mi_cols, kGuard);
    cpi_test->active_map.map = map_4x4.data();
    ASSERT_EQ(av1_set_active_map(cpi_test.get(), map_16x16.data(), rows, cols),
              0);

    for (int r = 0; r < mi_rows; ++r) {
      for (int c = 0; c < mi_cols; ++c) {
        const int expected = map_16x16[(r >> 2) * cols + (c >> 2)]
                                 ? AM_SEGMENT_ID_ACTIVE
                                 : AM_SEGMENT_ID_INACTIVE;
        ASSERT_EQ(map_4x4[r * mi_cols + c], expected)
            << "row " << r << " column " << c;
      }
    }
    for (size_t i = map_size; i < map_4x4.size(); ++i) {
      ASSERT_EQ(map_4x4[i], kGuard) << "write past the end of the map";
    }
    EXPECT_EQ(
        cpi_test->rc.percent_blocks_inactive,
        std::max(num_inactive * 100 / (rows * cols), num_inactive ? 1 : 0));
  }
}

TEST(EncodeInternal, Buganizer558463892_558589747) {
  std::unique_ptr<AV1_COMP> cpi_test(new AV1_COMP());
  struct aom_internal_error_info error = {};
  if (setjmp(error.jmp)) FAIL();
  error.setjmp = 1;
  cpi_test->common.error = &error;
  cpi_test->frame_info.mi_rows = 16;
  cpi_test->frame_info.mi_cols = 16;
  av1_init_mb_wiener_var_buffer(cpi_test.get());
  ASSERT_NE(cpi_test->mb_weber_stats, nullptr);
  cpi_test->mb_weber_stats[0].satd = 12345;

  // Increase dimensions to 64x64 MI units: mb_weber_stats must be reallocated.
  cpi_test->frame_info.mi_rows = 64;
  cpi_test->frame_info.mi_cols = 64;
  av1_init_mb_wiener_var_buffer(cpi_test.get());
  EXPECT_EQ(cpi_test->mb_weber_stats[0].satd, 0);
  aom_free(cpi_test->mb_weber_stats);
}

TEST(EncodeInternal, Buganizer558417547) {
  std::unique_ptr<AV1_COMP> cpi_test(new AV1_COMP());
  SequenceHeader seq_params = {};
  seq_params.bit_depth = AOM_BITS_8;
  seq_params.sb_size = BLOCK_64X64;
  cpi_test->common.seq_params = &seq_params;
  cpi_test->common.mi_params.mi_rows = 16;
  cpi_test->common.mi_params.mi_cols = 16;
  cpi_test->common.quant_params.base_qindex = 128;
  cpi_test->common.delta_q_info.delta_q_res = 4;
  cpi_test->frame_info.mi_rows = 16;
  cpi_test->frame_info.mi_cols = 16;
  cpi_test->norm_wiener_variance = 100;
  struct aom_internal_error_info error = {};
  if (setjmp(error.jmp)) FAIL();
  error.setjmp = 1;
  cpi_test->common.error = &error;
  av1_init_mb_wiener_var_buffer(cpi_test.get());
  ASSERT_NE(cpi_test->mb_weber_stats, nullptr);

  // Set large SATD and distortion values exceeding INT32_MAX.
  for (int i = 0; i < 16 * 16; ++i) {
    cpi_test->mb_weber_stats[i].satd = 3000000000LL;
    cpi_test->mb_weber_stats[i].distortion = 3000000000LL;
    cpi_test->mb_weber_stats[i].rec_pix_max = 255;
  }

  // Test out-of-bounds / negative mi_row and mi_col without crashing or SIGFPE.
  int q_neg = av1_get_sbq_perceptual_ai(cpi_test.get(), BLOCK_64X64, -16, -16);
  EXPECT_GE(q_neg, 0);
  int q_oob = av1_get_sbq_perceptual_ai(cpi_test.get(), BLOCK_64X64, 100, 100);
  EXPECT_GE(q_oob, 0);

  aom_free(cpi_test->mb_weber_stats);
}

using AlignedU8Ptr = std::unique_ptr<uint8_t[], decltype(&aom_free)>;

AlignedU8Ptr AllocAlignedU8(size_t count) {
  return AlignedU8Ptr(static_cast<uint8_t *>(aom_memalign(16, count)),
                      &aom_free);
}

#if CONFIG_AV1_HIGHBITDEPTH
using AlignedU16Ptr = std::unique_ptr<uint16_t[], decltype(&aom_free)>;

AlignedU16Ptr AllocAlignedU16(size_t count) {
  return AlignedU16Ptr(
      static_cast<uint16_t *>(aom_memalign(16, count * sizeof(uint16_t))),
      &aom_free);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

int RefHasTopRightInSb(BLOCK_SIZE sb_size, BLOCK_SIZE bsize, int mi_row,
                       int mi_col, PARTITION_TYPE partition) {
  const int bw_unit = mi_size_wide[bsize];
  const int bh_unit = mi_size_high[bsize];
  const int sb_mi_size = mi_size_high[sb_size];
  const int rm = (mi_row & (sb_mi_size - 1)) & -bh_unit;
  if (rm == 0) return 1;
  const int cm = (mi_col & (sb_mi_size - 1)) & -bw_unit;
  if (cm + bw_unit >= sb_mi_size) return 0;

  // Z-order inside SB: walk recursive split bit from coarsest to finest.
  int size = sb_mi_size >> 1;
  while (size >= bw_unit || size >= bh_unit) {
    const int in_bot = (rm & size) != 0;
    const int tr_crosses = ((cm + bw_unit) & size) != 0 && (cm & size) == 0;
    const int tr_at_end = ((cm + bw_unit) & (size - 1)) == 0;
    if (size == bw_unit && size == bh_unit && size > 1 &&
        (partition == PARTITION_VERT_A || partition == PARTITION_VERT_B)) {
      if (in_bot) return 0;
    }
    if (tr_crosses && tr_at_end) {
      // Crossing vertical boundary: top-right is coded iff rm is at a strictly
      // coarser horizontal split.
      return (rm & (size - 1)) == 0;
    }
    if (in_bot && (rm & (size - 1)) == 0) {
      return 1;
    }
    size >>= 1;
  }
  return 0;
}

int RefHasBottomLeftInSb(BLOCK_SIZE sb_size, BLOCK_SIZE bsize, int mi_row,
                         int mi_col, PARTITION_TYPE partition,
                         int bottom_left_count_unit, int row_off, int ss_y) {
  const int bw_unit = mi_size_wide[bsize];
  const int bh_unit = mi_size_high[bsize];
  const int sb_mi_size = mi_size_high[sb_size];
  const int rm = (mi_row & (sb_mi_size - 1)) & -bh_unit;
  const int cm = (mi_col & (sb_mi_size - 1)) & -bw_unit;

  if (cm == 0) {
    const int row_off_in_sb = (rm >> ss_y) + row_off;
    const int sb_height_unit = sb_mi_size >> ss_y;
    return row_off_in_sb + bottom_left_count_unit < sb_height_unit;
  }
  if (rm + bh_unit >= sb_mi_size) return 0;

  // Z-order inside SB: walk split sizes from coarsest to finest.
  int size = sb_mi_size >> 1;
  while (size >= 1) {
    const int in_top = (rm & size) == 0;
    const int in_right = (cm & size) != 0;
    const int bl_crosses_h = ((rm + bh_unit) & size) != 0 && in_top;
    const int bl_crosses_v = in_right && ((cm - 1) & size) == 0;
    if (size == bw_unit && size == bh_unit && size > 1 &&
        (partition == PARTITION_VERT_A || partition == PARTITION_VERT_B) &&
        in_top && in_right) {
      return 1;
    }
    if (bl_crosses_h) return 0;
    if (bl_crosses_v) return 1;
    size >>= 1;
  }
  return 0;
}

int RefHasTopRight(BLOCK_SIZE sb_size, BLOCK_SIZE bsize, int mi_row, int mi_col,
                   int mi_col_end, PARTITION_TYPE partition, TX_SIZE txsz,
                   int row_off, int col_off, int ss_x, int ss_y) {
  const int txw = tx_size_wide_unit[txsz];
  if (mi_col + ((col_off + txw) << ss_x) >= mi_col_end) return 0;
  const int bw_unit = mi_size_wide[bsize];
  const int plane_bw_unit = AOMMAX(bw_unit >> ss_x, 1);
  if (row_off > 0) {
    if (block_size_wide[bsize] > block_size_wide[BLOCK_64X64]) {
      if (row_off == mi_size_high[BLOCK_64X64] >> ss_y &&
          col_off + txw == mi_size_wide[BLOCK_64X64] >> ss_x) {
        return 1;
      }
      const int plane_bw_unit_64 = mi_size_wide[BLOCK_64X64] >> ss_x;
      const int col_off_64 = col_off % plane_bw_unit_64;
      return col_off_64 + txw < plane_bw_unit_64;
    }
    return col_off + txw < plane_bw_unit;
  }
  if (col_off + txw < plane_bw_unit) return 1;
  return RefHasTopRightInSb(sb_size, bsize, mi_row, mi_col, partition);
}

int RefHasBottomLeft(BLOCK_SIZE sb_size, BLOCK_SIZE bsize, int mi_row,
                     int mi_col, int mi_row_end, PARTITION_TYPE partition,
                     TX_SIZE txsz, int row_off, int col_off, int ss_x,
                     int ss_y) {
  const int txh = tx_size_high_unit[txsz];
  if (mi_row + ((row_off + txh) << ss_y) >= mi_row_end) return 0;
  if (block_size_wide[bsize] > block_size_wide[BLOCK_64X64] && col_off > 0) {
    const int plane_bw_unit_64 = mi_size_wide[BLOCK_64X64] >> ss_x;
    const int col_off_64 = col_off % plane_bw_unit_64;
    if (col_off_64 == 0) {
      const int plane_bh_unit_64 = mi_size_high[BLOCK_64X64] >> ss_y;
      const int row_off_64 = row_off % plane_bh_unit_64;
      const int plane_bh_unit =
          AOMMIN(mi_size_high[bsize] >> ss_y, plane_bh_unit_64);
      return row_off_64 + txh < plane_bh_unit;
    }
  }
  if (col_off > 0) return 0;
  const int bh_unit = mi_size_high[bsize];
  const int plane_bh_unit = AOMMAX(bh_unit >> ss_y, 1);
  if (row_off + txh < plane_bh_unit) return 1;
  return RefHasBottomLeftInSb(sb_size, bsize, mi_row, mi_col, partition, txh,
                              row_off, ss_y);
}

int OracleFilterStrength(int bs0, int bs1, int delta, int type) {
  const int d = abs(delta);
  const int blk_wh = bs0 + bs1;
  if (type == 0) {
    if (blk_wh <= 8) return d >= 56;
    if (blk_wh <= 16) return d >= 40;
    if (blk_wh <= 24) return (d >= 8) + (d >= 16) + (d >= 32);
    if (blk_wh <= 32) return (d >= 1) + (d >= 4) + (d >= 32);
    return (d >= 1) * 3;
  }
  if (blk_wh <= 8) return (d >= 40) + (d >= 64);
  if (blk_wh <= 16) return (d >= 20) + (d >= 48);
  if (blk_wh <= 24) return (d >= 4) * 3;
  return (d >= 1) * 3;
}

void OracleFilterEdge(uint8_t *p, int sz, int strength) {
  if (!strength) return;
  static constexpr int kKernel[3][5] = {
    { 0, 4, 8, 4, 0 },
    { 0, 5, 6, 5, 0 },
    { 2, 4, 4, 4, 2 },
  };
  uint8_t edge[129];
  memcpy(edge, p, static_cast<size_t>(sz));
  for (int i = 1; i < sz; ++i) {
    int s = 0;
    for (int j = 0; j < 5; ++j) {
      int k = i - 2 + j;
      if (k < 0) k = 0;
      if (k > sz - 1) k = sz - 1;
      s += edge[k] * kKernel[strength - 1][j];
    }
    p[i] = static_cast<uint8_t>((s + 8) >> 4);
  }
}

void OracleUpsampleEdge(uint8_t *p, int sz) {
  uint8_t in[19];
  in[0] = p[-1];
  in[1] = p[-1];
  for (int i = 0; i < sz; ++i) in[i + 2] = p[i];
  in[sz + 2] = p[sz - 1];
  p[-2] = in[0];
  for (int i = 0; i < sz; ++i) {
    int s = -in[i] + 9 * in[i + 1] + 9 * in[i + 2] - in[i + 3];
    s = (s + 8) >> 4;
    if (s < 0) s = 0;
    if (s > 255) s = 255;
    p[2 * i - 1] = static_cast<uint8_t>(s);
    p[2 * i] = in[i + 2];
  }
}

void OracleDr8x8(uint8_t *dst, int dst_stride, const uint8_t *above_ref,
                 const uint8_t *left_ref, int ref_stride, int p_angle,
                 int enable_filter, int filter_type, int n_top_px,
                 int n_topright_px, int n_left_px, int n_bottomleft_px) {
  uint8_t above_buf[80] = { 0 };
  uint8_t left_buf[80] = { 0 };
  uint8_t *above = above_buf + 16;
  uint8_t *left = left_buf + 16;

  if (n_top_px > 0) {
    const int n_copy = n_top_px + (n_topright_px > 0 ? n_topright_px : 0);
    memcpy(above, above_ref, static_cast<size_t>(n_copy));
    for (int i = n_copy; i < 16; ++i) above[i] = above[n_copy - 1];
  } else {
    memset(above, n_left_px > 0 ? left_ref[0] : 127, 16);
  }
  if (n_left_px > 0) {
    const int n_copy = n_left_px + (n_bottomleft_px > 0 ? n_bottomleft_px : 0);
    for (int i = 0; i < n_copy; ++i) left[i] = left_ref[i * ref_stride];
    for (int i = n_copy; i < 16; ++i) left[i] = left[n_copy - 1];
  } else {
    memset(left, n_top_px > 0 ? above_ref[0] : 129, 16);
  }
  uint8_t tl = 128;
  if (n_top_px > 0 && n_left_px > 0) {
    tl = above_ref[-1];
  } else if (n_top_px > 0) {
    tl = above_ref[0];
  } else if (n_left_px > 0) {
    tl = left_ref[0];
  }
  above[-1] = tl;
  left[-1] = tl;

  int upsample_above = 0;
  int upsample_left = 0;
  if (enable_filter) {
    const int need_above = p_angle < 180;
    const int need_left = p_angle > 90;
    const int need_right = p_angle < 90;
    const int need_bottom = p_angle > 180;
    if (need_above && n_top_px > 0) {
      const int st = OracleFilterStrength(8, 8, p_angle - 90, filter_type);
      OracleFilterEdge(above - 1, n_top_px + 1 + (need_right ? 8 : 0), st);
    }
    if (need_left && n_left_px > 0) {
      const int st = OracleFilterStrength(8, 8, p_angle - 180, filter_type);
      OracleFilterEdge(left - 1, n_left_px + 1 + (need_bottom ? 8 : 0), st);
    }
    if (need_above &&
        av1_use_intra_edge_upsample(8, 8, p_angle - 90, filter_type)) {
      upsample_above = 1;
      OracleUpsampleEdge(above, 8 + (need_right ? 8 : 0));
    }
    if (need_left &&
        av1_use_intra_edge_upsample(8, 8, p_angle - 180, filter_type)) {
      upsample_left = 1;
      OracleUpsampleEdge(left, 8 + (need_bottom ? 8 : 0));
    }
  }

  if (p_angle > 0 && p_angle < 90) {
    const int dx = dr_intra_derivative[p_angle];
    const int max_base = 15 << upsample_above;
    const int frac_bits = 6 - upsample_above;
    const int base_inc = 1 << upsample_above;
    for (int r = 0, x = dx; r < 8; ++r, x += dx) {
      int base = x >> frac_bits;
      const int shift = ((x << upsample_above) & 0x3F) >> 1;
      for (int c = 0; c < 8; ++c, base += base_inc) {
        if (base < max_base) {
          const int v = above[base] * (32 - shift) + above[base + 1] * shift;
          dst[r * dst_stride + c] = static_cast<uint8_t>((v + 16) >> 5);
        } else {
          dst[r * dst_stride + c] = above[max_base];
        }
      }
    }
  } else if (p_angle > 180 && p_angle < 270) {
    const int dy = dr_intra_derivative[270 - p_angle];
    const int max_base = 15 << upsample_left;
    const int frac_bits = 6 - upsample_left;
    const int base_inc = 1 << upsample_left;
    for (int c = 0, y = dy; c < 8; ++c, y += dy) {
      int base = y >> frac_bits;
      const int shift = ((y << upsample_left) & 0x3F) >> 1;
      for (int r = 0; r < 8; ++r, base += base_inc) {
        if (base < max_base) {
          const int v = left[base] * (32 - shift) + left[base + 1] * shift;
          dst[r * dst_stride + c] = static_cast<uint8_t>((v + 16) >> 5);
        } else {
          dst[r * dst_stride + c] = left[max_base];
        }
      }
    }
  } else if (p_angle > 90 && p_angle < 180) {
    const int dx = dr_intra_derivative[180 - p_angle];
    const int dy = dr_intra_derivative[p_angle - 90];
    const int min_bx = -(1 << upsample_above);
    const int frac_x = 6 - upsample_above;
    const int frac_y = 6 - upsample_left;
    for (int r = 0; r < 8; ++r) {
      for (int c = 0; c < 8; ++c) {
        const int x = (c << 6) - (r + 1) * dx;
        const int bx = x >> frac_x;
        if (bx >= min_bx) {
          const int sh = ((x * (1 << upsample_above)) & 0x3F) >> 1;
          const int v = above[bx] * (32 - sh) + above[bx + 1] * sh;
          dst[r * dst_stride + c] = static_cast<uint8_t>((v + 16) >> 5);
        } else {
          const int y = (r << 6) - (c + 1) * dy;
          const int by = y >> frac_y;
          const int sh = ((y * (1 << upsample_left)) & 0x3F) >> 1;
          const int v = left[by] * (32 - sh) + left[by + 1] * sh;
          dst[r * dst_stride + c] = static_cast<uint8_t>((v + 16) >> 5);
        }
      }
    }
  } else {
    ADD_FAILURE() << "Unexpected directional angle: " << p_angle;
  }
}

void OracleFilterIntraLbd(uint8_t *dst, int dst_stride, TX_SIZE tx_size,
                          FILTER_INTRA_MODE fmode, const uint8_t *above_ref,
                          const uint8_t *left_ref, int ref_stride, int n_top_px,
                          int n_left_px) {
  const int txw = tx_size_wide[tx_size];
  const int txh = tx_size_high[tx_size];
  alignas(16) uint8_t above_buf[16 + 64] = {};
  alignas(16) uint8_t left_buf[16 + 64] = {};
  uint8_t *above = above_buf + 16;
  uint8_t *left = left_buf + 16;

  if (n_top_px > 0) {
    memcpy(above, above_ref, static_cast<size_t>(n_top_px));
    for (int i = n_top_px; i < txw; ++i) {
      above[i] = above[n_top_px - 1];
    }
  } else {
    const uint8_t fill = (n_left_px > 0) ? left_ref[0] : 127;
    memset(above, fill, static_cast<size_t>(txw));
  }

  if (n_left_px > 0) {
    for (int i = 0; i < n_left_px; ++i) {
      left[i] = left_ref[i * ref_stride];
    }
    for (int i = n_left_px; i < txh; ++i) {
      left[i] = left[n_left_px - 1];
    }
  } else {
    const uint8_t fill = (n_top_px > 0) ? above_ref[0] : 129;
    memset(left, fill, static_cast<size_t>(txh));
  }

  uint8_t tl = 128;
  if (n_top_px > 0 && n_left_px > 0) {
    tl = above_ref[-1];
  } else if (n_top_px > 0) {
    tl = above_ref[0];
  } else if (n_left_px > 0) {
    tl = left_ref[0];
  }
  above[-1] = tl;
  left[-1] = tl;

  av1_filter_intra_predictor_c(dst, dst_stride, tx_size, above, left,
                               static_cast<int>(fmode));
}

void FillPattern(uint8_t *buf, size_t size, int seed) {
  libaom_test::ACMRandom rnd(seed);
  for (size_t i = 0; i < size; ++i) {
    buf[i] = rnd.Rand8();
  }
}

TEST(EncodeInternal, IntraPredictAlignedVsUnaligned) {
  av1_init_intra_predictors();

  static constexpr TX_SIZE kTxSizes[] = {
    TX_4X4,  TX_4X8, TX_8X8, TX_16X16, TX_32X16,
#if !CONFIG_REALTIME_ONLY || CONFIG_AV1_DECODER
    TX_32X8,
#endif
  };
  static constexpr PREDICTION_MODE kModes[] = {
    V_PRED,    H_PRED,    DC_PRED,     D45_PRED,
    D135_PRED, D203_PRED, SMOOTH_PRED, PAETH_PRED,
  };
  static constexpr int kAlignOffsets[] = { 0, 1, 2, 3, 4, 8, 12 };

  constexpr int kStride = 128;
  AlignedU8Ptr ref_mem = AllocAlignedU8(128 * 128);
  AlignedU8Ptr out_aligned = AllocAlignedU8(64 * 128);
  AlignedU8Ptr aligned_ref = AllocAlignedU8(96 * 128);
  AlignedU8Ptr out_cur = AllocAlignedU8(64 * 128);
  AlignedU8Ptr ref_out = AllocAlignedU8(32 * 128);
  AlignedU8Ptr dst_buf = AllocAlignedU8(64 * 128);
  ASSERT_NE(ref_mem, nullptr);
  ASSERT_NE(out_aligned, nullptr);
  ASSERT_NE(aligned_ref, nullptr);
  ASSERT_NE(out_cur, nullptr);
  ASSERT_NE(ref_out, nullptr);
  ASSERT_NE(dst_buf, nullptr);
  std::unique_ptr<AV1_COMMON> cm(new AV1_COMMON());
  std::unique_ptr<MACROBLOCKD> xd(new MACROBLOCKD());
  FillPattern(ref_mem.get(), 128 * 128,
              libaom_test::ACMRandom::DeterministicSeed());

  for (TX_SIZE tx_size : kTxSizes) {
    const int txw = tx_size_wide[tx_size];
    const int txh = tx_size_high[tx_size];
    for (PREDICTION_MODE mode : kModes) {
      for (int top_avail = 0; top_avail <= 1; ++top_avail) {
        for (int left_avail = 0; left_avail <= 1; ++left_avail) {
          for (int edge_filt = 0; edge_filt <= 1; ++edge_filt) {
            memset(out_aligned.get(), 0, 64 * 128);
            for (int align_off : kAlignOffsets) {
              memset(xd.get(), 0, sizeof(MACROBLOCKD));
              YV12_BUFFER_CONFIG cur_buf = {};
              xd->cur_buf = &cur_buf;
              MB_MODE_INFO mbmi = {};
              mbmi.bsize = BLOCK_64X64;
              mbmi.partition = PARTITION_NONE;
              mbmi.mode = mode;
              MB_MODE_INFO *mbmi_ptr = &mbmi;
              xd->mi = &mbmi_ptr;
              xd->bd = 8;
              xd->up_available = (top_avail != 0);
              xd->left_available = (left_avail != 0);
              xd->tile.mi_row_end = 64;
              xd->tile.mi_col_end = 64;
              xd->mb_to_left_edge = -8 * 8;
              xd->mb_to_top_edge = -8 * 8;
              xd->mb_to_right_edge = 64 * 8;
              xd->mb_to_bottom_edge = 64 * 8;

              // Copy reference window so ref - ref_stride has exact alignment
              // `align_off` mod 16 while holding identical reference pixels.
              memset(aligned_ref.get(), 0, 96 * 128);
              const int base_row = 16;
              const int base_col = 16 + align_off;
              for (int r = -1; r < 64; ++r) {
                memcpy(&aligned_ref[(base_row + r) * kStride + base_col - 1],
                       &ref_mem[(16 + r) * kStride + 16 - 1], 80);
              }
              const uint8_t *ref_ptr =
                  &aligned_ref[base_row * kStride + base_col];
              memset(out_cur.get(), 0, 64 * 128);
              av1_predict_intra_block(xd.get(), BLOCK_64X64, edge_filt, 64, 64,
                                      tx_size, mode, 0, 0, FILTER_INTRA_MODES,
                                      ref_ptr, kStride, out_cur.get(), kStride,
                                      0, 0, AOM_PLANE_Y);

              if (align_off == 0) {
                memcpy(out_aligned.get(), out_cur.get(), 64 * 128);
                if (mode == V_PRED && top_avail) {
                  for (int r = 0; r < txh; ++r) {
                    ASSERT_EQ(memcmp(&out_cur[r * kStride], ref_ptr - kStride,
                                     static_cast<size_t>(txw)),
                              0)
                        << "V_PRED mismatch tx=" << static_cast<int>(tx_size);
                  }
                } else if (mode == H_PRED && left_avail) {
                  for (int r = 0; r < txh; ++r) {
                    for (int c = 0; c < txw; ++c) {
                      ASSERT_EQ(out_cur[r * kStride + c],
                                ref_ptr[r * kStride - 1])
                          << "H_PRED mismatch tx=" << static_cast<int>(tx_size);
                    }
                  }
                } else if (mode == DC_PRED) {
                  int sum = 0;
                  int count = 0;
                  if (top_avail) {
                    for (int c = 0; c < txw; ++c) sum += ref_ptr[-kStride + c];
                    count += txw;
                  }
                  if (left_avail) {
                    for (int r = 0; r < txh; ++r) {
                      sum += ref_ptr[r * kStride - 1];
                    }
                    count += txh;
                  }
                  const uint8_t expected =
                      (count > 0)
                          ? static_cast<uint8_t>((sum + (count >> 1)) / count)
                          : 128;
                  for (int r = 0; r < txh; ++r) {
                    for (int c = 0; c < txw; ++c) {
                      ASSERT_EQ(out_cur[r * kStride + c], expected)
                          << "DC_PRED mismatch tx=" << static_cast<int>(tx_size)
                          << " top=" << top_avail << " left=" << left_avail;
                    }
                  }
                }
              } else {
                for (int r = 0; r < txh; ++r) {
                  ASSERT_EQ(
                      memcmp(&out_aligned[r * kStride], &out_cur[r * kStride],
                             static_cast<size_t>(txw)),
                      0)
                      << "align_off=" << align_off
                      << " tx=" << static_cast<int>(tx_size)
                      << " mode=" << static_cast<int>(mode)
                      << " top=" << top_avail << " left=" << left_avail;
                }
              }
            }
          }
        }
      }
    }
  }

  // Also test av1_predict_intra_block_facade across valid transform-grid
  // blk_col values (multiples of tx_size_wide_unit[tx_size]) so 4-wide tx
  // exercises +0/+4/+8/+12 mod 16, 8-wide exercises +0/+8 mod 16, and 16-wide
  // stays 16-byte aligned as required by x86 SSE2 stores.
  static constexpr TX_SIZE kFacadeTx[] = { TX_4X4, TX_4X8, TX_8X8, TX_16X16 };
  static constexpr PREDICTION_MODE kFacadeModes[] = { V_PRED, H_PRED, DC_PRED,
                                                      PAETH_PRED };
  for (TX_SIZE tx_size : kFacadeTx) {
    const int txw = tx_size_wide[tx_size];
    const int txh = tx_size_high[tx_size];
    const int step_unit = tx_size_wide_unit[tx_size];
    const int blk_row = tx_size_high_unit[tx_size];
    for (PREDICTION_MODE mode : kFacadeModes) {
      memset(ref_out.get(), 0, 32 * 128);
      for (int blk_col = 0; blk_col < 8; blk_col += step_unit) {
        memcpy(dst_buf.get(), ref_mem.get(), 64 * kStride);

        memset(cm.get(), 0, sizeof(AV1_COMMON));
        SequenceHeader seq = {};
        seq.sb_size = BLOCK_64X64;
        seq.enable_intra_edge_filter = 1;
        cm->seq_params = &seq;

        memset(xd.get(), 0, sizeof(MACROBLOCKD));
        YV12_BUFFER_CONFIG cur_buf = {};
        xd->cur_buf = &cur_buf;
        MB_MODE_INFO mbmi = {};
        mbmi.bsize = BLOCK_32X32;
        mbmi.partition = PARTITION_NONE;
        mbmi.mode = mode;
        mbmi.filter_intra_mode_info.filter_intra_mode = FILTER_INTRA_MODES;
        MB_MODE_INFO *mbmi_ptr = &mbmi;
        xd->mi = &mbmi_ptr;
        xd->bd = 8;
        xd->up_available = true;
        xd->left_available = true;
        xd->tile.mi_row_end = 64;
        xd->tile.mi_col_end = 64;
        xd->mb_to_left_edge = -8 * 8;
        xd->mb_to_top_edge = -8 * 8;
        xd->mb_to_right_edge = 128 * 8;
        xd->mb_to_bottom_edge = 128 * 8;
        xd->plane[0].dst.buf = &dst_buf[16 * kStride + 16];
        xd->plane[0].dst.stride = kStride;
        xd->plane[0].width = 32;
        xd->plane[0].height = 32;

        // Normalize reference pixels for this (blk_col, blk_row) so every
        // blk_col sees identical above/left boundary samples.
        uint8_t *blk_dst =
            &xd->plane[0]
                 .dst.buf[(blk_row * kStride + blk_col) << MI_SIZE_LOG2];
        memcpy(blk_dst - kStride - 1, &ref_mem[15 * kStride + 15], 40);
        for (int r = 0; r < txh; ++r) {
          blk_dst[r * kStride - 1] = ref_mem[(16 + r) * kStride + 15];
        }

        av1_predict_intra_block_facade(cm.get(), xd.get(), AOM_PLANE_Y, blk_col,
                                       blk_row, tx_size);
        if (blk_col == 0) {
          for (int r = 0; r < txh; ++r) {
            memcpy(&ref_out[r * kStride], &blk_dst[r * kStride],
                   static_cast<size_t>(txw));
          }
        } else {
          for (int r = 0; r < txh; ++r) {
            ASSERT_EQ(memcmp(&ref_out[r * kStride], &blk_dst[r * kStride],
                             static_cast<size_t>(txw)),
                      0)
                << "facade blk_col=" << blk_col
                << " tx=" << static_cast<int>(tx_size)
                << " mode=" << static_cast<int>(mode);
          }
        }
      }
    }
  }
}

TEST(EncodeInternal, IntraPredictFacadeTopRightBottomLeft) {
  av1_init_intra_predictors();

  struct Case {
    BLOCK_SIZE sb_size;
    BLOCK_SIZE bsize;
    PARTITION_TYPE partition;
    TX_SIZE tx_size;
    int plane;
    int ss_x;
    int ss_y;
    int mi_row;
    int mi_col;
    int row_off;
    int col_off;
    int mi_row_end;
    int mi_col_end;
  };

  // Fields: { sb_size, bsize, partition, tx_size, plane, ss_x, ss_y, mi_row,
  //           mi_col, row_off, col_off, mi_row_end, mi_col_end }
  static constexpr Case kCases[] = {
    // PARTITION_VERT_A / VERT_B square BL blocks must report has_top_right == 0
    // (catches broken `(rm & bh_unit)` in has_top_right_in_sb).
    { BLOCK_64X64, BLOCK_8X8, PARTITION_VERT_A, TX_8X8, 0, 0, 0, 2, 0, 0, 0, 64,
      64 },
    { BLOCK_64X64, BLOCK_8X8, PARTITION_VERT_B, TX_8X8, 0, 0, 0, 2, 4, 0, 0, 64,
      64 },
    { BLOCK_64X64, BLOCK_16X16, PARTITION_VERT_A, TX_16X16, 0, 0, 0, 4, 0, 0, 0,
      64, 64 },
    { BLOCK_128X128, BLOCK_32X32, PARTITION_VERT_B, TX_32X32, 0, 0, 0, 8, 0, 0,
      0, 64, 64 },
    // PARTITION_VERT_A / VERT_B square TR blocks must report
    // has_bottom_left == 1 (catches broken `!(rm & bh_unit) && (cm &
    // bw_unit)`).
    { BLOCK_64X64, BLOCK_8X8, PARTITION_VERT_A, TX_8X8, 0, 0, 0, 0, 2, 0, 0, 64,
      64 },
    { BLOCK_64X64, BLOCK_16X16, PARTITION_VERT_B, TX_16X16, 0, 0, 0, 0, 4, 0, 0,
      64, 64 },
    // Standard Z-order contrast: PARTITION_NONE at same coords flips TR/BL.
    { BLOCK_64X64, BLOCK_8X8, PARTITION_NONE, TX_8X8, 0, 0, 0, 2, 0, 0, 0, 64,
      64 },
    { BLOCK_64X64, BLOCK_8X8, PARTITION_NONE, TX_8X8, 0, 0, 0, 0, 2, 0, 0, 64,
      64 },
    // General Z-order formula case where has_bottom_left_in_sb returns 1.
    { BLOCK_64X64, BLOCK_8X8, PARTITION_NONE, TX_8X8, 0, 0, 0, 0, 4, 0, 0, 64,
      64 },
    // SB top row & rightmost column boundaries.
    { BLOCK_64X64, BLOCK_8X8, PARTITION_NONE, TX_8X8, 0, 0, 0, 0, 14, 0, 0, 64,
      64 },
    { BLOCK_64X64, BLOCK_8X8, PARTITION_NONE, TX_8X8, 0, 0, 0, 2, 14, 0, 0, 64,
      64 },
    // Leftmost SB column BL vs bottommost SB row.
    { BLOCK_64X64, BLOCK_16X16, PARTITION_NONE, TX_16X16, 0, 0, 0, 12, 0, 0, 0,
      64, 64 },
    { BLOCK_64X64, BLOCK_16X16, PARTITION_NONE, TX_16X16, 0, 0, 0, 12, 4, 0, 0,
      64, 64 },
    // Tile boundaries.
    { BLOCK_64X64, BLOCK_8X8, PARTITION_NONE, TX_8X8, 0, 0, 0, 0, 6, 0, 0, 64,
      8 },
    { BLOCK_64X64, BLOCK_8X8, PARTITION_NONE, TX_8X8, 0, 0, 0, 6, 0, 0, 0, 8,
      64 },
    // BLOCK_128X128 special center case & 64x* BL col_off_64 == 0.
    { BLOCK_128X128, BLOCK_128X128, PARTITION_NONE, TX_16X16, 0, 0, 0, 0, 0, 16,
      12, 64, 64 },
    { BLOCK_128X128, BLOCK_128X128, PARTITION_NONE, TX_16X16, 0, 0, 0, 0, 0, 12,
      16, 64, 64 },
    { BLOCK_128X128, BLOCK_128X128, PARTITION_NONE, TX_16X16, 0, 0, 0, 0, 0, 16,
      16, 64, 64 },
    // 4:2:0 chroma subsampled offsets & 4:4:4 chroma origin fast path.
    { BLOCK_64X64, BLOCK_16X16, PARTITION_VERT_A, TX_8X8, 1, 1, 1, 4, 0, 0, 0,
      64, 64 },
    { BLOCK_64X64, BLOCK_16X16, PARTITION_VERT_B, TX_8X8, 1, 1, 1, 0, 4, 0, 0,
      64, 64 },
    { BLOCK_64X64, BLOCK_32X32, PARTITION_NONE, TX_8X8, 1, 1, 1, 0, 0, 2, 2, 64,
      64 },
    { BLOCK_64X64, BLOCK_8X8, PARTITION_VERT_A, TX_8X8, 1, 0, 0, 2, 0, 0, 0, 64,
      64 },
    { BLOCK_64X64, BLOCK_8X8, PARTITION_VERT_A, TX_8X8, 1, 0, 0, 0, 2, 0, 0, 64,
      64 },
  };

  constexpr int kStride = 256;
  AlignedU8Ptr buf = AllocAlignedU8(256 * 256);
  ASSERT_NE(buf, nullptr);
  std::unique_ptr<AV1_COMMON> cm(new AV1_COMMON());
  std::unique_ptr<MACROBLOCKD> xd(new MACROBLOCKD());
  for (int idx = 0; idx < NELEMENTS(kCases); ++idx) {
    const Case &tc = kCases[idx];
    const int txw = tx_size_wide[tc.tx_size];
    const int txh = tx_size_high[tc.tx_size];
    const int x = tc.col_off << MI_SIZE_LOG2;
    const int y = tc.row_off << MI_SIZE_LOG2;

    for (int test_tr = 0; test_tr <= 1; ++test_tr) {
      memset(buf.get(), 10, 256 * 256);
      memset(cm.get(), 0, sizeof(AV1_COMMON));
      SequenceHeader seq = {};
      seq.sb_size = tc.sb_size;
      seq.enable_intra_edge_filter = 0;
      cm->seq_params = &seq;

      memset(xd.get(), 0, sizeof(MACROBLOCKD));
      YV12_BUFFER_CONFIG cur_buf = {};
      xd->cur_buf = &cur_buf;
      MB_MODE_INFO mbmi = {};
      mbmi.bsize = tc.bsize;
      mbmi.partition = tc.partition;
      mbmi.mode = test_tr ? D45_PRED : D203_PRED;
      mbmi.uv_mode = test_tr ? UV_D45_PRED : UV_D203_PRED;
      mbmi.filter_intra_mode_info.filter_intra_mode = FILTER_INTRA_MODES;
      MB_MODE_INFO *mbmi_ptr = &mbmi;
      xd->mi = &mbmi_ptr;
      xd->bd = 8;
      xd->up_available = true;
      xd->left_available = true;
      xd->chroma_up_available = true;
      xd->chroma_left_available = true;
      xd->tile.mi_row_end = tc.mi_row_end;
      xd->tile.mi_col_end = tc.mi_col_end;
      xd->mb_to_left_edge = -(tc.mi_col * MI_SIZE * 8);
      xd->mb_to_top_edge = -(tc.mi_row * MI_SIZE * 8);
      xd->mb_to_right_edge = 512 * 8;
      xd->mb_to_bottom_edge = 512 * 8;
      xd->plane[tc.plane].subsampling_x = tc.ss_x;
      xd->plane[tc.plane].subsampling_y = tc.ss_y;
      xd->plane[tc.plane].width = 128;
      xd->plane[tc.plane].height = 128;
      xd->plane[tc.plane].dst.stride = kStride;
      xd->plane[tc.plane].dst.buf = buf.get() + 16 * kStride + 16;

      uint8_t *blk_dst = xd->plane[tc.plane].dst.buf + y * kStride + x;
      if (test_tr) {
        memset(blk_dst - kStride + txw, 200, static_cast<size_t>(txw));
        av1_predict_intra_block_facade(cm.get(), xd.get(), tc.plane, tc.col_off,
                                       tc.row_off, tc.tx_size);
        const int expected_tr = RefHasTopRight(
            tc.sb_size, tc.bsize, tc.mi_row, tc.mi_col, tc.mi_col_end,
            tc.partition, tc.tx_size, tc.row_off, tc.col_off, tc.ss_x, tc.ss_y);
        EXPECT_EQ(blk_dst[txw - 1], expected_tr ? 200 : 10)
            << "TR mismatch at case " << idx;
        if (idx == 3) {
          EXPECT_EQ(expected_tr, 0);
          EXPECT_EQ(RefHasTopRight(tc.sb_size, tc.bsize, tc.mi_row, tc.mi_col,
                                   tc.mi_col_end, PARTITION_NONE, tc.tx_size,
                                   tc.row_off, tc.col_off, tc.ss_x, tc.ss_y),
                    1);
        }
      } else {
        for (int r = txh; r < 2 * txh; ++r) {
          blk_dst[r * kStride - 1] = 200;
        }
        av1_predict_intra_block_facade(cm.get(), xd.get(), tc.plane, tc.col_off,
                                       tc.row_off, tc.tx_size);
        const int expected_bl = RefHasBottomLeft(
            tc.sb_size, tc.bsize, tc.mi_row, tc.mi_col, tc.mi_row_end,
            tc.partition, tc.tx_size, tc.row_off, tc.col_off, tc.ss_x, tc.ss_y);
        EXPECT_EQ(blk_dst[(txh - 1) * kStride + (txw - 1)],
                  expected_bl ? 200 : 10)
            << "BL mismatch at case " << idx;
        if (idx == 8) {
          EXPECT_EQ(expected_bl, 1);
        }
      }
    }
  }
}

TEST(EncodeInternal, IntraPredict8x8ZonesAndEdgeFilter) {
  av1_init_intra_predictors();

  constexpr int kStride = 128;
  AlignedU8Ptr ref_mem = AllocAlignedU8(64 * 128);
  AlignedU8Ptr dst_buf = AllocAlignedU8(64 * 128);
  ASSERT_NE(ref_mem, nullptr);
  ASSERT_NE(dst_buf, nullptr);
  std::unique_ptr<AV1_COMMON> cm(new AV1_COMMON());
  std::unique_ptr<MACROBLOCKD> xd(new MACROBLOCKD());
  FillPattern(ref_mem.get(), 64 * 128,
              libaom_test::ACMRandom::DeterministicSeed() + 1);

  struct ZoneCase {
    PREDICTION_MODE mode;
    int angle_delta;
  };
  static constexpr ZoneCase kZoneCases[] = {
    { D45_PRED, 0 },   { D45_PRED, -3 }, { D67_PRED, 0 },  { D67_PRED, 3 },
    { D113_PRED, -2 }, { D135_PRED, 0 }, { D157_PRED, 2 }, { D203_PRED, -3 },
    { D203_PRED, 0 },  { D203_PRED, 3 },
  };

  for (const ZoneCase &zc : kZoneCases) {
    const int p_angle =
        mode_to_angle_map[zc.mode] + zc.angle_delta * ANGLE_STEP;
    const int avail_cfgs = (p_angle < 90 || p_angle > 180) ? 2 : 1;
    for (int edge_filt = 0; edge_filt <= 1; ++edge_filt) {
      for (int smooth_cfg = 0; smooth_cfg <= 2; ++smooth_cfg) {
        for (int tr_bl = 0; tr_bl <= 2; ++tr_bl) {
          const int avail_ext = (tr_bl == 0) ? 0 : (tr_bl == 1 ? 4 : 8);
          for (int avail_idx = 0; avail_idx < avail_cfgs; ++avail_idx) {
            const int up_avail = (avail_idx == 1 && p_angle > 180) ? 0 : 1;
            const int left_avail = (avail_idx == 1 && p_angle < 90) ? 0 : 1;

            memcpy(dst_buf.get(), ref_mem.get(), 64 * 128);

            memset(cm.get(), 0, sizeof(AV1_COMMON));
            SequenceHeader seq = {};
            seq.sb_size = BLOCK_64X64;
            seq.enable_intra_edge_filter = static_cast<uint8_t>(edge_filt);
            cm->seq_params = &seq;

            MB_MODE_INFO above_mbmi = {};
            above_mbmi.mode = (smooth_cfg == 1) ? SMOOTH_PRED : DC_PRED;
            MB_MODE_INFO left_mbmi = {};
            left_mbmi.mode = (smooth_cfg == 2) ? SMOOTH_V_PRED : V_PRED;

            memset(xd.get(), 0, sizeof(MACROBLOCKD));
            YV12_BUFFER_CONFIG cur_buf = {};
            xd->cur_buf = &cur_buf;
            MB_MODE_INFO mbmi = {};
            mbmi.bsize = BLOCK_8X8;
            mbmi.partition = PARTITION_NONE;
            mbmi.mode = zc.mode;
            mbmi.angle_delta[0] = static_cast<int8_t>(zc.angle_delta);
            mbmi.filter_intra_mode_info.filter_intra_mode = FILTER_INTRA_MODES;
            MB_MODE_INFO *mbmi_ptr = &mbmi;
            xd->mi = &mbmi_ptr;
            xd->above_mbmi = up_avail ? &above_mbmi : nullptr;
            xd->left_mbmi = left_avail ? &left_mbmi : nullptr;
            xd->bd = 8;
            xd->up_available = (up_avail != 0);
            xd->left_available = (left_avail != 0);
            xd->tile.mi_row_end = 64;
            xd->tile.mi_col_end = 64;
            xd->mb_to_left_edge = -16 * MI_SIZE * 8;
            xd->mb_to_top_edge = -4 * MI_SIZE * 8;
            xd->mb_to_right_edge = avail_ext * 8;
            xd->mb_to_bottom_edge = avail_ext * 8;
            xd->plane[0].width = 8;
            xd->plane[0].height = 8;
            xd->plane[0].dst.stride = kStride;
            xd->plane[0].dst.buf = dst_buf.get() + 16 * kStride + 16;

            const int filter_type = ((up_avail && smooth_cfg == 1) ||
                                     (left_avail && smooth_cfg == 2))
                                        ? 1
                                        : 0;
            const uint8_t *orig_ref = &ref_mem[16 * kStride + 16];
            uint8_t oracle[8 * 8] = {};
            OracleDr8x8(oracle, 8, orig_ref - kStride, orig_ref - 1, kStride,
                        p_angle, edge_filt, filter_type, up_avail ? 8 : 0,
                        (up_avail && p_angle < 90) ? avail_ext : -1,
                        left_avail ? 8 : 0,
                        (left_avail && p_angle > 180) ? avail_ext : -1);

            av1_predict_intra_block_facade(cm.get(), xd.get(), AOM_PLANE_Y, 0,
                                           0, TX_8X8);
            uint8_t *blk_dst = xd->plane[0].dst.buf;
            for (int r = 0; r < 8; ++r) {
              ASSERT_EQ(memcmp(&blk_dst[r * kStride], &oracle[r * 8], 8), 0)
                  << "mode=" << static_cast<int>(zc.mode)
                  << " delta=" << zc.angle_delta << " filt=" << edge_filt
                  << " smooth_cfg=" << smooth_cfg << " ext=" << avail_ext
                  << " up=" << up_avail << " left=" << left_avail;
            }
          }
        }
      }
    }
  }
}

TEST(EncodeInternal, IntraPredictFilterIntraInteriorAndBorder) {
  av1_init_intra_predictors();

  constexpr int kStride = 128;
  AlignedU8Ptr ref_mem = AllocAlignedU8(128 * 128);
  AlignedU8Ptr facade_buf = AllocAlignedU8(128 * 128);
  AlignedU8Ptr direct_out = AllocAlignedU8(64 * 128);
  AlignedU8Ptr oracle_out = AllocAlignedU8(64 * 128);
  ASSERT_NE(ref_mem, nullptr);
  ASSERT_NE(facade_buf, nullptr);
  ASSERT_NE(direct_out, nullptr);
  ASSERT_NE(oracle_out, nullptr);
  std::unique_ptr<AV1_COMMON> cm(new AV1_COMMON());
  std::unique_ptr<MACROBLOCKD> xd(new MACROBLOCKD());
  FillPattern(ref_mem.get(), 128 * 128,
              libaom_test::ACMRandom::DeterministicSeed() + 2);

  static constexpr TX_SIZE kFilterTx[] = {
    TX_4X4,  TX_8X8, TX_16X16, TX_32X32, TX_4X8, TX_8X16,
#if !CONFIG_REALTIME_ONLY || CONFIG_AV1_DECODER
    TX_32X8,
#endif
  };

  for (TX_SIZE tx_size : kFilterTx) {
    const int txw = tx_size_wide[tx_size];
    const int txh = tx_size_high[tx_size];
    for (int fmode = 0; fmode < FILTER_INTRA_MODES; ++fmode) {
      const FILTER_INTRA_MODE fi_mode = static_cast<FILTER_INTRA_MODE>(fmode);
      for (int cfg = 0; cfg < 5; ++cfg) {
        // cfg 0: interior; 1: no above; 2: no left;
        // 3: partial right/bottom; 4: neither above nor left available.
        const int top_avail = (cfg != 1 && cfg != 4);
        const int left_avail = (cfg != 2 && cfg != 4);
        const int wpx = (cfg == 3) ? (txw - 2) : 64;
        const int hpx = (cfg == 3) ? (txh - 2) : 64;
        const int n_top_px = top_avail ? (cfg == 3 ? txw - 2 : txw) : 0;
        const int n_left_px = left_avail ? (cfg == 3 ? txh - 2 : txh) : 0;

        memcpy(facade_buf.get(), ref_mem.get(), 128 * 128);

        memset(cm.get(), 0, sizeof(AV1_COMMON));
        SequenceHeader seq = {};
        seq.sb_size = BLOCK_64X64;
        seq.enable_intra_edge_filter = 1;
        cm->seq_params = &seq;

        memset(xd.get(), 0, sizeof(MACROBLOCKD));
        YV12_BUFFER_CONFIG cur_buf = {};
        xd->cur_buf = &cur_buf;
        MB_MODE_INFO mbmi = {};
        mbmi.bsize = BLOCK_32X32;
        mbmi.partition = PARTITION_NONE;
        mbmi.mode = DC_PRED;
        mbmi.filter_intra_mode_info.use_filter_intra = 1;
        mbmi.filter_intra_mode_info.filter_intra_mode = fi_mode;
        MB_MODE_INFO *mbmi_ptr = &mbmi;
        xd->mi = &mbmi_ptr;
        xd->bd = 8;
        xd->up_available = (top_avail != 0);
        xd->left_available = (left_avail != 0);
        xd->tile.mi_row_end = 64;
        xd->tile.mi_col_end = 64;
        xd->mb_to_left_edge = -8 * 8;
        xd->mb_to_top_edge = -8 * 8;
        xd->mb_to_right_edge = 0;
        xd->mb_to_bottom_edge = 0;
        xd->plane[0].width = wpx;
        xd->plane[0].height = hpx;
        xd->plane[0].dst.stride = kStride;
        xd->plane[0].dst.buf = facade_buf.get() + 16 * kStride + 16;

        memset(oracle_out.get(), 0, 64 * 128);
        OracleFilterIntraLbd(oracle_out.get(), kStride, tx_size, fi_mode,
                             &ref_mem[15 * kStride + 16],
                             &ref_mem[16 * kStride + 15], kStride, n_top_px,
                             n_left_px);

        av1_predict_intra_block_facade(cm.get(), xd.get(), AOM_PLANE_Y, 0, 0,
                                       tx_size);

        memset(direct_out.get(), 0, 64 * 128);
        av1_predict_intra_block(xd.get(), BLOCK_64X64, 0, wpx, hpx, tx_size,
                                DC_PRED, 0, 0, fi_mode,
                                &ref_mem[16 * kStride + 16], kStride,
                                direct_out.get(), kStride, 0, 0, AOM_PLANE_Y);

        for (int r = 0; r < txh; ++r) {
          ASSERT_EQ(memcmp(&xd->plane[0].dst.buf[r * kStride],
                           &oracle_out[r * kStride], static_cast<size_t>(txw)),
                    0)
              << "filter_intra facade vs oracle tx="
              << static_cast<int>(tx_size) << " fmode=" << fmode
              << " cfg=" << cfg;
          ASSERT_EQ(memcmp(&direct_out[r * kStride], &oracle_out[r * kStride],
                           static_cast<size_t>(txw)),
                    0)
              << "filter_intra direct vs oracle tx="
              << static_cast<int>(tx_size) << " fmode=" << fmode
              << " cfg=" << cfg;
        }
      }
    }
  }
}

TEST(EncodeInternal, IntraPredictPartialBorderTx64) {
  av1_init_intra_predictors();

  constexpr int kStride = 256;
  constexpr int kRows = 160;
  AlignedU8Ptr ref_mem = AllocAlignedU8(kRows * kStride);
  AlignedU8Ptr facade_buf = AllocAlignedU8(kRows * kStride);
  AlignedU8Ptr direct_out = AllocAlignedU8(64 * kStride);
  ASSERT_NE(ref_mem, nullptr);
  ASSERT_NE(facade_buf, nullptr);
  ASSERT_NE(direct_out, nullptr);
  std::unique_ptr<AV1_COMMON> cm(new AV1_COMMON());
  std::unique_ptr<MACROBLOCKD> xd(new MACROBLOCKD());
  for (int i = 0; i < kRows * kStride; ++i) {
    ref_mem[i] = static_cast<uint8_t>((i * 53 + 17) & 0xff);
  }

  static constexpr int kWpx[] = { 8, 40, 56, 80, 96 };
  static constexpr int kHpx[] = { 16, 48, 80, 96 };
  static constexpr PREDICTION_MODE kModes[] = { DC_PRED, D45_PRED, D203_PRED };

  for (int wpx : kWpx) {
    for (int hpx : kHpx) {
      for (PREDICTION_MODE mode : kModes) {
        for (int edge_filt = 0; edge_filt <= 1; ++edge_filt) {
          memcpy(facade_buf.get(), ref_mem.get(), kRows * kStride);
          memset(direct_out.get(), 0, 64 * kStride);

          memset(cm.get(), 0, sizeof(AV1_COMMON));
          SequenceHeader seq = {};
          seq.sb_size = BLOCK_64X64;
          seq.enable_intra_edge_filter = static_cast<uint8_t>(edge_filt);
          cm->seq_params = &seq;

          memset(xd.get(), 0, sizeof(MACROBLOCKD));
          YV12_BUFFER_CONFIG cur_buf = {};
          xd->cur_buf = &cur_buf;
          MB_MODE_INFO mbmi = {};
          mbmi.bsize = BLOCK_64X64;
          mbmi.partition = PARTITION_NONE;
          mbmi.mode = mode;
          mbmi.filter_intra_mode_info.filter_intra_mode = FILTER_INTRA_MODES;
          MB_MODE_INFO *mbmi_ptr = &mbmi;
          xd->mi = &mbmi_ptr;
          xd->bd = 8;
          xd->up_available = true;
          xd->left_available = true;
          xd->tile.mi_row_end = 64;
          xd->tile.mi_col_end = 64;
          xd->mb_to_left_edge = -8 * 8;
          xd->mb_to_top_edge = -8 * 8;
          xd->mb_to_right_edge = 0;
          xd->mb_to_bottom_edge = 0;
          xd->plane[0].width = wpx;
          xd->plane[0].height = hpx;
          xd->plane[0].dst.stride = kStride;
          xd->plane[0].dst.buf = facade_buf.get() + 16 * kStride + 16;

          av1_predict_intra_block_facade(cm.get(), xd.get(), AOM_PLANE_Y, 0, 0,
                                         TX_64X64);

          const uint8_t *ref = &ref_mem[16 * kStride + 16];
          av1_predict_intra_block(xd.get(), BLOCK_64X64, edge_filt, wpx, hpx,
                                  TX_64X64, mode, 0, 0, FILTER_INTRA_MODES, ref,
                                  kStride, direct_out.get(), kStride, 0, 0,
                                  AOM_PLANE_Y);

          for (int r = 0; r < 64; ++r) {
            ASSERT_EQ(memcmp(&xd->plane[0].dst.buf[r * kStride],
                             &direct_out[r * kStride], 64),
                      0)
                << "TX_64X64 border facade vs direct wpx=" << wpx
                << " hpx=" << hpx << " mode=" << static_cast<int>(mode)
                << " filt=" << edge_filt << " r=" << r;
          }

          if (mode == DC_PRED) {
            const int n_top = AOMMIN(wpx, 64);
            const int n_left = AOMMIN(hpx, 64);
            int sum = 0;
            for (int c = 0; c < n_top; ++c) sum += ref[-kStride + c];
            sum += (64 - n_top) * ref[-kStride + n_top - 1];
            for (int r = 0; r < n_left; ++r) sum += ref[r * kStride - 1];
            sum += (64 - n_left) * ref[(n_left - 1) * kStride - 1];
            const uint8_t expected_dc = static_cast<uint8_t>((sum + 64) >> 7);
            for (int r = 0; r < 64; ++r) {
              for (int c = 0; c < 64; ++c) {
                ASSERT_EQ(xd->plane[0].dst.buf[r * kStride + c], expected_dc)
                    << "TX_64X64 border DC_PRED wpx=" << wpx << " hpx=" << hpx;
              }
            }
          }
        }
      }
    }
  }
}

#if CONFIG_AV1_HIGHBITDEPTH
TEST(EncodeInternal, IntraPredictHbdFacade) {
  av1_init_intra_predictors();

  constexpr int kStride = 128;
  AlignedU16Ptr buf = AllocAlignedU16(64 * kStride);
  AlignedU16Ptr facade_buf = AllocAlignedU16(64 * kStride);
  AlignedU16Ptr direct_out = AllocAlignedU16(16 * kStride);
  ASSERT_NE(buf, nullptr);
  ASSERT_NE(facade_buf, nullptr);
  ASSERT_NE(direct_out, nullptr);
  std::unique_ptr<AV1_COMMON> cm(new AV1_COMMON());
  std::unique_ptr<MACROBLOCKD> xd(new MACROBLOCKD());
  for (int i = 0; i < 64 * kStride; ++i) {
    buf[i] = static_cast<uint16_t>((i * 37) & 0x3ff);
  }

  static constexpr PREDICTION_MODE kHbdModes[] = {
    DC_PRED, V_PRED, H_PRED, D45_PRED, D135_PRED, D203_PRED, SMOOTH_PRED,
  };
  static constexpr int kHbdCoords[][2] = { { 0, 0 }, { 4, 4 } };

  for (PREDICTION_MODE mode : kHbdModes) {
    const int max_delta_idx = av1_is_directional_mode(mode) ? 1 : 0;
    for (int delta_idx = 0; delta_idx <= max_delta_idx; ++delta_idx) {
      const int angle_delta = (delta_idx == 0) ? 0 : 2;
      for (const auto &coord : kHbdCoords) {
        const int blk_col = coord[0];
        const int blk_row = coord[1];
        for (int edge_filt = 0; edge_filt <= 1; ++edge_filt) {
          memcpy(facade_buf.get(), buf.get(), 64 * kStride * sizeof(uint16_t));
          memset(direct_out.get(), 0, 16 * kStride * sizeof(uint16_t));

          memset(cm.get(), 0, sizeof(AV1_COMMON));
          SequenceHeader seq = {};
          seq.sb_size = BLOCK_64X64;
          seq.enable_intra_edge_filter = static_cast<uint8_t>(edge_filt);
          cm->seq_params = &seq;

          memset(xd.get(), 0, sizeof(MACROBLOCKD));
          YV12_BUFFER_CONFIG cur_buf = {};
          cur_buf.flags = YV12_FLAG_HIGHBITDEPTH;
          xd->cur_buf = &cur_buf;
          MB_MODE_INFO mbmi = {};
          mbmi.bsize = BLOCK_64X64;
          mbmi.partition = PARTITION_NONE;
          mbmi.mode = mode;
          mbmi.angle_delta[0] = static_cast<int8_t>(angle_delta);
          mbmi.filter_intra_mode_info.filter_intra_mode = FILTER_INTRA_MODES;
          MB_MODE_INFO *mbmi_ptr = &mbmi;
          xd->mi = &mbmi_ptr;
          xd->bd = 10;
          xd->up_available = true;
          xd->left_available = true;
          xd->tile.mi_row_end = 64;
          xd->tile.mi_col_end = 64;
          xd->mb_to_left_edge = -8 * 8;
          xd->mb_to_top_edge = -8 * 8;
          xd->mb_to_right_edge = 64 * 8;
          xd->mb_to_bottom_edge = 64 * 8;
          xd->plane[0].width = 64;
          xd->plane[0].height = 64;
          xd->plane[0].dst.stride = kStride;
          xd->plane[0].dst.buf =
              CONVERT_TO_BYTEPTR(facade_buf.get() + 16 * kStride + 16);

          av1_predict_intra_block_facade(cm.get(), xd.get(), AOM_PLANE_Y,
                                         blk_col, blk_row, TX_16X16);

          const uint16_t *ref16 = buf.get() +
                                  (16 + (blk_row << MI_SIZE_LOG2)) * kStride +
                                  16 + (blk_col << MI_SIZE_LOG2);
          av1_predict_intra_block(xd.get(), BLOCK_64X64, edge_filt, 64, 64,
                                  TX_16X16, mode, angle_delta * ANGLE_STEP, 0,
                                  FILTER_INTRA_MODES, CONVERT_TO_BYTEPTR(ref16),
                                  kStride, CONVERT_TO_BYTEPTR(direct_out.get()),
                                  kStride, blk_col, blk_row, AOM_PLANE_Y);

          const uint16_t *f_ptr =
              CONVERT_TO_SHORTPTR(xd->plane[0].dst.buf) +
              ((blk_row * kStride + blk_col) << MI_SIZE_LOG2);
          for (int r = 0; r < 16; ++r) {
            ASSERT_EQ(memcmp(&f_ptr[r * kStride], &direct_out[r * kStride],
                             16 * sizeof(uint16_t)),
                      0)
                << "HBD facade vs direct mode=" << static_cast<int>(mode)
                << " delta=" << angle_delta << " col=" << blk_col
                << " row=" << blk_row << " filt=" << edge_filt;
          }

          if (angle_delta == 0) {
            if (mode == V_PRED) {
              for (int r = 0; r < 16; ++r) {
                ASSERT_EQ(memcmp(&f_ptr[r * kStride], ref16 - kStride,
                                 16 * sizeof(uint16_t)),
                          0)
                    << "HBD V_PRED col=" << blk_col << " row=" << blk_row;
              }
            } else if (mode == H_PRED) {
              for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                  ASSERT_EQ(f_ptr[r * kStride + c], ref16[r * kStride - 1])
                      << "HBD H_PRED col=" << blk_col << " row=" << blk_row;
                }
              }
            } else if (mode == DC_PRED) {
              int sum = 0;
              for (int c = 0; c < 16; ++c) sum += ref16[-kStride + c];
              for (int r = 0; r < 16; ++r) sum += ref16[r * kStride - 1];
              const uint16_t expected_dc =
                  static_cast<uint16_t>((sum + 16) >> 5);
              for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                  ASSERT_EQ(f_ptr[r * kStride + c], expected_dc)
                      << "HBD DC_PRED col=" << blk_col << " row=" << blk_row;
                }
              }
            }
          }
        }
      }
    }
  }
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

void RefCountColors(const uint8_t *src, int stride, int rows, int cols,
                    int *val_count, int *num_colors) {
  memset(val_count, 0, 256 * sizeof(val_count[0]));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      ++val_count[src[static_cast<ptrdiff_t>(r) * stride + c]];
    }
  }
  int n = 0;
  for (int i = 0; i < 256; ++i) {
    if (val_count[i]) ++n;
  }
  *num_colors = n;
}

TEST(EncodeInternal, CountColors) {
  // Non-positive dimensions must clear val_count and return 0 colors.
  int val_count[256];
  int num_colors = -1;
  static constexpr int kBadDims[][2] = {
    { 0, 0 }, { 0, 8 }, { 4, 0 }, { -1, 8 }, { 4, -3 },
  };
  for (const auto &dim : kBadDims) {
    for (int &c : val_count) c = -7;
    num_colors = -1;
    av1_count_colors(nullptr, 8, dim[0], dim[1], val_count, &num_colors);
    EXPECT_EQ(num_colors, 0) << "rows=" << dim[0] << " cols=" << dim[1];
    for (int i = 0; i < 256; ++i) {
      EXPECT_EQ(val_count[i], 0) << "i=" << i;
    }
  }

  static constexpr int kRows[] = { 1, 3, 4, 8, 16 };
  static constexpr int kCols[] = { 1, 2, 7, 8, 9, 15, 16, 17, 32, 64 };
  static constexpr int kAligns[] = { 0, 1, 3, 7 };
  libaom_test::ACMRandom rnd(libaom_test::ACMRandom::DeterministicSeed() + 3);
  int expected_count[256];

  for (int rows : kRows) {
    for (int cols : kCols) {
      // Exact unpadded tight buffer catches 1-byte over-reads under ASan.
      std::vector<uint8_t> tight(static_cast<size_t>(rows) *
                                 static_cast<size_t>(cols));
      for (int pattern = 0; pattern < 4; ++pattern) {
        if (pattern == 0) {
          memset(tight.data(), 0x5a, tight.size());
        } else if (pattern == 1) {
          memset(tight.data(), 0x00, tight.size());
          tight[0] = 0xff;
          if (tight.size() > 1) tight.back() = 0x7f;
        } else if (pattern == 2) {
          for (uint8_t &v : tight) v = rnd.Rand8();
        } else {
          for (size_t i = 0; i < tight.size(); ++i) {
            tight[i] = static_cast<uint8_t>(i & 0xff);
          }
        }
        RefCountColors(tight.data(), cols, rows, cols, expected_count,
                       &num_colors);
        const int expected_colors = num_colors;
        for (int &c : val_count) c = 99;
        av1_count_colors(tight.data(), cols, rows, cols, val_count,
                         &num_colors);
        ASSERT_EQ(num_colors, expected_colors);
        ASSERT_EQ(memcmp(val_count, expected_count, sizeof(val_count)), 0);

        // Negative stride walking backward from the final row.
        for (int &c : val_count) c = 99;
        const uint8_t *const neg_src =
            tight.data() + static_cast<ptrdiff_t>(rows - 1) * cols;
        RefCountColors(neg_src, -cols, rows, cols, expected_count, &num_colors);
        const int neg_expected = num_colors;
        av1_count_colors(neg_src, -cols, rows, cols, val_count, &num_colors);
        ASSERT_EQ(num_colors, neg_expected);
        ASSERT_EQ(memcmp(val_count, expected_count, sizeof(val_count)), 0);
      }

      // Unaligned and padded strides.
      const int stride = cols + 5;
      std::vector<uint8_t> padded(
          static_cast<size_t>(rows) * static_cast<size_t>(stride) + 16, 0xa5);
      for (int align_off : kAligns) {
        uint8_t *const base = padded.data() + align_off;
        for (int r = 0; r < rows; ++r) {
          for (int c = 0; c < cols; ++c) {
            base[static_cast<ptrdiff_t>(r) * stride + c] = rnd.Rand8();
          }
        }
        RefCountColors(base, stride, rows, cols, expected_count, &num_colors);
        const int expected_colors = num_colors;
        for (int &c : val_count) c = -1;
        av1_count_colors(base, stride, rows, cols, val_count, &num_colors);
        ASSERT_EQ(num_colors, expected_colors);
        ASSERT_EQ(memcmp(val_count, expected_count, sizeof(val_count)), 0);
      }
    }
  }

  // Test single-byte difference at every byte offset 0..7 in an 8-byte word.
  for (int diff_pos = 0; diff_pos < 8; ++diff_pos) {
    uint8_t buf[16];
    memset(buf, 0x33, sizeof(buf));
    buf[diff_pos] = 0xc4;
    RefCountColors(buf, 16, 1, 16, expected_count, &num_colors);
    const int expected_colors = num_colors;
    for (int &c : val_count) c = -1;
    av1_count_colors(buf, 16, 1, 16, val_count, &num_colors);
    ASSERT_EQ(num_colors, expected_colors) << "diff_pos=" << diff_pos;
    ASSERT_EQ(memcmp(val_count, expected_count, sizeof(val_count)), 0)
        << "diff_pos=" << diff_pos;
  }
}

TEST(EncodeInternal, PmcPoolReuseAndZeroFast) {
  std::unique_ptr<AV1_COMP> cpi_test(new AV1_COMP());
  SequenceHeader seq_params = {};
  seq_params.sb_size = BLOCK_64X64;
  seq_params.subsampling_x = 1;
  seq_params.subsampling_y = 1;
  cpi_test->common.seq_params = &seq_params;
  struct aom_internal_error_info error = {};
  if (setjmp(error.jmp)) FAIL();
  error.setjmp = 1;

  PC_TREE_SHARED_BUFFERS shared_bufs = {};
  struct SharedBufsDeleter {
    void operator()(PC_TREE_SHARED_BUFFERS *p) const {
      av1_free_shared_coeff_buffer(p);
    }
  };
  struct PmcDeleter {
    void operator()(PICK_MODE_CONTEXT *p) const { av1_free_pmc(p, 3); }
  };
  av1_setup_shared_coeff_buffer(&seq_params, &shared_bufs, &error);
  std::unique_ptr<PC_TREE_SHARED_BUFFERS, SharedBufsDeleter> shared_guard(
      &shared_bufs);
  ASSERT_NE(shared_bufs.pmc_pool, nullptr);

  std::unique_ptr<PICK_MODE_CONTEXT, PmcDeleter> ctx_guard(
      av1_alloc_pmc(cpi_test.get(), BLOCK_8X8, &shared_bufs));
  PICK_MODE_CONTEXT *ctx = ctx_guard.get();
  ASSERT_NE(ctx, nullptr);
  EXPECT_EQ(ctx->num_4x4_blk, 4);
  EXPECT_EQ(ctx->color_index_map[0], nullptr);
  tran_low_t *const expected_coeff = ctx->coeff[0];
  uint16_t *const expected_eobs = ctx->eobs[0];

  // Poison zero_pmc_fast() head and tail regions plus tx_type_map.
  memset(&ctx->mic, 0x5a, sizeof(ctx->mic));
  memset(&ctx->mbmi_ext_best, 0x5a, sizeof(ctx->mbmi_ext_best));
  ctx->skippable = 1;
  ctx->rd_mode_is_ready = 1;
  ctx->rd_stats.rate = 1234;
  memset(ctx->tx_type_map, 0x7f, 4);

  PC_TREE *node = av1_alloc_pc_tree_node(BLOCK_8X8);
  ASSERT_NE(node, nullptr);
  node->none = ctx_guard.release();
  av1_free_pc_tree_recursive(node, 3, 0, 0, SEARCH_PARTITION, &shared_bufs);

  // Palette-enabled allocation must not pop the non-palette bucket.
  cpi_test->common.features.allow_screen_content_tools = 1;
  std::unique_ptr<PICK_MODE_CONTEXT, PmcDeleter> pal_ctx(
      av1_alloc_pmc(cpi_test.get(), BLOCK_8X8, &shared_bufs));
  ASSERT_NE(pal_ctx.get(), nullptr);
  EXPECT_NE(pal_ctx.get(), ctx);
  EXPECT_NE(pal_ctx->color_index_map[0], nullptr);

  // Non-palette allocation must pop the exact pooled node, fully zeroed.
  cpi_test->common.features.allow_screen_content_tools = 0;
  std::unique_ptr<PICK_MODE_CONTEXT, PmcDeleter> reused(
      av1_alloc_pmc(cpi_test.get(), BLOCK_8X8, &shared_bufs));
  ASSERT_EQ(reused.get(), ctx);
  EXPECT_EQ(reused->coeff[0], expected_coeff);
  EXPECT_EQ(reused->eobs[0], expected_eobs);
  EXPECT_EQ(reused->color_index_map[0], nullptr);
  EXPECT_EQ(reused->num_4x4_blk, 4);
  EXPECT_EQ(reused->mic.mode, 0);
  EXPECT_EQ(reused->skippable, 0);
  EXPECT_EQ(reused->rd_mode_is_ready, 0);
  EXPECT_EQ(reused->rd_stats.rate, INT_MAX);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(reused->tx_type_map[i], 0);
  }

  // Exceed bucket depth (16) and verify cleanup via av1_free_pc_tree_recursive.
  std::unique_ptr<PICK_MODE_CONTEXT, PmcDeleter> extra[18];
  for (int i = 0; i < 18; ++i) {
    extra[i].reset(av1_alloc_pmc(cpi_test.get(), BLOCK_4X4, &shared_bufs));
    ASSERT_NE(extra[i].get(), nullptr);
  }
  for (int i = 0; i < 18; ++i) {
    PC_TREE *leaf = av1_alloc_pc_tree_node(BLOCK_4X4);
    ASSERT_NE(leaf, nullptr);
    leaf->none = extra[i].release();
    av1_free_pc_tree_recursive(leaf, 3, 0, 0, SEARCH_PARTITION, &shared_bufs);
  }
}

class CyclicRefreshTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ppi_.reset(new AV1_PRIMARY());
    cpi_.reset(new AV1_COMP());
    seq_params_ = {};
    seq_params_.bit_depth = AOM_BITS_8;
    seq_params_.sb_size = BLOCK_64X64;
    seq_params_.mib_size = 16;

    cr_ = {};
    cr_map_.assign(16 * 16, 0);
    seg_map_.assign(16 * 16, 0);
    cr_.map = cr_map_.data();
    cr_.map_size = cr_map_.size();
    cr_.apply_cyclic_refresh = 1;
    cr_.percent_refresh = 10;
    cr_.max_qdelta_perc = 60;
    cr_.rate_ratio_qdelta = 2.0;
    cr_.rate_boost_fac = 15;

    cpi_->ppi = ppi_.get();
    cpi_->cyclic_refresh = &cr_;
    cpi_->common.seq_params = &seq_params_;
    cpi_->common.width = 640;
    cpi_->common.height = 480;
    cpi_->oxcf.frm_dim_cfg.width = 640;
    cpi_->oxcf.frm_dim_cfg.height = 480;
    cpi_->common.mi_params.mi_rows = 16;
    cpi_->common.mi_params.mi_cols = 16;
    cpi_->common.current_frame.frame_type = INTER_FRAME;
    cpi_->common.quant_params.base_qindex = 128;
    cpi_->enc_seg.map = seg_map_.data();
    cpi_->oxcf.mode = REALTIME;
    cpi_->oxcf.speed = 10;
    cpi_->oxcf.q_cfg.aq_mode = CYCLIC_REFRESH_AQ;
    cpi_->oxcf.rc_cfg.mode = AOM_CBR;
    cpi_->oxcf.rc_cfg.best_allowed_q = 10;
    cpi_->oxcf.rc_cfg.worst_allowed_q = 220;
    cpi_->rc.best_quality = 10;
    cpi_->rc.worst_quality = 220;
    cpi_->ppi->p_rc.avg_frame_qindex[INTER_FRAME] = 128;
    cpi_->svc.number_spatial_layers = 1;
    cpi_->svc.prev_number_spatial_layers = 1;
    cpi_->svc.number_temporal_layers = 1;
    cpi_->svc.temporal_layer_id = 0;
  }

  std::unique_ptr<AV1_PRIMARY> ppi_;
  std::unique_ptr<AV1_COMP> cpi_;
  SequenceHeader seq_params_;
  CYCLIC_REFRESH cr_;
  std::vector<int8_t> cr_map_;
  std::vector<uint8_t> seg_map_;
};

// Reproduces b/588096335: av1_cyclic_refresh_update_parameters() must disable
// cyclic refresh on non-reference frames configured via
// AV1E_SET_SVC_REF_FRAME_CONFIG at temporal_layer_id 0.
TEST_F(CyclicRefreshTest, DisabledOnSvcRefFrameConfigNonRef) {
  // Baseline stored reference inter frame: cyclic refresh should be enabled.
  av1_cyclic_refresh_update_parameters(cpi_.get());
  EXPECT_EQ(cr_.apply_cyclic_refresh, 1);

  // Manual reference frame config marking the frame as non-reference.
  cpi_->ppi->rtc_ref.set_ref_frame_config = 1;
  cpi_->ppi->rtc_ref.non_reference_frame = 1;
  av1_cyclic_refresh_update_parameters(cpi_.get());
  EXPECT_EQ(cr_.apply_cyclic_refresh, 0);

  // Manual reference frame config refreshing at least one buffer slot.
  cpi_->ppi->rtc_ref.non_reference_frame = 0;
  av1_cyclic_refresh_update_parameters(cpi_.get());
  EXPECT_EQ(cr_.apply_cyclic_refresh, 1);
}

// Reproduces b/588096335: av1_cyclic_refresh_update_parameters() must disable
// cyclic refresh when AOM_EFLAG_NO_UPD_* inhibits all reference slot updates.
TEST_F(CyclicRefreshTest, DisabledOnNoUpdateExtFlags) {
  av1_cyclic_refresh_update_parameters(cpi_.get());
  EXPECT_EQ(cr_.apply_cyclic_refresh, 1);

  cpi_->ext_flags.refresh_frame.update_pending = 1;
  cpi_->ext_flags.refresh_frame.last_frame = false;
  cpi_->ext_flags.refresh_frame.golden_frame = false;
  cpi_->ext_flags.refresh_frame.bwd_ref_frame = false;
  cpi_->ext_flags.refresh_frame.alt2_ref_frame = false;
  cpi_->ext_flags.refresh_frame.alt_ref_frame = false;
  av1_cyclic_refresh_update_parameters(cpi_.get());
  EXPECT_EQ(cr_.apply_cyclic_refresh, 0);

  // Refreshing LAST restores cyclic refresh.
  cpi_->ext_flags.refresh_frame.last_frame = true;
  av1_cyclic_refresh_update_parameters(cpi_.get());
  EXPECT_EQ(cr_.apply_cyclic_refresh, 1);
}

TEST_F(CyclicRefreshTest, NonRefSetupPreservesCycleStateAndMap) {
  // When cyclic refresh is skipped on a non-reference frame, setup disables
  // segmentation without resetting cycle state or cr->map.
  for (size_t i = 0; i < seg_map_.size(); ++i) {
    seg_map_[i] = (i % 2 == 0) ? 1 : 2;
    cr_map_[i] =
        static_cast<int8_t>((i % 4 == 0) ? -1 : static_cast<int>(i % 2));
  }
  const std::vector<int8_t> expected_cr_map = cr_map_;
  cpi_->common.seg.enabled = 1;
  cr_.sb_index = 7;
  cr_.last_sb_index = 5;
  cr_.counter_encode_maxq_scene_change = 11;
  cr_.actual_num_seg1_blocks = 123;
  cr_.actual_num_seg2_blocks = 45;
  cpi_->ext_flags.refresh_frame.update_pending = 1;
  cpi_->ext_flags.refresh_frame.last_frame = false;
  av1_cyclic_refresh_update_parameters(cpi_.get());
  ASSERT_EQ(cr_.apply_cyclic_refresh, 0);

  av1_cyclic_refresh_setup(cpi_.get());
  EXPECT_EQ(cpi_->common.seg.enabled, 0);
  EXPECT_EQ(cr_.sb_index, 7);
  EXPECT_EQ(cr_.last_sb_index, 5);
  EXPECT_EQ(cr_.counter_encode_maxq_scene_change, 11);
  EXPECT_EQ(cr_.actual_num_seg1_blocks, 123);
  EXPECT_EQ(cr_.actual_num_seg2_blocks, 45);
  for (size_t i = 0; i < seg_map_.size(); ++i) {
    EXPECT_EQ(seg_map_[i], 0);
    EXPECT_EQ(cr_map_[i], expected_cr_map[i]);
  }
}

TEST_F(CyclicRefreshTest, AccumulateRtcCountersSkipsWhenDisabled) {
  cr_.actual_num_seg1_blocks = 123;
  cr_.actual_num_seg2_blocks = 45;
  cr_.apply_cyclic_refresh = 0;

  std::unique_ptr<MACROBLOCK> mb(new MACROBLOCK());
  mb->actual_num_seg1_blocks = 16;
  mb->actual_num_seg2_blocks = 8;
  av1_accumulate_rtc_counters(cpi_.get(), mb.get());
  EXPECT_EQ(cr_.actual_num_seg1_blocks, 123);
  EXPECT_EQ(cr_.actual_num_seg2_blocks, 45);

  cr_.apply_cyclic_refresh = 1;
  av1_accumulate_rtc_counters(cpi_.get(), mb.get());
  EXPECT_EQ(cr_.actual_num_seg1_blocks, 139);
  EXPECT_EQ(cr_.actual_num_seg2_blocks, 53);
}

TEST_F(CyclicRefreshTest, RateCorrectionIgnoresPreservedCountsWhenDisabled) {
  // When cm->seg.enabled remains set (e.g. active_map or ROI) while cyclic
  // refresh is disabled (apply_cyclic_refresh == 0), rate-correction factor
  // updates must ignore preserved block counts and skip adjusting cyclic
  // refresh parameters.
  cpi_->common.quant_params.base_qindex = 120;
  cpi_->common.mi_params.MBs = 100;
  cpi_->rc.this_frame_target = 10000;
  const int est_bits = av1_estimate_bits_at_q(cpi_.get(), 120, 1.0);
  ASSERT_GT(est_bits, 0);
  cpi_->rc.projected_frame_size = est_bits * 2;
  cpi_->common.seg.enabled = 0;
  cpi_->ppi->p_rc.rate_correction_factors[INTER_NORMAL] = 1.0;
  av1_rc_update_rate_correction_factors(cpi_.get(), 0, 640, 480);
  const double expected_rcf =
      cpi_->ppi->p_rc.rate_correction_factors[INTER_NORMAL];
  ASSERT_GT(expected_rcf, 1.0);

  cpi_->common.seg.enabled = 1;
  cr_.apply_cyclic_refresh = 0;
  cr_.actual_num_seg1_blocks = 800;
  cr_.actual_num_seg2_blocks = 200;
  cr_.qindex_delta[1] = -40;
  cr_.qindex_delta[2] = -60;
  cr_.percent_refresh_adjustment = 0;
  cr_.rate_ratio_qdelta_adjustment = 0.1;
  cpi_->ppi->p_rc.rate_correction_factors[INTER_NORMAL] = 1.0;
  av1_rc_update_rate_correction_factors(cpi_.get(), 0, 640, 480);
  EXPECT_DOUBLE_EQ(cpi_->ppi->p_rc.rate_correction_factors[INTER_NORMAL],
                   expected_rcf);
  EXPECT_EQ(cr_.percent_refresh_adjustment, 0);
  EXPECT_DOUBLE_EQ(cr_.rate_ratio_qdelta_adjustment, 0.1);
}

TEST_F(CyclicRefreshTest, ResizeResetClearsSegmentBlockCounts) {
  // On a resolution change at temporal_layer_id == 0 (including on a droppable
  // frame), cyclic_refresh_reset_resize() must also clear actual_num_seg{1,2}.
  std::unique_ptr<RefCntBuffer> prev_frame(new RefCntBuffer());
  prev_frame->width = 1280;
  prev_frame->height = 720;
  cpi_->common.prev_frame = prev_frame.get();
  cr_.sb_index = 7;
  cr_.last_sb_index = 5;
  cr_.counter_encode_maxq_scene_change = 11;
  cr_.actual_num_seg1_blocks = 800;
  cr_.actual_num_seg2_blocks = 200;
  cpi_->ppi->rtc_ref.set_ref_frame_config = 1;
  cpi_->ppi->rtc_ref.non_reference_frame = 1;
  av1_cyclic_refresh_update_parameters(cpi_.get());
  ASSERT_EQ(cr_.apply_cyclic_refresh, 0);

  av1_cyclic_refresh_setup(cpi_.get());
  EXPECT_EQ(cr_.actual_num_seg1_blocks, 0);
  EXPECT_EQ(cr_.actual_num_seg2_blocks, 0);
  EXPECT_EQ(cr_.sb_index, 0);
  EXPECT_EQ(cr_.last_sb_index, 0);
  EXPECT_EQ(cr_.counter_encode_maxq_scene_change, 0);
  cpi_->common.prev_frame = nullptr;
}

#if !CONFIG_REALTIME_ONLY
TEST(EncodeInternal, PcTreeArenaTeardownAndDrainPal) {
  std::unique_ptr<AV1_COMP> cpi_test(new AV1_COMP());
  SequenceHeader seq_params = {};
  seq_params.sb_size = BLOCK_64X64;
  seq_params.subsampling_x = 1;
  seq_params.subsampling_y = 1;
  cpi_test->common.seq_params = &seq_params;
  std::unique_ptr<PC_TREE_SHARED_BUFFERS> shared_bufs(
      new PC_TREE_SHARED_BUFFERS());
  struct SharedBufGuard {
    PC_TREE_SHARED_BUFFERS *const bufs;
    ~SharedBufGuard() { av1_free_shared_coeff_buffer(bufs); }
  } shared_guard = { shared_bufs.get() };
  struct aom_internal_error_info error = {};
  if (setjmp(error.jmp)) {
    error.setjmp = 0;
    FAIL();
  }
  error.setjmp = 1;

  av1_setup_shared_coeff_buffer(&seq_params, shared_bufs.get(), &error);
  error.setjmp = 0;
  struct PmcPool *const pool = shared_bufs->pmc_pool;
  ASSERT_NE(pool, nullptr);

  struct PmcGuard {
    PICK_MODE_CONTEXT *ctx;
    ~PmcGuard() { av1_free_pmc(ctx, 3); }
  };

  // Verify av1_free_pc_tree_recursive handles from_arena nodes, uninitialized
  // split[] on BLOCK_4X4 arena nodes, keep_best=1/keep_none=1 on BLOCK_4X4, and
  // sparse slots where [0] is NULL.
  PC_TREE arena_child = {};
  arena_child.from_arena = 1;
  arena_child.block_size = BLOCK_16X16;

  PC_TREE arena_4x4 = {};
  arena_4x4.from_arena = 1;
  arena_4x4.partitioning = PARTITION_NONE;
  arena_4x4.block_size = BLOCK_4X4;
  // Simulate stale split[] in unzeroed BLOCK_4X4 arena node; must not deref.
  arena_4x4.split[0] = reinterpret_cast<PC_TREE *>(uintptr_t{ 0x1234 });

  PC_TREE *const root = av1_alloc_pc_tree_node(BLOCK_32X32);
  ASSERT_NE(root, nullptr);
  arena_child.split[2] = &arena_4x4;
  root->split[1] = &arena_child;
  struct RootGuard {
    PC_TREE *node;
    PC_TREE_SHARED_BUFFERS *bufs;
    ~RootGuard() {
      av1_free_pc_tree_recursive(node, 3, 0, 0, SEARCH_PARTITION, bufs);
    }
  } root_guard = { root, shared_bufs.get() };
  EXPECT_EQ(root->from_arena, 0);

  arena_child.horizontal[1] =
      av1_alloc_pmc(cpi_test.get(), BLOCK_16X8, shared_bufs.get());
  ASSERT_NE(arena_child.horizontal[1], nullptr);
  arena_child.horizontala[1] =
      av1_alloc_pmc(cpi_test.get(), BLOCK_8X8, shared_bufs.get());
  ASSERT_NE(arena_child.horizontala[1], nullptr);
  arena_child.horizontala[2] =
      av1_alloc_pmc(cpi_test.get(), BLOCK_16X8, shared_bufs.get());
  ASSERT_NE(arena_child.horizontala[2], nullptr);
  arena_child.horizontal4[2] =
      av1_alloc_pmc(cpi_test.get(), BLOCK_16X4, shared_bufs.get());
  ASSERT_NE(arena_child.horizontal4[2], nullptr);

  arena_4x4.none = av1_alloc_pmc(cpi_test.get(), BLOCK_4X4, shared_bufs.get());
  ASSERT_NE(arena_4x4.none, nullptr);

  // Prune keep_best=1, keep_none=1 on a BLOCK_4X4 arena node first.
  av1_free_pc_tree_recursive(&arena_4x4, 3, 1, 1, SEARCH_PARTITION,
                             shared_bufs.get());
  EXPECT_NE(arena_4x4.none, nullptr);
  EXPECT_EQ(arena_4x4.split[0],
            reinterpret_cast<PC_TREE *>(uintptr_t{ 0x1234 }));

  av1_free_pc_tree_recursive(root, 3, 0, 0, SEARCH_PARTITION,
                             shared_bufs.get());
  root_guard.node = nullptr;

  EXPECT_EQ(arena_child.horizontal[1], nullptr);
  EXPECT_EQ(arena_child.split[2], nullptr);
  EXPECT_EQ(arena_4x4.none, nullptr);
  EXPECT_EQ(arena_4x4.split[0],
            reinterpret_cast<PC_TREE *>(uintptr_t{ 0x1234 }));
  EXPECT_EQ(pool->count[0][0], 1);
  EXPECT_EQ(arena_child.horizontala[1], nullptr);
  EXPECT_EQ(arena_child.horizontala[2], nullptr);
  EXPECT_EQ(arena_child.horizontal4[2], nullptr);

  // Verify screen-content palette bucket draining leaves non-palette pools.
  cpi_test->common.features.allow_screen_content_tools = true;
  PmcGuard pal_guard = { av1_alloc_pmc(cpi_test.get(), BLOCK_4X4,
                                       shared_bufs.get()) };
  PICK_MODE_CONTEXT *const pal_ctx = pal_guard.ctx;
  ASSERT_NE(pal_ctx, nullptr);
  av1_pmc_pool_push(shared_bufs.get(), pal_ctx);
  pal_guard.ctx = nullptr;
  EXPECT_EQ(pool->has_pal_cached, 1);
  EXPECT_EQ(pool->count[1][0], 1);
  av1_pmc_pool_drain_pal(pool);
  EXPECT_EQ(pool->has_pal_cached, 0);
  EXPECT_EQ(pool->count[1][0], 0);
  EXPECT_EQ(pool->count[0][0], 1);

  av1_free_pc_tree_arena(nullptr);
}

namespace {
struct EncDestroyGuard {
  aom_codec_ctx_t *ctx;
  ~EncDestroyGuard() {
    if (ctx != nullptr) aom_codec_destroy(ctx);
  }
};

struct ImgFreeGuard {
  aom_image_t *im;
  ~ImgFreeGuard() {
    if (im != nullptr) aom_img_free(im);
  }
};

void FillTexturedImage(aom_image_t *img, int monochrome, int frame) {
  libaom_test::ACMRandom rnd(static_cast<unsigned int>(frame * 7919 + 17));
  const int planes = monochrome ? 1 : 3;
  for (int plane = 0; plane < planes; ++plane) {
    const int pw = aom_img_plane_width(img, plane);
    const int ph = aom_img_plane_height(img, plane);
    if (img->fmt & AOM_IMG_FMT_HIGHBITDEPTH) {
      for (int r = 0; r < ph; ++r) {
        uint16_t *const row = reinterpret_cast<uint16_t *>(
            img->planes[plane] +
            static_cast<ptrdiff_t>(r) * img->stride[plane]);
        for (int c = 0; c < pw; ++c) {
          const int edge = ((r >> 2) ^ (c >> 3)) & 1 ? 120 : 0;
          const int noise = static_cast<int>(rnd.Rand8() & 0x3f);
          row[c] = static_cast<uint16_t>(
              ((r * 7 + c * 13 + frame * 31 + edge + noise) * 4) & 0x3ff);
        }
      }
    } else {
      for (int r = 0; r < ph; ++r) {
        uint8_t *const row =
            img->planes[plane] + static_cast<ptrdiff_t>(r) * img->stride[plane];
        for (int c = 0; c < pw; ++c) {
          const int edge = ((r >> 2) ^ (c >> 3)) & 1 ? 48 : 0;
          const int noise = static_cast<int>(rnd.Rand8() & 0x3f);
          row[c] = static_cast<uint8_t>(
              (r * 7 + c * 13 + frame * 31 + edge + noise) & 0xff);
        }
      }
    }
  }
}

void EncodeFrames(aom_codec_iface_t *iface, aom_codec_enc_cfg_t cfg,
                  aom_codec_flags_t flags, aom_img_fmt_t fmt, int cpu_used,
                  aom_tune_metric tuning, int superblock_size, int deltaq_mode,
                  int min_part_size, int num_frames, bool toggle_sc,
                  std::vector<std::vector<uint8_t>> *pkts_out) {
  pkts_out->clear();
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, flags), AOM_CODEC_OK);
  EncDestroyGuard enc_guard = { &enc };
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, cpu_used), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_TUNING, tuning), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SUPERBLOCK_SIZE, superblock_size),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_DELTAQ_MODE, deltaq_mode),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_MIN_PARTITION_SIZE, min_part_size),
            AOM_CODEC_OK);
  if (cfg.g_threads > 1) {
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, 1), AOM_CODEC_OK);
  }

  aom_image_t img;
  ASSERT_NE(aom_img_alloc(&img, fmt, cfg.g_w, cfg.g_h, 16), nullptr);
  ImgFreeGuard img_guard = { &img };
  for (int frame = 0; frame < num_frames; ++frame) {
    if (toggle_sc) {
      ASSERT_EQ(aom_codec_control(
                    &enc, AV1E_SET_TUNE_CONTENT,
                    frame == 0 ? AOM_CONTENT_SCREEN : AOM_CONTENT_DEFAULT),
                AOM_CODEC_OK);
    }
    FillTexturedImage(&img, cfg.monochrome, frame);
    ASSERT_EQ(aom_codec_encode(&enc, &img, frame, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        const auto *bytes = static_cast<const uint8_t *>(pkt->data.frame.buf);
        pkts_out->emplace_back(bytes, bytes + pkt->data.frame.sz);
      }
    }
  }
  bool got_data;
  do {
    got_data = false;
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, -1, 0, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(&enc, &iter)) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        const auto *bytes = static_cast<const uint8_t *>(pkt->data.frame.buf);
        pkts_out->emplace_back(bytes, bytes + pkt->data.frame.sz);
        got_data = true;
      }
    }
  } while (got_data);
  aom_img_free(&img);
  img_guard.im = nullptr;
  enc_guard.ctx = nullptr;
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}

#if CONFIG_AV1_DECODER
void VerifyDecodePackets(const std::vector<std::vector<uint8_t>> &pkts,
                         unsigned int expected_w, unsigned int expected_h,
                         int expected_frames) {
  aom_codec_iface_t *const dec_iface = aom_codec_av1_dx();
  ASSERT_NE(dec_iface, nullptr);
  aom_codec_ctx_t dec;
  ASSERT_EQ(aom_codec_dec_init(&dec, dec_iface, nullptr, 0), AOM_CODEC_OK);
  EncDestroyGuard dec_guard = { &dec };
  int decoded_frames = 0;
  for (const auto &pkt : pkts) {
    ASSERT_EQ(aom_codec_decode(&dec, pkt.data(), pkt.size(), nullptr),
              AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    while (const aom_image_t *out = aom_codec_get_frame(&dec, &iter)) {
      EXPECT_EQ(out->d_w, expected_w);
      EXPECT_EQ(out->d_h, expected_h);
      ++decoded_frames;
    }
  }
  EXPECT_EQ(decoded_frames, expected_frames);
  dec_guard.ctx = nullptr;
  ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
}
#endif
}  // namespace

TEST(EncodeInternal, AllIntraPartitionArenaAndLeafFastPath) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  ASSERT_NE(iface, nullptr);

  struct Case {
    unsigned int width;
    unsigned int height;
    aom_img_fmt_t fmt;
    int monochrome;
    aom_tune_metric tuning;
    int superblock_size;
    int deltaq_mode;
    int min_part_size;
    int cpu_used;
    aom_bit_depth_t bit_depth;
    bool check_mt_parity;
  };
  static constexpr Case kCases[] = {
    { 96, 80, AOM_IMG_FMT_I420, 0, AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64, 0,
      4, 6, AOM_BITS_8, true },
    { 96, 80, AOM_IMG_FMT_I422, 0, AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64, 0,
      4, 6, AOM_BITS_8, false },
    { 84, 68, AOM_IMG_FMT_I422, 0, AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64, 0,
      8, 6, AOM_BITS_8, false },
    { 96, 80, AOM_IMG_FMT_I444, 0, AOM_TUNE_SSIM, AOM_SUPERBLOCK_SIZE_64X64, 0,
      4, 6, AOM_BITS_8, false },
    { 96, 80, AOM_IMG_FMT_I420, 0, AOM_TUNE_IQ, AOM_SUPERBLOCK_SIZE_64X64, 0, 4,
      6, AOM_BITS_8, false },
    { 96, 80, AOM_IMG_FMT_I420, 1, AOM_TUNE_SSIMULACRA2,
      AOM_SUPERBLOCK_SIZE_64X64, 0, 4, 6, AOM_BITS_8, false },
    { 96, 80, AOM_IMG_FMT_I420, 0, AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64, 0,
      8, 6, AOM_BITS_8, false },
    { 144, 144, AOM_IMG_FMT_I420, 0, AOM_TUNE_SSIM, AOM_SUPERBLOCK_SIZE_128X128,
      3, 4, 6, AOM_BITS_8, true },
    { 84, 68, AOM_IMG_FMT_I420, 0, AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64, 0,
      4, 6, AOM_BITS_8, false },
    { 96, 80, AOM_IMG_FMT_I420, 0, AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64, 3,
      4, 6, AOM_BITS_8, false },
    { 96, 80, AOM_IMG_FMT_I420, 0, AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64, 0,
      4, 5, AOM_BITS_8, false },
#if CONFIG_AV1_HIGHBITDEPTH
    { 96, 80, AOM_IMG_FMT_I42016, 0, AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64,
      0, 4, 6, AOM_BITS_10, false },
#endif
  };

  for (const Case &tc : kCases) {
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
              AOM_CODEC_OK);
    cfg.g_w = tc.width;
    cfg.g_h = tc.height;
    cfg.g_threads = 1;
    cfg.monochrome = tc.monochrome;
    cfg.rc_end_usage = AOM_Q;
    cfg.g_bit_depth = tc.bit_depth;
    cfg.g_input_bit_depth = static_cast<unsigned int>(tc.bit_depth);
    cfg.g_profile =
        (tc.fmt == AOM_IMG_FMT_I444 || tc.fmt == AOM_IMG_FMT_I44416)
            ? 1
            : ((tc.fmt == AOM_IMG_FMT_I422 || tc.fmt == AOM_IMG_FMT_I42216)
                   ? 2
                   : 0);
    const aom_codec_flags_t flags =
        tc.bit_depth > AOM_BITS_8 ? AOM_CODEC_USE_HIGHBITDEPTH : 0;

    std::vector<std::vector<uint8_t>> pkts_1t;
    ASSERT_NO_FATAL_FAILURE(EncodeFrames(
        iface, cfg, flags, tc.fmt, tc.cpu_used, tc.tuning, tc.superblock_size,
        tc.deltaq_mode, tc.min_part_size, 2, true, &pkts_1t));
    ASSERT_EQ(pkts_1t.size(), size_t{ 2 });
    EXPECT_GT(pkts_1t[0].size(), size_t{ 0 });
    EXPECT_GT(pkts_1t[1].size(), size_t{ 0 });
#if CONFIG_AV1_DECODER
    ASSERT_NO_FATAL_FAILURE(
        VerifyDecodePackets(pkts_1t, tc.width, tc.height, 2));
#endif
    if (tc.check_mt_parity) {
      cfg.g_threads = 2;
      std::vector<std::vector<uint8_t>> pkts_2t;
      ASSERT_NO_FATAL_FAILURE(EncodeFrames(
          iface, cfg, flags, tc.fmt, tc.cpu_used, tc.tuning, tc.superblock_size,
          tc.deltaq_mode, tc.min_part_size, 2, true, &pkts_2t));
      EXPECT_EQ(pkts_1t, pkts_2t);
    }
  }
}

TEST(EncodeInternal, PartitionArenaGoodInterAndSbReconfig) {
  aom_codec_iface_t *const iface = aom_codec_av1_cx();
  ASSERT_NE(iface, nullptr);

  // 1. AOM_USAGE_GOOD_QUALITY inter + lag-in-frames + 2-thread row-MT + decode
  // verification, exercising sb_pc_arena with fast_intra_sb=false, AB/4-way
  // searches, and worker thread teardown. (Also verify 1T == 2T tile-parallel
  // parity on 144x80 with row-mt=0.)
  aom_codec_enc_cfg_t cfg;
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_GOOD_QUALITY),
            AOM_CODEC_OK);
  cfg.g_w = 144;
  cfg.g_h = 80;
  cfg.g_lag_in_frames = 3;
  cfg.rc_end_usage = AOM_Q;
  cfg.g_threads = 2;
  std::vector<std::vector<uint8_t>> good_2t_rowmt;
  ASSERT_NO_FATAL_FAILURE(EncodeFrames(iface, cfg, 0, AOM_IMG_FMT_I420, 2,
                                       AOM_TUNE_PSNR, AOM_SUPERBLOCK_SIZE_64X64,
                                       0, 4, 4, false, &good_2t_rowmt));
  ASSERT_FALSE(good_2t_rowmt.empty());
#if CONFIG_AV1_DECODER
  ASSERT_NO_FATAL_FAILURE(VerifyDecodePackets(good_2t_rowmt, 144, 80, 4));
#endif
  auto encode_good_tile_parallel = [&](unsigned int threads,
                                       std::vector<std::vector<uint8_t>> *out) {
    out->clear();
    aom_codec_enc_cfg_t tcfg = cfg;
    tcfg.g_threads = threads;
    aom_codec_ctx_t tenc;
    ASSERT_EQ(aom_codec_enc_init(&tenc, iface, &tcfg, 0), AOM_CODEC_OK);
    EncDestroyGuard guard = { &tenc };
    ASSERT_EQ(aom_codec_control(&tenc, AOME_SET_CPUUSED, 2), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&tenc, AV1E_SET_TILE_COLUMNS, 1), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&tenc, AV1E_SET_ROW_MT, 0), AOM_CODEC_OK);
    aom_image_t tim;
    ASSERT_NE(aom_img_alloc(&tim, AOM_IMG_FMT_I420, tcfg.g_w, tcfg.g_h, 16),
              nullptr);
    ImgFreeGuard im_guard = { &tim };
    auto grab = [&]() {
      aom_codec_iter_t it = nullptr;
      bool got = false;
      while (const aom_codec_cx_pkt_t *p = aom_codec_get_cx_data(&tenc, &it)) {
        if (p->kind == AOM_CODEC_CX_FRAME_PKT) {
          const auto *b = static_cast<const uint8_t *>(p->data.frame.buf);
          out->emplace_back(b, b + p->data.frame.sz);
          got = true;
        }
      }
      return got;
    };
    for (int f = 0; f < 4; ++f) {
      FillTexturedImage(&tim, 0, f);
      ASSERT_EQ(aom_codec_encode(&tenc, &tim, f, 1, 0), AOM_CODEC_OK);
      grab();
    }
    do {
      ASSERT_EQ(aom_codec_encode(&tenc, nullptr, -1, 0, 0), AOM_CODEC_OK);
    } while (grab());
    aom_img_free(&tim);
    im_guard.im = nullptr;
    guard.ctx = nullptr;
    ASSERT_EQ(aom_codec_destroy(&tenc), AOM_CODEC_OK);
  };
  std::vector<std::vector<uint8_t>> good_tile_1t, good_tile_2t;
  ASSERT_NO_FATAL_FAILURE(encode_good_tile_parallel(1, &good_tile_1t));
  ASSERT_NO_FATAL_FAILURE(encode_good_tile_parallel(2, &good_tile_2t));
  EXPECT_EQ(good_tile_1t, good_tile_2t);
#if CONFIG_AV1_DECODER
  ASSERT_NO_FATAL_FAILURE(VerifyDecodePackets(good_tile_2t, 144, 80, 4));
#endif

  // 2. Dynamic resolution reconfig (96x80 -> 144x144) via
  // aom_codec_enc_config_set(), exercising av1_change_config() pc_root and
  // sb_pc_arena teardown with 64x64 superblocks and multi-thread encoding.
  ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
            AOM_CODEC_OK);
  cfg.g_w = 96;
  cfg.g_h = 80;
  cfg.g_threads = 2;
  cfg.rc_end_usage = AOM_Q;
  aom_codec_ctx_t enc;
  ASSERT_EQ(aom_codec_enc_init(&enc, iface, &cfg, 0), AOM_CODEC_OK);
  EncDestroyGuard enc_guard = { &enc };
  ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 6), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_SUPERBLOCK_SIZE,
                              AOM_SUPERBLOCK_SIZE_64X64),
            AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, 1), AOM_CODEC_OK);
  ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, 1), AOM_CODEC_OK);

  auto drain_pkts = [](aom_codec_ctx_t *codec,
                       std::vector<std::vector<uint8_t>> *out) {
    aom_codec_iter_t it = nullptr;
    while (const aom_codec_cx_pkt_t *pkt = aom_codec_get_cx_data(codec, &it)) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        const auto *b = static_cast<const uint8_t *>(pkt->data.frame.buf);
        out->emplace_back(b, b + pkt->data.frame.sz);
      }
    }
  };

  aom_image_t img1;
  ASSERT_NE(aom_img_alloc(&img1, AOM_IMG_FMT_I420, 96, 80, 16), nullptr);
  ImgFreeGuard img1_guard = { &img1 };
  FillTexturedImage(&img1, 0, 0);
  ASSERT_EQ(aom_codec_encode(&enc, &img1, 0, 1, 0), AOM_CODEC_OK);
  std::vector<std::vector<uint8_t>> pkts1;
  drain_pkts(&enc, &pkts1);
  ASSERT_EQ(pkts1.size(), size_t{ 1 });

  cfg.g_w = 144;
  cfg.g_h = 144;
  ASSERT_EQ(aom_codec_enc_config_set(&enc, &cfg), AOM_CODEC_OK);
  aom_image_t img2;
  ASSERT_NE(aom_img_alloc(&img2, AOM_IMG_FMT_I420, 144, 144, 16), nullptr);
  ImgFreeGuard img2_guard = { &img2 };
  FillTexturedImage(&img2, 0, 1);
  ASSERT_EQ(aom_codec_encode(&enc, &img2, 1, 1, 0), AOM_CODEC_OK);
  std::vector<std::vector<uint8_t>> pkts2;
  drain_pkts(&enc, &pkts2);
  ASSERT_EQ(aom_codec_encode(&enc, nullptr, -1, 0, 0), AOM_CODEC_OK);
  drain_pkts(&enc, &pkts2);
  ASSERT_EQ(pkts2.size(), size_t{ 1 });
#if CONFIG_AV1_DECODER
  ASSERT_NO_FATAL_FAILURE(VerifyDecodePackets(pkts1, 96, 80, 1));
  ASSERT_NO_FATAL_FAILURE(VerifyDecodePackets(pkts2, 144, 144, 1));
#endif
  aom_img_free(&img2);
  img2_guard.im = nullptr;
  aom_img_free(&img1);
  img1_guard.im = nullptr;
  enc_guard.ctx = nullptr;
  ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
}
#endif  // !CONFIG_REALTIME_ONLY

void RunCyclicRefreshSetup(AV1_COMP *cpi, std::vector<int8_t> *cr_map,
                           aom_rc_mode mode, int speed, int width, int height,
                           int frame_target) {
  cpi->oxcf.rc_cfg.mode = mode;
  cpi->oxcf.speed = speed;
  cpi->oxcf.frm_dim_cfg.width = width;
  cpi->oxcf.frm_dim_cfg.height = height;
  cpi->common.width = width;
  cpi->common.height = height;
  cpi->cyclic_refresh->sb_index = 0;
  cpi->cyclic_refresh->apply_cyclic_refresh = 1;
  std::fill(cr_map->begin(), cr_map->end(), 0);
  av1_rc_set_frame_target(cpi, frame_target, width, height);
  av1_cyclic_refresh_setup(cpi);
}

// Reproduces b/588102265: cyclic refresh thresh_rate_sb must preserve
// fractional bits/SB64 without truncating low bitrate targets to 0.
TEST_F(CyclicRefreshTest, ThreshRateSbPreservesFractionalPrecision) {
  // Low bitrate targets where integer sb64_target_rate truncates to 0:
  // 1280x720 (< 225 bits), 1920x1080 (< 506 bits), 3840x2160 (< 2025 bits).
  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 10, 1280, 720, 200);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);
  EXPECT_EQ(cr_.thresh_rate_sb, (int64_t{ 200 } << 22) / (1280LL * 720));
  EXPECT_GT(cr_.thresh_rate_sb, 0);

  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 10, 1920, 1080, 400);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);
  EXPECT_EQ(cr_.thresh_rate_sb, (int64_t{ 400 } << 22) / (1920LL * 1080));
  EXPECT_GT(cr_.thresh_rate_sb, 0);

  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 10, 3840, 2160, 1666);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);
  EXPECT_EQ(cr_.thresh_rate_sb, (int64_t{ 1666 } << 22) / (3840LL * 2160));
  EXPECT_GT(cr_.thresh_rate_sb, 0);

  // Mid-bitrate 4K frame should also preserve fractional bits/SB64.
  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 10, 3840, 2160, 10000);
  EXPECT_EQ(cr_.thresh_rate_sb, (int64_t{ 10000 } << 22) / (3840LL * 2160));

  // Very high target bitrate: ensure no 64-bit overflow at INT_MAX.
  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 10, 640, 360, INT_MAX);
  EXPECT_EQ(cr_.thresh_rate_sb,
            (static_cast<int64_t>(INT_MAX) << 22) / (640LL * 360));

  // Constrained quality (AOM_CQ) still applies the scaled bitrate threshold.
  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CQ, 10, 1920, 1080, 400);
  EXPECT_EQ(cr_.thresh_rate_sb, (int64_t{ 400 } << 22) / (1920LL * 1080));
}

TEST_F(CyclicRefreshTest, FrameTargetHandlesNonPositiveAndLargeDimensions) {
  // Zero and negative targets yield 0 without shifting negative values.
  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 10, 640, 360, 0);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);
  EXPECT_EQ(cr_.thresh_rate_sb, 0);

  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 10, 640, 360, -100);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);
  EXPECT_EQ(cr_.thresh_rate_sb, 0);

  // Large frame dimensions (width * height > INT_MAX) avoid 32-bit overflow.
  av1_rc_set_frame_target(cpi_.get(), 1000000, 50000, 50000);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 1);

  // Zero or negative frame dimensions do not divide by zero.
  av1_rc_set_frame_target(cpi_.get(), 1000, 0, 0);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);
  av1_rc_set_frame_target(cpi_.get(), 1000, -640, -360);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);

  // Scaled VBR mode exercises resize_rate_factor() without 32-bit overflow
  // or divide-by-zero/NaN/-Inf UB.
  cpi_->oxcf.rc_cfg.mode = AOM_VBR;
  cpi_->common.render_width = 640;
  cpi_->common.render_height = 480;
  cpi_->common.superres_upscaled_width = 320;
  cpi_->common.superres_upscaled_height = 240;

  cpi_->oxcf.frm_dim_cfg.width = 50000;
  cpi_->oxcf.frm_dim_cfg.height = 50000;
  av1_rc_set_frame_target(cpi_.get(), 1000000, 50000, 50000);
  EXPECT_EQ(cpi_->rc.this_frame_target, 1000000);
  EXPECT_EQ(cpi_->rc.sb64_target_rate, 1);

  cpi_->oxcf.frm_dim_cfg.width = 60000;
  cpi_->oxcf.frm_dim_cfg.height = 60000;
  av1_rc_set_frame_target(cpi_.get(), 1000, 30000, 30000);
  EXPECT_EQ(cpi_->rc.this_frame_target, 4000);

  for (int target : { 0, -100, 1000 }) {
    av1_rc_set_frame_target(cpi_.get(), target, 0, 0);
    EXPECT_EQ(cpi_->rc.this_frame_target, target);
    EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);
    av1_rc_set_frame_target(cpi_.get(), target, -640, -360);
    EXPECT_EQ(cpi_->rc.this_frame_target, target);
    EXPECT_EQ(cpi_->rc.sb64_target_rate, 0);
  }
}

TEST_F(CyclicRefreshTest,
       ConstantQualityRateCorrectionAdjustsWhenFrameTargetZero) {
  cpi_->common.quant_params.base_qindex = 120;
  cpi_->common.mi_params.MBs = 100;
  cpi_->common.seg.enabled = 1;
  cr_.apply_cyclic_refresh = 1;
  cr_.actual_num_seg1_blocks = 80;
  cr_.actual_num_seg2_blocks = 20;
  cr_.qindex_delta[1] = -20;
  cr_.qindex_delta[2] = -30;
  cpi_->rc.is_src_frame_alt_ref = 0;

  const int est_bits = av1_cyclic_refresh_estimate_bits_at_q(cpi_.get(), 1.0);
  ASSERT_GT(est_bits, 1000);

  // Overshoot with this_frame_target = 0: AOM_CBR skips adjustments while
  // AOM_Q updates cyclic refresh adaptation.
  cpi_->rc.this_frame_target = 0;
  cpi_->rc.projected_frame_size = est_bits * 2;
  cpi_->oxcf.rc_cfg.mode = AOM_CBR;
  cr_.percent_refresh_adjustment = 0;
  cr_.rate_ratio_qdelta_adjustment = 0.1;
  cpi_->ppi->p_rc.rate_correction_factors[INTER_NORMAL] = 1.0;
  av1_rc_update_rate_correction_factors(cpi_.get(), 0, 640, 480);
  EXPECT_EQ(cr_.percent_refresh_adjustment, 0);
  EXPECT_DOUBLE_EQ(cr_.rate_ratio_qdelta_adjustment, 0.1);

  cpi_->oxcf.rc_cfg.mode = AOM_Q;
  cpi_->ppi->p_rc.rate_correction_factors[INTER_NORMAL] = 1.0;
  av1_rc_update_rate_correction_factors(cpi_.get(), 0, 640, 480);
  EXPECT_EQ(cr_.percent_refresh_adjustment, -1);
  EXPECT_DOUBLE_EQ(cr_.rate_ratio_qdelta_adjustment, 0.05);

  // Undershoot in AOM_Q with this_frame_target = 0 also adjusts parameters.
  cpi_->rc.projected_frame_size = est_bits / 4;
  cr_.percent_refresh_adjustment = 0;
  cr_.rate_ratio_qdelta_adjustment = 0.1;
  cpi_->ppi->p_rc.rate_correction_factors[INTER_NORMAL] = 1.0;
  av1_rc_update_rate_correction_factors(cpi_.get(), 0, 640, 480);
  EXPECT_EQ(cr_.percent_refresh_adjustment, 1);
  EXPECT_DOUBLE_EQ(cr_.rate_ratio_qdelta_adjustment, 0.15);
}

TEST_F(CyclicRefreshTest, ConstantQualityThreshRateIgnoresTargetBitrate) {
  // Constant quality (AOM_Q) mode: thresh_rate_sb must not depend on the unused
  // target bitrate, while thresh_dist_sb remains derived from base_qindex.
  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_Q, 10, 640, 360, 0);
  EXPECT_EQ(cr_.thresh_rate_sb, INT64_MAX);
  EXPECT_GT(cr_.thresh_dist_sb, 0);

  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_Q, 10, 3840, 2160, 1666);
  EXPECT_EQ(cr_.thresh_rate_sb, INT64_MAX);
  EXPECT_GT(cr_.thresh_dist_sb, 0);
}

TEST_F(CyclicRefreshTest, ConstantQualityLowResIgnoresAvgFrameBandwidth) {
  // Low-resolution AOM_Q ignores unused avg_frame_bandwidth = 0.
  cpi_->oxcf.rc_cfg.mode = AOM_Q;
  cpi_->common.width = 256;
  cpi_->common.height = 256;
  cpi_->rc.avg_frame_bandwidth = 0;
  av1_cyclic_refresh_update_parameters(cpi_.get());
  EXPECT_EQ(cr_.motion_thresh, 32);
  EXPECT_EQ(cr_.rate_boost_fac, 15);
  EXPECT_EQ(cr_.max_qdelta_perc, 50);
}

TEST_F(CyclicRefreshTest, ThreshRateBypassedAtLowSpeedOrLowResolution) {
  // Low speed and low resolution keep both thresholds bypassed.
  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 7, 1280, 720, 200);
  EXPECT_EQ(cr_.thresh_rate_sb, INT64_MAX);
  EXPECT_EQ(cr_.thresh_dist_sb, 0);

  RunCyclicRefreshSetup(cpi_.get(), &cr_map_, AOM_CBR, 10, 320, 240, 200);
  EXPECT_EQ(cr_.thresh_rate_sb, INT64_MAX);
  EXPECT_EQ(cr_.thresh_dist_sb, 0);
}

#if !CONFIG_REALTIME_ONLY
// Exercise rd_use_partition_intra_direct_sb() and its tx_type_mutated rollback
// path (with disable_trellis_quant=1) across non-8-aligned partial edge SBs,
// chroma formats (I420/I422/I444, and monochrome, which bypasses the direct
// path unless intra_dct_only=1 or lossless=1), 8-bit & 10-bit, high-QP
// textured content, and 1T == 2T / row-MT 2T == 4T parity.
TEST(EncodeInternal, IntraDirectSbEncodingMatchesMultiThread) {
  struct ConfigCase {
    aom_img_fmt_t fmt;
    int bit_depth;
    bool monochrome;
    bool intra_dct_only;
    bool lossless;
    int cq_level;
    int width;
    int height;
  };
  const ConfigCase kCases[] = {
    { AOM_IMG_FMT_I420, 8, false, false, false, 32, 137, 135 },
    { AOM_IMG_FMT_I420, 8, false, false, false, 55, 137, 135 },
    { AOM_IMG_FMT_I420, 8, false, false, false, 63, 137, 135 },
    { AOM_IMG_FMT_I420, 8, true, false, false, 55, 137, 135 },
    { AOM_IMG_FMT_I420, 8, true, true, false, 55, 137, 135 },
    { AOM_IMG_FMT_I420, 8, true, false, true, 55, 137, 135 },
    { AOM_IMG_FMT_I422, 8, false, false, false, 48, 136, 135 },
    { AOM_IMG_FMT_I444, 8, false, false, false, 48, 137, 135 },
#if CONFIG_AV1_HIGHBITDEPTH
    { AOM_IMG_FMT_I42016, 10, false, false, false, 50, 137, 135 },
#endif
  };

  auto encode_once = [](const ConfigCase &tc, unsigned int threads, int row_mt,
                        int tile_cols, std::vector<uint8_t> *bitstream) {
    aom_codec_iface_t *iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t cfg;
    ASSERT_EQ(aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_ALL_INTRA),
              AOM_CODEC_OK);
    cfg.g_w = static_cast<unsigned int>(tc.width);
    cfg.g_h = static_cast<unsigned int>(tc.height);
    cfg.g_threads = threads;
    cfg.g_bit_depth = static_cast<aom_bit_depth_t>(tc.bit_depth);
    cfg.g_input_bit_depth = static_cast<unsigned int>(tc.bit_depth);
    cfg.g_profile = (tc.fmt == AOM_IMG_FMT_I444)   ? 1
                    : (tc.fmt == AOM_IMG_FMT_I422) ? 2
                                                   : 0;
    cfg.monochrome = tc.monochrome;
    cfg.rc_end_usage = AOM_Q;

    aom_codec_ctx_t enc;
    ASSERT_EQ(
        aom_codec_enc_init(&enc, iface, &cfg,
                           tc.bit_depth > 8 ? AOM_CODEC_USE_HIGHBITDEPTH : 0),
        AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CPUUSED, 7), AOM_CODEC_OK);
    // The direct path requires NO_TRELLIS_OPT; ALL_INTRA defaults to
    // disable_trellis_quant=3 (NO_ESTIMATE_YRD_TRELLIS_OPT).
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_DISABLE_TRELLIS_QUANT, 1),
              AOM_CODEC_OK);
    if (tc.intra_dct_only) {
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_INTRA_DCT_ONLY, 1),
                AOM_CODEC_OK);
    }
    if (tc.lossless) {
      ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_LOSSLESS, 1U), AOM_CODEC_OK);
    }
    ASSERT_EQ(aom_codec_control(&enc, AOME_SET_CQ_LEVEL, tc.cq_level),
              AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_DELTAQ_MODE, 0), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_ROW_MT, row_mt), AOM_CODEC_OK);
    ASSERT_EQ(aom_codec_control(&enc, AV1E_SET_TILE_COLUMNS, tile_cols),
              AOM_CODEC_OK);

    aom_image_t img;
    ASSERT_NE(aom_img_alloc(&img, tc.fmt, tc.width, tc.height, 16), nullptr);
    libaom_test::ACMRandom rnd(libaom_test::ACMRandom::DeterministicSeed());
    const int num_planes = tc.monochrome ? 1 : 3;
    const int max_val = (1 << tc.bit_depth) - 1;
    for (int p = 0; p < num_planes; ++p) {
      const int pw = aom_img_plane_width(&img, p);
      const int ph = aom_img_plane_height(&img, p);
      for (int r = 0; r < ph; ++r) {
        if (tc.bit_depth > 8) {
          uint16_t *row =
              reinterpret_cast<uint16_t *>(img.planes[p] + r * img.stride[p]);
          for (int c = 0; c < pw; ++c) {
            row[c] = static_cast<uint16_t>(
                ((r * 7 + c * 11 + (rnd.Rand8() & 63)) << (tc.bit_depth - 8)) &
                max_val);
          }
        } else {
          uint8_t *row = img.planes[p] + r * img.stride[p];
          for (int c = 0; c < pw; ++c) {
            row[c] = static_cast<uint8_t>(
                (r * 7 + c * 11 + (rnd.Rand8() & 63)) & 0xFF);
          }
        }
      }
    }

    bitstream->clear();
    ASSERT_EQ(aom_codec_encode(&enc, &img, 0, 1, 0), AOM_CODEC_OK);
    aom_codec_iter_t iter = nullptr;
    const aom_codec_cx_pkt_t *pkt = nullptr;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        const auto *data = static_cast<const uint8_t *>(pkt->data.frame.buf);
        bitstream->insert(bitstream->end(), data, data + pkt->data.frame.sz);
      }
    }
    ASSERT_EQ(aom_codec_encode(&enc, nullptr, 0, 0, 0), AOM_CODEC_OK);
    iter = nullptr;
    while ((pkt = aom_codec_get_cx_data(&enc, &iter)) != nullptr) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        const auto *data = static_cast<const uint8_t *>(pkt->data.frame.buf);
        bitstream->insert(bitstream->end(), data, data + pkt->data.frame.sz);
      }
    }
    aom_img_free(&img);
    ASSERT_EQ(aom_codec_destroy(&enc), AOM_CODEC_OK);
    ASSERT_FALSE(bitstream->empty());
  };

  for (const auto &tc : kCases) {
    SCOPED_TRACE(testing::Message()
                 << "fmt=" << tc.fmt << " bd=" << tc.bit_depth << " mono="
                 << tc.monochrome << " dct_only=" << tc.intra_dct_only
                 << " lossless=" << tc.lossless << " cq=" << tc.cq_level);
    std::vector<uint8_t> bs_1t;
    std::vector<uint8_t> bs_2t;
    ASSERT_NO_FATAL_FAILURE(encode_once(tc, 1, 0, 1, &bs_1t));
    ASSERT_NO_FATAL_FAILURE(encode_once(tc, 2, 0, 1, &bs_2t));
    EXPECT_EQ(bs_1t, bs_2t);
    std::vector<uint8_t> bs_rowmt_2t;
    std::vector<uint8_t> bs_rowmt_4t;
    ASSERT_NO_FATAL_FAILURE(encode_once(tc, 2, 1, 0, &bs_rowmt_2t));
    ASSERT_NO_FATAL_FAILURE(encode_once(tc, 4, 1, 0, &bs_rowmt_4t));
    EXPECT_EQ(bs_rowmt_2t, bs_rowmt_4t);
#if CONFIG_AV1_DECODER
    for (const auto *bs : { &bs_1t, &bs_rowmt_2t }) {
      aom_codec_ctx_t dec;
      aom_codec_dec_cfg_t dec_cfg = {};
      dec_cfg.allow_lowbitdepth = 1;
      ASSERT_EQ(aom_codec_dec_init(&dec, aom_codec_av1_dx(), &dec_cfg, 0),
                AOM_CODEC_OK);
      ASSERT_EQ(aom_codec_decode(&dec, bs->data(), bs->size(), nullptr),
                AOM_CODEC_OK);
      aom_codec_iter_t iter = nullptr;
      const aom_image_t *decoded = aom_codec_get_frame(&dec, &iter);
      ASSERT_NE(decoded, nullptr);
      EXPECT_EQ(decoded->d_w, static_cast<unsigned int>(tc.width));
      EXPECT_EQ(decoded->d_h, static_cast<unsigned int>(tc.height));
      ASSERT_EQ(aom_codec_destroy(&dec), AOM_CODEC_OK);
    }
#endif  // CONFIG_AV1_DECODER
  }
}
#endif  // !CONFIG_REALTIME_ONLY

}  // namespace
