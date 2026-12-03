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

#include <assert.h>
#include <stdint.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "av1/common/blockd.h"
#include "av1/common/common_data.h"
#include "av1/common/enums.h"
#include "av1/encoder/block.h"
// Required by nonrd_opt.h inline helpers.
#include "av1/common/reconinter.h"
#include "av1/encoder/encodemv.h"
#include "av1/encoder/nonrd_opt.h"

// Kept in a separate TU so *_c RTCD wrappers stay out of nonrd_opt.o on
// non-NEON targets. When HAVE_NEON is enabled, delegate to *_generic() rather
// than av1_block_yrd*() to avoid recursing back through RTCD.
void av1_nonrd_block_yrd_lbd_8x8_c(MACROBLOCK *x, RD_STATS *this_rdc,
                                   int *skippable, BLOCK_SIZE bsize) {
  assert(bsize < BLOCK_SIZES_ALL);
  assert(!is_cur_buf_hbd(&x->e_mbd));
  assert(block_size_wide[bsize] >= 8 && block_size_high[bsize] >= 8);
  assert(x->e_mbd.mb_to_right_edge >= 0 || block_size_wide[bsize] < 16);
#if HAVE_NEON
  av1_block_yrd_generic(x, this_rdc, skippable, bsize, TX_8X8);
#else
  av1_block_yrd(x, this_rdc, skippable, bsize, TX_8X8);
#endif  // HAVE_NEON
}

void av1_nonrd_block_yrd_lbd_16x16_c(MACROBLOCK *x, RD_STATS *this_rdc,
                                     int *skippable, BLOCK_SIZE bsize) {
  assert(bsize < BLOCK_SIZES_ALL);
  assert(!is_cur_buf_hbd(&x->e_mbd));
  assert(block_size_wide[bsize] >= 16 && block_size_high[bsize] >= 16);
#if HAVE_NEON
  av1_block_yrd_generic(x, this_rdc, skippable, bsize, TX_16X16);
#else
  av1_block_yrd(x, this_rdc, skippable, bsize, TX_16X16);
#endif  // HAVE_NEON
}

void av1_nonrd_block_yrd_idtx_lbd_c(MACROBLOCK *x,
                                    const uint8_t *const pred_buf,
                                    int pred_stride, RD_STATS *this_rdc,
                                    int *skippable, BLOCK_SIZE bsize,
                                    TX_SIZE tx_size) {
  assert(bsize < BLOCK_SIZES_ALL);
  assert(!is_cur_buf_hbd(&x->e_mbd));
  assert(tx_size == TX_4X4 || tx_size == TX_8X8 || tx_size == TX_16X16);
  assert(block_size_wide[bsize] >= tx_size_wide[tx_size] &&
         block_size_high[bsize] >= tx_size_high[tx_size]);
#if HAVE_NEON
  av1_block_yrd_idtx_generic(x, pred_buf, pred_stride, this_rdc, skippable,
                             bsize, tx_size);
#else
  av1_block_yrd_idtx(x, pred_buf, pred_stride, this_rdc, skippable, bsize,
                     tx_size);
#endif  // HAVE_NEON
}
