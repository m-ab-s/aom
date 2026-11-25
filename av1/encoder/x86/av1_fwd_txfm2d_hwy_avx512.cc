/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#define HWY_BASELINE_TARGETS HWY_AVX3_DL
#define HWY_BROKEN_32BIT 0

#include "av1/encoder/av1_fwd_txfm2d_hwy.h"

FOR_EACH_TXFM2D(MAKE_HIGHBD_TXFM2D, avx512)

#if HAVE_AVX2
namespace {
template <TX_SIZE TxSize>
HWY_ATTR HWY_NOINLINE void LowbdForwardTransform2D(const int16_t *src_diff,
                                                   tran_low_t *coeff,
                                                   int diff_stride,
                                                   TX_TYPE tx_type) {
  static_assert(TxSize != TX_4X4, "TX_4X4 must handle lossless WHT");
  HWY_NAMESPACE::ForwardTransform2D<TxSize, int16_t>(src_diff, coeff,
                                                     diff_stride, tx_type);
}
}  // namespace

HWY_ATTR void av1_lowbd_fwd_txfm_avx512(const int16_t *src_diff,
                                        tran_low_t *coeff, int diff_stride,
                                        TxfmParam *txfm_param) {
  assert(txfm_param->tx_size < TX_SIZES_ALL);
  assert(!txfm_param->lossless || txfm_param->tx_size == TX_4X4);
  switch (txfm_param->tx_size) {
    case TX_32X32:
      LowbdForwardTransform2D<TX_32X32>(src_diff, coeff, diff_stride,
                                        txfm_param->tx_type);
      break;
    case TX_64X64:
      LowbdForwardTransform2D<TX_64X64>(src_diff, coeff, diff_stride,
                                        txfm_param->tx_type);
      break;
    case TX_16X32:
      LowbdForwardTransform2D<TX_16X32>(src_diff, coeff, diff_stride,
                                        txfm_param->tx_type);
      break;
    case TX_32X16:
      LowbdForwardTransform2D<TX_32X16>(src_diff, coeff, diff_stride,
                                        txfm_param->tx_type);
      break;
    case TX_32X64:
      LowbdForwardTransform2D<TX_32X64>(src_diff, coeff, diff_stride,
                                        txfm_param->tx_type);
      break;
    case TX_64X32:
      LowbdForwardTransform2D<TX_64X32>(src_diff, coeff, diff_stride,
                                        txfm_param->tx_type);
      break;
    case TX_8X32:
      LowbdForwardTransform2D<TX_8X32>(src_diff, coeff, diff_stride,
                                       txfm_param->tx_type);
      break;
    case TX_32X8:
      LowbdForwardTransform2D<TX_32X8>(src_diff, coeff, diff_stride,
                                       txfm_param->tx_type);
      break;
    case TX_16X64:
      LowbdForwardTransform2D<TX_16X64>(src_diff, coeff, diff_stride,
                                        txfm_param->tx_type);
      break;
    case TX_64X16:
      LowbdForwardTransform2D<TX_64X16>(src_diff, coeff, diff_stride,
                                        txfm_param->tx_type);
      break;
    default:
      av1_lowbd_fwd_txfm_avx2(src_diff, coeff, diff_stride, txfm_param);
      break;
  }
}
#else
MAKE_LOWBD_TXFM2D_DISPATCH(avx512)
#endif
