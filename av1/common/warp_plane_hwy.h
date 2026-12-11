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

#ifndef AOM_AV1_COMMON_WARP_PLANE_HWY_H_
#define AOM_AV1_COMMON_WARP_PLANE_HWY_H_

#include <cstdint>

#include "av1/common/warped_motion.h"
#include "config/av1_rtcd.h"
#include "hwy/highway.h"

#if defined(__GNUC__) || defined(__clang__)
#define AOM_WARP_HOT __attribute__((hot))
#else
#define AOM_WARP_HOT
#endif

HWY_BEFORE_NAMESPACE();

namespace {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

constexpr hn::ScalableTag<uint8_t> uint8xN_tag;
constexpr hn::ScalableTag<uint16_t> uint16xN_tag;

constexpr hn::ScalableTag<int16_t> int16xN_tag;
constexpr hn::ScalableTag<int32_t> int32xN_tag;
constexpr hn::ScalableTag<int64_t> int64xN_tag;

constexpr hn::CappedTag<uint8_t, 32> uint8x32_tag;
constexpr hn::CappedTag<int16_t, 16> int16x16_tag;

constexpr hn::FixedTag<uint8_t, 4> uint8x4_tag;
constexpr hn::FixedTag<uint8_t, 8> uint8x8_tag;
constexpr hn::FixedTag<uint8_t, 16> uint8x16_tag;
constexpr hn::FixedTag<uint16_t, 4> uint16x4_tag;
constexpr hn::FixedTag<uint16_t, 8> uint16x8_tag;

constexpr hn::FixedTag<int8_t, 8> int8x8_tag;
constexpr hn::FixedTag<int8_t, 16> int8x16_tag;
constexpr hn::FixedTag<int16_t, 8> int16x8_tag;
constexpr hn::FixedTag<int32_t, 4> int32x4_tag;
constexpr hn::FixedTag<int64_t, 2> int64x2_tag;

HWY_ATTR HWY_INLINE hn::Vec<decltype(uint8xN_tag)> GetShuffle0() {
  return hn::Dup128VecFromValues(
      uint8xN_tag, 0, 2, 2, 4, 4, 6, 6, 8, 1, 3, 3, 5, 5, 7, 7, 9  //
  );
}
HWY_ATTR HWY_INLINE hn::Vec<decltype(uint8xN_tag)> GetShuffle1() {
  return hn::Dup128VecFromValues(
      uint8xN_tag, 4, 6, 6, 8, 8, 10, 10, 12, 5, 7, 7, 9, 9, 11, 11, 13  //
  );
}
HWY_ATTR HWY_INLINE hn::Vec<decltype(uint8xN_tag)> GetShuffle2() {
  return hn::Dup128VecFromValues(
      uint8xN_tag, 1, 3, 3, 5, 5, 7, 7, 9, 2, 4, 4, 6, 6, 8, 8, 10  //
  );
}
HWY_ATTR HWY_INLINE hn::Vec<decltype(uint8xN_tag)> GetShuffle3() {
  return hn::Dup128VecFromValues(
      uint8xN_tag, 5, 7, 7, 9, 9, 11, 11, 13, 6, 8, 8, 10, 10, 12, 12, 14  //
  );
}

using IVec16 = hn::Vec<decltype(int16xN_tag)>;
using IVec32 = hn::Vec<decltype(int32xN_tag)>;
using IVec8x16 = hn::Vec<decltype(int8x16_tag)>;

template <typename D>
HWY_ATTR HWY_INLINE void FilterPixelsHorizontal(
    D tag, const hn::VFromD<D> &src, int16_t *HWY_RESTRICT horz_out,
    const hn::VFromD<hn::Repartition<int8_t, D>> &coeff0,
    const hn::VFromD<hn::Repartition<int8_t, D>> &coeff1,
    const hn::VFromD<hn::Repartition<int8_t, D>> &coeff2,
    const hn::VFromD<hn::Repartition<int8_t, D>> &coeff3,
    const IVec16 &round_const, int shift, int row) {
  constexpr hn::Repartition<int16_t, D> result_tag;
  constexpr hn::Repartition<uint16_t, D> unsigned_result_tag;

  const auto src_0 =
      hn::TableLookupBytes(src, hn::ResizeBitCast(tag, GetShuffle0()));
  const auto src_1 =
      hn::TableLookupBytes(src, hn::ResizeBitCast(tag, GetShuffle1()));
  const auto src_2 =
      hn::TableLookupBytes(src, hn::ResizeBitCast(tag, GetShuffle2()));
  const auto src_3 =
      hn::TableLookupBytes(src, hn::ResizeBitCast(tag, GetShuffle3()));

  const auto res_02 = hn::SatWidenMulPairwiseAdd(result_tag, src_0, coeff0);
  const auto res_46 = hn::SatWidenMulPairwiseAdd(result_tag, src_1, coeff1);
  const auto res_13 = hn::SatWidenMulPairwiseAdd(result_tag, src_2, coeff2);
  const auto res_57 = hn::SatWidenMulPairwiseAdd(result_tag, src_3, coeff3);

  const auto res_even = hn::Add(res_02, res_46);
  const auto res_odd = hn::Add(res_13, res_57);

  const auto res = hn::Add(hn::Add(res_even, res_odd),
                           hn::ResizeBitCast(result_tag, round_const));

  hn::Store(hn::BitCast(result_tag,
                        hn::ShiftRightSame(
                            hn::BitCast(unsigned_result_tag, res), shift)),
            result_tag, horz_out + row * hn::MaxLanes(int16x8_tag));
}

HWY_ATTR HWY_INLINE IVec8x16 LoadAV1Filter8Bit(unsigned int offset) {
  const int8_t *HWY_RESTRICT filter_ptr = &av1_filter_8bit[0][0];
  return hn::LoadN(int8x16_tag,
                   filter_ptr + (offset >> WARPEDDIFF_PREC_BITS) * 8, 8);
}

template <typename D>
HWY_ATTR HWY_INLINE hn::VFromD<D> LoadAV1Filter8BitLower(D int8_tag,
                                                         unsigned int offset) {
  const int8_t *HWY_RESTRICT filter_ptr = &av1_filter_8bit[0][0];
  return hn::LoadN(int8_tag, filter_ptr + (offset >> WARPEDDIFF_PREC_BITS) * 8,
                   8);
}

template <int Block, typename D>
HWY_ATTR HWY_INLINE hn::VFromD<D> LoadAV1Filter8BitUpper(D int8_tag,
                                                         unsigned int offset,
                                                         hn::VFromD<D> src) {
  (void)int8_tag;
  const int8_t *HWY_RESTRICT filter_ptr = &av1_filter_8bit[0][0];
  return hn::InsertBlock<Block>(
      src, hn::LoadN(int8x16_tag,
                     filter_ptr + (offset >> WARPEDDIFF_PREC_BITS) * 8, 8));
}

template <typename D>
HWY_ATTR HWY_INLINE void PrepareHorizontalFilterCoefficients(
    D int16_tag, int alpha, int beta, int sx,
    hn::VFromD<hn::Repartition<int8_t, D>> &coeff0,
    hn::VFromD<hn::Repartition<int8_t, D>> &coeff1,
    hn::VFromD<hn::Repartition<int8_t, D>> &coeff2,
    hn::VFromD<hn::Repartition<int8_t, D>> &coeff3) {
  constexpr auto int8_tag = hn::Repartition<int8_t, D>();
  constexpr auto int32_tag = hn::Repartition<int32_t, D>();
  constexpr auto int64_tag = hn::Repartition<int64_t, D>();

  auto tmp_0 = LoadAV1Filter8BitLower(int8_tag, sx + 0 * alpha);
  auto tmp_1 = LoadAV1Filter8BitLower(int8_tag, sx + 1 * alpha);
  auto tmp_2 = LoadAV1Filter8BitLower(int8_tag, sx + 2 * alpha);
  auto tmp_3 = LoadAV1Filter8BitLower(int8_tag, sx + 3 * alpha);
  auto tmp_4 = LoadAV1Filter8BitLower(int8_tag, sx + 4 * alpha);
  auto tmp_5 = LoadAV1Filter8BitLower(int8_tag, sx + 5 * alpha);
  auto tmp_6 = LoadAV1Filter8BitLower(int8_tag, sx + 6 * alpha);
  auto tmp_7 = LoadAV1Filter8BitLower(int8_tag, sx + 7 * alpha);

  if constexpr (int16_tag.MaxBlocks() >= 2) {
    tmp_0 = LoadAV1Filter8BitUpper<1>(int8_tag, sx + beta + 0 * alpha, tmp_0);
    tmp_1 = LoadAV1Filter8BitUpper<1>(int8_tag, sx + beta + 1 * alpha, tmp_1);
    tmp_2 = LoadAV1Filter8BitUpper<1>(int8_tag, sx + beta + 2 * alpha, tmp_2);
    tmp_3 = LoadAV1Filter8BitUpper<1>(int8_tag, sx + beta + 3 * alpha, tmp_3);
    tmp_4 = LoadAV1Filter8BitUpper<1>(int8_tag, sx + beta + 4 * alpha, tmp_4);
    tmp_5 = LoadAV1Filter8BitUpper<1>(int8_tag, sx + beta + 5 * alpha, tmp_5);
    tmp_6 = LoadAV1Filter8BitUpper<1>(int8_tag, sx + beta + 6 * alpha, tmp_6);
    tmp_7 = LoadAV1Filter8BitUpper<1>(int8_tag, sx + beta + 7 * alpha, tmp_7);
  }

  if constexpr (int16_tag.MaxBlocks() >= 3) {
    tmp_0 =
        LoadAV1Filter8BitUpper<2>(int8_tag, sx + beta * 2 + 0 * alpha, tmp_0);
    tmp_1 =
        LoadAV1Filter8BitUpper<2>(int8_tag, sx + beta * 2 + 1 * alpha, tmp_1);
    tmp_2 =
        LoadAV1Filter8BitUpper<2>(int8_tag, sx + beta * 2 + 2 * alpha, tmp_2);
    tmp_3 =
        LoadAV1Filter8BitUpper<2>(int8_tag, sx + beta * 2 + 3 * alpha, tmp_3);
    tmp_4 =
        LoadAV1Filter8BitUpper<2>(int8_tag, sx + beta * 2 + 4 * alpha, tmp_4);
    tmp_5 =
        LoadAV1Filter8BitUpper<2>(int8_tag, sx + beta * 2 + 5 * alpha, tmp_5);
    tmp_6 =
        LoadAV1Filter8BitUpper<2>(int8_tag, sx + beta * 2 + 6 * alpha, tmp_6);
    tmp_7 =
        LoadAV1Filter8BitUpper<2>(int8_tag, sx + beta * 2 + 7 * alpha, tmp_7);

    tmp_0 =
        LoadAV1Filter8BitUpper<3>(int8_tag, sx + beta * 3 + 0 * alpha, tmp_0);
    tmp_1 =
        LoadAV1Filter8BitUpper<3>(int8_tag, sx + beta * 3 + 1 * alpha, tmp_1);
    tmp_2 =
        LoadAV1Filter8BitUpper<3>(int8_tag, sx + beta * 3 + 2 * alpha, tmp_2);
    tmp_3 =
        LoadAV1Filter8BitUpper<3>(int8_tag, sx + beta * 3 + 3 * alpha, tmp_3);
    tmp_4 =
        LoadAV1Filter8BitUpper<3>(int8_tag, sx + beta * 3 + 4 * alpha, tmp_4);
    tmp_5 =
        LoadAV1Filter8BitUpper<3>(int8_tag, sx + beta * 3 + 5 * alpha, tmp_5);
    tmp_6 =
        LoadAV1Filter8BitUpper<3>(int8_tag, sx + beta * 3 + 6 * alpha, tmp_6);
    tmp_7 =
        LoadAV1Filter8BitUpper<3>(int8_tag, sx + beta * 3 + 7 * alpha, tmp_7);
  }

  const auto tmp_0_16 = hn::BitCast(int16_tag, tmp_0);
  const auto tmp_1_16 = hn::BitCast(int16_tag, tmp_1);
  const auto tmp_2_16 = hn::BitCast(int16_tag, tmp_2);
  const auto tmp_3_16 = hn::BitCast(int16_tag, tmp_3);
  const auto tmp_4_16 = hn::BitCast(int16_tag, tmp_4);
  const auto tmp_5_16 = hn::BitCast(int16_tag, tmp_5);
  const auto tmp_6_16 = hn::BitCast(int16_tag, tmp_6);
  const auto tmp_7_16 = hn::BitCast(int16_tag, tmp_7);

  const auto tmp_12 = hn::ZipLower(int32_tag, tmp_0_16, tmp_2_16);
  const auto tmp_13 = hn::ZipLower(int32_tag, tmp_1_16, tmp_3_16);
  const auto tmp_14 = hn::ZipLower(int32_tag, tmp_4_16, tmp_6_16);
  const auto tmp_15 = hn::ZipLower(int32_tag, tmp_5_16, tmp_7_16);

  const auto res_0 = hn::ZipLower(int64_tag, tmp_12, tmp_14);
  const auto res_1 = hn::ZipUpper(int64_tag, tmp_12, tmp_14);
  const auto res_2 = hn::ZipLower(int64_tag, tmp_13, tmp_15);
  const auto res_3 = hn::ZipUpper(int64_tag, tmp_13, tmp_15);

  coeff0 = hn::BitCast(int8_tag, hn::InterleaveLower(int64_tag, res_0, res_2));
  coeff1 = hn::BitCast(int8_tag, hn::InterleaveUpper(int64_tag, res_0, res_2));
  coeff2 = hn::BitCast(int8_tag, hn::InterleaveLower(int64_tag, res_1, res_3));
  coeff3 = hn::BitCast(int8_tag, hn::InterleaveUpper(int64_tag, res_1, res_3));
}

template <typename D>
HWY_ATTR HWY_INLINE void HorizontalFilter(D tag, const hn::VFromD<D> &src,
                                          int16_t *HWY_RESTRICT horz_out,
                                          int sx, int alpha, int beta, int row,
                                          const IVec16 &round_const,
                                          int reduce_bits_horiz) {
  constexpr hn::Repartition<int8_t, D> int8_tag;
  hn::VFromD<decltype(int8_tag)> coeff0, coeff1, coeff2, coeff3;
  PrepareHorizontalFilterCoefficients(hn::Repartition<int16_t, D>(), alpha,
                                      beta, sx, coeff0, coeff1, coeff2, coeff3);
  FilterPixelsHorizontal(tag, src, horz_out, coeff0, coeff1, coeff2, coeff3,
                         round_const, reduce_bits_horiz, row);
}

template <typename D>
HWY_ATTR HWY_INLINE void PrepareLastHorizontalFilterCoefficients(
    D int16_tag, int alpha, int beta, int sx,
    hn::VFromD<hn::Repartition<int8_t, D>> &coeff0,
    hn::VFromD<hn::Repartition<int8_t, D>> &coeff1,
    hn::VFromD<hn::Repartition<int8_t, D>> &coeff2,
    hn::VFromD<hn::Repartition<int8_t, D>> &coeff3) {
  (void)int16_tag;
  (void)beta;
  const auto tmp_0 =
      hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 0 * alpha));
  const auto tmp_1 =
      hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 1 * alpha));
  const auto tmp_2 =
      hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 2 * alpha));
  const auto tmp_3 =
      hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 3 * alpha));
  const auto tmp_4 =
      hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 4 * alpha));
  const auto tmp_5 =
      hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 5 * alpha));
  const auto tmp_6 =
      hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 6 * alpha));
  const auto tmp_7 =
      hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 7 * alpha));

  const auto tmp_8 = hn::ZipLower(int32x4_tag, tmp_0, tmp_2);
  const auto tmp_9 = hn::ZipLower(int32x4_tag, tmp_1, tmp_3);
  const auto tmp_10 = hn::ZipLower(int32x4_tag, tmp_4, tmp_6);
  const auto tmp_11 = hn::ZipLower(int32x4_tag, tmp_5, tmp_7);

  const auto tmp_12 = hn::ZipLower(int64x2_tag, tmp_8, tmp_10);
  const auto tmp_13 = hn::ZipUpper(int64x2_tag, tmp_8, tmp_10);
  const auto tmp_14 = hn::ZipLower(int64x2_tag, tmp_9, tmp_11);
  const auto tmp_15 = hn::ZipUpper(int64x2_tag, tmp_9, tmp_11);

  const auto tmp_16 = hn::InterleaveLower(int64x2_tag, tmp_12, tmp_14);
  const auto tmp_17 = hn::InterleaveUpper(int64x2_tag, tmp_12, tmp_14);
  const auto tmp_18 = hn::InterleaveLower(int64x2_tag, tmp_13, tmp_15);
  const auto tmp_19 = hn::InterleaveUpper(int64x2_tag, tmp_13, tmp_15);

  constexpr auto int8_tag = hn::Repartition<int8_t, D>();

  const auto tmp_20 = hn::ResizeBitCast(int8_tag, tmp_16);
  const auto tmp_21 = hn::ResizeBitCast(int8_tag, tmp_17);
  const auto tmp_22 = hn::ResizeBitCast(int8_tag, tmp_18);
  const auto tmp_23 = hn::ResizeBitCast(int8_tag, tmp_19);

  coeff0 = hn::BroadcastBlock<0>(tmp_20);
  coeff1 = hn::BroadcastBlock<0>(tmp_21);
  coeff2 = hn::BroadcastBlock<0>(tmp_22);
  coeff3 = hn::BroadcastBlock<0>(tmp_23);
}

template <typename D>
HWY_ATTR HWY_INLINE hn::VFromD<D> LoadRowsClamped(
    D tag, const uint8_t *HWY_RESTRICT ref, const int stride, const int iy,
    const int height) {
  constexpr hn::BlockDFromD<D> block_tag;
  const int iy0 = clamp(iy + 0, 0, height - 1);
  auto src = hn::ResizeBitCast(tag, hn::LoadU(block_tag, ref + iy0 * stride));
  if constexpr (tag.MaxBlocks() >= 2) {
    const int iy1 = clamp(iy + 1, 0, height - 1);
    const auto src_1 = hn::LoadU(block_tag, ref + iy1 * stride);
    src = hn::InsertBlock<1>(src, src_1);
  }
  if constexpr (tag.MaxBlocks() >= 3) {
    const int iy2 = clamp(iy + 2, 0, height - 1);
    const auto src_2 = hn::LoadU(block_tag, ref + iy2 * stride);
    const int iy3 = clamp(iy + 3, 0, height - 1);
    const auto src_3 = hn::LoadU(block_tag, ref + iy3 * stride);
    src = hn::InsertBlock<2>(src, src_2);
    src = hn::InsertBlock<3>(src, src_3);
  }
  return src;
}

template <typename D>
HWY_ATTR HWY_INLINE hn::VFromD<D> LoadRowsInterior(
    D tag, const uint8_t *HWY_RESTRICT ptr, const int stride, const int stride2,
    const int stride3) {
  constexpr hn::BlockDFromD<D> block_tag;
  auto src = hn::ResizeBitCast(tag, hn::LoadU(block_tag, ptr));
  if constexpr (tag.MaxBlocks() >= 2) {
    const auto src_1 = hn::LoadU(block_tag, ptr + stride);
    src = hn::InsertBlock<1>(src, src_1);
  }
  if constexpr (tag.MaxBlocks() >= 3) {
    const auto src_2 = hn::LoadU(block_tag, ptr + stride2);
    const auto src_3 = hn::LoadU(block_tag, ptr + stride3);
    src = hn::InsertBlock<2>(src, src_2);
    src = hn::InsertBlock<3>(src, src_3);
  }
  return src;
}

HWY_ATTR inline void UnpackWeightsAndSetRoundConst(
    ConvolveParams *HWY_RESTRICT conv_params, const int round_bits,
    const int offset_bits, IVec16 &HWY_RESTRICT res_sub_const,
    IVec16 &HWY_RESTRICT round_bits_const, IVec16 &HWY_RESTRICT wt) {
  res_sub_const =
      hn::Set(int16xN_tag, -(1 << (offset_bits - conv_params->round_1)) -
                               (1 << (offset_bits - conv_params->round_1 - 1)));
  round_bits_const = hn::Set(int16xN_tag, ((1 << round_bits) >> 1));

  const auto w0 = static_cast<int16_t>(conv_params->fwd_offset);
  const auto w1 = static_cast<int16_t>(conv_params->bck_offset);
  const auto wt0 = hn::Set(int16xN_tag, w0);
  const auto wt1 = hn::Set(int16xN_tag, w1);
  wt = hn::InterleaveLower(wt0, wt1);
}

template <typename DS, typename DR, typename A, typename B, typename C>
HWY_ATTR HWY_INLINE void StoreRows(DS store_tag, DR row_tag, hn::VFromD<DR> vec,
                                   A stride, B y, C x,
                                   hn::TFromD<DS> *HWY_RESTRICT out) {
  hn::TFromD<DS> *HWY_RESTRICT pointers[row_tag.MaxBlocks()];
  hn::TFromD<DS> *HWY_RESTRICT base_ptr = &out[y * stride + x];
  pointers[0] = base_ptr;
  if constexpr (row_tag.MaxBlocks() >= 2) {
    pointers[1] = base_ptr + stride;
  }
  if constexpr (row_tag.MaxBlocks() >= 3) {
    pointers[2] = base_ptr + 2 * stride;
    pointers[3] = base_ptr + 3 * stride;
  }
  hn::Store(hn::ResizeBitCast(store_tag, hn::ExtractBlock<0>(vec)), store_tag,
            pointers[0]);
  if constexpr (row_tag.MaxBlocks() >= 2) {
    hn::Store(hn::ResizeBitCast(store_tag, hn::ExtractBlock<1>(vec)), store_tag,
              pointers[1]);
  }
  if constexpr (row_tag.MaxBlocks() >= 3) {
    hn::Store(hn::ResizeBitCast(store_tag, hn::ExtractBlock<2>(vec)), store_tag,
              pointers[2]);
    hn::Store(hn::ResizeBitCast(store_tag, hn::ExtractBlock<3>(vec)), store_tag,
              pointers[3]);
  }
}

HWY_ATTR HWY_INLINE void StoreVerticalFilterOutput(
    IVec32 res_lo, IVec32 res_hi, const IVec16 wt,
    const IVec16 res_sub_round_const, uint8_t *HWY_RESTRICT pred,
    ConvolveParams *HWY_RESTRICT conv_params, int i, int j, int k,
    const int reduce_bits_vert, int p_stride, int p_width,
    const int round_bits) {
  constexpr int kNumRows = uint16xN_tag.MaxBlocks();
  if (conv_params->is_compound) {
    uint16_t *HWY_RESTRICT pointers[kNumRows];
    uint16_t *const base_ptr =
        &conv_params->dst[(i + k) * conv_params->dst_stride + j];
    const int dst_stride = conv_params->dst_stride;
    pointers[0] = base_ptr;
    if constexpr (kNumRows >= 2) {
      pointers[1] = base_ptr + dst_stride;
    }
    if constexpr (kNumRows >= 3) {
      pointers[2] = base_ptr + 2 * dst_stride;
      pointers[3] = base_ptr + 3 * dst_stride;
    }

    // In the compound case reduce_bits_vert is normally
    // COMPOUND_ROUND1_BITS (7) and round_bits is normally 4; use immediate
    // shifts for those values.
    res_lo = (reduce_bits_vert == 7)
                 ? hn::ShiftRight<7>(res_lo)
                 : hn::ShiftRightSame(res_lo, reduce_bits_vert);

    if (p_width > 4) {
      res_hi = (reduce_bits_vert == 7)
                   ? hn::ShiftRight<7>(res_hi)
                   : hn::ShiftRightSame(res_hi, reduce_bits_vert);
      const auto temp_16 = hn::ReorderDemote2To(uint16xN_tag, res_lo, res_hi);
      if (conv_params->do_average) {
        auto p_16 = hn::ResizeBitCast(uint16xN_tag,
                                      hn::LoadU(uint16x8_tag, pointers[0]));
        if constexpr (kNumRows >= 2) {
          p_16 = hn::InsertBlock<1>(
              p_16, hn::ResizeBitCast(uint16x8_tag,
                                      hn::LoadU(uint16x8_tag, pointers[1])));
        }
        if constexpr (kNumRows >= 3) {
          p_16 = hn::InsertBlock<2>(
              p_16, hn::ResizeBitCast(uint16x8_tag,
                                      hn::LoadU(uint16x8_tag, pointers[2])));
          p_16 = hn::InsertBlock<3>(
              p_16, hn::ResizeBitCast(uint16x8_tag,
                                      hn::LoadU(uint16x8_tag, pointers[3])));
        }
        auto res_16 = hn::Undefined(int16xN_tag);
        if (conv_params->use_dist_wtd_comp_avg) {
          const auto p_16_lo = hn::BitCast(
              int16xN_tag, hn::InterleaveLower(uint16xN_tag, p_16, temp_16));
          const auto p_16_hi = hn::BitCast(
              int16xN_tag, hn::InterleaveUpper(uint16xN_tag, p_16, temp_16));
          const auto wt_res_lo =
              hn::WidenMulPairwiseAdd(int32xN_tag, p_16_lo, wt);
          const auto wt_res_hi =
              hn::WidenMulPairwiseAdd(int32xN_tag, p_16_hi, wt);
          const auto shifted_lo_32 =
              hn::ShiftRight<DIST_PRECISION_BITS>(wt_res_lo);
          const auto shifted_hi_32 =
              hn::ShiftRight<DIST_PRECISION_BITS>(wt_res_hi);
          res_16 = hn::BitCast(
              int16xN_tag,
              hn::ReorderDemote2To(uint16xN_tag, shifted_lo_32, shifted_hi_32));
        } else {
          res_16 = hn::ShiftRight<1>(
              hn::BitCast(int16xN_tag, hn::Add(p_16, temp_16)));
        }
        const auto sum_16 = hn::Add(res_16, res_sub_round_const);
        res_16 = (round_bits == 4) ? hn::ShiftRight<4>(sum_16)
                                   : hn::ShiftRightSame(sum_16, round_bits);
        const auto res_8 = hn::ReorderDemote2To(uint8xN_tag, res_16, res_16);
        StoreRows(uint8x8_tag, uint8xN_tag, res_8, p_stride, i + k, j, pred);
      } else {
        hn::StoreU(
            hn::ResizeBitCast(uint16x8_tag, hn::ExtractBlock<0>(temp_16)),
            uint16x8_tag, pointers[0]);
        if constexpr (kNumRows >= 2) {
          hn::StoreU(
              hn::ResizeBitCast(uint16x8_tag, hn::ExtractBlock<1>(temp_16)),
              uint16x8_tag, pointers[1]);
        }
        if constexpr (kNumRows >= 3) {
          hn::StoreU(
              hn::ResizeBitCast(uint16x8_tag, hn::ExtractBlock<2>(temp_16)),
              uint16x8_tag, pointers[2]);
          hn::StoreU(
              hn::ResizeBitCast(uint16x8_tag, hn::ExtractBlock<3>(temp_16)),
              uint16x8_tag, pointers[3]);
        }
      }
    } else {
      const auto temp_lo_16 =
          hn::ReorderDemote2To(uint16xN_tag, res_lo, res_lo);
      if (conv_params->do_average) {
        auto p_16 = hn::ResizeBitCast(uint16xN_tag,
                                      hn::LoadU(uint16x4_tag, pointers[0]));
        if constexpr (kNumRows >= 2) {
          p_16 = hn::InsertBlock<1>(
              p_16, hn::ResizeBitCast(uint16x8_tag,
                                      hn::LoadU(uint16x4_tag, pointers[1])));
        }
        if constexpr (kNumRows >= 3) {
          p_16 = hn::InsertBlock<2>(
              p_16, hn::ResizeBitCast(uint16x8_tag,
                                      hn::LoadU(uint16x4_tag, pointers[2])));
          p_16 = hn::InsertBlock<3>(
              p_16, hn::ResizeBitCast(uint16x8_tag,
                                      hn::LoadU(uint16x4_tag, pointers[3])));
        }
        auto res_lo_16 = hn::Undefined(int16xN_tag);
        if (conv_params->use_dist_wtd_comp_avg) {
          const auto p_16_lo = hn::BitCast(
              int16xN_tag, hn::InterleaveLower(uint16xN_tag, p_16, temp_lo_16));
          const auto wt_res_lo =
              hn::WidenMulPairwiseAdd(int32xN_tag, p_16_lo, wt);
          const auto shifted_32 =
              hn::ShiftRight<DIST_PRECISION_BITS>(wt_res_lo);
          res_lo_16 = hn::BitCast(
              int16xN_tag,
              hn::ReorderDemote2To(uint16xN_tag, shifted_32, shifted_32));
        } else {
          res_lo_16 = hn::ShiftRight<1>(
              hn::BitCast(int16xN_tag, hn::Add(p_16, temp_lo_16)));
        }
        res_lo_16 = hn::ShiftRightSame(hn::Add(res_lo_16, res_sub_round_const),
                                       round_bits);
        const auto res_8_lo =
            hn::ReorderDemote2To(uint8xN_tag, res_lo_16, res_lo_16);
        StoreRows(uint8x4_tag, uint8xN_tag, res_8_lo, p_stride, i + k, j, pred);
      } else {
        hn::Store(
            hn::ResizeBitCast(uint16x4_tag, hn::ExtractBlock<0>(temp_lo_16)),
            uint16x4_tag, pointers[0]);
        if constexpr (kNumRows >= 2) {
          hn::Store(
              hn::ResizeBitCast(uint16x4_tag, hn::ExtractBlock<1>(temp_lo_16)),
              uint16x4_tag, pointers[1]);
        }
        if constexpr (kNumRows >= 3) {
          hn::Store(
              hn::ResizeBitCast(uint16x4_tag, hn::ExtractBlock<2>(temp_lo_16)),
              uint16x4_tag, pointers[2]);
          hn::Store(
              hn::ResizeBitCast(uint16x4_tag, hn::ExtractBlock<3>(temp_lo_16)),
              uint16x4_tag, pointers[3]);
        }
      }
    }
  } else {
    const auto res_lo_round = hn::ShiftRightSame(res_lo, reduce_bits_vert);
    const auto res_hi_round = hn::ShiftRightSame(res_hi, reduce_bits_vert);

    const auto res_16bit =
        hn::ReorderDemote2To(int16xN_tag, res_lo_round, res_hi_round);
    const auto res_8bit =
        hn::ReorderDemote2To(uint8xN_tag, res_16bit, res_16bit);
    // Store, blending with 'pred' if needed
    if (p_width == 4) {
      StoreRows(uint8x4_tag, uint8xN_tag, res_8bit, p_stride, i + k, j, pred);
    } else {
      StoreRows(uint8x8_tag, uint8xN_tag, res_8bit, p_stride, i + k, j, pred);
    }
  }
}

template <typename D>
HWY_ATTR HWY_INLINE int WarpHorizontalFilterOutOfBoundsSetLoop(
    D tag, const uint8_t *HWY_RESTRICT ref, int height, int stride,
    int p_height, int i, int iy4, int16_t const4, int16_t const5, int offset,
    int k, int16_t *HWY_RESTRICT horz_out) {
  constexpr int kNumRows = tag.MaxBlocks();
  for (; k < AOMMIN(8, p_height - i) - kNumRows; k += kNumRows) {
    int iy = clamp(iy4 + k + 0, 0, height - 1);
    auto src = hn::ResizeBitCast(
        tag, hn::Set(int16x8_tag, const4 + ref[iy * stride + offset] * const5));
    if constexpr (kNumRows >= 2) {
      iy = clamp(iy4 + k + 1, 0, height - 1);
      src = hn::InsertBlock<1>(
          src,
          hn::Set(int16x8_tag, const4 + ref[iy * stride + offset] * const5));
    }
    if constexpr (kNumRows >= 3) {
      iy = clamp(iy4 + k + 2, 0, height - 1);
      src = hn::InsertBlock<2>(
          src,
          hn::Set(int16x8_tag, const4 + ref[iy * stride + offset] * const5));
      iy = clamp(iy4 + k + 3, 0, height - 1);
      src = hn::InsertBlock<3>(
          src,
          hn::Set(int16x8_tag, const4 + ref[iy * stride + offset] * const5));
    }
    hn::Store(src, tag, horz_out + (k + 7) * hn::MaxLanes(int16x8_tag));
  }
  return k;
}

HWY_ATTR void WarpHorizontalFilterOutOfBoundsSet(
    const uint8_t *HWY_RESTRICT ref, int height, int stride, int p_height,
    int i, int iy4, int16_t const4, int16_t const5, int offset,
    int16_t *HWY_RESTRICT horz_out) {
  int k = -7, iy;
  if constexpr (int16xN_tag.MaxBlocks() >= 3) {
    k = WarpHorizontalFilterOutOfBoundsSetLoop(int16xN_tag, ref, height, stride,
                                               p_height, i, iy4, const4, const5,
                                               offset, k, horz_out);
  }
  if constexpr (int16xN_tag.MaxBlocks() >= 2) {
    k = WarpHorizontalFilterOutOfBoundsSetLoop(int16x16_tag, ref, height,
                                               stride, p_height, i, iy4, const4,
                                               const5, offset, k, horz_out);
  }
  if constexpr (int16xN_tag.MaxBlocks() == 1) {
    k = WarpHorizontalFilterOutOfBoundsSetLoop(int16x8_tag, ref, height, stride,
                                               p_height, i, iy4, const4, const5,
                                               offset, k, horz_out);
  }
  iy = iy4 + k;
  iy = clamp(iy4 + k, 0, height - 1);
  hn::Store(hn::Set(int16x8_tag, const4 + ref[iy * stride + offset] * const5),
            int16x8_tag, horz_out + (k + 7) * hn::MaxLanes(int16x8_tag));
}

template <typename D>
HWY_ATTR int WarpHorizontalFilterOutOfBoundsPadLoop(
    D tag, const uint8_t *HWY_RESTRICT ref, int stride, int32_t ix4,
    int32_t iy4, int32_t sx4, int alpha, int beta, int p_height, int height,
    int i, const IVec16 round_const, const int reduce_bits_horiz,
    int out_of_boundary_left, int out_of_boundary_right, int k,
    int16_t *HWY_RESTRICT horz_out) {
  constexpr int kNumRows = tag.MaxBlocks();
  for (; k < (AOMMIN(8, p_height - i) - kNumRows); k += kNumRows) {
    auto src = LoadRowsClamped(tag, ref + ix4 - 7, stride, iy4 + k, height);
    if (out_of_boundary_left >= 0) {
      const auto shuffle_reg_left =
          hn::LoadDup128(tag, warp_pad_left[out_of_boundary_left]);
      src = hn::TableLookupBytes(src, shuffle_reg_left);
    }
    if (out_of_boundary_right >= 0) {
      const auto shuffle_reg_right =
          hn::LoadDup128(tag, warp_pad_right[out_of_boundary_right]);
      src = hn::TableLookupBytes(src, shuffle_reg_right);
    }
    int sx = sx4 + beta * (k + 4);
    HorizontalFilter(tag, src, horz_out, sx, alpha, beta, k + 7, round_const,
                     reduce_bits_horiz);
  }
  return k;
}

HWY_ATTR void WarpHorizontalFilterOutOfBoundsPad(
    const uint8_t *HWY_RESTRICT ref, int stride, int32_t ix4, int32_t iy4,
    int32_t sx4, int alpha, int beta, int p_height, int width, int height,
    int i, const IVec16 round_const, const int reduce_bits_horiz,
    int16_t *HWY_RESTRICT horz_out) {
  const int out_of_boundary_left = -(ix4 - 6);
  const int out_of_boundary_right = (ix4 + 8) - width;
  int k = -7, iy, sx;
  if constexpr (uint8xN_tag.MaxBlocks() >= 3) {
    k = WarpHorizontalFilterOutOfBoundsPadLoop(
        uint8xN_tag, ref, stride, ix4, iy4, sx4, alpha, beta, p_height, height,
        i, round_const, reduce_bits_horiz, out_of_boundary_left,
        out_of_boundary_right, k, horz_out);
  }
  if constexpr (uint8xN_tag.MaxBlocks() >= 2) {
    k = WarpHorizontalFilterOutOfBoundsPadLoop(
        uint8x32_tag, ref, stride, ix4, iy4, sx4, alpha, beta, p_height, height,
        i, round_const, reduce_bits_horiz, out_of_boundary_left,
        out_of_boundary_right, k, horz_out);
  }
  if constexpr (uint8xN_tag.MaxBlocks() == 1) {
    k = WarpHorizontalFilterOutOfBoundsPadLoop(
        uint8xN_tag, ref, stride, ix4, iy4, sx4, alpha, beta, p_height, height,
        i, round_const, reduce_bits_horiz, out_of_boundary_left,
        out_of_boundary_right, k, horz_out);
  }
  iy = iy4 + k;
  iy = clamp(iy, 0, height - 1);
  auto src = hn::LoadU(uint8x16_tag, ref + iy * stride + ix4 - 7);
  if (out_of_boundary_left >= 0) {
    const auto shuffle_reg_left =
        hn::LoadU(uint8x16_tag, warp_pad_left[out_of_boundary_left]);
    src = hn::TableLookupBytes(src, shuffle_reg_left);
  }
  if (out_of_boundary_right >= 0) {
    const auto shuffle_reg_right =
        hn::LoadU(uint8x16_tag, warp_pad_right[out_of_boundary_right]);
    src = hn::TableLookupBytes(src, shuffle_reg_right);
  }
  sx = sx4 + beta * (k + 4);
  IVec8x16 tail_coeff0, tail_coeff1, tail_coeff2, tail_coeff3;
  PrepareLastHorizontalFilterCoefficients(int16x8_tag, alpha, beta, sx,
                                          tail_coeff0, tail_coeff1, tail_coeff2,
                                          tail_coeff3);
  FilterPixelsHorizontal(uint8x16_tag, src, horz_out, tail_coeff0, tail_coeff1,
                         tail_coeff2, tail_coeff3, round_const,
                         reduce_bits_horiz, k + 7);
}

// Branchless single-boundary split masks for 0 < |step| <= 146
// (7 * |step| <= 1022 < 1024, so all 8 columns lie in {base, base + 1}).
// Index s in [0..8]: lane is -1 iff col >= s (s=0: all -1; s=8: all 0).
// Horizontal column layout per 128-bit lane: [0, 2, 4, 6, 1, 3, 5, 7].
HWY_ALIGN constexpr int16_t kHorizSplitMask16[9][8] = {
  { -1, -1, -1, -1, -1, -1, -1, -1 }, { 0, -1, -1, -1, -1, -1, -1, -1 },
  { 0, -1, -1, -1, 0, -1, -1, -1 },   { 0, 0, -1, -1, 0, -1, -1, -1 },
  { 0, 0, -1, -1, 0, 0, -1, -1 },     { 0, 0, 0, -1, 0, 0, -1, -1 },
  { 0, 0, 0, -1, 0, 0, 0, -1 },       { 0, 0, 0, 0, 0, 0, 0, -1 },
  { 0, 0, 0, 0, 0, 0, 0, 0 },
};

// Vertical even [0, 2, 4, 6] and odd [1, 3, 5, 7] 32-bit lane split masks.
HWY_ALIGN constexpr int32_t kVertEvenSplitMask32[9][4] = {
  { -1, -1, -1, -1 }, { 0, -1, -1, -1 }, { 0, -1, -1, -1 },
  { 0, 0, -1, -1 },   { 0, 0, -1, -1 },  { 0, 0, 0, -1 },
  { 0, 0, 0, -1 },    { 0, 0, 0, 0 },    { 0, 0, 0, 0 },
};

HWY_ALIGN constexpr int32_t kVertOddSplitMask32[9][4] = {
  { -1, -1, -1, -1 }, { -1, -1, -1, -1 }, { 0, -1, -1, -1 },
  { 0, -1, -1, -1 },  { 0, 0, -1, -1 },   { 0, 0, -1, -1 },
  { 0, 0, 0, -1 },    { 0, 0, 0, -1 },    { 0, 0, 0, 0 },
};

// Exact floor(n / d) == (n * recip) >> 20 for all 0 <= n <= 1023, 1 <= d <=
// 146.
HWY_INLINE uint32_t WarpSmallRecip(int step) {
  const int d = step < 0 ? -step : step;
  return (d > 0 && d <= 146) ? (((1u << 20) / static_cast<uint32_t>(d)) + 1u)
                             : 0u;
}

// Branchless (base, s) in [0..191] x [0..8] for 0 < |step| <= 146.
template <bool Neg>
HWY_INLINE void SmallStepBaseSplit(int32_t phase, uint32_t recip,
                                   uint32_t &base, uint32_t &s) {
  constexpr uint32_t kMask = (1u << WARPEDDIFF_PREC_BITS) - 1u;
  constexpr uint32_t kMaxPhase = WARPEDPIXEL_PREC_SHIFTS * 3;  // 192
  const uint32_t u = static_cast<uint32_t>(phase);
  const uint32_t p0 = u >> WARPEDDIFF_PREC_BITS;
  const uint32_t r0 = u & kMask;
  if constexpr (!Neg) {
    const uint32_t raw = (((kMask - r0) * recip) >> 20) + 1u;
    const uint32_t sc = raw < 8u ? raw : 8u;
    const bool at_max = (p0 == kMaxPhase);
    base = at_max ? (kMaxPhase - 1u) : p0;
    s = at_max ? 0u : sc;
  } else {
    const uint32_t raw = ((r0 * recip) >> 20) + 1u;
    const uint32_t sc = raw < 8u ? raw : 8u;
    const bool at_zero = (p0 == 0u);
    base = at_zero ? 0u : (p0 - 1u);
    s = at_zero ? 0u : sc;
  }
}

enum class SmallShearMode { kZero, kSmallPos, kSmallNeg, kLarge };

// Prepares 1 row (128-bit) or 2 rows (256-bit) of horizontal coeffs directly
// in registers with ZERO data-dependent branches.
template <SmallShearMode Mode>
HWY_ATTR HWY_INLINE void PrepHoriz1RowReg(int32_t sx, uint32_t recip, int alpha,
                                          IVec8x16 &c0, IVec8x16 &c1,
                                          IVec8x16 &c2, IVec8x16 &c3) {
  const int8_t *HWY_RESTRICT fptr = &av1_filter_8bit[0][0];
  if constexpr (Mode == SmallShearMode::kZero) {
    (void)recip;
    (void)alpha;
    const auto f = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx));
    c0 = hn::BitCast(int8x16_tag, hn::Broadcast<0>(f));
    c1 = hn::BitCast(int8x16_tag, hn::Broadcast<1>(f));
    c2 = hn::BitCast(int8x16_tag, hn::Broadcast<2>(f));
    c3 = hn::BitCast(int8x16_tag, hn::Broadcast<3>(f));
  } else if constexpr (Mode == SmallShearMode::kSmallPos ||
                       Mode == SmallShearMode::kSmallNeg) {
    (void)alpha;
    constexpr bool kNeg = (Mode == SmallShearMode::kSmallNeg);
    uint32_t base, s;
    SmallStepBaseSplit<kNeg>(sx, recip, base, s);
    const auto f01 = hn::LoadU(
        int16x8_tag, reinterpret_cast<const int16_t *>(fptr + base * 8));
    const auto m = hn::MaskFromVec(hn::Load(int16x8_tag, kHorizSplitMask16[s]));
    if constexpr (!kNeg) {
      c0 = hn::BitCast(int8x16_tag, hn::IfThenElse(m, hn::Broadcast<4>(f01),
                                                   hn::Broadcast<0>(f01)));
      c1 = hn::BitCast(int8x16_tag, hn::IfThenElse(m, hn::Broadcast<5>(f01),
                                                   hn::Broadcast<1>(f01)));
      c2 = hn::BitCast(int8x16_tag, hn::IfThenElse(m, hn::Broadcast<6>(f01),
                                                   hn::Broadcast<2>(f01)));
      c3 = hn::BitCast(int8x16_tag, hn::IfThenElse(m, hn::Broadcast<7>(f01),
                                                   hn::Broadcast<3>(f01)));
    } else {
      c0 = hn::BitCast(int8x16_tag, hn::IfThenElse(m, hn::Broadcast<0>(f01),
                                                   hn::Broadcast<4>(f01)));
      c1 = hn::BitCast(int8x16_tag, hn::IfThenElse(m, hn::Broadcast<1>(f01),
                                                   hn::Broadcast<5>(f01)));
      c2 = hn::BitCast(int8x16_tag, hn::IfThenElse(m, hn::Broadcast<2>(f01),
                                                   hn::Broadcast<6>(f01)));
      c3 = hn::BitCast(int8x16_tag, hn::IfThenElse(m, hn::Broadcast<3>(f01),
                                                   hn::Broadcast<7>(f01)));
    }
  } else {
    (void)recip;
    const auto t0 = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 0 * alpha));
    const auto t1 = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 1 * alpha));
    const auto t2 = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 2 * alpha));
    const auto t3 = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 3 * alpha));
    const auto t4 = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 4 * alpha));
    const auto t5 = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 5 * alpha));
    const auto t6 = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 6 * alpha));
    const auto t7 = hn::BitCast(int16x8_tag, LoadAV1Filter8Bit(sx + 7 * alpha));
    const auto t8 = hn::ZipLower(int32x4_tag, t0, t2);
    const auto t9 = hn::ZipLower(int32x4_tag, t1, t3);
    const auto t10 = hn::ZipLower(int32x4_tag, t4, t6);
    const auto t11 = hn::ZipLower(int32x4_tag, t5, t7);
    const auto t12 = hn::ZipLower(int64x2_tag, t8, t10);
    const auto t13 = hn::ZipUpper(int64x2_tag, t8, t10);
    const auto t14 = hn::ZipLower(int64x2_tag, t9, t11);
    const auto t15 = hn::ZipUpper(int64x2_tag, t9, t11);
    c0 = hn::BitCast(int8x16_tag, hn::InterleaveLower(int64x2_tag, t12, t14));
    c1 = hn::BitCast(int8x16_tag, hn::InterleaveUpper(int64x2_tag, t12, t14));
    c2 = hn::BitCast(int8x16_tag, hn::InterleaveLower(int64x2_tag, t13, t15));
    c3 = hn::BitCast(int8x16_tag, hn::InterleaveUpper(int64x2_tag, t13, t15));
  }
}

// Branchless 2-row (256-bit) horizontal coefficient preparation in registers.
template <SmallShearMode Mode, typename D8>
HWY_ATTR HWY_INLINE void PrepHoriz2RowReg(
    D8 d8, int32_t sx, int beta, uint32_t recip, int alpha, hn::VFromD<D8> &vc0,
    hn::VFromD<D8> &vc1, hn::VFromD<D8> &vc2, hn::VFromD<D8> &vc3) {
  constexpr hn::Repartition<int16_t, D8> d16;
  constexpr hn::Repartition<int32_t, D8> d32;
  constexpr hn::Repartition<int64_t, D8> d64;
  const int8_t *HWY_RESTRICT fptr = &av1_filter_8bit[0][0];
  if constexpr (Mode == SmallShearMode::kZero) {
    (void)recip;
    (void)alpha;
    const auto flo = LoadAV1Filter8Bit(sx);
    const auto fhi = LoadAV1Filter8Bit(sx + beta);
    const auto f =
        hn::BitCast(d16, hn::InsertBlock<1>(hn::ResizeBitCast(d8, flo), fhi));
    vc0 = hn::BitCast(d8, hn::Broadcast<0>(f));
    vc1 = hn::BitCast(d8, hn::Broadcast<1>(f));
    vc2 = hn::BitCast(d8, hn::Broadcast<2>(f));
    vc3 = hn::BitCast(d8, hn::Broadcast<3>(f));
  } else if constexpr (Mode == SmallShearMode::kSmallPos ||
                       Mode == SmallShearMode::kSmallNeg) {
    (void)alpha;
    constexpr bool kNeg = (Mode == SmallShearMode::kSmallNeg);
    uint32_t b0, s0, b1, s1;
    SmallStepBaseSplit<kNeg>(sx, recip, b0, s0);
    SmallStepBaseSplit<kNeg>(sx + beta, recip, b1, s1);
    const auto f_lo = hn::LoadU(
        int16x8_tag, reinterpret_cast<const int16_t *>(fptr + b0 * 8));
    const auto f_hi = hn::LoadU(
        int16x8_tag, reinterpret_cast<const int16_t *>(fptr + b1 * 8));
    const auto f01 = hn::InsertBlock<1>(hn::ResizeBitCast(d16, f_lo), f_hi);
    const auto m_lo = hn::Load(int16x8_tag, kHorizSplitMask16[s0]);
    const auto m_hi = hn::Load(int16x8_tag, kHorizSplitMask16[s1]);
    const auto m =
        hn::MaskFromVec(hn::InsertBlock<1>(hn::ResizeBitCast(d16, m_lo), m_hi));
    if constexpr (!kNeg) {
      vc0 = hn::BitCast(
          d8, hn::IfThenElse(m, hn::Broadcast<4>(f01), hn::Broadcast<0>(f01)));
      vc1 = hn::BitCast(
          d8, hn::IfThenElse(m, hn::Broadcast<5>(f01), hn::Broadcast<1>(f01)));
      vc2 = hn::BitCast(
          d8, hn::IfThenElse(m, hn::Broadcast<6>(f01), hn::Broadcast<2>(f01)));
      vc3 = hn::BitCast(
          d8, hn::IfThenElse(m, hn::Broadcast<7>(f01), hn::Broadcast<3>(f01)));
    } else {
      vc0 = hn::BitCast(
          d8, hn::IfThenElse(m, hn::Broadcast<0>(f01), hn::Broadcast<4>(f01)));
      vc1 = hn::BitCast(
          d8, hn::IfThenElse(m, hn::Broadcast<1>(f01), hn::Broadcast<5>(f01)));
      vc2 = hn::BitCast(
          d8, hn::IfThenElse(m, hn::Broadcast<2>(f01), hn::Broadcast<6>(f01)));
      vc3 = hn::BitCast(
          d8, hn::IfThenElse(m, hn::Broadcast<3>(f01), hn::Broadcast<7>(f01)));
    }
  } else {
    (void)recip;
    const int32_t sx1 = sx + beta;
    auto LoadPair = [&](int c) {
      const auto lo = LoadAV1Filter8Bit(sx + c * alpha);
      const auto hi = LoadAV1Filter8Bit(sx1 + c * alpha);
      return hn::BitCast(d16,
                         hn::InsertBlock<1>(hn::ResizeBitCast(d8, lo), hi));
    };
    const auto t0 = LoadPair(0), t1 = LoadPair(1), t2 = LoadPair(2),
               t3 = LoadPair(3);
    const auto t4 = LoadPair(4), t5 = LoadPair(5), t6 = LoadPair(6),
               t7 = LoadPair(7);
    const auto t8 = hn::ZipLower(d32, t0, t2);
    const auto t9 = hn::ZipLower(d32, t1, t3);
    const auto t10 = hn::ZipLower(d32, t4, t6);
    const auto t11 = hn::ZipLower(d32, t5, t7);
    const auto t12 = hn::ZipLower(d64, t8, t10);
    const auto t13 = hn::ZipUpper(d64, t8, t10);
    const auto t14 = hn::ZipLower(d64, t9, t11);
    const auto t15 = hn::ZipUpper(d64, t9, t11);
    vc0 = hn::BitCast(d8, hn::InterleaveLower(d64, t12, t14));
    vc1 = hn::BitCast(d8, hn::InterleaveUpper(d64, t12, t14));
    vc2 = hn::BitCast(d8, hn::InterleaveLower(d64, t13, t15));
    vc3 = hn::BitCast(d8, hn::InterleaveUpper(d64, t13, t15));
  }
}

// Branchless N-row (128/256/512-bit) vertical coefficient preparation directly
// in registers.
template <SmallShearMode Mode>
HWY_ATTR HWY_INLINE void PrepVert1RowReg(
    int32_t sy, uint32_t recip, int gamma, hn::Vec<decltype(int16x8_tag)> &e0,
    hn::Vec<decltype(int16x8_tag)> &e1, hn::Vec<decltype(int16x8_tag)> &e2,
    hn::Vec<decltype(int16x8_tag)> &e3, hn::Vec<decltype(int16x8_tag)> &o0,
    hn::Vec<decltype(int16x8_tag)> &o1, hn::Vec<decltype(int16x8_tag)> &o2,
    hn::Vec<decltype(int16x8_tag)> &o3) {
  const WarpedFilterCoeff *HWY_RESTRICT wptr = &av1_warped_filter[0][0];
  if constexpr (Mode == SmallShearMode::kZero) {
    (void)recip;
    (void)gamma;
    const uint32_t p0 = static_cast<uint32_t>(sy) >> WARPEDDIFF_PREC_BITS;
    const auto f =
        hn::BitCast(int32x4_tag, hn::Load(int16x8_tag, wptr + p0 * 8));
    e0 = o0 = hn::BitCast(int16x8_tag, hn::Broadcast<0>(f));
    e1 = o1 = hn::BitCast(int16x8_tag, hn::Broadcast<1>(f));
    e2 = o2 = hn::BitCast(int16x8_tag, hn::Broadcast<2>(f));
    e3 = o3 = hn::BitCast(int16x8_tag, hn::Broadcast<3>(f));
  } else if constexpr (Mode == SmallShearMode::kSmallPos ||
                       Mode == SmallShearMode::kSmallNeg) {
    (void)gamma;
    constexpr bool kNeg = (Mode == SmallShearMode::kSmallNeg);
    uint32_t base, s;
    SmallStepBaseSplit<kNeg>(sy, recip, base, s);
    const auto fa =
        hn::BitCast(int32x4_tag,
                    hn::Load(int16x8_tag, wptr + (kNeg ? base + 1 : base) * 8));
    const auto fb =
        hn::BitCast(int32x4_tag,
                    hn::Load(int16x8_tag, wptr + (kNeg ? base : base + 1) * 8));
    const auto me =
        hn::MaskFromVec(hn::Load(int32x4_tag, kVertEvenSplitMask32[s]));
    const auto mo =
        hn::MaskFromVec(hn::Load(int32x4_tag, kVertOddSplitMask32[s]));
    const auto a0 = hn::Broadcast<0>(fa), b0 = hn::Broadcast<0>(fb);
    const auto a1 = hn::Broadcast<1>(fa), b1 = hn::Broadcast<1>(fb);
    const auto a2 = hn::Broadcast<2>(fa), b2 = hn::Broadcast<2>(fb);
    const auto a3 = hn::Broadcast<3>(fa), b3 = hn::Broadcast<3>(fb);
    e0 = hn::BitCast(int16x8_tag, hn::IfThenElse(me, b0, a0));
    e1 = hn::BitCast(int16x8_tag, hn::IfThenElse(me, b1, a1));
    e2 = hn::BitCast(int16x8_tag, hn::IfThenElse(me, b2, a2));
    e3 = hn::BitCast(int16x8_tag, hn::IfThenElse(me, b3, a3));
    o0 = hn::BitCast(int16x8_tag, hn::IfThenElse(mo, b0, a0));
    o1 = hn::BitCast(int16x8_tag, hn::IfThenElse(mo, b1, a1));
    o2 = hn::BitCast(int16x8_tag, hn::IfThenElse(mo, b2, a2));
    o3 = hn::BitCast(int16x8_tag, hn::IfThenElse(mo, b3, a3));
  } else {
    (void)recip;
    auto L = [wptr](int32_t off) {
      return hn::BitCast(
          int32x4_tag,
          hn::Load(
              int16x8_tag,
              wptr + (static_cast<uint32_t>(off) >> WARPEDDIFF_PREC_BITS) * 8));
    };
    const auto f0 = L(sy + 0 * gamma), f1 = L(sy + 2 * gamma),
               f2 = L(sy + 4 * gamma), f3 = L(sy + 6 * gamma);
    const auto r0 = hn::ZipLower(int64x2_tag, f0, f1);
    const auto r1 = hn::ZipLower(int64x2_tag, f2, f3);
    const auto r2 = hn::ZipUpper(int64x2_tag, f0, f1);
    const auto r3 = hn::ZipUpper(int64x2_tag, f2, f3);
    e0 = hn::BitCast(int16x8_tag, hn::InterleaveLower(int64x2_tag, r0, r1));
    e1 = hn::BitCast(int16x8_tag, hn::InterleaveUpper(int64x2_tag, r0, r1));
    e2 = hn::BitCast(int16x8_tag, hn::InterleaveLower(int64x2_tag, r2, r3));
    e3 = hn::BitCast(int16x8_tag, hn::InterleaveUpper(int64x2_tag, r2, r3));
    const auto g0 = L(sy + 1 * gamma), g1 = L(sy + 3 * gamma),
               g2 = L(sy + 5 * gamma), g3 = L(sy + 7 * gamma);
    const auto q0 = hn::ZipLower(int64x2_tag, g0, g1);
    const auto q1 = hn::ZipLower(int64x2_tag, g2, g3);
    const auto q2 = hn::ZipUpper(int64x2_tag, g0, g1);
    const auto q3 = hn::ZipUpper(int64x2_tag, g2, g3);
    o0 = hn::BitCast(int16x8_tag, hn::InterleaveLower(int64x2_tag, q0, q1));
    o1 = hn::BitCast(int16x8_tag, hn::InterleaveUpper(int64x2_tag, q0, q1));
    o2 = hn::BitCast(int16x8_tag, hn::InterleaveLower(int64x2_tag, q2, q3));
    o3 = hn::BitCast(int16x8_tag, hn::InterleaveUpper(int64x2_tag, q2, q3));
  }
}

template <SmallShearMode Mode>
HWY_ATTR HWY_INLINE void PrepVertNRowReg(int32_t sy, int delta, uint32_t recip,
                                         int gamma, IVec16 &ce0, IVec16 &ce1,
                                         IVec16 &ce2, IVec16 &ce3, IVec16 &co0,
                                         IVec16 &co1, IVec16 &co2,
                                         IVec16 &co3) {
  constexpr int kStep = static_cast<int>(int16xN_tag.MaxBlocks());
  if constexpr (kStep == 1) {
    (void)delta;
    hn::Vec<decltype(int16x8_tag)> e0, e1, e2, e3, o0, o1, o2, o3;
    PrepVert1RowReg<Mode>(sy, recip, gamma, e0, e1, e2, e3, o0, o1, o2, o3);
    ce0 = hn::ResizeBitCast(int16xN_tag, e0);
    ce1 = hn::ResizeBitCast(int16xN_tag, e1);
    ce2 = hn::ResizeBitCast(int16xN_tag, e2);
    ce3 = hn::ResizeBitCast(int16xN_tag, e3);
    co0 = hn::ResizeBitCast(int16xN_tag, o0);
    co1 = hn::ResizeBitCast(int16xN_tag, o1);
    co2 = hn::ResizeBitCast(int16xN_tag, o2);
    co3 = hn::ResizeBitCast(int16xN_tag, o3);
  } else if constexpr (Mode == SmallShearMode::kZero) {
    (void)recip;
    (void)gamma;
    const WarpedFilterCoeff *HWY_RESTRICT wptr = &av1_warped_filter[0][0];
    auto f = hn::ResizeBitCast(
        int16xN_tag, hn::Load(int16x8_tag, wptr + (static_cast<uint32_t>(sy) >>
                                                   WARPEDDIFF_PREC_BITS) *
                                                      8));
    f = hn::InsertBlock<1>(
        f, hn::Load(int16x8_tag, wptr + (static_cast<uint32_t>(sy + delta) >>
                                         WARPEDDIFF_PREC_BITS) *
                                            8));
    if constexpr (kStep >= 3) {
      f = hn::InsertBlock<2>(
          f,
          hn::Load(int16x8_tag, wptr + (static_cast<uint32_t>(sy + 2 * delta) >>
                                        WARPEDDIFF_PREC_BITS) *
                                           8));
      f = hn::InsertBlock<3>(
          f,
          hn::Load(int16x8_tag, wptr + (static_cast<uint32_t>(sy + 3 * delta) >>
                                        WARPEDDIFF_PREC_BITS) *
                                           8));
    }
    const auto f32 = hn::BitCast(int32xN_tag, f);
    ce0 = co0 = hn::BitCast(int16xN_tag, hn::Broadcast<0>(f32));
    ce1 = co1 = hn::BitCast(int16xN_tag, hn::Broadcast<1>(f32));
    ce2 = co2 = hn::BitCast(int16xN_tag, hn::Broadcast<2>(f32));
    ce3 = co3 = hn::BitCast(int16xN_tag, hn::Broadcast<3>(f32));
  } else if constexpr (Mode == SmallShearMode::kSmallPos ||
                       Mode == SmallShearMode::kSmallNeg) {
    (void)gamma;
    constexpr bool kNeg = (Mode == SmallShearMode::kSmallNeg);
    const WarpedFilterCoeff *HWY_RESTRICT wptr = &av1_warped_filter[0][0];
    uint32_t b0, s0, b1, s1;
    SmallStepBaseSplit<kNeg>(sy, recip, b0, s0);
    SmallStepBaseSplit<kNeg>(sy + delta, recip, b1, s1);
    auto fa = hn::InsertBlock<1>(
        hn::ResizeBitCast(
            int16xN_tag,
            hn::Load(int16x8_tag, wptr + (kNeg ? b0 + 1 : b0) * 8)),
        hn::Load(int16x8_tag, wptr + (kNeg ? b1 + 1 : b1) * 8));
    auto fb = hn::InsertBlock<1>(
        hn::ResizeBitCast(
            int16xN_tag,
            hn::Load(int16x8_tag, wptr + (kNeg ? b0 : b0 + 1) * 8)),
        hn::Load(int16x8_tag, wptr + (kNeg ? b1 : b1 + 1) * 8));
    auto ve = hn::InsertBlock<1>(
        hn::ResizeBitCast(int32xN_tag,
                          hn::Load(int32x4_tag, kVertEvenSplitMask32[s0])),
        hn::Load(int32x4_tag, kVertEvenSplitMask32[s1]));
    auto vo = hn::InsertBlock<1>(
        hn::ResizeBitCast(int32xN_tag,
                          hn::Load(int32x4_tag, kVertOddSplitMask32[s0])),
        hn::Load(int32x4_tag, kVertOddSplitMask32[s1]));
    if constexpr (kStep >= 3) {
      uint32_t b2, s2, b3, s3;
      SmallStepBaseSplit<kNeg>(sy + 2 * delta, recip, b2, s2);
      SmallStepBaseSplit<kNeg>(sy + 3 * delta, recip, b3, s3);
      fa = hn::InsertBlock<2>(
          fa, hn::Load(int16x8_tag, wptr + (kNeg ? b2 + 1 : b2) * 8));
      fa = hn::InsertBlock<3>(
          fa, hn::Load(int16x8_tag, wptr + (kNeg ? b3 + 1 : b3) * 8));
      fb = hn::InsertBlock<2>(
          fb, hn::Load(int16x8_tag, wptr + (kNeg ? b2 : b2 + 1) * 8));
      fb = hn::InsertBlock<3>(
          fb, hn::Load(int16x8_tag, wptr + (kNeg ? b3 : b3 + 1) * 8));
      ve = hn::InsertBlock<2>(ve,
                              hn::Load(int32x4_tag, kVertEvenSplitMask32[s2]));
      ve = hn::InsertBlock<3>(ve,
                              hn::Load(int32x4_tag, kVertEvenSplitMask32[s3]));
      vo = hn::InsertBlock<2>(vo,
                              hn::Load(int32x4_tag, kVertOddSplitMask32[s2]));
      vo = hn::InsertBlock<3>(vo,
                              hn::Load(int32x4_tag, kVertOddSplitMask32[s3]));
    }
    const auto fa32 = hn::BitCast(int32xN_tag, fa);
    const auto fb32 = hn::BitCast(int32xN_tag, fb);
    const auto me = hn::MaskFromVec(ve);
    const auto mo = hn::MaskFromVec(vo);
    const auto a0 = hn::Broadcast<0>(fa32), d0 = hn::Broadcast<0>(fb32);
    const auto a1 = hn::Broadcast<1>(fa32), d1 = hn::Broadcast<1>(fb32);
    const auto a2 = hn::Broadcast<2>(fa32), d2 = hn::Broadcast<2>(fb32);
    const auto a3 = hn::Broadcast<3>(fa32), d3 = hn::Broadcast<3>(fb32);
    ce0 = hn::BitCast(int16xN_tag, hn::IfThenElse(me, d0, a0));
    ce1 = hn::BitCast(int16xN_tag, hn::IfThenElse(me, d1, a1));
    ce2 = hn::BitCast(int16xN_tag, hn::IfThenElse(me, d2, a2));
    ce3 = hn::BitCast(int16xN_tag, hn::IfThenElse(me, d3, a3));
    co0 = hn::BitCast(int16xN_tag, hn::IfThenElse(mo, d0, a0));
    co1 = hn::BitCast(int16xN_tag, hn::IfThenElse(mo, d1, a1));
    co2 = hn::BitCast(int16xN_tag, hn::IfThenElse(mo, d2, a2));
    co3 = hn::BitCast(int16xN_tag, hn::IfThenElse(mo, d3, a3));
  } else {
    (void)recip;
    const WarpedFilterCoeff *HWY_RESTRICT wptr = &av1_warped_filter[0][0];
    auto LoadCol = [&](int c) {
      const int32_t base = sy + c * gamma;
      auto v = hn::InsertBlock<1>(
          hn::ResizeBitCast(
              int16xN_tag,
              hn::Load(int16x8_tag, wptr + (static_cast<uint32_t>(base) >>
                                            WARPEDDIFF_PREC_BITS) *
                                               8)),
          hn::Load(int16x8_tag, wptr + (static_cast<uint32_t>(base + delta) >>
                                        WARPEDDIFF_PREC_BITS) *
                                           8));
      if constexpr (kStep >= 3) {
        v = hn::InsertBlock<2>(
            v, hn::Load(int16x8_tag,
                        wptr + (static_cast<uint32_t>(base + 2 * delta) >>
                                WARPEDDIFF_PREC_BITS) *
                                   8));
        v = hn::InsertBlock<3>(
            v, hn::Load(int16x8_tag,
                        wptr + (static_cast<uint32_t>(base + 3 * delta) >>
                                WARPEDDIFF_PREC_BITS) *
                                   8));
      }
      return hn::BitCast(int32xN_tag, v);
    };
    const auto f0 = LoadCol(0), f1 = LoadCol(2), f2 = LoadCol(4),
               f3 = LoadCol(6);
    const auto r0 = hn::ZipLower(int64xN_tag, f0, f1);
    const auto r1 = hn::ZipLower(int64xN_tag, f2, f3);
    const auto r2 = hn::ZipUpper(int64xN_tag, f0, f1);
    const auto r3 = hn::ZipUpper(int64xN_tag, f2, f3);
    ce0 = hn::BitCast(int16xN_tag, hn::InterleaveLower(int64xN_tag, r0, r1));
    ce1 = hn::BitCast(int16xN_tag, hn::InterleaveUpper(int64xN_tag, r0, r1));
    ce2 = hn::BitCast(int16xN_tag, hn::InterleaveLower(int64xN_tag, r2, r3));
    ce3 = hn::BitCast(int16xN_tag, hn::InterleaveUpper(int64xN_tag, r2, r3));
    const auto g0 = LoadCol(1), g1 = LoadCol(3), g2 = LoadCol(5),
               g3 = LoadCol(7);
    const auto q0 = hn::ZipLower(int64xN_tag, g0, g1);
    const auto q1 = hn::ZipLower(int64xN_tag, g2, g3);
    const auto q2 = hn::ZipUpper(int64xN_tag, g0, g1);
    const auto q3 = hn::ZipUpper(int64xN_tag, g2, g3);
    co0 = hn::BitCast(int16xN_tag, hn::InterleaveLower(int64xN_tag, q0, q1));
    co1 = hn::BitCast(int16xN_tag, hn::InterleaveUpper(int64xN_tag, q0, q1));
    co2 = hn::BitCast(int16xN_tag, hn::InterleaveLower(int64xN_tag, q2, q3));
    co3 = hn::BitCast(int16xN_tag, hn::InterleaveUpper(int64xN_tag, q2, q3));
  }
}

template <typename D>
HWY_ATTR HWY_INLINE void FilterHorizReg(
    D tag, const hn::VFromD<D> src,
    const hn::VFromD<hn::Repartition<int8_t, D>> c0,
    const hn::VFromD<hn::Repartition<int8_t, D>> c1,
    const hn::VFromD<hn::Repartition<int8_t, D>> c2,
    const hn::VFromD<hn::Repartition<int8_t, D>> c3, const hn::VFromD<D> sh0,
    const hn::VFromD<D> sh1, const hn::VFromD<D> sh2, const hn::VFromD<D> sh3,
    const IVec16 round_const, const int shift, int16_t *HWY_RESTRICT out_ptr) {
  (void)tag;
  constexpr hn::Repartition<int16_t, D> rtag;
  constexpr hn::Repartition<uint16_t, D> urtag;
  const auto res_02 =
      hn::SatWidenMulPairwiseAdd(rtag, hn::TableLookupBytes(src, sh0), c0);
  const auto res_46 =
      hn::SatWidenMulPairwiseAdd(rtag, hn::TableLookupBytes(src, sh1), c1);
  const auto res_13 =
      hn::SatWidenMulPairwiseAdd(rtag, hn::TableLookupBytes(src, sh2), c2);
  const auto res_57 =
      hn::SatWidenMulPairwiseAdd(rtag, hn::TableLookupBytes(src, sh3), c3);
  const auto res =
      hn::Add(hn::Add(hn::Add(res_02, res_46), hn::Add(res_13, res_57)),
              hn::ResizeBitCast(rtag, round_const));
  const auto ures = hn::BitCast(urtag, res);
  const auto shifted =
      (shift == 3) ? hn::ShiftRight<3>(ures) : hn::ShiftRightSame(ures, shift);
  hn::StoreU(hn::BitCast(rtag, shifted), rtag, out_ptr);
}

HWY_INLINE void CopyHorzOverlap7Rows(int16_t *HWY_RESTRICT horz_out) {
  for (int idx = 0; idx < 64; idx += 8) {
    hn::Store(hn::Load(int16x8_tag, horz_out + 64 + idx), int16x8_tag,
              horz_out + idx);
  }
}

template <SmallShearMode HMode, bool BetaZero, bool Clamped>
HWY_ATTR HWY_INLINE void WarpHorizBranchless(
    const uint8_t *HWY_RESTRICT ref, int16_t *HWY_RESTRICT horz_out, int stride,
    int32_t ix4, int32_t iy4, int32_t sx4, int alpha, int beta,
    uint32_t alpha_recip, int start_k, int end_k, int height,
    const IVec16 round_const, const int reduce_bits_horiz) {
  const auto sh0_full = GetShuffle0();
  const auto sh1_full = GetShuffle1();
  const auto sh2_full = GetShuffle2();
  const auto sh3_full = GetShuffle3();
  const uint8_t *HWY_RESTRICT col_ptr = ref + ix4 - 7;
  int k = start_k;

  if constexpr (BetaZero) {
    IVec8x16 c0, c1, c2, c3;
    PrepHoriz1RowReg<HMode>(sx4, alpha_recip, alpha, c0, c1, c2, c3);
    if constexpr (uint8xN_tag.MaxBlocks() >= 3) {
      constexpr hn::Repartition<int8_t, decltype(uint8xN_tag)> i8_tag;
      const auto vc0 = hn::BroadcastBlock<0>(hn::ResizeBitCast(i8_tag, c0));
      const auto vc1 = hn::BroadcastBlock<0>(hn::ResizeBitCast(i8_tag, c1));
      const auto vc2 = hn::BroadcastBlock<0>(hn::ResizeBitCast(i8_tag, c2));
      const auto vc3 = hn::BroadcastBlock<0>(hn::ResizeBitCast(i8_tag, c3));
      const int s2 = stride * 2, s3 = stride * 3;
      for (; k <= end_k - 4; k += 4) {
        const auto src =
            Clamped
                ? LoadRowsClamped(uint8xN_tag, col_ptr, stride, iy4 + k, height)
                : LoadRowsInterior(uint8xN_tag, col_ptr + (iy4 + k) * stride,
                                   stride, s2, s3);
        FilterHorizReg(uint8xN_tag, src, vc0, vc1, vc2, vc3, sh0_full, sh1_full,
                       sh2_full, sh3_full, round_const, reduce_bits_horiz,
                       horz_out + (k + 7) * 8);
      }
    }
    if constexpr (uint8xN_tag.MaxBlocks() >= 2) {
      constexpr hn::Repartition<int8_t, decltype(uint8x32_tag)> i8_32;
      const auto vc0 = hn::BroadcastBlock<0>(hn::ResizeBitCast(i8_32, c0));
      const auto vc1 = hn::BroadcastBlock<0>(hn::ResizeBitCast(i8_32, c1));
      const auto vc2 = hn::BroadcastBlock<0>(hn::ResizeBitCast(i8_32, c2));
      const auto vc3 = hn::BroadcastBlock<0>(hn::ResizeBitCast(i8_32, c3));
      const auto sh0 = hn::ResizeBitCast(uint8x32_tag, sh0_full);
      const auto sh1 = hn::ResizeBitCast(uint8x32_tag, sh1_full);
      const auto sh2 = hn::ResizeBitCast(uint8x32_tag, sh2_full);
      const auto sh3 = hn::ResizeBitCast(uint8x32_tag, sh3_full);
      const uint8_t *HWY_RESTRICT rptr = col_ptr + (iy4 + k) * stride;
      for (; k <= end_k - 2; k += 2, rptr += 2 * stride) {
        const auto src =
            Clamped ? LoadRowsClamped(uint8x32_tag, col_ptr, stride, iy4 + k,
                                      height)
                    : LoadRowsInterior(uint8x32_tag, rptr, stride, 0, 0);
        FilterHorizReg(uint8x32_tag, src, vc0, vc1, vc2, vc3, sh0, sh1, sh2,
                       sh3, round_const, reduce_bits_horiz,
                       horz_out + (k + 7) * 8);
      }
    }
    const auto sh0 = hn::ResizeBitCast(uint8x16_tag, sh0_full);
    const auto sh1 = hn::ResizeBitCast(uint8x16_tag, sh1_full);
    const auto sh2 = hn::ResizeBitCast(uint8x16_tag, sh2_full);
    const auto sh3 = hn::ResizeBitCast(uint8x16_tag, sh3_full);
    for (; k < end_k; ++k) {
      const int iy = Clamped ? clamp(iy4 + k, 0, height - 1) : (iy4 + k);
      const auto src = hn::LoadU(uint8x16_tag, col_ptr + iy * stride);
      FilterHorizReg(uint8x16_tag, src, c0, c1, c2, c3, sh0, sh1, sh2, sh3,
                     round_const, reduce_bits_horiz, horz_out + (k + 7) * 8);
    }
  } else {
    int32_t sx = sx4 + beta * (k + 4);
    if constexpr (uint8xN_tag.MaxBlocks() >= 2) {
      constexpr hn::Repartition<int8_t, decltype(uint8x32_tag)> i8_32;
      const auto sh0 = hn::ResizeBitCast(uint8x32_tag, sh0_full);
      const auto sh1 = hn::ResizeBitCast(uint8x32_tag, sh1_full);
      const auto sh2 = hn::ResizeBitCast(uint8x32_tag, sh2_full);
      const auto sh3 = hn::ResizeBitCast(uint8x32_tag, sh3_full);
      const uint8_t *HWY_RESTRICT rptr = col_ptr + (iy4 + k) * stride;
      for (; k <= end_k - 2; k += 2, sx += 2 * beta, rptr += 2 * stride) {
        const auto src =
            Clamped ? LoadRowsClamped(uint8x32_tag, col_ptr, stride, iy4 + k,
                                      height)
                    : LoadRowsInterior(uint8x32_tag, rptr, stride, 0, 0);
        hn::VFromD<decltype(i8_32)> vc0, vc1, vc2, vc3;
        PrepHoriz2RowReg<HMode>(i8_32, sx, beta, alpha_recip, alpha, vc0, vc1,
                                vc2, vc3);
        FilterHorizReg(uint8x32_tag, src, vc0, vc1, vc2, vc3, sh0, sh1, sh2,
                       sh3, round_const, reduce_bits_horiz,
                       horz_out + (k + 7) * 8);
      }
    }
    if (k < end_k) {
      const auto sh0 = hn::ResizeBitCast(uint8x16_tag, sh0_full);
      const auto sh1 = hn::ResizeBitCast(uint8x16_tag, sh1_full);
      const auto sh2 = hn::ResizeBitCast(uint8x16_tag, sh2_full);
      const auto sh3 = hn::ResizeBitCast(uint8x16_tag, sh3_full);
      for (; k < end_k; ++k, sx += beta) {
        const int iy = Clamped ? clamp(iy4 + k, 0, height - 1) : (iy4 + k);
        const auto src = hn::LoadU(uint8x16_tag, col_ptr + iy * stride);
        IVec8x16 c0, c1, c2, c3;
        PrepHoriz1RowReg<HMode>(sx, alpha_recip, alpha, c0, c1, c2, c3);
        FilterHorizReg(uint8x16_tag, src, c0, c1, c2, c3, sh0, sh1, sh2, sh3,
                       round_const, reduce_bits_horiz, horz_out + (k + 7) * 8);
      }
    }
  }
}

template <bool IsCompound>
HWY_ATTR HWY_INLINE void StoreVertFast(IVec32 res_lo, IVec32 res_hi,
                                       const IVec16 wt,
                                       const IVec16 res_sub_round_const,
                                       uint8_t *HWY_RESTRICT pred,
                                       ConvolveParams *HWY_RESTRICT conv_params,
                                       int i, int j, int row,
                                       const int reduce_bits_vert, int p_stride,
                                       int p_width, const int round_bits) {
  if constexpr (!IsCompound) {
    const auto rlo = (reduce_bits_vert == 11)
                         ? hn::ShiftRight<11>(res_lo)
                         : hn::ShiftRightSame(res_lo, reduce_bits_vert);
    if (p_width == 4) {
      const auto r16 = hn::ReorderDemote2To(int16xN_tag, rlo, rlo);
      const auto r8 = hn::ReorderDemote2To(uint8xN_tag, r16, r16);
      StoreRows(uint8x4_tag, uint8xN_tag, r8, p_stride, i + row, j, pred);
    } else {
      const auto rhi = (reduce_bits_vert == 11)
                           ? hn::ShiftRight<11>(res_hi)
                           : hn::ShiftRightSame(res_hi, reduce_bits_vert);
      const auto r16 = hn::ReorderDemote2To(int16xN_tag, rlo, rhi);
      const auto r8 = hn::ReorderDemote2To(uint8xN_tag, r16, r16);
      StoreRows(uint8x8_tag, uint8xN_tag, r8, p_stride, i + row, j, pred);
    }
  } else {
    StoreVerticalFilterOutput(res_lo, res_hi, wt, res_sub_round_const, pred,
                              conv_params, i, j, row, reduce_bits_vert,
                              p_stride, p_width, round_bits);
  }
}

template <SmallShearMode VMode, bool DeltaZero, bool IsCompound>
HWY_ATTR HWY_INLINE void WarpVertBranchless(
    uint8_t *HWY_RESTRICT pred, const int16_t *HWY_RESTRICT horz_out,
    ConvolveParams *HWY_RESTRICT conv_params, int gamma, int delta,
    uint32_t gamma_recip, int p_height, int p_stride, int p_width, int i, int j,
    int32_t sy4, const int reduce_bits_vert, const IVec32 res_add_const,
    const int round_bits, const IVec16 res_sub_round_const, const IVec16 wt) {
  constexpr int kStep = static_cast<int>(int16xN_tag.MaxBlocks());
  IVec16 lo0, lo1, lo2 = hn::Undefined(int16xN_tag), lo3;
  IVec16 hi0, hi1, hi2 = hn::Undefined(int16xN_tag), hi3;
  if constexpr (kStep >= 3) {
    const auto h0 = hn::Load(int16xN_tag, horz_out + 0 * 8);
    const auto h1 = hn::LoadU(int16xN_tag, horz_out + 1 * 8);
    const auto h2 = hn::LoadU(int16xN_tag, horz_out + 2 * 8);
    const auto h3 = hn::LoadU(int16xN_tag, horz_out + 3 * 8);
    lo0 = hn::InterleaveLower(int16xN_tag, h0, h1);
    hi0 = hn::InterleaveUpper(int16xN_tag, h0, h1);
    lo1 = hn::InterleaveLower(int16xN_tag, h2, h3);
    hi1 = hn::InterleaveUpper(int16xN_tag, h2, h3);
  } else if constexpr (kStep == 2) {
    const auto h0 = hn::Load(int16xN_tag, horz_out + 0 * 8);
    const auto h1 = hn::LoadU(int16xN_tag, horz_out + 1 * 8);
    const auto h2 = hn::Load(int16xN_tag, horz_out + 2 * 8);
    const auto h3 = hn::LoadU(int16xN_tag, horz_out + 3 * 8);
    const auto h4 = hn::Load(int16xN_tag, horz_out + 4 * 8);
    const auto h5 = hn::LoadU(int16xN_tag, horz_out + 5 * 8);
    lo0 = hn::InterleaveLower(int16xN_tag, h0, h1);
    hi0 = hn::InterleaveUpper(int16xN_tag, h0, h1);
    lo1 = hn::InterleaveLower(int16xN_tag, h2, h3);
    hi1 = hn::InterleaveUpper(int16xN_tag, h2, h3);
    lo2 = hn::InterleaveLower(int16xN_tag, h4, h5);
    hi2 = hn::InterleaveUpper(int16xN_tag, h4, h5);
  } else {
    const auto h0 = hn::Load(int16xN_tag, horz_out + 0 * 8);
    const auto h1 = hn::Load(int16xN_tag, horz_out + 1 * 8);
    const auto h2 = hn::Load(int16xN_tag, horz_out + 2 * 8);
    const auto h3 = hn::Load(int16xN_tag, horz_out + 3 * 8);
    const auto h4 = hn::Load(int16xN_tag, horz_out + 4 * 8);
    const auto h5 = hn::Load(int16xN_tag, horz_out + 5 * 8);
    lo0 = hn::InterleaveLower(int16xN_tag, h0, h1);
    hi0 = hn::InterleaveUpper(int16xN_tag, h0, h1);
    lo1 = hn::InterleaveLower(int16xN_tag, h2, h3);
    hi1 = hn::InterleaveUpper(int16xN_tag, h2, h3);
    lo2 = hn::InterleaveLower(int16xN_tag, h4, h5);
    hi2 = hn::InterleaveUpper(int16xN_tag, h4, h5);
  }

  IVec16 ce0, ce1, ce2, ce3, co0, co1, co2, co3;
  if constexpr (DeltaZero) {
    hn::Vec<decltype(int16x8_tag)> e0, e1, e2, e3, o0, o1, o2, o3;
    PrepVert1RowReg<VMode>(sy4, gamma_recip, gamma, e0, e1, e2, e3, o0, o1, o2,
                           o3);
    ce0 = hn::BroadcastBlock<0>(hn::ResizeBitCast(int16xN_tag, e0));
    ce1 = hn::BroadcastBlock<0>(hn::ResizeBitCast(int16xN_tag, e1));
    ce2 = hn::BroadcastBlock<0>(hn::ResizeBitCast(int16xN_tag, e2));
    ce3 = hn::BroadcastBlock<0>(hn::ResizeBitCast(int16xN_tag, e3));
    co0 = hn::BroadcastBlock<0>(hn::ResizeBitCast(int16xN_tag, o0));
    co1 = hn::BroadcastBlock<0>(hn::ResizeBitCast(int16xN_tag, o1));
    co2 = hn::BroadcastBlock<0>(hn::ResizeBitCast(int16xN_tag, o2));
    co3 = hn::BroadcastBlock<0>(hn::ResizeBitCast(int16xN_tag, o3));
  }

  const int end_row = AOMMIN(8, p_height - i);
  int32_t sy = sy4;
  for (int row = 0; row < end_row; row += kStep, sy += kStep * delta) {
    if constexpr (!DeltaZero) {
      PrepVertNRowReg<VMode>(sy, delta, gamma_recip, gamma, ce0, ce1, ce2, ce3,
                             co0, co1, co2, co3);
    }
    if constexpr (kStep >= 3) {
      const auto h4 = hn::Load(int16xN_tag, horz_out + (row + 4) * 8);
      const auto h5 = hn::LoadU(int16xN_tag, horz_out + (row + 5) * 8);
      const auto h6 = hn::LoadU(int16xN_tag, horz_out + (row + 6) * 8);
      const auto h7 = hn::LoadU(int16xN_tag, horz_out + (row + 7) * 8);
      lo2 = hn::InterleaveLower(int16xN_tag, h4, h5);
      hi2 = hn::InterleaveUpper(int16xN_tag, h4, h5);
      lo3 = hn::InterleaveLower(int16xN_tag, h6, h7);
      hi3 = hn::InterleaveUpper(int16xN_tag, h6, h7);
    } else {
      const auto h6 = hn::Load(int16xN_tag, horz_out + (row + 6) * 8);
      const auto h7 = hn::LoadU(int16xN_tag, horz_out + (row + 7) * 8);
      lo3 = hn::InterleaveLower(int16xN_tag, h6, h7);
      hi3 = hn::InterleaveUpper(int16xN_tag, h6, h7);
    }

    const auto ev = hn::Add(
        hn::Add(res_add_const, hn::WidenMulPairwiseAdd(int32xN_tag, lo0, ce0)),
        hn::Add(hn::WidenMulPairwiseAdd(int32xN_tag, lo1, ce1),
                hn::Add(hn::WidenMulPairwiseAdd(int32xN_tag, lo2, ce2),
                        hn::WidenMulPairwiseAdd(int32xN_tag, lo3, ce3))));
    if constexpr (VMode == SmallShearMode::kZero) {
      const auto od = hn::Add(
          hn::Add(res_add_const,
                  hn::WidenMulPairwiseAdd(int32xN_tag, hi0, ce0)),
          hn::Add(hn::WidenMulPairwiseAdd(int32xN_tag, hi1, ce1),
                  hn::Add(hn::WidenMulPairwiseAdd(int32xN_tag, hi2, ce2),
                          hn::WidenMulPairwiseAdd(int32xN_tag, hi3, ce3))));
      StoreVertFast<IsCompound>(hn::InterleaveLower(int32xN_tag, ev, od),
                                hn::InterleaveUpper(int32xN_tag, ev, od), wt,
                                res_sub_round_const, pred, conv_params, i, j,
                                row, reduce_bits_vert, p_stride, p_width,
                                round_bits);
    } else {
      const auto od = hn::Add(
          hn::Add(res_add_const,
                  hn::WidenMulPairwiseAdd(int32xN_tag, hi0, co0)),
          hn::Add(hn::WidenMulPairwiseAdd(int32xN_tag, hi1, co1),
                  hn::Add(hn::WidenMulPairwiseAdd(int32xN_tag, hi2, co2),
                          hn::WidenMulPairwiseAdd(int32xN_tag, hi3, co3))));
      StoreVertFast<IsCompound>(hn::InterleaveLower(int32xN_tag, ev, od),
                                hn::InterleaveUpper(int32xN_tag, ev, od), wt,
                                res_sub_round_const, pred, conv_params, i, j,
                                row, reduce_bits_vert, p_stride, p_width,
                                round_bits);
    }

    if (row + kStep < end_row) {
      if constexpr (kStep >= 3) {
        lo0 = lo2;
        lo1 = lo3;
        hi0 = hi2;
        hi1 = hi3;
      } else if constexpr (kStep == 2) {
        lo0 = lo1;
        lo1 = lo2;
        lo2 = lo3;
        hi0 = hi1;
        hi1 = hi2;
        hi2 = hi3;
      } else {
        lo0 = hn::InterleaveEven(hn::ShiftRightLanes<1>(int16xN_tag, lo0), lo1);
        lo1 = hn::InterleaveEven(hn::ShiftRightLanes<1>(int16xN_tag, lo1), lo2);
        lo2 = hn::InterleaveEven(hn::ShiftRightLanes<1>(int16xN_tag, lo2), lo3);
        hi0 = hn::InterleaveEven(hn::ShiftRightLanes<1>(int16xN_tag, hi0), hi1);
        hi1 = hn::InterleaveEven(hn::ShiftRightLanes<1>(int16xN_tag, hi1), hi2);
        hi2 = hn::InterleaveEven(hn::ShiftRightLanes<1>(int16xN_tag, hi2), hi3);
      }
    }
  }
}

template <bool IsCompound>
HWY_ATTR AOM_WARP_HOT void WarpAffineRun(
    const int32_t *HWY_RESTRICT mat, const uint8_t *HWY_RESTRICT ref, int width,
    int height, int stride, uint8_t *HWY_RESTRICT pred, int p_col, int p_row,
    int p_width, int p_height, int p_stride, int subsampling_x,
    int subsampling_y, ConvolveParams *HWY_RESTRICT conv_params, int16_t alpha,
    int16_t beta, int16_t gamma, int16_t delta) {
  constexpr int bd = 8;
  const int reduce_bits_horiz = conv_params->round_0;
  const int reduce_bits_vert =
      IsCompound ? conv_params->round_1 : 2 * FILTER_BITS - reduce_bits_horiz;
  constexpr int offset_bits_horiz = bd + FILTER_BITS - 1;
  assert(IMPLIES(conv_params->is_compound, conv_params->dst != NULL));
  assert(IMPLIES(conv_params->do_average, conv_params->is_compound));

  const auto round_const = hn::Set(
      int16xN_tag, (1 << offset_bits_horiz) + ((1 << reduce_bits_horiz) >> 1));
  const int round_bits =
      2 * FILTER_BITS - conv_params->round_0 - conv_params->round_1;
  IVec16 res_sub_round_const = hn::Zero(int16xN_tag);
  IVec16 wt = hn::Zero(int16xN_tag);
  IVec32 res_add_const_1;
  if constexpr (IsCompound) {
    const int offset_bits_vert = bd + 2 * FILTER_BITS - reduce_bits_horiz;
    const auto reduce_bits_vert_const =
        hn::Set(int32xN_tag, ((1 << reduce_bits_vert) >> 1));
    const auto res_add_const = hn::Set(int32xN_tag, 1 << offset_bits_vert);
    IVec16 res_sub_const, round_bits_const;
    UnpackWeightsAndSetRoundConst(conv_params, round_bits, offset_bits_vert,
                                  res_sub_const, round_bits_const, wt);
    res_sub_round_const = hn::Add(res_sub_const, round_bits_const);
    res_add_const_1 = hn::Add(reduce_bits_vert_const, res_add_const);
  } else {
    res_add_const_1 = hn::Set(int32xN_tag, -(1 << (bd + reduce_bits_vert - 1)) +
                                               ((1 << reduce_bits_vert) >> 1));
  }

  const int32_t const1 = alpha * (-4) + beta * (-4) +
                         (1 << (WARPEDDIFF_PREC_BITS - 1)) +
                         (WARPEDPIXEL_PREC_SHIFTS << WARPEDDIFF_PREC_BITS);
  const int32_t const2 = gamma * (-4) + delta * (-4) +
                         (1 << (WARPEDDIFF_PREC_BITS - 1)) +
                         (WARPEDPIXEL_PREC_SHIFTS << WARPEDDIFF_PREC_BITS);
  constexpr int32_t const3 = ((1 << WARP_PARAM_REDUCE_BITS) - 1);
  const int16_t const4 = (1 << (bd + FILTER_BITS - reduce_bits_horiz - 1));
  const int16_t const5 = (1 << (FILTER_BITS - reduce_bits_horiz));

  const int64_t dst_x_stride_j =
      static_cast<int64_t>(mat[2]) * (8 << subsampling_x);
  const int64_t dst_y_stride_j =
      static_cast<int64_t>(mat[4]) * (8 << subsampling_x);
  const int64_t dst_x_stride_i =
      static_cast<int64_t>(mat[3]) * (8 << subsampling_y);
  const int64_t dst_y_stride_i =
      static_cast<int64_t>(mat[5]) * (8 << subsampling_y);
  const int32_t src_x_0 = (p_col + 4) << subsampling_x;
  const int32_t src_y_0 = (p_row + 4) << subsampling_y;
  int64_t dst_x_col = static_cast<int64_t>(mat[2]) * src_x_0 +
                      static_cast<int64_t>(mat[3]) * src_y_0 +
                      static_cast<int64_t>(mat[0]);
  int64_t dst_y_col = static_cast<int64_t>(mat[4]) * src_x_0 +
                      static_cast<int64_t>(mat[5]) * src_y_0 +
                      static_cast<int64_t>(mat[1]);

  const uint32_t alpha_recip = WarpSmallRecip(alpha);
  const uint32_t gamma_recip = WarpSmallRecip(gamma);
  const int hmode = (alpha == 0)                   ? 0
                    : (alpha > 0 && alpha <= 146)  ? 1
                    : (alpha < 0 && alpha >= -146) ? 2
                                                   : 3;
  const int vmode = (gamma == 0)                   ? 0
                    : (gamma > 0 && gamma <= 146)  ? 1
                    : (gamma < 0 && gamma >= -146) ? 2
                                                   : 3;

  HWY_ALIGN int16_t horz_out[8 * 16 + hn::MaxLanes(int16xN_tag)];
  hn::Store(hn::Zero(int16x8_tag), int16x8_tag, horz_out + 15 * 8);

  // Column-major 8x8 tile loop: zero data-dependent inner-loop branches;
  // reuses 7/15 overlapping horizontal rows whenever vertically adjacent tiles
  // share identical source row/phase steps (d == 0, or matching uniform/split
  // phase for beta == 0).
  for (int j = 0; j < p_width; j += 8) {
    int64_t dst_x = dst_x_col;
    int64_t dst_y = dst_y_col;
    bool prev_interior = false;
    int32_t prev_ix4 = 0, prev_iy4 = 0, prev_sx4 = 0;

    for (int i = 0; i < p_height; i += 8) {
      const int64_t x4 = dst_x >> subsampling_x;
      const int64_t y4 = dst_y >> subsampling_y;
      const int32_t ix4 = static_cast<int32_t>(x4 >> WARPEDMODEL_PREC_BITS);
      int32_t sx4 =
          static_cast<int32_t>(x4 & ((1 << WARPEDMODEL_PREC_BITS) - 1));
      const int32_t iy4 = static_cast<int32_t>(y4 >> WARPEDMODEL_PREC_BITS);
      int32_t sy4 =
          static_cast<int32_t>(y4 & ((1 << WARPEDMODEL_PREC_BITS) - 1));
      sx4 = (sx4 + const1) & ~const3;
      sy4 = (sy4 + const2) & ~const3;

      if (ix4 >= 7 && ix4 + 9 <= width) {
        const int end_k = AOMMIN(8, p_height - i);
        const bool interior = (iy4 >= 7 && iy4 + 7 < height);
        int start_k = -7;
        if (interior && prev_interior && ix4 == prev_ix4 &&
            iy4 == prev_iy4 + 8) {
          const int32_t d = sx4 - (prev_sx4 + 8 * beta);
          if (d == 0) {
            CopyHorzOverlap7Rows(horz_out);
            start_k = 0;
          } else if (beta == 0 && d > -1024 && d < 1024) {
            bool reuse = false;
            if (hmode == 0) {
              reuse = (((sx4 ^ prev_sx4) >> WARPEDDIFF_PREC_BITS) == 0);
            } else if (hmode == 1) {
              uint32_t b0, s0, b1, s1;
              SmallStepBaseSplit<false>(sx4, alpha_recip, b0, s0);
              SmallStepBaseSplit<false>(prev_sx4, alpha_recip, b1, s1);
              reuse = (b0 == b1 && s0 == s1);
            } else if (hmode == 2) {
              uint32_t b0, s0, b1, s1;
              SmallStepBaseSplit<true>(sx4, alpha_recip, b0, s0);
              SmallStepBaseSplit<true>(prev_sx4, alpha_recip, b1, s1);
              reuse = (b0 == b1 && s0 == s1);
            }
            if (reuse) {
              CopyHorzOverlap7Rows(horz_out);
              start_k = 0;
            }
          }
        }

#define CALL_HORIZ(HM, BZ, CL)                                                 \
  WarpHorizBranchless<HM, BZ, CL>(ref, horz_out, stride, ix4, iy4, sx4, alpha, \
                                  beta, alpha_recip, start_k, end_k, height,   \
                                  round_const, reduce_bits_horiz)
        if (interior) {
          if (beta != 0) {
            if (hmode == 1)
              CALL_HORIZ(SmallShearMode::kSmallPos, false, false);
            else if (hmode == 2)
              CALL_HORIZ(SmallShearMode::kSmallNeg, false, false);
            else if (hmode == 3)
              CALL_HORIZ(SmallShearMode::kLarge, false, false);
            else
              CALL_HORIZ(SmallShearMode::kZero, false, false);
          } else {
            if (hmode == 0)
              CALL_HORIZ(SmallShearMode::kZero, true, false);
            else if (hmode == 1)
              CALL_HORIZ(SmallShearMode::kSmallPos, true, false);
            else if (hmode == 2)
              CALL_HORIZ(SmallShearMode::kSmallNeg, true, false);
            else
              CALL_HORIZ(SmallShearMode::kLarge, true, false);
          }
          prev_interior = (end_k == 8);
          prev_ix4 = ix4;
          prev_iy4 = iy4;
          prev_sx4 = sx4;
        } else {
          if (hmode == 0)
            CALL_HORIZ(SmallShearMode::kZero, false, true);
          else if (hmode == 1)
            CALL_HORIZ(SmallShearMode::kSmallPos, false, true);
          else if (hmode == 2)
            CALL_HORIZ(SmallShearMode::kSmallNeg, false, true);
          else
            CALL_HORIZ(SmallShearMode::kLarge, false, true);
          prev_interior = false;
        }
#undef CALL_HORIZ
      } else {
        prev_interior = false;
        if (ix4 <= -7) {
          WarpHorizontalFilterOutOfBoundsSet(ref, height, stride, p_height, i,
                                             iy4, const4, const5, 0, horz_out);
        } else if (ix4 >= width + 6) {
          WarpHorizontalFilterOutOfBoundsSet(ref, height, stride, p_height, i,
                                             iy4, const4, const5, width - 1,
                                             horz_out);
        } else {
          WarpHorizontalFilterOutOfBoundsPad(
              ref, stride, ix4, iy4, sx4, alpha, beta, p_height, width, height,
              i, round_const, reduce_bits_horiz, horz_out);
        }
      }

#define CALL_VERT(VM, DZ)                                               \
  WarpVertBranchless<VM, DZ, IsCompound>(                               \
      pred, horz_out, conv_params, gamma, delta, gamma_recip, p_height, \
      p_stride, p_width, i, j, sy4, reduce_bits_vert, res_add_const_1,  \
      round_bits, res_sub_round_const, wt)
      if (delta != 0) {
        if (vmode == 1)
          CALL_VERT(SmallShearMode::kSmallPos, false);
        else if (vmode == 2)
          CALL_VERT(SmallShearMode::kSmallNeg, false);
        else if (vmode == 3)
          CALL_VERT(SmallShearMode::kLarge, false);
        else
          CALL_VERT(SmallShearMode::kZero, false);
      } else {
        if (vmode == 0)
          CALL_VERT(SmallShearMode::kZero, true);
        else if (vmode == 1)
          CALL_VERT(SmallShearMode::kSmallPos, true);
        else if (vmode == 2)
          CALL_VERT(SmallShearMode::kSmallNeg, true);
        else
          CALL_VERT(SmallShearMode::kLarge, true);
      }
#undef CALL_VERT

      dst_x += dst_x_stride_i;
      dst_y += dst_y_stride_i;
    }
    dst_x_col += dst_x_stride_j;
    dst_y_col += dst_y_stride_j;
  }
}

HWY_ATTR AOM_WARP_HOT void WarpAffine(
    const int32_t *HWY_RESTRICT mat, const uint8_t *HWY_RESTRICT ref, int width,
    int height, int stride, uint8_t *HWY_RESTRICT pred, int p_col, int p_row,
    int p_width, int p_height, int p_stride, int subsampling_x,
    int subsampling_y, ConvolveParams *HWY_RESTRICT conv_params, int16_t alpha,
    int16_t beta, int16_t gamma, int16_t delta) {
  if (conv_params->is_compound) {
    WarpAffineRun<true>(mat, ref, width, height, stride, pred, p_col, p_row,
                        p_width, p_height, p_stride, subsampling_x,
                        subsampling_y, conv_params, alpha, beta, gamma, delta);
  } else {
    WarpAffineRun<false>(mat, ref, width, height, stride, pred, p_col, p_row,
                         p_width, p_height, p_stride, subsampling_x,
                         subsampling_y, conv_params, alpha, beta, gamma, delta);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace

#define MAKE_WARP_AFFINE(suffix)                                             \
  extern "C" void av1_warp_affine_##suffix(                                  \
      const int32_t *HWY_RESTRICT mat, const uint8_t *HWY_RESTRICT ref,      \
      int width, int height, int stride, uint8_t *HWY_RESTRICT pred,         \
      int p_col, int p_row, int p_width, int p_height, int p_stride,         \
      int subsampling_x, int subsampling_y,                                  \
      ConvolveParams *HWY_RESTRICT conv_params, int16_t alpha, int16_t beta, \
      int16_t gamma, int16_t delta);                                         \
  HWY_ATTR AOM_WARP_HOT void av1_warp_affine_##suffix(                       \
      const int32_t *HWY_RESTRICT mat, const uint8_t *HWY_RESTRICT ref,      \
      int width, int height, int stride, uint8_t *HWY_RESTRICT pred,         \
      int p_col, int p_row, int p_width, int p_height, int p_stride,         \
      int subsampling_x, int subsampling_y,                                  \
      ConvolveParams *HWY_RESTRICT conv_params, int16_t alpha, int16_t beta, \
      int16_t gamma, int16_t delta) {                                        \
    HWY_NAMESPACE::WarpAffine(mat, ref, width, height, stride, pred, p_col,  \
                              p_row, p_width, p_height, p_stride,            \
                              subsampling_x, subsampling_y, conv_params,     \
                              alpha, beta, gamma, delta);                    \
  }

HWY_AFTER_NAMESPACE();

#endif  // AOM_AV1_COMMON_WARP_PLANE_HWY_H_
