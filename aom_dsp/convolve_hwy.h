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

#ifndef AOM_AOM_DSP_CONVOLVE_HWY_H_
#define AOM_AOM_DSP_CONVOLVE_HWY_H_

#include "config/aom_config.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "aom_dsp/arm/aom_filter.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();

namespace {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename V, size_t kN>
HWY_ATTR HWY_INLINE void ShiftLeft1(V (&a)[kN]) {
  if constexpr (kN >= 2) a[0] = a[1];
  if constexpr (kN >= 3) a[1] = a[2];
  if constexpr (kN >= 4) a[2] = a[3];
  if constexpr (kN >= 5) a[3] = a[4];
  if constexpr (kN >= 6) a[4] = a[5];
  if constexpr (kN >= 7) a[5] = a[6];
  if constexpr (kN >= 8) a[6] = a[7];
}

// Pairwise uint8*int8 fast paths rely on:
//  1. x86 vpackuswb 128-bit in-lane 8-byte half interleaving in
//     hn::ReorderDemote2To (implementation-defined in Highway; differs on
//     SVE/RVV).
//  2. >= 256-bit vectors for CappedTag<uint8_t, 32> (and 512-bit for HWY_AVX3).
#define AOM_CONVOLVE_HWY_X86_PAIRWISE (HWY_ARCH_X86 && HWY_TARGET <= HWY_AVX2)

#if AOM_CONVOLVE_HWY_X86_PAIRWISE
template <int kTaps>
HWY_ATTR HWY_INLINE bool AreTapsEven(const int16_t *filter) {
  if constexpr (kTaps == 2) {
    return ((filter[3] | filter[4]) & 1) == 0;
  } else if constexpr (kTaps == 4) {
    uint64_t v;
    std::memcpy(&v, filter + 2, sizeof(v));
    return (v & 0x0001000100010001ULL) == 0;
  } else {
    uint64_t lo, hi;
    std::memcpy(&lo, filter, sizeof(lo));
    std::memcpy(&hi, filter + 4, sizeof(hi));
    return ((lo | hi) & 0x0001000100010001ULL) == 0;
  }
}

// Across all AV1 8-bit interpolation filters in av1/common/filter.h,
// half-tap sums satisfy pos <= 92 and neg >= -28 (worst case 8-tap sharp
// half-pel), keeping all intermediate pairwise sums + rounding (32) in
// [-7140, 23492] (inside signed int16_t in any summation order).
HWY_ATTR HWY_INLINE int8_t PackHalfTap(int16_t tap) {
  assert(tap >= -256 && tap <= 254);
  return static_cast<int8_t>(tap >> 1);
}

template <typename D8>
HWY_ATTR HWY_INLINE hn::VFromD<hn::Repartition<int8_t, D8>> BroadcastPair(
    D8 /*tag*/, int8_t a, int8_t b) {
  constexpr hn::Repartition<int8_t, D8> i8_tag;
  constexpr hn::Repartition<uint16_t, D8> u16_tag;
  const uint16_t pair = static_cast<uint16_t>(
      static_cast<uint8_t>(a) |
      (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8));
  return hn::BitCast(i8_tag, hn::Set(u16_tag, pair));
}

template <int kTaps, typename D8>
struct HorizFilter;

template <typename D8>
struct HorizFilter<2, D8> {
  using D16 = hn::Repartition<int16_t, D8>;
  using DI8 = hn::Repartition<int8_t, D8>;
  hn::VFromD<D8> shuf01;
  hn::VFromD<DI8> coeff01;
  hn::VFromD<D16> round_vec;

  HWY_ATTR HWY_INLINE explicit HorizFilter(const int16_t *filter_x) {
    constexpr D8 u8_tag;
    constexpr D16 i16_tag;
    shuf01 = hn::Dup128VecFromValues(u8_tag, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                     6, 7, 7, 8);
    coeff01 = BroadcastPair(u8_tag, PackHalfTap(filter_x[3]),
                            PackHalfTap(filter_x[4]));
    round_vec = hn::Set(i16_tag, 1 << (FILTER_BITS - 2));
  }

  HWY_ATTR HWY_INLINE hn::VFromD<D16> Apply(hn::VFromD<D8> v) const {
    constexpr D16 i16_tag;
    const auto s01 = hn::SatWidenMulPairwiseAdd(
        i16_tag, hn::TableLookupBytes(v, shuf01), coeff01);
    return hn::ShiftRight<FILTER_BITS - 1>(hn::Add(s01, round_vec));
  }
};

template <typename D8>
struct HorizFilter<4, D8> {
  using D16 = hn::Repartition<int16_t, D8>;
  using DI8 = hn::Repartition<int8_t, D8>;
  hn::VFromD<D8> shuf01, shuf23;
  hn::VFromD<DI8> coeff01, coeff23;
  hn::VFromD<D16> round_vec;

  HWY_ATTR HWY_INLINE explicit HorizFilter(const int16_t *filter_x) {
    constexpr D8 u8_tag;
    constexpr D16 i16_tag;
    shuf01 = hn::Dup128VecFromValues(u8_tag, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                     6, 7, 7, 8);
    shuf23 = hn::Dup128VecFromValues(u8_tag, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8,
                                     8, 9, 9, 10);
    coeff01 = BroadcastPair(u8_tag, PackHalfTap(filter_x[2]),
                            PackHalfTap(filter_x[3]));
    coeff23 = BroadcastPair(u8_tag, PackHalfTap(filter_x[4]),
                            PackHalfTap(filter_x[5]));
    round_vec = hn::Set(i16_tag, 1 << (FILTER_BITS - 2));
  }

  HWY_ATTR HWY_INLINE hn::VFromD<D16> Apply(hn::VFromD<D8> v) const {
    constexpr D16 i16_tag;
    const auto s01 = hn::SatWidenMulPairwiseAdd(
        i16_tag, hn::TableLookupBytes(v, shuf01), coeff01);
    const auto s23 = hn::SatWidenMulPairwiseAdd(
        i16_tag, hn::TableLookupBytes(v, shuf23), coeff23);
    const auto sum = hn::Add(s01, s23);
    return hn::ShiftRight<FILTER_BITS - 1>(hn::Add(sum, round_vec));
  }
};

template <typename D8>
struct HorizFilter<8, D8> {
  using D16 = hn::Repartition<int16_t, D8>;
  using DI8 = hn::Repartition<int8_t, D8>;
  hn::VFromD<D8> shuf01, shuf23, shuf45, shuf67;
  hn::VFromD<DI8> coeff01, coeff23, coeff45, coeff67;
  hn::VFromD<D16> round_vec;

  HWY_ATTR HWY_INLINE explicit HorizFilter(const int16_t *filter_x) {
    constexpr D8 u8_tag;
    constexpr D16 i16_tag;
    shuf01 = hn::Dup128VecFromValues(u8_tag, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                     6, 7, 7, 8);
    shuf23 = hn::Dup128VecFromValues(u8_tag, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8,
                                     8, 9, 9, 10);
    shuf45 = hn::Dup128VecFromValues(u8_tag, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9,
                                     10, 10, 11, 11, 12);
    shuf67 = hn::Dup128VecFromValues(u8_tag, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11,
                                     11, 12, 12, 13, 13, 14);
    coeff01 = BroadcastPair(u8_tag, PackHalfTap(filter_x[0]),
                            PackHalfTap(filter_x[1]));
    coeff23 = BroadcastPair(u8_tag, PackHalfTap(filter_x[2]),
                            PackHalfTap(filter_x[3]));
    coeff45 = BroadcastPair(u8_tag, PackHalfTap(filter_x[4]),
                            PackHalfTap(filter_x[5]));
    coeff67 = BroadcastPair(u8_tag, PackHalfTap(filter_x[6]),
                            PackHalfTap(filter_x[7]));
    round_vec = hn::Set(i16_tag, 1 << (FILTER_BITS - 2));
  }

  HWY_ATTR HWY_INLINE hn::VFromD<D16> Apply(hn::VFromD<D8> v) const {
    constexpr D16 i16_tag;
    const auto s01 = hn::SatWidenMulPairwiseAdd(
        i16_tag, hn::TableLookupBytes(v, shuf01), coeff01);
    const auto s67 = hn::SatWidenMulPairwiseAdd(
        i16_tag, hn::TableLookupBytes(v, shuf67), coeff67);
    const auto s23 = hn::SatWidenMulPairwiseAdd(
        i16_tag, hn::TableLookupBytes(v, shuf23), coeff23);
    const auto s45 = hn::SatWidenMulPairwiseAdd(
        i16_tag, hn::TableLookupBytes(v, shuf45), coeff45);
    // See PackHalfTap() comment for int16_t intermediate sum bounds.
    const auto sum = hn::Add(hn::Add(s01, s67), hn::Add(s23, s45));
    return hn::ShiftRight<FILTER_BITS - 1>(hn::Add(sum, round_vec));
  }
};

template <int kW>
HWY_ATTR HWY_INLINE void StoreSmallRow(
    hn::VFromD<hn::CappedTag<uint8_t, 16>> row, uint8_t *dst) {
  constexpr hn::CappedTag<uint8_t, 8> u8_8;
  constexpr hn::CappedTag<uint8_t, 4> u8_4;
  if constexpr (kW == 4) {
    hn::StoreU(hn::LowerHalf(u8_4, hn::LowerHalf(u8_8, row)), u8_4, dst);
  } else {
    hn::StoreU(hn::LowerHalf(u8_8, row), u8_8, dst);
  }
}

template <int kTaps, int kW>
HWY_ATTR HWY_INLINE void ConvolveHorizEvenSmall(
    const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,
    ptrdiff_t dst_stride, const int16_t *filter_x, int h) {
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  constexpr hn::CappedTag<uint8_t, 32> u8_32;

#if HWY_TARGET <= HWY_AVX3
  if (h >= 4) {
    constexpr hn::CappedTag<uint8_t, 64> u8_64;
    const HorizFilter<kTaps, hn::CappedTag<uint8_t, 64>> filt64(filter_x);
    while (h >= 4) {
      const auto r0 = hn::LoadU(u8_16, src);
      const auto r1 = hn::LoadU(u8_16, src + src_stride);
      const auto r2 = hn::LoadU(u8_16, src + 2 * src_stride);
      const auto r3 = hn::LoadU(u8_16, src + 3 * src_stride);
      const auto v = hn::Combine(u8_64, hn::Combine(u8_32, r3, r2),
                                 hn::Combine(u8_32, r1, r0));
      const auto res = filt64.Apply(v);
      const auto packed = hn::ReorderDemote2To(u8_64, res, res);
      const auto lo32 = hn::LowerHalf(u8_32, packed);
      const auto hi32 = hn::UpperHalf(u8_32, packed);
      StoreSmallRow<kW>(hn::LowerHalf(u8_16, lo32), dst);
      StoreSmallRow<kW>(hn::UpperHalf(u8_16, lo32), dst + dst_stride);
      StoreSmallRow<kW>(hn::LowerHalf(u8_16, hi32), dst + 2 * dst_stride);
      StoreSmallRow<kW>(hn::UpperHalf(u8_16, hi32), dst + 3 * dst_stride);
      src += 4 * src_stride;
      dst += 4 * dst_stride;
      h -= 4;
    }
  }
#endif

  if (h >= 2) {
    const HorizFilter<kTaps, hn::CappedTag<uint8_t, 32>> filt32(filter_x);
    while (h >= 2) {
      const auto r0 = hn::LoadU(u8_16, src);
      const auto r1 = hn::LoadU(u8_16, src + src_stride);
      const auto v = hn::Combine(u8_32, r1, r0);
      const auto res = filt32.Apply(v);
      const auto packed = hn::ReorderDemote2To(u8_32, res, res);
      StoreSmallRow<kW>(hn::LowerHalf(u8_16, packed), dst);
      StoreSmallRow<kW>(hn::UpperHalf(u8_16, packed), dst + dst_stride);
      src += 2 * src_stride;
      dst += 2 * dst_stride;
      h -= 2;
    }
  }

  if (h & 1) {
    const HorizFilter<kTaps, hn::CappedTag<uint8_t, 16>> filt16(filter_x);
    const auto v = hn::LoadU(u8_16, src);
    const auto res = filt16.Apply(v);
    const auto packed = hn::ReorderDemote2To(u8_16, res, res);
    StoreSmallRow<kW>(packed, dst);
  }
}

// Requires readable right-border padding beyond src + w (for w == 4,
// LoadU(u8_16, src) reads up to src[w + 11], i.e., up to 9/11/12 bytes past
// unshifted src + w for 8/4/2-tap; satisfied by YV12_BUFFER_CONFIG padding).
template <int kTaps>
HWY_ATTR HWY_INLINE void ConvolveHorizEven(const uint8_t *src,
                                           ptrdiff_t src_stride, uint8_t *dst,
                                           ptrdiff_t dst_stride,
                                           const int16_t *filter_x, int w,
                                           int h) {
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  constexpr hn::CappedTag<uint8_t, 32> u8_32;

  if (w == 4) {
    ConvolveHorizEvenSmall<kTaps, 4>(src, src_stride, dst, dst_stride, filter_x,
                                     h);
    return;
  }
  if (w == 8) {
    ConvolveHorizEvenSmall<kTaps, 8>(src, src_stride, dst, dst_stride, filter_x,
                                     h);
    return;
  }
  if (w == 16) {
#if HWY_TARGET <= HWY_AVX3
    if (h >= 4) {
      constexpr hn::CappedTag<uint8_t, 64> u8_64;
      const HorizFilter<kTaps, hn::CappedTag<uint8_t, 64>> filt64(filter_x);
      auto run4 = [&](auto contig_tag) HWY_ATTR {
        while (h >= 4) {
          const auto v0 = hn::Combine(
              u8_64,
              hn::Combine(u8_32, hn::LoadU(u8_16, src + 3 * src_stride),
                          hn::LoadU(u8_16, src + 2 * src_stride)),
              hn::Combine(u8_32, hn::LoadU(u8_16, src + src_stride),
                          hn::LoadU(u8_16, src)));
          const auto v8 = hn::Combine(
              u8_64,
              hn::Combine(u8_32, hn::LoadU(u8_16, src + 3 * src_stride + 8),
                          hn::LoadU(u8_16, src + 2 * src_stride + 8)),
              hn::Combine(u8_32, hn::LoadU(u8_16, src + src_stride + 8),
                          hn::LoadU(u8_16, src + 8)));
          const auto packed =
              hn::ReorderDemote2To(u8_64, filt64.Apply(v0), filt64.Apply(v8));
          if constexpr (decltype(contig_tag)::value) {
            hn::StoreU(packed, u8_64, dst);
          } else {
            const auto lo32 = hn::LowerHalf(u8_32, packed);
            const auto hi32 = hn::UpperHalf(u8_32, packed);
            hn::StoreU(hn::LowerHalf(u8_16, lo32), u8_16, dst);
            hn::StoreU(hn::UpperHalf(u8_16, lo32), u8_16, dst + dst_stride);
            hn::StoreU(hn::LowerHalf(u8_16, hi32), u8_16, dst + 2 * dst_stride);
            hn::StoreU(hn::UpperHalf(u8_16, hi32), u8_16, dst + 3 * dst_stride);
          }
          src += 4 * src_stride;
          dst += 4 * dst_stride;
          h -= 4;
        }
      };
      if (dst_stride == 16) {
        run4(std::true_type{});
      } else {
        run4(std::false_type{});
      }
    }
#endif
    if (h >= 2) {
      const HorizFilter<kTaps, hn::CappedTag<uint8_t, 32>> filt32(filter_x);
      auto run2 = [&](auto contig_tag) HWY_ATTR {
        while (h >= 2) {
          const auto v0 = hn::Combine(u8_32, hn::LoadU(u8_16, src + src_stride),
                                      hn::LoadU(u8_16, src));
          const auto v8 =
              hn::Combine(u8_32, hn::LoadU(u8_16, src + src_stride + 8),
                          hn::LoadU(u8_16, src + 8));
          const auto packed =
              hn::ReorderDemote2To(u8_32, filt32.Apply(v0), filt32.Apply(v8));
          if constexpr (decltype(contig_tag)::value) {
            hn::StoreU(packed, u8_32, dst);
          } else {
            hn::StoreU(hn::LowerHalf(u8_16, packed), u8_16, dst);
            hn::StoreU(hn::UpperHalf(u8_16, packed), u8_16, dst + dst_stride);
          }
          src += 2 * src_stride;
          dst += 2 * dst_stride;
          h -= 2;
        }
      };
      if (dst_stride == 16) {
        run2(std::true_type{});
      } else {
        run2(std::false_type{});
      }
    }
    if (h & 1) {
      const HorizFilter<kTaps, hn::CappedTag<uint8_t, 16>> filt16(filter_x);
      const auto res0 = filt16.Apply(hn::LoadU(u8_16, src));
      const auto res8 = filt16.Apply(hn::LoadU(u8_16, src + 8));
      hn::StoreU(hn::ReorderDemote2To(u8_16, res0, res8), u8_16, dst);
    }
    return;
  }

  // w >= 32 and (w & 31) == 0.
#if HWY_TARGET <= HWY_AVX3
  constexpr hn::CappedTag<uint8_t, 64> u8_64;
  if ((w & 63) == 0) {
    const HorizFilter<kTaps, hn::CappedTag<uint8_t, 64>> filt64(filter_x);
    for (int y = 0; y < h; ++y) {
      const uint8_t *src_row = src + y * src_stride;
      uint8_t *dst_row = dst + y * dst_stride;
      for (int j = 0; j < w; j += 64) {
        const auto v_even = hn::LoadU(u8_64, src_row + j);
        const auto v_odd = hn::LoadU(u8_64, src_row + j + 8);
        const auto packed = hn::ReorderDemote2To(u8_64, filt64.Apply(v_even),
                                                 filt64.Apply(v_odd));
        hn::StoreU(packed, u8_64, dst_row + j);
      }
    }
    return;
  }

  if (h >= 2) {
    const HorizFilter<kTaps, hn::CappedTag<uint8_t, 64>> filt64(filter_x);
    while (h >= 2) {
      for (int j = 0; j < w; j += 32) {
        const auto v_even =
            hn::Combine(u8_64, hn::LoadU(u8_32, src + src_stride + j),
                        hn::LoadU(u8_32, src + j));
        const auto v_odd =
            hn::Combine(u8_64, hn::LoadU(u8_32, src + src_stride + j + 8),
                        hn::LoadU(u8_32, src + j + 8));
        const auto packed = hn::ReorderDemote2To(u8_64, filt64.Apply(v_even),
                                                 filt64.Apply(v_odd));
        hn::StoreU(hn::LowerHalf(u8_32, packed), u8_32, dst + j);
        hn::StoreU(hn::UpperHalf(u8_32, packed), u8_32, dst + dst_stride + j);
      }
      src += 2 * src_stride;
      dst += 2 * dst_stride;
      h -= 2;
    }
  }
  if (h & 1) {
    const HorizFilter<kTaps, hn::CappedTag<uint8_t, 32>> filt32(filter_x);
    for (int j = 0; j < w; j += 32) {
      const auto v_even = hn::LoadU(u8_32, src + j);
      const auto v_odd = hn::LoadU(u8_32, src + j + 8);
      const auto packed = hn::ReorderDemote2To(u8_32, filt32.Apply(v_even),
                                               filt32.Apply(v_odd));
      hn::StoreU(packed, u8_32, dst + j);
    }
  }
#else
  const HorizFilter<kTaps, hn::CappedTag<uint8_t, 32>> filt32(filter_x);
  if ((w & 63) == 0) {
    for (int y = 0; y < h; ++y) {
      const uint8_t *src_row = src + y * src_stride;
      uint8_t *dst_row = dst + y * dst_stride;
      for (int j = 0; j < w; j += 64) {
        const auto v_even0 = hn::LoadU(u8_32, src_row + j);
        const auto v_odd0 = hn::LoadU(u8_32, src_row + j + 8);
        const auto v_even1 = hn::LoadU(u8_32, src_row + j + 32);
        const auto v_odd1 = hn::LoadU(u8_32, src_row + j + 40);
        const auto packed0 = hn::ReorderDemote2To(u8_32, filt32.Apply(v_even0),
                                                  filt32.Apply(v_odd0));
        const auto packed1 = hn::ReorderDemote2To(u8_32, filt32.Apply(v_even1),
                                                  filt32.Apply(v_odd1));
        hn::StoreU(packed0, u8_32, dst_row + j);
        hn::StoreU(packed1, u8_32, dst_row + j + 32);
      }
    }
    return;
  }
  for (int y = 0; y < h; ++y) {
    const uint8_t *src_row = src + y * src_stride;
    uint8_t *dst_row = dst + y * dst_stride;
    for (int j = 0; j < w; j += 32) {
      const auto v_even = hn::LoadU(u8_32, src_row + j);
      const auto v_odd = hn::LoadU(u8_32, src_row + j + 8);
      const auto packed = hn::ReorderDemote2To(u8_32, filt32.Apply(v_even),
                                               filt32.Apply(v_odd));
      hn::StoreU(packed, u8_32, dst_row + j);
    }
  }
#endif
}
#endif  // AOM_CONVOLVE_HWY_X86_PAIRWISE

HWY_ATTR HWY_NOINLINE void ConvolveHoriz2Tap(const uint8_t *src,
                                             ptrdiff_t src_stride, uint8_t *dst,
                                             ptrdiff_t dst_stride,
                                             const int16_t *filter_x, int w,
                                             int h) {
#if AOM_CONVOLVE_HWY_X86_PAIRWISE
  if (AreTapsEven<2>(filter_x) &&
      (w == 4 || w == 8 || w == 16 || (w >= 32 && (w & 31) == 0))) {
    ConvolveHorizEven<2>(src, src_stride, dst, dst_stride, filter_x, w, h);
    return;
  }
#endif

  hn::ScalableTag<int16_t> mul_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> pixel_tag;
  auto filter_0 = hn::Set(mul_tag, filter_x[3]);
  auto filter_1 = hn::Set(mul_tag, filter_x[4]);
  auto vw = hn::Lanes(mul_tag);
  for (int i = 0; i < h; ++i) {
    for (int j = 0; j < w; j += vw) {
      auto src0 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j]));
      auto src1 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 1]));
      auto mulv = hn::RoundingShiftRight<FILTER_BITS>(src0 * filter_0 +
                                                      src1 * filter_1);
      auto mulv_demoted = hn::DemoteTo(pixel_tag, mulv);
      if (j + static_cast<int>(vw) > w) {
        hn::StoreN(mulv_demoted, pixel_tag, &dst[j], w - j);
      } else {
        hn::StoreU(mulv_demoted, pixel_tag, &dst[j]);
      }
    }
    src += src_stride;
    dst += dst_stride;
  }
}

HWY_ATTR HWY_NOINLINE void ConvolveHoriz4Tap(const uint8_t *src,
                                             ptrdiff_t src_stride, uint8_t *dst,
                                             ptrdiff_t dst_stride,
                                             const int16_t *filter_x, int w,
                                             int h) {
#if AOM_CONVOLVE_HWY_X86_PAIRWISE
  if (AreTapsEven<4>(filter_x) &&
      (w == 4 || w == 8 || w == 16 || (w >= 32 && (w & 31) == 0))) {
    ConvolveHorizEven<4>(src, src_stride, dst, dst_stride, filter_x, w, h);
    return;
  }
#endif

  hn::ScalableTag<int32_t> mul_tag;
  hn::Rebind<int16_t, decltype(mul_tag)> i16_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> pixel_tag;
  auto f0 = hn::Set(mul_tag, filter_x[2]);
  auto f1 = hn::Set(mul_tag, filter_x[3]);
  auto f2 = hn::Set(mul_tag, filter_x[4]);
  auto f3 = hn::Set(mul_tag, filter_x[5]);
  auto round_offset = hn::Set(mul_tag, 1 << (FILTER_BITS - 1));
  auto vw = hn::Lanes(mul_tag);
  for (int i = 0; i < h; ++i) {
    for (int j = 0; j < w; j += vw) {
      auto src0 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j]));
      auto src1 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 1]));
      auto src2 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 2]));
      auto src3 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 3]));
      auto result = hn::ShiftRight<FILTER_BITS>(
          src0 * f0 + src1 * f1 + src2 * f2 + src3 * f3 + round_offset);
      auto result_demoted =
          hn::DemoteTo(pixel_tag, hn::DemoteTo(i16_tag, result));
      if (j + static_cast<int>(vw) > w) {
        hn::StoreN(result_demoted, pixel_tag, &dst[j], w - j);
      } else {
        hn::StoreU(result_demoted, pixel_tag, &dst[j]);
      }
    }
    src += src_stride;
    dst += dst_stride;
  }
}

HWY_ATTR HWY_NOINLINE void ConvolveHoriz8Tap(const uint8_t *src,
                                             ptrdiff_t src_stride, uint8_t *dst,
                                             ptrdiff_t dst_stride,
                                             const int16_t *filter_x, int w,
                                             int h) {
#if AOM_CONVOLVE_HWY_X86_PAIRWISE
  if (AreTapsEven<8>(filter_x) &&
      (w == 4 || w == 8 || w == 16 || (w >= 32 && (w & 31) == 0))) {
    ConvolveHorizEven<8>(src, src_stride, dst, dst_stride, filter_x, w, h);
    return;
  }
#endif

  hn::ScalableTag<int32_t> mul_tag;
  hn::Rebind<int16_t, decltype(mul_tag)> i16_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> pixel_tag;
  auto f0 = hn::Set(mul_tag, filter_x[0]);
  auto f1 = hn::Set(mul_tag, filter_x[1]);
  auto f2 = hn::Set(mul_tag, filter_x[2]);
  auto f3 = hn::Set(mul_tag, filter_x[3]);
  auto f4 = hn::Set(mul_tag, filter_x[4]);
  auto f5 = hn::Set(mul_tag, filter_x[5]);
  auto f6 = hn::Set(mul_tag, filter_x[6]);
  auto f7 = hn::Set(mul_tag, filter_x[7]);
  auto round_offset = hn::Set(mul_tag, 1 << (FILTER_BITS - 1));
  auto vw = hn::Lanes(mul_tag);
  for (int i = 0; i < h; ++i) {
    for (int j = 0; j < w; j += vw) {
      auto src0 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j]));
      auto src1 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 1]));
      auto src2 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 2]));
      auto src3 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 3]));
      auto src4 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 4]));
      auto src5 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 5]));
      auto src6 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 6]));
      auto src7 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 7]));
      auto sum = src0 * f0 + src1 * f1 + src2 * f2 + src3 * f3 + src4 * f4 +
                 src5 * f5 + src6 * f6 + src7 * f7;
      auto result = hn::ShiftRight<FILTER_BITS>(sum + round_offset);
      auto result_demoted =
          hn::DemoteTo(pixel_tag, hn::DemoteTo(i16_tag, result));
      if (j + static_cast<int>(vw) > w) {
        hn::StoreN(result_demoted, pixel_tag, &dst[j], w - j);
      } else {
        hn::StoreU(result_demoted, pixel_tag, &dst[j]);
      }
    }
    src += src_stride;
    dst += dst_stride;
  }
}

// ============================================================================
// Vertical Convolution (pairwise uint8*int8 SatWidenMulPairwiseAdd)
// ============================================================================

#if AOM_CONVOLVE_HWY_X86_PAIRWISE
HWY_ATTR HWY_INLINE uint32_t Load4BytesU32(const uint8_t *p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

HWY_ATTR HWY_INLINE hn::VFromD<hn::CappedTag<uint8_t, 16>> Pack4Rows4B(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  constexpr hn::CappedTag<uint32_t, 4> u32_4;
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  auto v = hn::Set(u32_4, r0);
  v = hn::InsertLane(v, 1, r1);
  v = hn::InsertLane(v, 2, r2);
  v = hn::InsertLane(v, 3, r3);
  return hn::BitCast(u8_16, v);
}

HWY_ATTR HWY_INLINE hn::VFromD<hn::CappedTag<uint8_t, 32>> Interleave4Rows4B(
    hn::VFromD<hn::CappedTag<uint8_t, 16>> a,
    hn::VFromD<hn::CappedTag<uint8_t, 16>> b) {
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  constexpr hn::CappedTag<uint8_t, 32> u8_32;
  return hn::Combine(u8_32, hn::InterleaveUpper(u8_16, a, b),
                     hn::InterleaveLower(u8_16, a, b));
}

HWY_ATTR HWY_INLINE void Store4Rows4B(
    hn::VFromD<hn::CappedTag<uint8_t, 16>> out16, uint8_t *dst,
    ptrdiff_t dst_stride) {
  constexpr hn::CappedTag<uint32_t, 4> u32_4;
  const auto v32 = hn::BitCast(u32_4, out16);
  const uint32_t o0 = hn::ExtractLane(v32, 0);
  const uint32_t o1 = hn::ExtractLane(v32, 1);
  const uint32_t o2 = hn::ExtractLane(v32, 2);
  const uint32_t o3 = hn::ExtractLane(v32, 3);
  std::memcpy(dst, &o0, 4);
  std::memcpy(dst + dst_stride, &o1, 4);
  std::memcpy(dst + 2 * dst_stride, &o2, 4);
  std::memcpy(dst + 3 * dst_stride, &o3, 4);
}

HWY_ATTR HWY_INLINE hn::VFromD<hn::CappedTag<uint8_t, 16>> Load8BytesIn16(
    const uint8_t *p) {
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  constexpr hn::CappedTag<uint8_t, 8> u8_8;
  return hn::ZeroExtendVector(u8_16, hn::LoadU(u8_8, p));
}

HWY_ATTR HWY_INLINE hn::VFromD<hn::CappedTag<uint8_t, 16>> Load4BytesIn16(
    const uint8_t *p) {
  constexpr hn::CappedTag<uint32_t, 4> u32_4;
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  return hn::BitCast(u8_16, hn::Set(u32_4, Load4BytesU32(p)));
}

template <int kTaps, typename D8>
struct VertFilter {
  static constexpr int kPairs = kTaps / 2;
  static constexpr int kStart = 4 - kPairs;
  using D16 = hn::Repartition<int16_t, D8>;
  using DI8 = hn::Repartition<int8_t, D8>;
  using V8 = hn::VFromD<D8>;
  hn::VFromD<DI8> c[kPairs];
  hn::VFromD<D16> round_vec;

  HWY_ATTR HWY_INLINE VertFilter() = default;

  HWY_ATTR HWY_INLINE explicit VertFilter(const int16_t *filter_y) {
    constexpr D8 u8_tag;
    constexpr D16 i16_tag;
    for (int i = 0; i < kPairs; ++i) {
      c[i] = BroadcastPair(u8_tag, PackHalfTap(filter_y[kStart + 2 * i]),
                           PackHalfTap(filter_y[kStart + 2 * i + 1]));
    }
    round_vec = hn::Set(i16_tag, 1 << (FILTER_BITS - 2));
  }

  HWY_ATTR HWY_INLINE VertFilter<kTaps, hn::Half<D8>> LowerHalf() const {
    using D8Half = hn::Half<D8>;
    using D16Half = hn::Repartition<int16_t, D8Half>;
    using DI8Half = hn::Repartition<int8_t, D8Half>;
    constexpr DI8Half di8_half;
    constexpr D16Half d16_half;
    VertFilter<kTaps, D8Half> out;
    for (int i = 0; i < kPairs; ++i) {
      out.c[i] = hn::LowerHalf(di8_half, c[i]);
    }
    out.round_vec = hn::LowerHalf(d16_half, round_vec);
    return out;
  }

  HWY_ATTR HWY_INLINE hn::VFromD<D16> Apply(const V8 (&p)[kPairs]) const {
    constexpr D16 i16_tag;
    if constexpr (kTaps == 2) {
      const auto s01 = hn::SatWidenMulPairwiseAdd(i16_tag, p[0], c[0]);
      return hn::ShiftRight<FILTER_BITS - 1>(hn::Add(s01, round_vec));
    } else if constexpr (kTaps == 4) {
      const auto s01 = hn::SatWidenMulPairwiseAdd(i16_tag, p[0], c[0]);
      const auto s23 = hn::SatWidenMulPairwiseAdd(i16_tag, p[1], c[1]);
      return hn::ShiftRight<FILTER_BITS - 1>(
          hn::Add(hn::Add(s01, s23), round_vec));
    } else {
      const auto s01 = hn::SatWidenMulPairwiseAdd(i16_tag, p[0], c[0]);
      const auto s67 = hn::SatWidenMulPairwiseAdd(i16_tag, p[3], c[3]);
      const auto s23 = hn::SatWidenMulPairwiseAdd(i16_tag, p[1], c[1]);
      const auto s45 = hn::SatWidenMulPairwiseAdd(i16_tag, p[2], c[2]);
      // See PackHalfTap() comment for int16_t intermediate sum bounds.
      const auto sum = hn::Add(hn::Add(s01, s67), hn::Add(s23, s45));
      return hn::ShiftRight<FILTER_BITS - 1>(hn::Add(sum, round_vec));
    }
  }
};

template <int kTaps>
HWY_ATTR HWY_NOINLINE void ConvolveVertEvenW4(const uint8_t *src,
                                              ptrdiff_t src_stride,
                                              uint8_t *dst,
                                              ptrdiff_t dst_stride,
                                              const int16_t *filter_y, int h) {
  constexpr int kPairs = kTaps / 2;
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  constexpr hn::CappedTag<uint8_t, 32> u8_32;
  using V16 = hn::VFromD<decltype(u8_16)>;
  using V32 = hn::VFromD<decltype(u8_32)>;

  if (h >= 4) {
    const VertFilter<kTaps, decltype(u8_32)> filt32(filter_y);
    if constexpr (kTaps == 2) {
      V16 x0 = Pack4Rows4B(Load4BytesU32(src), Load4BytesU32(src + src_stride),
                           Load4BytesU32(src + 2 * src_stride),
                           Load4BytesU32(src + 3 * src_stride));
      while (h >= 8) {
        const V16 x1 = Pack4Rows4B(Load4BytesU32(src + 4 * src_stride),
                                   Load4BytesU32(src + 5 * src_stride),
                                   Load4BytesU32(src + 6 * src_stride),
                                   Load4BytesU32(src + 7 * src_stride));
        const V32 p[1] = {
          Interleave4Rows4B(x0, hn::CombineShiftRightBytes<4>(u8_16, x1, x0)),
        };
        const auto res = filt32.Apply(p);
        Store4Rows4B(hn::DemoteTo(u8_16, res), dst, dst_stride);
        x0 = x1;
        src += 4 * src_stride;
        dst += 4 * dst_stride;
        h -= 4;
      }
      if (h >= 4) {
        const V16 x1 = Load4BytesIn16(src + 4 * src_stride);
        const V32 p[1] = {
          Interleave4Rows4B(x0, hn::CombineShiftRightBytes<4>(u8_16, x1, x0)),
        };
        const auto res = filt32.Apply(p);
        Store4Rows4B(hn::DemoteTo(u8_16, res), dst, dst_stride);
        src += 4 * src_stride;
        dst += 4 * dst_stride;
        h -= 4;
      }
    } else if constexpr (kTaps == 4) {
      V16 x0 = Pack4Rows4B(Load4BytesU32(src), Load4BytesU32(src + src_stride),
                           Load4BytesU32(src + 2 * src_stride),
                           Load4BytesU32(src + 3 * src_stride));
      while (h >= 8) {
        const V16 x1 = Pack4Rows4B(Load4BytesU32(src + 4 * src_stride),
                                   Load4BytesU32(src + 5 * src_stride),
                                   Load4BytesU32(src + 6 * src_stride),
                                   Load4BytesU32(src + 7 * src_stride));
        const V32 p[2] = {
          Interleave4Rows4B(x0, hn::CombineShiftRightBytes<4>(u8_16, x1, x0)),
          Interleave4Rows4B(hn::CombineShiftRightBytes<8>(u8_16, x1, x0),
                            hn::CombineShiftRightBytes<12>(u8_16, x1, x0)),
        };
        const auto res = filt32.Apply(p);
        Store4Rows4B(hn::DemoteTo(u8_16, res), dst, dst_stride);
        x0 = x1;
        src += 4 * src_stride;
        dst += 4 * dst_stride;
        h -= 4;
      }
      if (h >= 4) {
        const V16 x1 = Pack4Rows4B(Load4BytesU32(src + 4 * src_stride),
                                   Load4BytesU32(src + 5 * src_stride),
                                   Load4BytesU32(src + 6 * src_stride), 0);
        const V32 p[2] = {
          Interleave4Rows4B(x0, hn::CombineShiftRightBytes<4>(u8_16, x1, x0)),
          Interleave4Rows4B(hn::CombineShiftRightBytes<8>(u8_16, x1, x0),
                            hn::CombineShiftRightBytes<12>(u8_16, x1, x0)),
        };
        const auto res = filt32.Apply(p);
        Store4Rows4B(hn::DemoteTo(u8_16, res), dst, dst_stride);
        src += 4 * src_stride;
        dst += 4 * dst_stride;
        h -= 4;
      }
    } else {
      const V16 x0 =
          Pack4Rows4B(Load4BytesU32(src), Load4BytesU32(src + src_stride),
                      Load4BytesU32(src + 2 * src_stride),
                      Load4BytesU32(src + 3 * src_stride));
      V16 x1 = Pack4Rows4B(Load4BytesU32(src + 4 * src_stride),
                           Load4BytesU32(src + 5 * src_stride),
                           Load4BytesU32(src + 6 * src_stride),
                           Load4BytesU32(src + 7 * src_stride));
      V32 p[4];
      p[0] =
          Interleave4Rows4B(x0, hn::CombineShiftRightBytes<4>(u8_16, x1, x0));
      p[1] = Interleave4Rows4B(hn::CombineShiftRightBytes<8>(u8_16, x1, x0),
                               hn::CombineShiftRightBytes<12>(u8_16, x1, x0));
      while (h >= 4) {
        const uint32_t r8 = Load4BytesU32(src + 8 * src_stride);
        const uint32_t r9 = Load4BytesU32(src + 9 * src_stride);
        const uint32_t r10 = Load4BytesU32(src + 10 * src_stride);
        const uint32_t r11 =
            (h >= 8) ? Load4BytesU32(src + 11 * src_stride) : 0;
        const V16 x2 = Pack4Rows4B(r8, r9, r10, r11);
        p[2] =
            Interleave4Rows4B(x1, hn::CombineShiftRightBytes<4>(u8_16, x2, x1));
        p[3] = Interleave4Rows4B(hn::CombineShiftRightBytes<8>(u8_16, x2, x1),
                                 hn::CombineShiftRightBytes<12>(u8_16, x2, x1));
        const auto res = filt32.Apply(p);
        Store4Rows4B(hn::DemoteTo(u8_16, res), dst, dst_stride);
        p[0] = p[2];
        p[1] = p[3];
        x1 = x2;
        src += 4 * src_stride;
        dst += 4 * dst_stride;
        h -= 4;
      }
    }
  }
  if (h > 0) {
    const VertFilter<kTaps, decltype(u8_16)> filt16(filter_y);
    V16 r[kTaps - 1];
    for (int i = 0; i < kTaps - 1; ++i) {
      r[i] = Load4BytesIn16(src + i * src_stride);
    }
    while (h > 0) {
      const V16 r_last = Load4BytesIn16(src + (kTaps - 1) * src_stride);
      V16 p[kPairs];
      for (int i = 0; i < kPairs - 1; ++i) {
        p[i] = hn::InterleaveLower(u8_16, r[2 * i], r[2 * i + 1]);
      }
      p[kPairs - 1] = hn::InterleaveLower(u8_16, r[kTaps - 2], r_last);
      const auto res = filt16.Apply(p);
      StoreSmallRow<4>(hn::ReorderDemote2To(u8_16, res, res), dst);
      ShiftLeft1(r);
      r[kTaps - 2] = r_last;
      src += src_stride;
      dst += dst_stride;
      --h;
    }
  }
}

#if HWY_TARGET <= HWY_AVX3
template <int kW>
HWY_ATTR HWY_INLINE
    hn::VFromD<hn::CappedTag<uint8_t, 16>> LoadZmmStripRow(const uint8_t *p) {
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  if constexpr (kW == 8) {
    return Load8BytesIn16(p);
  } else {
    return hn::LoadU(u8_16, p);
  }
}

template <int kW>
HWY_ATTR HWY_INLINE void StoreZmmStripRow(
    hn::VFromD<hn::CappedTag<uint8_t, 16>> row, uint8_t *dst) {
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  if constexpr (kW == 8) {
    StoreSmallRow<8>(row, dst);
  } else {
    hn::StoreU(row, u8_16, dst);
  }
}

template <int kTaps, int kW>
HWY_ATTR HWY_NOINLINE void ConvolveVertEvenZmm4Rows(
    const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,
    ptrdiff_t dst_stride, const int16_t *filter_y, int h) {
  constexpr int kPairs = kTaps / 2;
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  constexpr hn::CappedTag<uint8_t, 32> u8_32;
  constexpr hn::CappedTag<uint8_t, 64> u8_64;
  using V16 = hn::VFromD<decltype(u8_16)>;
  using V64 = hn::VFromD<decltype(u8_64)>;

  const VertFilter<kTaps, decltype(u8_64)> filt64(filter_y);
  V16 r_init[kTaps - 1];
  for (int i = 0; i < kTaps - 1; ++i) {
    r_init[i] = LoadZmmStripRow<kW>(src + i * src_stride);
  }
  V64 p_lo[kPairs];
  V64 p_hi[kPairs];
  if constexpr (kTaps == 8) {
    for (int i = 0; i < 2; ++i) {
      const V64 a = hn::Combine(
          u8_64, hn::Combine(u8_32, r_init[2 * i + 3], r_init[2 * i + 2]),
          hn::Combine(u8_32, r_init[2 * i + 1], r_init[2 * i]));
      const V64 b = hn::Combine(
          u8_64, hn::Combine(u8_32, r_init[2 * i + 4], r_init[2 * i + 3]),
          hn::Combine(u8_32, r_init[2 * i + 2], r_init[2 * i + 1]));
      p_lo[i] = hn::InterleaveLower(u8_64, a, b);
      if constexpr (kW == 16) {
        p_hi[i] = hn::InterleaveUpper(u8_64, a, b);
      }
    }
  }
  while (h >= 4) {
    const V16 rn0 = LoadZmmStripRow<kW>(src + (kTaps - 1) * src_stride);
    const V16 rn1 = LoadZmmStripRow<kW>(src + kTaps * src_stride);
    const V16 rn2 = LoadZmmStripRow<kW>(src + (kTaps + 1) * src_stride);
    const V16 rn3 = LoadZmmStripRow<kW>(src + (kTaps + 2) * src_stride);
    if constexpr (kTaps >= 4) {
      const V64 a_prev =
          hn::Combine(u8_64, hn::Combine(u8_32, rn0, r_init[kTaps - 2]),
                      hn::Combine(u8_32, r_init[kTaps - 3], r_init[kTaps - 4]));
      const V64 b_prev =
          hn::Combine(u8_64, hn::Combine(u8_32, rn1, rn0),
                      hn::Combine(u8_32, r_init[kTaps - 2], r_init[kTaps - 3]));
      p_lo[kPairs - 2] = hn::InterleaveLower(u8_64, a_prev, b_prev);
      if constexpr (kW == 16) {
        p_hi[kPairs - 2] = hn::InterleaveUpper(u8_64, a_prev, b_prev);
      }
    }
    const V64 a = hn::Combine(u8_64, hn::Combine(u8_32, rn2, rn1),
                              hn::Combine(u8_32, rn0, r_init[kTaps - 2]));
    const V64 b = hn::Combine(u8_64, hn::Combine(u8_32, rn3, rn2),
                              hn::Combine(u8_32, rn1, rn0));
    p_lo[kPairs - 1] = hn::InterleaveLower(u8_64, a, b);
    const auto res_lo = filt64.Apply(p_lo);
    V64 packed;
    if constexpr (kW == 16) {
      p_hi[kPairs - 1] = hn::InterleaveUpper(u8_64, a, b);
      const auto res_hi = filt64.Apply(p_hi);
      packed = hn::ReorderDemote2To(u8_64, res_lo, res_hi);
    } else {
      packed = hn::ReorderDemote2To(u8_64, res_lo, res_lo);
    }
    const auto lo32 = hn::LowerHalf(u8_32, packed);
    const auto hi32 = hn::UpperHalf(u8_32, packed);
    StoreZmmStripRow<kW>(hn::LowerHalf(u8_16, lo32), dst);
    StoreZmmStripRow<kW>(hn::UpperHalf(u8_16, lo32), dst + dst_stride);
    StoreZmmStripRow<kW>(hn::LowerHalf(u8_16, hi32), dst + 2 * dst_stride);
    StoreZmmStripRow<kW>(hn::UpperHalf(u8_16, hi32), dst + 3 * dst_stride);
    if constexpr (kTaps == 8) {
      p_lo[0] = p_lo[2];
      p_lo[1] = p_lo[3];
      if constexpr (kW == 16) {
        p_hi[0] = p_hi[2];
        p_hi[1] = p_hi[3];
      }
    }
    if constexpr (kTaps >= 4) {
      r_init[kTaps - 4] = rn1;
      r_init[kTaps - 3] = rn2;
      r_init[kTaps - 2] = rn3;
    } else {
      r_init[0] = rn3;
    }
    src += 4 * src_stride;
    dst += 4 * dst_stride;
    h -= 4;
  }
}
#endif  // HWY_TARGET <= HWY_AVX3

template <int kTaps>
HWY_ATTR HWY_NOINLINE void ConvolveVertEvenW8(const uint8_t *src,
                                              ptrdiff_t src_stride,
                                              uint8_t *dst,
                                              ptrdiff_t dst_stride,
                                              const int16_t *filter_y, int h) {
  constexpr int kPairs = kTaps / 2;
  constexpr hn::CappedTag<uint8_t, 16> u8_16;
  constexpr hn::CappedTag<uint8_t, 32> u8_32;
  using V16 = hn::VFromD<decltype(u8_16)>;
  using V32 = hn::VFromD<decltype(u8_32)>;

  if (h >= 2) {
    const VertFilter<kTaps, decltype(u8_32)> filt32(filter_y);
    V16 r_init[kTaps - 1];
    for (int i = 0; i < kTaps - 1; ++i) {
      r_init[i] = Load8BytesIn16(src + i * src_stride);
    }
    V32 p[kPairs];
    for (int i = 0; i < kPairs - 1; ++i) {
      p[i] = hn::InterleaveLower(
          u8_32, hn::Combine(u8_32, r_init[2 * i + 1], r_init[2 * i]),
          hn::Combine(u8_32, r_init[2 * i + 2], r_init[2 * i + 1]));
    }
    V16 r_last = r_init[kTaps - 2];
    while (h >= 2) {
      const V16 rn0 = Load8BytesIn16(src + (kTaps - 1) * src_stride);
      const V16 rn1 = Load8BytesIn16(src + kTaps * src_stride);
      p[kPairs - 1] = hn::InterleaveLower(
          u8_32, hn::Combine(u8_32, rn0, r_last), hn::Combine(u8_32, rn1, rn0));
      const auto res = filt32.Apply(p);
      const auto packed = hn::ReorderDemote2To(u8_32, res, res);
      StoreSmallRow<8>(hn::LowerHalf(u8_16, packed), dst);
      StoreSmallRow<8>(hn::UpperHalf(u8_16, packed), dst + dst_stride);
      ShiftLeft1(p);
      r_last = rn1;
      src += 2 * src_stride;
      dst += 2 * dst_stride;
      h -= 2;
    }
  }
  if (h & 1) {
    const VertFilter<kTaps, decltype(u8_16)> filt16(filter_y);
    V16 p[kPairs];
    for (int i = 0; i < kPairs; ++i) {
      const V16 r0 = Load8BytesIn16(src + 2 * i * src_stride);
      const V16 r1 = Load8BytesIn16(src + (2 * i + 1) * src_stride);
      p[i] = hn::InterleaveLower(u8_16, r0, r1);
    }
    const auto res = filt16.Apply(p);
    StoreSmallRow<8>(hn::ReorderDemote2To(u8_16, res, res), dst);
  }
}

#if HWY_TARGET <= HWY_AVX3
template <int kTaps>
HWY_ATTR HWY_NOINLINE void ConvolveVertEvenStrip64(
    const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,
    ptrdiff_t dst_stride, const int16_t *filter_y, int w, int h) {
  constexpr int kPairs = kTaps / 2;
  constexpr hn::CappedTag<uint8_t, 64> u8_64;
  using V64 = hn::VFromD<decltype(u8_64)>;

  const VertFilter<kTaps, decltype(u8_64)> filt64(filter_y);
  for (int x = 0; x < w; x += 64) {
    const uint8_t *s = src + x;
    uint8_t *d = dst + x;
    int rem = h;
    if constexpr (kTaps == 2) {
      V64 r0 = hn::LoadU(u8_64, s);
      for (int y = 0; y < rem; ++y) {
        const V64 r1 = hn::LoadU(u8_64, s + (y + 1) * src_stride);
        const V64 p_lo[1] = { hn::InterleaveLower(u8_64, r0, r1) };
        const V64 p_hi[1] = { hn::InterleaveUpper(u8_64, r0, r1) };
        hn::StoreU(
            hn::ReorderDemote2To(u8_64, filt64.Apply(p_lo), filt64.Apply(p_hi)),
            u8_64, d + y * dst_stride);
        r0 = r1;
      }
    } else {
      V64 r_init[kTaps - 1];
      for (int i = 0; i < kTaps - 1; ++i) {
        r_init[i] = hn::LoadU(u8_64, s + i * src_stride);
      }
      V64 e_lo[kPairs], e_hi[kPairs];
      V64 o_lo[kPairs], o_hi[kPairs];
      for (int i = 0; i < kPairs - 1; ++i) {
        e_lo[i] = hn::InterleaveLower(u8_64, r_init[2 * i], r_init[2 * i + 1]);
        e_hi[i] = hn::InterleaveUpper(u8_64, r_init[2 * i], r_init[2 * i + 1]);
        o_lo[i] =
            hn::InterleaveLower(u8_64, r_init[2 * i + 1], r_init[2 * i + 2]);
        o_hi[i] =
            hn::InterleaveUpper(u8_64, r_init[2 * i + 1], r_init[2 * i + 2]);
      }
      V64 r_last = r_init[kTaps - 2];
      while (rem >= 2) {
        const V64 rn0 = hn::LoadU(u8_64, s + (kTaps - 1) * src_stride);
        e_lo[kPairs - 1] = hn::InterleaveLower(u8_64, r_last, rn0);
        e_hi[kPairs - 1] = hn::InterleaveUpper(u8_64, r_last, rn0);
        hn::StoreU(
            hn::ReorderDemote2To(u8_64, filt64.Apply(e_lo), filt64.Apply(e_hi)),
            u8_64, d);

        const V64 rn1 = hn::LoadU(u8_64, s + kTaps * src_stride);
        o_lo[kPairs - 1] = hn::InterleaveLower(u8_64, rn0, rn1);
        o_hi[kPairs - 1] = hn::InterleaveUpper(u8_64, rn0, rn1);
        hn::StoreU(
            hn::ReorderDemote2To(u8_64, filt64.Apply(o_lo), filt64.Apply(o_hi)),
            u8_64, d + dst_stride);

        ShiftLeft1(e_lo);
        ShiftLeft1(e_hi);
        ShiftLeft1(o_lo);
        ShiftLeft1(o_hi);
        r_last = rn1;
        s += 2 * src_stride;
        d += 2 * dst_stride;
        rem -= 2;
      }
      if (rem & 1) {
        const V64 rn0 = hn::LoadU(u8_64, s + (kTaps - 1) * src_stride);
        e_lo[kPairs - 1] = hn::InterleaveLower(u8_64, r_last, rn0);
        e_hi[kPairs - 1] = hn::InterleaveUpper(u8_64, r_last, rn0);
        hn::StoreU(
            hn::ReorderDemote2To(u8_64, filt64.Apply(e_lo), filt64.Apply(e_hi)),
            u8_64, d);
      }
    }
  }
}
#else
// AVX2-only path: computes one 32-byte row per iteration holding kTaps - 1
// rows in registers; recomputing interleaves avoids 16-YMM spills.
template <int kTaps>
HWY_ATTR HWY_NOINLINE void ConvolveVertEvenStrip32(
    const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,
    ptrdiff_t dst_stride, const int16_t *filter_y, int w, int h) {
  static_assert(kTaps == 2 || kTaps == 4 || kTaps == 8, "");
  assert(w > 0 && (w & 31) == 0);
  assert(h > 0);
  constexpr int kPairs = kTaps / 2;
  constexpr hn::CappedTag<uint8_t, 32> u8_32;
  constexpr hn::Repartition<int16_t, decltype(u8_32)> i16_32;
  using V32 = hn::VFromD<decltype(u8_32)>;

  const VertFilter<kTaps, decltype(u8_32)> filt32(filter_y);
  for (int x = 0; x < w; x += 32) {
    const uint8_t *s = src + x;
    uint8_t *d = dst + x;
    V32 r[kTaps - 1];
    for (int i = 0; i < kTaps - 1; ++i) {
      r[i] = hn::LoadU(u8_32, s + i * src_stride);
    }
    for (int y = 0; y < h; ++y) {
      const V32 r_last = hn::LoadU(u8_32, s + (y + kTaps - 1) * src_stride);
      auto accum_side = [&](auto interleave_fn) HWY_ATTR {
        if constexpr (kTaps == 2) {
          const auto p0 = interleave_fn(u8_32, r[0], r_last);
          return hn::ShiftRight<FILTER_BITS - 1>(
              hn::Add(hn::SatWidenMulPairwiseAdd(i16_32, p0, filt32.c[0]),
                      filt32.round_vec));
        } else {
          auto sum = hn::Add(
              hn::SatWidenMulPairwiseAdd(
                  i16_32, interleave_fn(u8_32, r[0], r[1]), filt32.c[0]),
              filt32.round_vec);
          for (int i = 1; i < kPairs - 1; ++i) {
            sum = hn::Add(
                sum, hn::SatWidenMulPairwiseAdd(
                         i16_32, interleave_fn(u8_32, r[2 * i], r[2 * i + 1]),
                         filt32.c[i]));
          }
          sum = hn::Add(sum,
                        hn::SatWidenMulPairwiseAdd(
                            i16_32, interleave_fn(u8_32, r[kTaps - 2], r_last),
                            filt32.c[kPairs - 1]));
          return hn::ShiftRight<FILTER_BITS - 1>(sum);
        }
      };
      const auto res_lo = accum_side([](auto d8, V32 a, V32 b) HWY_ATTR {
        return hn::InterleaveLower(d8, a, b);
      });
      const auto res_hi = accum_side([](auto d8, V32 a, V32 b) HWY_ATTR {
        return hn::InterleaveUpper(d8, a, b);
      });
      hn::StoreU(hn::ReorderDemote2To(u8_32, res_lo, res_hi), u8_32,
                 d + y * dst_stride);
      ShiftLeft1(r);
      r[kTaps - 2] = r_last;
    }
  }
}
#endif  // HWY_TARGET <= HWY_AVX3

template <int kTaps, int kStripW>
HWY_ATTR HWY_NOINLINE void ConvolveVertEvenStrip2Rows(
    const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,
    ptrdiff_t dst_stride, const int16_t *filter_y, int w, int h) {
  constexpr int kPairs = kTaps / 2;
  constexpr hn::CappedTag<uint8_t, kStripW> d1;
  constexpr hn::CappedTag<uint8_t, 2 * kStripW> d2;
  using V1 = hn::VFromD<decltype(d1)>;
  using V2 = hn::VFromD<decltype(d2)>;

  const VertFilter<kTaps, decltype(d2)> filt2(filter_y);
  for (int x = 0; x < w; x += kStripW) {
    const uint8_t *s = src + x;
    uint8_t *d = dst + x;
    int rem = h;
    V1 r_init[kTaps - 1];
    for (int i = 0; i < kTaps - 1; ++i) {
      r_init[i] = hn::LoadU(d1, s + i * src_stride);
    }
    V2 p_lo[kPairs];
    V2 p_hi[kPairs];
    for (int i = 0; i < kPairs - 1; ++i) {
      const V2 a = hn::Combine(d2, r_init[2 * i + 1], r_init[2 * i]);
      const V2 b = hn::Combine(d2, r_init[2 * i + 2], r_init[2 * i + 1]);
      p_lo[i] = hn::InterleaveLower(d2, a, b);
      p_hi[i] = hn::InterleaveUpper(d2, a, b);
    }
    V1 r_last = r_init[kTaps - 2];
    while (rem >= 2) {
      const V1 rn0 = hn::LoadU(d1, s + (kTaps - 1) * src_stride);
      const V1 rn1 = hn::LoadU(d1, s + kTaps * src_stride);
      const V2 a = hn::Combine(d2, rn0, r_last);
      const V2 b = hn::Combine(d2, rn1, rn0);
      p_lo[kPairs - 1] = hn::InterleaveLower(d2, a, b);
      p_hi[kPairs - 1] = hn::InterleaveUpper(d2, a, b);
      const auto packed =
          hn::ReorderDemote2To(d2, filt2.Apply(p_lo), filt2.Apply(p_hi));
      hn::StoreU(hn::LowerHalf(d1, packed), d1, d);
      hn::StoreU(hn::UpperHalf(d1, packed), d1, d + dst_stride);
      ShiftLeft1(p_lo);
      ShiftLeft1(p_hi);
      r_last = rn1;
      s += 2 * src_stride;
      d += 2 * dst_stride;
      rem -= 2;
    }
    if (rem & 1) {
      const auto filt1 = filt2.LowerHalf();
      const V1 rn0 = hn::LoadU(d1, s + (kTaps - 1) * src_stride);
      V1 p1_lo[kPairs], p1_hi[kPairs];
      for (int i = 0; i < kPairs - 1; ++i) {
        p1_lo[i] = hn::LowerHalf(d1, p_lo[i]);
        p1_hi[i] = hn::LowerHalf(d1, p_hi[i]);
      }
      p1_lo[kPairs - 1] = hn::InterleaveLower(d1, r_last, rn0);
      p1_hi[kPairs - 1] = hn::InterleaveUpper(d1, r_last, rn0);
      hn::StoreU(
          hn::ReorderDemote2To(d1, filt1.Apply(p1_lo), filt1.Apply(p1_hi)), d1,
          d);
    }
  }
}
#endif  // AOM_CONVOLVE_HWY_X86_PAIRWISE

template <int kTaps>
HWY_ATTR HWY_NOINLINE void ConvolveVertFallback(
    const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,
    ptrdiff_t dst_stride, const int16_t *filter_y, int w, int h) {
  constexpr int kStart = 4 - kTaps / 2;
  using MulElem = typename std::conditional<kTaps == 2, int16_t, int32_t>::type;
  hn::ScalableTag<MulElem> mul_tag;
  hn::Rebind<int16_t, decltype(mul_tag)> i16_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> p_tag;
  using V = hn::VFromD<decltype(mul_tag)>;

  V f[kTaps];
  for (int i = 0; i < kTaps; ++i) {
    f[i] = hn::Set(mul_tag, filter_y[kStart + i]);
  }
  const V round_offset = hn::Set(mul_tag, 1 << (FILTER_BITS - 1));
  const int vw = static_cast<int>(hn::Lanes(mul_tag));

  for (int x = 0; x < w; x += vw) {
    V s[kTaps - 1];
    for (int i = 0; i < kTaps - 1; ++i) {
      s[i] = hn::PromoteTo(mul_tag, hn::LoadU(p_tag, src + x + i * src_stride));
    }
    for (int y = 0; y < h; ++y) {
      const V s_last = hn::PromoteTo(
          mul_tag, hn::LoadU(p_tag, src + x + (y + kTaps - 1) * src_stride));
      V sum = round_offset;
      for (int i = 0; i < kTaps - 1; ++i) {
        sum = sum + s[i] * f[i];
      }
      sum = sum + s_last * f[kTaps - 1];
      const auto res = hn::ShiftRight<FILTER_BITS>(sum);
      hn::VFromD<decltype(p_tag)> res_demoted;
      if constexpr (kTaps == 2) {
        res_demoted = hn::DemoteTo(p_tag, res);
      } else {
        res_demoted = hn::DemoteTo(p_tag, hn::DemoteTo(i16_tag, res));
      }
      if (x + vw > w) {
        hn::StoreN(res_demoted, p_tag, dst + x + y * dst_stride, w - x);
      } else {
        hn::StoreU(res_demoted, p_tag, dst + x + y * dst_stride);
      }
      ShiftLeft1(s);
      s[kTaps - 2] = s_last;
    }
  }
}

template <int kTaps>
HWY_ATTR HWY_INLINE void ConvolveVert(const uint8_t *src, ptrdiff_t src_stride,
                                      uint8_t *dst, ptrdiff_t dst_stride,
                                      const int16_t *filter_y, int w, int h) {
#if AOM_CONVOLVE_HWY_X86_PAIRWISE
  if (AreTapsEven<kTaps>(filter_y)) {
    if (w == 4) {
      ConvolveVertEvenW4<kTaps>(src, src_stride, dst, dst_stride, filter_y, h);
      return;
    }
    if (w == 8) {
#if HWY_TARGET <= HWY_AVX3
      if (h >= 4) {
        ConvolveVertEvenZmm4Rows<kTaps, 8>(src, src_stride, dst, dst_stride,
                                           filter_y, h);
        const int done = h & ~3;
        src += done * src_stride;
        dst += done * dst_stride;
        h &= 3;
        if (h == 0) return;
      }
#endif
      ConvolveVertEvenW8<kTaps>(src, src_stride, dst, dst_stride, filter_y, h);
      return;
    }
    if (w >= 16 && (w & 15) == 0) {
#if HWY_TARGET <= HWY_AVX3
      if ((w & 63) == 0) {
        ConvolveVertEvenStrip64<kTaps>(src, src_stride, dst, dst_stride,
                                       filter_y, w, h);
        return;
      }
      if ((w & 31) == 0) {
        ConvolveVertEvenStrip2Rows<kTaps, 32>(src, src_stride, dst, dst_stride,
                                              filter_y, w, h);
        return;
      }
      if (w == 16 && h >= 4) {
        ConvolveVertEvenZmm4Rows<kTaps, 16>(src, src_stride, dst, dst_stride,
                                            filter_y, h);
        const int done = h & ~3;
        src += done * src_stride;
        dst += done * dst_stride;
        h &= 3;
        if (h == 0) return;
      }
#else
      if ((w & 31) == 0) {
        ConvolveVertEvenStrip32<kTaps>(src, src_stride, dst, dst_stride,
                                       filter_y, w, h);
        return;
      }
#endif
      ConvolveVertEvenStrip2Rows<kTaps, 16>(src, src_stride, dst, dst_stride,
                                            filter_y, w, h);
      return;
    }
  }
#endif
  ConvolveVertFallback<kTaps>(src, src_stride, dst, dst_stride, filter_y, w, h);
}

HWY_MAYBE_UNUSED void Convolve8Vert(const uint8_t *src, ptrdiff_t src_stride,
                                    uint8_t *dst, ptrdiff_t dst_stride,
                                    const int16_t *filter_x, int x_step_q4,
                                    const int16_t *filter_y, int y_step_q4,
                                    int w, int h) {
  assert(w > 0 && h > 0);
  assert((intptr_t)dst % 4 == 0);
  assert(dst_stride % 4 == 0);

  (void)x_step_q4;
  (void)filter_x;
  (void)y_step_q4;

  src -= src_stride * ((SUBPEL_TAPS / 2) - 1);
  int filter_taps = get_filter_taps_convolve8(filter_y);
  if (filter_taps == 2) {
    ConvolveVert<2>(src + src_stride * 3, src_stride, dst, dst_stride, filter_y,
                    w, h);
  } else if (filter_taps == 4) {
    ConvolveVert<4>(src + src_stride * 2, src_stride, dst, dst_stride, filter_y,
                    w, h);
  } else {
    // filter_taps = 8
    ConvolveVert<8>(src, src_stride, dst, dst_stride, filter_y, w, h);
  }
}

HWY_MAYBE_UNUSED void Convolve8Horiz(const uint8_t *src, ptrdiff_t src_stride,
                                     uint8_t *dst, ptrdiff_t dst_stride,
                                     const int16_t *filter_x, int x_step_q4,
                                     const int16_t *filter_y, int y_step_q4,
                                     int w, int h) {
  assert(w > 0 && h > 0);
  assert((intptr_t)dst % 4 == 0);
  assert(dst_stride % 4 == 0);

  (void)x_step_q4;
  (void)filter_y;
  (void)y_step_q4;

  src -= ((SUBPEL_TAPS / 2) - 1);
  int filter_taps = get_filter_taps_convolve8(filter_x);
  if (filter_taps == 2) {
    ConvolveHoriz2Tap(src + 3, src_stride, dst, dst_stride, filter_x, w, h);
  } else if (filter_taps == 4) {
    ConvolveHoriz4Tap(src + 2, src_stride, dst, dst_stride, filter_x, w, h);
  } else {
    // filter_taps = 8
    ConvolveHoriz8Tap(src, src_stride, dst, dst_stride, filter_x, w, h);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace

#undef AOM_CONVOLVE_HWY_X86_PAIRWISE

HWY_AFTER_NAMESPACE();

#define CONVOLVE8HORIZ(suffix)                                                \
  extern "C" HWY_ATTR void aom_convolve8_horiz_##suffix(                      \
      const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,                 \
      ptrdiff_t dst_stride, const int16_t *filter_x, int x_step_q4,           \
      const int16_t *filter_y, int y_step_q4, int w, int h) {                 \
    HWY_NAMESPACE::Convolve8Horiz(src, src_stride, dst, dst_stride, filter_x, \
                                  x_step_q4, filter_y, y_step_q4, w, h);      \
  }

#endif  // AOM_AOM_DSP_CONVOLVE_HWY_H_
