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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_mem/aom_mem.h"
#include "aom_ports/aom_timer.h"
#include "aom_ports/mem.h"
#include "aom_scale/yv12config.h"
#include "av1/common/blockd.h"
#include "av1/common/common_data.h"
#include "av1/common/enums.h"
#include "av1/encoder/block.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"

namespace {

void InitTestRdStats(RD_STATS *rdc) {
  std::memset(rdc, 0, sizeof(*rdc));
  rdc->rate = INT_MAX;
  rdc->dist = INT64_MAX;
  rdc->sse = INT64_MAX;
  rdc->rdcost = INT64_MAX;
}

using libaom_test::ACMRandom;
using YrdFunc = void (*)(MACROBLOCK *, RD_STATS *, int *, BLOCK_SIZE);
using YrdIdtxFunc = void (*)(MACROBLOCK *, const uint8_t *const, int,
                             RD_STATS *, int *, BLOCK_SIZE, TX_SIZE);

struct TestQuantTables {
  DECLARE_ALIGNED(16, int16_t, quant_fp[8]);
  DECLARE_ALIGNED(16, int16_t, dequant[8]);
  DECLARE_ALIGNED(16, int16_t, round_fp[8]);
};

void FillQuantTables(int q_dc, int q_ac, int dq_dc, int dq_ac, int r_dc,
                     int r_ac, TestQuantTables *qt) {
  qt->quant_fp[0] = static_cast<int16_t>(q_dc);
  qt->dequant[0] = static_cast<int16_t>(dq_dc);
  qt->round_fp[0] = static_cast<int16_t>(r_dc);
  for (int i = 1; i < 8; ++i) {
    qt->quant_fp[i] = static_cast<int16_t>(q_ac);
    qt->dequant[i] = static_cast<int16_t>(dq_ac);
    qt->round_fp[i] = static_cast<int16_t>(r_ac);
  }
}

void FillDomainQuantTables(int trial, ACMRandom *rnd, TestQuantTables *qt) {
  if (trial == 0) {
    // qindex 0 domain extreme (maximum quant_fp, minimum dequant).
    FillQuantTables(16384, 16384, 4, 4, 2, 2, qt);
  } else if (trial == 1) {
    // qindex 255 domain extreme (minimum quant_fp, maximum dequant).
    FillQuantTables(49, 35, 1336, 1828, 668, 914, qt);
  } else {
    const int dq_dc = 4 + rnd->PseudoUniform(1333);
    const int dq_ac = 4 + rnd->PseudoUniform(1825);
    const int q_dc = (1 << 16) / dq_dc;
    const int q_ac = (1 << 16) / dq_ac;
    const int r_dc = std::max(1, rnd->PseudoUniform(dq_dc / 2 + 1));
    const int r_ac = std::max(1, rnd->PseudoUniform(dq_ac / 2 + 1));
    FillQuantTables(q_dc, q_ac, dq_dc, dq_ac, r_dc, r_ac, qt);
  }
}

void SetupMacroblock(MACROBLOCK *x, YV12_BUFFER_CONFIG *cur_buf,
                     const uint8_t *src, int src_stride, const uint8_t *dst,
                     int dst_stride, int16_t *src_diff, tran_low_t *coeff,
                     const TestQuantTables &qt, int mb_to_right,
                     int mb_to_bottom) {
  std::memset(cur_buf, 0, sizeof(*cur_buf));
  std::memset(x, 0, sizeof(*x));
  std::memset(x->txfm_search_info.blk_skip, 0xAA,
              sizeof(x->txfm_search_info.blk_skip));
  x->e_mbd.cur_buf = cur_buf;
  x->plane[AOM_PLANE_Y].src_diff = src_diff;
  x->plane[AOM_PLANE_Y].coeff = coeff;
  x->plane[AOM_PLANE_Y].src.buf = const_cast<uint8_t *>(src);
  x->plane[AOM_PLANE_Y].src.stride = src_stride;
  x->plane[AOM_PLANE_Y].quant_fp_QTX = qt.quant_fp;
  x->plane[AOM_PLANE_Y].dequant_QTX = qt.dequant;
  x->plane[AOM_PLANE_Y].round_fp_QTX = qt.round_fp;
  x->e_mbd.plane[AOM_PLANE_Y].dst.buf = const_cast<uint8_t *>(dst);
  x->e_mbd.plane[AOM_PLANE_Y].dst.stride = dst_stride;
  x->e_mbd.mb_to_right_edge = mb_to_right;
  x->e_mbd.mb_to_bottom_edge = mb_to_bottom;
  x->e_mbd.bd = 8;
}

class NonrdYrdTest : public ::testing::TestWithParam<
                         std::tuple<YrdFunc, YrdFunc, YrdIdtxFunc>> {
 protected:
  void RunYrdTest(TX_SIZE tx_size, YrdFunc ref_fn, YrdFunc opt_fn) {
    constexpr BLOCK_SIZE kBlocks8[] = {
      BLOCK_8X8,    BLOCK_8X16,   BLOCK_16X8,  BLOCK_8X32,  BLOCK_32X8,
      BLOCK_16X16,  BLOCK_16X32,  BLOCK_32X16, BLOCK_16X64, BLOCK_64X16,
      BLOCK_32X32,  BLOCK_32X64,  BLOCK_64X32, BLOCK_64X64, BLOCK_64X128,
      BLOCK_128X64, BLOCK_128X128
    };
    constexpr BLOCK_SIZE kBlocks16[] = {
      BLOCK_16X16, BLOCK_16X32,  BLOCK_32X16,  BLOCK_16X64,
      BLOCK_64X16, BLOCK_32X32,  BLOCK_32X64,  BLOCK_64X32,
      BLOCK_64X64, BLOCK_64X128, BLOCK_128X64, BLOCK_128X128
    };
    const BLOCK_SIZE *blocks = (tx_size == TX_8X8) ? kBlocks8 : kBlocks16;
    const size_t num_blocks = (tx_size == TX_8X8)
                                  ? (sizeof(kBlocks8) / sizeof(kBlocks8[0]))
                                  : (sizeof(kBlocks16) / sizeof(kBlocks16[0]));
    const int tx_dim = 4 << tx_size;

    ACMRandom rnd(ACMRandom::DeterministicSeed());
    std::unique_ptr<MACROBLOCK> x_ref(new MACROBLOCK);
    std::unique_ptr<MACROBLOCK> x_opt(new MACROBLOCK);
    YV12_BUFFER_CONFIG cur_buf_ref, cur_buf_opt;
    std::vector<uint8_t> src(128 * 160 + 16);
    std::vector<uint8_t> dst(128 * 160 + 16);
    std::unique_ptr<int16_t, decltype(&aom_free)> src_diff_ref(
        static_cast<int16_t *>(aom_memalign(64, 128 * 128 * sizeof(int16_t))),
        &aom_free);
    std::unique_ptr<int16_t, decltype(&aom_free)> src_diff_opt(
        static_cast<int16_t *>(aom_memalign(64, 128 * 128 * sizeof(int16_t))),
        &aom_free);
    std::unique_ptr<tran_low_t, decltype(&aom_free)> coeff_ref(
        static_cast<tran_low_t *>(
            aom_memalign(64, 128 * 128 * sizeof(tran_low_t))),
        &aom_free);
    std::unique_ptr<tran_low_t, decltype(&aom_free)> coeff_opt(
        static_cast<tran_low_t *>(
            aom_memalign(64, 128 * 128 * sizeof(tran_low_t))),
        &aom_free);
    ASSERT_NE(src_diff_ref, nullptr);
    ASSERT_NE(src_diff_opt, nullptr);
    ASSERT_NE(coeff_ref, nullptr);
    ASSERT_NE(coeff_opt, nullptr);
    TestQuantTables qt;

    for (size_t bi = 0; bi < num_blocks; ++bi) {
      const BLOCK_SIZE bsize = blocks[bi];
      const int num_4x4_w = mi_size_wide[bsize];
      const int bw = 4 * num_4x4_w;
      const int bh = 4 * mi_size_high[bsize];
      const int src_stride = bw + (bi & 1 ? 19 : 0);
      const int dst_stride = bw + (bi & 1 ? 7 : 13);

      for (int trial = 0; trial < 11; ++trial) {
        SCOPED_TRACE(testing::Message()
                     << "tx_size " << static_cast<int>(tx_size) << " bsize "
                     << bsize << " trial " << trial);
        const int offset = trial & 3;
        if (trial == 0) {
          std::fill(src.begin(), src.end(), 0);
          std::fill(dst.begin(), dst.end(), 255);
        } else if (trial == 1) {
          std::fill(src.begin(), src.end(), 255);
          std::fill(dst.begin(), dst.end(), 0);
        } else if (trial == 2 || trial == 9) {
          std::fill(src.begin(), src.end(), 128);
          std::fill(dst.begin(), dst.end(), 128);
        } else if (trial == 3) {
          // Alternating 0/255 pattern to exercise extreme AC magnitudes.
          for (size_t i = 0; i < src.size(); ++i) {
            src[i] = (i & 1) ? 255 : 0;
            dst[i] = (i & 1) ? 0 : 255;
          }
        } else {
          for (size_t i = 0; i < src.size(); ++i) {
            src[i] = rnd.Rand8();
            dst[i] = rnd.Rand8();
          }
        }
        FillDomainQuantTables(trial, &rnd, &qt);

        int right_edge = 0;
        if (tx_size == TX_8X8) {
          if (bw < 16 && (trial & 1)) right_edge = (trial == 5) ? -64 : -32;
        } else if (trial == 4) {
          right_edge = (bw >= 2 * tx_dim) ? -8 * tx_dim : -32;
        } else if (trial == 5) {
          right_edge = (bw >= 2 * tx_dim) ? -(bw - tx_dim) * 8 : -1024;
        } else if (trial == 8) {
          right_edge = -1024;
        }

        int bottom_edge = 0;
        if (trial == 6) {
          bottom_edge = (bh >= 2 * tx_dim) ? -8 * tx_dim : -32;
        } else if (trial == 7) {
          bottom_edge = (bh >= 2 * tx_dim) ? -(bh - tx_dim) * 8 : -1024;
        } else if (trial == 8) {
          bottom_edge = -1024;
        }

        std::memset(src_diff_ref.get(), 0x5A, 128 * 128 * sizeof(int16_t));
        std::memset(coeff_ref.get(), 0x5A, 128 * 128 * sizeof(tran_low_t));
        std::memset(src_diff_opt.get(), 0xA5, 128 * 128 * sizeof(int16_t));
        std::memset(coeff_opt.get(), 0xA5, 128 * 128 * sizeof(tran_low_t));

        SetupMacroblock(x_ref.get(), &cur_buf_ref, src.data() + offset,
                        src_stride, dst.data() + offset, dst_stride,
                        src_diff_ref.get(), coeff_ref.get(), qt, right_edge,
                        bottom_edge);
        SetupMacroblock(x_opt.get(), &cur_buf_opt, src.data() + offset,
                        src_stride, dst.data() + offset, dst_stride,
                        src_diff_opt.get(), coeff_opt.get(), qt, right_edge,
                        bottom_edge);

        RD_STATS rdc_ref, rdc_opt;
        InitTestRdStats(&rdc_ref);
        InitTestRdStats(&rdc_opt);
        if (trial & 1) {
          rdc_ref.sse = 12345;
          rdc_opt.sse = 12345;
        }
        int skip_ref = 0;
        int skip_opt = 0;

        ref_fn(x_ref.get(), &rdc_ref, &skip_ref, bsize);
        API_REGISTER_STATE_CHECK(
            opt_fn(x_opt.get(), &rdc_opt, &skip_opt, bsize));

        EXPECT_EQ(skip_opt, skip_ref);
        EXPECT_EQ(rdc_opt.skip_txfm, rdc_ref.skip_txfm);
        EXPECT_EQ(rdc_opt.rate, rdc_ref.rate);
        EXPECT_EQ(rdc_opt.dist, rdc_ref.dist);
        EXPECT_EQ(rdc_opt.sse, rdc_ref.sse);
        EXPECT_EQ(std::memcmp(x_opt->txfm_search_info.blk_skip,
                              x_ref->txfm_search_info.blk_skip,
                              sizeof(x_ref->txfm_search_info.blk_skip)),
                  0);
      }
    }
  }
};

TEST_P(NonrdYrdTest, BlockYrdLbd8x8And16x16Match) {
  RunYrdTest(TX_8X8, av1_nonrd_block_yrd_lbd_8x8_c, std::get<0>(GetParam()));
  RunYrdTest(TX_16X16, av1_nonrd_block_yrd_lbd_16x16_c,
             std::get<1>(GetParam()));
}

TEST_P(NonrdYrdTest, BlockYrdIdtxLbdMatch) {
  constexpr TX_SIZE kTxSizes[] = { TX_4X4, TX_8X8, TX_16X16 };
  constexpr BLOCK_SIZE kBlocks[] = {
    BLOCK_4X4,    BLOCK_4X8,    BLOCK_8X4,   BLOCK_4X16,  BLOCK_16X4,
    BLOCK_8X8,    BLOCK_8X16,   BLOCK_16X8,  BLOCK_8X32,  BLOCK_32X8,
    BLOCK_16X16,  BLOCK_16X32,  BLOCK_32X16, BLOCK_16X64, BLOCK_64X16,
    BLOCK_32X32,  BLOCK_32X64,  BLOCK_64X32, BLOCK_64X64, BLOCK_64X128,
    BLOCK_128X64, BLOCK_128X128
  };
  const YrdIdtxFunc opt_fn = std::get<2>(GetParam());

  ACMRandom rnd(ACMRandom::DeterministicSeed());
  std::unique_ptr<MACROBLOCK> x_ref(new MACROBLOCK);
  std::unique_ptr<MACROBLOCK> x_opt(new MACROBLOCK);
  YV12_BUFFER_CONFIG cur_buf_ref, cur_buf_opt;
  std::vector<uint8_t> src(128 * 160 + 16);
  std::vector<uint8_t> pred(128 * 160 + 16);
  std::unique_ptr<int16_t, decltype(&aom_free)> src_diff_ref(
      static_cast<int16_t *>(aom_memalign(64, 128 * 128 * sizeof(int16_t))),
      &aom_free);
  std::unique_ptr<int16_t, decltype(&aom_free)> src_diff_opt(
      static_cast<int16_t *>(aom_memalign(64, 128 * 128 * sizeof(int16_t))),
      &aom_free);
  std::unique_ptr<tran_low_t, decltype(&aom_free)> coeff_ref(
      static_cast<tran_low_t *>(
          aom_memalign(64, 128 * 128 * sizeof(tran_low_t))),
      &aom_free);
  std::unique_ptr<tran_low_t, decltype(&aom_free)> coeff_opt(
      static_cast<tran_low_t *>(
          aom_memalign(64, 128 * 128 * sizeof(tran_low_t))),
      &aom_free);
  ASSERT_NE(src_diff_ref, nullptr);
  ASSERT_NE(src_diff_opt, nullptr);
  ASSERT_NE(coeff_ref, nullptr);
  ASSERT_NE(coeff_opt, nullptr);
  TestQuantTables qt;

  for (TX_SIZE tx_size : kTxSizes) {
    const int tx_dim = 4 << tx_size;
    for (BLOCK_SIZE bsize : kBlocks) {
      const int bw = block_size_wide[bsize];
      const int bh = block_size_high[bsize];
      if (bw < tx_dim || bh < tx_dim) {
        continue;
      }
      const int num_4x4_w = mi_size_wide[bsize];
      const int src_stride = 4 * num_4x4_w + 11;
      const int pred_stride = 4 * num_4x4_w + 17;

      for (int trial = 0; trial < 9; ++trial) {
        SCOPED_TRACE(testing::Message()
                     << "tx_size " << static_cast<int>(tx_size) << " bsize "
                     << bsize << " trial " << trial);
        const int offset = trial & 3;
        if (trial == 0) {
          std::fill(src.begin(), src.end(), 255);
          std::fill(pred.begin(), pred.end(), 0);
        } else if (trial == 1 || trial == 8) {
          std::fill(src.begin(), src.end(), 100);
          std::fill(pred.begin(), pred.end(), 100);
        } else {
          for (size_t i = 0; i < src.size(); ++i) {
            src[i] = rnd.Rand8();
            pred[i] = rnd.Rand8();
          }
        }
        FillDomainQuantTables(trial, &rnd, &qt);

        int right_edge = 0;
        if (trial == 2) {
          right_edge = (bw >= 2 * tx_dim) ? -8 * tx_dim : -32;
        } else if (trial == 3) {
          right_edge = (bw >= 2 * tx_dim) ? -(bw - tx_dim) * 8 : -1024;
        } else if (trial == 6) {
          right_edge = -1024;
        }

        int bottom_edge = 0;
        if (trial == 4) {
          bottom_edge = (bh >= 2 * tx_dim) ? -8 * tx_dim : -32;
        } else if (trial == 5) {
          bottom_edge = (bh >= 2 * tx_dim) ? -(bh - tx_dim) * 8 : -1024;
        } else if (trial == 6) {
          bottom_edge = -1024;
        }

        std::memset(src_diff_ref.get(), 0x5A, 128 * 128 * sizeof(int16_t));
        std::memset(coeff_ref.get(), 0x5A, 128 * 128 * sizeof(tran_low_t));
        std::memset(src_diff_opt.get(), 0xA5, 128 * 128 * sizeof(int16_t));
        std::memset(coeff_opt.get(), 0xA5, 128 * 128 * sizeof(tran_low_t));

        SetupMacroblock(x_ref.get(), &cur_buf_ref, src.data() + offset,
                        src_stride, pred.data() + offset, pred_stride,
                        src_diff_ref.get(), coeff_ref.get(), qt, right_edge,
                        bottom_edge);
        SetupMacroblock(x_opt.get(), &cur_buf_opt, src.data() + offset,
                        src_stride, pred.data() + offset, pred_stride,
                        src_diff_opt.get(), coeff_opt.get(), qt, right_edge,
                        bottom_edge);

        RD_STATS rdc_ref, rdc_opt;
        InitTestRdStats(&rdc_ref);
        InitTestRdStats(&rdc_opt);
        if (((trial & 1) && trial > 1) || trial == 8) {
          rdc_ref.sse = 9876;
          rdc_opt.sse = 9876;
        }
        int skip_ref = 0;
        int skip_opt = 0;

        av1_nonrd_block_yrd_idtx_lbd_c(x_ref.get(), pred.data() + offset,
                                       pred_stride, &rdc_ref, &skip_ref, bsize,
                                       tx_size);
        API_REGISTER_STATE_CHECK(opt_fn(x_opt.get(), pred.data() + offset,
                                        pred_stride, &rdc_opt, &skip_opt, bsize,
                                        tx_size));

        EXPECT_EQ(skip_opt, skip_ref);
        EXPECT_EQ(rdc_opt.skip_txfm, rdc_ref.skip_txfm);
        EXPECT_EQ(rdc_opt.rate, rdc_ref.rate);
        EXPECT_EQ(rdc_opt.dist, rdc_ref.dist);
        EXPECT_EQ(rdc_opt.sse, rdc_ref.sse);
        EXPECT_EQ(std::memcmp(x_opt->txfm_search_info.blk_skip,
                              x_ref->txfm_search_info.blk_skip,
                              sizeof(x_ref->txfm_search_info.blk_skip)),
                  0);
      }
    }
  }
}

TEST_P(NonrdYrdTest, DISABLED_Speed) {
  constexpr BLOCK_SIZE kSpeedBlocks[] = { BLOCK_16X16, BLOCK_32X16, BLOCK_32X32,
                                          BLOCK_64X64 };
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  std::unique_ptr<MACROBLOCK> x(new MACROBLOCK);
  YV12_BUFFER_CONFIG cur_buf;
  std::vector<uint8_t> src(64 * 64);
  std::vector<uint8_t> dst(64 * 64);
  for (size_t i = 0; i < src.size(); ++i) {
    src[i] = rnd.Rand8();
    dst[i] = rnd.Rand8();
  }
  std::unique_ptr<int16_t, decltype(&aom_free)> src_diff(
      static_cast<int16_t *>(aom_memalign(64, 64 * 64 * sizeof(int16_t))),
      &aom_free);
  std::unique_ptr<tran_low_t, decltype(&aom_free)> coeff(
      static_cast<tran_low_t *>(aom_memalign(64, 64 * 64 * sizeof(tran_low_t))),
      &aom_free);
  ASSERT_NE(src_diff, nullptr);
  ASSERT_NE(coeff, nullptr);
  TestQuantTables qt;
  FillQuantTables(2048, 1638, 32, 40, 16, 20, &qt);
  SetupMacroblock(x.get(), &cur_buf, src.data(), 64, dst.data(), 64,
                  src_diff.get(), coeff.get(), qt, 0, 0);

  RD_STATS rdc;
  int skippable = 0;
  volatile uint64_t sink = 0;
  const int kIters = 10000;
  aom_usec_timer timer;
  aom_usec_timer_start(&timer);
  for (int i = 0; i < kIters; ++i) {
    InitTestRdStats(&rdc);
    std::get<0>(GetParam())(x.get(), &rdc, &skippable, kSpeedBlocks[i & 3]);
    sink = sink + static_cast<uint64_t>(rdc.rate) +
           static_cast<uint64_t>(rdc.dist) + static_cast<uint64_t>(rdc.sse) +
           static_cast<uint64_t>(skippable);
  }
  aom_usec_timer_mark(&timer);
  const double yrd8_us = static_cast<double>(aom_usec_timer_elapsed(&timer));

  aom_usec_timer_start(&timer);
  for (int i = 0; i < kIters; ++i) {
    InitTestRdStats(&rdc);
    std::get<1>(GetParam())(x.get(), &rdc, &skippable, kSpeedBlocks[i & 3]);
    sink = sink + static_cast<uint64_t>(rdc.rate) +
           static_cast<uint64_t>(rdc.dist) + static_cast<uint64_t>(rdc.sse) +
           static_cast<uint64_t>(skippable);
  }
  aom_usec_timer_mark(&timer);
  const double yrd16_us = static_cast<double>(aom_usec_timer_elapsed(&timer));

  aom_usec_timer_start(&timer);
  for (int i = 0; i < kIters; ++i) {
    InitTestRdStats(&rdc);
    std::get<2>(GetParam())(x.get(), dst.data(), 64, &rdc, &skippable,
                            kSpeedBlocks[i & 3], TX_16X16);
    sink = sink + static_cast<uint64_t>(rdc.rate) +
           static_cast<uint64_t>(rdc.dist) + static_cast<uint64_t>(rdc.sse) +
           static_cast<uint64_t>(skippable);
  }
  aom_usec_timer_mark(&timer);
  const double idtx_us = static_cast<double>(aom_usec_timer_elapsed(&timer));
  printf("yrd8=%.2f us, yrd16=%.2f us, idtx16=%.2f us (sink=%llu)\n", yrd8_us,
         yrd16_us, idtx_us, static_cast<unsigned long long>(sink));
}

// Instantiated for C as the DISABLED_Speed baseline and to exercise the *_c
// RTCD wrappers in both non-NEON and HAVE_NEON generic fallback paths.
INSTANTIATE_TEST_SUITE_P(
    C, NonrdYrdTest,
    ::testing::Values(std::make_tuple(&av1_nonrd_block_yrd_lbd_8x8_c,
                                      &av1_nonrd_block_yrd_lbd_16x16_c,
                                      &av1_nonrd_block_yrd_idtx_lbd_c)));

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, NonrdYrdTest,
    ::testing::Values(std::make_tuple(&av1_nonrd_block_yrd_lbd_8x8_neon,
                                      &av1_nonrd_block_yrd_lbd_16x16_neon,
                                      &av1_nonrd_block_yrd_idtx_lbd_neon)));
#endif  // HAVE_NEON

}  // namespace
