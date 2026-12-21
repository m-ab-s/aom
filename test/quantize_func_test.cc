/*
 * Copyright (c) 2017, Alliance for Open Media. All rights reserved.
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
#include <cstring>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom/aom_codec.h"
#include "aom_dsp/txfm_common.h"
#include "aom_ports/aom_timer.h"
#include "av1/encoder/encoder.h"
#include "av1/common/idct.h"
#include "av1/common/quant_common.h"
#include "av1/common/scan.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"

namespace {
using libaom_test::ACMRandom;

#define QUAN_PARAM_LIST                                                       \
  const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,    \
      const int16_t *round_ptr, const int16_t *quant_ptr,                     \
      const int16_t *quant_shift_ptr, tran_low_t *qcoeff_ptr,                 \
      tran_low_t *dqcoeff_ptr, const int16_t *dequant_ptr, uint16_t *eob_ptr, \
      const int16_t *scan, const int16_t *iscan

#define LP_QUANTIZE_PARAM_LIST                                             \
  const int16_t *coeff_ptr, intptr_t n_coeffs, const int16_t *round_ptr,   \
      const int16_t *quant_ptr, int16_t *qcoeff_ptr, int16_t *dqcoeff_ptr, \
      const int16_t *dequant_ptr, uint16_t *eob_ptr, const int16_t *scan,  \
      const int16_t *iscan

using LPQuantizeFunc = void (*)(LP_QUANTIZE_PARAM_LIST);
using QuantizeFunc = void (*)(QUAN_PARAM_LIST);
using QuantizeFuncHbd = void (*)(QUAN_PARAM_LIST, int log_scale);

#undef LP_QUANTIZE_PARAM_LIST

#if CONFIG_AV1_HIGHBITDEPTH
#define HBD_QUAN_FUNC                                                      \
  fn(coeff_ptr, n_coeffs, zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr, \
     qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, scan, iscan, log_scale)

template <QuantizeFuncHbd fn>
void highbd_quan16x16_wrapper(QUAN_PARAM_LIST) {
  const int log_scale = 0;
  HBD_QUAN_FUNC;
}

template <QuantizeFuncHbd fn>
void highbd_quan32x32_wrapper(QUAN_PARAM_LIST) {
  const int log_scale = 1;
  HBD_QUAN_FUNC;
}

template <QuantizeFuncHbd fn>
void highbd_quan64x64_wrapper(QUAN_PARAM_LIST) {
  const int log_scale = 2;
  HBD_QUAN_FUNC;
}
#endif  // CONFIG_AV1_HIGHBITDEPTH

enum QuantType { TYPE_B, TYPE_DC, TYPE_FP };

using std::tuple;

template <typename FuncType>
using QuantizeParam =
    tuple<FuncType, FuncType, TX_SIZE, QuantType, aom_bit_depth_t>;

struct QuanTable {
  QUANTS quant;
  Dequants dequant;
};

const int kTestNum = 1000;

#define GET_TEMPLATE_PARAM(k) std::get<k>(this->GetParam())

template <typename CoeffType, typename FuncType>
class QuantizeTestBase
    : public ::testing::TestWithParam<QuantizeParam<FuncType>> {
 protected:
  QuantizeTestBase()
      : quant_ref_(GET_TEMPLATE_PARAM(0)), quant_(GET_TEMPLATE_PARAM(1)),
        tx_size_(GET_TEMPLATE_PARAM(2)), type_(GET_TEMPLATE_PARAM(3)),
        bd_(GET_TEMPLATE_PARAM(4)) {}

  ~QuantizeTestBase() override = default;

  void SetUp() override {
    qtab_ = reinterpret_cast<QuanTable *>(aom_memalign(32, sizeof(*qtab_)));
    ASSERT_NE(qtab_, nullptr);
    const int n_coeffs = coeff_num();
    coeff_ = reinterpret_cast<CoeffType *>(
        aom_memalign(32, 6 * n_coeffs * sizeof(CoeffType)));
    ASSERT_NE(coeff_, nullptr);
    InitQuantizer();
  }

  void TearDown() override {
    aom_free(qtab_);
    qtab_ = nullptr;
    aom_free(coeff_);
    coeff_ = nullptr;
  }

  void InitQuantizer() {
    av1_build_quantizer(bd_, 0, 0, 0, 0, 0, &qtab_->quant, &qtab_->dequant, 0);
  }

  virtual void RunQuantizeFunc(
      const CoeffType *coeff_ptr, intptr_t n_coeffs, const int16_t *zbin_ptr,
      const int16_t *round_ptr, const int16_t *quant_ptr,
      const int16_t *quant_shift_ptr, CoeffType *qcoeff_ptr,
      CoeffType *qcoeff_ref_ptr, CoeffType *dqcoeff_ptr,
      CoeffType *dqcoeff_ref_ptr, const int16_t *dequant_ptr,
      uint16_t *eob_ref_ptr, uint16_t *eob_ptr, const int16_t *scan,
      const int16_t *iscan) = 0;

  void QuantizeRun(bool is_loop, int q = 0, int test_num = 1) {
    CoeffType *coeff_ptr = coeff_;
    const intptr_t n_coeffs = coeff_num();

    CoeffType *qcoeff_ref = coeff_ptr + n_coeffs;
    CoeffType *dqcoeff_ref = qcoeff_ref + n_coeffs;

    CoeffType *qcoeff = dqcoeff_ref + n_coeffs;
    CoeffType *dqcoeff = qcoeff + n_coeffs;
    uint16_t *eob = (uint16_t *)(dqcoeff + n_coeffs);

    // Testing uses 2-D DCT scan order table
    const SCAN_ORDER *const sc = get_default_scan(tx_size_, DCT_DCT);

    // Testing uses luminance quantization table
    const int16_t *zbin = qtab_->quant.y_zbin[q];

    const int16_t *round = nullptr;
    const int16_t *quant = nullptr;
    if (type_ == TYPE_B) {
      round = qtab_->quant.y_round[q];
      quant = qtab_->quant.y_quant[q];
    } else if (type_ == TYPE_FP) {
      round = qtab_->quant.y_round_fp[q];
      quant = qtab_->quant.y_quant_fp[q];
    }

    const int16_t *quant_shift = qtab_->quant.y_quant_shift[q];
    const int16_t *dequant = qtab_->dequant.y_dequant_QTX[q];

    constexpr uint16_t kEobCanary = 0x5a5a;
    for (int i = 0; i < test_num; ++i) {
      if (is_loop) FillCoeffRandom();

      memset(qcoeff_ref, 0, 2 * n_coeffs * sizeof(*qcoeff_ref));
      memset(qcoeff, 0x5a, 2 * n_coeffs * sizeof(*qcoeff));
      // Distinct non-zero sentinels ensure both C and SIMD overwrite *eob_ptr
      // even when EOB is 0.
      eob[0] = static_cast<uint16_t>(~kEobCanary);
      for (int k = 1; k < 8; ++k) eob[k] = kEobCanary;

      RunQuantizeFunc(coeff_ptr, n_coeffs, zbin, round, quant, quant_shift,
                      qcoeff, qcoeff_ref, dqcoeff, dqcoeff_ref, dequant,
                      &eob[0], &eob[1], sc->scan, sc->iscan);

      for (int j = 0; j < n_coeffs; ++j) {
        ASSERT_EQ(qcoeff_ref[j], qcoeff[j])
            << "Q mismatch on test: " << i << " at position: " << j
            << " Q: " << q << " coeff: " << coeff_ptr[j];
      }

      for (int j = 0; j < n_coeffs; ++j) {
        ASSERT_EQ(dqcoeff_ref[j], dqcoeff[j])
            << "Dq mismatch on test: " << i << " at position: " << j
            << " Q: " << q << " coeff: " << coeff_ptr[j];
      }

      ASSERT_EQ(eob[0], eob[1])
          << "eobs mismatch on test: " << i << " Q: " << q;
      // eob[1] is the SIMD eob_ptr; eob[2..7] must stay untouched.
      for (int k = 2; k < 8; ++k) {
        ASSERT_EQ(eob[k], kEobCanary) << "eob_ptr overflow at word +" << (k - 1)
                                      << " on test: " << i << " Q: " << q;
      }
    }
  }

  void CompareResults(const CoeffType *buf_ref, const CoeffType *buf, int size,
                      const char *text, int q, int number) {
    int i;
    for (i = 0; i < size; ++i) {
      ASSERT_EQ(buf_ref[i], buf[i]) << text << " mismatch on test: " << number
                                    << " at position: " << i << " Q: " << q;
    }
  }

  int coeff_num() const { return av1_get_max_eob(tx_size_); }

  void FillCoeff(CoeffType c) {
    const int n_coeffs = coeff_num();
    for (int i = 0; i < n_coeffs; ++i) {
      coeff_[i] = c;
    }
  }

  void FillCoeffRandom() {
    const int n_coeffs = coeff_num();
    FillCoeffZero();
    const int num = rnd_.Rand16() % n_coeffs;
    // Randomize the first non zero coeff position.
    const int start = rnd_.Rand16() % n_coeffs;
    const int end = std::min(start + num, n_coeffs);
    for (int i = start; i < end; ++i) {
      coeff_[i] = GetRandomCoeff();
    }
  }

  void FillCoeffRandomRows(int num) {
    FillCoeffZero();
    for (int i = 0; i < num; ++i) {
      coeff_[i] = GetRandomCoeff();
    }
  }

  void FillCoeffZero() { FillCoeff(0); }

  void FillCoeffConstant() {
    CoeffType c = GetRandomCoeff();
    FillCoeff(c);
  }

  void FillDcOnly() {
    FillCoeffZero();
    coeff_[0] = GetRandomCoeff();
  }

  void FillDcLargeNegative() {
    FillCoeffZero();
    // Generate a qcoeff which contains 512/-512 (0x0100/0xFE00) to catch issues
    // like BUG=883 where the constant being compared was incorrectly
    // initialized.
    coeff_[0] = -8191;
  }

  CoeffType GetRandomCoeff() {
    CoeffType coeff;
    if (bd_ == AOM_BITS_8) {
      coeff =
          clamp(static_cast<int16_t>(rnd_.Rand16()), INT16_MIN + 1, INT16_MAX);
    } else {
      CoeffType min = -(1 << (7 + bd_));
      CoeffType max = -min - 1;
      coeff = clamp(static_cast<CoeffType>(rnd_.Rand31()), min, max);
    }
    return coeff;
  }

  ACMRandom rnd_;
  QuanTable *qtab_;
  CoeffType *coeff_;
  FuncType quant_ref_;
  FuncType quant_;
  TX_SIZE tx_size_;
  QuantType type_;
  aom_bit_depth_t bd_;
};

class FullPrecisionQuantizeTest
    : public QuantizeTestBase<tran_low_t, QuantizeFunc> {
  void RunQuantizeFunc(const tran_low_t *coeff_ptr, intptr_t n_coeffs,
                       const int16_t *zbin_ptr, const int16_t *round_ptr,
                       const int16_t *quant_ptr, const int16_t *quant_shift_ptr,
                       tran_low_t *qcoeff_ptr, tran_low_t *qcoeff_ref_ptr,
                       tran_low_t *dqcoeff_ptr, tran_low_t *dqcoeff_ref_ptr,
                       const int16_t *dequant_ptr, uint16_t *eob_ref_ptr,
                       uint16_t *eob_ptr, const int16_t *scan,
                       const int16_t *iscan) override {
    quant_ref_(coeff_ptr, n_coeffs, zbin_ptr, round_ptr, quant_ptr,
               quant_shift_ptr, qcoeff_ref_ptr, dqcoeff_ref_ptr, dequant_ptr,
               eob_ref_ptr, scan, iscan);

    API_REGISTER_STATE_CHECK(quant_(
        coeff_ptr, n_coeffs, zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr,
        qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, scan, iscan));
  }
};

class LowPrecisionQuantizeTest
    : public QuantizeTestBase<int16_t, LPQuantizeFunc> {
  void RunQuantizeFunc(const int16_t *coeff_ptr, intptr_t n_coeffs,
                       const int16_t * /*zbin_ptr*/, const int16_t *round_ptr,
                       const int16_t *quant_ptr,
                       const int16_t * /*quant_shift_ptr*/, int16_t *qcoeff_ptr,
                       int16_t *qcoeff_ref_ptr, int16_t *dqcoeff_ptr,
                       int16_t *dqcoeff_ref_ptr, const int16_t *dequant_ptr,
                       uint16_t *eob_ref_ptr, uint16_t *eob_ptr,
                       const int16_t *scan, const int16_t *iscan) override {
    quant_ref_(coeff_ptr, n_coeffs, round_ptr, quant_ptr, qcoeff_ref_ptr,
               dqcoeff_ref_ptr, dequant_ptr, eob_ref_ptr, scan, iscan);

    API_REGISTER_STATE_CHECK(quant_(coeff_ptr, n_coeffs, round_ptr, quant_ptr,
                                    qcoeff_ptr, dqcoeff_ptr, dequant_ptr,
                                    eob_ptr, scan, iscan));
  }
};

TEST_P(FullPrecisionQuantizeTest, ZeroInput) {
  FillCoeffZero();
  QuantizeRun(false);
}

TEST_P(FullPrecisionQuantizeTest, LargeNegativeInput) {
  FillDcLargeNegative();
  QuantizeRun(false, 0, 1);
}

TEST_P(FullPrecisionQuantizeTest, DcOnlyInput) {
  FillDcOnly();
  QuantizeRun(false, 0, 1);
}

TEST_P(FullPrecisionQuantizeTest, RandomInput) {
  QuantizeRun(true, 0, kTestNum);
}

TEST_P(FullPrecisionQuantizeTest, MultipleQ) {
  for (int q = 0; q < QINDEX_RANGE; ++q) {
    QuantizeRun(true, q, kTestNum);
  }
}

// Force the coeff to be half the value of the dequant.  This exposes a
// mismatch found in av1_quantize_fp_sse2().
TEST_P(FullPrecisionQuantizeTest, CoeffHalfDequant) {
  FillCoeff(16);
  QuantizeRun(false, 25, 1);
}

TEST_P(FullPrecisionQuantizeTest, DISABLED_Speed) {
  tran_low_t *coeff_ptr = coeff_;
  const intptr_t n_coeffs = coeff_num();

  tran_low_t *qcoeff_ref = coeff_ptr + n_coeffs;
  tran_low_t *dqcoeff_ref = qcoeff_ref + n_coeffs;

  tran_low_t *qcoeff = dqcoeff_ref + n_coeffs;
  tran_low_t *dqcoeff = qcoeff + n_coeffs;
  uint16_t *eob = (uint16_t *)(dqcoeff + n_coeffs);

  // Testing uses 2-D DCT scan order table
  const SCAN_ORDER *const sc = get_default_scan(tx_size_, DCT_DCT);

  // Testing uses luminance quantization table
  const int q = 22;
  const int16_t *zbin = qtab_->quant.y_zbin[q];
  const int16_t *round = nullptr;
  const int16_t *quant = nullptr;
  if (type_ == TYPE_B) {
    round = qtab_->quant.y_round[q];
    quant = qtab_->quant.y_quant[q];
  } else {
    ASSERT_EQ(type_, TYPE_FP);
    round = qtab_->quant.y_round_fp[q];
    quant = qtab_->quant.y_quant_fp[q];
  }
  const int16_t *quant_shift = qtab_->quant.y_quant_shift[q];
  const int16_t *dequant = qtab_->dequant.y_dequant_QTX[q];
  const int kNumTests = 5000000;
  aom_usec_timer timer, simd_timer;
  int rows = tx_size_high[tx_size_];
  int cols = tx_size_wide[tx_size_];
  rows = AOMMIN(32, rows);
  cols = AOMMIN(32, cols);
  for (int cnt = 0; cnt <= rows; cnt++) {
    FillCoeffRandomRows(cnt * cols);

    aom_usec_timer_start(&timer);
    for (int n = 0; n < kNumTests; ++n) {
      quant_ref_(coeff_ptr, n_coeffs, zbin, round, quant, quant_shift, qcoeff,
                 dqcoeff, dequant, eob, sc->scan, sc->iscan);
    }
    aom_usec_timer_mark(&timer);

    aom_usec_timer_start(&simd_timer);
    for (int n = 0; n < kNumTests; ++n) {
      quant_(coeff_ptr, n_coeffs, zbin, round, quant, quant_shift, qcoeff,
             dqcoeff, dequant, eob, sc->scan, sc->iscan);
    }
    aom_usec_timer_mark(&simd_timer);

    const int elapsed_time = static_cast<int>(aom_usec_timer_elapsed(&timer));
    const int simd_elapsed_time =
        static_cast<int>(aom_usec_timer_elapsed(&simd_timer));
    printf("c_time = %d \t simd_time = %d \t Gain = %f \n", elapsed_time,
           simd_elapsed_time, ((float)elapsed_time / simd_elapsed_time));
  }
}

// TODO(crbug.com/aomedia/2796)
TEST_P(LowPrecisionQuantizeTest, ZeroInput) {
  FillCoeffZero();
  QuantizeRun(false);
}

TEST_P(LowPrecisionQuantizeTest, LargeNegativeInput) {
  FillDcLargeNegative();
  QuantizeRun(false, 0, 1);
}

TEST_P(LowPrecisionQuantizeTest, DcOnlyInput) {
  FillDcOnly();
  QuantizeRun(false, 0, 1);
}

TEST_P(LowPrecisionQuantizeTest, RandomInput) {
  QuantizeRun(true, 0, kTestNum);
}

TEST_P(LowPrecisionQuantizeTest, MultipleQ) {
  for (int q = 0; q < QINDEX_RANGE; ++q) {
    QuantizeRun(true, q, kTestNum);
  }
}

// Force the coeff to be half the value of the dequant.  This exposes a
// mismatch found in av1_quantize_fp_sse2().
TEST_P(LowPrecisionQuantizeTest, CoeffHalfDequant) {
  FillCoeff(16);
  QuantizeRun(false, 25, 1);
}

TEST_P(LowPrecisionQuantizeTest, DISABLED_Speed) {
  int16_t *coeff_ptr = coeff_;
  const intptr_t n_coeffs = coeff_num();

  int16_t *qcoeff_ref = coeff_ptr + n_coeffs;
  int16_t *dqcoeff_ref = qcoeff_ref + n_coeffs;

  int16_t *qcoeff = dqcoeff_ref + n_coeffs;
  int16_t *dqcoeff = qcoeff + n_coeffs;
  uint16_t *eob = (uint16_t *)(dqcoeff + n_coeffs);

  // Testing uses 2-D DCT scan order table
  const SCAN_ORDER *const sc = get_default_scan(tx_size_, DCT_DCT);

  // Testing uses luminance quantization table
  const int q = 22;
  const int16_t *round_fp = qtab_->quant.y_round_fp[q];
  const int16_t *quant_fp = qtab_->quant.y_quant_fp[q];
  const int16_t *dequant = qtab_->dequant.y_dequant_QTX[q];
  const int kNumTests = 5000000;
  aom_usec_timer timer, simd_timer;
  int rows = tx_size_high[tx_size_];
  int cols = tx_size_wide[tx_size_];
  rows = AOMMIN(32, rows);
  cols = AOMMIN(32, cols);
  for (int cnt = 0; cnt <= rows; cnt++) {
    FillCoeffRandomRows(cnt * cols);

    aom_usec_timer_start(&timer);
    for (int n = 0; n < kNumTests; ++n) {
      quant_ref_(coeff_ptr, n_coeffs, round_fp, quant_fp, qcoeff, dqcoeff,
                 dequant, eob, sc->scan, sc->iscan);
    }
    aom_usec_timer_mark(&timer);

    aom_usec_timer_start(&simd_timer);
    for (int n = 0; n < kNumTests; ++n) {
      quant_(coeff_ptr, n_coeffs, round_fp, quant_fp, qcoeff, dqcoeff, dequant,
             eob, sc->scan, sc->iscan);
    }
    aom_usec_timer_mark(&simd_timer);

    const int elapsed_time = static_cast<int>(aom_usec_timer_elapsed(&timer));
    const int simd_elapsed_time =
        static_cast<int>(aom_usec_timer_elapsed(&simd_timer));
    printf("c_time = %d \t simd_time = %d \t Gain = %f \n", elapsed_time,
           simd_elapsed_time, ((float)elapsed_time / simd_elapsed_time));
  }
}

using std::make_tuple;

#if (HAVE_AVX2 || HAVE_NEON) && (CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER)
using QuantizeFpQmFunc = void (*)(
    const tran_low_t *coeff_ptr, intptr_t n_coeffs, const int16_t *round_ptr,
    const int16_t *quant_ptr, tran_low_t *qcoeff_ptr, tran_low_t *dqcoeff_ptr,
    const int16_t *dequant_ptr, uint16_t *eob_ptr, const int16_t *scan,
    const int16_t *iscan, const qm_val_t *qm_ptr, const qm_val_t *iqm_ptr,
    int log_scale);
using QuantizeBQmFunc = void (*)(QUAN_PARAM_LIST, const qm_val_t *qm_ptr,
                                 const qm_val_t *iqm_ptr, int log_scale);

const CommonQuantParams *GetQmParams() {
  static CommonQuantParams qm_params;
  static const bool initialized = [&]() {
    av1_qm_init(&qm_params, 1);
    return true;
  }();
  (void)initialized;
  return &qm_params;
}

template <QuantizeFpQmFunc fn, TX_SIZE tx_size, int qm_level = 5>
void quan_fp_qm_wrapper(QUAN_PARAM_LIST) {
  (void)zbin_ptr;
  (void)quant_shift_ptr;
  const CommonQuantParams *qm_params = GetQmParams();
  const qm_val_t *qm_ptr = qm_params->gqmatrix[qm_level][0][tx_size];
  const qm_val_t *iqm_ptr = qm_params->giqmatrix[qm_level][0][tx_size];
  const int log_scale = av1_get_tx_scale(tx_size);
  fn(coeff_ptr, n_coeffs, round_ptr, quant_ptr, qcoeff_ptr, dqcoeff_ptr,
     dequant_ptr, eob_ptr, scan, iscan, qm_ptr, iqm_ptr, log_scale);
}

template <QuantizeBQmFunc fn, TX_SIZE tx_size, int qm_level = 5>
void quan_b_qm_wrapper(QUAN_PARAM_LIST) {
  const CommonQuantParams *qm_params = GetQmParams();
  const qm_val_t *qm_ptr = qm_params->gqmatrix[qm_level][0][tx_size];
  const qm_val_t *iqm_ptr = qm_params->giqmatrix[qm_level][0][tx_size];
  const int log_scale = av1_get_tx_scale(tx_size);
  fn(coeff_ptr, n_coeffs, zbin_ptr, round_ptr, quant_ptr, quant_shift_ptr,
     qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, scan, iscan, qm_ptr,
     iqm_ptr, log_scale);
}
#endif  // (HAVE_AVX2 || HAVE_NEON) && (CONFIG_QUANT_MATRIX ||
        // CONFIG_AV1_DECODER)

#if HAVE_AVX2

const QuantizeParam<LPQuantizeFunc> kLPQParamArrayAvx2[] = {
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_avx2,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_avx2,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8)
};

INSTANTIATE_TEST_SUITE_P(AVX2, LowPrecisionQuantizeTest,
                         ::testing::ValuesIn(kLPQParamArrayAvx2));

const QuantizeParam<QuantizeFunc> kQParamArrayAvx2[] = {
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx2,
             static_cast<TX_SIZE>(TX_4X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx2,
             static_cast<TX_SIZE>(TX_16X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx2,
             static_cast<TX_SIZE>(TX_32X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx2,
             static_cast<TX_SIZE>(TX_8X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_32x32_c, &av1_quantize_fp_32x32_avx2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_32x32_c, &av1_quantize_fp_32x32_avx2,
             static_cast<TX_SIZE>(TX_16X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_32x32_c, &av1_quantize_fp_32x32_avx2,
             static_cast<TX_SIZE>(TX_64X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_64x64_c, &av1_quantize_fp_64x64_avx2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
#if CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_4X4>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_avx2, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_8X8>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_avx2, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_16X16>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_avx2, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_32X32>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_avx2, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_64X64>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_avx2, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
#endif  // CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
#if CONFIG_AV1_HIGHBITDEPTH
  make_tuple(&highbd_quan16x16_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan16x16_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&highbd_quan16x16_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan16x16_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_10),
  make_tuple(&highbd_quan16x16_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan16x16_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_12),
  make_tuple(&highbd_quan32x32_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan32x32_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&highbd_quan32x32_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan32x32_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_10),
  make_tuple(&highbd_quan32x32_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan32x32_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_12),
  make_tuple(&highbd_quan64x64_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan64x64_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&highbd_quan64x64_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan64x64_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_10),
  make_tuple(&highbd_quan64x64_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan64x64_wrapper<av1_highbd_quantize_fp_avx2>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_12),
#if CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_4X4>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_4X4>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_4X4>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_8X8>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_8X8>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_8X8>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_16X16>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_16X16>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_16X16>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_32X32>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_32X32>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_32X32>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_64X64>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_64X64>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_64X64>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_avx2, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_12),
#endif  // CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_32x32_c, &aom_highbd_quantize_b_32x32_avx2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_32x32_c, &aom_highbd_quantize_b_32x32_avx2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_32x32_c, &aom_highbd_quantize_b_32x32_avx2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_64x64_c, &aom_highbd_quantize_b_64x64_avx2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_64x64_c, &aom_highbd_quantize_b_64x64_avx2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_64x64_c, &aom_highbd_quantize_b_64x64_avx2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_12),
#if CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_4X4>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_4X4>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_4X4>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_8X8>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_8X8>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_8X8>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_16X16>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_16X16>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_16X16>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_32X32>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_32X32>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_32X32>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_64X64>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_64X64>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_64X64>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_avx2, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_12),
#endif  // CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
#if !CONFIG_REALTIME_ONLY
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_32x32_adaptive_c,
             &aom_highbd_quantize_b_32x32_adaptive_avx2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_32x32_adaptive_c,
             &aom_highbd_quantize_b_32x32_adaptive_avx2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_32x32_adaptive_c,
             &aom_highbd_quantize_b_32x32_adaptive_avx2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_12),
#endif  // !CONFIG_REALTIME_ONLY
#endif  // CONFIG_AV1_HIGHBITDEPTH
#if !CONFIG_REALTIME_ONLY
  make_tuple(&aom_quantize_b_adaptive_c, &aom_quantize_b_adaptive_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_adaptive_c, &aom_quantize_b_adaptive_avx2,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_adaptive_c, &aom_quantize_b_adaptive_avx2,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
#endif  // !CONFIG_REALTIME_ONLY
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_avx2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_32x32_c, &aom_quantize_b_32x32_avx2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_64x64_c, &aom_quantize_b_64x64_avx2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
#if CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_4X4>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_avx2, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_8X8>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_avx2, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_16X16>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_avx2, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_32X32>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_avx2, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_64X64>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_avx2, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
#endif  // CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
};

INSTANTIATE_TEST_SUITE_P(AVX2, FullPrecisionQuantizeTest,
                         ::testing::ValuesIn(kQParamArrayAvx2));
#endif  // HAVE_AVX2

#if CONFIG_HIGHWAY && HAVE_AVX512
const QuantizeParam<LPQuantizeFunc> kLPQParamArrayAvx512[] = {
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_avx512,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_avx512,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_avx512,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8)
};

INSTANTIATE_TEST_SUITE_P(AVX512, LowPrecisionQuantizeTest,
                         ::testing::ValuesIn(kLPQParamArrayAvx512));

const QuantizeParam<QuantizeFunc> kQParamArrayAvx512[] = {
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_4X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_8X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_4X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_16X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_32X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_avx512,
             static_cast<TX_SIZE>(TX_8X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_32x32_c, &av1_quantize_fp_32x32_avx512,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_32x32_c, &av1_quantize_fp_32x32_avx512,
             static_cast<TX_SIZE>(TX_16X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_32x32_c, &av1_quantize_fp_32x32_avx512,
             static_cast<TX_SIZE>(TX_64X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_64x64_c, &av1_quantize_fp_64x64_avx512,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_avx512,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_avx512,
             static_cast<TX_SIZE>(TX_4X8), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_avx512,
             static_cast<TX_SIZE>(TX_8X4), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_avx512,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_avx512,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_32x32_c, &aom_quantize_b_32x32_avx512,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_64x64_c, &aom_quantize_b_64x64_avx512,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
};

INSTANTIATE_TEST_SUITE_P(AVX512, FullPrecisionQuantizeTest,
                         ::testing::ValuesIn(kQParamArrayAvx512));
#endif  // CONFIG_HIGHWAY && HAVE_AVX512

#if HAVE_SSE2

const QuantizeParam<LPQuantizeFunc> kLPQParamArraySSE2[] = {
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_sse2,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_lp_c, &av1_quantize_lp_sse2,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8)
};

INSTANTIATE_TEST_SUITE_P(SSE2, LowPrecisionQuantizeTest,
                         ::testing::ValuesIn(kLPQParamArraySSE2));

const QuantizeParam<QuantizeFunc> kQParamArraySSE2[] = {
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_sse2,
             static_cast<TX_SIZE>(TX_4X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_sse2,
             static_cast<TX_SIZE>(TX_16X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_sse2,
             static_cast<TX_SIZE>(TX_8X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_sse2,
             static_cast<TX_SIZE>(TX_32X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
#if CONFIG_AV1_HIGHBITDEPTH
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_12),
#if !CONFIG_REALTIME_ONLY
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_32x32_c, &aom_highbd_quantize_b_32x32_sse2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_32x32_c, &aom_highbd_quantize_b_32x32_sse2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_32x32_c, &aom_highbd_quantize_b_32x32_sse2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_32x32_adaptive_c,
             &aom_highbd_quantize_b_32x32_adaptive_sse2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_32x32_adaptive_c,
             &aom_highbd_quantize_b_32x32_adaptive_sse2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_32x32_adaptive_c,
             &aom_highbd_quantize_b_32x32_adaptive_sse2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_12),
#endif  // !CONFIG_REALTIME_ONLY
  make_tuple(&aom_highbd_quantize_b_64x64_c, &aom_highbd_quantize_b_64x64_sse2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_64x64_c, &aom_highbd_quantize_b_64x64_sse2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_64x64_c, &aom_highbd_quantize_b_64x64_sse2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_12),
#if !CONFIG_REALTIME_ONLY
  make_tuple(&aom_highbd_quantize_b_64x64_adaptive_c,
             &aom_highbd_quantize_b_64x64_adaptive_sse2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_highbd_quantize_b_64x64_adaptive_c,
             &aom_highbd_quantize_b_64x64_adaptive_sse2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_10),
  make_tuple(&aom_highbd_quantize_b_64x64_adaptive_c,
             &aom_highbd_quantize_b_64x64_adaptive_sse2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_12),
#endif  // !CONFIG_REALTIME_ONLY
#endif  // CONFIG_AV1_HIGHBITDEPTH
#if !CONFIG_REALTIME_ONLY
  make_tuple(&aom_quantize_b_adaptive_c, &aom_quantize_b_adaptive_sse2,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_adaptive_c, &aom_quantize_b_adaptive_sse2,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_adaptive_c, &aom_quantize_b_adaptive_sse2,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_32x32_adaptive_c,
             &aom_quantize_b_32x32_adaptive_sse2,
             static_cast<TX_SIZE>(TX_32X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_32x32_adaptive_c,
             &aom_quantize_b_32x32_adaptive_sse2,
             static_cast<TX_SIZE>(TX_16X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_32x32_adaptive_c,
             &aom_quantize_b_32x32_adaptive_sse2,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_64x64_adaptive_c,
             &aom_quantize_b_64x64_adaptive_sse2,
             static_cast<TX_SIZE>(TX_32X64), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_64x64_adaptive_c,
             &aom_quantize_b_64x64_adaptive_sse2,
             static_cast<TX_SIZE>(TX_64X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_64x64_adaptive_c,
             &aom_quantize_b_64x64_adaptive_sse2,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8)
#endif  // !CONFIG_REALTIME_ONLY
};

INSTANTIATE_TEST_SUITE_P(SSE2, FullPrecisionQuantizeTest,
                         ::testing::ValuesIn(kQParamArraySSE2));
#endif

#if HAVE_NEON

const QuantizeParam<LPQuantizeFunc> kLPQParamArrayNEON[] = {
  make_tuple(av1_quantize_lp_c, av1_quantize_lp_neon,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(av1_quantize_lp_c, av1_quantize_lp_neon,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(av1_quantize_lp_c, av1_quantize_lp_neon,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8)
};

INSTANTIATE_TEST_SUITE_P(NEON, LowPrecisionQuantizeTest,
                         ::testing::ValuesIn(kLPQParamArrayNEON));

const QuantizeParam<QuantizeFunc> kQParamArrayNEON[] = {
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_neon,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_neon,
             static_cast<TX_SIZE>(TX_4X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_neon,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_neon,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_neon,
             static_cast<TX_SIZE>(TX_4X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_neon,
             static_cast<TX_SIZE>(TX_16X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_neon,
             static_cast<TX_SIZE>(TX_8X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_c, &av1_quantize_fp_neon,
             static_cast<TX_SIZE>(TX_32X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_32x32_c, &av1_quantize_fp_32x32_neon,
             static_cast<TX_SIZE>(TX_16X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_32x32_c, &av1_quantize_fp_32x32_neon,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&av1_quantize_fp_64x64_c, &av1_quantize_fp_64x64_neon,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_neon,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_neon,
             static_cast<TX_SIZE>(TX_4X8), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_neon,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_c, &aom_quantize_b_neon,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_32x32_c, &aom_quantize_b_32x32_neon,
             static_cast<TX_SIZE>(TX_16X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_32x32_c, &aom_quantize_b_32x32_neon,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&aom_quantize_b_64x64_c, &aom_quantize_b_64x64_neon,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
#if CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_4X4>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_8X8>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_16X16>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_32X32>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_64X64>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_4X4, 0>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_4X4, 0>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_8X8, 0>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_8X8, 0>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_16X16, 0>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_16X16, 0>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_32X32, 0>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_32X32, 0>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_quantize_fp_qm_c, TX_64X64, 0>,
             &quan_fp_qm_wrapper<av1_quantize_fp_qm_neon, TX_64X64, 0>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_4X4>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_8X8>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_16X16>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_32X32>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_64X64>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_4X4, 0>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_4X4, 0>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_8X8, 0>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_8X8, 0>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_16X16, 0>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_16X16, 0>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_32X32, 0>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_32X32, 0>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_quantize_b_qm_c, TX_64X64, 0>,
             &quan_b_qm_wrapper<av1_quantize_b_qm_neon, TX_64X64, 0>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
#endif  // CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER

#if CONFIG_AV1_HIGHBITDEPTH
  make_tuple(&highbd_quan16x16_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan16x16_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&highbd_quan16x16_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan16x16_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_10),
  make_tuple(&highbd_quan16x16_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan16x16_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_12),
  make_tuple(&highbd_quan32x32_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan32x32_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&highbd_quan32x32_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan32x32_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_10),
  make_tuple(&highbd_quan32x32_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan32x32_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_12),
  make_tuple(&highbd_quan64x64_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan64x64_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&highbd_quan64x64_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan64x64_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_10),
  make_tuple(&highbd_quan64x64_wrapper<av1_highbd_quantize_fp_c>,
             &highbd_quan64x64_wrapper<av1_highbd_quantize_fp_neon>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_12),
#if CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_4X4>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_4X4>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_4X4>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_8X8>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_8X8>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_8X8>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_16X16>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_16X16>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_16X16>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_32X32>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_32X32>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_32X32>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_64X64>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_8),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_64X64>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_10),
  make_tuple(&quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_c, TX_64X64>,
             &quan_fp_qm_wrapper<av1_highbd_quantize_fp_qm_neon, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_FP, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_4X4>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_4X4>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_4X4>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_4X4>,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_8X8>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_8X8>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_8X8>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_8X8>,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_16X16>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_16X16>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_16X16>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_16X16>,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_32X32>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_32X32>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_32X32>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_32X32>,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_12),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_64X64>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_64X64>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_10),
  make_tuple(&quan_b_qm_wrapper<av1_highbd_quantize_b_qm_c, TX_64X64>,
             &quan_b_qm_wrapper<av1_highbd_quantize_b_qm_neon, TX_64X64>,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_12),
#endif  // CONFIG_QUANT_MATRIX || CONFIG_AV1_DECODER
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_neon,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_32x32_c, &aom_highbd_quantize_b_32x32_neon,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_64x64_c, &aom_highbd_quantize_b_64x64_neon,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_neon,
             static_cast<TX_SIZE>(TX_4X4), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_neon,
             static_cast<TX_SIZE>(TX_8X8), TYPE_B, AOM_BITS_12),
#if !CONFIG_REALTIME_ONLY
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_neon,
             static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_32x32_adaptive_c,
             &aom_highbd_quantize_b_32x32_adaptive_neon,
             static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_64x64_adaptive_c,
             &aom_highbd_quantize_b_64x64_adaptive_neon,
             static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_neon, static_cast<TX_SIZE>(TX_4X4),
             TYPE_B, AOM_BITS_12),
  make_tuple(&aom_highbd_quantize_b_adaptive_c,
             &aom_highbd_quantize_b_adaptive_neon, static_cast<TX_SIZE>(TX_8X8),
             TYPE_B, AOM_BITS_12),
#endif  // !CONFIG_REALTIME_ONLY
#endif  // CONFIG_AV1_HIGHBITDEPTH
};

INSTANTIATE_TEST_SUITE_P(NEON, FullPrecisionQuantizeTest,
                         ::testing::ValuesIn(kQParamArrayNEON));
#endif

#if HAVE_SSSE3 && AOM_ARCH_X86_64 && HAVE_X86_ASM
INSTANTIATE_TEST_SUITE_P(
    SSSE3, FullPrecisionQuantizeTest,
    ::testing::Values(
        make_tuple(&aom_quantize_b_c, &aom_quantize_b_ssse3,
                   static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
        make_tuple(&aom_quantize_b_32x32_c, &aom_quantize_b_32x32_ssse3,
                   static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8),
        make_tuple(&aom_quantize_b_64x64_c, &aom_quantize_b_64x64_ssse3,
                   static_cast<TX_SIZE>(TX_64X64), TYPE_B, AOM_BITS_8)));

#endif  // HAVE_SSSE3 && AOM_ARCH_X86_64 && HAVE_X86_ASM

#if HAVE_AVX
INSTANTIATE_TEST_SUITE_P(
    AVX, FullPrecisionQuantizeTest,
    ::testing::Values(
        make_tuple(&aom_quantize_b_c, &aom_quantize_b_avx,
                   static_cast<TX_SIZE>(TX_16X16), TYPE_B, AOM_BITS_8),
        make_tuple(&aom_quantize_b_32x32_c, &aom_quantize_b_32x32_avx,
                   static_cast<TX_SIZE>(TX_32X32), TYPE_B, AOM_BITS_8)));

#endif  // HAVE_AVX

#if HAVE_AVX2 && CONFIG_AV1_HIGHBITDEPTH
TEST(AVX2_HighbdQuantizeBTest, FastPathAndFallbackBoundaries) {
  auto check_equal = [](QuantizeFunc ref_fn, QuantizeFunc simd_fn,
                        TX_SIZE tx_size, const std::vector<tran_low_t> &coeff,
                        const int16_t *zbin, const int16_t *round,
                        const int16_t *quant, const int16_t *quant_shift,
                        const int16_t *dequant) {
    const intptr_t n_coeffs = static_cast<intptr_t>(coeff.size());
    const SCAN_ORDER *const sc = get_default_scan(tx_size, DCT_DCT);
    std::vector<tran_low_t> q_ref(n_coeffs, 0), dq_ref(n_coeffs, 0);
    std::vector<tran_low_t> q_simd(n_coeffs), dq_simd(n_coeffs);
    memset(q_simd.data(), 0x5a, n_coeffs * sizeof(*q_simd.data()));
    memset(dq_simd.data(), 0x5a, n_coeffs * sizeof(*dq_simd.data()));
    constexpr uint16_t kEobCanary = 0x5a5a;
    uint16_t eob_ref = static_cast<uint16_t>(~kEobCanary);
    uint16_t eob_simd[8];
    for (int k = 0; k < 8; ++k) eob_simd[k] = kEobCanary;

    ref_fn(coeff.data(), n_coeffs, zbin, round, quant, quant_shift,
           q_ref.data(), dq_ref.data(), dequant, &eob_ref, sc->scan, sc->iscan);
    API_REGISTER_STATE_CHECK(simd_fn(
        coeff.data(), n_coeffs, zbin, round, quant, quant_shift, q_simd.data(),
        dq_simd.data(), dequant, &eob_simd[0], sc->scan, sc->iscan));

    for (intptr_t j = 0; j < n_coeffs; ++j) {
      ASSERT_EQ(q_ref[j], q_simd[j]) << "qcoeff mismatch at " << j;
      ASSERT_EQ(dq_ref[j], dq_simd[j]) << "dqcoeff mismatch at " << j;
    }
    ASSERT_EQ(eob_ref, eob_simd[0]);
    for (int k = 1; k < 8; ++k) {
      ASSERT_EQ(eob_simd[k], kEobCanary) << "eob_ptr overflow at +" << k;
    }
  };

  QuanTable *qtab =
      reinterpret_cast<QuanTable *>(aom_memalign(32, sizeof(*qtab)));
  ASSERT_NE(qtab, nullptr);
  const aom_bit_depth_t kBitDepths[] = { AOM_BITS_8, AOM_BITS_10, AOM_BITS_12 };
  const int kQIndices[] = { 0, 128, 255 };

  for (aom_bit_depth_t bd : kBitDepths) {
    av1_build_quantizer(bd, 0, 0, 0, 0, 0, &qtab->quant, &qtab->dequant, 0);
    for (int q : kQIndices) {
      const int16_t *zbin = qtab->quant.y_zbin[q];
      const int16_t *round = qtab->quant.y_round[q];
      const int16_t *quant = qtab->quant.y_quant[q];
      const int16_t *quant_shift = qtab->quant.y_quant_shift[q];
      const int16_t *dequant = qtab->dequant.y_dequant_QTX[q];
      const int lim0 = INT16_MAX - AOMMAX(round[0], round[1]);
      const int lim_ac = INT16_MAX - round[1];
      const int small_nz =
          AOMMAX(static_cast<int>(zbin[0]), static_cast<int>(zbin[1])) + 5;

      // TX_4X4: all-zero, exact 16-bit limit, chunk-0 fallback, INT16_MIN/MAX.
      std::vector<tran_low_t> c16(16, 0);
      check_equal(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2, TX_4X4,
                  c16, zbin, round, quant, quant_shift, dequant);
      const tran_low_t kEdgeVals[] = { lim0,        -lim0,     lim0 + 1,
                                       -(lim0 + 1), INT16_MIN, INT16_MAX };
      for (tran_low_t val : kEdgeVals) {
        std::fill(c16.begin(), c16.end(), 0);
        c16[0] = val;
        c16[7] = -small_nz;
        c16[15] = small_nz;
        check_equal(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
                    TX_4X4, c16, zbin, round, quant, quant_shift, dequant);
      }

      // TX_4X8 (n_coeffs == 32): exact AC 16-bit limit and mid-block fallback.
      const tran_low_t kAcVals[] = { lim_ac,        -lim_ac,   lim_ac + 1,
                                     -(lim_ac + 1), INT16_MIN, INT16_MAX };
      for (tran_low_t val : kAcVals) {
        std::vector<tran_low_t> c32(32, 0);
        c32[0] = -small_nz;
        c32[15] = small_nz;
        c32[16] = val;
        c32[31] = -small_nz;
        check_equal(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
                    TX_4X8, c32, zbin, round, quant, quant_shift, dequant);
      }

      // TX_16X16: mid-block fallback preserving incoming EOB (iscan[idx0] >
      // iscan[idx1]) and extending incoming EOB.
      const SCAN_ORDER *const sc16 = get_default_scan(TX_16X16, DCT_DCT);
      int idx0 = 0;
      for (int i = 1; i < 16; ++i) {
        if (sc16->iscan[i] > sc16->iscan[idx0]) idx0 = i;
      }
      int idx1 = 16;
      for (int i = 16; i < 32; ++i) {
        if (sc16->iscan[i] < sc16->iscan[idx0]) {
          idx1 = i;
          break;
        }
      }
      ASSERT_GT(sc16->iscan[idx0], sc16->iscan[idx1]);
      for (tran_low_t val : { static_cast<tran_low_t>(lim_ac + 1),
                              static_cast<tran_low_t>(-(lim_ac + 1)),
                              static_cast<tran_low_t>(INT16_MIN) }) {
        std::vector<tran_low_t> c256(256, 0);
        c256[idx0] = -small_nz;
        c256[idx1] = val;
        check_equal(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
                    TX_16X16, c256, zbin, round, quant, quant_shift, dequant);

        std::fill(c256.begin(), c256.end(), 0);
        c256[0] = small_nz;
        c256[16] = val;
        c256[48] = -val;
        check_equal(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2,
                    TX_16X16, c256, zbin, round, quant, quant_shift, dequant);
      }

      // Signed mixed inputs for 32x32 and 64x64 (log_scale 1 and 2).
      const int max_mag = (1 << (7 + bd)) - 1;
      std::vector<tran_low_t> c1024(1024, 0);
      c1024[0] = -max_mag;
      c1024[1] = small_nz;
      c1024[15] = -small_nz;
      c1024[32] = INT16_MIN;
      c1024[255] = max_mag;
      c1024[1023] = -small_nz;
      check_equal(&aom_highbd_quantize_b_32x32_c,
                  &aom_highbd_quantize_b_32x32_avx2, TX_32X32, c1024, zbin,
                  round, quant, quant_shift, dequant);
      check_equal(&aom_highbd_quantize_b_64x64_c,
                  &aom_highbd_quantize_b_64x64_avx2, TX_64X64, c1024, zbin,
                  round, quant, quant_shift, dequant);
    }
  }

  // Synthetic can_use_16 == false fallback cases.
  const int16_t kZbinPos[2] = { 4, 4 };
  const int16_t kZbinZero[2] = { 0, 0 };
  const int16_t kRoundPos[2] = { 2, 2 };
  const int16_t kQuantGt1[2] = { 2, 2 };
  const int16_t kQuantZero[2] = { 0, 0 };
  const int16_t kShiftMid[2] = { 16384, 16384 };
  const int16_t kDequantSmall[2] = { 8, 8 };
  const int16_t kDequantBig[2] = { 1000, 1000 };
  std::vector<tran_low_t> c_syn(16, 10);
  c_syn[0] = -25;
  c_syn[15] = 40;
  check_equal(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2, TX_4X4,
              c_syn, kZbinPos, kRoundPos, kQuantGt1, kShiftMid, kDequantSmall);
  check_equal(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2, TX_4X4,
              c_syn, kZbinZero, kRoundPos, kQuantZero, kShiftMid,
              kDequantSmall);
  check_equal(&aom_highbd_quantize_b_c, &aom_highbd_quantize_b_avx2, TX_4X4,
              c_syn, kZbinPos, kRoundPos, kQuantZero, kShiftMid, kDequantBig);

  aom_free(qtab);
}
#endif  // HAVE_AVX2 && CONFIG_AV1_HIGHBITDEPTH

}  // namespace
