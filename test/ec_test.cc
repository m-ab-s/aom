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

#include <cstdint>

#include "gtest/gtest.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

#include "aom_dsp/entenc.h"
#include "aom_dsp/entdec.h"

TEST(EC_TEST, random_ec_test) {
  od_ec_enc enc;
  od_ec_dec dec;
  int sz;
  int i;
  int ret;
  unsigned int seed;
  unsigned char *ptr;
  uint32_t ptr_sz;
  char *seed_str;
  ret = 0;
  seed_str = getenv("EC_TEST_SEED");
  if (seed_str) {
    seed = atoi(seed_str);
  } else {
    seed = 0xdaa1a;
  }
  srand(seed);
  od_ec_enc_init(&enc, 1);
  /*Test compatibility between multiple different encode/decode routines.*/
  for (i = 0; i < 409600; i++) {
    int j;
    sz = rand() / ((RAND_MAX >> (rand() % 9U)) + 1U);
    std::unique_ptr<unsigned[]> fz(new (std::nothrow) unsigned[sz]);
    ASSERT_NE(fz, nullptr);
    std::unique_ptr<unsigned[]> fts(new (std::nothrow) unsigned[sz]);
    ASSERT_NE(fts, nullptr);
    std::unique_ptr<unsigned[]> data(new (std::nothrow) unsigned[sz]);
    ASSERT_NE(data, nullptr);
    std::unique_ptr<unsigned[]> tell(new (std::nothrow) unsigned[sz + 1]);
    ASSERT_NE(tell, nullptr);
    std::unique_ptr<unsigned[]> enc_method(new (std::nothrow) unsigned[sz]);
    ASSERT_NE(enc_method, nullptr);
    od_ec_enc_reset(&enc);
    tell[0] = od_ec_enc_tell_frac(&enc);
    for (j = 0; j < sz; j++) {
      data[j] = rand() / ((RAND_MAX >> 1) + 1);

      fts[j] = CDF_PROB_BITS;
      fz[j] = (rand() % (CDF_PROB_TOP - 2)) >> (CDF_PROB_BITS - fts[j]);
      fz[j] = OD_MAXI(fz[j], 1);
      enc_method[j] = 3 + (rand() & 1);
      switch (enc_method[j]) {
        case 3: {
          od_ec_encode_bool_q15(&enc, data[j],
                                OD_ICDF(fz[j] << (CDF_PROB_BITS - fts[j])));
          break;
        }
        case 4: {
          uint16_t cdf[2];
          cdf[0] = OD_ICDF(fz[j]);
          cdf[1] = OD_ICDF(1U << fts[j]);
          od_ec_encode_cdf_q15(&enc, data[j], cdf, 2);
          break;
        }
      }

      tell[j + 1] = od_ec_enc_tell_frac(&enc);
    }
    ptr = od_ec_enc_done(&enc, &ptr_sz);
    ASSERT_NE(ptr, nullptr);
    EXPECT_GE(((od_ec_enc_tell(&enc) + 7U) >> 3), ptr_sz)
        << "od_ec_enc_tell() lied: "
           "there's "
        << ptr_sz << " bytes instead of " << ((od_ec_enc_tell(&enc) + 7) >> 3)
        << " (Random seed: " << seed << ")\n";
    od_ec_dec_init(&dec, ptr, ptr_sz);
    EXPECT_EQ(od_ec_dec_tell_frac(&dec), tell[0])
        << "od_ec_dec_tell() mismatch between encoder and decoder "
           "at symbol 0: "
        << (unsigned)od_ec_dec_tell_frac(&dec) << " instead of " << tell[0]
        << " (Random seed: " << seed << ").\n";
    for (j = 0; j < sz; j++) {
      int dec_method;
      unsigned int sym = data[j] + 1;  // Initialize sym to an invalid value.

      dec_method = 3 + (rand() & 1);

      switch (dec_method) {
        case 3: {
          sym = od_ec_decode_bool_q15(
              &dec, OD_ICDF(fz[j] << (CDF_PROB_BITS - fts[j])));
          break;
        }
        case 4: {
          uint16_t cdf[2];
          cdf[0] = OD_ICDF(fz[j]);
          cdf[1] = OD_ICDF(1U << fts[j]);
          sym = od_ec_decode_cdf_q15(&dec, cdf, 2);
          break;
        }
      }

      EXPECT_EQ(sym, data[j])
          << "Decoded " << sym << " instead of " << data[j]
          << " with fz=" << fz[j] << " and ftb=" << fts[j] << "at position "
          << j << " of " << sz << " (Random seed: " << seed << ").\n"
          << "Encoding method: " << enc_method[j]
          << " decoding method: " << dec_method << "\n";
      EXPECT_EQ(od_ec_dec_tell_frac(&dec), tell[j + 1])
          << "od_ec_dec_tell() mismatch between encoder and "
             "decoder at symbol "
          << j + 1 << ": " << (unsigned)od_ec_dec_tell_frac(&dec)
          << " instead of " << tell[j + 1] << " (Random seed: " << seed
          << ").\n";
    }
  }
  od_ec_enc_reset(&enc);
  od_ec_encode_bool_q15(&enc, 0, OD_ICDF(16384));
  od_ec_encode_bool_q15(&enc, 0, OD_ICDF(16384));
  od_ec_encode_bool_q15(&enc, 0, OD_ICDF(16384));
  od_ec_encode_bool_q15(&enc, 0, OD_ICDF(16384));
  od_ec_encode_bool_q15(&enc, 0, OD_ICDF(24576));
  od_ec_enc_reset(&enc);
  od_ec_encode_bool_q15(&enc, 0, OD_ICDF(16384));
  od_ec_encode_bool_q15(&enc, 0, OD_ICDF(16384));
  od_ec_encode_bool_q15(&enc, 1, OD_ICDF(32256));
  od_ec_encode_bool_q15(&enc, 0, OD_ICDF(24576));
  ptr = od_ec_enc_done(&enc, &ptr_sz);
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(ptr_sz, 2u);
  EXPECT_EQ(ptr[0], 63);
  od_ec_enc_clear(&enc);
  EXPECT_EQ(ret, 0);
}

// The od_ec_encode_*_state() functions keep the coder state in a local copy.
// They must write the same bytes as the plain functions, also when the output
// buffer has to grow.
TEST(EC_TEST, state_functions_match) {
  const unsigned int seed = 0xdaa1b;
  srand(seed);
  od_ec_enc enc_a;
  od_ec_enc enc_b;
  od_ec_enc_init(&enc_a, 1);
  od_ec_enc_init(&enc_b, 1);
  for (int i = 0; i < 400; i++) {
    od_ec_enc_reset(&enc_a);
    od_ec_enc_reset(&enc_b);
    od_ec_enc_state st = od_ec_enc_get_state(&enc_b);
    const int sz = rand() % 4000;
    for (int j = 0; j < sz; j++) {
      if (rand() % 3 == 0) {
        const int val = rand() & 1;
        const unsigned f = 1 + rand() % 32767;
        od_ec_encode_bool_q15(&enc_a, val, f);
        od_ec_encode_bool_q15_state(&enc_b, &st, val, f);
      } else {
        // A random CDF of 2 to 16 symbols. Sometimes the first symbols have
        // a zero probability, so icdf[s - 1] can be CDF_PROB_TOP.
        const int nsyms = 2 + rand() % 15;
        const int zeros = rand() % 8 == 0 ? rand() % nsyms : 0;
        uint16_t icdf[16];
        int prev = 0;
        for (int k = 0; k < nsyms - 1; k++) {
          if (k >= zeros) {
            prev += 1 + rand() % (CDF_PROB_TOP - prev - (nsyms - 1 - k));
          }
          icdf[k] = OD_ICDF(prev);
        }
        icdf[nsyms - 1] = OD_ICDF(CDF_PROB_TOP);
        const int s = zeros + rand() % (nsyms - zeros);
        od_ec_encode_cdf_q15(&enc_a, s, icdf, nsyms);
        od_ec_encode_cdf_q15_state(&enc_b, &st, s, icdf, nsyms);
      }
      if (rand() % 64 == 0) {
        od_ec_enc_set_state(&enc_b, &st);
        ASSERT_EQ(od_ec_enc_tell_frac(&enc_a), od_ec_enc_tell_frac(&enc_b))
            << "symbol " << j << " (Random seed: " << seed << ")";
        st = od_ec_enc_get_state(&enc_b);
      }
    }
    od_ec_enc_set_state(&enc_b, &st);
    uint32_t sz_a;
    uint32_t sz_b;
    unsigned char *ptr_a = od_ec_enc_done(&enc_a, &sz_a);
    unsigned char *ptr_b = od_ec_enc_done(&enc_b, &sz_b);
    ASSERT_NE(ptr_a, nullptr);
    ASSERT_NE(ptr_b, nullptr);
    ASSERT_EQ(sz_a, sz_b) << "(Random seed: " << seed << ")";
    EXPECT_EQ(memcmp(ptr_a, ptr_b, sz_a), 0) << "(Random seed: " << seed << ")";
  }
  od_ec_enc_clear(&enc_a);
  od_ec_enc_clear(&enc_b);
}

TEST(EC_TEST, flush_grow_uint32_max_overflow) {
  od_ec_enc enc;
  od_ec_enc_init(&enc, 16);
  enc.storage = UINT32_MAX;
  enc.offs = UINT32_MAX - 7;
  enc.low = (od_ec_enc_window)1 << 40;
  enc.rng = 32768U;
  enc.cnt = 40;
  const od_ec_enc_window ret = od_ec_enc_flush(&enc, enc.low, 40, 40);
  EXPECT_EQ(ret, enc.low);
  EXPECT_EQ(enc.error, -1);
  EXPECT_EQ(enc.offs, UINT32_MAX - 7);
  EXPECT_EQ(enc.storage, UINT32_MAX);
  od_ec_enc_clear(&enc);
}
