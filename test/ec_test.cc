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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "gtest/gtest.h"

#include "aom_dsp/bitwriter.h"
#include "aom_dsp/entenc.h"
#include "aom_dsp/entdec.h"
#include "aom_ports/bitops.h"
#include "test/acm_random.h"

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

#if OD_EC_HAS_FP_BITS
TEST(EC_TEST, FixedPointBatchMatchesBitState) {
  struct ScopedOdEcEnc {
    od_ec_enc enc;
    explicit ScopedOdEcEnc(uint32_t size) { od_ec_enc_init(&enc, size); }
    ~ScopedOdEcEnc() { od_ec_enc_clear(&enc); }
  };
  ScopedOdEcEnc scoped_a(64);
  ScopedOdEcEnc scoped_b(64);
  od_ec_enc &enc_a = scoped_a.enc;
  od_ec_enc &enc_b = scoped_b.enc;

  auto check_equal_and_done = [&](const char *label) {
    ASSERT_EQ(enc_a.offs, enc_b.offs) << label;
    EXPECT_EQ(memcmp(enc_a.buf, enc_b.buf, enc_a.offs), 0) << label;
    EXPECT_EQ(od_ec_enc_tell_frac(&enc_a), od_ec_enc_tell_frac(&enc_b))
        << label;
    uint32_t sz_a = 0;
    uint32_t sz_b = 0;
    unsigned char *ptr_a = od_ec_enc_done(&enc_a, &sz_a);
    unsigned char *ptr_b = od_ec_enc_done(&enc_b, &sz_b);
    ASSERT_NE(ptr_a, nullptr) << label;
    ASSERT_NE(ptr_b, nullptr) << label;
    ASSERT_EQ(sz_a, sz_b) << label;
    EXPECT_EQ(memcmp(ptr_a, ptr_b, sz_a), 0) << label;
  };

  auto init_pair = [&](od_ec_enc_window low, unsigned rng, int cnt,
                       uint32_t offs, od_ec_enc_state *st_a,
                       od_ec_enc_state *st_b) {
    od_ec_enc_reset(&enc_a);
    od_ec_enc_reset(&enc_b);
    ASSERT_GE(enc_a.storage, offs + 8u);
    ASSERT_GE(enc_b.storage, offs + 8u);
    memset(enc_a.buf, 0, enc_a.storage);
    memset(enc_b.buf, 0, enc_b.storage);
    if (offs >= 4) {
      enc_a.buf[0] = enc_b.buf[0] = 0x12;
      enc_a.buf[1] = enc_b.buf[1] = 0xFF;
      enc_a.buf[2] = enc_b.buf[2] = 0xFF;
      enc_a.buf[3] = enc_b.buf[3] = 0xFF;
    }
    enc_a.offs = enc_b.offs = offs;
    st_a->low = st_b->low = low;
    st_a->rng = st_b->rng = rng;
    st_a->cnt = st_b->cnt = cnt;
  };

  auto assert_state_eq = [&](const od_ec_enc_state &st_a,
                             const od_ec_enc_state &st_b, const char *label) {
    EXPECT_EQ(st_a.low, st_b.low) << label;
    EXPECT_EQ(st_a.rng, st_b.rng) << label;
    EXPECT_EQ(st_a.cnt, st_b.cnt) << label;
    ASSERT_EQ(enc_a.offs, enc_b.offs) << label;
    EXPECT_EQ(memcmp(enc_a.buf, enc_b.buf, enc_a.offs), 0) << label;
  };

  libaom_test::ACMRandom rnd(libaom_test::ACMRandom::DeterministicSeed());
  auto next_rand32 = [&]() -> uint32_t {
    const uint32_t hi = static_cast<uint32_t>(rnd.Rand16());
    const uint32_t lo = static_cast<uint32_t>(rnd.Rand16());
    return (hi << 16) | lo;
  };

  // 1. Exhaustive cnt in [-8..39] x K in [1..32] (including cnt + K ==
  // 39, 40, 41) with carry-propagation low = all-1s and carry-bit set.
  // Note: initial cnt == -9 only occurs with rng == 0x8000 before the first
  // coded symbol, so any reachable fixed-point state has cnt >= -8.
  const unsigned kFpRngs[] = { 0x8008u, 0xCB08u, 0xFF08u };
  for (int cnt = -8; cnt <= 39; ++cnt) {
    for (int k = 1; k <= 32; ++k) {
      const uint32_t mask = static_cast<uint32_t>(((uint64_t)1 << k) - 1ULL);
      const uint32_t patterns[] = { 0u, mask, 0xAAAAAAAAu & mask,
                                    next_rand32() & mask };
      for (unsigned rng : kFpRngs) {
        for (uint32_t bits : patterns) {
          for (int mode = 0; mode < 3; ++mode) {
            od_ec_enc_window low = 0;
            if (mode == 0) {
              low = ((uint64_t)rng * 3ULL + 7ULL) &
                    (((uint64_t)1 << (cnt + 24)) - 1ULL);
            } else if (mode == 1) {
              low = ((uint64_t)1 << (cnt + 24)) - 1ULL;
            } else {
              low = (uint64_t)1 << (cnt + 24);
            }
            od_ec_enc_state st_a = {};
            od_ec_enc_state st_b = {};
            ASSERT_NO_FATAL_FAILURE(init_pair(low, rng, cnt, 4u, &st_a, &st_b));
            for (int j = k - 1; j >= 0; --j) {
              od_ec_encode_bool_q15_state(
                  &enc_a, &st_a, static_cast<int>((bits >> j) & 1u), 16384);
            }
            od_ec_enc_bits_fp_state(&enc_b, &st_b, bits, k);
            ASSERT_NO_FATAL_FAILURE(
                assert_state_eq(st_a, st_b, "cnt x K matrix"));
            od_ec_enc_set_state(&enc_a, &st_a);
            od_ec_enc_set_state(&enc_b, &st_b);
            ASSERT_NO_FATAL_FAILURE(
                check_equal_and_done("cnt x K matrix done"));
          }
        }
      }
    }
  }

  // 2. Non-fixed-point entry across all rng in [32768..65535].
  for (unsigned rng = 32768u; rng <= 65535u; ++rng) {
    const int cnt = static_cast<int>(rng % 48u) - 8;
    const od_ec_enc_window low =
        ((uint64_t)rng * 13ULL) & (((uint64_t)1 << (cnt + 24)) - 1ULL);
    const int k = static_cast<int>(rng % 32u) + 1;
    const uint32_t mask = static_cast<uint32_t>(((uint64_t)1 << k) - 1ULL);
    const uint32_t bits = next_rand32() & mask;
    od_ec_enc_state st_a = {};
    od_ec_enc_state st_b = {};
    ASSERT_NO_FATAL_FAILURE(init_pair(low, rng, cnt, 4u, &st_a, &st_b));
    for (int j = k - 1; j >= 0; --j) {
      od_ec_encode_bool_q15_state(&enc_a, &st_a,
                                  static_cast<int>((bits >> j) & 1u), 16384);
    }
    int rem = k;
    while (rem > 0 && (st_b.rng & 0xFFu) != 8u) {
      --rem;
      od_ec_encode_bool_q15_state(&enc_b, &st_b,
                                  static_cast<int>((bits >> rem) & 1u), 16384);
    }
    if (rem > 0) {
      const uint32_t rem_mask =
          static_cast<uint32_t>(((uint64_t)1 << rem) - 1ULL);
      od_ec_enc_bits_fp_state(&enc_b, &st_b, bits & rem_mask, rem);
    }
    ASSERT_NO_FATAL_FAILURE(
        assert_state_eq(st_a, st_b, "non-FP entry rng sweep"));
    od_ec_enc_set_state(&enc_a, &st_a);
    od_ec_enc_set_state(&enc_b, &st_b);
    ASSERT_NO_FATAL_FAILURE(
        check_equal_and_done("non-FP entry rng sweep done"));
  }

  // 3. Golomb lengths [1..32] from fixed-point and non-fixed-point rng/cnt.
  const unsigned kGolombRngs[] = { 0x8000u, 0x8001u, 0x8008u, 0xB307u,
                                   0xF9F7u, 0xFF08u, 0xFFFFu };
  for (int length = 1; length <= 32; ++length) {
    const unsigned int lo = 1u << (length - 1);
    const unsigned int hi =
        (length == 32) ? 0xFFFFFFFFu : ((1u << length) - 1u);
    const unsigned int span = hi - lo;
    const unsigned int mid = lo + (next_rand32() & span);
    const unsigned int xs[] = { lo, hi, mid };
    const int crit_cnts[] = {
      -8,
      0,
      std::max(-8, std::min(39, 40 - 2 * length)),
      std::max(-8, std::min(39, 41 - 2 * length)),
      38,
      39,
    };
    for (unsigned int x : xs) {
      const unsigned int level = x - 1u;
      for (unsigned rng : kGolombRngs) {
        for (int cnt : crit_cnts) {
          const od_ec_enc_window low = ((uint64_t)1 << (cnt + 24)) - 1ULL;
          od_ec_enc_state st_a = {};
          od_ec_enc_state st_b = {};
          ASSERT_NO_FATAL_FAILURE(init_pair(low, rng, cnt, 4u, &st_a, &st_b));
          for (int z = 0; z < length - 1; ++z) {
            od_ec_encode_bool_q15_state(&enc_a, &st_a, 0, 16384);
          }
          for (int j = length - 1; j >= 0; --j) {
            od_ec_encode_bool_q15_state(&enc_a, &st_a,
                                        static_cast<int>((x >> j) & 1u), 16384);
          }
          od_ec_enc_golomb_fp_state(&enc_b, &st_b, level);
          ASSERT_NO_FATAL_FAILURE(
              assert_state_eq(st_a, st_b, "Golomb [1..32]"));
          od_ec_enc_set_state(&enc_a, &st_a);
          od_ec_enc_set_state(&enc_b, &st_b);
          ASSERT_NO_FATAL_FAILURE(check_equal_and_done("Golomb [1..32] done"));
        }
      }
    }
  }

  // 4. End-to-end aom_write_bit_state vs fixed-point batch + decode check.
  {
    constexpr int kBufSize = 4096;
    std::vector<uint8_t> buf_a(kBufSize);
    std::vector<uint8_t> buf_b(kBufSize);
    aom_writer wa, wb;
    aom_start_encode(&wa, buf_a.data(), buf_a.size());
    aom_start_encode(&wb, buf_b.data(), buf_b.size());
    od_ec_enc_state st_a = od_ec_enc_get_state(&wa.ec);
    od_ec_enc_state st_b = od_ec_enc_get_state(&wb.ec);

    // Non-50/50 prefix symbol followed by 400 all-1s (carry chain) + random
    // 32-bit sign batches and Golomb residuals.
    const uint16_t kCdf[3] = { OD_ICDF(11000), OD_ICDF(24000),
                               OD_ICDF(CDF_PROB_TOP) };
    od_ec_encode_cdf_q15_state(&wa.ec, &st_a, 1, kCdf, 3);
    od_ec_encode_cdf_q15_state(&wb.ec, &st_b, 1, kCdf, 3);

    std::vector<int> bits_stream;
    for (int j = 0; j < 400; ++j) bits_stream.push_back(1);
    for (int j = 0; j < 512; ++j) {
      bits_stream.push_back(static_cast<int>(rnd.Rand8() & 1u));
    }

    for (int b : bits_stream) {
      aom_write_bit_state(&wa, &st_a, b);
    }

    size_t idx = 0;
    while (idx < bits_stream.size() && (st_b.rng & 0xFFu) != 8u) {
      aom_write_bit_state(&wb, &st_b, bits_stream[idx++]);
    }
    while (idx < bits_stream.size()) {
      const int chunk =
          static_cast<int>(std::min<size_t>(32, bits_stream.size() - idx));
      uint32_t acc = 0;
      for (int c = 0; c < chunk; ++c) {
        acc = (acc << 1) | static_cast<uint32_t>(bits_stream[idx + c]);
      }
      od_ec_enc_bits_fp_state(&wb.ec, &st_b, acc, chunk);
      idx += static_cast<size_t>(chunk);
    }

    const unsigned int test_levels[] = { 0u, 1u, 17u, 255u, 65535u, 1000000u };
    for (unsigned int lvl : test_levels) {
      const unsigned int x = lvl + 1u;
      const int len = get_msb(x) + 1;
      for (int z = 0; z < len - 1; ++z) aom_write_bit_state(&wa, &st_a, 0);
      for (int j = len - 1; j >= 0; --j) {
        aom_write_bit_state(&wa, &st_a, static_cast<int>((x >> j) & 1u));
      }
      od_ec_enc_golomb_fp_state(&wb.ec, &st_b, lvl);
    }

    EXPECT_EQ(st_a.low, st_b.low);
    EXPECT_EQ(st_a.rng, st_b.rng);
    EXPECT_EQ(st_a.cnt, st_b.cnt);
    EXPECT_EQ(wa.ec.offs, wb.ec.offs);
    od_ec_enc_set_state(&wa.ec, &st_a);
    od_ec_enc_set_state(&wb.ec, &st_b);
    const int tell_a = aom_stop_encode(&wa);
    const int tell_b = aom_stop_encode(&wb);
    ASSERT_GE(tell_a, 0);
    ASSERT_EQ(tell_a, tell_b);
    ASSERT_EQ(wa.pos, wb.pos);
    EXPECT_EQ(memcmp(buf_a.data(), buf_b.data(), wa.pos), 0);

    od_ec_dec dec;
    od_ec_dec_init(&dec, buf_b.data(), wb.pos);
    EXPECT_EQ(od_ec_decode_cdf_q15(&dec, kCdf, 3), 1);
    for (size_t j = 0; j < bits_stream.size(); ++j) {
      ASSERT_EQ(od_ec_decode_bool_q15(&dec, 16384), bits_stream[j]) << j;
    }
    for (unsigned int lvl : test_levels) {
      int zeros = 0;
      while (od_ec_decode_bool_q15(&dec, 16384) == 0) ++zeros;
      unsigned int x = 1u;
      for (int j = 0; j < zeros; ++j) {
        x = (x << 1) |
            static_cast<unsigned int>(od_ec_decode_bool_q15(&dec, 16384));
      }
      EXPECT_EQ(x - 1u, lvl);
    }
  }
}
#endif  // OD_EC_HAS_FP_BITS
