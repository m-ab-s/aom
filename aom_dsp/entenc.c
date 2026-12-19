/*
 * Copyright (c) 2001-2016, Alliance for Open Media. All rights reserved.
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
#include <stdlib.h>
#include <string.h>

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/entenc.h"
#include "aom_dsp/prob.h"
#include "aom_ports/bitops.h"
#include "aom_util/endian_inl.h"

/*A range encoder.
  See entdec.c and the references for implementation details \cite{Mar79,MNW98}.

  @INPROCEEDINGS{Mar79,
   author="Martin, G.N.N.",
   title="Range encoding: an algorithm for removing redundancy from a digitised
    message",
   booktitle="Video \& Data Recording Conference",
   year=1979,
   address="Southampton",
   month=Jul,
   URL="http://www.compressconsult.com/rangecoder/rngcod.pdf.gz"
  }
  @ARTICLE{MNW98,
   author="Alistair Moffat and Radford Neal and Ian H. Witten",
   title="Arithmetic Coding Revisited",
   journal="{ACM} Transactions on Information Systems",
   year=1998,
   volume=16,
   number=3,
   pages="256--294",
   month=Jul,
   URL="http://researchcommons.waikato.ac.nz/bitstream/handle/10289/78/content.pdf"
  }*/

static inline od_ec_enc_window od_ec_enc_flush_emit(od_ec_enc *enc,
                                                    unsigned char *out,
                                                    uint32_t offs,
                                                    od_ec_enc_window low, int c,
                                                    int s) {
  assert(s >= 40 && s < 56);
  assert((uint64_t)offs + 8 <= enc->storage);
  // Need to add 1 byte here since enc->cnt always counts 1 byte less
  // (enc->cnt = -9) to ensure correct operation
  const uint32_t num_bytes_ready = ((uint32_t)s >> 3) + 1u;
  const uint32_t nbits_ready = num_bytes_ready << 3;

  // Update "c" to contain the number of non-ready bits in "low". Since "low"
  // has 64-bit capacity, we need to add the (64 - 40) cushion bits and take
  // off the number of ready bits.
  c += 24 - (int)nbits_ready;
  assert(c > 0 && c < 64);

  // Prepare "output" and update "low"
  const uint64_t output = low >> c;
  low = low & (((uint64_t)1 << c) - 1);

  const int carry = (int)((output >> nbits_ready) & 1u);
#if defined(WORDS_BIGENDIAN)
  const uint64_t reg = output << (64u - nbits_ready);
#else
  // Right-shift BSwap64(output) so bits >= nbits_ready drop without masking.
  const uint64_t reg = BSwap64(output) >> (64u - nbits_ready);
#endif
  memcpy(&out[offs], &reg, 8);
  enc->offs = offs + num_bytes_ready;
  if (carry) {
    assert(offs > 0);
    propagate_carry_bwd(out, offs - 1);
  }
  return low;
}

// Out of line so od_ec_enc_flush() avoids realloc spills on the common path.
static AOM_NOINLINE od_ec_enc_window od_ec_enc_flush_grow(od_ec_enc *enc,
                                                          od_ec_enc_window low,
                                                          int c, int s) {
  const uint64_t needed = (uint64_t)enc->offs + 8;
  uint64_t new_storage = 2 * (uint64_t)enc->storage + 8;
  if (new_storage > UINT32_MAX) new_storage = UINT32_MAX;
  if (new_storage < needed) {
    enc->error = -1;
    return low;
  }
  const uint32_t storage = (uint32_t)new_storage;
  unsigned char *const out =
      (unsigned char *)realloc(enc->buf, sizeof(*out) * storage);
  if (out == NULL) {
    enc->error = -1;
    return low;
  }
  enc->buf = out;
  enc->storage = storage;
  return od_ec_enc_flush_emit(enc, out, enc->offs, low, c, s);
}

/*Writes the bytes of low that are ready to the output buffer.
  od_ec_enc_normalize_state(), od_ec_enc_normalize_flush(), and
   od_ec_enc_bits_fp_flush() call this when s, the number of bits of data in
   low after the normalization shift, reaches 40.
  We flush every time "low" cannot safely and efficiently accommodate any
   more data. Overall, c must not exceed 63 at the time of byte flush out. To
   facilitate this, "s" cannot exceed 56-bits because we have to keep 1 byte
   for carry. Also, we need to subtract 16 because we want to keep room for
   the next symbol worth "d"-bits (max 15). An alternate condition would be if
   (e < d), where e = number of leading zeros in "low", indicating there is
   not enough rooom to accommodate "rng" worth of "d"-bits in "low". However,
   this approach needs additional computations: (i) compute "e", (ii) push
   the leading 0x00's as a special case.
  It is kept out of line, so the common path of the callers stays small.
  low: The new value of low, before the normalization shift.
  c: The number of bits of data in low before the symbol.
  s: c plus the normalization shift.
  Return: low without the bits that were written out.*/
AOM_NOINLINE od_ec_enc_window od_ec_enc_flush(od_ec_enc *enc,
                                              od_ec_enc_window low, int c,
                                              int s) {
  /*After an error the buffer may be too small, so write nothing more.*/
  if (UNLIKELY(enc->error)) return low;
  unsigned char *const out = enc->buf;
  const uint32_t storage = enc->storage;
  const uint32_t offs = enc->offs;
  if (UNLIKELY((uint64_t)offs + 8 > storage)) {
    return od_ec_enc_flush_grow(enc, low, c, s);
  }
  return od_ec_enc_flush_emit(enc, out, offs, low, c, s);
}

#if !OD_MEASURE_EC_OVERHEAD
// Out of line so od_ec_encode_{bool,cdf}_q15() stay leaf functions with no
// stack frame (no prologue/epilogue spills) on the common non-flushing path;
// the cold s >= 40 flush is a tail call on 64-bit ABIs.
static AOM_NOINLINE void od_ec_enc_normalize_flush(od_ec_enc *enc,
                                                   od_ec_enc_window low,
                                                   unsigned rng, int d) {
  const int c = enc->cnt;
  const int s = c + d;
  low = od_ec_enc_flush(enc, low, c, s);
  enc->low = low << d;
  enc->rng = (uint16_t)(rng << d);
  /*The flush leaves s - 8 * ((s >> 3) + 1) bits.*/
  enc->cnt = (int16_t)((s & 7) - 8);
}
#endif  // !OD_MEASURE_EC_OVERHEAD

#if OD_EC_HAS_FP_BITS
/*Flushes ready bytes for od_ec_enc_bits_fp_state() when cnt + k reaches 40.
  Splits the k fixed-point bits into (k1 - 1) pre-flush bits, the bit b_fl that
  triggers od_ec_enc_flush(..., c=39, s=40), and the remaining k2 post-flush
  bits. Kept out of line so the common non-flushing path stays small.*/
AOM_NOINLINE od_ec_enc_window od_ec_enc_bits_fp_flush(od_ec_enc *enc,
                                                      od_ec_enc_window low,
                                                      unsigned rng, int cnt,
                                                      uint32_t bits, int k) {
  assert((rng & 0xFFu) == 8u && rng >= 32768u && rng <= 65535u);
  assert(cnt >= -9 && cnt < 40 && k >= 1 && k <= 32 && cnt + k >= 40);
  assert((uint64_t)bits < ((uint64_t)1 << k));
  if (UNLIKELY(enc->error)) return 0;
  const int k1 = 40 - cnt;
  const int k2 = k - k1;
  const uint64_t pre = (uint64_t)bits >> (k2 + 1);
  const int b_fl = (int)((bits >> k2) & 1u);
  const od_ec_enc_window l_pre =
      (low << (k1 - 1)) + (od_ec_enc_window)rng * pre;
  const unsigned rh = rng >> 1;
  const od_ec_enc_window l_fl =
      od_ec_enc_flush(enc, b_fl ? (l_pre + rh) : l_pre, 39, 40) << 1;
  if (UNLIKELY(enc->error)) return 0;
  const uint32_t rem = bits & (uint32_t)(((uint64_t)1 << k2) - 1u);
  return (l_fl << k2) + (od_ec_enc_window)rng * rem;
}
#endif  // OD_EC_HAS_FP_BITS

/*Initializes the encoder.
  size: The initial size of the buffer, in bytes.*/
void od_ec_enc_init(od_ec_enc *enc, uint32_t size) {
  od_ec_enc_reset(enc);
  enc->buf = (unsigned char *)malloc(sizeof(*enc->buf) * size);
  enc->storage = size;
  if (size > 0 && enc->buf == NULL) {
    enc->storage = 0;
    enc->error = -1;
  }
}

/*Reinitializes the encoder.*/
void od_ec_enc_reset(od_ec_enc *enc) {
  enc->offs = 0;
  enc->low = 0;
  enc->rng = 0x8000;
  /*This is initialized to -9 so that it crosses zero after we've accumulated
     one byte + one carry bit.*/
  enc->cnt = -9;
  enc->error = 0;
#if OD_MEASURE_EC_OVERHEAD
  enc->entropy = 0;
  enc->nb_symbols = 0;
#endif
}

/*Frees the buffers used by the encoder.*/
void od_ec_enc_clear(od_ec_enc *enc) { free(enc->buf); }

/*Encode a single binary value.
  val: The value to encode (0 or 1).
  f: The probability that the val is one, scaled by 32768.*/
void od_ec_encode_bool_q15(od_ec_enc *enc, int val, unsigned f) {
#if OD_MEASURE_EC_OVERHEAD
  od_ec_enc_state st = od_ec_enc_get_state(enc);
  od_ec_encode_bool_q15_state(enc, &st, val, f);
  od_ec_enc_set_state(enc, &st);
#else   // !OD_MEASURE_EC_OVERHEAD
  // Keeps the non-flushing fast path a leaf function with no stack frame; the
  // flush is a tail call on 64-bit ABIs. Mirrors od_ec_encode_bool_q15_state()
  // directly on enc (checked by EC_TEST.state_functions_match).
  od_ec_enc_window l = enc->low;
  unsigned r = enc->rng;
  assert(0 < f);
  assert(f < 32768U);
  assert(32768U <= r);
  unsigned v =
      ((r >> 8) * (uint32_t)(f >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT));
  v += EC_MIN_PROB;
  if (val) l += r - v;
  r = val ? v : r - v;
  assert(r > 0 && r <= 65535U);
  const int d = 15 ^ get_msb(r);
  const int new_cnt = enc->cnt + d;
  if (UNLIKELY(new_cnt >= 40)) {
    od_ec_enc_normalize_flush(enc, l, r, d);
    return;
  }
  enc->low = l << d;
  enc->rng = (uint16_t)(r << d);
  enc->cnt = (int16_t)new_cnt;
#endif  // OD_MEASURE_EC_OVERHEAD
}

/*Encodes a symbol given a cumulative distribution function (CDF) table in Q15.
  s: The index of the symbol to encode.
  icdf: 32768 minus the CDF, such that symbol s falls in the range
         [s > 0 ? (32768 - icdf[s - 1]) : 0, 32768 - icdf[s]).
        The values must be monotonically decreasing, and icdf[nsyms - 1] must
         be 0.
  nsyms: The number of symbols in the alphabet.
         This should be at most 16.*/
void od_ec_encode_cdf_q15(od_ec_enc *enc, int s, const uint16_t *icdf,
                          int nsyms) {
#if OD_MEASURE_EC_OVERHEAD
  od_ec_enc_state st = od_ec_enc_get_state(enc);
  od_ec_encode_cdf_q15_state(enc, &st, s, icdf, nsyms);
  od_ec_enc_set_state(enc, &st);
#else   // !OD_MEASURE_EC_OVERHEAD
  // Keeps the non-flushing fast path a leaf function with no stack frame; the
  // flush is a tail call on 64-bit ABIs. Mirrors od_ec_encode_cdf_q15_state()
  // directly on enc (checked by EC_TEST.state_functions_match).
  const unsigned r = enc->rng;
  assert(s >= 0);
  assert(s < nsyms);
  assert(icdf[nsyms - 1] == OD_ICDF(CDF_PROB_TOP));
  assert(32768U <= r);
  assert(7 - EC_PROB_SHIFT >= 0);
  const int N = nsyms - 1;
  /*icdf[s - 1] for s > 0, and a valid entry to read for s == 0.*/
  const unsigned fl = icdf[s - (s > 0)];
  const unsigned fh = icdf[s];
  const unsigned r8 = r >> 8;
  const unsigned pu =
      r8 * (uint32_t)(fl >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT);
  const unsigned pv =
      r8 * (uint32_t)(fh >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT);
  /*s spans [u, v) below rng, with u = pu + EC_MIN_PROB * (N - s + 1) and
     v = pv + EC_MIN_PROB * (N - s). um is u without their common term. For
     s == 0 (or fl == CDF_PROB_TOP) u is rng, so low stays as it is. Doing
     the select first keeps the chain from rng to the new rng short.*/
  const unsigned rk = r - EC_MIN_PROB * (N - s);
  const unsigned um = (s > 0 && fl < CDF_PROB_TOP) ? pu + EC_MIN_PROB : rk;
  const od_ec_enc_window l = enc->low + (rk - um);
  const unsigned new_rng = um - pv;
  assert(new_rng > 0 && new_rng <= 65535U);
  const int d = 15 ^ get_msb(new_rng);
  const int new_cnt = enc->cnt + d;
  if (UNLIKELY(new_cnt >= 40)) {
    od_ec_enc_normalize_flush(enc, l, new_rng, d);
    return;
  }
  enc->low = l << d;
  enc->rng = (uint16_t)(new_rng << d);
  enc->cnt = (int16_t)new_cnt;
#endif  // OD_MEASURE_EC_OVERHEAD
}

#if OD_MEASURE_EC_OVERHEAD
#include <stdio.h>
#endif

/*Indicates that there are no more symbols to encode.
  All remaining output bytes are flushed to the output buffer.
  od_ec_enc_reset() should be called before using the encoder again.
  bytes: Returns the size of the encoded data in the returned buffer.
  Return: A pointer to the start of the final buffer, or NULL if there was an
           encoding error.*/
unsigned char *od_ec_enc_done(od_ec_enc *enc, uint32_t *nbytes) {
  unsigned char *out;
  uint32_t storage;
  uint32_t offs;
  od_ec_enc_window m;
  od_ec_enc_window e;
  od_ec_enc_window l;
  int c;
  int s;
  if (enc->error) return NULL;
#if OD_MEASURE_EC_OVERHEAD
  {
    uint32_t tell;
    /* Don't count the 1 bit we lose to raw bits as overhead. */
    tell = od_ec_enc_tell(enc) - 1;
    fprintf(stderr, "overhead: %f%%\n",
            100 * (tell - enc->entropy) / enc->entropy);
    fprintf(stderr, "efficiency: %f bits/symbol\n",
            (double)tell / enc->nb_symbols);
  }
#endif

  l = enc->low;
  c = enc->cnt;
  s = 10;
  m = 0x3FFF;
  e = ((l + m) & ~m) | (m + 1);
  s += c;
  offs = enc->offs;

  /*Make sure there's enough room for the entropy-coded bits.*/
  out = enc->buf;
  storage = enc->storage;
  const int s_bits = (s + 7) >> 3;
  int b = OD_MAXI(s_bits, 0);
  if (offs + b > storage) {
    storage = offs + b;
    out = (unsigned char *)realloc(out, sizeof(*out) * storage);
    if (out == NULL) {
      enc->error = -1;
      return NULL;
    }
    enc->buf = out;
    enc->storage = storage;
  }

  /*We output the minimum number of bits that ensures that the symbols encoded
     thus far will be decoded correctly regardless of the bits that follow.*/
  if (s > 0) {
    uint64_t n;
    n = ((uint64_t)1 << (c + 16)) - 1;
    do {
      assert(offs < storage);
      uint16_t val = (uint16_t)(e >> (c + 16));
      out[offs] = (unsigned char)(val & 0x00FF);
      if (val & 0x0100) {
        assert(offs > 0);
        propagate_carry_bwd(out, offs - 1);
      }
      offs++;

      e &= n;
      s -= 8;
      c -= 8;
      n >>= 8;
    } while (s > 0);
  }
  *nbytes = offs;

  return out;
}

/*Returns the number of bits "used" by the encoded symbols so far.
  This same number can be computed in either the encoder or the decoder, and is
   suitable for making coding decisions.
  Warning: The value returned by this function can decrease compared to an
   earlier call, even after encoding more data, if there is an encoding error
   (i.e., a failure to allocate enough space for the output buffer).
  Return: The number of bits.
          This will always be slightly larger than the exact value (e.g., all
           rounding error is in the positive direction).*/
int od_ec_enc_tell(const od_ec_enc *enc) {
  /*The 10 here counteracts the offset of -9 baked into cnt, and adds 1 extra
     bit, which we reserve for terminating the stream.*/
  return (enc->cnt + 10) + enc->offs * 8;
}

/*Returns the number of bits "used" by the encoded symbols so far.
  This same number can be computed in either the encoder or the decoder, and is
   suitable for making coding decisions.
  Warning: The value returned by this function can decrease compared to an
   earlier call, even after encoding more data, if there is an encoding error
   (i.e., a failure to allocate enough space for the output buffer).
  Return: The number of bits scaled by 2**OD_BITRES.
          This will always be slightly larger than the exact value (e.g., all
           rounding error is in the positive direction).*/
uint32_t od_ec_enc_tell_frac(const od_ec_enc *enc) {
  return od_ec_tell_frac(od_ec_enc_tell(enc), enc->rng);
}
