/*
 * External OSS Challenge Kernels for pulse-superopt
 *
 * Each kernel below is a minimal, self-contained, visually audited extraction
 * of a hot byte-scanning predicate or loop from a pinned upstream commit:
 *
 * 1. DaveGamble/cJSON (MIT License)
 *    Commit: 6d9f2443ab071f86e5d9b43025a40929ec41c46c
 *    Source: cJSON.c (print_string_ptr L982-1004, parse_string L841-855)
 *
 * 2. h2o/picohttpparser (MIT License)
 *    Commit: dd573d8fa9264c646a400e96ce9f07dea6f156e4
 *    Source: picohttpparser.c (ADVANCE_TOKEN L79-102, get_token_to_eol L142-187)
 *
 * 3. simdjson/simdjson (Apache-2.0 License)
 *    Commit: f46c7b0dfd6dc76c6acbd40d6523c93d72808757
 *    Source: include/simdjson/arm64/stringparsing_defs.h (L31-47),
 *            include/simdjson/arm64/simd.h (L494-512)
 */

#ifndef PULSE_OPT_OSS_CHALLENGE_KERNELS_H
#define PULSE_OPT_OSS_CHALLENGE_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* =========================================================================
 * 1. DaveGamble/cJSON (6d9f2443) — JSON string escaping & string-end scans
 * ========================================================================= */

/* 1a. Fixed 16B predicate matching cJSON.c:print_string_ptr (L984-1002 & L1029):
 * returns 1 if any byte in p[0..15] requires JSON escaping (c < 32 || c == '"' || c == '\\'). */
static inline uint32_t cjson_needs_escape16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = p[i];
    if (c < 32U || c == (uint8_t)'"' || c == (uint8_t)'\\') {
      return 1U;
    }
  }
  return 0U;
}

/* 1b. Arbitrary-length bool span loop matching cJSON.c:print_string_ptr fast-path check:
 * returns true if any byte in p[0..len-1] requires JSON escaping (escape_characters > 0). */
static inline bool cjson_any_escape_span(const uint8_t *p, size_t len) {
  for (size_t i = 0U; i < len; i++) {
    uint8_t c = p[i];
    if (c < 32U || c == (uint8_t)'"' || c == (uint8_t)'\\') {
      return true;
    }
  }
  return false;
}

/* =========================================================================
 * 2. h2o/picohttpparser (dd573d8f) — HTTP header & request-line token scans
 * ========================================================================= */

#define POPT_PHR_IS_PRINTABLE_ASCII(c) ((unsigned char)((c) - 040u) < 0137u)

/* 2a. Exact 16B predicate matching picohttpparser.c:get_token_to_eol (L147-187):
 * returns 1 if any byte in p[0..15] is a control char other than HTAB (0x09) or is DEL (0x7f).
 * Note: picohttpparser only provides SSE4.2 (_mm_cmpestri); on ARM64 it runs an 8x-unrolled scalar loop. */
static inline uint32_t phr_eol_ctl16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = p[i];
    if (!POPT_PHR_IS_PRINTABLE_ASCII(c)) {
      if ((c < 0x20U && c != 0x09U) || c == 0x7fU) {
        return 1U;
      }
    }
  }
  return 0U;
}

/* 2b. Arbitrary-length bool span loop matching picohttpparser.c:get_token_to_eol:
 * returns true if any byte in p[0..len-1] is a control/DEL byte. */
static inline bool phr_any_eol_ctl_span(const uint8_t *p, size_t len) {
  for (size_t i = 0U; i < len; i++) {
    uint8_t c = p[i];
    if ((c < 0x20U && c != 0x09U) || c == 0x7fU) {
      return true;
    }
  }
  return false;
}

/* 2c. Exact 16B predicate matching picohttpparser.c:ADVANCE_TOKEN (L82-96):
 * returns 1 if any byte in p[0..15] is <= 0x20 (SP or control) or == 0x7f (DEL). */
static inline uint32_t phr_advance_token_stop16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = p[i];
    if (c <= 0x20U || c == 0x7fU) {
      return 1U;
    }
  }
  return 0U;
}

/* =========================================================================
 * 3. simdjson/simdjson (f46c7b0d) — Hand-written ARM64 NEON 32B string scan
 * ========================================================================= */

#if defined(__aarch64__)
#include <arm_neon.h>

/* 3a. Faithful C extraction of simdjson::arm64::backslash_and_quote::copy_and_find
 * (stringparsing_defs.h L35-46 + simd.h L494-512), returning 1 if any '\\' or '"'
 * appears in the 32-byte block p[0..31], else 0. */
static inline uint32_t simdjson_arm64_bs_or_quote32(const uint8_t *p) {
  uint8x16_t v0 = vld1q_u8(p);
  uint8x16_t v1 = vld1q_u8(p + 16);
  uint8x16_t bs = vdupq_n_u8((uint8_t)'\\');
  uint8x16_t qt = vdupq_n_u8((uint8_t)'"');
  uint8x16_t c0 = vceqq_u8(v0, bs);
  uint8x16_t c1 = vceqq_u8(v1, bs);
  uint8x16_t c2 = vceqq_u8(v0, qt);
  uint8x16_t c3 = vceqq_u8(v1, qt);
  static const uint8_t bit_mask_arr[16] = {
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
  };
  uint8x16_t bit_mask = vld1q_u8(bit_mask_arr);
  uint8x16_t sum0 = vpaddq_u8(vandq_u8(c0, bit_mask), vandq_u8(c1, bit_mask));
  uint8x16_t sum1 = vpaddq_u8(vandq_u8(c2, bit_mask), vandq_u8(c3, bit_mask));
  sum0 = vpaddq_u8(sum0, sum1);
  sum0 = vpaddq_u8(sum0, sum0);
  uint64_t bs_and_quote = vgetq_lane_u64(vreinterpretq_u64_u8(sum0), 0);
  return bs_and_quote != 0ULL ? 1U : 0U;
}

/* 3b. Faithful C extraction of simdjson::arm64::simd8<bool>::to_bitmask (simd.h L127-140)
 * on a 16-byte block checking '\\' or '"'. */
static inline uint32_t simdjson_arm64_bs_or_quote16(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t m = vorrq_u8(vceqq_u8(v, vdupq_n_u8((uint8_t)'\\')),
                          vceqq_u8(v, vdupq_n_u8((uint8_t)'"')));
  static const uint8_t bit_mask_arr[16] = {
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
  };
  uint8x16_t bit_mask = vld1q_u8(bit_mask_arr);
  uint8x16_t minput = vandq_u8(m, bit_mask);
  uint8x16_t tmp = vpaddq_u8(minput, minput);
  tmp = vpaddq_u8(tmp, tmp);
  tmp = vpaddq_u8(tmp, tmp);
  return vgetq_lane_u16(vreinterpretq_u16_u8(tmp), 0) != 0U ? 1U : 0U;
}
#endif

/* 3c. Scalar specification of simdjson::arm64::backslash_and_quote (32B):
 * returns 1 if any '\\' or '"' appears in p[0..31], else 0. */
static inline uint32_t simdjson_scalar_bs_or_quote32(const uint8_t *p) {
  for (uint32_t i = 0U; i < 32U; i++) {
    uint8_t c = p[i];
    if (c == (uint8_t)'\\' || c == (uint8_t)'"') {
      return 1U;
    }
  }
  return 0U;
}

#endif /* PULSE_OPT_OSS_CHALLENGE_KERNELS_H */
