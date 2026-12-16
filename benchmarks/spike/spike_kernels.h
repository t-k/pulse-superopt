#ifndef PULSE_OPT_SPIKE_KERNELS_H
#define PULSE_OPT_SPIKE_KERNELS_H

#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

/* =========================================================================
 * Baseline hand-written NEON 16-byte kernels (from fireemu-fstar / pulsetok)
 * ========================================================================= */

static inline uint32_t baseline_first_non_ascii16(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t msb = vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(0));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(msb), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(__builtin_ctzll(mask) >> 2);
}

static inline uint32_t baseline_first_zero_or_slash16(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t hits = vorrq_u8(vceqzq_u8(v), vceqq_u8(v, vdupq_n_u8(0x2FU)));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(__builtin_ctzll(mask) >> 2);
}

static inline uint32_t baseline_first_json_special16(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t ctrl = vcltq_u8(v, vdupq_n_u8(0x20U));
  uint8x16_t quot = vceqq_u8(v, vdupq_n_u8(0x22U));
  uint8x16_t bsls = vceqq_u8(v, vdupq_n_u8(0x5CU));
  uint8x16_t hits = vorrq_u8(ctrl, vorrq_u8(quot, bsls));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(__builtin_ctzll(mask) >> 2);
}

/* =========================================================================
 * Class U (Use-site fused predicates): LHS = hand-written kernel != 16U
 * ========================================================================= */

static inline uint32_t lhs_any_non_ascii16(const uint8_t *p) {
  return baseline_first_non_ascii16(p) != 16U ? 1U : 0U;
}

static inline uint32_t lhs_any_zero_or_slash16(const uint8_t *p) {
  return baseline_first_zero_or_slash16(p) != 16U ? 1U : 0U;
}

static inline uint32_t lhs_any_json_special16(const uint8_t *p) {
  return baseline_first_json_special16(p) != 16U ? 1U : 0U;
}

/* =========================================================================
 * Class S (Scalar reference with 16-byte window contract)
 * ========================================================================= */

static inline uint32_t lhs_scalar_any_non_ascii16(const uint8_t *p) {
  for (uint32_t i = 0; i < 16U; i++) {
    if (p[i] >= 0x80U) {
      return 1U;
    }
  }
  return 0U;
}

/* =========================================================================
 * Hand-written candidate RHS implementations for Pre-Phase 0 spike
 * ========================================================================= */

/* Candidate U1: pure GPR SWAR for any_non_ascii16 (no NEON->GPR transfer, no ctz) */
static inline uint32_t rhs_any_non_ascii16_swar(const uint8_t *p) {
  uint64_t a, b;
  memcpy(&a, p, 8);
  memcpy(&b, p + 8, 8);
  return (((a | b) & 0x8080808080808080ULL) != 0ULL) ? 1U : 0U;
}

/* Candidate U2: fused presence check for any_zero_or_slash16 (drops ctz/lsr/cmp16) */
static inline uint32_t rhs_any_zero_or_slash16_umaxv(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t hits = vorrq_u8(vceqzq_u8(v), vceqq_u8(v, vdupq_n_u8(0x2FU)));
  return vmaxvq_u32(vreinterpretq_u32_u8(hits)) != 0U ? 1U : 0U;
}

/* Candidate U3: fused presence check for any_json_special16 (drops ctz/lsr/cmp16) */
static inline uint32_t rhs_any_json_special16_umaxv(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t ctrl = vcltq_u8(v, vdupq_n_u8(0x20U));
  uint8x16_t quot = vceqq_u8(v, vdupq_n_u8(0x22U));
  uint8x16_t bsls = vceqq_u8(v, vdupq_n_u8(0x5CU));
  uint8x16_t hits = vorrq_u8(ctrl, vorrq_u8(quot, bsls));
  return vmaxvq_u32(vreinterpretq_u32_u8(hits)) != 0U ? 1U : 0U;
}

/* Alternative U3b: fused presence via uminv/shrn (avoid umaxv latency if higher) */
static inline uint32_t rhs_any_json_special16_shrn(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t ctrl = vcltq_u8(v, vdupq_n_u8(0x20U));
  uint8x16_t quot = vceqq_u8(v, vdupq_n_u8(0x22U));
  uint8x16_t bsls = vceqq_u8(v, vdupq_n_u8(0x5CU));
  uint8x16_t hits = vorrq_u8(ctrl, vorrq_u8(quot, bsls));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask != 0ULL ? 1U : 0U;
}

/* =========================================================================
 * Negative controls (buggy candidates that MUST be rejected by pair-checker)
 * ========================================================================= */

static inline uint32_t bad_any_non_ascii16_missing_byte15(const uint8_t *p) {
  uint64_t a, b;
  memcpy(&a, p, 8);
  memcpy(&b, p + 8, 8);
  return (((a | (b & 0x00FFFFFFFFFFFFFFULL)) & 0x8080808080808080ULL) != 0ULL) ? 1U : 0U;
}

static inline uint32_t bad_any_json_special16_wrong_bound(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t ctrl = vcleq_u8(v, vdupq_n_u8(0x20U)); /* BUG: includes space 0x20 */
  uint8x16_t quot = vceqq_u8(v, vdupq_n_u8(0x22U));
  uint8x16_t bsls = vceqq_u8(v, vdupq_n_u8(0x5CU));
  uint8x16_t hits = vorrq_u8(ctrl, vorrq_u8(quot, bsls));
  return vmaxvq_u32(vreinterpretq_u32_u8(hits)) != 0U ? 1U : 0U;
}

#endif
