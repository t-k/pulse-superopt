"""Domain-specific SIMD/SWAR kernels (`memchr2/3`, 8-digit SWAR parse, Base64, UTF-8).

Provides canonical portable C11 reference specs and target-specialized candidates
(AArch64 NEON / x86-64 SSE2/AVX2/AVX-512 / SWAR) for high-value parser/codec workloads
that compete directly against `simdutf`, `simdjson`, and `memchr`.
"""

from __future__ import annotations

BASE64_VALID_BYTES: frozenset[int] = frozenset(
    list(range(ord("A"), ord("Z") + 1))
    + list(range(ord("a"), ord("z") + 1))
    + list(range(ord("0"), ord("9") + 1))
    + [ord("+"), ord("/")]
)

BASE64_INVALID_BYTES: frozenset[int] = frozenset(range(256)) - BASE64_VALID_BYTES
NON_DIGIT_BYTES: frozenset[int] = frozenset(range(256)) - frozenset(range(ord("0"), ord("9") + 1))


def render_swar_parse_8digits_c(fn_name: str = "pulse_opt_cand") -> str:
    """Render `simdjson`-style branchless SWAR 8-digit ASCII -> uint64_t parser (little-endian).

    Precondition: caller must validate all 8 bytes are in `'0'..'9'` (e.g. via `render_swar_is_8digits_c`).
    """
    return (
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        "#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__\n"
        '#error "render_swar_parse_8digits_c requires little-endian byte order"\n'
        "#endif\n"
        f"static inline uint64_t {fn_name}(const uint8_t *p) {{\n"
        "  uint64_t val = 0;\n"
        "  memcpy(&val, p, 8U);\n"
        "  val = (val & 0x0F0F0F0F0F0F0F0FULL);\n"
        "  val = ((val & 0x00FF00FF00FF00FFULL) * 10ULL) + ((val >> 8U) & 0x00FF00FF00FF00FFULL);\n"
        "  val = ((val & 0x0000FFFF0000FFFFULL) * 100ULL) + ((val >> 16U) & 0x0000FFFF0000FFFFULL);\n"
        "  val = ((val & 0x00000000FFFFFFFFULL) * 10000ULL) + ((val >> 32U) & 0x00000000FFFFFFFFULL);\n"
        "  return val;\n"
        "}\n"
    )


def render_swar_is_8digits_c(fn_name: str = "pulse_opt_cand") -> str:
    """Render branchless SWAR 8-byte ASCII digit check (`1` iff all 8 bytes in `'0'..'9'`)."""
    return (
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
        "  uint64_t v = 0;\n"
        "  memcpy(&v, p, 8U);\n"
        "  uint64_t a = v + 0x4646464646464646ULL;\n"
        "  uint64_t b = v - 0x3030303030303030ULL;\n"
        "  return (((a | b) & 0x8080808080808080ULL) == 0ULL) ? 1U : 0U;\n"
        "}\n"
    )


def render_utf8_ascii16_swar_c(fn_name: str = "pulse_opt_cand") -> str:
    """Render 16B UTF-8 ASCII fast-path check via 64-bit SWAR (`1` iff all 16 bytes < 0x80)."""
    return (
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
        "  uint64_t lo = 0, hi = 0;\n"
        "  memcpy(&lo, p, 8U);\n"
        "  memcpy(&hi, p + 8U, 8U);\n"
        "  return (((lo | hi) & 0x8080808080808080ULL) == 0ULL) ? 1U : 0U;\n"
        "}\n"
    )


DOMAIN_BENCH_HEADER = """\
#pragma once
#include <stddef.h>
#include <stdint.h>

/* 1. memchr2 (16B): find first '\\r' or '\\n' (returns 0..15, or 16 if absent) */
static inline uint32_t scalar_memchr2_16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    if (p[i] == (uint8_t)'\\r' || p[i] == (uint8_t)'\\n') return i;
  }
  return 16U;
}

/* 2. memchr3 (16B): find first '"', '\\\\', or '\\n' (returns 0..15, or 16 if absent) */
static inline uint32_t scalar_memchr3_16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = p[i];
    if (c == (uint8_t)'"' || c == (uint8_t)'\\\\' || c == (uint8_t)'\\n') return i;
  }
  return 16U;
}

/* 3. ASCII digit run (16B): find first non-digit (returns 0..15, or 16 if all 16 are '0'..'9') */
static inline uint32_t scalar_first_non_digit16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    if (p[i] < (uint8_t)'0' || p[i] > (uint8_t)'9') return i;
  }
  return 16U;
}

/* 4. Base64 alphabet validation (16B): returns 1 if any byte is NOT in [A-Za-z0-9+/], else 0 */
static inline uint32_t scalar_any_non_base64_16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = p[i];
    int ok = ((c >= (uint8_t)'A' && c <= (uint8_t)'Z') ||
              (c >= (uint8_t)'a' && c <= (uint8_t)'z') ||
              (c >= (uint8_t)'0' && c <= (uint8_t)'9') ||
              c == (uint8_t)'+' || c == (uint8_t)'/');
    if (!ok) return 1U;
  }
  return 0U;
}

/* 5. UTF-8 continuation/non-ASCII check (16B): returns 1 if any byte >= 0x80 */
static inline uint32_t scalar_utf8_needs_multibyte16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}

/* 6. 8-digit ASCII -> uint64_t integer parser (valid when all 8 bytes in '0'..'9') */
static inline uint64_t scalar_parse_8digits_u64(const uint8_t *p) {
  uint64_t acc = 0ULL;
  for (unsigned i = 0U; i < 8U; i++) {
    acc = acc * 10ULL + (uint64_t)(p[i] - (uint8_t)'0');
  }
  return acc;
}
"""
