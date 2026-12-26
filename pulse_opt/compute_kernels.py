"""Verified compute kernel library beyond byte scanning.

Covers three major compute domains, each with scalar reference (LHS),
hardware-specialized SIMD/SWAR/ISA-intrinsic implementation (RHS),
explicit memory/non-overlap contracts, and F* LRAT proof + solver-free replay
via PulseEquiv v0.8.0:

1. Integer compression: Varint/LEB128 (`varint_len_u32`), 4-bit Bitpacking
   (`bitunpack_4bit_16`), SIMD Delta Decode (`delta_decode_u32x4`).
2. Quantization / Dequantization (`llama.cpp` integer cores):
   Q4_0 nibble unpack (`dequant_q4_0_i8x32`), Q4_K 6-bit scale/min unpack
   (`unpack_q4_k_scales`), Q8_0 int8 dot product (`dot_q8_0_i8x16`).
3. Hashing, Checksums & Crypto primitives:
   CRC32C hardware instruction (`crc32c_u32`, Castagnoli 0x82F63B78),
   xxHash32 avalanche (`xxh32_avalanche`), ChaCha20 Quarter Round (`chacha20_qr`),
   SipHash SipRound (`siphash_round`).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .toolchain import Toolchain, prove_subprocess_env


@dataclass(frozen=True)
class ComputeKernelSpec:
    name: str
    domain: str  # "varint" | "bitpack" | "delta" | "quant" | "crc" | "hash" | "crypto"
    description: str
    in_bytes: int | None  # None for scalar-register-only signature
    out_bytes: int | None  # Non-None for (const uint8_t *in, uint8_t *restrict out)
    out_param: int | None  # 1 when out buffer is parameter index 1
    extra_clang_flags_arm64: tuple[str, ...]
    extra_clang_flags_x86: tuple[str, ...]
    fuel: int
    lhs_c: str
    rhs_arm64_c: str
    rhs_x86_c: str


COMPUTE_KERNELS: dict[str, ComputeKernelSpec] = {
    "varint_len_u32": ComputeKernelSpec(
        name="varint_len_u32",
        domain="varint",
        description="LEB128 varint encoded length (1..5 bytes) — branchy loop vs branchless threshold sum",
        in_bytes=None,
        out_bytes=None,
        out_param=None,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=64,
        lhs_c="""\
#include <stdint.h>
uint32_t kernel_fn(uint32_t v) {
  uint32_t n = 1;
  while (v >= 0x80U) {
    v >>= 7;
    n++;
  }
  return n;
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
uint32_t kernel_fn(uint32_t v) {
  return 1U + (uint32_t)(v >= (1U << 7)) + (uint32_t)(v >= (1U << 14))
            + (uint32_t)(v >= (1U << 21)) + (uint32_t)(v >= (1U << 28));
}
""",
        rhs_x86_c="""\
#include <stdint.h>
uint32_t kernel_fn(uint32_t v) {
  return 1U + (uint32_t)(v >= (1U << 7)) + (uint32_t)(v >= (1U << 14))
            + (uint32_t)(v >= (1U << 21)) + (uint32_t)(v >= (1U << 28));
}
""",
    ),
    "varint_decode_u32": ComputeKernelSpec(
        name="varint_decode_u32",
        domain="varint",
        description="LEB128 5-byte u32 decode (5B -> (len<<32)|val) — loop vs branchless continuation-mask decode",
        in_bytes=5,
        out_bytes=None,
        out_param=None,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=128,
        lhs_c="""\
#include <stdint.h>
uint64_t kernel_fn(const uint8_t *p) {
  uint32_t val = 0;
  uint32_t shift = 0;
  for (uint32_t i = 0; i < 5; i++) {
    uint8_t b = p[i];
    val |= ((uint32_t)(b & 0x7FU)) << shift;
    if ((b & 0x80U) == 0U) {
      return ((uint64_t)(i + 1U) << 32) | (uint64_t)val;
    }
    shift += 7U;
  }
  return ((uint64_t)5U << 32) | (uint64_t)val;
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
uint64_t kernel_fn(const uint8_t *p) {
  uint32_t b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3], b4 = p[4];
  uint32_t c0 = (b0 >> 7) & 1U;
  uint32_t c1 = c0 & ((b1 >> 7) & 1U);
  uint32_t c2 = c1 & ((b2 >> 7) & 1U);
  uint32_t c3 = c2 & ((b3 >> 7) & 1U);
  uint32_t m0 = 0U - c0;
  uint32_t m1 = 0U - c1;
  uint32_t m2 = 0U - c2;
  uint32_t m3 = 0U - c3;
  uint32_t val = (b0 & 0x7FU)
               | (((b1 & 0x7FU) << 7) & m0)
               | (((b2 & 0x7FU) << 14) & m1)
               | (((b3 & 0x7FU) << 21) & m2)
               | (((b4 & 0x7FU) << 28) & m3);
  uint32_t len = 1U + c0 + c1 + c2 + c3;
  return ((uint64_t)len << 32) | (uint64_t)val;
}
""",
        rhs_x86_c="""\
#include <stdint.h>
uint64_t kernel_fn(const uint8_t *p) {
  uint32_t b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3], b4 = p[4];
  uint32_t c0 = (b0 >> 7) & 1U;
  uint32_t c1 = c0 & ((b1 >> 7) & 1U);
  uint32_t c2 = c1 & ((b2 >> 7) & 1U);
  uint32_t c3 = c2 & ((b3 >> 7) & 1U);
  uint32_t m0 = 0U - c0;
  uint32_t m1 = 0U - c1;
  uint32_t m2 = 0U - c2;
  uint32_t m3 = 0U - c3;
  uint32_t val = (b0 & 0x7FU)
               | (((b1 & 0x7FU) << 7) & m0)
               | (((b2 & 0x7FU) << 14) & m1)
               | (((b3 & 0x7FU) << 21) & m2)
               | (((b4 & 0x7FU) << 28) & m3);
  uint32_t len = 1U + c0 + c1 + c2 + c3;
  return ((uint64_t)len << 32) | (uint64_t)val;
}
""",
    ),
    "bitunpack_4bit_16": ComputeKernelSpec(
        name="bitunpack_4bit_16",
        domain="bitpack",
        description="4-bit integer bitunpack (8B packed -> 16B unpacked) — scalar vs NEON vzip1 / SSE2 punpcklbw",
        in_bytes=8,
        out_bytes=16,
        out_param=1,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=128,
        lhs_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  for (int i = 0; i < 8; i++) {
    uint8_t b = in[i];
    out[2 * i] = b & 0x0FU;
    out[2 * i + 1] = b >> 4;
  }
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
#include <arm_neon.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint8x8_t v = vld1_u8(in);
  uint8x8_t lo = vand_u8(v, vdup_n_u8(0x0F));
  uint8x8_t hi = vshr_n_u8(v, 4);
  uint8x8x2_t z = vzip_u8(lo, hi);
  vst1_u8(out, z.val[0]);
  vst1_u8(out + 8, z.val[1]);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
#include <emmintrin.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint64_t raw;
  __builtin_memcpy(&raw, in, 8);
  __m128i v = _mm_cvtsi64_si128((long long)raw);
  __m128i lo = _mm_and_si128(v, _mm_set1_epi8(0x0F));
  __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi8(0x0F));
  __m128i res = _mm_unpacklo_epi8(lo, hi);
  _mm_storeu_si128((__m128i *)out, res);
}
""",
    ),
    "delta_decode_u32x4": ComputeKernelSpec(
        name="delta_decode_u32x4",
        domain="delta",
        description="4-lane u32 delta decode (prefix sum, 16B -> 16B) — serial chain (depth 4) vs parallel tree (depth 2)",
        in_bytes=16,
        out_bytes=16,
        out_param=1,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=128,
        lhs_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint32_t a[4];
  __builtin_memcpy(a, in, 16);
  uint32_t acc = 0;
  for (int i = 0; i < 4; i++) {
    acc += a[i];
    a[i] = acc;
  }
  __builtin_memcpy(out, a, 16);
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint32_t a[4], b[4];
  __builtin_memcpy(a, in, 16);
  uint32_t t01 = a[0] + a[1];
  uint32_t t23 = a[2] + a[3];
  b[0] = a[0];
  b[1] = t01;
  b[2] = t01 + a[2];
  b[3] = t01 + t23;
  __builtin_memcpy(out, b, 16);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint32_t a[4], b[4];
  __builtin_memcpy(a, in, 16);
  uint32_t t01 = a[0] + a[1];
  uint32_t t23 = a[2] + a[3];
  b[0] = a[0];
  b[1] = t01;
  b[2] = t01 + a[2];
  b[3] = t01 + t23;
  __builtin_memcpy(out, b, 16);
}
""",
    ),
    "dequant_q4_0_i8x32": ComputeKernelSpec(
        name="dequant_q4_0_i8x32",
        domain="quant",
        description="llama.cpp Q4_0 nibble dequant core (16B packed -> 32x int8 [-8,7]) — scalar vs NEON / SSE2",
        in_bytes=16,
        out_bytes=32,
        out_param=1,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=192,
        lhs_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict qs, uint8_t *restrict out) {
  for (int j = 0; j < 16; j++) {
    int8_t x0 = (int8_t)((qs[j] & 0x0FU) - 8);
    int8_t x1 = (int8_t)((qs[j] >> 4) - 8);
    out[j] = (uint8_t)x0;
    out[j + 16] = (uint8_t)x1;
  }
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
#include <arm_neon.h>
void kernel_fn(const uint8_t *restrict qs, uint8_t *restrict out) {
  uint8x16_t raw = vld1q_u8(qs);
  uint8x16_t mask = vdupq_n_u8(0x0F);
  uint8x16_t bias = vdupq_n_u8(8);
  uint8x16_t lo = vsubq_u8(vandq_u8(raw, mask), bias);
  uint8x16_t hi = vsubq_u8(vshrq_n_u8(raw, 4), bias);
  vst1q_u8(out, lo);
  vst1q_u8(out + 16, hi);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
#include <emmintrin.h>
void kernel_fn(const uint8_t *restrict qs, uint8_t *restrict out) {
  __m128i raw = _mm_loadu_si128((const __m128i *)qs);
  __m128i mask = _mm_set1_epi8(0x0F);
  __m128i bias = _mm_set1_epi8(8);
  __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
  __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
  _mm_storeu_si128((__m128i *)out, lo);
  _mm_storeu_si128((__m128i *)(out + 16), hi);
}
""",
    ),
    "unpack_q4_k_scales": ComputeKernelSpec(
        name="unpack_q4_k_scales",
        domain="quant",
        description="llama.cpp Q4_K 6-bit scale+min unpack (12B -> 16B: 8 scales + 8 mins) — branchy loop vs SWAR",
        in_bytes=12,
        out_bytes=16,
        out_param=1,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=192,
        lhs_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict q, uint8_t *restrict out) {
  for (int j = 0; j < 8; j++) {
    uint8_t d, m;
    if (j < 4) {
      d = q[j] & 63U;
      m = q[j + 4] & 63U;
    } else {
      d = (uint8_t)((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
      m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
    out[j] = d;
    out[j + 8] = m;
  }
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict q, uint8_t *restrict out) {
  uint32_t w0, w1, w2;
  __builtin_memcpy(&w0, q + 0, 4);
  __builtin_memcpy(&w1, q + 4, 4);
  __builtin_memcpy(&w2, q + 8, 4);
  uint32_t d0 = w0 & 0x3F3F3F3FU;
  uint32_t m0 = w1 & 0x3F3F3F3FU;
  uint32_t d1 = (w2 & 0x0F0F0F0FU) | ((w0 & 0xC0C0C0C0U) >> 2);
  uint32_t m1 = ((w2 >> 4) & 0x0F0F0F0FU) | ((w1 & 0xC0C0C0C0U) >> 2);
  __builtin_memcpy(out + 0, &d0, 4);
  __builtin_memcpy(out + 4, &d1, 4);
  __builtin_memcpy(out + 8, &m0, 4);
  __builtin_memcpy(out + 12, &m1, 4);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict q, uint8_t *restrict out) {
  uint32_t w0, w1, w2;
  __builtin_memcpy(&w0, q + 0, 4);
  __builtin_memcpy(&w1, q + 4, 4);
  __builtin_memcpy(&w2, q + 8, 4);
  uint32_t d0 = w0 & 0x3F3F3F3FU;
  uint32_t m0 = w1 & 0x3F3F3F3FU;
  uint32_t d1 = (w2 & 0x0F0F0F0FU) | ((w0 & 0xC0C0C0C0U) >> 2);
  uint32_t m1 = ((w2 >> 4) & 0x0F0F0F0FU) | ((w1 & 0xC0C0C0C0U) >> 2);
  __builtin_memcpy(out + 0, &d0, 4);
  __builtin_memcpy(out + 4, &d1, 4);
  __builtin_memcpy(out + 8, &m0, 4);
  __builtin_memcpy(out + 12, &m1, 4);
}
""",
    ),
    "dot_q8_0_i8x4": ComputeKernelSpec(
        name="dot_q8_0_i8x4",
        domain="quant",
        description="Q8_0 int8x4 SDOT-lane dot product (8B concat [a[4], b[4]] -> i32) — serial loop vs pairwise widening tree",
        in_bytes=8,
        out_bytes=None,
        out_param=None,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=128,
        lhs_c="""\
#include <stdint.h>
int32_t kernel_fn(const uint8_t *ab) {
  int32_t acc = 0;
  for (int i = 0; i < 4; i++) {
    int32_t a = (int32_t)(int8_t)ab[i];
    int32_t b = (int32_t)(int8_t)ab[i + 4];
    acc += a * b;
  }
  return acc;
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
typedef int8_t i8x4 __attribute__((vector_size(4)));
typedef int16_t i16x4 __attribute__((vector_size(8)));
int32_t kernel_fn(const uint8_t *ab) {
  i8x4 a, b;
  __builtin_memcpy(&a, ab + 0, 4);
  __builtin_memcpy(&b, ab + 4, 4);
  i16x4 wa = __builtin_convertvector(a, i16x4);
  i16x4 wb = __builtin_convertvector(b, i16x4);
  i16x4 p = wa * wb;
  return ((int32_t)p[0] + (int32_t)p[1]) + ((int32_t)p[2] + (int32_t)p[3]);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
typedef int8_t i8x4 __attribute__((vector_size(4)));
typedef int16_t i16x4 __attribute__((vector_size(8)));
int32_t kernel_fn(const uint8_t *ab) {
  i8x4 a, b;
  __builtin_memcpy(&a, ab + 0, 4);
  __builtin_memcpy(&b, ab + 4, 4);
  i16x4 wa = __builtin_convertvector(a, i16x4);
  i16x4 wb = __builtin_convertvector(b, i16x4);
  i16x4 p = wa * wb;
  return ((int32_t)p[0] + (int32_t)p[1]) + ((int32_t)p[2] + (int32_t)p[3]);
}
""",
    ),
    "crc32c_u32": ComputeKernelSpec(
        name="crc32c_u32",
        domain="crc",
        description="CRC32C Castagnoli (0x82F63B78) 32-bit word update — 32-iter bit loop vs HW __crc32cw / _mm_crc32_u32",
        in_bytes=None,
        out_bytes=None,
        out_param=None,
        extra_clang_flags_arm64=("-march=armv8-a+crc",),
        extra_clang_flags_x86=("-msse4.2",),
        fuel=128,
        lhs_c="""\
#include <stdint.h>
uint32_t kernel_fn(uint32_t crc, uint32_t word) {
  uint32_t c = crc ^ word;
  for (int i = 0; i < 32; i++) {
    uint32_t mask = (uint32_t)(-(int32_t)(c & 1U));
    c = (c >> 1) ^ (0x82F63B78U & mask);
  }
  return c;
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
#include <arm_acle.h>
uint32_t kernel_fn(uint32_t crc, uint32_t word) {
  return __crc32cw(crc, word);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
#include <nmmintrin.h>
uint32_t kernel_fn(uint32_t crc, uint32_t word) {
  return _mm_crc32_u32(crc, word);
}
""",
    ),
    "crc32c_u64": ComputeKernelSpec(
        name="crc32c_u64",
        domain="crc",
        description="CRC32C Castagnoli (0x82F63B78) 64-bit word update — 2x 32-bit __crc32cw vs single 64-bit __crc32cd (chains with proved crc32c_u32)",
        in_bytes=None,
        out_bytes=None,
        out_param=None,
        extra_clang_flags_arm64=("-march=armv8-a+crc",),
        extra_clang_flags_x86=("-msse4.2",),
        fuel=128,
        lhs_c="""\
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_acle.h>
uint32_t kernel_fn(uint32_t crc, uint64_t word) {
  uint32_t c = __crc32cw(crc, (uint32_t)word);
  return __crc32cw(c, (uint32_t)(word >> 32));
}
#else
#include <nmmintrin.h>
uint32_t kernel_fn(uint32_t crc, uint64_t word) {
  uint32_t c = _mm_crc32_u32(crc, (uint32_t)word);
  return _mm_crc32_u32(c, (uint32_t)(word >> 32));
}
#endif
""",
        rhs_arm64_c="""\
#include <stdint.h>
#include <arm_acle.h>
uint32_t kernel_fn(uint32_t crc, uint64_t word) {
  return __crc32cd(crc, word);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
#include <nmmintrin.h>
uint32_t kernel_fn(uint32_t crc, uint64_t word) {
  return (uint32_t)_mm_crc32_u64((uint64_t)crc, word);
}
""",
    ),
    "xxh32_avalanche": ComputeKernelSpec(
        name="xxh32_avalanche",
        domain="hash",
        description="xxHash32 avalanche finalizer — redundant bit-masked formulation vs minimal 32-bit shifts/muls",
        in_bytes=None,
        out_bytes=None,
        out_param=None,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=64,
        lhs_c="""\
#include <stdint.h>
uint32_t kernel_fn(uint32_t h) {
  uint32_t a = h ^ ((h >> 15) & 0x0001FFFFU);
  uint32_t b = a * 0x85EBCA77U;
  uint32_t c = (b | (b >> 13)) - (b & (b >> 13));
  uint32_t d = c * 0xC2B2AE3DU;
  return (d | (d >> 16)) - (d & (d >> 16));
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
uint32_t kernel_fn(uint32_t h) {
  h ^= h >> 15;
  h *= 0x85EBCA77U;
  h ^= h >> 13;
  h *= 0xC2B2AE3DU;
  h ^= h >> 16;
  return h;
}
""",
        rhs_x86_c="""\
#include <stdint.h>
uint32_t kernel_fn(uint32_t h) {
  h ^= h >> 15;
  h *= 0x85EBCA77U;
  h ^= h >> 13;
  h *= 0xC2B2AE3DU;
  h ^= h >> 16;
  return h;
}
""",
    ),
    "xxh64_avalanche": ComputeKernelSpec(
        name="xxh64_avalanche",
        domain="hash",
        description="xxHash64 64-bit avalanche finalizer — redundant bit-masked formulation vs minimal 64-bit shifts/muls",
        in_bytes=None,
        out_bytes=None,
        out_param=None,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=64,
        lhs_c="""\
#include <stdint.h>
uint64_t kernel_fn(uint64_t h) {
  uint64_t a = (h | (h >> 33)) - (h & (h >> 33));
  uint64_t b = a * 0xC2B2AE3D27D4EB4FULL;
  uint64_t c = (b | (b >> 29)) - (b & (b >> 29));
  uint64_t d = c * 0x165667B19E3779F9ULL;
  return (d | (d >> 32)) - (d & (d >> 32));
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
uint64_t kernel_fn(uint64_t h) {
  h ^= h >> 33;
  h *= 0xC2B2AE3D27D4EB4FULL;
  h ^= h >> 29;
  h *= 0x165667B19E3779F9ULL;
  h ^= h >> 32;
  return h;
}
""",
        rhs_x86_c="""\
#include <stdint.h>
uint64_t kernel_fn(uint64_t h) {
  h ^= h >> 33;
  h *= 0xC2B2AE3D27D4EB4FULL;
  h ^= h >> 29;
  h *= 0x165667B19E3779F9ULL;
  h ^= h >> 32;
  return h;
}
""",
    ),
    "chacha20_qr": ComputeKernelSpec(
        name="chacha20_qr",
        domain="crypto",
        description="ChaCha20 ARX Quarter Round (16B state -> 16B) — scalar byte-wise/explicit shifts vs word rotate",
        in_bytes=16,
        out_bytes=16,
        out_param=1,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=192,
        lhs_c="""\
#include <stdint.h>
static inline uint32_t load_le32(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void store_le32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v);
  p[1] = (uint8_t)(v >> 8);
  p[2] = (uint8_t)(v >> 16);
  p[3] = (uint8_t)(v >> 24);
}
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint32_t a = load_le32(in + 0);
  uint32_t b = load_le32(in + 4);
  uint32_t c = load_le32(in + 8);
  uint32_t d = load_le32(in + 12);
  a += b; d ^= a; d = (d << 16) | (d >> 16);
  c += d; b ^= c; b = (b << 12) | (b >> 20);
  a += b; d ^= a; d = (d << 8) | (d >> 24);
  c += d; b ^= c; b = (b << 7) | (b >> 25);
  store_le32(out + 0, a);
  store_le32(out + 4, b);
  store_le32(out + 8, c);
  store_le32(out + 12, d);
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint32_t s[4];
  __builtin_memcpy(s, in, 16);
  uint32_t a = s[0], b = s[1], c = s[2], d = s[3];
  a += b; d = __builtin_rotateleft32(d ^ a, 16);
  c += d; b = __builtin_rotateleft32(b ^ c, 12);
  a += b; d = __builtin_rotateleft32(d ^ a, 8);
  c += d; b = __builtin_rotateleft32(b ^ c, 7);
  s[0] = a; s[1] = b; s[2] = c; s[3] = d;
  __builtin_memcpy(out, s, 16);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint32_t s[4];
  __builtin_memcpy(s, in, 16);
  uint32_t a = s[0], b = s[1], c = s[2], d = s[3];
  a += b; d = __builtin_rotateleft32(d ^ a, 16);
  c += d; b = __builtin_rotateleft32(b ^ c, 12);
  a += b; d = __builtin_rotateleft32(d ^ a, 8);
  c += d; b = __builtin_rotateleft32(b ^ c, 7);
  s[0] = a; s[1] = b; s[2] = c; s[3] = d;
  __builtin_memcpy(out, s, 16);
}
""",
    ),
    "siphash_round": ComputeKernelSpec(
        name="siphash_round",
        domain="crypto",
        description="SipHash SipRound (32B state -> 32B) — byte-wise LE load/store vs native 64-bit ARX rotates",
        in_bytes=32,
        out_bytes=32,
        out_param=1,
        extra_clang_flags_arm64=(),
        extra_clang_flags_x86=(),
        fuel=192,
        lhs_c="""\
#include <stdint.h>
static inline uint64_t load_le64(const uint8_t *p) {
  uint64_t r = 0;
  for (int i = 0; i < 8; i++) r |= ((uint64_t)p[i]) << (8 * i);
  return r;
}
static inline void store_le64(uint8_t *p, uint64_t v) {
  for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint64_t v0 = load_le64(in + 0);
  uint64_t v1 = load_le64(in + 8);
  uint64_t v2 = load_le64(in + 16);
  uint64_t v3 = load_le64(in + 24);
  v0 += v1; v1 = (v1 << 13) | (v1 >> 51); v1 ^= v0; v0 = (v0 << 32) | (v0 >> 32);
  v2 += v3; v3 = (v3 << 16) | (v3 >> 48); v3 ^= v2;
  v0 += v3; v3 = (v3 << 21) | (v3 >> 43); v3 ^= v0;
  v2 += v1; v1 = (v1 << 17) | (v1 >> 47); v1 ^= v2; v2 = (v2 << 32) | (v2 >> 32);
  store_le64(out + 0, v0);
  store_le64(out + 8, v1);
  store_le64(out + 16, v2);
  store_le64(out + 24, v3);
}
""",
        rhs_arm64_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint64_t v[4];
  __builtin_memcpy(v, in, 32);
  uint64_t v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
  v0 += v1; v1 = __builtin_rotateleft64(v1, 13) ^ v0; v0 = __builtin_rotateleft64(v0, 32);
  v2 += v3; v3 = __builtin_rotateleft64(v3, 16) ^ v2;
  v0 += v3; v3 = __builtin_rotateleft64(v3, 21) ^ v0;
  v2 += v1; v1 = __builtin_rotateleft64(v1, 17) ^ v2; v2 = __builtin_rotateleft64(v2, 32);
  v[0] = v0; v[1] = v1; v[2] = v2; v[3] = v3;
  __builtin_memcpy(out, v, 32);
}
""",
        rhs_x86_c="""\
#include <stdint.h>
void kernel_fn(const uint8_t *restrict in, uint8_t *restrict out) {
  uint64_t v[4];
  __builtin_memcpy(v, in, 32);
  uint64_t v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
  v0 += v1; v1 = __builtin_rotateleft64(v1, 13) ^ v0; v0 = __builtin_rotateleft64(v0, 32);
  v2 += v3; v3 = __builtin_rotateleft64(v3, 16) ^ v2;
  v0 += v3; v3 = __builtin_rotateleft64(v3, 21) ^ v0;
  v2 += v1; v1 = __builtin_rotateleft64(v1, 17) ^ v2; v2 = __builtin_rotateleft64(v2, 32);
  v[0] = v0; v[1] = v1; v[2] = v2; v[3] = v3;
  __builtin_memcpy(out, v, 32);
}
""",
    ),
}


@dataclass(frozen=True)
class ComputeProofReport:
    name: str
    domain: str
    arch: str
    verified: bool
    replayed: bool
    lhs_insns: int | None
    rhs_insns: int | None
    verdict: str
    detail: str
    bundle_dir: str | None
    required_readable_bytes: int
    assumptions: tuple[str, ...]


def _count_fn_insns(c_src: str, extra_flags: tuple[str, ...], tc: Toolchain, target_arch: str) -> int | None:
    with tempfile.TemporaryDirectory(prefix="popt-cmp-mc-") as tmp_str:
        tmp = Path(tmp_str)
        c_p = tmp / "k.c"
        o_p = tmp / "k.o"
        c_p.write_text(c_src, encoding="utf-8")
        if target_arch == "arm64":
            if tc.arch in ("arm64", "aarch64"):
                cmd = tc.clang_host_flags() + ["-O3", *extra_flags, "-c", str(c_p), "-o", str(o_p)]
                sym = "_kernel_fn" if tc.sdk_path else "kernel_fn"
            else:
                cmd = [str(tc.clang), "--target=aarch64-linux-gnu", "-O3", *extra_flags, "-c", str(c_p), "-o", str(o_p)]
                sym = "kernel_fn"
        else:
            cmd = [str(tc.clang), "--target=x86_64-linux-gnu", "-O3", *extra_flags, "-c", str(c_p), "-o", str(o_p)]
            sym = "kernel_fn"
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20, start_new_session=True)
        if r.returncode != 0:
            return None
        od = subprocess.run(
            [str(tc.objdump), "-d", f"--disassemble-symbols={sym}", "--no-show-raw-insn", str(o_p)],
            capture_output=True,
            text=True,
            timeout=10,
            start_new_session=True,
        )
        if od.returncode != 0:
            return None
        cnt = 0
        for line in od.stdout.splitlines():
            s = line.strip()
            if s and ":" in s and not s.endswith(":") and not s.startswith("Disassembly") and not s.startswith("/"):
                addr_tok = s.split(":", 1)[0].strip()
                if all(ch in "0123456789abcdefABCDEF" for ch in addr_tok):
                    cnt += 1
        return cnt if cnt > 0 else None


def verify_compute_kernel(
    spec: ComputeKernelSpec,
    tc: Toolchain,
    *,
    target_arch: str = "arm64",
    out_dir: Path | None = None,
) -> ComputeProofReport:
    """Emit LLVM IR for LHS and RHS of a compute kernel, prove F* LRAT equivalence, and replay solver-free."""
    required = spec.in_bytes or 0
    assumptions = (f"Input must provide {required} contiguous readable bytes",) if required else ()
    # PulseEquiv's footprint checker accepts at most one pointer parameter.
    mode = None
    if required and spec.out_param is None:
        mode = "window" if spec.name == "varint_decode_u32" else "lhs-implied"

    def report(*, verdict: str, detail: str, replayed: bool = False, bundle_dir: str | None = None) -> ComputeProofReport:
        # The CLI projects a fixed set of fields including the verdict.
        if required:
            verdict += f" (required_readable_bytes={required}, footprint={mode or 'assumed'})"
        return ComputeProofReport(
            name=spec.name, domain=spec.domain, arch=target_arch,
            verified=replayed, replayed=replayed, lhs_insns=lhs_insns, rhs_insns=rhs_insns,
            verdict=verdict, detail=detail, bundle_dir=bundle_dir,
            required_readable_bytes=required, assumptions=assumptions,
        )

    rhs_src = spec.rhs_arm64_c if target_arch == "arm64" else spec.rhs_x86_c
    extra_flags = spec.extra_clang_flags_arm64 if target_arch == "arm64" else spec.extra_clang_flags_x86
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"

    lhs_insns = _count_fn_insns(spec.lhs_c, (), tc, target_arch)
    rhs_insns = _count_fn_insns(rhs_src, extra_flags, tc, target_arch)

    with tempfile.TemporaryDirectory(prefix=f"popt-comp-{spec.name}-") as tmp_str:
        tmp = Path(tmp_str)
        lhs_c_p = tmp / "lhs.c"
        rhs_c_p = tmp / "rhs.c"
        lhs_ll = tmp / "lhs.ll"
        rhs_ll = tmp / "rhs.ll"
        # Always prove & replay in isolated staging before touching `out_dir`
        staged_bdir = tmp / "bundle"
        lhs_c_p.write_text(spec.lhs_c, encoding="utf-8")
        rhs_c_p.write_text(rhs_src, encoding="utf-8")

        if target_arch == "arm64":
            if tc.arch in ("arm64", "aarch64"):
                base_cmd = [str(tc.clang)] + (["-isysroot", tc.sdk_path] if tc.sdk_path else [])
            else:
                base_cmd = [str(tc.clang), "--target=aarch64-linux-gnu"]
        else:
            base_cmd = [str(tc.clang), "--target=x86_64-linux-gnu"]

        # Disable auto-vectorization on scalar LHS so PulseEquiv compares clean scalar reference IR
        lhs_cmd = base_cmd + [
            "-O2",
            "-fno-vectorize",
            "-fno-slp-vectorize",
            "-fno-strict-aliasing",
            *extra_flags,
            "-S",
            "-emit-llvm",
            str(lhs_c_p),
            "-o",
            str(lhs_ll),
        ]
        rhs_cmd = base_cmd + [
            "-O2",
            "-fno-strict-aliasing",
            *extra_flags,
            "-S",
            "-emit-llvm",
            str(rhs_c_p),
            "-o",
            str(rhs_ll),
        ]
        for label, cmd in (("lhs_emit", lhs_cmd), ("rhs_emit", rhs_cmd)):
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20, start_new_session=True)
            if r.returncode != 0:
                return report(
                    verdict="COMPILE_ERROR",
                    detail=f"{label}: {r.stderr.strip()[:240]}",
                )

        prove_cmd = [
            "python3",
            str(bundle_tool),
            "prove-pair",
            "--a",
            str(lhs_ll),
            "kernel_fn",
            "--b",
            str(rhs_ll),
            "kernel_fn",
            "--bytes",
            str(spec.in_bytes if spec.in_bytes is not None else 0),
            "--fuel",
            str(spec.fuel),
            "--emit-bundle",
            str(staged_bdir),
            "--force",
        ]
        if mode is not None:
            prove_cmd.extend(["--footprint", mode])
        if spec.out_bytes is not None:
            prove_cmd.extend(["--out-bytes", str(spec.out_bytes)])
        if spec.out_param is not None:
            prove_cmd.extend(["--out-param", str(spec.out_param)])

        try:
            pr = subprocess.run(
                prove_cmd,
                capture_output=True,
                text=True,
                timeout=60,
                start_new_session=True,
                env=prove_subprocess_env(),
            )
        except subprocess.TimeoutExpired:
            return report(
                verdict="PROVE_TIMEOUT",
                detail="prove-pair timed out after 60s",
            )
        pr_combined = pr.stdout + "\n" + pr.stderr
        if pr.returncode != 0 or not re.search(r"(?m)(?:^|\bverdict:\s*)Equal\b", pr_combined):
            return report(
                verdict="PROVE_FAILED",
                detail=pr_combined.strip()[:300],
            )

        rp = subprocess.run(
            ["python3", str(bundle_tool), "replay-pair", "--bundle", str(staged_bdir)],
            capture_output=True,
            text=True,
            timeout=30,
            start_new_session=True,
            env={"PATH": "/usr/bin:/bin"},
        )
        rp_combined = rp.stdout + "\n" + rp.stderr
        ok_replay = (rp.returncode == 0) and bool(re.search(r"(?m)(?:^|\bverdict:\s*)Equal\b", rp_combined))
        published_dir: str | None = None
        if ok_replay and out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            final_bdir = out_dir / f"bundle_{spec.name}_{target_arch}"
            # Atomic swap: copy into sibling temp dir first, then swap with rollback on error
            stage_copy = Path(tempfile.mkdtemp(prefix=".popt-pub-", dir=str(out_dir)))
            stage_copy.rmdir()
            (staged_bdir / "read_footprint.json").write_text(
                json.dumps({"required_readable_bytes": required, "assumptions": assumptions}, indent=2) + "\n",
                encoding="utf-8",
            )
            shutil.copytree(staged_bdir, stage_copy)
            if final_bdir.exists():
                backup = Path(tempfile.mkdtemp(prefix=".popt-bak-", dir=str(out_dir)))
                backup.rmdir()
                final_bdir.rename(backup)
                try:
                    stage_copy.rename(final_bdir)
                except BaseException:
                    backup.rename(final_bdir)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            else:
                stage_copy.rename(final_bdir)
            published_dir = str(final_bdir)
        return report(
            replayed=ok_replay,
            verdict="Equal (checked+replayed)" if ok_replay else "REPLAY_FAILED",
            detail=(rp.stdout.strip() or rp.stderr.strip())[:240],
            bundle_dir=published_dir,
        )
