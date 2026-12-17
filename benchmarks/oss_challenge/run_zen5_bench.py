#!/usr/bin/env python3
"""Native AMD Ryzen 9 9950X (Zen 5 AVX-512) ABBA/BAAB confirmation benchmark for v0.7/v0.8 F* LRAT winners."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from pulse_opt.bench import _analyze_tsv

ZEN5_BENCH_C = r"""
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile uint64_t g_sink = 0;

static inline uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t run_canary(void) {
  uint64_t x = 0x9e3779b97f4a7c15ULL;
  uint64_t t0 = now_ns();
  for (int i = 0; i < 65536; i++) x = x * 6364136223846793005ULL + 1442695040888963407ULL;
  uint64_t t1 = now_ns();
  g_sink ^= x;
  return t1 - t0;
}

/* 1. cJSON count_escapes32: scalar -O3 vs F* LRAT AVX-512 YMM32 popcnt */
static inline uint32_t cjson_count32_lhs(const uint8_t *p) {
  uint32_t c = 0U;
  for (uint32_t i = 0U; i < 32U; i++) {
    uint8_t b = p[i];
    if (b < 32U || b == (uint8_t)'"' || b == (uint8_t)'\\') c++;
  }
  return c;
}
static inline uint32_t cjson_count32_rhs(const uint8_t *p) {
  __m256i v = _mm256_loadu_si256((const __m256i *)p);
  __mmask32 m = (__mmask32)(
      _mm256_cmplt_epu8_mask(v, _mm256_set1_epi8((char)32U)) |
      _mm256_cmpeq_epi8_mask(v, _mm256_set1_epi8((char)34U)) |
      _mm256_cmpeq_epi8_mask(v, _mm256_set1_epi8((char)92U)));
  return (uint32_t)__builtin_popcount((unsigned int)m);
}
__attribute__((noinline)) static size_t run_cnt_lhs(const uint8_t *buf, uint8_t *out, size_t len) {
  (void)out; size_t acc = 0;
  for (size_t pos = 0; pos + 32U <= len; pos += 32U) acc += cjson_count32_lhs(buf + pos);
  return acc;
}
__attribute__((noinline)) static size_t run_cnt_rhs(const uint8_t *buf, uint8_t *out, size_t len) {
  (void)out; size_t acc = 0;
  for (size_t pos = 0; pos + 32U <= len; pos += 32U) acc += cjson_count32_rhs(buf + pos);
  return acc;
}

/* 2. cJSON first_escape16: scalar -O3 vs F* LRAT AVX-512 XMM16 ctz */
static inline uint32_t cjson_first16_lhs(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t b = p[i];
    if (b < 32U || b == (uint8_t)'"' || b == (uint8_t)'\\') return i;
  }
  return 16U;
}
static inline uint32_t cjson_first16_rhs(const uint8_t *p) {
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  __mmask16 m = (__mmask16)(
      _mm_cmplt_epu8_mask(v, _mm_set1_epi8((char)32U)) |
      _mm_cmpeq_epi8_mask(v, _mm_set1_epi8((char)34U)) |
      _mm_cmpeq_epi8_mask(v, _mm_set1_epi8((char)92U)));
  return m == 0 ? 16U : (uint32_t)__builtin_ctz((unsigned int)m);
}
__attribute__((noinline)) static size_t run_first_lhs(const uint8_t *buf, uint8_t *out, size_t len) {
  (void)out; size_t pos = 0;
  while (pos + 16U <= len) { uint32_t r = cjson_first16_lhs(buf + pos); if (r < 16U) return pos + r; pos += 16U; }
  return pos;
}
__attribute__((noinline)) static size_t run_first_rhs(const uint8_t *buf, uint8_t *out, size_t len) {
  (void)out; size_t pos = 0;
  while (pos + 16U <= len) { uint32_t r = cjson_first16_rhs(buf + pos); if (r < 16U) return pos + r; pos += 16U; }
  return pos;
}

/* 3. yyjson hex_conv16: 256B LUT vs F* LRAT AVX-512 mask_add_epi8 */
static inline void yyjson_hex16_lhs(const uint8_t *in, uint8_t *out) {
  static const uint8_t hex_conv_table[256] = {
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0
  };
  for (uint32_t i = 0U; i < 16U; i++) out[i] = hex_conv_table[in[i]];
}
static inline void yyjson_hex16_rhs(const uint8_t *in, uint8_t *out) {
  __m128i v = _mm_loadu_si128((const __m128i *)in);
  __m128i res = _mm_set1_epi8((char)240U);
  __mmask16 m0 = _mm_cmple_epu8_mask(_mm_sub_epi8(v, _mm_set1_epi8((char)48U)), _mm_set1_epi8((char)9U));
  res = _mm_mask_add_epi8(res, m0, v, _mm_set1_epi8((char)208U));
  __mmask16 m1 = _mm_cmple_epu8_mask(_mm_sub_epi8(v, _mm_set1_epi8((char)65U)), _mm_set1_epi8((char)5U));
  res = _mm_mask_add_epi8(res, m1, v, _mm_set1_epi8((char)201U));
  __mmask16 m2 = _mm_cmple_epu8_mask(_mm_sub_epi8(v, _mm_set1_epi8((char)97U)), _mm_set1_epi8((char)5U));
  res = _mm_mask_add_epi8(res, m2, v, _mm_set1_epi8((char)169U));
  _mm_storeu_si128((__m128i *)out, res);
}
__attribute__((noinline)) static size_t run_hex_lhs(const uint8_t *buf, uint8_t *out, size_t len) {
  for (size_t pos = 0; pos + 16U <= len; pos += 16U) yyjson_hex16_lhs(buf + pos, out + pos);
  return out[len - 1U];
}
__attribute__((noinline)) static size_t run_hex_rhs(const uint8_t *buf, uint8_t *out, size_t len) {
  for (size_t pos = 0; pos + 16U <= len; pos += 16U) yyjson_hex16_rhs(buf + pos, out + pos);
  return out[len - 1U];
}

/* 4. Stateful JSON in_string 16B: scalar vs F* LRAT SSE2/AVX2 prefix-XOR */
static inline uint32_t state_xor_lhs(const uint8_t *p, uint32_t carry_in) {
  uint32_t st = carry_in & 1U, mask = 0U;
  for (uint32_t i = 0U; i < 16U; i++) { st ^= (p[i] == (uint8_t)'"') ? 1U : 0U; mask |= (st << i); }
  return (st << 16) | mask;
}
static inline uint32_t state_xor_rhs(const uint8_t *p, uint32_t carry_in) {
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  uint32_t q = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8((char)'"')));
  q ^= (q << 1); q ^= (q << 2); q ^= (q << 4); q ^= (q << 8);
  uint32_t out_mask = (q ^ (0U - (carry_in & 1U))) & 0xFFFFU;
  return ((out_mask >> 15) << 16) | out_mask;
}
__attribute__((noinline)) static size_t run_state_lhs(const uint8_t *buf, uint8_t *out, size_t len) {
  (void)out; uint32_t carry = 0U; size_t acc = 0;
  for (size_t pos = 0; pos + 16U <= len; pos += 16U) { uint32_t r = state_xor_lhs(buf + pos, carry); acc += (r & 0xFFFFU); carry = r >> 16; }
  return acc ^ carry;
}
__attribute__((noinline)) static size_t run_state_rhs(const uint8_t *buf, uint8_t *out, size_t len) {
  (void)out; uint32_t carry = 0U; size_t acc = 0;
  for (size_t pos = 0; pos + 16U <= len; pos += 16U) { uint32_t r = state_xor_rhs(buf + pos, carry); acc += (r & 0xFFFFU); carry = r >> 16; }
  return acc ^ carry;
}

typedef size_t (*bench_fn_t)(const uint8_t *, uint8_t *, size_t);
static uint64_t time_batch(bench_fn_t fn, const uint8_t *in, uint8_t *out, size_t len, uint32_t iters) {
  uint64_t acc = 0, t0 = now_ns();
  for (uint32_t i = 0; i < iters; i++) {
    __asm__ volatile("" : "+r"(in), "+r"(out) :: "memory");
    acc += fn(in, out, len);
  }
  uint64_t t1 = now_ns();
  g_sink ^= acc;
  return t1 - t0;
}

int main(int argc, char **argv) {
  const char *mode = argc > 1 ? argv[1] : "cjson_count32";
  const size_t len = 4096U;
  uint8_t *in = (uint8_t *)aligned_alloc(64, len);
  uint8_t *o1 = (uint8_t *)aligned_alloc(64, len);
  uint8_t *o2 = (uint8_t *)aligned_alloc(64, len);
  bench_fn_t fl = run_cnt_lhs, fr = run_cnt_rhs;
  if (strcmp(mode, "cjson_count32") == 0) {
    memset(in, 'a', len); in[100] = '"'; in[1200] = '\\'; in[3000] = '\n';
    fl = run_cnt_lhs; fr = run_cnt_rhs;
  } else if (strcmp(mode, "cjson_first16") == 0) {
    memset(in, 'a', len); in[3000] = '"';
    fl = run_first_lhs; fr = run_first_rhs;
  } else if (strcmp(mode, "yyjson_hex16") == 0) {
    const char hex[] = "0123456789abcdefABCDEF!@";
    for (size_t i = 0; i < len; i++) in[i] = (uint8_t)hex[i % (sizeof(hex) - 1)];
    fl = run_hex_lhs; fr = run_hex_rhs;
  } else if (strcmp(mode, "stateful_xor16") == 0) {
    memset(in, 'a', len);
    for (size_t i = 13; i < len; i += 29) in[i] = '"';
    fl = run_state_lhs; fr = run_state_rhs;
  }
  size_t r1 = fl(in, o1, len), r2 = fr(in, o2, len);
  if (r1 != r2 || (strcmp(mode, "yyjson_hex16") == 0 && memcmp(o1, o2, len) != 0)) {
    fprintf(stderr, "MISMATCH %zu != %zu\n", r1, r2);
    return 4;
  }
  uint32_t iters = 1024U;
  uint64_t w0 = now_ns();
  while (now_ns() - w0 < 25000000ULL) { time_batch(fl, in, o1, len, iters); time_batch(fr, in, o2, len, iters); }
  printf("block\tcanary_pre\tcanary_post\tlhs_ns\trhs_ns\n");
  for (uint32_t b = 0; b < 35U; b++) {
    uint64_t c0 = run_canary(), l1, x1, x2, l2;
    if ((b & 1U) == 0U) { l1 = time_batch(fl, in, o1, len, iters); x1 = time_batch(fr, in, o2, len, iters); x2 = time_batch(fr, in, o2, len, iters); l2 = time_batch(fl, in, o1, len, iters); }
    else { x1 = time_batch(fr, in, o2, len, iters); l1 = time_batch(fl, in, o1, len, iters); l2 = time_batch(fl, in, o1, len, iters); x2 = time_batch(fr, in, o2, len, iters); }
    uint64_t c1 = run_canary();
    printf("%u\t%llu\t%llu\t%llu\t%llu\n", b, (unsigned long long)c0, (unsigned long long)c1, (unsigned long long)(l1+l2), (unsigned long long)(x1+x2));
  }
  free(in); free(o1); free(o2);
  return 0;
}
"""


def main() -> int:
    host = sys.argv[1] if len(sys.argv) > 1 else "ubuntu"
    with tempfile.TemporaryDirectory(prefix="popt-zen5-") as td:
        local_c = Path(td) / "zen5_bench.c"
        local_c.write_text(ZEN5_BENCH_C, encoding="utf-8")
        subprocess.run(["scp", "-q", str(local_c), f"{host}:/tmp/popt_zen5_bench.c"], check=True, timeout=20)
        subprocess.run(
            ["ssh", host, "clang -O3 -march=znver5 -fno-strict-aliasing /tmp/popt_zen5_bench.c -o /tmp/popt_zen5_bench"],
            check=True, timeout=30,
        )
        print(f"=== Native AMD Ryzen 9 9950X (Zen 5 AVX-512) ABBA/BAAB Benchmarks ({host}) ===")
        for idx, mode in enumerate(["cjson_count32", "cjson_first16", "yyjson_hex16", "stateful_xor16"]):
            tsv = subprocess.check_output(["ssh", host, f"/tmp/popt_zen5_bench {mode}"], text=True, timeout=60)
            st = _analyze_tsv(tsv, seed=9000 + idx)
            print(
                f"  {mode:16s}: {st['speedup_pct']:+8.2f}% "
                f"[{st['ci95_lo_pct']:+8.2f}%, {st['ci95_hi_pct']:+8.2f}%] "
                f"(drop={st['drop_rate']*100:.1f}%) [{st['status']}]"
            )
        subprocess.run(["ssh", host, "rm -f /tmp/popt_zen5_bench.c /tmp/popt_zen5_bench"], check=False, timeout=15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
