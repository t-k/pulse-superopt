#!/usr/bin/env python3
"""Reproducible ABBA/BAAB head-to-head benchmark:
  1. simdjson hand-written ARM64 NEON 32B (`vpaddq_u8` bitmask) vs pulse-superopt F* LRAT 32B NEON
  2. picohttpparser actual 8x-unrolled scalar loop (ARM64 path) vs pulse-superopt F* LRAT 16B NEON
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from pulse_opt.bench import _analyze_tsv
from pulse_opt.toolchain import load_toolchain

DRIVER_C = r"""
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__APPLE__)
#include <pthread.h>
#endif

static volatile uint64_t g_sink = 0;

static inline uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t run_canary(void) {
  uint64_t x = 0x9e3779b97f4a7c15ULL;
  uint64_t t0 = now_ns();
  for (int i = 0; i < 65536; i++) {
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
  }
  uint64_t t1 = now_ns();
  g_sink ^= x;
  return t1 - t0;
}

/* --- 1. simdjson hand-written ARM64 NEON 32B vs pulse-superopt F* LRAT 32B NEON --- */
static inline uint32_t simdjson_hw_neon32(const uint8_t *p) {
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

static inline uint32_t popt_proved_neon32(const uint8_t *p) {
  uint8x16_t v0 = vld1q_u8(p + 0);
  uint8x16_t h0 = vorrq_u8(vceqq_u8(v0, vdupq_n_u8(34U)), vceqq_u8(v0, vdupq_n_u8(92U)));
  uint8x16_t v1 = vld1q_u8(p + 16);
  uint8x16_t h1 = vorrq_u8(vceqq_u8(v1, vdupq_n_u8(34U)), vceqq_u8(v1, vdupq_n_u8(92U)));
  uint8x16_t hits = vorrq_u8(h0, h1);
  return (vmaxvq_u8(hits) != 0U) ? 1U : 0U;
}

__attribute__((noinline))
static size_t scan_simdjson_lhs(const uint8_t *buf, size_t len) {
  size_t pos = 0;
  while (pos + 32U <= len) {
    if (simdjson_hw_neon32(buf + pos)) return pos;
    pos += 32U;
  }
  return pos;
}

__attribute__((noinline))
static size_t scan_simdjson_rhs(const uint8_t *buf, size_t len) {
  size_t pos = 0;
  while (pos + 32U <= len) {
    if (popt_proved_neon32(buf + pos)) return pos;
    pos += 32U;
  }
  return pos;
}

/* --- 2. picohttpparser actual 8x-unrolled scalar loop (L156-178) vs pulse-superopt F* LRAT 16B NEON --- */
#define PHR_IS_PRINTABLE(c) ((unsigned char)((c) - 040u) < 0137u)

__attribute__((noinline))
static size_t scan_phr_upstream_8x(const uint8_t *buf_start, size_t len) {
  const uint8_t *buf = buf_start;
  const uint8_t *buf_end = buf_start + len;
  while (buf_end - buf >= 8) {
#define DOIT() do { if (__builtin_expect(!PHR_IS_PRINTABLE(*buf), 0)) goto NonPrintable; ++buf; } while (0)
    DOIT(); DOIT(); DOIT(); DOIT();
    DOIT(); DOIT(); DOIT(); DOIT();
#undef DOIT
    continue;
  NonPrintable:
    if ((__builtin_expect(*buf < 0x20U, 1) && __builtin_expect(*buf != 0x09U, 1)) || __builtin_expect(*buf == 0x7fU, 0)) {
      return (size_t)(buf - buf_start);
    }
    ++buf;
  }
  while (buf < buf_end) {
    if (__builtin_expect(!PHR_IS_PRINTABLE(*buf), 0)) {
      if ((*buf < 0x20U && *buf != 0x09U) || *buf == 0x7fU) {
        return (size_t)(buf - buf_start);
      }
    }
    ++buf;
  }
  return len;
}

static inline uint32_t popt_phr_eol_neon16(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t hits = vorrq_u8(
      vorrq_u8(vcltq_u8(v, vdupq_n_u8(9U)), vcleq_u8(vsubq_u8(v, vdupq_n_u8(10U)), vdupq_n_u8(21U))),
      vceqq_u8(v, vdupq_n_u8(127U)));
  return vmaxvq_u32(vreinterpretq_u32_u8(hits)) != 0U ? 1U : 0U;
}

__attribute__((noinline))
static size_t scan_phr_popt_neon16(const uint8_t *buf_start, size_t len) {
  size_t pos = 0;
  while (pos + 16U <= len) {
    if (__builtin_expect(popt_phr_eol_neon16(buf_start + pos) != 0U, 0)) {
      break;
    }
    pos += 16U;
  }
  while (pos < len) {
    uint8_t c = buf_start[pos];
    if ((c < 0x20U && c != 0x09U) || c == 0x7fU) {
      return pos;
    }
    pos++;
  }
  return len;
}

typedef size_t (*scan_fn_t)(const uint8_t *, size_t);

static uint64_t time_batch(scan_fn_t fn, const uint8_t *buf, size_t len, uint32_t iters) {
  uint64_t acc = 0;
  uint64_t t0 = now_ns();
  for (uint32_t i = 0; i < iters; i++) {
    __asm__ volatile("" : "+r"(buf) :: "memory");
    acc += fn(buf, len);
  }
  uint64_t t1 = now_ns();
  g_sink ^= acc;
  return t1 - t0;
}

int main(int argc, char **argv) {
  const char *mode = argc > 1 ? argv[1] : "simdjson";
  size_t buf_len = argc > 2 ? (size_t)strtoull(argv[2], NULL, 10) : 4096U;
  long long hit_pos = argc > 3 ? strtoll(argv[3], NULL, 10) : -1;
  uint32_t blocks = 35U;

#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

  scan_fn_t fn_lhs = strcmp(mode, "simdjson") == 0 ? scan_simdjson_lhs : scan_phr_upstream_8x;
  scan_fn_t fn_rhs = strcmp(mode, "simdjson") == 0 ? scan_simdjson_rhs : scan_phr_popt_neon16;
  uint8_t safe_byte = (uint8_t)'a';
  uint8_t hit_byte = strcmp(mode, "simdjson") == 0 ? (uint8_t)'"' : (uint8_t)'\r';

  uint8_t *raw = (uint8_t *)malloc(buf_len + 128U);
  if (!raw) return 3;
  uint8_t *buf = raw + 1U;
  memset(buf, (int)safe_byte, buf_len + 64U);
  if (hit_pos >= 0 && (size_t)hit_pos < buf_len) {
    buf[(size_t)hit_pos] = hit_byte;
  }

  size_t r_lhs = fn_lhs(buf, buf_len);
  size_t r_rhs = fn_rhs(buf, buf_len);
  if (r_lhs != r_rhs) {
    fprintf(stderr, "MISMATCH %zu != %zu\n", r_lhs, r_rhs);
    free(raw);
    return 4;
  }

  size_t eff_scan = (hit_pos >= 0) ? ((size_t)hit_pos + 32U) : buf_len;
  uint32_t iters = (uint32_t)(4194304ULL / (eff_scan > 0 ? eff_scan : 1U));
  if (iters < 8U) iters = 8U;
  if (iters > 200000U) iters = 200000U;

  uint64_t w0 = now_ns();
  while (now_ns() - w0 < 25000000ULL) {
    time_batch(fn_lhs, buf, buf_len, iters);
    time_batch(fn_rhs, buf, buf_len, iters);
  }

  printf("block\tcanary_pre\tcanary_post\tlhs_ns\trhs_ns\n");
  for (uint32_t b = 0; b < blocks; b++) {
    uint64_t c_pre = run_canary();
    uint64_t l1, r1, r2, l2;
    if ((b & 1U) == 0U) {
      l1 = time_batch(fn_lhs, buf, buf_len, iters);
      r1 = time_batch(fn_rhs, buf, buf_len, iters);
      r2 = time_batch(fn_rhs, buf, buf_len, iters);
      l2 = time_batch(fn_lhs, buf, buf_len, iters);
    } else {
      r1 = time_batch(fn_rhs, buf, buf_len, iters);
      l1 = time_batch(fn_lhs, buf, buf_len, iters);
      l2 = time_batch(fn_lhs, buf, buf_len, iters);
      r2 = time_batch(fn_rhs, buf, buf_len, iters);
    }
    uint64_t c_post = run_canary();
    printf("%u\t%llu\t%llu\t%llu\t%llu\n", b,
           (unsigned long long)c_pre, (unsigned long long)c_post,
           (unsigned long long)(l1 + l2), (unsigned long long)(r1 + r2));
  }
  free(raw);
  return 0;
}
"""


def main() -> int:
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-h2h-") as td:
        tmp = Path(td)
        src = tmp / "h2h.c"
        exe = tmp / "h2h"
        src.write_text(DRIVER_C, encoding="utf-8")
        subprocess.run(tc.clang_base_flags() + [str(src), "-o", str(exe)], check=True)

        results = {}
        for mode, cases in [
            ("simdjson", [("clean_4096B", 4096, -1), ("hit_at_32B", 4096, 32), ("hit_at_64B", 4096, 64), ("hit_at_256B", 4096, 256), ("hit_at_2048B", 4096, 2048)]),
            ("picohttpparser", [("clean_4096B", 4096, -1), ("hit_at_16B", 4096, 16), ("hit_at_32B", 4096, 32), ("hit_at_64B", 4096, 64), ("hit_at_256B", 4096, 256)]),
        ]:
            results[mode] = []
            print(f"=== Head-to-Head ({tc.cpu}): {mode} ===")
            for label, blen, hpos in cases:
                tsv = subprocess.check_output([str(exe), mode, str(blen), str(hpos)], text=True, timeout=60)
                st = _analyze_tsv(tsv, seed=12345 + blen + hpos)
                st["case"] = label
                results[mode].append(st)
                print(
                    f"  {label:14s}: {st['speedup_pct']:+7.2f}% "
                    f"[{st['ci95_lo_pct']:+7.2f}%, {st['ci95_hi_pct']:+7.2f}%] "
                    f"(drop={st['drop_rate']*100:.1f}%) [{st['status']}]"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
