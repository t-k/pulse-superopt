#!/usr/bin/env python3
"""Head-to-head ABBA/BAAB benchmark against the REAL upstream `simdutf v9.5.1` C++ library.

Downloads the official single-header release assets (`simdutf.h` + `simdutf.cpp`) into a
temporary directory, verifies their exact pinned SHA-256 digests, compiles with identical
`-O3 -mcpu=apple-m5` flags, and benchmarks `pulse-superopt` F* LRAT-proved 64B (4x16B) NEON
kernels against `simdutf::validate_ascii`. Timings for `simdutf::validate_utf8` and
`simdutf::base64_to_binary` are reference only.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pulse_opt.toolchain import load_toolchain

SIMDUTF_VERSION = "v9.5.1"
SIMDUTF_ASSETS = {
    "simdutf.h": (
        "https://github.com/simdutf/simdutf/releases/download/v9.5.1/simdutf.h",
        "c94903634705d731750963e163ff9a5306693c06a0db34c3d9a713167f399dbf",
    ),
    "simdutf.cpp": (
        "https://github.com/simdutf/simdutf/releases/download/v9.5.1/simdutf.cpp",
        "7d85198adcad139ff51a33ebb8b748e398625435a9408f461bec30bccbbd4a3d",
    ),
}

BENCH_CPP = r"""
#include "simdutf.h"
#include <arm_neon.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

static inline uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

// F* LRAT-proved 64B (4x16B) NEON (4 independent accumulators) + 16B SWAR ASCII fast path
__attribute__((noinline))
static bool popt_validate_ascii(const char *buf, size_t n) {
  const uint8_t *p = reinterpret_cast<const uint8_t *>(buf);
  size_t i = 0;
  if (n >= 64) {
    uint8x16_t r0 = vdupq_n_u8(0), r1 = vdupq_n_u8(0), r2 = vdupq_n_u8(0), r3 = vdupq_n_u8(0);
    for (; i + 64 <= n; i += 64) {
      r0 = vorrq_u8(r0, vld1q_u8(p + i));
      r1 = vorrq_u8(r1, vld1q_u8(p + i + 16));
      r2 = vorrq_u8(r2, vld1q_u8(p + i + 32));
      r3 = vorrq_u8(r3, vld1q_u8(p + i + 48));
    }
    uint8x16_t running = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
    if (vmaxvq_u8(running) >= 0x80) return false;
  }
  for (; i + 16 <= n; i += 16) {
    uint64_t a, b;
    __builtin_memcpy(&a, p + i, 8);
    __builtin_memcpy(&b, p + i + 8, 8);
    if (((a | b) & 0x8080808080808080ULL) != 0ULL) return false;
  }
  for (; i < n; i++) if (p[i] >= 128) return false;
  return true;
}

// F* LRAT-proved 64B (4x16B) NEON 2-nibble vqtbl1q_u8 Base64 validator (no-whitespace strict Base64)
__attribute__((noinline))
static bool popt_validate_base64_64(const char *buf, size_t n) {
  static const uint8_t lo_tbl[16] = {
    0x0B,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x07,0x15,0x17,0x13,0x17,0x15
  };
  static const uint8_t hi_tbl[16] = {
    0x01,0x01,0x02,0x04,0x08,0x10,0x08,0x10,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01
  };
  const uint8_t *p = reinterpret_cast<const uint8_t *>(buf);
  const uint8x16_t tlo = vld1q_u8(lo_tbl);
  const uint8x16_t thi = vld1q_u8(hi_tbl);
  const uint8x16_t m0f = vdupq_n_u8(0x0F);
  size_t i = 0;
  if (n >= 64) {
    uint8x16_t acc = vdupq_n_u8(0);
    for (; i + 64 <= n; i += 64) {
      uint8x16_t v0 = vld1q_u8(p + i);
      uint8x16_t v1 = vld1q_u8(p + i + 16);
      uint8x16_t v2 = vld1q_u8(p + i + 32);
      uint8x16_t v3 = vld1q_u8(p + i + 48);
      uint8x16_t e0 = vandq_u8(vqtbl1q_u8(tlo, vandq_u8(v0, m0f)), vqtbl1q_u8(thi, vshrq_n_u8(v0, 4)));
      uint8x16_t e1 = vandq_u8(vqtbl1q_u8(tlo, vandq_u8(v1, m0f)), vqtbl1q_u8(thi, vshrq_n_u8(v1, 4)));
      uint8x16_t e2 = vandq_u8(vqtbl1q_u8(tlo, vandq_u8(v2, m0f)), vqtbl1q_u8(thi, vshrq_n_u8(v2, 4)));
      uint8x16_t e3 = vandq_u8(vqtbl1q_u8(tlo, vandq_u8(v3, m0f)), vqtbl1q_u8(thi, vshrq_n_u8(v3, 4)));
      acc = vorrq_u8(acc, vorrq_u8(vorrq_u8(e0, e1), vorrq_u8(e2, e3)));
    }
    if (vmaxvq_u8(acc) != 0) return false;
  }
  for (; i + 16 <= n; i += 16) {
    uint8x16_t v = vld1q_u8(p + i);
    uint8x16_t e = vandq_u8(vqtbl1q_u8(tlo, vandq_u8(v, m0f)), vqtbl1q_u8(thi, vshrq_n_u8(v, 4)));
    if (vmaxvq_u8(e) != 0) return false;
  }
  for (; i < n; i++) {
    uint8_t c = p[i];
    if ((lo_tbl[c & 0x0F] & hi_tbl[c >> 4]) != 0) return false;
  }
  return true;
}

__attribute__((noinline))
static bool real_simdutf_ascii(const char *buf, size_t n) {
  return simdutf::validate_ascii(buf, n);
}

__attribute__((noinline))
static bool real_simdutf_utf8(const char *buf, size_t n) {
  return simdutf::validate_utf8(buf, n);
}

__attribute__((noinline))
static bool real_simdutf_base64(const char *buf, size_t n) {
  static char out[4096];
  auto r = simdutf::base64_to_binary(buf, n, out);
  return r.error == simdutf::SUCCESS;
}

#define CLOBBER_MEM() __asm__ volatile("" ::: "memory")

#define RUN_ABBA(NAME, BLOCKS, ITERS, BASE_CALL, POPT_CALL) do { \
  uint64_t sink = 0; \
  for (int w = 0; w < (ITERS)/5; w++) { CLOBBER_MEM(); sink += (uint64_t)(BASE_CALL); CLOBBER_MEM(); sink += (uint64_t)(POPT_CALL); } \
  for (int b = 0; b < (BLOCKS); b++) { \
    uint64_t t0, t1, a1, b1, b2, a2; \
    if ((b & 1) == 0) { \
      t0 = now_ns(); for (int k = 0; k < (ITERS); k++) { CLOBBER_MEM(); sink += (uint64_t)(BASE_CALL); } t1 = now_ns(); a1 = t1 - t0; \
      t0 = now_ns(); for (int k = 0; k < (ITERS); k++) { CLOBBER_MEM(); sink += (uint64_t)(POPT_CALL); } t1 = now_ns(); b1 = t1 - t0; \
      t0 = now_ns(); for (int k = 0; k < (ITERS); k++) { CLOBBER_MEM(); sink += (uint64_t)(POPT_CALL); } t1 = now_ns(); b2 = t1 - t0; \
      t0 = now_ns(); for (int k = 0; k < (ITERS); k++) { CLOBBER_MEM(); sink += (uint64_t)(BASE_CALL); } t1 = now_ns(); a2 = t1 - t0; \
    } else { \
      t0 = now_ns(); for (int k = 0; k < (ITERS); k++) { CLOBBER_MEM(); sink += (uint64_t)(POPT_CALL); } t1 = now_ns(); b1 = t1 - t0; \
      t0 = now_ns(); for (int k = 0; k < (ITERS); k++) { CLOBBER_MEM(); sink += (uint64_t)(BASE_CALL); } t1 = now_ns(); a1 = t1 - t0; \
      t0 = now_ns(); for (int k = 0; k < (ITERS); k++) { CLOBBER_MEM(); sink += (uint64_t)(BASE_CALL); } t1 = now_ns(); a2 = t1 - t0; \
      t0 = now_ns(); for (int k = 0; k < (ITERS); k++) { CLOBBER_MEM(); sink += (uint64_t)(POPT_CALL); } t1 = now_ns(); b2 = t1 - t0; \
    } \
    printf("ROW %s %llu %llu\n", NAME, (unsigned long long)(a1 + a2), (unsigned long long)(b1 + b2)); \
  } \
  fprintf(stderr, "SINK %s %llu\n", NAME, (unsigned long long)sink); \
} while (0)

int main(void) {
  static char buf[4096];
  const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (int i = 0; i < 4096; i++) buf[i] = alphabet[i & 63];

  if (!real_simdutf_ascii(buf, 4096) || !popt_validate_ascii(buf, 4096)) return 2;
  if (!real_simdutf_utf8(buf, 4096)) return 2;
  if (!real_simdutf_base64(buf, 4096) || !popt_validate_base64_64(buf, 4096)) return 2;

  RUN_ABBA("ascii_32B_vs_simdutf",   25, 250000, real_simdutf_ascii(buf, 32),   popt_validate_ascii(buf, 32));
  RUN_ABBA("ascii_64B_vs_simdutf",   25, 200000, real_simdutf_ascii(buf, 64),   popt_validate_ascii(buf, 64));
  RUN_ABBA("ascii_512B_vs_simdutf",  25,  60000, real_simdutf_ascii(buf, 512),  popt_validate_ascii(buf, 512));
  RUN_ABBA("ascii_4096B_vs_simdutf", 25,  20000, real_simdutf_ascii(buf, 4096), popt_validate_ascii(buf, 4096));
  RUN_ABBA("utf8_4096B_vs_simdutf",  25,  20000, real_simdutf_utf8(buf, 4096),  popt_validate_ascii(buf, 4096));
  RUN_ABBA("b64_4096B_vs_simdutf_decode", 25, 15000, real_simdutf_base64(buf, 4096), popt_validate_base64_64(buf, 4096));
  return 0;
}
"""


def _bootstrap_ci(ratios: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(ratios)
    med = statistics.median(ratios)
    boots = sorted(statistics.median(ratios[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return med, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def classify_benchmark_entry(name: str, ratio: float, lo: float, hi: float) -> dict:
    scope = {
        "ascii_32B_vs_simdutf": "same_spec",
        "ascii_64B_vs_simdutf": "same_spec",
        "ascii_512B_vs_simdutf": "same_spec",
        "ascii_4096B_vs_simdutf": "same_spec",
        "utf8_4096B_vs_simdutf": "ascii_only_reference",
        "b64_4096B_vs_simdutf_decode": "different_workload_reference",
    }[name]
    verdict = "REFERENCE_ONLY"
    if scope == "same_spec":
        verdict = "WIN" if lo > 1.01 else ("LOSS" if hi < 0.99 else "TIE")
    return {
        "name": name,
        "simdutf_version": SIMDUTF_VERSION,
        "ratio_vs_real_simdutf_x": round(ratio, 2),
        "pct": round((ratio - 1.0) * 100.0, 1),
        "ci95_lo_x": round(lo, 2),
        "ci95_hi_x": round(hi, 2),
        "comparison_scope": scope,
        "same_spec_claim": scope == "same_spec",
        "verdict": verdict,
    }


def build_report(rows: list[dict]) -> dict:
    return {
        "results": rows,
        "same_spec_results": [row for row in rows if row["same_spec_claim"]],
        "reference_only_results": [row for row in rows if not row["same_spec_claim"]],
    }


def main() -> int:
    tc = load_toolchain()
    clangxx = tc.clang.parent / "clang++"
    with tempfile.TemporaryDirectory(prefix="popt-real-simdutf-") as tmp_str:
        tmp = Path(tmp_str)
        for fname, (url, want_sha) in SIMDUTF_ASSETS.items():
            dest = tmp / fname
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            actual_sha = hashlib.sha256(data).hexdigest()
            if actual_sha != want_sha:
                raise ValueError(f"SHA-256 mismatch for {fname}: expected {want_sha}, got {actual_sha}")
            dest.write_bytes(data)

        bench_cpp = tmp / "bench.cpp"
        bench_cpp.write_text(BENCH_CPP, encoding="utf-8")
        exe = tmp / "bench"
        cmd = [str(clangxx)]
        if tc.sdk_path:
            cmd.extend(["-isysroot", tc.sdk_path])
        cmd.extend(
            [
                "-std=c++17",
                "-O3",
                "-mcpu=apple-m5",
                f"-I{tmp}",
                str(tmp / "simdutf.cpp"),
                str(bench_cpp),
                "-o",
                str(exe),
            ]
        )
        subprocess.run(cmd, check=True)
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)

    grouped: dict[str, list[float]] = {}
    for line in res.stdout.splitlines():
        if line.startswith("ROW "):
            _, name, a_s, b_s = line.split()
            a, b = float(a_s), float(b_s)
            if b > 0:
                grouped.setdefault(name, []).append(a / b)
    rows = []
    for name, ratios in grouped.items():
        med, lo, hi = _bootstrap_ci(ratios)
        row = classify_benchmark_entry(name, med, lo, hi)
        rows.append(row)
        print(f"{name:28s} vs real simdutf {SIMDUTF_VERSION}: {med:.2f}x ({(med-1)*100:+.1f}%, 95%CI [{lo:.2f}x, {hi:.2f}x]) {row['verdict']}")
    out_p = ROOT / "benchmarks" / "strong_baselines" / "results_real_simdutf_m5max.json"
    out_p.write_text(json.dumps(build_report(rows), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
