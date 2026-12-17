#!/usr/bin/env python3
"""Reproducible ABBA/BAAB hardware benchmark for verified compute kernels (Track 2).

Compiles scalar reference (LHS) vs F* LRAT-proved optimized kernel (RHS) under
identical `-O3` flags, verifies exact output agreement on random test buffers,
and measures interleaved ABBA/BAAB throughput with 95% bootstrap CI.
"""

from __future__ import annotations

import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pulse_opt.compute_kernels import COMPUTE_KERNELS, ComputeKernelSpec, verify_compute_kernel
from pulse_opt.toolchain import load_toolchain

BENCH_HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

extern void bench_lhs_block(const uint8_t *in, uint8_t *out, uint64_t *sink, uint64_t iters);
extern void bench_rhs_block(const uint8_t *in, uint8_t *out, uint64_t *sink, uint64_t iters);

int main(int argc, char **argv) {
  int blocks = (argc > 1) ? atoi(argv[1]) : 25;
  uint64_t iters = (argc > 2) ? (uint64_t)strtoull(argv[2], NULL, 10) : 200000ULL;
  uint8_t in[4096], out_l[4096], out_r[4096];
  uint32_t s = 0x12345678U;
  for (int i = 0; i < 4096; i++) {
    s = s * 1664525U + 1013904223U;
    in[i] = (uint8_t)(s >> 24);
  }
  memset(out_l, 0, sizeof(out_l));
  memset(out_r, 0, sizeof(out_r));
  uint64_t sink_l = 0, sink_r = 0;
  bench_lhs_block(in, out_l, &sink_l, 16);
  bench_rhs_block(in, out_r, &sink_r, 16);
  if (sink_l != sink_r || memcmp(out_l, out_r, sizeof(out_l)) != 0) {
    fprintf(stderr, "MISMATCH sink_l=%llu sink_r=%llu\n", (unsigned long long)sink_l, (unsigned long long)sink_r);
    return 2;
  }
  // Warmup
  bench_lhs_block(in, out_l, &sink_l, iters / 4);
  bench_rhs_block(in, out_r, &sink_r, iters / 4);

  for (int b = 0; b < blocks; b++) {
    uint64_t t0, t1, l1, r1, r2, l2;
    if ((b & 1) == 0) {
      t0 = now_ns(); bench_lhs_block(in, out_l, &sink_l, iters); t1 = now_ns(); l1 = t1 - t0;
      t0 = now_ns(); bench_rhs_block(in, out_r, &sink_r, iters); t1 = now_ns(); r1 = t1 - t0;
      t0 = now_ns(); bench_rhs_block(in, out_r, &sink_r, iters); t1 = now_ns(); r2 = t1 - t0;
      t0 = now_ns(); bench_lhs_block(in, out_l, &sink_l, iters); t1 = now_ns(); l2 = t1 - t0;
    } else {
      t0 = now_ns(); bench_rhs_block(in, out_r, &sink_r, iters); t1 = now_ns(); r1 = t1 - t0;
      t0 = now_ns(); bench_lhs_block(in, out_l, &sink_l, iters); t1 = now_ns(); l1 = t1 - t0;
      t0 = now_ns(); bench_lhs_block(in, out_l, &sink_l, iters); t1 = now_ns(); l2 = t1 - t0;
      t0 = now_ns(); bench_rhs_block(in, out_r, &sink_r, iters); t1 = now_ns(); r2 = t1 - t0;
    }
    printf("PAIR %llu %llu\n", (unsigned long long)(l1 + l2), (unsigned long long)(r1 + r2));
  }
  fprintf(stderr, "SINK %llu\n", (unsigned long long)(sink_l ^ sink_r));
  return 0;
}
"""


def _wrap_bench_tu(spec: ComputeKernelSpec, src: str, side: str) -> str:
    fn_call = f"kernel_fn_{side}"
    renamed = src.replace("kernel_fn(", f"{fn_call}(")
    body = ["#include <stddef.h>", renamed, f"void bench_{side}_block(const uint8_t *in, uint8_t *out, uint64_t *sink, uint64_t iters) {{"]
    if spec.name == "varint_len_u32":
        body.append(
            f"  uint64_t acc = 0; for (uint64_t i = 0; i < iters; i++) {{"
            f"    uint32_t v; __builtin_memcpy(&v, in + ((i * 4U) & 4092U), 4);"
            f"    acc += {fn_call}(v); }} *sink = acc;"
        )
    elif spec.name == "crc32c_u32":
        body.append(
            f"  uint32_t c = 0xFFFFFFFFU; for (uint64_t i = 0; i < iters; i++) {{"
            f"    uint32_t w; __builtin_memcpy(&w, in + ((i * 4U) & 4092U), 4);"
            f"    c = {fn_call}(c, w); }} *sink = c;"
        )
    elif spec.name == "varint_decode_u32":
        body.append(
            f"  uint64_t acc = 0; for (uint64_t i = 0; i < iters; i++) {{"
            f"    acc += {fn_call}(in + ((i * 5U) % 4091U)); }} *sink = acc;"
        )
    elif spec.name == "xxh32_avalanche":
        body.append(
            f"  uint32_t h = 0x9E3779B1U; for (uint64_t i = 0; i < iters; i++) {{"
            f"    h = {fn_call}(h ^ (uint32_t)i); }} *sink = h;"
        )
    elif spec.name == "xxh64_avalanche":
        body.append(
            f"  uint64_t h = 0x9E3779B185EBCA87ULL; for (uint64_t i = 0; i < iters; i++) {{"
            f"    h = {fn_call}(h ^ i); }} *sink = h;"
        )
    elif spec.name == "dot_q8_0_i8x4":
        body.append(
            f"  int64_t acc = 0; for (uint64_t i = 0; i < iters; i++) {{"
            f"    acc += {fn_call}(in + ((i * 8U) & 4088U)); }} *sink = (uint64_t)acc;"
        )
    else:
        in_b = spec.in_bytes or 16
        out_b = spec.out_bytes or 16
        mask_in = 4096 - in_b
        mask_out = 4096 - out_b
        body.append(
            f"  uint64_t acc = 0; for (uint64_t i = 0; i < iters; i++) {{"
            f"    size_t ioff = (size_t)((i * {in_b}U) % {mask_in + 1}U);"
            f"    size_t ooff = (size_t)((i * {out_b}U) % {mask_out + 1}U);"
            f"    {fn_call}(in + ioff, out + ooff);"
            f"    acc += out[ooff]; }} *sink = acc;"
        )
    body.append("}\n")
    return "\n".join(body)


def _bootstrap_ci(ratios: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(ratios)
    med = statistics.median(ratios)
    boots = sorted(statistics.median(ratios[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return med, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main() -> int:
    tc = load_toolchain()
    results = []
    for name, spec in COMPUTE_KERNELS.items():
        proof = verify_compute_kernel(spec, tc, target_arch="arm64")
        with tempfile.TemporaryDirectory(prefix=f"popt-cbench-{name}-") as tmp_str:
            tmp = Path(tmp_str)
            lhs_c = tmp / "lhs.c"
            rhs_c = tmp / "rhs.c"
            main_c = tmp / "main.c"
            exe = tmp / "bench"
            lhs_c.write_text(_wrap_bench_tu(spec, spec.lhs_c, "lhs"), encoding="utf-8")
            rhs_c.write_text(_wrap_bench_tu(spec, spec.rhs_arm64_c, "rhs"), encoding="utf-8")
            main_c.write_text(BENCH_HARNESS, encoding="utf-8")

            base = tc.clang_host_flags() + ["-O3"]
            subprocess.run(base + ["-c", str(lhs_c), "-o", str(tmp / "lhs.o")], check=True)
            subprocess.run(
                base + list(spec.extra_clang_flags_arm64) + ["-c", str(rhs_c), "-o", str(tmp / "rhs.o")],
                check=True,
            )
            subprocess.run(base + ["-c", str(main_c), "-o", str(tmp / "main.o")], check=True)
            subprocess.run(
                tc.clang_host_flags() + [str(tmp / "lhs.o"), str(tmp / "rhs.o"), str(tmp / "main.o"), "-o", str(exe)],
                check=True,
            )

            iters = 100000 if name == "crc32c_u32" else 400000
            run = subprocess.run([str(exe), "25", str(iters)], capture_output=True, text=True, check=True)
            ratios: list[float] = []
            for line in run.stdout.splitlines():
                if line.startswith("PAIR "):
                    _, l_ns, r_ns = line.split()
                    l_v, r_v = float(l_ns), float(r_ns)
                    if r_v > 0:
                        ratios.append(l_v / r_v)
            med, lo, hi = _bootstrap_ci(ratios)
            pct = (med - 1.0) * 100.0
            verdict = "WIN" if lo > 1.01 else ("LOSS" if hi < 0.99 else "TIE")
            row = {
                "name": name,
                "domain": spec.domain,
                "proved": proof.verified,
                "lhs_insns": proof.lhs_insns,
                "rhs_insns": proof.rhs_insns,
                "speedup_x": round(med, 2),
                "speedup_pct": round(pct, 2),
                "ci95_lo_x": round(lo, 2),
                "ci95_hi_x": round(hi, 2),
                "bench_verdict": verdict,
            }
            results.append(row)
            print(
                f"{name:22s} [{spec.domain:7s}] proved={proof.verified} "
                f"insns={proof.lhs_insns}->{proof.rhs_insns} "
                f"speedup={med:.2f}x ({pct:+.1f}%, 95%CI [{lo:.2f}x,{hi:.2f}x]) {verdict}"
            )
    out_json = ROOT / "benchmarks" / "compute_challenge" / "results_m5max.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
