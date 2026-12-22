#!/usr/bin/env python3
"""Tests for v0.3 Extension 2: 2-nibble NEON TBL LUT, arbitrary x86 intervals, pure AVX2 32B, and LUT/multi-range transforms."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"

FIXTURE_H = """\
#include <stdint.h>

static inline uint32_t scalar_any_csv_delim16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) {
    uint8_t c = p[i];
    if (c == ',' || c == '"' || c == '\\r' || c == '\\n') return 1U;
  }
  return 0U;
}

static inline uint32_t scalar_any_lower16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) {
    if (p[i] >= 'a' && p[i] <= 'z') return 1U;
  }
  return 0U;
}

static inline uint32_t scalar_any_lower32(const uint8_t *p) {
  for (int i = 0; i < 32; i++) {
    if (p[i] >= 'a' && p[i] <= 'z') return 1U;
  }
  return 0U;
}

static inline void scalar_hex_enc16(const uint8_t *in, uint8_t *out) {
  for (int i = 0; i < 16; i++) {
    uint8_t n = in[i] & 0x0FU;
    out[i] = (uint8_t)(n < 10U ? ('0' + n) : ('a' + (n - 10U)));
  }
}

static inline void scalar_swapcase16(const uint8_t *in, uint8_t *out) {
  for (int i = 0; i < 16; i++) {
    uint8_t c = in[i];
    if (c >= 'A' && c <= 'Z') out[i] = (uint8_t)(c + 32U);
    else if (c >= 'a' && c <= 'z') out[i] = (uint8_t)(c - 32U);
    else out[i] = c;
  }
}
"""


def main() -> int:
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-v03-e2-") as tmp_str:
        tmp = Path(tmp_str)
        hdr = tmp / "lut_avx2.h"
        hdr.write_text(FIXTURE_H, encoding="utf-8")

        # 1. AArch64 2-nibble NEON TBL LUT on 4-interval CSV delimiter set
        out_csv = tmp / "csv"
        r_csv = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(hdr),
                "--fn", "scalar_any_csv_delim16", "--evidence", "user-asserted",
                "--cpu", "apple-m5", "--out", str(out_csv), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_csv = json.loads(r_csv.stdout)
        names_csv = [c["name"] for c in d_csv["verified_candidates"]]
        assert any("two_nibble_lut" in n for n in names_csv), f"missing two_nibble_lut: {names_csv}"
        top_csv = d_csv["verified_candidates"][0]
        r_rep = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", top_csv["bundle_dir"]],
            capture_output=True, text=True, env=env_nosolver, check=False,
        )
        assert r_rep.returncode == 0 and "Equal (replayed)" in r_rep.stdout
        print(f"OK   lut/csv_delim16   : {top_csv['name']} insns={d_csv['lhs_features']['insn_count']}->{top_csv['features']['insn_count']} [Equal (replayed)]")

        # 2. x86-64 arbitrary interval [a-z] on SSE2 (x86-64-v3) & AVX-512 (znver5)
        for cpu, expect_avx512 in (("x86-64-v3", False), ("znver5", True)):
            out_lo = tmp / f"lower16_{cpu}"
            r_lo = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest", str(hdr),
                    "--fn", "scalar_any_lower16", "--evidence", "user-asserted",
                    "--cpu", cpu, "--out", str(out_lo), "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            d_lo = json.loads(r_lo.stdout)
            assert d_lo["verified_candidates"], f"no verified candidate for [a-z] on {cpu}"
            top_lo = d_lo["verified_candidates"][0]
            if expect_avx512:
                assert top_lo["features"]["avx512_insns"] > 0
            else:
                assert top_lo["features"]["avx512_insns"] == 0
            print(f"OK   x86/lower16 ({cpu:9s}): {top_lo['name']} insns={d_lo['lhs_features']['insn_count']}->{top_lo['features']['insn_count']}")

        # 3. Pure AVX2 32B (x86-64-v3, avx512_insns == 0)
        out_a2 = tmp / "lower32_avx2"
        r_a2 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(hdr),
                "--fn", "scalar_any_lower32", "--bytes", "32", "--evidence", "user-asserted",
                "--cpu", "x86-64-v3", "--out", str(out_a2), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_a2 = json.loads(r_a2.stdout)
        assert d_a2["verified_candidates"], "pure AVX2 32B failed"
        top_a2 = d_a2["verified_candidates"][0]
        assert top_a2["name"] == "x86_avx2_ymm32__x86_movemask" and top_a2["features"]["avx512_insns"] == 0
        r_rep2 = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", top_a2["bundle_dir"]],
            capture_output=True, text=True, env=env_nosolver, check=False,
        )
        assert r_rep2.returncode == 0 and "Equal (replayed)" in r_rep2.stdout
        print(f"OK   avx2/lower32      : {top_a2['name']} insns={d_a2['lhs_features']['insn_count']}->{top_a2['features']['insn_count']} avx512=0 [Equal (replayed)]")

        # 4. Output-buffer transforms: hex_enc16 (low_nibble_lut16) & swapcase16 (multi_range_add)
        for fn, cpu, expect_kind in (
            ("scalar_hex_enc16", "apple-m5", "low_nibble_lut16"),
            ("scalar_swapcase16", "apple-m5", "multi_range_add"),
            ("scalar_swapcase16", "znver5", "multi_range_add"),
        ):
            out_xf = tmp / f"xf_{fn}_{cpu}"
            r_xf = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest-transform", str(hdr),
                    "--fn", fn, "--bytes", "16", "--cpu", cpu, "--out", str(out_xf), "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            d_xf = json.loads(r_xf.stdout)
            assert d_xf["transform_kind"] == expect_kind, f"{fn}/{cpu}: {d_xf}"
            assert d_xf["verified_candidates"], f"no verified candidate for {fn}/{cpu}"
            top_xf = d_xf["verified_candidates"][0]
            assert top_xf["proof_verdict"] == "Equal (checked+replayed)", f"unexpected verdict: {top_xf}"
            print(f"OK   xform/{fn:17s} ({cpu:8s}): {top_xf['name']} insns={d_xf['lhs_features']['insn_count']}->{top_xf['features']['insn_count']} [{top_xf['proof_verdict']}]")

    print("PASS test_v03_lut_avx2: 2-nibble NEON LUT + arbitrary x86 intervals + pure AVX2 32B + LUT/multi-range transforms verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
