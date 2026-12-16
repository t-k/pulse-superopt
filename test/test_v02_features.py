#!/usr/bin/env python3
"""Tests for v0.2.0 features:
1. Wide SIMD synthesis (32B YMM / 64B ZMM on AMD Zen 5 + 32B/64B NEON/SWAR on Apple M5)
2. Output-buffer SIMD transformations (`suggest-transform` with F* LRAT `--out-bytes` + solver-free replay)
3. Built-in zero-dependency CEGIS local adapter (`cegis --adapter builtin`)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"

WIDE_KERNELS_H = """\
#include <stdint.h>

static inline uint32_t scalar_ascii32(const uint8_t *p) {
  for (int i = 0; i < 32; i++) if (p[i] >= 0x80U) return 1U;
  return 0U;
}

static inline uint32_t scalar_ascii64(const uint8_t *p) {
  for (int i = 0; i < 64; i++) if (p[i] >= 0x80U) return 1U;
  return 0U;
}

static inline uint32_t scalar_json64(const uint8_t *p) {
  for (int i = 0; i < 64; i++) {
    uint8_t c = p[i];
    if (c == 0x22U || c == 0x5CU || c < 0x20U) return 1U;
  }
  return 0U;
}

static inline void scalar_tolower16(const uint8_t *in, uint8_t *out) {
  for (int i = 0; i < 16; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 65U && c <= 90U) ? (uint8_t)(c + 32U) : c;
  }
}

static inline void scalar_tolower64(const uint8_t *in, uint8_t *out) {
  for (int i = 0; i < 64; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 65U && c <= 90U) ? (uint8_t)(c + 32U) : c;
  }
}

static inline void scalar_xor16(const uint8_t *in, uint8_t *out) {
  for (int i = 0; i < 16; i++) {
    out[i] = (uint8_t)(in[i] ^ 0x5AU);
  }
}
"""


def _replay_ok(bundle_dir: str, env_nosolver: dict[str, str]) -> bool:
    rep = subprocess.run(
        [sys.executable, str(BIN), "replay", "--bundle", bundle_dir],
        capture_output=True, text=True, env=env_nosolver, check=False,
    )
    return rep.returncode == 0 and "Equal (replayed)" in rep.stdout


def main() -> int:
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-v02-") as tmp_str:
        tmp = Path(tmp_str)
        hdr = tmp / "wide.h"
        hdr.write_text(WIDE_KERNELS_H, encoding="utf-8")

        # 1. Wide SIMD: 32B & 64B on AMD Zen 5 (YMM/ZMM AVX-512) and Apple M5 (NEON/SWAR)
        for fn, nbytes, cpu, expected_substr in [
            ("scalar_ascii32", 32, "znver5", "avx512_ymm32"),
            ("scalar_ascii64", 64, "znver5", "avx512_zmm64"),
            ("scalar_json64", 64, "znver5", "avx512_zmm64"),
            ("scalar_ascii64", 64, "apple-m5", "swar64_msb"),
        ]:
            out_d = tmp / f"wide_{fn}_{cpu}"
            res = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest", str(hdr),
                    "--fn", fn, "--bytes", str(nbytes),
                    "--evidence", "user-asserted", "--cpu", cpu,
                    "--out", str(out_d), "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(res.stdout)
            assert f"{nbytes}-byte" in data["assumption_notice"], f"missing width in notice: {data['assumption_notice']}"
            wins = [c for c in data["verified_candidates"] if expected_substr in c["name"]]
            assert wins, f"{fn} ({cpu}) missing {expected_substr}: {data['verified_candidates']}"
            w0 = wins[0]
            assert _replay_ok(w0["bundle_dir"], env_nosolver)
            print(
                f"OK   wide/{fn:<14} ({cpu:<8}): {w0['name']} "
                f"insns={data['lhs_features']['insn_count']}->{w0['features']['insn_count']} "
                f"bytes={data['lhs_features']['code_bytes']}->{w0['features']['code_bytes']} [Equal (replayed)]"
            )

        # 2. Output-buffer SIMD transformations (`suggest-transform` with --out-bytes + solver-free replay)
        for fn, nbytes, cpu, expected_substr in [
            ("scalar_tolower16", 16, "apple-m5", "neon16_range_add"),
            ("scalar_tolower16", 16, "znver5", "avx512_xmm16_range_add"),
            ("scalar_tolower64", 64, "znver5", "avx512_zmm64_range_add"),
            ("scalar_xor16", 16, "apple-m5", "neon16_xor_mask"),
        ]:
            out_d = tmp / f"xf_{fn}_{cpu}"
            res = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest-transform", str(hdr),
                    "--fn", fn, "--bytes", str(nbytes), "--cpu", cpu,
                    "--out", str(out_d), "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(res.stdout)
            assert "disjoint" in data.get("contract", "") and "restrict" in data.get("contract", "")
            wins = [c for c in data["verified_candidates"] if expected_substr in c["name"]]
            assert wins, f"{fn} ({cpu}) missing {expected_substr}: {data}"
            w0 = wins[0]
            assert _replay_ok(w0["bundle_dir"], env_nosolver)
            print(
                f"OK   xform/{fn:<15} ({cpu:<8}): {w0['name']} "
                f"insns={data['lhs_features']['insn_count']}->{w0['features']['insn_count']} "
                f"bytes={data['lhs_features']['code_bytes']}->{w0['features']['code_bytes']} [Equal (replayed)]"
            )

        # 3. Built-in zero-dependency CEGIS local adapter (`--adapter builtin`) invoked from outside repo with empty PYTHONPATH
        cg_out = tmp / "cegis_builtin"
        env_clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        r_cg = subprocess.run(
            [
                sys.executable, str(BIN), "cegis",
                "--expr", "((x & m) | (y & (~m)))",
                "--params", "x,y,m",
                "--adapter", "builtin",
                "--max-rounds", "3",
                "--out", str(cg_out),
                "--json",
            ],
            cwd=str(tmp),
            env=env_clean,
            capture_output=True, text=True, check=True,
        )
        cg_data = json.loads(r_cg.stdout)
        assert cg_data["verified"] is True and cg_data["winning_expr"] is not None
        assert "^" in cg_data["winning_expr"] and "~" not in cg_data["winning_expr"], f"expected 3-op bit-select: {cg_data}"
        assert _replay_ok(cg_data["bundle_dir"], env_nosolver)
        print(f"OK   cegis/builtin     : ((x & m) | (y & (~m))) => {cg_data['winning_expr']} (rounds={cg_data['rounds']}) [Equal (replayed)]")

    print("PASS test_v02_features: 32B/64B wide SIMD + output-buffer SIMD transforms + built-in CEGIS adapter verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
