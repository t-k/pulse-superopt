#!/usr/bin/env python3
"""End-to-end F* LRAT tests for v0.8.0 frontier features:
  1. suggest-span-count: arbitrary-length count loop + 16B block LRAT + 32B 2-block additivity LRAT
  2. fuse-scans --mode mask: single-load 3-mask JSON Stage-1 fusion (quote + backslash + structural) -> uint64_t
  3. suggest-stateful: JSON in_string toggle (prefix-XOR) + backslash escape-parity (16B + 32B composition LRAT)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin" / "pulse-opt"

V08_KERNELS_H = r"""
#include <stddef.h>
#include <stdint.h>

/* 1. Arbitrary-length UTF-8 non-continuation byte counter (suggest-span-count) */
static inline size_t utf8_count_noncont_span(const uint8_t *p, size_t len) {
  size_t total = 0U;
  for (size_t i = 0U; i < len; i++) {
    if ((p[i] & 0xC0U) != 0x80U) total++;
  }
  return total;
}

/* 2. Three JSON Stage-1 16-bit lane masks (fuse-scans --mode mask) */
static inline uint32_t json_mask_quote16(const uint8_t *p) {
  uint32_t m = 0U;
  for (uint32_t i = 0U; i < 16U; i++) if (p[i] == (uint8_t)'"') m |= (1U << i);
  return m;
}
static inline uint32_t json_mask_backslash16(const uint8_t *p) {
  uint32_t m = 0U;
  for (uint32_t i = 0U; i < 16U; i++) if (p[i] == (uint8_t)'\\') m |= (1U << i);
  return m;
}
static inline uint32_t json_mask_structural16(const uint8_t *p) {
  uint32_t m = 0U;
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = p[i];
    if (c == '{' || c == '}' || c == '[' || c == ']' || c == ':' || c == ',') m |= (1U << i);
  }
  return m;
}

/* 3a. Stateful 16B JSON in-string toggle (prefix-XOR with carry_in) */
static inline uint32_t json_in_string_block16(const uint8_t *p, uint32_t carry_in) {
  uint32_t st = carry_in & 1U;
  uint32_t mask = 0U;
  for (uint32_t i = 0U; i < 16U; i++) {
    st ^= (p[i] == (uint8_t)'"') ? 1U : 0U;
    mask |= (st << i);
  }
  return (st << 16) | mask;
}

/* 3b. Stateful 16B JSON backslash escape-chain parity (with carry_in) */
static inline uint32_t json_escape_parity_block16(const uint8_t *p, uint32_t carry_in) {
  uint32_t st = carry_in & 1U;
  uint32_t mask = 0U;
  for (uint32_t i = 0U; i < 16U; i++) {
    mask |= (st << i);
    st = (p[i] == (uint8_t)'\\') ? (st ^ 1U) : 0U;
  }
  return (st << 16) | mask;
}
"""


def _run_json(args: list[str]) -> dict:
    r = subprocess.run([sys.executable, str(BIN), *args], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"cmd failed (rc={r.returncode}): {args}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    return json.loads(r.stdout)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="popt-v08-") as td:
        tmp = Path(td)
        hdr = tmp / "v08_kernels.h"
        hdr.write_text(V08_KERNELS_H, encoding="utf-8")

        bad = tmp / "bad.c"
        for body, reason in [("uint64_t bad(const uint8_t *p, uint32_t c) { return 1ULL << 40; }", "pulse-opt: expected"), ("#define bad json_in_string_block16", "defined as a macro")]:
            bad.write_text(f'#include "{hdr.name}"\n{body}\n')
            result = subprocess.run([sys.executable, str(BIN), "suggest-stateful", str(bad), "--fn", "bad"],
                                    capture_output=True, text=True)
            assert result.returncode == 4 and reason in result.stderr, result.stderr

        # 1. suggest-span-count (16B block + 32B 2-block additivity F* LRAT -> BLOCK-ONLY rc=3)
        r_sc = subprocess.run(
            [
                sys.executable, str(BIN), "suggest-span-count", str(hdr), "--fn", "utf8_count_noncont_span",
                "--bytes", "16", "--out", str(tmp / "out_sc"), "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_sc.returncode == 3, f"expected BLOCK-ONLY rc=3: {r_sc.stdout}{r_sc.stderr}"
        d_sc = json.loads(r_sc.stdout)
        assert d_sc["verdict"] == "BLOCK-ONLY" and d_sc["verified_candidates"] == []
        assert d_sc["block_verified_candidates"], f"expected block-verified span-count candidate: {d_sc}"
        assert d_sc["block_verified_candidates"][0]["additivity_2block_proved"] is True
        print(f"OK   span-count      : block_verified={d_sc['block_verified_candidates'][0]['name']}, 2-block additivity F* LRAT proved (BLOCK-ONLY rc=3)")

        # 2. fuse-scans --mode mask (3 JSON masks from single load -> uint64_t)
        d_fm = _run_json([
            "fuse-scans", str(hdr),
            "--fns", "json_mask_quote16,json_mask_backslash16,json_mask_structural16",
            "--mode", "mask", "--bytes", "16", "--evidence", "user-asserted",
            "--out", str(tmp / "out_fm"), "--json",
        ])
        assert d_fm["verified"] is True and len(d_fm["projections"]) == 3
        assert all(p["verified"] for p in d_fm["projections"])
        print(
            f"OK   fuse-masks      : 3 masks fused ({d_fm['separate_total_insns']}->{d_fm['fused_insns']} insns, "
            f"{d_fm['separate_total_bytes']}->{d_fm['fused_bytes']} B), all 3 projections F* LRAT proved"
        )

        # 3a. suggest-stateful: toggle_prefix_xor (JSON in_string)
        d_st1 = _run_json([
            "suggest-stateful", str(hdr), "--fn", "json_in_string_block16",
            "--out", str(tmp / "out_st1"), "--json",
        ])
        assert d_st1["state_kind"] == "toggle_prefix_xor" and d_st1["verified_candidates"]
        w1 = d_st1["verified_candidates"][0]
        assert w1["composition_2block_proved"] is True
        print(
            f"OK   stateful/xor    : {w1['name']} (insns {d_st1['lhs_features']['insn_count']}->{w1['features']['insn_count']}, "
            "16B + 32B composition F* LRAT proved)"
        )

        # 3b. suggest-stateful: escape_parity (JSON backslash escape-chain)
        d_st2 = _run_json([
            "suggest-stateful", str(hdr), "--fn", "json_escape_parity_block16",
            "--out", str(tmp / "out_st2"), "--json",
        ])
        assert d_st2["state_kind"] == "escape_parity" and d_st2["verified_candidates"]
        w2 = d_st2["verified_candidates"][0]
        assert w2["composition_2block_proved"] is True
        print(
            f"OK   stateful/escape : {w2['name']} (insns {d_st2['lhs_features']['insn_count']}->{w2['features']['insn_count']}, "
            "16B + 32B composition F* LRAT proved)"
        )

    print("PASS test_v08_frontier: all 3 v0.8.0 frontier pillars F* LRAT verified end-to-end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
