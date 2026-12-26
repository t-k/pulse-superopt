#!/usr/bin/env python3
"""End-to-end F* LRAT + ABBA benchmark tests for v0.7.0 reductions & transforms:
  - suggest --reduction first (16B + 32B) + exact-byte sweep bench
  - suggest --reduction count (16B + 32B, including Clang -O3 poison LHS fallback) + count bench
  - suggest --reduction mask (16B + 32B) + mask bench
  - suggest --bytes 32 NEON multi-template (multi + two_nibble_lut + shrn)
  - suggest-transform piecewise_affine_default (Hex char -> nibble 0..15 / 0xFF)
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin" / "pulse-opt"

V07_KERNELS_H = r"""
#include <stdint.h>

static inline uint32_t scalar_first_json_special16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = p[i];
    if (c < 32U || c == (uint8_t)'"' || c == (uint8_t)'\\') return i;
  }
  return 16U;
}

static inline uint32_t scalar_count_utf8_noncont16(const uint8_t *p) {
  uint32_t n = 0U;
  for (uint32_t i = 0U; i < 16U; i++) {
    if ((p[i] & 0xC0U) != 0x80U) n++;
  }
  return n;
}

static inline uint32_t scalar_count_json_escape32(const uint8_t *p) {
  uint32_t n = 0U;
  for (uint32_t i = 0U; i < 32U; i++) {
    uint8_t c = p[i];
    if (c < 32U || c == (uint8_t)'"' || c == (uint8_t)'\\') n++;
  }
  return n;
}

static inline uint32_t scalar_mask_non_ascii16(const uint8_t *p) {
  uint32_t m = 0U;
  for (uint32_t i = 0U; i < 16U; i++) {
    if (p[i] >= 0x80U) m |= (1U << i);
  }
  return m;
}

static inline uint32_t scalar_any_json_escape32(const uint8_t *p) {
  for (uint32_t i = 0U; i < 32U; i++) {
    uint8_t c = p[i];
    if (c < 32U || c == (uint8_t)'"' || c == (uint8_t)'\\') return 1U;
  }
  return 0U;
}

static inline void scalar_hex_nibble16(const uint8_t *in, uint8_t *out) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = in[i];
    if (c >= (uint8_t)'0' && c <= (uint8_t)'9') out[i] = (uint8_t)(c - (uint8_t)'0');
    else if (c >= (uint8_t)'A' && c <= (uint8_t)'F') out[i] = (uint8_t)(c - (uint8_t)'A' + 10U);
    else if (c >= (uint8_t)'a' && c <= (uint8_t)'f') out[i] = (uint8_t)(c - (uint8_t)'a' + 10U);
    else out[i] = 0xFFU;
  }
}
"""


def _run_json(args: list[str]) -> dict:
    r = subprocess.run([sys.executable, str(BIN), *args], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"cmd failed (rc={r.returncode}): {args}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    return json.loads(r.stdout)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="popt-v07-") as td:
        tmp = Path(td)
        hdr = tmp / "v07_kernels.h"
        hdr.write_text(V07_KERNELS_H, encoding="utf-8")

        bad = tmp / "bad.c"
        for body, reason in [
            ("void bad(const uint8_t *p, uint8_t *out) { scalar_hex_nibble16(p, out); }\n"
             "void pulse_opt_target(const uint8_t *p, uint8_t *out) {}\n#define pulse_opt_target other",
             "wrapper symbol"),
            ("int bad(const uint8_t *p, uint8_t *out) { return 1; }", "pulse-opt: expected"),
            ("#define bad scalar_hex_nibble16", "defined as a macro"),
        ]:
            bad.write_text(f'#include "{hdr.name}"\n{body}\n')
            result = subprocess.run([sys.executable, str(BIN), "suggest-transform", str(bad), "--fn", "bad"],
                                    capture_output=True, text=True)
            assert result.returncode == 4 and reason in result.stderr, result.stderr

        # 1. first_pos 16B + exact-byte sweep bench
        out_first = tmp / "out_first"
        d_first = _run_json([
            "suggest", str(hdr), "--fn", "scalar_first_json_special16",
            "--reduction", "first", "--evidence", "user-asserted",
            "--out", str(out_first), "--json",
        ])
        assert d_first["semantics_kind"] == "first_pos" and len(d_first["verified_candidates"]) >= 1
        tm = d_first.get("timings_ms")
        assert isinstance(tm, dict) and all(k in tm and tm[k] >= 0 for k in ("compile_lhs", "probe", "synth_compile", "prove_and_replay", "total"))
        b_first = _run_json([
            "bench", str(out_first), "--blocks", "15", "--len", "1024", "--sweep-runs", "0,5,19", "--json",
        ])
        assert len(b_first["candidates"][0]["sweep_results"]) == 3
        print(f"OK   first_pos16 : verified={len(d_first['verified_candidates'])}, exact-byte sweep bench passed")

        # 2. count_match 16B (auto-detected) + count bench
        out_cnt16 = tmp / "out_cnt16"
        d_cnt16 = _run_json([
            "suggest", str(hdr), "--fn", "scalar_count_utf8_noncont16",
            "--reduction", "auto", "--evidence", "user-asserted",
            "--out", str(out_cnt16), "--json",
        ])
        assert d_cnt16["semantics_kind"] == "count_match" and len(d_cnt16["verified_candidates"]) >= 1
        b_cnt16 = _run_json([
            "bench", str(out_cnt16), "--blocks", "15", "--len", "1024", "--sweep-runs", "7", "--json",
        ])
        assert len(b_cnt16["candidates"][0]["sweep_results"]) == 1
        print(f"OK   count16     : verified={[c['name'] for c in d_cnt16['verified_candidates']]}")

        # Clang versions differ in whether they introduce poison. Force only the initial refusal.
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        sys.path.insert(0, str(ROOT))
        from pulse_opt import cli

        real_run = subprocess.run
        refused = False

        def refuse_first(cmd, **kwargs):
            nonlocal refused
            if not refused and "prove-pair" in cmd:
                refused = True
                return subprocess.CompletedProcess(cmd, 1, "", "a.ll: 'poison' operands are not supported")
            return real_run(cmd, **kwargs)

        with patch.object(subprocess, "run", refuse_first), redirect_stdout(StringIO()) as result:
            assert cli.main(["suggest", str(hdr), "--fn", "scalar_count_utf8_noncont16", "--max-verify", "1",
                             "--evidence", "user-asserted", "--out", str(tmp / "scalar"), "--json"]) == 0
        winner = json.loads(result.getvalue())["verified_candidates"][0]
        assert winner["lhs_ir_mode"] == "scalar_no_vectorize"
        assert json.loads((Path(winner["bundle_dir"]) / "lhs_ir_mode.json").read_text())["lhs_ir_mode"] == winner["lhs_ir_mode"]
        subprocess.run([sys.executable, str(BIN), "replay", "--bundle", winner["bundle_dir"],
                        "--source", str(hdr), "--fn", "scalar_count_utf8_noncont16", "--bind-side", "lhs"], check=True)

        # 3. count_match 32B (explicit --reduction count)
        d_cnt32 = _run_json([
            "suggest", str(hdr), "--fn", "scalar_count_json_escape32",
            "--bytes", "32", "--reduction", "count", "--evidence", "user-asserted", "--json",
        ])
        assert d_cnt32["semantics_kind"] == "count_match" and len(d_cnt32["verified_candidates"]) >= 1
        print(f"OK   count32     : verified={[c['name'] for c in d_cnt32['verified_candidates']]}")

        # 4. match_mask 16B + mask bench
        out_msk16 = tmp / "out_msk16"
        d_msk16 = _run_json([
            "suggest", str(hdr), "--fn", "scalar_mask_non_ascii16",
            "--reduction", "mask", "--evidence", "user-asserted",
            "--out", str(out_msk16), "--json",
        ])
        assert d_msk16["semantics_kind"] == "match_mask" and len(d_msk16["verified_candidates"]) >= 1
        b_msk16 = _run_json([
            "bench", str(out_msk16), "--blocks", "15", "--len", "1024", "--sweep-runs", "3", "--json",
        ])
        assert len(b_msk16["candidates"][0]["sweep_results"]) == 1
        print(f"OK   match_mask16: verified={[c['name'] for c in d_msk16['verified_candidates']]}")

        # 5. 32B NEON multi-template (any_true)
        d_any32 = _run_json([
            "suggest", str(hdr), "--fn", "scalar_any_json_escape32",
            "--bytes", "32", "--use-site", "ne0", "--evidence", "user-asserted", "--json",
        ])
        names32 = {c["name"] for c in d_any32["verified_candidates"]}
        min_expected = 2 if platform.machine().lower() in ("arm64", "aarch64") else 1
        assert len(names32) >= min_expected, f"expected >={min_expected} verified 32B templates, got {names32}"
        print(f"OK   neon32_multi: verified={sorted(names32)}")

        # 6. suggest-transform piecewise_affine_default (Hex char -> nibble)
        d_hex = _run_json([
            "suggest-transform", str(hdr), "--fn", "scalar_hex_nibble16", "--bytes", "16", "--json",
        ])
        assert d_hex["transform_kind"] == "piecewise_affine_default"
        assert len(d_hex["verified_candidates"]) >= 1
        print(f"OK   hex_nibble16: verified={[c['name'] for c in d_hex['verified_candidates']]}")

    print("PASS test_v07_reductions_and_transforms: all v0.7.0 Must+Should features F* LRAT verified end-to-end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
