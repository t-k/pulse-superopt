#!/usr/bin/env python3
"""Phase 0 end-to-end tests for G1 synthesizer and `pulse-opt suggest`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
SPIKE_H = REPO / "benchmarks" / "spike" / "spike_kernels.h"

sys.path.insert(0, str(REPO))
from pulse_opt.g1_synth import solve_nibble_cmeq_lut, solve_single_cmp, synthesize_candidates
from pulse_opt.ir_pipeline import validate_c_identifier


def run_suggest(args: list[str]) -> dict:
    res = subprocess.run(
        [sys.executable, str(BIN), "suggest", *args, "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def main() -> int:
    # 1. Unit tests for classifier solvers
    assert solve_single_cmp(set(range(0x80, 0x100))) is not None
    assert solve_single_cmp({0x2F}) is not None
    assert solve_single_cmp({0x00, 0x2F}) is None  # requires 2 comparisons or LUT
    lut_res = solve_nibble_cmeq_lut({0x00, 0x2F})
    assert lut_res is not None
    assert solve_nibble_cmeq_lut({0x00, 0x10}) is None  # same low nibble -> unsolvable by single cmeq LUT

    with tempfile.TemporaryDirectory(prefix="popt-suggest-test-") as tmp_str:
        tmp = Path(tmp_str)

        # 2. Class U1: automatically synthesize SWAR 4-insn version for baseline_first_non_ascii16 != 16U
        out_u1 = tmp / "u1"
        r_u1 = run_suggest(
            [
                str(SPIKE_H),
                "--fn", "baseline_first_non_ascii16",
                "--use-site", "ne16",
                "--evidence", "lhs-implied",
                "--out", str(out_u1),
            ]
        )
        assert len(r_u1["verified_candidates"]) >= 1, f"U1 found no verified winner: {r_u1}"
        top_u1 = r_u1["verified_candidates"][0]
        assert top_u1["name"] == "swar_msb__any_swar"
        assert top_u1["features"]["insn_count"] == 5 and top_u1["comparison"]["insn_delta"] == -4
        assert top_u1["features"]["vec_gpr_xfers"] == 0
        assert Path(top_u1["bundle_dir"]).is_dir() and Path(top_u1["patch_file"]).is_file()

        # Verify solver-free replay via `pulse-opt replay` with stripped PATH
        env = dict(os.environ)
        env["PATH"] = "/usr/bin:/bin"
        rep = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", top_u1["bundle_dir"]],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert rep.returncode == 0 and "Equal (replayed)" in rep.stdout, f"replay failed: {rep.stdout} {rep.stderr}"

        # 3. Class U3: automatically synthesize fused umaxv/shrn for baseline_first_json_special16 != 16U
        out_u3 = tmp / "u3"
        r_u3 = run_suggest(
            [
                str(SPIKE_H),
                "--fn", "baseline_first_json_special16",
                "--use-site", "ne16",
                "--evidence", "lhs-implied",
                "--out", str(out_u3),
            ]
        )
        assert len(r_u3["verified_candidates"]) >= 1, f"U3 found no verified winner: {r_u3}"
        top_u3 = r_u3["verified_candidates"][0]
        assert top_u3["comparison"]["insn_delta"] <= -3

        # 4. Class S1: scalar loop -> SWAR under user-asserted 16B window contract
        r_s1 = run_suggest(
            [
                str(SPIKE_H),
                "--fn", "lhs_scalar_any_non_ascii16",
                "--use-site", "none",
                "--evidence", "user-asserted",
            ]
        )
        assert "USER-ASSERTED" in r_s1["assumption_notice"]
        assert len(r_s1["verified_candidates"]) >= 1
        assert r_s1["verified_candidates"][0]["name"] == "swar_msb__any_swar"
        assert r_s1["verified_candidates"][0]["features"]["insn_count"] == 5

        # 5. Class K negative control: standalone baseline_first_non_ascii16 (no use-site) has no better candidate
        r_k = run_suggest(
            [
                str(SPIKE_H),
                "--fn", "baseline_first_non_ascii16",
                "--use-site", "none",
                "--evidence", "lhs-implied",
            ]
        )
        assert len(r_k["verified_candidates"]) == 0, f"Class K unexpectedly found winner: {r_k['verified_candidates']}"

        # 6. Existing --out without --force must be refused without clobbering
        r_dup = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(SPIKE_H),
                "--fn", "baseline_first_non_ascii16", "--use-site", "ne16",
                "--out", str(out_u1),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_dup.returncode == 4 and (out_u1 / "result.json").is_file()

        # 7. Empty/full hit-set constant candidates and trailing-newline identifier guard
        assert len(synthesize_candidates("any_true", set())) == 1
        assert len(synthesize_candidates("any_true", set(range(256)))) == 1
        try:
            validate_c_identifier("foo\n", "test")
            raise AssertionError("trailing newline should be rejected")
        except ValueError:
            pass

    print(
        "PASS test_g1_suggest: solver unit tests, U1 auto-SWAR (9->5) + solver-free replay, "
        "U3 auto-json_special (16->13), S1 scalar->SWAR (35->5), Class K (0 winners), --out guard & const cands"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
