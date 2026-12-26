#!/usr/bin/env python3
"""Tests for F*-verified PEquiv.Footprint gate (alignment, byte coverage, straight-line) and capabilities."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PULSE_EQUIV = Path(os.environ.get("PULSE_EQUIV_ROOT", "/Users/tk/work/pulse-equiv"))
PEQUIV = PULSE_EQUIV / "build" / "pequiv"
BUNDLE_TOOL = PULSE_EQUIV / "tools" / "pequiv-bundle.py"
SPIKE_LL = REPO / "build" / "spike" / "spike_wrappers.ll"

SYNTH_IR = """\
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx27.0.0"

define i32 @lhs_unaligned16(ptr %p) {
  %v = load <16 x i8>, ptr %p, align 1
  %m = icmp slt <16 x i8> %v, zeroinitializer
  %z = zext <16 x i1> %m to <16 x i8>
  %r = call i8 @llvm.vector.reduce.or.v16i8(<16 x i8> %z)
  %res = zext i8 %r to i32
  ret i32 %res
}

define i32 @rhs_align16_ub(ptr %p) {
  %v = load <16 x i8>, ptr %p, align 16
  %m = icmp slt <16 x i8> %v, zeroinitializer
  %z = zext <16 x i1> %m to <16 x i8>
  %r = call i8 @llvm.vector.reduce.or.v16i8(<16 x i8> %z)
  %res = zext i8 %r to i32
  ret i32 %res
}

define i32 @rhs_with_branch(ptr %p) {
  %b0 = load i8, ptr %p, align 1
  %c = icmp slt i8 %b0, 0
  br i1 %c, label %hit, label %rest
hit:
  ret i32 1
rest:
  %v = load <16 x i8>, ptr %p, align 1
  %m = icmp slt <16 x i8> %v, zeroinitializer
  %z = zext <16 x i1> %m to <16 x i8>
  %r = call i8 @llvm.vector.reduce.or.v16i8(<16 x i8> %z)
  %res = zext i8 %r to i32
  ret i32 %res
}

declare i8 @llvm.vector.reduce.or.v16i8(<16 x i8>)
"""


def run_bundle(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(BUNDLE_TOOL), "--root", str(PULSE_EQUIV), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> int:
    sys.path.insert(0, str(REPO))
    from pulse_opt.cli import _drift_proof_inputs

    current, snapshot = Path("current.ll"), Path("snapshot.ll")
    assert _drift_proof_inputs("lhs", current, snapshot) == (current, snapshot)
    assert _drift_proof_inputs("rhs", current, snapshot) == (snapshot, current)
    if not SPIKE_LL.is_file():
        from pulse_opt.toolchain import load_toolchain

        tc = load_toolchain()
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "spike_prove.py"),
             "--clang", str(tc.clang), "--cpu", tc.cpu, "--pulse-equiv", str(PULSE_EQUIV)],
            check=True,
        )
    assert SPIKE_LL.is_file(), SPIKE_LL

    # 1. capabilities --json
    cap_res = subprocess.run([str(PEQUIV), "capabilities", "--json"], capture_output=True, text=True, check=True)
    caps = json.loads(cap_res.stdout)
    assert caps["schema"] == "pequiv-capabilities-v1"
    assert "lhs-implied" in caps["footprint_modes"] and "window" in caps["footprint_modes"]

    with tempfile.TemporaryDirectory(prefix="popt-fp-test-") as tmp_str:
        tmp = Path(tmp_str)
        ir_file = tmp / "fp_cases.ll"
        ir_file.write_text(SYNTH_IR, encoding="utf-8")

        # 2. Class U1 with --footprint lhs-implied MUST PASS and replay cleanly
        b_u1 = tmp / "u1_fp"
        r1 = run_bundle(
            [
                "prove-pair",
                "--a", str(SPIKE_LL), "fn_lhs_any_non_ascii16",
                "--b", str(SPIKE_LL), "fn_rhs_any_non_ascii16_swar",
                "--bytes", "16", "--fuel", "64",
                "--footprint", "lhs-implied",
                "--emit-bundle", str(b_u1),
            ]
        )
        assert r1.returncode == 0 and "Equal (checked)" in r1.stdout, f"U1 lhs-implied failed: {r1.stdout} {r1.stderr}"
        r1_rep = run_bundle(["replay-pair", "--bundle", str(b_u1)])
        assert r1_rep.returncode == 0 and "Equal (replayed)" in r1_rep.stdout

        # 3. Class S1 (scalar loop reads only byte 0 unconditionally) MUST FAIL lhs-implied, PASS window
        b_s1_bad = tmp / "s1_lhs_implied"
        r2 = run_bundle(
            [
                "prove-pair",
                "--a", str(SPIKE_LL), "fn_lhs_scalar_any_non_ascii16",
                "--b", str(SPIKE_LL), "fn_rhs_any_non_ascii16_swar",
                "--bytes", "16", "--fuel", "64",
                "--footprint", "lhs-implied",
                "--emit-bundle", str(b_s1_bad),
            ]
        )
        assert r2.returncode == 3 and "footprint contract violated" in r2.stdout and not b_s1_bad.exists(), (
            f"Class S1 should fail lhs-implied: rc={r2.returncode} {r2.stdout}"
        )

        b_s1_win = tmp / "s1_window"
        r3 = run_bundle(
            [
                "prove-pair",
                "--a", str(SPIKE_LL), "fn_lhs_scalar_any_non_ascii16",
                "--b", str(SPIKE_LL), "fn_rhs_any_non_ascii16_swar",
                "--bytes", "16", "--fuel", "64",
                "--footprint", "window",
                "--emit-bundle", str(b_s1_win),
            ]
        )
        assert r3.returncode == 0 and "Equal (checked)" in r3.stdout, f"Class S1 window failed: {r3.stdout} {r3.stderr}"

        # 4. RHS adding align 16 when LHS only has align 1 MUST BE REFUSED
        b_align = tmp / "align_ub"
        r4 = run_bundle(
            [
                "prove-pair",
                "--a", str(ir_file), "lhs_unaligned16",
                "--b", str(ir_file), "rhs_align16_ub",
                "--bytes", "16", "--fuel", "64",
                "--footprint", "lhs-implied",
                "--emit-bundle", str(b_align),
            ]
        )
        assert r4.returncode == 3 and "footprint contract violated" in r4.stdout and not b_align.exists(), (
            f"RHS align 16 UB was not rejected: rc={r4.returncode} {r4.stdout}"
        )

        # 5. RHS introducing a branch (`br`) MUST BE REFUSED
        b_br = tmp / "branch_rhs"
        r5 = run_bundle(
            [
                "prove-pair",
                "--a", str(ir_file), "lhs_unaligned16",
                "--b", str(ir_file), "rhs_with_branch",
                "--bytes", "16", "--fuel", "64",
                "--footprint", "lhs-implied",
                "--emit-bundle", str(b_br),
            ]
        )
        assert r5.returncode == 3 and "footprint contract violated" in r5.stdout and not b_br.exists(), (
            f"RHS branch was not rejected: rc={r5.returncode} {r5.stdout}"
        )

    print("PASS test_footprint: capabilities JSON, U1 lhs-implied, S1 lhs-implied reject / window pass, align-16 reject, branch reject")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
