#!/usr/bin/env python3
"""Pre-Phase 0 spike: verify LLVM 22 -O3 -mcpu=apple-m5 IR with pulse-equiv Checked mode."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

WRAPPER_C = """\
#include "spike_kernels.h"

uint32_t fn_lhs_any_non_ascii16(const uint8_t *p) { return lhs_any_non_ascii16(p); }
uint32_t fn_rhs_any_non_ascii16_swar(const uint8_t *p) { return rhs_any_non_ascii16_swar(p); }
uint32_t fn_lhs_scalar_any_non_ascii16(const uint8_t *p) { return lhs_scalar_any_non_ascii16(p); }
uint32_t fn_lhs_any_zero_or_slash16(const uint8_t *p) { return lhs_any_zero_or_slash16(p); }
uint32_t fn_rhs_any_zero_or_slash16_umaxv(const uint8_t *p) { return rhs_any_zero_or_slash16_umaxv(p); }
uint32_t fn_lhs_any_json_special16(const uint8_t *p) { return lhs_any_json_special16(p); }
uint32_t fn_rhs_any_json_special16_umaxv(const uint8_t *p) { return rhs_any_json_special16_umaxv(p); }
uint32_t fn_rhs_any_json_special16_shrn(const uint8_t *p) { return rhs_any_json_special16_shrn(p); }
uint32_t fn_bad_any_non_ascii16_missing_byte15(const uint8_t *p) { return bad_any_non_ascii16_missing_byte15(p); }
uint32_t fn_bad_any_json_special16_wrong_bound(const uint8_t *p) { return bad_any_json_special16_wrong_bound(p); }
"""

PAIRS = [
    ("U1: any_non_ascii16 (NEON vs SWAR)", "fn_lhs_any_non_ascii16", "fn_rhs_any_non_ascii16_swar", "Equal"),
    ("S1: scalar_any_non_ascii16 (Scalar vs SWAR)", "fn_lhs_scalar_any_non_ascii16", "fn_rhs_any_non_ascii16_swar", "Equal"),
    ("U2: any_zero_or_slash16 (NEON vs umaxv)", "fn_lhs_any_zero_or_slash16", "fn_rhs_any_zero_or_slash16_umaxv", "Equal"),
    ("U3a: any_json_special16 (NEON vs umaxv)", "fn_lhs_any_json_special16", "fn_rhs_any_json_special16_umaxv", "Equal"),
    ("U3b: any_json_special16 (NEON vs shrn)", "fn_lhs_any_json_special16", "fn_rhs_any_json_special16_shrn", "Equal"),
    ("NEG1: missing byte15 (must reject)", "fn_lhs_any_non_ascii16", "fn_bad_any_non_ascii16_missing_byte15", "NotEqual"),
    ("NEG2: json wrong bound (must reject)", "fn_lhs_any_json_special16", "fn_bad_any_json_special16_wrong_bound", "NotEqual"),
]


def count_asm_insns(asm_path: Path, fn_name: str) -> int:
    lines = asm_path.read_text(encoding="utf-8").splitlines()
    sym = f"_{fn_name}:"
    in_fn = False
    count = 0
    for line in lines:
        s = line.strip()
        if s.startswith(sym):
            in_fn = True
            continue
        if in_fn:
            if s.startswith(".cfi_endproc") or (
                s.endswith(":") and not s.startswith("L") and not s.startswith(".") and not s.startswith(";")
            ):
                break
            if not s or s.startswith(".") or s.startswith(";") or s.startswith("//") or s.endswith(":"):
                continue
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clang", default="/opt/homebrew/opt/llvm@22/bin/clang")
    parser.add_argument("--cpu", default="apple-m5")
    parser.add_argument("--pulse-equiv", default="/Users/tk/work/pulse-equiv")
    parser.add_argument("--fuel", default="64")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    build_dir = repo / "build" / "spike"
    build_dir.mkdir(parents=True, exist_ok=True)

    wrapper_c = build_dir / "spike_wrappers.c"
    wrapper_c.write_text(WRAPPER_C, encoding="utf-8")

    ll_path = build_dir / "spike_wrappers.ll"
    asm_path = build_dir / "spike_wrappers.s"
    inc_dir = repo / "benchmarks" / "spike"

    sdk_path = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    common_flags = [
        args.clang,
        "-isysroot",
        sdk_path,
        "-O3",
        "-fno-strict-aliasing",
        f"-mcpu={args.cpu}",
        f"-I{inc_dir}",
        str(wrapper_c),
    ]
    subprocess.run(common_flags + ["-S", "-emit-llvm", "-o", str(ll_path)], check=True)
    subprocess.run(common_flags + ["-S", "-o", str(asm_path)], check=True)

    check_pair = Path(args.pulse_equiv) / "tools" / "check-pair.sh"
    if not check_pair.is_file():
        print(f"FAIL check-pair.sh not found: {check_pair}", file=sys.stderr)
        return 1

    all_ok = True
    print(f"{'Case':<45} {'Asm(L->R)':<11} {'Expected':<10} {'Verdict':<24} {'Time':>7}")
    print("-" * 102)
    for label, lhs, rhs, expected in PAIRS:
        l_insns = count_asm_insns(asm_path, lhs)
        r_insns = count_asm_insns(asm_path, rhs)
        t0 = time.monotonic()
        res = subprocess.run(
            [str(check_pair), str(ll_path), lhs, str(ll_path), rhs, "16", args.fuel],
            capture_output=True,
            text=True,
            cwd=args.pulse_equiv,
            check=False,
        )
        dt = time.monotonic() - t0
        combined = (res.stdout + "\n" + res.stderr).strip()
        verdict_line = ""
        for line in combined.splitlines():
            if "Equal" in line or "Refused" in line or "Unknown" in line or "verdict" in line.lower():
                verdict_line = line.strip()
        if not verdict_line:
            verdict_line = combined.splitlines()[-1] if combined else f"exit={res.returncode}"

        if expected == "Equal":
            ok = res.returncode == 0 and "Equal (checked)" in combined
        else:
            ok = res.returncode == 1 and "NotEqual" in combined

        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"{label:<45} {l_insns:>2} -> {r_insns:<5} {expected:<10} {verdict_line[:24]:<24} {dt:>6.2f}s [{status}]")
        if not ok:
            print("  --- output ---")
            for l in combined.splitlines()[-10:]:
                print("  ", l)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
