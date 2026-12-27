#!/usr/bin/env python3
"""Tests for Extension 4: R1 Directional Refinement SAT/SMT Miter (`pulse-opt refine`).

Executes every row of `build/pict/r1_refine.tsv` (falling back to `r1_refine.seed.tsv` when
`pict` is unavailable in minimal CI runners) and verifies:
- R01 (poison -> concrete): `add nsw` <= `add` is Refined (unsat) + `z3 -smt2 miter.smt2` exits 0
- R02 (concrete -> poison): `add` <= `add nsw` is Refuted (sat) with `R02_concrete_to_poison`
- R06 (poison -> immediate UB): `add nsw` <= `udiv` and `ret poison` <= `noundef ret poison` are Refuted (`R06_poison_to_ub`)
- `sdiv` `INT_MIN / -1` immediate UB vs concrete
- Real C source `.c` auto-compilation: signed `(x + 1) + 1` <= unsigned `x + 2U`
- Fail-closed rejections: `undef`, post-`ret` instruction, illegal flag `and nsw`, multi-block CFG
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
from unittest import TestCase
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
BIN = REPO / "bin" / "pulse-opt"
PICT_TSV = REPO / "build" / "pict" / "r1_refine.tsv"
SEED_TSV = REPO / "verification" / "pict" / "r1_refine.seed.tsv"


def _ensure_pict_rows() -> list[dict[str, str]]:
    if not PICT_TSV.is_file():
        if shutil.which("pict"):
            PICT_TSV.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                [
                    "pict",
                    str(REPO / "verification" / "pict" / "r1_refine.pict"),
                    f"/e:{SEED_TSV}",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            PICT_TSV.write_text(res.stdout, encoding="utf-8")
        else:
            with SEED_TSV.open("r", encoding="utf-8") as fh:
                return list(csv.DictReader(fh, delimiter="\t"))
    with PICT_TSV.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _make_ll_fn(name: str, kind: str, width: int) -> str:
    ty = f"i{width}"
    if kind in ("concrete", "same_concrete"):
        return f"define {ty} @{name}({ty} %x) {{\n  %r = add {ty} %x, 1\n  ret {ty} %r\n}}\n"
    if kind == "diff_concrete":
        return f"define {ty} @{name}({ty} %x) {{\n  %r = add {ty} %x, 2\n  ret {ty} %r\n}}\n"
    if kind == "poison_nsw":
        return f"define {ty} @{name}({ty} %x) {{\n  %r = add nsw {ty} %x, 1\n  ret {ty} %r\n}}\n"
    if kind == "ub_sdiv":
        imax = (1 << (width - 1)) - 1
        return (
            f"define {ty} @{name}({ty} %x) {{\n"
            f"  %d = sub {ty} %x, {imax}\n"
            f"  %q = sdiv {ty} 1, %d\n"
            f"  %r = add {ty} %x, 1\n"
            f"  ret {ty} %r\n"
            f"}}\n"
        )
    raise ValueError(f"unknown kind: {kind}")


def test_abi_extensions() -> None:
    from pulse_opt.r1_refine import prove_r1_refinement

    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.ll", Path(td) / "b.ll"
        template = "define {} i8 @f(i8 %x, i8 {} %y) {{\n  ret i8 %x\n}}\n"
        for ret, arg in [("zeroext", "returned zeroext"), ("signext", "zeroext"), ("zeroext", "signext"),
                         ("zeroext", ""), ("", "zeroext"), ("zeroext", "zeroext")]:
            a.write_text(template.format("zeroext", "zeroext"))
            b.write_text(template.format(ret, arg))
            verdict = prove_r1_refinement(a, "f", b, "f").verdict
            expected = "Refined" if ret == arg == "zeroext" else "Refused (unsupported"
            assert verdict.startswith(expected), (ret, arg, verdict)


def main() -> int:
    from pulse_opt.r1_refine import UnsupportedIR, parse_llvm_scalar_fn

    good = "define i8 @f() {\n  ret i8 1\n}\n"
    from pulse_opt.ir_pipeline import strip_llvm_comments
    from pulse_opt.r1_refine import prove_r1_refinement

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "out").mkdir()
        (root / "out/link").symlink_to(root)
        (root / "f.ll").write_text(good)
        with TestCase().assertRaises(ValueError):
            prove_r1_refinement(root / "out/link/f.ll", "f", root / "f.ll", "f", out_dir=root / "out", force=True)

    for bad in (good.replace("ret i8 1", 'ret i8 %"a; b"'), good.replace("define", "define range(i8 1, 1)")):
        try:
            parse_llvm_scalar_fn(bad, "f")
        except UnsupportedIR:
            pass
        else:
            raise AssertionError(bad)

    quoted = r'"a\22;/*x*/"'
    assert strip_llvm_comments(quoted + "/*x\r\ny*/;z\r") == quoted + "   \r\n     \r"
    assert strip_llvm_comments(r'"a\";x') == r'"a\"  '
    assert parse_llvm_scalar_fn(good.replace("()", "() noreturn!tag !0"), "f").ret_noreturn
    assert not parse_llvm_scalar_fn(good.replace("()", "() /* noreturn */"), "f").ret_noreturn
    assert parse_llvm_scalar_fn(good.replace("()", "() nounwind#0") + "attributes #0 = { noreturn }", "f").ret_noreturn
    assert parse_llvm_scalar_fn(good.replace("()", "() #0noreturn") + "attributes #0 = { nounwind }", "f").ret_noreturn
    with tempfile.TemporaryDirectory() as tmp, patch("pulse_opt.r1_refine.publish_bundle_dir", side_effect=AssertionError):
        src = Path(tmp) / "f.ll"
        src.write_text(good)
        for out in (src, src.parent, Path.cwd(), Path.cwd().parent):
            try:
                prove_r1_refinement(src, "f", src, "f", out_dir=out, force=True)
            except ValueError:
                assert src.read_text() == good
            else:
                raise AssertionError(out)
    for sep in ("\n", "\r", "\r\n"):
        parse_llvm_scalar_fn("; comment" + sep + good.replace("\n", sep), "f")
    for bad_ir in [
        'source_filename = "\n' + good + '"',
        good + '"open',
        good.replace("()", "() unknownattr"),
        good + good,
        "/*\n" + good + "*/",
        good + "/*",
        good.replace("()", "() nounwind#99"),
        good + good.replace("@f", '@"f"'),
        good.replace("()", '(i8 %"x) noreturn y")'),
        good.replace("()", '(i8 %"x,i8 %y")'),
        *[";X" + sep + good.replace("\n", sep) for sep in "\u2028\u2029\v\f\x1c\x1d\x1e\x85"],
    ]:
        try:
            parse_llvm_scalar_fn(bad_ir, "f")
        except UnsupportedIR:
            continue
        raise AssertionError(repr(bad_ir))

    for bad in ('define i32 @foo() "tag"="@f()" {', 'define i32 @f() {\n  ret i32 1 dead:'):
        try:
            parse_llvm_scalar_fn(bad + "\n  ret i32 0\n}", "f")
        except UnsupportedIR:
            pass
        else:
            raise AssertionError(bad)
    assert parse_llvm_scalar_fn('define i32 @"f"() {\n"entry block":\n  ret i32 0\n}', "f").body_lines

    test_abi_extensions()
    from pulse_opt.r1_refine import prove_r1_refinement

    with tempfile.TemporaryDirectory() as td:
        ir = Path(td) / "mixed.ll"
        ir.write_text("define i32 @f(i32 %x, i32, i32) {\n  ret i32 %1\n}\n"
                      "define i32 @g(i32 %x, i32 %y, i32 %z) {\n  ret i32 %y\n}\n")
        assert prove_r1_refinement(ir, "f", ir, "g").verdict == "Refuted (sat)"

    rows = _ensure_pict_rows()
    assert len(rows) >= 6

    with tempfile.TemporaryDirectory(prefix="popt-r1-test-") as tmp_str:
        tmp = Path(tmp_str)

        # 1. Execute EVERY row of r1_refine.pict (or seed.tsv in minimal CI)
        for idx, row in enumerate(rows):
            lhs_k = row["LhsState"]
            rhs_k = row["RhsState"]
            w = int(row["Width"])
            ll_p = tmp / f"row_{idx}.ll"
            ll_p.write_text(_make_ll_fn("lhs_f", lhs_k, w) + "\n" + _make_ll_fn("rhs_f", rhs_k, w), encoding="utf-8")
            cert_dir = tmp / f"cert_{idx}"
            res = subprocess.run(
                [
                    sys.executable, str(BIN), "refine",
                    "--a", str(ll_p), "lhs_f",
                    "--b", str(ll_p), "rhs_f",
                    "--out", str(cert_dir),
                    "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            data = json.loads(res.stdout)

            if lhs_k == "ub_sdiv":
                expect_refined = rhs_k in ("same_concrete", "poison_nsw", "ub_sdiv")
            elif lhs_k == "poison_nsw":
                expect_refined = rhs_k in ("same_concrete", "poison_nsw")
            else:
                expect_refined = rhs_k == "same_concrete"

            assert data["refined"] is expect_refined, f"row {idx} ({row}) mismatch: got {data}, expected {expect_refined}"
            if expect_refined:
                assert res.returncode == 0 and (cert_dir / "miter.smt2").is_file() and (cert_dir / "cert.json").is_file()
                # Verify miter.smt2 cleanly exits 0 with `unsat` under standalone z3
                z3_chk = subprocess.run(["z3", "-smt2", str(cert_dir / "miter.smt2")], capture_output=True, text=True, check=False)
                assert z3_chk.returncode == 0 and z3_chk.stdout.strip() == "unsat", f"z3 cert replay failed: {z3_chk.stdout} {z3_chk.stderr}"
            else:
                assert res.returncode == 2 and data["counterexample"] is not None and not cert_dir.exists()
                if lhs_k == "concrete" and rhs_k == "poison_nsw":
                    assert data["counterexample"]["violation"] == "R02_concrete_to_poison"
                    assert data["counterexample"]["args"] == [(1 << (w - 1)) - 1]
                elif lhs_k == "poison_nsw" and rhs_k == "ub_sdiv":
                    assert data["counterexample"]["violation"] == "R06_poison_to_ub"
                    assert data["counterexample"]["args"] == [(1 << (w - 1)) - 1]
        print(f"OK   pict/r1_refine    : all {len(rows)} PICT rows verified + standalone z3 miter.smt2 replay OK")

        # 2. Real C source auto-compilation: signed (x + 1) + 1 <= unsigned x + 2U
        c_file = tmp / "signed_vs_wrap.c"
        c_file.write_text(
            "#include <stdint.h>\n"
            "int32_t signed_add2(int32_t x) { return (x + 1) + 1; }\n"
            "uint32_t wrap_add2(uint32_t x) { return x + 2U; }\n",
            encoding="utf-8",
        )
        c_cert = tmp / "cert_c_fwd"
        r_fwd = subprocess.run(
            [
                sys.executable, str(BIN), "refine",
                "--a", str(c_file), "signed_add2",
                "--b", str(c_file), "wrap_add2",
                "--out", str(c_cert), "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        fwd_d = json.loads(r_fwd.stdout)
        assert r_fwd.returncode == 0 and fwd_d["refined"] is True and (c_cert / "miter.smt2").is_file()

        r_rev = subprocess.run(
            [
                sys.executable, str(BIN), "refine",
                "--a", str(c_file), "wrap_add2",
                "--b", str(c_file), "signed_add2", "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        rev_d = json.loads(r_rev.stdout)
        assert r_rev.returncode == 2 and rev_d["refined"] is False
        assert rev_d["counterexample"]["violation"] in ("R02_concrete_to_poison", "concrete_to_ub")
        print(f"OK   r1/real_c_nsw     : signed_add2 <= wrap_add2 Refined; reverse Refuted ({rev_d['counterexample']['violation']} at x={rev_d['counterexample']['args'][0]})")

        # 3. Regression: return `noundef` turns poison return into immediate UB (R06_poison_to_ub)
        noundef_ll = tmp / "noundef.ll"
        noundef_ll.write_text(
            "define i8 @lhs_p() {\n  ret i8 poison\n}\n"
            "define noundef i8 @rhs_ub() {\n  ret i8 poison\n}\n",
            encoding="utf-8",
        )
        r_nu = subprocess.run(
            [sys.executable, str(BIN), "refine", "--a", str(noundef_ll), "lhs_p", "--b", str(noundef_ll), "rhs_ub", "--json"],
            capture_output=True, text=True, check=False,
        )
        nu_d = json.loads(r_nu.stdout)
        assert r_nu.returncode == 2 and nu_d["counterexample"]["violation"] == "R06_poison_to_ub", f"expected R06: {nu_d}"

        # 4. Regression: sdiv INT_MIN / -1 immediate UB
        sdiv_ll = tmp / "sdiv_ovf.ll"
        sdiv_ll.write_text(
            "define i8 @lhs_const(i8 %x) {\n  ret i8 %x\n}\n"
            "define i8 @rhs_sdiv(i8 %x) {\n  %q = sdiv i8 %x, -1\n  %r = sub i8 0, %q\n  ret i8 %r\n}\n",
            encoding="utf-8",
        )
        r_sd = subprocess.run(
            [sys.executable, str(BIN), "refine", "--a", str(sdiv_ll), "lhs_const", "--b", str(sdiv_ll), "rhs_sdiv", "--json"],
            capture_output=True, text=True, check=False,
        )
        sd_d = json.loads(r_sd.stdout)
        assert r_sd.returncode == 2 and sd_d["counterexample"]["violation"] == "concrete_to_ub" and sd_d["counterexample"]["args"] == [128]

        # 5. Fail-closed regressions: undef, post-ret block, illegal flag `and nsw`, multi-block CFG
        for label, ll_body in [
            ("undef", "define i8 @f() {\n  %r = and i8 undef, 0\n  ret i8 %r\n}\n"),
            ("post_ret", "define i8 @f() {\n  ret i8 0\n  ret i8 1\n}\n"),
            ("bad_flag", "define i8 @f(i8 %x) {\n  %r = and nsw i8 %x, 1\n  ret i8 %r\n}\n"),
            ("multi_cfg", "define i32 @f(i32 %x) {\nentry:\n  br label %next\nnext:\n  ret i32 %x\n}\n"),
        ]:
            p = tmp / f"{label}.ll"
            p.write_text(ll_body, encoding="utf-8")
            rr = subprocess.run(
                [sys.executable, str(BIN), "refine", "--a", str(p), "f", "--b", str(p), "f", "--json"],
                capture_output=True, text=True, check=False,
            )
            rd = json.loads(rr.stdout)
            assert rr.returncode == 4 and rd["verdict"].startswith("Refused"), f"{label} was not Refused: {rd}"
        print("OK   r1/regressions    : noundef R06, sdiv INT_MIN/-1 UB, undef/post-ret/bad-flag/multi-cfg Refused")

        from pulse_opt.r1_refine import parse_llvm_scalar_fn

        quoted = 'define i32 @f() #0 {\n ret i32 0 ; result:\n}\nattributes #0 = { "key"=";}" noreturn }'
        assert parse_llvm_scalar_fn(quoted, "f").ret_noreturn

        # 6. Regression: LLVM `noreturn` attribute on RHS triggers immediate UB on return -> Refuted (sat)
        ll_norm = tmp / "norm.ll"
        ll_nr_inline = tmp / "nr_inline.ll"
        ll_nr_attr = tmp / "nr_attr.ll"
        ll_norm.write_text("define i32 @f(i32 %x) {\n  ret i32 %x\n}\n", encoding="utf-8")
        ll_nr_inline.write_text("define i32 @f(i32 %x) noreturn {\n  ret i32 %x\n}\n", encoding="utf-8")
        ll_nr_attr.write_text(
            "define i32 @f(i32 %x) #0 {\n  ret i32 %x\n}\nattributes #0 = { nounwind noreturn }\n",
            encoding="utf-8",
        )
        for label, rhs_ll in [("noreturn_inline", ll_nr_inline), ("noreturn_attr_group", ll_nr_attr)]:
            r_nr = subprocess.run(
                [sys.executable, str(BIN), "refine", "--a", str(ll_norm), "f", "--b", str(rhs_ll), "f", "--json"],
                capture_output=True, text=True, check=False,
            )
            nr_d = json.loads(r_nr.stdout)
            assert r_nr.returncode == 2 and nr_d["refined"] is False and nr_d["verdict"] == "Refuted (sat)", (
                f"{label} must be Refuted (sat): {nr_d}"
            )
        comdat = tmp / "comdat.ll"
        constant = tmp / "constant.ll"
        comdat.write_text("$helper.noreturn = comdat any\ndefine i32 @f(i32 %x) comdat($helper.noreturn) {\n  ret i32 %x\n}\n")
        constant.write_text("define i32 @f(i32 %x) {\n  ret i32 0\n}\n")
        result = subprocess.run(
            [sys.executable, str(BIN), "refine", "--a", str(comdat), "f", "--b", str(constant), "f", "--json"],
            capture_output=True, text=True,
        )
        assert result.returncode == 2 and json.loads(result.stdout)["verdict"] == "Refuted (sat)", result
        r_nr_ok = subprocess.run(
            [sys.executable, str(BIN), "refine", "--a", str(ll_nr_inline), "f", "--b", str(ll_norm), "f", "--json"],
            capture_output=True, text=True, check=False,
        )
        nr_ok_d = json.loads(r_nr_ok.stdout)
        assert r_nr_ok.returncode == 0 and nr_ok_d["refined"] is True and nr_ok_d["verdict"] == "Refined (unsat)"
        print("OK   r1/noreturn_ub    : inline & #0 noreturn on RHS Refuted (sat), UB removal Refined (unsat)")

    print("PASS test_r1_refine: all PICT rows + real C nsw/wrap + R06/sdiv/fail-closed regressions verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
