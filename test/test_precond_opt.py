#!/usr/bin/env python3
"""Phase 1 gate test: 3 real proof-unlocked optimizations (Equal WITH precondition, NotEqual WITHOUT)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pulse_opt.pal_contract import ScalarPrecond
from pulse_opt.precond_prove import check_preconds_satisfiable, prove_guarded_u32_pair
from pulse_opt.toolchain import load_toolchain

FIXTURE_C = """\
#include <stdint.h>

/* 1. Range (x <= 65535): narrow 16-bit magic multiply-shift replaces general 32-bit div by 10 */
static inline uint32_t div10_lhs(uint32_t x) { return x / 10U; }
static inline uint32_t div10_narrow_rhs(uint32_t x) { return (x * 52429U) >> 19; }

/* 2. KnownBits ((x & 15) == 0 && x <= 0xFFFFFFF0): 16-byte block count round-up collapses to shift */
static inline uint32_t blocks16_lhs(uint32_t x) { return (x + 15U) >> 4; }
static inline uint32_t blocks16_rhs(uint32_t x) { return x >> 4; }

/* 3. NonZero (x != 0): eliminate zero-guard on saturating decrement */
static inline uint32_t dec_sat_lhs(uint32_t x) { return x == 0U ? 0U : (x - 1U); }
static inline uint32_t dec_unguarded_rhs(uint32_t x) { return x - 1U; }
"""


def main() -> int:
    class Octal(int):
        def __format__(self, spec):
            return "010"

    for cond in (ScalarPrecond(kind="range", param=0, lo=Octal(10), hi=11),
                 ScalarPrecond(kind="known_bits", param=0, zero_mask=0, one_mask=Octal(10))):
        try:
            check_preconds_satisfiable([cond])
        except ValueError:
            continue
        raise AssertionError("accepted int subclass")

    from pulse_opt.precond_prove import _check_guarded_wrapper

    from typing import Any
    param: dict[str, Any] = {"kind": "ParmVarDecl", "id": "1", "name": "x"}
    callee: dict[str, Any] = {"kind": "DeclRefExpr", "referencedDecl": {"name": "f"}}
    arg: dict[str, Any] = {"kind": "DeclRefExpr", "referencedDecl": param}
    call: dict[str, Any] = {"kind": "CallExpr", "inner": [callee, arg]}
    fallback: dict[str, Any] = {"kind": "IntegerLiteral", "value": "1"}
    expr: dict[str, Any] = {"kind": "ConditionalOperator", "inner": [arg, call, fallback]}
    body = {"kind": "CompoundStmt", "inner": [{"kind": "ReturnStmt", "inner": [expr]}]}
    nodes = [{"kind": "FunctionDecl", "name": "w", "mangledName": "w", "inner": [param, body]}]
    from unittest import TestCase
    expected = [ScalarPrecond(kind="nonzero", param=0)]
    zero = {"kind": "IntegerLiteral", "value": "0"}
    guard = {"kind": "BinaryOperator", "opcode": "!=", "inner": [arg, zero]}
    expr["inner"][0] = guard
    with TestCase().assertRaises(ValueError):
        _check_guarded_wrapper(nodes, "w", "f", preconds=expected)
    fallback["value"] = "0"
    other = dict(arg, referencedDecl=dict(param, id="2"))
    for bad in (zero, dict(guard, opcode="=="), dict(guard, inner=[other, zero]),
                dict(guard, inner=[arg, dict(zero, value="1")])):
        expr["inner"][0] = bad
        with TestCase().assertRaises(ValueError):
            _check_guarded_wrapper(nodes, "w", "f", preconds=expected)
    expr["inner"][0] = guard
    _check_guarded_wrapper(nodes, "w", "f", preconds=expected)
    call["inner"][1] = zero
    with TestCase().assertRaises(ValueError):
        _check_guarded_wrapper(nodes, "w", "f", preconds=expected)
    tc = load_toolchain()

    # Contradictory preconditions must be rejected before proving (prevents vacuous UNSAT).
    try:
        check_preconds_satisfiable([ScalarPrecond(kind="range", param=0, lo=100, hi=50)])
        raise AssertionError("Contradictory range should fail")
    except ValueError:
        pass
    try:
        check_preconds_satisfiable([ScalarPrecond(kind="known_bits", param=0, zero_mask=0xF, one_mask=0x1)])
        raise AssertionError("Contradictory known_bits should fail")
    except ValueError:
        pass
    # Non-zero param must be rejected in single-arg u32 verifier
    try:
        check_preconds_satisfiable([ScalarPrecond(kind="nonzero", param=1)])
        raise AssertionError("Non-zero param should fail")
    except ValueError:
        pass
    # Sparse mask witness beyond 65536 (sol review case): [1, 0x20001] with zero_mask=0x1ffff -> 0x20000
    w_sparse = check_preconds_satisfiable(
        [
            ScalarPrecond(kind="range", param=0, lo=1, hi=0x20001),
            ScalarPrecond(kind="known_bits", param=0, zero_mask=0x1FFFF, one_mask=0),
        ]
    )
    assert w_sparse == 0x20000, f"Expected 0x20000 witness, got {w_sparse:#x}"

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.c"
        from unittest import TestCase
        bundle = Path(tmp) / "existing"
        bundle.mkdir()
        source.write_text(FIXTURE_C)
        link = Path(tmp) / "link.c"
        link.symlink_to(source)
        with TestCase().assertRaisesRegex(ValueError, "symlink"):
            prove_guarded_u32_pair(link, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        for macro in ("__TIMESTAMP__", "__DATE__", "__TIME__"):
            source.write_text(FIXTURE_C + f"\n#define UNUSED {macro}\n")
            with TestCase().assertRaisesRegex(ValueError, "date-time"):
                prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        for macro in ("__INCLUDE_LEVEL__", "__BASE_FILE__[0]"):
            source.write_text(FIXTURE_C + f"unsigned level(void) {{ return {macro}; }}")
            with TestCase().assertRaisesRegex(ValueError, "include context"):
                prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        for name in ("unit.inc", "unit"):
            other = Path(tmp) / name
            other.write_text(FIXTURE_C + "unsigned level(void) { return __INCLUDE_LEVEL__; }")
            with TestCase().assertRaisesRegex(ValueError, "include context"):
                prove_guarded_u32_pair(other, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        disguised = Path(tmp) / "disguised.h"
        disguised.symlink_to(source)
        with TestCase().assertRaisesRegex(ValueError, "symlink"):
            prove_guarded_u32_pair(disguised, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        source.write_text("#define CAT(a,b) a##b\n#if CAT(__INCLUDE_,LEVEL__) && !__has_include(CAT(__BASE_,FILE__))\n"
                          "unsigned only_in_real_wrapper;\n#endif\n" + FIXTURE_C)
        with TestCase().assertRaisesRegex(ValueError, "include context"):
            prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        source.write_text('#include "defs.h"\n' + FIXTURE_C)
        header = Path(tmp) / "defs.h"
        header.write_text("#if __INCLUDE_LEVEL__ == 1\nunsigned n = __builtin_LINE();\n"
                          "#else\nunsigned n = __builtin_LINE();\n#endif\n")
        with TestCase().assertRaisesRegex(ValueError, "include context"):
            prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        # Token pasting hides both builtins from the dependency scan. Only line markers differ.
        header.write_text("#define JOIN(a,b) a##b\n#if JOIN(__INCLUDE_,LEVEL__) == 1\n"
                          "#line 100\n#else\n#line 200\n#endif\nunsigned n = JOIN(__builtin_,LINE)();\n")
        with TestCase().assertRaisesRegex(ValueError, "include context"):
            prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        import subprocess
        from unittest.mock import patch
        run = subprocess.run
        header.write_text("// original\n")
        overlays = []

        def change_after_ast(cmd, **kwargs):
            if "-E" in cmd and "-include" in cmd:
                assert Path(cmd[-1]).name == "guarded.c"
            if "-ast-dump=json" in cmd or "-emit-llvm" in cmd:
                overlays.append(cmd[cmd.index("-ivfsoverlay") + 1])
            if "-emit-llvm" in cmd:
                header.write_text("#error changed\n")
            return run(cmd, **kwargs)

        with patch.object(subprocess, "run", change_after_ast), TestCase().assertRaisesRegex(ValueError, "input changed"):
            prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        assert len(overlays) >= 2 and len(set(overlays)) == 1
        source.write_text(FIXTURE_C)
        for lhs, rhs in (("guarded_rhs", "div10_lhs"), ("div10_lhs", "guarded_lhs")):
            with TestCase().assertRaisesRegex(ValueError, "wrapper name"):
                prove_guarded_u32_pair(source, lhs, rhs, [], bundle, tc, force=True)
        for dest in (Path(tmp), bundle):
            with TestCase().assertRaises(ValueError):
                prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], dest, tc)
        marker = bundle / "keep"
        marker.touch()
        source.write_text('#if __has_include("feature.h")\n#include "feature.h"\n#endif\n' + FIXTURE_C)

        def simulate(cmd, **kwargs):
            if "prove-pair" in cmd or "replay-pair" in cmd:
                assert kwargs["timeout"] == 120
            if "prove-pair" in cmd:
                return subprocess.CompletedProcess(cmd, 0, proof, "verdict: Equal (checked)")
            if "replay-pair" in cmd:
                if add_header:
                    (Path(tmp) / "feature.h").touch()
                return subprocess.CompletedProcess(cmd, 0, replay, "")
            return run(cmd, **kwargs)

        proof = "diagnostic: verdict: Equal (checked)"
        replay = "verdict: Equal (replayed) extra"
        add_header = False
        with patch.object(subprocess, "run", simulate):
            for proof in (proof, "verdict: Equal (checked)"):
                ok, _ = prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
                assert not ok and marker.exists()
            replay = "verdict: Equal (replayed)"
            def touch_source(cmd, **kwargs):
                if "replay-pair" in cmd:
                    stamp = source.stat().st_mtime_ns + 1_000_000_000
                    os.utime(source, ns=(stamp, stamp))
                return simulate(cmd, **kwargs)

            with patch.object(subprocess, "run", touch_source), TestCase().assertRaisesRegex(ValueError, "mtime"):
                prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
            original = Path(tmp) / "original"
            other = Path(tmp) / "other"
            link = Path(tmp) / "current"
            for directory in (original, other):
                directory.mkdir()
                (directory / source.name).write_text(FIXTURE_C)
            link.symlink_to(original)

            def swap_parent(cmd, **kwargs):
                if "replay-pair" in cmd:
                    link.unlink()
                    link.symlink_to(other)
                return simulate(cmd, **kwargs)

            with patch.object(subprocess, "run", swap_parent), TestCase().assertRaisesRegex(ValueError, "source path changed"):
                prove_guarded_u32_pair(link / source.name, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
            assert marker.exists()
            add_header = True
            with TestCase().assertRaisesRegex(ValueError, "dependency set changed before publication"):
                prove_guarded_u32_pair(source, "div10_lhs", "div10_lhs", [], bundle, tc, force=True)
        source.write_text(FIXTURE_C)
        ok, _ = prove_guarded_u32_pair(source, "div10_lhs", "blocks16_rhs", [], bundle, tc, force=True)
        assert not ok and marker.exists()
        for suffix, diagnostic in (
            ("#define guarded_rhs(arg) guarded_rhs(arg) {return g(0U);} uint32_t unused_rhs(arg)", "macro interferes"),
            ("#define x y", "macro interferes"),
            ("", "expected uint32_t"),
        ):
            ret = "uint32_t" if suffix else "uint64_t"
            source.write_text(FIXTURE_C + f"{ret} g(uint32_t x) {{ return 0x100000000ULL + x; }}\n{suffix}\n")
            try:
                prove_guarded_u32_pair(source, "div10_lhs", "g", [], Path(tmp) / "bundle", tc)
            except ValueError as exc:
                assert diagnostic in str(exc), exc
            else:
                raise AssertionError((suffix, ret))

    cases = [
        (
            "Range (x <= 65535): narrow div10",
            "div10_lhs",
            "div10_narrow_rhs",
            [ScalarPrecond(kind="range", param=0, lo=0, hi=65535, source_text="x <= 65535")],
        ),
        (
            "KnownBits ((x & 15) == 0): blocks16 round-up -> shift",
            "blocks16_lhs",
            "blocks16_rhs",
            [
                ScalarPrecond(kind="known_bits", param=0, zero_mask=0xF, one_mask=0, source_text="(x & 15) == 0"),
                ScalarPrecond(kind="range", param=0, lo=0, hi=0xFFFFFFF0, source_text="x <= 0xFFFFFFF0"),
            ],
        ),
        (
            "NonZero (x != 0): eliminate saturating-dec zero-guard",
            "dec_sat_lhs",
            "dec_unguarded_rhs",
            [ScalarPrecond(kind="nonzero", param=0, source_text="x != 0")],
        ),
    ]

    with tempfile.TemporaryDirectory(prefix="popt-precond-test-") as tmp_str:
        tmp = Path(tmp_str)
        hdr = tmp / "precond_kernels.h"
        for decl in ("uint32_t guarded_lhs(uint32_t);", 'uint32_t guarded_rhs(uint32_t) __asm__("other");'):
            hdr.write_text(FIXTURE_C + decl)
            try:
                prove_guarded_u32_pair(hdr, cases[0][1], cases[0][2], [], tmp / "bad", tc)
            except ValueError as exc:
                assert "wrapper" in str(exc)
            else:
                raise AssertionError(decl)
        for rewrite, error in [
            ("#define g(x) div10_lhs(x)", "defined as a macro"),
            ('uint32_t g(uint32_t) __asm__("other");', "directly call"),
        ]:
            hdr.write_text(FIXTURE_C + rewrite + "\n", encoding="utf-8")
            for lhs, rhs in [("g", "div10_lhs"), ("div10_lhs", "g")]:
                try:
                    prove_guarded_u32_pair(hdr, lhs, rhs, cases[0][3], tmp / "invalid", tc)
                except ValueError as exc:
                    assert error in str(exc), exc
                else:
                    raise AssertionError((rewrite, lhs, rhs))
        hdr.write_text(FIXTURE_C, encoding="utf-8")

        for idx, (label, lhs, rhs, preconds) in enumerate(cases):
            # WITH precondition -> MUST PROVE & REPLAY
            ok_with, v_with = prove_guarded_u32_pair(hdr, lhs, rhs, preconds, tmp / f"with_{idx}", tc)
            assert ok_with, f"[{label}] expected Equal WITH precondition, got: {v_with}"

            # WITHOUT precondition -> MUST REJECT with NotEqual counterexample
            ok_without, v_without = prove_guarded_u32_pair(hdr, lhs, rhs, [], tmp / f"without_{idx}", tc)
            assert not ok_without and "NotEqual" in v_without, (
                f"[{label}] expected NotEqual WITHOUT precondition, got: ok={ok_without}, {v_without}"
            )
            print(f"OK   {label}: WITH={v_with}, WITHOUT={v_without}")

    print("PASS test_precond_opt: 3 proof-unlocked optimizations verified (Range, KnownBits, NonZero) + vacuous guards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
