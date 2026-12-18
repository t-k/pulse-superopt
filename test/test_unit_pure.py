#!/usr/bin/env python3
"""Pure-Python unit tests (pytest & standalone compatible) for CI and TMT mutation testing."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pulse_opt.bench import _analyze_tsv  # noqa: E402
from pulse_opt.build_driver import (  # noqa: E402
    _mask_c_comments_and_strings,
    _replace_c_function_body,
    discover_ptr16_functions,
    parse_duration,
)
from pulse_opt.egraph import EGraph, Expr, expr_vars, parse_expr  # noqa: E402
from pulse_opt.k2_store import classify_hit_set, pareto_frontier  # noqa: E402
from pulse_opt.r1_refine import UnsupportedIR, parse_llvm_scalar_fn  # noqa: E402


def _eval_egraph(expr_str: str, width: int = 32, max_iters: int = 8) -> tuple[int, Expr]:
    e = parse_expr(expr_str)
    eg = EGraph(width=width)
    root = eg.add_expr(e)
    eg.saturate(max_iters=max_iters)
    return eg.extract_best(root)


def test_egraph_identities_32_and_64() -> None:
    for w in (32, 64):
        mask = (1 << w) - 1
        c, e = _eval_egraph("((x ^ y) ^ y)", width=w)
        assert c == 0 and e == Expr("var", ("x",))
        c, e = _eval_egraph("(y ^ (x ^ y))", width=w)
        assert c == 0 and e == Expr("var", ("x",))
        c, e = _eval_egraph("(x ^ x)", width=w)
        assert c == 0 and e == Expr("const", (0,))
        c, e = _eval_egraph("(x ^ 0)", width=w)
        assert c == 0 and e == Expr("var", ("x",))
        c, e = _eval_egraph(f"(~(x ^ {mask}))", width=w)
        assert c == 0 and e == Expr("var", ("x",))
        c, e = _eval_egraph(f"(x * {1 << (w - 1)})", width=w)
        assert c == 1 and e == Expr("shl", (Expr("var", ("x",)), Expr("const", (w - 1,))))
        c, e = _eval_egraph("((~a) & (~b))", width=w)
        assert c == 2 and e.op == "not"
        c, e = _eval_egraph("((~a) | (~b))", width=w)
        assert c == 2 and e.op == "not"
        c, e = _eval_egraph("(x & (~x))", width=w)
        assert c == 0 and e == Expr("const", (0,))
        c, e = _eval_egraph("(x | (~x))", width=w)
        assert c == 0 and e == Expr("const", (mask,))
        c, e = _eval_egraph("((~(~x)) | (~((~x) + 0)))", width=w)
        assert c == 0 and e == Expr("var", ("x",))
        c, e = _eval_egraph("((x | y) - (x & y))", width=w)
        assert c == 1 and e.op == "xor"
        c, e = _eval_egraph("((x + y) - (x & y))", width=w)
        assert c == 1 and e.op == "or"
        c, e = _eval_egraph("(x * 0)", width=w)
        assert c == 0 and e == Expr("const", (0,))
        c, e = _eval_egraph("(x * 1)", width=w)
        assert c == 0 and e == Expr("var", ("x",))
        c, e = _eval_egraph("(x * 8)", width=w)
        assert c == 1 and e.op == "shl"
        c, e = _eval_egraph("(x - x)", width=w)
        assert c == 0 and e == Expr("const", (0,))
        c, e = _eval_egraph("(x - 0)", width=w)
        assert c == 0 and e == Expr("var", ("x",))
        c, e = _eval_egraph("((a & c) ^ (b & c))", width=w)
        assert c == 2 and e.op == "and"
        c, e = _eval_egraph("((a & c) | (b & c))", width=w)
        assert c == 2 and e.op == "and"
        c, e = _eval_egraph("((a * 5) + (b * 5))", width=w)
        assert c == 4 and e.op == "mul"
        c, e = _eval_egraph(f"((x << 5) | (x >> {w - 5}))", width=w)
        assert c == 1 and e.op == "rol"


def test_egraph_parser_and_to_c_guards() -> None:
    e = parse_expr("rol(x, 7) ^ ror(y, 3) ^ (-(y)) + 5")
    assert expr_vars(e) == {"x", "y"}
    c32 = e.to_c(width=32, var_map={"x": "_p0", "y": "_p1"})
    c64 = e.to_c(width=64, var_map={"x": "_p0", "y": "_p1"})
    assert "_popt_rol32(_p0," in c32 and "_popt_ror32(_p1," in c32 and "(uint32_t)(5U)" in c32
    assert "_popt_rol64(_p0," in c64 and "_popt_ror64(_p1," in c64 and "(uint64_t)(5ULL)" in c64
    assert "((_p0) << ((_p1) & 31U))" == parse_expr("x << y").to_c(width=32, var_map={"x": "_p0", "y": "_p1"})
    assert "((_p0) >> 3ULL)" == parse_expr("x >> 67").to_c(width=64, var_map={"x": "_p0"})

    # Exact length boundary 4096 accepted, 4097 rejected
    assert parse_expr("x" + " " * 4095) == Expr("var", ("x",))
    for bad in ("", "x" + " " * 4096, "uint32_t + 1", "foo(x)", "x / y", "True", "1 + 2 + " * 140 + "1"):
        try:
            parse_expr(bad)
            raise AssertionError(f"expected ValueError for len={len(bad)}")
        except ValueError:
            pass

    # Exact AST depth / node_count boundaries (at limit passes, limit+1 raises)
    from pulse_opt.egraph import _MAX_AST_DEPTH, _MAX_AST_NODES

    deep_ok = "~" * _MAX_AST_DEPTH + "x"
    assert parse_expr(deep_ok).op == "not"
    try:
        parse_expr("~" * (_MAX_AST_DEPTH + 1) + "x")
        raise AssertionError("expected ValueError at depth > _MAX_AST_DEPTH")
    except ValueError:
        pass
    # Flat left-associated sum has 2*k+1 AST nodes (BinOp + Constant + Name); k = (_MAX_AST_NODES - 1)//2 -> exact limit
    # Build via balanced tree so depth stays well below _MAX_AST_DEPTH while hitting exact _MAX_AST_NODES
    def _balanced_sum(n_leaves: int) -> str:
        if n_leaves == 1:
            return "x"
        left = n_leaves // 2
        return f"({_balanced_sum(left)}+({_balanced_sum(n_leaves - left)}))"

    # A binary tree with L leaves has 2*L - 1 AST nodes (BinOp + Name)
    max_leaves = (_MAX_AST_NODES + 1) // 2
    assert parse_expr(_balanced_sum(max_leaves)).op == "add"
    try:
        parse_expr(_balanced_sum(max_leaves + 1))
        raise AssertionError("expected ValueError at node_count > _MAX_AST_NODES")
    except ValueError:
        pass

    # Verify early fixpoint termination and max_nodes / max_merges_per_iter budget cutoffs
    eg_fp = EGraph(width=32)
    eg_fp.add_expr(parse_expr("x"))
    assert eg_fp.saturate(max_iters=8) == 1
    eg_bud = EGraph(width=32)
    eg_bud.add_expr(parse_expr("((a & c) ^ (b & c))"))
    n0 = len(eg_bud.hashcons)
    assert eg_bud.saturate(max_iters=8, max_nodes=n0) == 0
    assert eg_bud.saturate(max_iters=8, max_nodes=n0 + 1) >= 1
    eg_mcap = EGraph(width=32)
    eg_mcap.add_expr(parse_expr("((a & c) ^ (b & c))"))
    assert eg_mcap.saturate(max_iters=8, max_merges_per_iter=1) == 1


def test_build_driver_pure_helpers() -> None:
    assert parse_duration("250ms") == 0.25
    assert parse_duration("15s") == 15.0
    assert parse_duration("2m") == 120.0
    assert parse_duration("1h") == 3600.0
    try:
        parse_duration("abc")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

    src = (
        '/* static uint32_t fake(const uint8_t *p) { return 0; } */\n'
        'static uint32_t real_fn(const uint8_t *buf) {\n'
        '  const char *s = "not } end";\n'
        '  return buf[0] > 0x7F;\n'
        '}\n'
        'static size_t skip64(const uint8_t *p) { return 0; }\n'
    )
    assert discover_ptr16_functions(src) == ["real_fn"]
    masked = _mask_c_comments_and_strings(src)
    assert "fake" not in masked and "not } end" not in masked
    patched = _replace_c_function_body(
        src,
        "real_fn",
        "#include <stdint.h>\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p) { return p[0] >> 7; }\n",
    )
    assert "return buf[0] >> 7;" in patched and "skip64" in patched


def test_k2_and_bench_helpers() -> None:
    assert classify_hit_set(set(range(0x80, 0x100))) == "msb_only"
    assert classify_hit_set({0x22, 0x5C} | set(range(0x00, 0x20))) == "interval_le_3"
    front = pareto_frontier([((10, 40, 0), "a"), ((12, 36, 0), "b"), ((15, 50, 1), "c")])
    assert [p for _, p in front] == ["a", "b"]
    # Exact tie / single-axis dominance checks on all 3 axes (kills <= -> <, <= - 1, <= + 1 mutants)
    front_ties = pareto_frontier(
        [
            ((5, 1, 20), "base"),
            ((5, 1, 20), "dup"),
            ((6, 1, 20), "dom_axis0"),
            ((5, 2, 20), "dom_axis1"),
            ((5, 1, 21), "dom_axis2"),
            ((4, 2, 20), "incomp_0"),
            ((5, 2, 19), "incomp_2"),
        ]
    )
    assert [p for _, p in front_ties] == ["incomp_0", "base", "dup", "incomp_2"]

    tsv = ["block\tcanary_pre\tcanary_post\tlhs_ns\trhs_ns"]
    for b in range(20):
        tsv.append(f"{b}\t10000\t10000\t2000\t1400")
    tsv.append("#HW\tlhs_cyc=2000\tlhs_ins=4000\tlhs_brm=2\tlhs_cm=1\trhs_cyc=1000\trhs_ins=3000\trhs_brm=0\trhs_cm=1\tpin=2")
    out = _analyze_tsv("\n".join(tsv), seed=7)
    assert out["status"] == "WIN" and out["hw_counters"]["rhs_ipc"] == 3.0


def test_r1_parser_fail_closed() -> None:
    from pulse_opt.r1_refine import _encode_fn_smt2

    # Valid bitwidth boundaries: i1 and i64 accepted; i0 and i65 rejected
    fn1 = parse_llvm_scalar_fn("define i1 @f1(i1 %x) {\n  ret i1 %x\n}\n", "f1")
    assert fn1.ret_width == 1 and fn1.ret_noundef is False
    fn64 = parse_llvm_scalar_fn("define noundef i64 @f64(i64 %x) {\n  ret i64 %x\n}\n", "f64")
    assert fn64.ret_width == 64 and fn64.ret_noundef is True
    for bad_w in (0, 65):
        try:
            parse_llvm_scalar_fn(f"define i{bad_w} @fb(i{bad_w} %x) {{\n  ret i{bad_w} %x\n}}\n", "fb")
            raise AssertionError(f"expected UnsupportedIR for i{bad_w}")
        except UnsupportedIR:
            pass
    # Missing function header (start_idx < 0) must raise UnsupportedIR
    try:
        parse_llvm_scalar_fn("define i32 @other(i32 %x) {\n  ret i32 %x\n}\n", "missing_fn")
        raise AssertionError("expected UnsupportedIR when function not found")
    except UnsupportedIR:
        pass

    fn = parse_llvm_scalar_fn("define i32 @f(i32 noundef %x) {\n  %r = add nsw i32 %x, 1\n  ret i32 %r\n}\n", "f")
    assert fn.ret_width == 32 and fn.params == [("%x", 32)] and fn.ret_noundef is False
    try:
        parse_llvm_scalar_fn("define i32 @f(ptr %p) {\n  ret i32 0\n}\n", "f")
        raise AssertionError("expected UnsupportedIR for ptr param")
    except UnsupportedIR:
        pass

    # Positive `_encode_fn_smt2` checks (valid args, true/false/poison literals, width/arity mismatch rejection)
    p_ok = parse_llvm_scalar_fn(
        "define i1 @fb(i1 %x) {\n  %a = and i1 %x, true\n  %b = or i1 %a, false\n  ret i1 %b\n}\n", "fb"
    )
    decls_ok, val_ok, pois_ok, ub_ok = _encode_fn_smt2(p_ok, "a", [("arg0", 1)])
    joined_ok = "\n".join(decls_ok)
    assert val_ok == "a_ret_val" and pois_ok == "a_ret_poison" and ub_ok == "a_ub"
    assert "(bvand arg0 (_ bv1 1))" in joined_ok and "(_ bv0 1))" in joined_ok
    p_pois = parse_llvm_scalar_fn("define i32 @fp(i32 %x) {\n  %y = add i32 %x, poison\n  ret i32 %y\n}\n", "fp")
    decls_p, _, _, _ = _encode_fn_smt2(p_pois, "a", [("arg0", 32)])
    assert any("(or false true)" in d for d in decls_p)
    for bad_args in ([], [("arg0", 16)]):
        try:
            _encode_fn_smt2(p_pois, "a", bad_args)
            raise AssertionError(f"expected UnsupportedIR for bad shared_args={bad_args}")
        except UnsupportedIR:
            pass

    # R1 fail-closed unsupported-IR regression matrix (lessons from Souper / Alive2 #1242/#1251/#1295/#1374/#1377)
    r1_must_reject = {
        "phi": "define i32 @f(i32 %x) {\nentry:\n  %r = phi i32 [ %x, %entry ]\n  ret i32 %r\n}\n",
        "branch": "define i32 @f(i1 %c, i32 %x) {\n  br i1 %c, label %a, label %b\na:\n  ret i32 %x\nb:\n  ret i32 0\n}\n",
        "load": "define i32 @f(ptr %p) {\n  %v = load i32, ptr %p\n  ret i32 %v\n}\n",
        "store": "define i32 @f(ptr %p, i32 %x) {\n  store i32 %x, ptr %p\n  ret i32 %x\n}\n",
        "gep_nuw": "define i32 @f(ptr %p, i64 %i) {\n  %q = getelementptr nuw i8, ptr %p, i64 %i\n  ret i32 0\n}\n",
        "byval": "define i32 @f(ptr byval(i32) %p) {\n  ret i32 0\n}\n",
        "freeze": "define i32 @f(i32 %x) {\n  %y = freeze i32 %x\n  ret i32 %y\n}\n",
        "undef": "define i32 @f(i32 %x) {\n  %y = add i32 %x, undef\n  ret i32 %y\n}\n",
        "unknown_ret_attr": "define nonnull i32 @f(i32 %x) {\n  ret i32 %x\n}\n",
        "unknown_param_attr": "define i32 @f(i32 swiftself %x) {\n  ret i32 %x\n}\n",
        "unresolved_attr_group": "define i32 @f(i32 %x) #99 {\n  ret i32 %x\n}\n",
    }
    for label, ir_text in r1_must_reject.items():
        try:
            pfn = parse_llvm_scalar_fn(ir_text, "f")
            _encode_fn_smt2(pfn, "a", [(f"arg{i}", w) for i, (_, w) in enumerate(pfn.params)])
            raise AssertionError(f"R1 failed to reject unsupported IR case {label!r}")
        except UnsupportedIR:
            pass


def test_tv_validate_pure_helpers() -> None:
    from pulse_opt.tv_validate import _extract_defined_ir_functions, extract_ir_build_flags

    # Normal flags + -o out.o at very end + 3-char joined -ox + -I inc at very end
    assert extract_ir_build_flags(["clang", "-O3", "-c", "a.c", "-ox", "-MF", "a.d", "-lfoo", "-I", "inc", "-o", "a.o"]) == [
        "-O3",
        "-I",
        "inc",
    ]
    assert extract_ir_build_flags(["clang", "-I", "inc"]) == ["-I", "inc"]
    # Dangling -o / -I at the very end of argv must not crash with IndexError
    assert extract_ir_build_flags(["clang", "-O2", "-o"]) == ["-O2", "-o"]
    assert extract_ir_build_flags(["clang", "-O2", "-I"]) == ["-O2", "-I"]
    # Function whose closing `}` is on the last line, unclosed at EOF, and 1-line define on very last line
    ll = "define i32 @ok() {\n  ret i32 1\n}"
    fns = _extract_defined_ir_functions(ll)
    assert set(fns.keys()) == {"ok"} and fns["ok"][1].endswith("}")
    ll_unclosed = "define i32 @unclosed() {\n  ret i32 0"
    fns_u = _extract_defined_ir_functions(ll_unclosed)
    assert set(fns_u.keys()) == {"unclosed"} and "ret i32 0" in fns_u["unclosed"][1]
    ll_one = "; header\ndefine i32 @lastline() { ret i32 0 }"
    fns_o = _extract_defined_ir_functions(ll_one)
    assert set(fns_o.keys()) == {"lastline"}


def test_caller_harness_and_checklist() -> None:
    from pulse_opt.caller_harness import build_caller_checklist, render_caller_cbmc_harness

    chk = build_caller_checklist(
        fn_name="any_json16",
        width_bytes=16,
        kind="any_true",
        evidence="user-asserted",
        cbmc_harness_rel="caller_cbmc_harness.c",
    )
    assert "Fixed-width 16-byte" in chk["proved_scope"]
    assert len(chk["caller_obligations"]) == 3
    assert "--cmd-old" in chk["bench_caller_cmd"] and "--cmd-new" in chk["bench_caller_cmd"]
    assert "caller_cbmc_harness.c" in chk["cbmc_cmd"]

    for kind in ("any_true", "first_pos", "count_match", "match_mask"):
        h = render_caller_cbmc_harness(
            fn_name="scan16",
            width_bytes=16,
            kind=kind,
            hit_set=set(range(0x20)) | {ord('"'), ord("\\")},
        )
        assert "__CPROVER_assume" in h and "caller_scalar_ref" in h and "caller_fast_path" in h
        assert "assert(got == ref);" in h


def test_v10_p0_p1_negative_guards() -> None:
    import shutil as _shutil
    import tempfile as _tf
    from pulse_opt.asm_verify import UnsupportedAsmInsn, lift_aarch64_to_smt2, verify_asm_against_spec
    from pulse_opt.repo_scan import scan_repository
    from pulse_opt.rust_frontend import _detect_rust_sig, _sanitize_rustc_ll

    # P0-1: uninitialized register, uninitialized NZCV flag, uninitialized movk MUST fail closed
    for bad_seq in (
        ["mov w0, w1", "ret"],
        ["cset w0, eq", "ret"],
        ["movk w0, #1", "ret"],
        ["mov x0, #0", "ldrb w0, [x0]", "ret"],  # P0-2: overwritten x0 base pointer
        ["mov x19, #0", "mov w0, #0", "ret"],  # callee-saved clobber
        ["mov w0, #0", "ret x8"],  # explicit ret target
        ["mov w8, #1", "orr w0, w8, #1, lsl #12", "ret"],  # illegal imm shift on orr
        ["movz w0, #1, lsl #32", "ret"],  # invalid shift for 32-bit movz
        ["fmov w0, s1", "ret"],  # uninitialized NEON register read
        ["ldr q8, [x0]", "mov w0, #0", "ret"],  # callee-saved NEON v8 clobber
        ["ldr q0, [x0]", "shrn.8b v0, v0, #9", "fmov x8, d0", "mov w0, w8", "ret"],  # invalid shrn shift
        ["ldr q0, [x0]", "cmtst.16b v0, v0, #0", "mov w0, #0", "ret"],  # invalid #0 on cmtst
        ["ldr q0, [x0]", "umaxv b0, v0.4s", "mov w0, #0", "ret"],  # mismatched umaxv dst width
        ["ldr q0, [x0]", "shrn v0.8b, v0.4s, #4", "mov w0, #0", "ret"],  # mismatched shrn src arr
    ):
        try:
            lift_aarch64_to_smt2(bad_seq, 16)
            raise AssertionError(f"expected UnsupportedAsmInsn for {bad_seq}")
        except UnsupportedAsmInsn:
            pass

    # R3 P1: invalid width_bytes (65, 1.5, True) MUST return UNSUPPORTED_ASM BEFORE lifting
    from typing import Any, cast

    for bad_w in (65, 1.5, True):
        r_bw = verify_asm_against_spec(
            disasm=["mov w0, #0", "ret"],
            raw_code_sha256="test",
            symbol="t",
            arch="aarch64",
            width_bytes=cast(Any, bad_w),
            hit_set=set(),
            kind="any_true",
        )
        assert r_bw.status == "UNSUPPORTED_ASM"

    # P0-3: cmp w8, #1, lsl #12 must compare 1 vs 4096 (yields 0, NOT 1)
    if _shutil.which("z3"):
        r_eq0 = verify_asm_against_spec(
            disasm=["mov w8, #1", "cmp w8, #1, lsl #12", "cset w0, eq", "ret"],
            raw_code_sha256="test",
            symbol="t",
            arch="aarch64",
            width_bytes=16,
            hit_set=set(),  # constant 0 for any_true
            kind="any_true",
        )
        assert r_eq0.status == "VERIFIED_ASM", f"lsl #12 should yield 0: {r_eq0}"
        r_eq1 = verify_asm_against_spec(
            disasm=["mov w8, #1", "cmp w8, #1, lsl #12", "cset w0, eq", "ret"],
            raw_code_sha256="test",
            symbol="t",
            arch="aarch64",
            width_bytes=16,
            hit_set=set(range(256)),  # constant 1 for any_true
            kind="any_true",
        )
        assert r_eq1.status == "REFUTED_ASM", f"lsl #12 must NOT match constant 1: {r_eq1}"

        # P1-4 (R2): out-of-range hit_set and invalid width_bytes MUST be rejected as UNSUPPORTED_ASM
        for bad_hs in (set(range(1, 257)), {-1}, {256}):
            r_bad_hs = verify_asm_against_spec(
                disasm=["mov w0, #1", "ret"],
                raw_code_sha256="test",
                symbol="t",
                arch="aarch64",
                width_bytes=16,
                hit_set=bad_hs,
                kind="any_true",
            )
            assert r_bad_hs.status == "UNSUPPORTED_ASM", f"must reject invalid hit_set: {r_bad_hs}"
        r_bad_w = verify_asm_against_spec(
            disasm=["mov w0, #0", "ret"],
            raw_code_sha256="test",
            symbol="t",
            arch="aarch64",
            width_bytes=0,
            hit_set=set(),
            kind="match_mask",
        )
        assert r_bad_w.status == "UNSUPPORTED_ASM"

        # P1-1 (NEON review): ELF-syntax NEON memchr2 (`orr v0.16b, v1.16b, v0.16b`, etc.) MUST verify
        r_elf_neon = verify_asm_against_spec(
            disasm=[
                "ldr q0, [x0]",
                "movi v1.16b, #0xa",
                "cmeq v1.16b, v0.16b, v1.16b",
                "movi v2.16b, #0xd",
                "cmeq v0.16b, v0.16b, v2.16b",
                "orr v0.16b, v1.16b, v0.16b",
                "shrn v0.8b, v0.8h, #0x4",
                "fmov x8, d0",
                "ctz x8, x8",
                "lsr w0, w8, #2",
                "ret",
            ],
            raw_code_sha256="elf_neon",
            symbol="t",
            arch="aarch64",
            width_bytes=16,
            hit_set={10, 13},
            kind="first_pos",
        )
        assert r_elf_neon.status == "VERIFIED_ASM", f"ELF NEON memchr2 failed: {r_elf_neon}"

        # P2-2: match_mask spec supported cleanly without ValueError
        r_mm = verify_asm_against_spec(
            disasm=["mov w0, #0", "ret"],
            raw_code_sha256="test",
            symbol="t",
            arch="aarch64",
            width_bytes=16,
            hit_set=set(),
            kind="match_mask",
        )
        assert r_mm.status == "VERIFIED_ASM"

    # P1-3: Rust u64 return type must be rejected (no silent truncation to u32)
    try:
        _detect_rust_sig("pub fn bad_u64(s: &[u8]) -> u64 { 0 }\n", "bad_u64")
        raise AssertionError("expected ValueError for u64 Rust return type")
    except ValueError:
        pass

    # P1-2: Rust IR sanitizer rejects EH instructions and bb_rust0 collisions
    with _tf.TemporaryDirectory(prefix="popt-rs-neg-") as td:
        eh_ll = Path(td) / "eh.ll"
        eh_ll.write_text("define i32 @f() personality ptr @rust_eh_personality {\n  invoke void @g() to label %a unwind label %b\n}\n", encoding="utf-8")
        try:
            _sanitize_rustc_ll(eh_ll)
            raise AssertionError("expected ValueError on EH invoke")
        except ValueError:
            pass
        col_ll = Path(td) / "col.ll"
        col_ll.write_text("define i32 @f() {\nstart:\n  br label %0\n0:\n  br label %bb_rust0\nbb_rust0:\n  ret i32 0\n}\n", encoding="utf-8")
        try:
            _sanitize_rustc_ll(col_ll)
            raise AssertionError("expected ValueError on bb_rust0 collision")
        except ValueError:
            pass

        # P1-5 & P1-6: repo_scan skips symlinks and safely quotes spaces / leading '-'
        scan_dir = Path(td) / "scan_root"
        scan_dir.mkdir()
        weird = scan_dir / "-weird file.h"
        weird.write_text(
            "static inline uint32_t scan16(const uint8_t *p) {\n"
            "  for (unsigned i = 0; i < 16U; i++) if (p[i] >= 0x80U) return 1U;\n"
            "  return 0U;\n"
            "}\n",
            encoding="utf-8",
        )
        sym = scan_dir / "link.h"
        sym.symlink_to(weird)
        sc = scan_repository(scan_dir)
        assert sc["skipped_files"] == 1 and len(sc["findings"]) == 1
        assert sc["findings"][0]["recommended_argv"][2] == "./-weird file.h"
        assert "'./-weird file.h'" in sc["findings"][0]["recommended_cmd"]
        # P1-2 (R2): direct symlink target (file & dir) MUST be rejected before resolve()
        for sym_target in (sym, Path(td) / "dir_link"):
            if sym_target.name == "dir_link":
                sym_target.symlink_to(scan_dir)
            try:
                scan_repository(sym_target)
                raise AssertionError(f"must reject direct symlink target: {sym_target}")
            except ValueError:
                pass
        # P1-3 (R2): single file > 1MiB MUST be skipped
        huge = Path(td) / "huge.c"
        huge.write_bytes(b" " * (1024 * 1024 + 1))
        sc_huge = scan_repository(huge)
        assert sc_huge["files_scanned"] == 0 and sc_huge["skipped_files"] == 1


def main() -> int:
    test_egraph_identities_32_and_64()
    test_egraph_parser_and_to_c_guards()
    test_build_driver_pure_helpers()
    test_k2_and_bench_helpers()
    test_r1_parser_fail_closed()
    test_tv_validate_pure_helpers()
    test_caller_harness_and_checklist()
    test_v10_p0_p1_negative_guards()
    # 7. Bench DRIVER_TEMPLATE syntax check (catches undeclared vars / bad C template formatting)
    import shutil
    import subprocess as _sp
    import tempfile as _tf
    from pulse_opt.bench import DRIVER_TEMPLATE

    clang_bin = None
    for cand_c in ("/opt/homebrew/opt/llvm/bin/clang", "/usr/bin/clang", shutil.which("clang")):
        if not cand_c or not Path(cand_c).is_file():
            continue
        chk = _sp.run([cand_c, "--version"], capture_output=True, text=True, check=False)
        if chk.returncode == 0:
            clang_bin = cand_c
            break
    if clang_bin:
        with _tf.TemporaryDirectory(prefix="popt-drv-syn-") as d_tmp:
            perf_inc = REPO / "pulse_opt" / "data"
            from pulse_opt.bench import render_driver_c
            for step_b, knd in ((16, "any_true"), (64, "any_true"), (16, "first_pos"), (16, "count_match"), (16, "match_mask")):
                stub_c = Path(d_tmp) / f"drv_{step_b}_{knd}.c"
                stub_c.write_text(
                    "#include <stdint.h>\n"
                    "static inline uint32_t dummy_lhs(const uint8_t *p) { return p[0] >= 0x80U; }\n"
                    "static inline uint32_t pulse_opt_cand(const uint8_t *p) { return p[0] >= 0x80U; }\n"
                    + render_driver_c(lhs_expr="dummy_lhs(p)", safe_byte=0x41, hit_byte=0x80, step_bytes=step_b, kind=knd, fill_hit_block=0),
                    encoding="utf-8",
                )
                r_syn = _sp.run(
                    [clang_bin, "-fsyntax-only", "-D_GNU_SOURCE", f"-I{perf_inc}", str(stub_c)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert r_syn.returncode == 0, f"DRIVER_TEMPLATE syntax error (step={step_b}, kind={knd}): {r_syn.stderr}{r_syn.stdout}"

    # 8. v0.3 review regression guards: use-site operator precedence, reprove ancestor guard, K2 running average
    from pulse_opt.build_driver import _patch_use_site_calls
    from pulse_opt.reprove import reprove_bundle
    from pulse_opt.toolchain import load_toolchain

    for bad_c in (
        "int f(const uint8_t *p) { return first_non_ascii16(p) != 16 + k; }",
        "int f(const uint8_t *p) { return x < first_non_ascii16(p) != 16; }",
        "int f(const uint8_t *p) { return x == first_non_ascii16(p) != 16; }",
        "int f(const uint8_t *p) { return obj.first_non_ascii16(p) != 16; }",
    ):
        try:
            _patch_use_site_calls(
                bad_c,
                "first_non_ascii16",
                "ne16",
                "static inline uint32_t pulse_opt_cand(const uint8_t *p) { return 0U; }",
            )
            raise AssertionError(f"must not rewrite unsafe expression: {bad_c}")
        except ValueError:
            pass

    from pulse_opt.build_driver import _parse_compiler_argv
    _, _, pp_u, _, _, _ = _parse_compiler_argv(["clang", "-O3", "-funsigned-char", "-std=c11", "-c", "a.c"])
    assert "-funsigned-char" in pp_u and "-std=c11" in pp_u, f"semantic flags missing: {pp_u}"

    patched_ok = _patch_use_site_calls(
        "int f(const uint8_t *p) { if (first_non_ascii16(p) != 16U) return 1; return 0; }",
        "first_non_ascii16",
        "ne16",
        "static inline uint32_t pulse_opt_cand(const uint8_t *p) { return 0U; }",
    )
    assert "_popt_fused_first_non_ascii16_ne16(p) != 0U" in patched_ok

    # Golden bundle completeness check (manifest + a.ll + b.ll + proof.lrat must all be tracked)
    gb = REPO / "verification" / "golden_bundles" / "pair_ascii16_swar"
    for fname in ("manifest.json", "a.ll", "b.ll", "proof.lrat"):
        assert (gb / fname).is_file(), f"golden bundle missing {fname}"

    # reprove must reject ancestor output directory even with force=True
    try:
        reprove_bundle(gb, gb.parent, load_toolchain(), force=True)
        raise AssertionError("reprove must reject ancestor out_dir")
    except ValueError as exc:
        assert "overlap" in str(exc).lower()

    # v0.5 pure-Python unit checks: TV flag normalization, guard parsing, scan interval decomposition
    from pulse_opt.fuse_scans import _decompose_intervals
    from pulse_opt.guarded_opt import _parse_guard_to_c
    from pulse_opt.tv_validate import extract_ir_build_flags

    tv_flags = extract_ir_build_flags(
        ["clang", "-O3", "-funsigned-char", "-std=c11", "-DDEBUG=1", "-I", "/inc", "-c", "app.c", "-o", "app.o"]
    )
    assert "-O3" in tv_flags and "-funsigned-char" in tv_flags and "-std=c11" in tv_flags
    assert "-c" not in tv_flags and "-o" not in tv_flags and "app.o" not in tv_flags and "app.c" not in tv_flags

    assert _decompose_intervals({10, 11, 12, 34, 0x80, 0x81}) == [(10, 12), (34, 34), (0x80, 0x81)]
    g_c = _parse_guard_to_c("(x >> 1) <= 255 && y != 0", 32, ["x", "y"], {"x": "_p0", "y": "_p1"})
    assert "<=" in g_c and "!=" in g_c and "&&" in g_c
    # Undeclared variable `_p0` must be rejected
    try:
        _parse_guard_to_c("_p0 <= 255", 32, ["x"], {"x": "_p0"})
        raise AssertionError("expected undeclared variable rejection")
    except ValueError as exc:
        assert "undeclared" in str(exc).lower()
    # Trailing empty guard clause must be rejected
    try:
        _parse_guard_to_c("x <= 255 && ", 32, ["x"], {"x": "_p0"})
        raise AssertionError("expected empty guard clause rejection")
    except ValueError:
        pass

    # P1-1: inspect_checker_root must mark replay_ready=False when pair-checker is absent
    import tempfile as _tempfile
    from pulse_opt.checker_setup import inspect_checker_root

    with _tempfile.TemporaryDirectory(prefix="popt-chk-partial-") as td:
        p_root = Path(td)
        (p_root / "bin").mkdir()
        (p_root / "tools").mkdir()
        (p_root / "bin" / "pequiv").write_text("#!/bin/sh\n", encoding="utf-8")
        (p_root / "tools" / "pequiv-bundle.py").write_text("# stub\n", encoding="utf-8")
        c_info = inspect_checker_root(p_root)
        assert c_info["replay_ready"] is False
        assert "pair-checker" in c_info["missing_checkers"]
        assert "span-checker" in c_info["missing_checkers"]

    # v0.6.1 pure-Python checks: break-even run length & emit-suite schema
    from pulse_opt.bench import _compute_break_even_run
    from pulse_opt.suite_gen import detect_scalar_macro, emit_pequiv_suite

    assert _compute_break_even_run([
        {"run_len": 0, "status": "NO_WIN"},
        {"run_len": 8, "status": "INCONCLUSIVE"},
        {"run_len": 16, "status": "WIN"},
        {"run_len": 64, "status": "WIN"},
    ]) == 16
    assert _compute_break_even_run([
        {"run_len": 0, "status": "WIN"},
        {"run_len": 16, "status": "NO_WIN"},
    ]) is None
    # Comment-only SCALAR token must be ignored; real preprocessor directive detected (including SCALAR_* prefix)
    assert detect_scalar_macro("/* FAKE_SCALAR_COMMENT */\n#if !defined(MY_SCALAR_SCANS)\n") == "MY_SCALAR_SCANS"
    assert detect_scalar_macro("#ifndef SCALAR_SCANS\n#endif\n") == "SCALAR_SCANS"

    with _tempfile.TemporaryDirectory(prefix="popt-suite-pure-") as td:
        hdr = Path(td) / "demo_simd.h"
        hdr.write_text(
            "#include <stdint.h>\n"
            "#if !defined(DEMO_SCALAR_SCANS) && defined(__aarch64__)\n"
            "#endif\n"
            "static inline uint32_t scan_a16(const uint8_t *p) { return p[0]; }\n",
            encoding="utf-8",
        )
        out_json = Path(td) / "pequiv.json"
        cfg = emit_pequiv_suite(hdr, all_fns=True, out_path=out_json)
        assert cfg["schema_version"] == 1
        assert len(cfg["builds"]) == 4 and len(cfg["checks"]) == 3
        assert out_json.is_file()

    # v0.7.0 pure-Python checks: first(P) vs count(!P) disambiguation, explicit const fold, 32B NEON, Hex transform
    from pulse_opt.g1_synth import _classify_mixed_probe, synthesize_candidates
    from pulse_opt.outbuf_opt import classify_byte_transform, synthesize_transform_candidates

    ambig_vals = [16 if b < 0x80 else 0 for b in range(256)]
    k_first, hs_first = _classify_mixed_probe(
        ambig_vals,
        {"b0": 0, "b1": 0x80, "b1_at_0": 0, "b1_at_1": 1, "b1_at_02": 0, "b0_at_0": 0, "b0_at_1": 0, "b0_at_02": 0},
        16,
        "auto",
    )
    assert k_first == "first_pos" and hs_first == set(range(0x80, 256))
    k_cnt, hs_cnt = _classify_mixed_probe(
        ambig_vals,
        {"b0": 0, "b1": 0x80, "b1_at_0": 15, "b1_at_1": 15, "b1_at_02": 14, "b0_at_0": 1, "b0_at_1": 1, "b0_at_02": 2},
        16,
        "auto",
    )
    assert k_cnt == "count_match" and hs_cnt == set(range(0, 0x80))

    assert synthesize_candidates("count_match", set(), arch="aarch64", width_bytes=16)[0].name == "const_0U__const"
    assert synthesize_candidates("count_match", set(range(256)), arch="aarch64", width_bytes=16)[0].name == "const_16U__const"
    assert synthesize_candidates("first_pos", set(), arch="aarch64", width_bytes=16)[0].name == "const_16U__const"
    assert synthesize_candidates("match_mask", set(range(256)), arch="aarch64", width_bytes=16)[0].name == "const_0xFFFFU__const"
    try:
        synthesize_candidates("bogus_kind", set(), arch="aarch64", width_bytes=16)
        raise AssertionError("expected ValueError on unknown kind")
    except ValueError:
        pass

    json_hs = set(range(32)) | {ord('"'), ord("\\")}
    c32_any = {c.name for c in synthesize_candidates("any_true", json_hs, arch="aarch64", width_bytes=32)}
    assert "neon32_multi__any_umaxv" in c32_any and "neon32_lut__any_umaxv" in c32_any and "neon32_multi__any_shrn" in c32_any
    c32_cnt = {c.name for c in synthesize_candidates("count_match", json_hs, arch="aarch64", width_bytes=32)}
    assert "neon32_multi__count_addv" in c32_cnt and "neon32_lut__count_shrn_popcnt" in c32_cnt
    c32_msk = {c.name for c in synthesize_candidates("match_mask", json_hs, arch="aarch64", width_bytes=32)}
    assert "neon32_multi__match_mask_shrn" in c32_msk

    hex_tbl = []
    for b in range(256):
        if ord("0") <= b <= ord("9"):
            hex_tbl.append(b - ord("0"))
        elif ord("A") <= b <= ord("F"):
            hex_tbl.append(b - ord("A") + 10)
        elif ord("a") <= b <= ord("f"):
            hex_tbl.append(b - ord("a") + 10)
        else:
            hex_tbl.append(0xFF)
    hspec = classify_byte_transform(hex_tbl)
    assert hspec is not None and hspec.kind == "piecewise_affine_default"
    assert hspec.params["default"] == 0xFF and len(hspec.params["ranges"]) == 3
    assert any("vbslq_u8" in c.c_code for c in synthesize_transform_candidates(hspec, 16, "aarch64"))
    assert any("_mm_andnot_si128" in c.c_code for c in synthesize_transform_candidates(hspec, 16, "x86_64", "x86-64-v3"))

    # v0.8.0 pure-Python checks: stateful classifier & candidate generation + multi-mask codegen
    from pulse_opt.fuse_scans import _generate_fused_masks_c
    from pulse_opt.stateful_opt import classify_stateful_probe, synthesize_stateful_candidates

    c0_tog = [0x05555 if b == ord('"') else 0x00000 for b in range(256)]
    c1_tog = [0x1AAAA if b == ord('"') else 0x1FFFF for b in range(256)]
    sk1, hs1 = classify_stateful_probe(c0_tog, c1_tog, {"hit_at_0_c0": 0x1FFFF, "hit_at_1_c0": 0x1FFFE})
    assert sk1 == "toggle_prefix_xor" and hs1 == {ord('"')}

    c0_esc = [0x0AAAA if b == ord("\\") else 0x00000 for b in range(256)]
    c1_esc = [0x15555 if b == ord("\\") else 0x00001 for b in range(256)]
    sk2, hs2 = classify_stateful_probe(c0_esc, c1_esc, {"hit_at_0_c0": 0x00002, "hit_at_1_c0": 0x00004})
    assert sk2 == "escape_parity" and hs2 == {ord("\\")}

    for arch_t in ("aarch64", "x86_64"):
        assert synthesize_stateful_candidates("toggle_prefix_xor", {ord('"')}, arch=arch_t)
        assert synthesize_stateful_candidates("escape_parity", {ord("\\")}, arch=arch_t)
        fc_m, _ = _generate_fused_masks_c(["m_q", "m_bs"], [{ord('"')}, {ord("\\")}], "fused_m", arch_t)
        assert "uint64_t fused_m" in fc_m

    test_ir_pipeline_wrapper_and_unlined_call_detection()

    print("PASS test_unit_pure: all pure-Python unit tests passed")
    return 0


def test_ir_pipeline_wrapper_and_unlined_call_detection() -> None:
    from pulse_opt.ir_pipeline import (
        _extract_non_intrinsic_call_callee,
        _find_wrapper_non_intrinsic_calls,
        _generate_wrapper_c,
        _strip_llvm_comment,
    )

    # Wrapper generation must emit guarded clang::always_inline statement attribute & pragmas for all signatures
    w_ptr = _generate_wrapper_c("my_fn", "none", "pulse_opt_target", "ptr16")
    assert "uint32_t pulse_opt_target(const uint8_t *p) { _POPT_ALWAYS_INLINE_STMT return my_fn(p); }" in w_ptr
    assert "#pragma clang diagnostic push" in w_ptr
    assert '#pragma clang diagnostic ignored "-Wignored-attributes"' in w_ptr
    assert '#pragma clang diagnostic ignored "-Wc23-extensions"' in w_ptr
    assert "#pragma clang diagnostic pop" in w_ptr
    assert "clang::always_inline" in w_ptr

    w_ne16 = _generate_wrapper_c("my_fn", "ne16", "pulse_opt_target", "ptr16")
    assert "(my_fn(p) != 16U ? 1U : 0U)" in w_ne16

    w_u32 = _generate_wrapper_c("my_fn", "none", "pulse_opt_target", "u32_u32")
    assert "uint32_t pulse_opt_target(uint32_t x) { _POPT_ALWAYS_INLINE_STMT return my_fn(x); }" in w_u32

    w_out = _generate_wrapper_c("my_fn", "none", "pulse_opt_target", "outbuf")
    assert "void pulse_opt_target(const uint8_t *restrict in, uint8_t *restrict out) { _POPT_ALWAYS_INLINE_STMT my_fn(in, out); }" in w_out

    # Wrapper validation errors
    for bad_args, err_substr in [
        (("bad-fn", "none", "pulse_opt_target", "ptr16"), "fn_name"),
        (("my_fn", "none", "bad-wrap", "ptr16"), "wrapper_sym"),
        (("my_fn", "unknown_us", "pulse_opt_target", "ptr16"), "unsupported use_site"),
        (("my_fn", "ne16", "pulse_opt_target", "u32_u32"), "ptr16"),
        (("my_fn", "ne16", "pulse_opt_target", "outbuf"), "outbuf"),
    ]:
        try:
            _generate_wrapper_c(*bad_args)
            raise AssertionError(f"expected ValueError for {bad_args}")
        except ValueError as exc:
            assert err_substr in str(exc), f"unexpected error for {bad_args}: {exc}"

    # Comment stripper must preserve semicolons and escaped quotes inside string literals
    assert _strip_llvm_comment('  %1 = call i32 asm "mov \\" ; x", "=r"() ; trailing') == (
        '  %1 = call i32 asm "mov \\" ; x", "=r"() '
    )
    assert _strip_llvm_comment('  %1 = add i32 %a, %b ; comment "not a string"') == "  %1 = add i32 %a, %b "
    assert _strip_llvm_comment("  ret i32 0") == "  ret i32 0"

    # Callee extraction edge cases: @asm function, %asm arg, __asm__ renamed symbol, indirect call, inline asm, operand bundle
    assert _extract_non_intrinsic_call_callee("%1 = tail call i32 @asm(ptr %0)") == "@asm"
    assert _extract_non_intrinsic_call_callee("%1 = call i32 @my_fn(ptr %asm)") == "@my_fn"
    assert _extract_non_intrinsic_call_callee('%1 = tail call i32 @"\\01external_fn"(ptr %0)') == '@"\\01external_fn"'
    assert _extract_non_intrinsic_call_callee('%1 = call i32 %callee() [ "note @helper()"() ]') == "%callee"
    assert _extract_non_intrinsic_call_callee('%1 = call i32 @real_fn() [ "note @helper()"() ]') == "@real_fn"
    assert _extract_non_intrinsic_call_callee('%1 = call i32 asm sideeffect "nop ; @my_fn()", "=r"()') is None
    assert _extract_non_intrinsic_call_callee('%1 = call i8 @llvm.aarch64.neon.umaxv.i8.v16i8(<16 x i8> %v)') is None
    assert _extract_non_intrinsic_call_callee('%1 = call i32 @llvm.foo() [ "bundle"("@target_fn()") ]') is None

    # Direct / tail / musttail / notail / invoke calls inside wrapper must be detected (including __asm__ renamed)
    # Also ensure an earlier function whose section attribute or quoted name mentions `@pulse_opt_target(` is ignored.
    ll_tail = """
define i32 @decoy_section(ptr %0) section "foo @pulse_opt_target(" {
  %1 = tail call i32 @decoy_helper(ptr %0)
  ret i32 %1
}
define i32 @"foo @pulse_opt_target("(ptr %0) {
  %1 = tail call i32 @decoy_helper2(ptr %0)
  ret i32 %1
}
define i32 @jsx_text_stop16(ptr %0) {
  ret i32 16
}
define range(i32 0, 2) i32 @pulse_opt_target(ptr %0) {
  %2 = tail call i32 @jsx_text_stop16(ptr noundef %0)
  ret i32 %2
}
"""
    assert _find_wrapper_non_intrinsic_calls(ll_tail, "pulse_opt_target") == [
        ("@jsx_text_stop16", "%2 = tail call i32 @jsx_text_stop16(ptr noundef %0)")
    ]

    # Multi-line function header (`{` on subsequent line) and all call/invoke forms
    ll_variants = """
define void @pulse_opt_target(ptr %0, ptr %1)
  local_unnamed_addr #0
{
  call void @target_fn(ptr %0, ptr %1)
  %a = musttail call fastcc i32 @"\\01external_fn"(ptr %0)
  %b = notail call i32 @asm(ptr %0)
  %c = invoke i32 @target_fn(ptr %asm) to label %ok unwind label %err
ok:
  ret void
err:
  ret void
}
"""
    hits = _find_wrapper_non_intrinsic_calls(ll_variants, "pulse_opt_target")
    assert [c for c, _ in hits] == ["@target_fn", '@"\\01external_fn"', "@asm", "@target_fn"], f"unexpected hits: {hits}"

    # Must NOT false-positive on intrinsics, inline asm (even mentioning @fn), comments,
    # non-call references, operand bundles, or functions before/after the wrapper
    ll_clean = """
define i32 @before_caller(ptr %0) {
  %1 = tail call i32 @jsx_text_stop16(ptr %0)
  ret i32 %1
}
define i32 @pulse_opt_target(ptr %0) {
  ; tail call i32 @jsx_text_stop16(ptr %0)
  %1 = call i8 @llvm.aarch64.neon.umaxv.i8.v16i8(<16 x i8> zeroinitializer)
  %2 = call i32 asm "nop ; @jsx_text_stop16()", "=r"()
  %3 = bitcast ptr @jsx_text_stop16 to ptr
  %3b = add i32 0, 0 ; not a call
  %3c = load ptr, ptr @jsx_text_stop16, align 8 ; { non-ending brace }
  %4 = call i32 @llvm.foo() [ "bundle"("@jsx_text_stop16()") ]
  ret i32 %4
}
define i32 @after_caller(ptr %0) {
  %1 = tail call i32 @jsx_text_stop16(ptr %0)
  ret i32 %1
}
"""
    assert _find_wrapper_non_intrinsic_calls(ll_clean, "pulse_opt_target") == []


if __name__ == "__main__":
    raise SystemExit(main())
