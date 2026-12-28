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
    assert "const uint8_t * const _popt_p = buf;" in patched and "return _popt_p[0] >> 7;" in patched and "skip64" in patched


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
    commented = parse_llvm_scalar_fn(
        'define i32 @f() #0 {\n  ret i32 0 ; result:\n}\nattributes #0 = { nounwind } ; noreturn }', "f"
    )
    assert commented.body_lines == ["ret i32 0"] and not commented.ret_noreturn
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

    from pulse_opt.tv_validate import _external_calls, normalize_single_c_compiler_cmd
    from unittest import TestCase

    for option in "-F -iframework -iprefix -iwithprefix -iwithprefixbefore -imultilib -arch -target -mllvm -Xclang -Xlinker -Xpreprocessor -Xassembler -u -e -T -z -b -V -B --param".split():
        for value in ("SDK.a", "input.c", "-c"):
            args = [option, value, "-DFEATURE=1"]
            assert extract_ir_build_flags(normalize_single_c_compiler_cmd(["clang", *args, "main.c"])) == args
    with TestCase().assertRaises(ValueError):
        extract_ir_build_flags(["clang", "--unknown-search", "SDK.a", "-DFEATURE=1"])
    body = "define void @f(i32 %x) {\n%p0 = add i32 %x, 1\ncall void @sink(i32 %x)\nret void\n}"
    assert _external_calls(body, set(), {}, {"p0"}) is None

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
    try:
        _extract_defined_ir_functions(ll_unclosed)
    except ValueError as exc:
        assert "unterminated define" in str(exc)
    else:
        raise AssertionError("unterminated define must raise ValueError")
    ll_one = "; header\ndefine i32 @lastline() { ret i32 0 }"
    fns_o = _extract_defined_ir_functions(ll_one)
    assert set(fns_o.keys()) == {"lastline"}


def test_legacy_sse_alignment() -> None:
    from pulse_opt.asm_verify_x86 import UnsupportedAsmInsn, lift_x86_64_to_smt2

    for op in "pcmpeqb pcmpgtb por pand pxor pandn pshufb pmaxub pminub paddb psubb".split():
        def lift(src):
            lift_x86_64_to_smt2(["pxor xmm0, xmm0", f"{op} xmm0, {src}", "pmovmskb eax, xmm0", "ret"], 16)

        lift("xmm0")
        try:
            lift("xmmword ptr [rdi]")
        except UnsupportedAsmInsn as exc:
            assert "align" in str(exc)
        else:
            raise AssertionError(op)


def test_compute_reads() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch
    from pulse_opt import compute_kernels as ck

    from pulse_opt.toolchain import Toolchain

    tc = Toolchain(REPO, Path("clang"), Path("llvm-objdump"), "generic", "x86_64", None, REPO)
    with patch.object(ck, "_count_fn_insns", return_value=1), patch.object(ck.subprocess, "run") as run:
        run.return_value = SimpleNamespace(returncode=0, stdout="verdict: Equal", stderr="")
        for spec in ck.COMPUTE_KERNELS.values():
            report = ck.verify_compute_kernel(spec, tc, target_arch="x86_64")
            assert report.verified and report.required_readable_bytes == (spec.in_bytes or 0)
            if spec.in_bytes:
                cmd = run.call_args_list[-2].args[0]
                assert f"required_readable_bytes={spec.in_bytes}" in report.verdict
                if spec.out_param is None:
                    mode = "window" if spec.name == "varint_decode_u32" else "lhs-implied"
                    assert cmd[cmd.index("--footprint") + 1] == mode
                else:
                    assert "footprint=assumed" in report.verdict
                assert f"{spec.in_bytes} contiguous" in report.assumptions[0]


def test_stateful_reads() -> None:
    from unittest.mock import MagicMock, Mock, patch
    from pulse_opt import stateful_opt as so

    tc = MagicMock(arch="aarch64", clang_base_flags=lambda: [])
    feat = Mock(insn_count=1, vec_gpr_xfers=0, branch_count=0, code_bytes=4)

    def run(cmd, **kwargs):
        prove = "prove-pair" in cmd
        if prove:
            assert cmd[cmd.index("--footprint") + 1] == "lhs-implied"
        return Mock(returncode=0, timed_out=False, stdout="verdict: Equal (checked)" if prove else "verdict: Equal (replayed)")

    with patch.object(so, "probe_stateful_block16", return_value=("toggle_prefix_xor", {34})), \
         patch.object(so.subprocess, "run"), patch.object(so, "_run_bounded", run), \
         patch.object(so, "_extract_machine_fingerprint", return_value=(None, feat, None)), \
         patch("pulse_opt.assurance.verify_original_lhs_binding"):
        result = so.suggest_stateful_scan(Path(__file__), "scan", tc)
    candidate = result["verified_candidates"][0]
    assert candidate["read_footprint_bytes"] == 16
    assert candidate["composition_read_footprint_bytes"] == 32
    for size in (16, 32):
        assert any(f"{size} contiguous" in a for a in result["assurance"]["assumptions"])


def test_caller_harness_and_checklist() -> None:
    from pulse_opt.caller_harness import build_caller_checklist, render_caller_cbmc_harness

    for kind, hit, miss, op in (("any_true", 1, 0, "!="), ("all_false", 0, 1, "==")):
        code = render_caller_cbmc_harness(fn_name="scan16", width_bytes=16, kind=kind, hit_set={42})
        assert f"if (popt_spec_byte_hit(p[i])) return {hit}U;\n  }}\n  return {miss}U;" in code
        assert f"if (popt_kernel_block(buf + pos) {op} 0U) break;" in code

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

    from pulse_opt.asm_verify import _parse_imm
    from unittest import TestCase
    with TestCase().assertRaises(UnsupportedAsmInsn):
        _parse_imm("#0xZZ")
    result = verify_asm_against_spec(
        disasm=["xor eax, eax", "ret"], raw_code_sha256="synthetic", symbol="f",
        arch="x86_64", width_bytes=1, hit_set=set(), kind="any_true",
        const_pool_relocs={0: ("PAGE", ("ro", "c", 0), bytes(16))},
    )
    assert result.status == "UNSUPPORTED_ASM" and "relocation" in result.detail, result

    returned = ["mov w0, #0", "ret"]
    padded = returned + ["nop", "udf #0", "brk #0x1", "hint #0"]
    assert lift_aarch64_to_smt2(padded, 16) == lift_aarch64_to_smt2(returned, 16)

    # P0-1: uninitialized register, uninitialized NZCV flag, uninitialized movk MUST fail closed
    for bad_seq in (
        ["mov w0, #0", "", "ret"],
        ["mov w0, #0", " \t", "ret"],
        ["mov w0, w1", "ret"],
        ["cset w0, eq", "ret"],
        ["movk w0, #1", "ret"],
        ["mov x0, #0", "ldrb w0, [x0]", "ret"],  # P0-2: overwritten x0 base pointer
        ["mov x19, #0", "mov w0, #0", "ret"],  # callee-saved clobber
        returned + ["str w0, [x0]"],
        padded + ["mov w0, #1"],
        returned + ["ret"],
        returned + ["brk #0x2"],
        returned + ["udf #1"],
        returned + ["hint #1"],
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

        lea = verify_asm_against_spec(
            disasm=["movzx ecx, byte ptr [rdi]", "lea rax, [ecx - 1]", "shr rax, 63", "ret"],
            raw_code_sha256="synthetic", symbol="lea32", arch="x86_64", width_bytes=1,
            hit_set=set(), kind="any_true",
        )
        assert lea.status == "VERIFIED_ASM", lea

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


def test_cli_verdicts() -> None:
    import io
    import json
    from contextlib import redirect_stderr, redirect_stdout
    from types import SimpleNamespace
    from unittest.mock import patch
    from pulse_opt import cli

    empty = dict(verified_candidates=[], verifier_errors=[], hit_set_size=1, state_kind="toggle",
                 arch="aarch64", width_bytes=16, semantics_kind="any_true")
    with patch.object(cli, "load_toolchain", return_value=SimpleNamespace(cpu="test", arch="aarch64")):
        bridge = dict(empty, verified_candidates=[dict(name="bridge", proof_mode="two_step_span_bridge", proof_verdict="Equal")])
        with patch.object(cli, "suggest_span_loop", return_value=bridge), redirect_stdout(io.StringIO()) as output:
            assert cli.main(["suggest-span", "src", "--fn", "f"]) == 0
            assert cli.SPAN_BRIDGE_ASSUMPTION in output.getvalue()
        for cmd, fn in (("suggest-span", "suggest_span_loop"), ("suggest-stateful", "suggest_stateful_scan"),
                        ("suggest-rust", "suggest_rust_kernel")):
            prefix = [] if cmd == "suggest-span" else ["experimental"]
            with patch.object(cli, fn, side_effect=ValueError("unsupported signature")), redirect_stderr(io.StringIO()):
                assert cli.main([*prefix, cmd, "src", "--fn", "f"]) == 4, cmd
            with patch.object(cli, fn, return_value=empty), redirect_stdout(io.StringIO()):
                for flags in ([], ["--json"]):
                    assert cli.main([*prefix, cmd, "src", "--fn", "f", *flags]) == 2, cmd
        with patch.object(cli, "synthesize_ternlog", return_value={"neon_proved": False}), redirect_stdout(io.StringIO()):
            assert cli.main(["experimental", "ternlog", "--expr", "a", "--params", "a,b,c", "--json"]) == 2
        for status, code in (("REFUTED_ASM", 2), ("UNSUPPORTED_ASM", 4)):
            result = SimpleNamespace(status=status, to_dict=lambda: {})
            with patch.object(cli, "verify_asm_from_source", return_value=result), redirect_stdout(io.StringIO()):
                assert cli.main(["experimental", "verify-asm", "src", "--fn", "f", "--json"]) == code

        from pulse_opt.compute_kernels import ComputeProofReport
        report = ComputeProofReport("varint_decode_u32", "test", "aarch64", True, True, 1, 1,
                                    "Equal (required_readable_bytes=5, footprint=window)", "", None, 5, ("read five",))
        buf = io.StringIO()
        with patch.object(cli, "verify_compute_kernel", return_value=report) as verify, redirect_stdout(buf):
            assert cli.main(["experimental", "compute-verify", "--kernel", report.name, "--json"]) == 0
            assert verify.call_args.kwargs["force"] is False
            with redirect_stdout(io.StringIO()):
                assert cli.main(["experimental", "compute-verify", "--kernel", report.name, "--force"]) == 0
            assert verify.call_args.kwargs["force"] is True
        row = json.loads(buf.getvalue())["results"][0]
        assert row["required_readable_bytes"] == 5 and row["assumptions"] == ["read five"]
        assert row["footprint_mode"] == "window"


def test_adapter_deadline() -> None:
    import time
    from pulse_opt.supercoder import _query_llm_adapter

    start = time.monotonic()
    result = _query_llm_adapter("sh -c 'sleep 4 & wait'", {}, timeout=1)
    assert result == ([], "llm_timeout") and 0.8 <= time.monotonic() - start < 3
    for stream, fd in (("stdout", 1), ("stderr", 2)):
        cmd = f"""{sys.executable} -c 'import os; os.write({fd}, b"x"*65537)'"""
        assert _query_llm_adapter(cmd, {}, timeout=2) == ([], f"llm_{stream}_limit_exceeded")


def test_action_scripts() -> None:
    import json
    import os
    import subprocess
    import tempfile
    import textwrap

    action = (REPO / "action.yml").read_text()
    scan = subprocess.run([sys.executable, str(REPO / "bin/pulse-opt"), "scan", str(REPO / "test/fixtures/portable_scalar16.h"),
                           "--json"], capture_output=True, text=True, check=True)
    finding = json.loads(scan.stdout)["findings"][0]
    import pulse_opt

    assert f'default: "{pulse_opt.__version__}"' in action
    replay = (REPO / ".github/actions/replay-bundles/action.yml").read_text()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stub = root / "pulse-superopt"
        stub.write_text('#!/bin/sh\nif [ "$2" = "--help" ]; then echo --all-candidates; exit; fi\n'
                        'test "$3" = "--all-candidates" || exit 1\necho "$SCAN_JSON"\n')
        stub.chmod(0o755)
        output, report = root / "output", root / "summary"
        subprocess.run(["bash", "-c", textwrap.dedent(action.rsplit("run: |", 1)[1])],
                       env=dict(os.environ, PATH=td + ":" + os.environ["PATH"], POPT_MODE="scan",
                                POPT_PATH=td, POPT_TOP="1", POPT_FAIL="false", GITHUB_OUTPUT=str(output),
                                GITHUB_STEP_SUMMARY=str(report), SCAN_JSON=json.dumps({"findings": [finding], "total_matches": 7})),
                       check=True)
        assert "findings_count=7" in output.read_text().splitlines()
        assert "Found **7**" in report.read_text() and "Showing **1**" in report.read_text()
        summary = report.read_text()
        assert "None" not in summary and all(finding[k] in summary for k in ("path", "fn_name", "category"))
        stub.unlink()
        (root / "pulse-superopt").symlink_to("/usr/bin/true")
        for schema in ("pequiv-bundle-v1", "unknown-v2"):
            (root / schema).mkdir()
            (root / schema / "manifest.json").write_text(json.dumps({"schema": schema}))
        proc = subprocess.run(["bash", "-e", "-c", textwrap.dedent(replay.rsplit("run: |", 1)[1])],
                              env=dict(os.environ, PATH=td + ":" + os.environ["PATH"], BUNDLES_DIR=td, IN_PE_ROOT=""),
                              capture_output=True, text=True)
        assert proc.returncode != 0 and "unknown-v2" in proc.stdout + proc.stderr
        # Emit a valid prefix before failing, as find can do on a partially unreadable tree.
        finder = root / "find"
        finder.write_text('#!/bin/sh\nprintf "%s\\000" "$1/pequiv-bundle-v1/manifest.json"\nexit 42\n')
        finder.chmod(0o755)
        proc = subprocess.run(["bash", "-e", "-c", textwrap.dedent(replay.rsplit("run: |", 1)[1])],
                              env=dict(os.environ, PATH=td + ":" + os.environ["PATH"], BUNDLES_DIR=td, IN_PE_ROOT=""),
                              capture_output=True, text=True)
        assert proc.returncode != 0 and "Replaying" not in proc.stdout


def test_r4_bundle_binding() -> None:
    import json
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    from pulse_opt import build_driver as driver, cli
    from pulse_opt.ir_pipeline import target_call_guard

    guard = target_call_guard("scan", check_return=True)
    for token in "return void uint32_t uint64_t uint8_t size_t const static inline if for sizeof".split():
        assert f"#ifdef {token}\n" in guard
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bundle = root / "span"
        bundle.mkdir()
        a, b = bundle / "a.ll", bundle / "b.ll"
        a.write_text("original")
        b.write_text("candidate")
        manifest = dict(schema="pequiv-bundle-v1", fn_a="pulse_opt_target", fn_b="pulse_opt_target",
                        bytes=16, footprint="exact")
        meta = bundle / "manifest.json"
        from argparse import Namespace
        from pulse_opt.toolchain import Toolchain
        tc = Toolchain(root, root, root, "", "", None, root)

        def replay(cmd, **kwargs):
            a.write_text("changed")
            assert (Path(cmd[-1]) / "a.ll").read_text() == "original"
            return SimpleNamespace(returncode=0, timed_out=False, stdout="verdict: Equal (replayed)")

        with patch.object(driver, "_run_bounded", side_effect=replay) as run:
            for key, value in (("schema", "bad"), ("fn_a", "other"), ("fn_b", "other"), ("bytes", 32), ("bytes", 16.0)):
                meta.write_text(json.dumps({**manifest, key: value}))
                assert not driver._replay_and_bind_bundle(bundle, a, b, "exact", tc, width_bytes=16)
            run.assert_not_called()
            meta.write_text(json.dumps(manifest))
            assert driver._replay_and_bind_bundle(bundle, a, b, "exact", tc, width_bytes=16)

        (root / "tools").mkdir()
        (root / "tools/pequiv-bundle.py").touch()
        lhs = root / "bridge"
        lhs.mkdir()
        (lhs / "a.ll").write_text("bridge")
        (root / "result.json").write_text(json.dumps(dict(schema="popt-span-result-v1", verified_candidates=[
            dict(bundle_dir="span", lhs_bridge_bundle_dir="bridge", proof_mode="two_step_span_bridge", bridge_binding={})])))
        checked = []

        def bind(left, right, binding):
            checked.extend([left, right])
            assert (right.parent / "result.json").is_file()
            (lhs / "a.ll").write_text("replaced")
            a.write_text("replaced")

        def replay_span(cmd, **kwargs):
            snap = Path(cmd[-1])
            assert snap == checked.pop(0)
            assert (snap / "a.ll").read_text() != "replaced"
            return SimpleNamespace(returncode=0, stdout="verdict: Equal (replayed, len < 2^63)\n", stderr="")

        with patch.object(cli, "resolve_pulse_equiv_root", return_value=root), patch.object(
                cli, "verify_span_bridge_binding", side_effect=bind), patch.object(cli.subprocess, "run", side_effect=replay_span) as calls:
            assert cli.cmd_replay_span(Namespace(bundle=bundle)) == 0
            assert calls.call_count == 2 and not checked


def test_direct_target_timeout() -> None:
    import subprocess
    from unittest.mock import patch
    from pulse_opt.ir_pipeline import check_direct_target

    with patch("pulse_opt.ir_pipeline.subprocess.run", side_effect=subprocess.TimeoutExpired("clang", 30)):
        try:
            check_direct_target(["clang"], "probe.c", "main", "span_fn", probe=True)
        except ValueError as exc:
            assert "cannot verify target symbol span_fn" in str(exc)
            assert isinstance(exc.__cause__, subprocess.TimeoutExpired)
        else:
            raise AssertionError("target check ignored timeout")


def test_malformed_relocation_header() -> None:
    from unittest.mock import patch
    from pulse_opt.asm_verify_x86 import UnsupportedAsmInsn, extract_strict_x86_64_disasm

    with patch("pulse_opt.asm_verify_x86.subprocess.run") as run:
        run.return_value.returncode = 0
        run.return_value.stdout = "RELOCATION RECORDS FOR [.text]: garbage"
        try:
            extract_strict_x86_64_disasm(Path("objdump"), Path("unused.o"), "kernel")
        except UnsupportedAsmInsn as exc:
            assert "relocation" in str(exc), exc
        else:
            raise AssertionError("accepted malformed relocation header")


def test_compute_preservation() -> None:
    import tempfile
    from unittest import TestCase
    from pulse_opt import compute_kernels as ck

    spec = ck.COMPUTE_KERNELS["varint_decode_u32"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp).resolve()
        bundle = out / f"bundle_{spec.name}_arm64"
        bundle.mkdir()
        keep = bundle / "keep"
        keep.touch()
        from typing import Any, cast
        no_tc = cast(Any, None)
        with TestCase().assertRaises(FileExistsError):
            ck.verify_compute_kernel(spec, no_tc, out_dir=out)
        with TestCase().assertRaises(ValueError):
            ck.verify_compute_kernel(spec, no_tc, out_dir=Path.cwd(), force=True)
        assert keep.exists()

        from types import SimpleNamespace
        from unittest.mock import patch
        from pulse_opt.toolchain import Toolchain

        def run(cmd, **kwargs):
            if "--emit-bundle" in cmd:
                Path(cmd[cmd.index("--emit-bundle") + 1]).mkdir()
            return SimpleNamespace(returncode=0, stdout="verdict: Equal", stderr="")

        tc = Toolchain(REPO, Path("clang"), Path("llvm-objdump"), "generic", "arm64", None, REPO)
        with patch.object(ck, "_count_fn_insns", return_value=1), patch.object(ck.subprocess, "run", run):
            report = ck.verify_compute_kernel(spec, tc, out_dir=out, force=True)
            assert report.verified and report.bundle_dir == str(bundle)
            fresh = ck.verify_compute_kernel(spec, tc, out_dir=out / "fresh")
            assert fresh.verified and fresh.bundle_dir is not None and Path(fresh.bundle_dir).is_dir()
        assert not keep.exists() and (bundle / "read_footprint.json").is_file()
        bundle.rename(out / "saved")
        bundle.touch()
        with TestCase().assertRaises(FileExistsError):
            ck.verify_compute_kernel(spec, tc, out_dir=out, force=True)
        assert bundle.is_file()


def test_publish_boundaries() -> None:
    import tempfile
    from unittest import TestCase
    from pulse_opt.reprove import validate_safe_out_dir
    from pulse_opt.cegis_plug import publish_bundle_dir

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        (root / "alias").symlink_to(root)
        with TestCase().assertRaisesRegex(ValueError, "symlink"):
            validate_safe_out_dir(root / "alias/sub/out", [])
        with TestCase().assertRaisesRegex(ValueError, "working directory"):
            publish_bundle_dir(root / "missing", Path.cwd(), True)


def test_protected_inputs() -> None:
    import os
    import tempfile
    from types import SimpleNamespace
    from unittest import TestCase
    from pulse_opt.cegis_plug import run_cegis_loop
    from pulse_opt.pgs_bridge import emit_pgs_derived_cert

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        from pulse_opt.reprove import decode_make_dependencies, snapshot_inputs, verify_inputs
        rule = "popt: gen'1'/x.h a\\ b\\#$$.h " + chr(92) + "\n next.h"
        assert decode_make_dependencies(rule) == [Path("gen'1'/x.h"), Path("a b#$.h"), Path("next.h")]
        cert = root / "cert"
        cert.touch()
        for changed in (cert, root / "header.h"):
            changed.touch()
            snapshot = snapshot_inputs([cert, changed])
            changed.write_text("changed")
            with TestCase().assertRaisesRegex(ValueError, "changed"):
                verify_inputs(snapshot)
        link = root / "link"
        link.symlink_to(cert)
        hardlink = root / "hardlink"
        os.link(cert, hardlink)
        from typing import Any, cast
        no_tc = cast(Any, None)
        contracts: dict[tuple[str, str], Any] = {("a", "f"): SimpleNamespace(cert_path=str(link))}
        for out in (cert, root / "cert.sig", root / "link.sig", hardlink):
            with TestCase().assertRaises(ValueError):
                emit_pgs_derived_cert(out, contracts, [])
        safe = root / "derived.json"
        safe.touch()
        assert emit_pgs_derived_cert(safe, contracts, [])["derived_functions"] == []
        run_cegis_loop("x", ["x"], [], no_tc, out_dir=root, force=True, max_rounds=0)
        from unittest.mock import patch
        with patch.dict("os.environ", PATH=str(root)), TestCase().assertRaisesRegex(ValueError, "overlap"):
            cert.chmod(0o755)
            run_cegis_loop("x", ["x"], ["cert"], no_tc, out_dir=root, force=True, max_rounds=0)
        for cmd in ([sys.executable, str(cert)], [str(cert)]):
            with TestCase().assertRaisesRegex(ValueError, "overlap"):
                run_cegis_loop("x", ["x"], cmd, no_tc, out_dir=root, force=True, max_rounds=0)


def main() -> int:
    test_protected_inputs()
    test_publish_boundaries()
    test_compute_preservation()
    test_malformed_relocation_header()
    test_direct_target_timeout()
    test_r4_bundle_binding()
    test_cli_verdicts()
    test_adapter_deadline()
    test_action_scripts()
    test_egraph_identities_32_and_64()
    test_egraph_parser_and_to_c_guards()
    test_build_driver_pure_helpers()
    test_k2_and_bench_helpers()
    test_r1_parser_fail_closed()
    test_tv_validate_pure_helpers()
    test_legacy_sse_alignment()
    test_compute_reads()
    test_stateful_reads()
    test_caller_harness_and_checklist()
    test_v10_p0_p1_negative_guards()
    test_v223_scan_and_diagnostics()
    test_v224_signed_wraparound_synth()
    test_v240_kernel_workflow_and_merge()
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
    assert "#ifdef my_fn" in w_ptr and "_Static_assert" in w_ptr
    assert "uint32_t pulse_opt_target(const uint8_t *p) { _POPT_ALWAYS_INLINE_STMT return my_fn(p); }" in w_ptr
    assert "#pragma clang diagnostic push" in w_ptr
    assert '#pragma clang diagnostic ignored "-Wignored-attributes"' in w_ptr
    assert '#pragma clang diagnostic ignored "-Wc23-extensions"' in w_ptr
    assert "#pragma clang diagnostic pop" in w_ptr
    assert "clang::always_inline" in w_ptr

    assert "#ifdef pulse_opt_target\n#error \"pulse-opt: wrapper symbol is defined as a macro\"" in w_ptr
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


def test_v223_scan_and_diagnostics() -> None:
    """Regression tests for v2.2.3: scan readonly-cmp/bool/include inference, probe link errors, bench-caller."""
    import json as _json
    import os as _os
    import subprocess as _sp
    import tempfile as _tf
    from pulse_opt.repo_scan import (
        _classify_byte_ptr_params,
        _writes_to_param,
        scan_repository,
    )
    from pulse_opt.span_opt import _format_probe_compile_error

    # 1. Byte-pointer classification & write detection unit checks
    all_p, wr_p = _classify_byte_ptr_params(
        "_array const uint8_t *s, size_t len, _array const uint8_t *t, size_t n"
    )
    assert all_p == ["s", "t"] and wr_p == [], f"const ptrs misclassified: {all_p}, {wr_p}"

    all_p2, wr_p2 = _classify_byte_ptr_params("uint8_t const *a, const uint8_t * const b, uint8_t * const dst")
    assert all_p2 == ["a", "b", "dst"] and wr_p2 == ["dst"], f"const-ptr-to-mutable misclassified: {all_p2}, {wr_p2}"

    all_p3, wr_p3 = _classify_byte_ptr_params("const uint8_t src[16], uint8_t dst[2 * 8], uint8_t *ptrs[4]")
    assert all_p3 == ["src", "dst"] and wr_p3 == ["dst"], f"array params misclassified: {all_p3}, {wr_p3}"

    assert not _writes_to_param("{ if (a[i] == b[i]) return true; }", "a")
    assert _writes_to_param("{ dst[i] = src[i] ^ 1U; }", "dst")
    assert _writes_to_param("{ dst[idx[i]] = src[i]; }", "dst")
    assert _writes_to_param("{ *dst++ = *src++; }", "dst")
    assert _writes_to_param("{ memcpy(dst, src, n); }", "dst")

    # 2. PICT-driven scan classification & include-path inference (all 21 rows when build/pict exists, else 8 seed rows)
    pict_tsv = REPO / "build" / "pict" / "scan_span_diag.tsv"
    if not pict_tsv.is_file():
        pict_tsv = REPO / "verification" / "pict" / "scan_span_diag.seed.tsv"
    rows = [ln.split("\t") for ln in pict_tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header, data_rows = rows[0], rows[1:]
    cmd_map = {
        "suggest_span": "suggest-span",
        "suggest_span_index": "suggest-span-index",
        "suggest_span_count": "suggest-span-count",
        "suggest_span_transform": "suggest-span-transform",
    }
    for idx, row in enumerate(data_rows):
        case = dict(zip(header, row))
        with _tf.TemporaryDirectory(prefix=f"popt-scan-pict-{idx}-") as td:
            root = Path(td)
            (root / ".git").mkdir()
            sub = root / "native" / "base"
            sub.mkdir(parents=True)
            inc_line = ""
            expected_inc: str | None = None
            if case["IncludeLayout"] == "same_dir":
                (sub / "local.h").write_text("#define LOCAL_OK 1\n", encoding="utf-8")
                inc_line = '#include "local.h"\n'
            elif case["IncludeLayout"] == "sibling_dir":
                rt = root / "native" / "runtime"
                rt.mkdir(parents=True)
                (rt / "pal.h").write_text("#define _array\n", encoding="utf-8")
                inc_line = '#include "pal.h"\n// #include "nonexistent_commented.h"\n'
                expected_inc = "../runtime"
            elif case["IncludeLayout"] == "compdb":
                ext_inc = root / "ext_inc"
                ext_inc.mkdir(parents=True)
                (ext_inc / "ext.h").write_text("#define EXT_OK 1\n", encoding="utf-8")
                src_p = sub / "sample.c"
                (root / "compile_commands.json").write_text(
                    _json.dumps(
                        [
                            {
                                "directory": str(root),
                                "file": str(src_p),
                                "arguments": ["clang", "-Iext_inc", "-c", str(src_p)],
                            }
                        ]
                    ),
                    encoding="utf-8",
                )
                inc_line = '#include "ext.h"\n'
                expected_inc = "../../ext_inc"

            ptr_kind = case["PtrKind"]
            if ptr_kind == "one_const":
                params = "_array const uint8_t *s, size_t len"
            elif ptr_kind == "two_const_cmp":
                params = "_array const uint8_t *s, size_t len, _array const uint8_t *t, size_t n"
            elif ptr_kind == "writable_write":
                params = "const uint8_t *src, uint8_t *dst, size_t len"
            elif ptr_kind == "writable_const_ptr_write":
                params = "const uint8_t *src, uint8_t * const dst, size_t len"
            elif ptr_kind == "writable_no_write":
                params = "uint8_t *s, size_t len, uint8_t *t"
            else:
                raise AssertionError(ptr_kind)

            ret_ty = {"bool_ret": "bool", "size_t_ret": "size_t", "void_ret": "void"}[case["RetType"]]
            bk = case["BodyKind"]
            if bk == "any_true":
                body = "for (size_t j = 0; j < len; j++) { if (s[j] >= 0x80U) return 1; } return 0;"
            elif bk == "memchr_multi":
                body = (
                    "for (size_t j = 0; j < len; j++) { if (s[j] == 10U || s[j] == 13U) return 1; } return 0;"
                    if ret_ty == "bool"
                    else "for (size_t j = 0; j < len; j++) { if (s[j] == 10U || s[j] == 13U) return j; } return len;"
                )
            elif bk == "index_return":
                body = "for (size_t i = 0; i < len; i++) { if (s[i] >= 0x80U) return i; } return len;"
            elif bk == "count_loop":
                body = "size_t c = 0; for (size_t j = 0; j < len; j++) { if (s[j] >= 0x80U) c++; } return c;"
            elif bk == "transform_write":
                body = "for (size_t i = 0; i < len; i++) { dst[i] = (uint8_t)(src[i] ^ 0x20U); }"
            else:
                raise AssertionError(bk)

            fname = "sample.c" if case["IncludeLayout"] == "compdb" else "sample.h"
            (sub / fname).write_text(
                f"{inc_line}"
                f"static inline {ret_ty} fn_case({params}) _requires(len <= 1024) {{\n"
                f"  {body}\n"
                "}\n",
                encoding="utf-8",
            )
            res = scan_repository(sub, min_score=10)
            assert len(res["findings"]) == 1, f"PICT row {idx} {case} expected 1 finding, got {res['findings']}"
            f0 = res["findings"][0]
            if case["ExpectedCmd"] == "extract_bool_wrapper":
                assert f0["signature_kind"] == "span_bool", f"PICT row {idx} {case}: {f0}"
                assert f0["extraction_needed"] is True and f0["recommended_argv"] == [], (
                    f"PICT row {idx} {case}: expected bool-wrapper extraction required, got {f0}"
                )
                assert "bool" in f0["note"], f"PICT row {idx} {case}: missing bool wrapper note: {f0}"
            else:
                assert f0["recommended_argv"][1] == cmd_map[case["ExpectedCmd"]], (
                    f"PICT row {idx} {case}: got {f0['recommended_argv']}, signals={f0['signals']}"
                )
            if ptr_kind in ("one_const", "two_const_cmp", "writable_no_write"):
                assert "output_buffer" not in f0["signals"], f"false output_buffer on {case}: {f0}"
                assert f0["category"] != "byte_transform", f"false byte_transform on {case}: {f0}"
            if expected_inc is not None and case["ExpectedCmd"] != "extract_bool_wrapper":
                assert "-I" in f0["recommended_argv"] and expected_inc in f0["recommended_argv"], (
                    f"PICT row {idx} missing -I {expected_inc}: {f0['recommended_argv']}"
                )

    # 3. Real issue repro: femu_bytes_eq, wire_ascii_ieq, wire_prefix_matches, femu_bytes_has_control
    with _tf.TemporaryDirectory(prefix="popt-scan-issue2-") as td:
        root = Path(td)
        (root / "Makefile").write_text("all:\n", encoding="utf-8")
        (root / "native" / "runtime").mkdir(parents=True)
        (root / "native" / "runtime" / "pal.h").write_text("#define _array\n", encoding="utf-8")
        base = root / "native" / "base"
        base.mkdir(parents=True)
        (base / "femu_bytes_decide.h").write_text(
            '#include "pal.h"\n'
            "static inline bool femu_bytes_eq(_array const uint8_t *s, size_t len, _array const uint8_t *t, size_t n) _requires(len <= 4096) {\n"
            "  if (len != n) return false;\n"
            "  for (size_t i = 0; i < len; i++) { if (s[i] != t[i]) return false; }\n"
            "  return true;\n"
            "}\n"
            "static inline bool femu_bytes_has_control(_array const uint8_t *s, size_t len) {\n"
            "  size_t j = 0U;\n"
            "  while (j < len) { if (s[j] == 0U || s[j] == 127U) return true; j++; }\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        sc = scan_repository(base, min_score=10)
        by_fn = {f["fn_name"]: f for f in sc["findings"]}
        assert "femu_bytes_eq" in by_fn and "femu_bytes_has_control" in by_fn
        eq_f = by_fn["femu_bytes_eq"]
        assert "output_buffer" not in eq_f["signals"]
        assert eq_f["category"] != "byte_transform"
        assert eq_f["recommended_argv"][1] == "suggest-span"
        ctl_f = by_fn["femu_bytes_has_control"]
        assert ctl_f["recommended_argv"][1] == "suggest-span"
        assert "-I" in ctl_f["recommended_argv"] and "../runtime" in ctl_f["recommended_argv"]
        assert "extraction_needed" not in ctl_f["signals"]

    # 3b. tmtpy INPUT GAPs: block-commented #include, external compdb -I outside project_root, forward prototype
    with _tf.TemporaryDirectory(prefix="popt-scan-tmt-gaps-") as td:
        ext_only = Path(td) / "external_sdk_inc"
        ext_only.mkdir()
        proj = Path(td) / "proj"
        (proj / ".git").mkdir(parents=True)
        sub = proj / "src" / "mod"
        sub.mkdir(parents=True)
        (proj / "fake_dir").mkdir()
        (proj / "fake_dir" / "ghost.h").write_text("#define GHOST 1\n", encoding="utf-8")
        src_f = sub / "m.c"
        src_f.write_text(
            '/* #include "ghost.h" */\n'
            '// #include "ghost.h"\n'
            "static inline bool proto_only(const uint8_t *s, size_t len);\n"
            "static inline bool real_scan(const uint8_t *s, size_t len) {\n"
            "  for (size_t j = 0; j < len; j++) if (s[j] >= 0x80U) return true;\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        (proj / "compile_commands.json").write_text(
            _json.dumps(
                [
                    {
                        "directory": str(proj),
                        "file": str(src_f),
                        "arguments": ["clang", f"-I{ext_only}", "-c", str(src_f)],
                    }
                ]
            ),
            encoding="utf-8",
        )
        sc_gap = scan_repository(sub, min_score=10)
        assert [f["fn_name"] for f in sc_gap["findings"]] == ["real_scan"]
        argv_gap = sc_gap["findings"][0]["recommended_argv"]
        assert "../../fake_dir" not in argv_gap, f"commented #include leaked into -I: {argv_gap}"
        assert "../../../external_sdk_inc" in argv_gap, f"compdb external -I missing: {argv_gap}"

    # 3c. Review fixes: compdb -iquote/-I/-isystem precedence over base_includes, -I., intermediate symlink rejection, non-void write
    with _tf.TemporaryDirectory(prefix="popt-scan-rev-") as td:
        outside = Path(td) / "outside_dir"
        outside.mkdir()
        (outside / "secret_inc").mkdir()
        proj = Path(td) / "proj"
        (proj / ".git").mkdir(parents=True)
        (proj / "include").mkdir()
        (proj / "q_dir").mkdir()
        (proj / "i_dir").mkdir()
        (proj / "sys_dir").mkdir()
        (proj / "link_parent").symlink_to(outside)
        sub = proj / "src"
        sub.mkdir()
        src_c = sub / "x.c"
        src_c.write_text(
            "static inline bool write_with_ret(const uint8_t *src, uint8_t *dst, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) dst[i] = src[i];\n"
            "  return true;\n"
            "}\n",
            encoding="utf-8",
        )
        (proj / "compile_commands.json").write_text(
            _json.dumps(
                [
                    {
                        "directory": str(proj),
                        "file": str(src_c),
                        "arguments": [
                            "clang",
                            "-isystem", "sys_dir",
                            "-I", "i_dir",
                            "-iquote", "q_dir",
                            "-I", ".",
                            "-I", "link_parent/secret_inc",
                            "-c", str(src_c),
                        ],
                    }
                ]
            ),
            encoding="utf-8",
        )
        sc_rev = scan_repository(proj, min_score=10)
        f_rev = sc_rev["findings"][0]
        assert f_rev["extraction_needed"] is True and "non-void" in f_rev["note"]
        inc_args = [f_rev["recommended_argv"][i + 1] for i, a in enumerate(f_rev["recommended_argv"]) if a == "-I"]
        assert inc_args[:4] == ["i_dir", ".", "q_dir", "sys_dir"], f"wrong compdb include precedence: {inc_args}"
        assert not any("secret_inc" in x for x in inc_args), f"intermediate symlink leaked: {inc_args}"

        # Intermediate symlink for build/compile_commands.json MUST be rejected
        proj2 = Path(td) / "proj2"
        (proj2 / ".git").mkdir(parents=True)
        (outside / "compile_commands.json").write_text(
            _json.dumps([{"directory": str(outside), "file": str(proj2 / "a.c"), "arguments": ["clang", "-Isecret_inc", "-c", "a.c"]}]),
            encoding="utf-8",
        )
        (proj2 / "build").symlink_to(outside)
        (proj2 / "a.c").write_text(
            "static inline bool f(const uint8_t *s, size_t n) { for (size_t i=0;i<n;i++) if (s[i]>=0x80) return true; return false; }\n",
            encoding="utf-8",
        )
        sc_sym_db = scan_repository(proj2, min_score=10)
        assert not any("secret_inc" in a for a in sc_sym_db["findings"][0]["recommended_argv"])

    # 4. Probe compile/link error formatting (including leading warnings before linker error)
    ld_err = (
        "\n".join(f"warn.h:{i}:1: warning: unused variable" for i in range(30))
        + "\nUndefined symbols for architecture arm64:\n"
        '  "_femu_wire_helper", referenced from:\n'
        "      _femu_wire_has_header_ctl in probe-123.o\n"
        "ld: symbol(s) not found for architecture arm64\n"
        "clang: error: linker command failed with exit code 1 (use -v to see invocation)\n"
    )
    fmt_ld = _format_probe_compile_error(ld_err, "femu_wire_has_header_ctl", "span truth-table probe")
    assert "_femu_wire_helper" in fmt_ld and "self-contained header" in fmt_ld
    long_warn_ld = (
        "\n".join(f"warn_{i}.h:1:1: warning: " + ("x" * 120) for i in range(18))
        + "\nUndefined symbols for architecture arm64:\n  \"_deep_sym\", referenced from: _fn\n"
    )
    assert "_deep_sym" in _format_probe_compile_error(long_warn_ld, "fn", "span truth-table probe")
    fmt_syn = _format_probe_compile_error("foo.h:3:1: error: expected ';'", "foo", "span truth-table probe")
    assert "expected ';'" in fmt_syn and "self-contained header" not in fmt_syn

    # 5. bench-caller missing / non-executable / bad shebang / invalid quoting -> clean 1-line stderr, no Traceback
    bin_p = REPO / "bin" / "pulse-opt"
    r_nf = _sp.run(
        [sys.executable, str(bin_p), "bench-caller", "--cmd-old", "./nonexistent_bin_xyz", "--cmd-new", "./nonexistent_bin_xyz2", "--runs", "3"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nf.returncode == 4, f"expected exit 4, got {r_nf.returncode}: {r_nf.stderr}"
    assert "Traceback" not in r_nf.stderr and "not found" in r_nf.stderr and "./nonexistent_bin_xyz" in r_nf.stderr

    with _tf.TemporaryDirectory(prefix="popt-bc-perm-") as td:
        non_exec = Path(td) / "noexec.sh"
        non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        _os.chmod(non_exec, 0o644)
        r_pe = _sp.run(
            [sys.executable, str(bin_p), "bench-caller", "--cmd-old", str(non_exec), "--cmd-new", str(non_exec), "--runs", "3"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_pe.returncode == 4 and "Traceback" not in r_pe.stderr and "permission denied" in r_pe.stderr.lower()

        bad_shebang = Path(td) / "bad_interp.sh"
        bad_shebang.write_text("#!/nonexistent/interp_xyz\nexit 0\n", encoding="utf-8")
        _os.chmod(bad_shebang, 0o755)
        r_bs = _sp.run(
            [sys.executable, str(bin_p), "bench-caller", "--cmd-old", str(bad_shebang), "--cmd-new", str(bad_shebang), "--runs", "3"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bs.returncode == 4 and "Traceback" not in r_bs.stderr and "interpreter or executable not found" in r_bs.stderr

    r_q = _sp.run(
        [sys.executable, str(bin_p), "bench-caller", "--cmd-old", "'unclosed", "--cmd-new", "true", "--runs", "3"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_q.returncode == 4 and "Traceback" not in r_q.stderr and "invalid command syntax" in r_q.stderr

    # 6. suggest --fn-regex invalid regex & OverflowError -> clean exit 4
    with _tf.TemporaryDirectory(prefix="popt-re-bad-") as td:
        hdr = Path(td) / "t.h"
        hdr.write_text("static inline uint32_t f(const uint8_t *p) { return p[0]; }\n", encoding="utf-8")
        for bad_pat in ("[unclosed", "a{4294967296}"):
            r_re = _sp.run(
                [sys.executable, str(bin_p), "suggest", str(hdr), "--fn-regex", bad_pat],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_re.returncode == 4 and "Traceback" not in r_re.stderr and "invalid --fn-regex" in r_re.stderr


def test_v224_signed_wraparound_synth() -> None:
    """Regression tests for v2.2.4: signed int8 wraparound interval decomposition & synthesis."""
    from pulse_opt.g1_synth import (
        _decompose_cmp_terms,
        solve_multi_cmp_or,
        solve_single_cmp,
        synthesize_candidates,
    )

    def eval_terms(terms: list[tuple[str, int, int]]) -> set[int]:
        out: set[int] = set()
        for b in range(256):
            s = b - 256 if b >= 128 else b
            hit = False
            for tag, a, c in terms:
                if tag == "s_lt":
                    assert -127 <= a <= 127, f"s_lt out of int8 range: {a}"
                    hit = hit or (s < a)
                elif tag == "s_gt":
                    assert -128 <= a <= 125, f"s_gt out of int8 range: {a}"
                    hit = hit or (s > a)
                elif tag == "u_range":
                    hit = hit or (a <= b <= c)
                else:
                    raise AssertionError(f"unknown term tag: {tag}")
            if hit:
                out.add(b)
        return out

    # 1. Exhaustive 256-byte semantic equivalence & exact term shapes on all boundary cases
    patterns: dict[str, tuple[set[int], str]] = {
        "wrap_lt_1": (set(range(1)) | set(range(128, 256)), "s_lt"),
        "wrap_lt_32_plus_2": (set(range(32)) | {34, 92} | set(range(128, 256)), "s_lt"),
        "wrap_lt_127": (set(range(127)) | set(range(128, 256)), "s_lt"),
        "wrap_gt_m128": (set(range(128)) | set(range(129, 256)), "s_gt"),
        "wrap_gt_m2": (set(range(128)) | {255}, "s_gt"),
        "signed_0_127": (set(range(128)), "s_gt"),
        "signed_32_127": (set(range(32, 128)), "s_gt"),
        "signed_128_191": (set(range(128, 192)), "s_lt"),
    }
    for pname, (hs, expected_tag) in patterns.items():
        terms = _decompose_cmp_terms(hs)
        assert eval_terms(terms) == hs, f"256B mismatch on {pname}: {terms}"
        assert any(t[0] == expected_tag for t in terms), f"expected {expected_tag} in {pname}: {terms}"
        if pname == "wrap_lt_32_plus_2":
            assert terms == [("s_lt", 32, 0), ("u_range", 34, 34), ("u_range", 92, 92)], f"unexpected terms: {terms}"
            mc = solve_multi_cmp_or(hs, max_terms=3)
            assert mc is not None and "vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(32))" in mc
        else:
            assert len(terms) == 1, f"expected 1-term signed compare for {pname}: {terms}"
            sc = solve_single_cmp(hs)
            assert sc is not None and ("vcltq_s8" in sc or "vcgtq_s8" in sc)

    # Non-255 upper bound MUST NOT falsely fuse into s_lt
    no_255 = set(range(32)) | set(range(128, 255))
    t_no255 = _decompose_cmp_terms(no_255)
    assert eval_terms(t_no255) == no_255 and len(t_no255) == 2

    # Non-128 unsigned wraparound [0..10] U [240..255] still handled by solve_single_cmp unsigned shift
    u_wrap = set(range(11)) | set(range(240, 256))
    assert eval_terms(_decompose_cmp_terms(u_wrap)) == u_wrap
    sc_uw = solve_single_cmp(u_wrap)
    assert sc_uw is not None and "vsubq_u8" in sc_uw

    # Empty & full sets: _decompose_cmp_terms returns [], while solve_multi_cmp_or preserves full-set behavior
    assert _decompose_cmp_terms(set()) == []
    assert _decompose_cmp_terms(set(range(256))) == []
    assert solve_multi_cmp_or(set(range(256))) is not None

    # Boundary cases surfaced by tmtpy: singleton {127} stays u_range, [126..127] becomes s_gt 125,
    # 16B x86 caps at 3 terms (and distinguishes single vs multi template names), 32B caps at 4 terms.
    assert _decompose_cmp_terms({127}) == [("u_range", 127, 127)]
    assert _decompose_cmp_terms({126, 127}) == [("s_gt", 125, 0)]
    hs_4 = {1, 3, 5, 7}
    hs_5 = {1, 3, 5, 7, 9}
    assert solve_multi_cmp_or(hs_4, max_terms=3) is None
    assert not any("x86_multi_cmp_or" in c.name for c in synthesize_candidates("any_true", hs_4, arch="x86_64", cpu="x86-64-v2"))
    assert not any("x86_avx512_multi_mask" in c.name for c in synthesize_candidates("any_true", hs_4, arch="x86_64", cpu="znver5"))
    assert any("x86_single_cmp" in c.name for c in synthesize_candidates("any_true", patterns["wrap_lt_1"][0], arch="x86_64", cpu="x86-64-v2"))
    assert any("x86_multi_cmp_or" in c.name for c in synthesize_candidates("any_true", patterns["wrap_lt_32_plus_2"][0], arch="x86_64", cpu="x86-64-v2"))
    assert any("x86_avx512_single_mask" in c.name for c in synthesize_candidates("any_true", patterns["wrap_lt_1"][0], arch="x86_64", cpu="znver5"))
    assert any("x86_avx512_multi_mask" in c.name for c in synthesize_candidates("any_true", patterns["wrap_lt_32_plus_2"][0], arch="x86_64", cpu="znver5"))
    assert any("x86_avx2_ymm32" in c.name for c in synthesize_candidates("any_true", hs_4, arch="x86_64", cpu="x86-64-v3", width_bytes=32))
    assert not any("x86_avx2_ymm32" in c.name for c in synthesize_candidates("any_true", hs_5, arch="x86_64", cpu="x86-64-v3", width_bytes=32))
    assert any("avx512_ymm32" in c.name for c in synthesize_candidates("any_true", hs_4, arch="x86_64", cpu="znver5", width_bytes=32))
    assert not any("avx512_ymm32" in c.name for c in synthesize_candidates("any_true", hs_5, arch="x86_64", cpu="znver5", width_bytes=32))

    # 2. PICT-driven synthesis check across all rows (44 rows when build/pict exists, else 10 seed rows)
    pict_tsv = REPO / "build" / "pict" / "signed_wrap_synth.tsv"
    if not pict_tsv.is_file():
        pict_tsv = REPO / "verification" / "pict" / "signed_wrap_synth.seed.tsv"
    rows = [ln.split("\t") for ln in pict_tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header, data_rows = rows[0], rows[1:]
    for idx, row in enumerate(data_rows):
        case = dict(zip(header, row))
        hs, exp_tag = patterns[case["Pattern"]]
        arch_spec = case["Arch"]
        width = int(case["Width"])
        kind = case["Kind"]
        if arch_spec == "aarch64":
            arch, cpu = "aarch64", "apple-m5"
            marker = "vcltq_s8" if exp_tag == "s_lt" else "vcgtq_s8"
        elif arch_spec == "x86_sse2":
            arch, cpu = "x86_64", "x86-64-v2"
            marker = "_mm_cmpgt_epi8"
        elif arch_spec == "x86_avx2":
            arch, cpu = "x86_64", "x86-64-v3"
            marker = "_mm256_cmpgt_epi8"
        elif arch_spec == "x86_avx512":
            arch, cpu = "x86_64", "znver5"
            pfx = "_mm" if width == 16 else ("_mm256" if width == 32 else "_mm512")
            marker = f"{pfx}_cmplt_epi8_mask" if exp_tag == "s_lt" else f"{pfx}_cmpgt_epi8_mask"
        else:
            raise AssertionError(arch_spec)
        cands = synthesize_candidates(kind, hs, arch=arch, cpu=cpu, width_bytes=width)
        assert any(marker in c.c_code for c in cands), (
            f"PICT row {idx} {case} missing {marker!r} in {[c.name for c in cands]}"
        )


def test_v240_kernel_workflow_and_merge() -> None:
    """Regression tests for v2.4.0: extract-kernel, emit-suite --merge, and doctor CLI path."""
    import json as _json
    import subprocess as _sp
    import tempfile as _tf
    from pulse_opt.kernel_workflow import extract_standalone_kernel, strip_pal_annotations
    from pulse_opt.suite_gen import emit_pequiv_suite

    # 1. PAL annotation stripping (nested parens, statement invariants, preserves comments/strings)
    pal_src = (
        '/* comment with _requires(x) and _array */\n'
        'static inline bool f(_array const uint8_t *p, size_t n)\n'
        '  _requires((n > 0U && p != 0))\n'
        '  _ensures(true)\n'
        '{\n'
        '  size_t i = 0U;\n'
        '  while (i < n) {\n'
        '    _invariant(i <= n);\n'
        '    _decreases(n - i);\n'
        '    if (p[i] < 32U) return true;\n'
        '    i++;\n'
        '  }\n'
        '  return false;\n'
        '}\n'
    )
    stripped = strip_pal_annotations(pal_src)
    assert "/* comment with _requires(x) and _array */" in stripped
    assert "_array const" not in stripped
    assert "_requires(" not in stripped.splitlines()[1]
    assert "_invariant(" not in stripped and "_decreases(" not in stripped
    assert ";\n" in stripped

    # 1a. Review fixes: PAL stripping MUST NOT delete C identifiers like `int _out`, and preserves `if (x) _assert(y); else f();`
    plain_out = "static inline int keep_ident(int _out) { if (_out > 0) _assert(_out < 10); else return 0; return _out; }\n"
    stripped_out = strip_pal_annotations(plain_out)
    assert "int _out" in stripped_out and "return _out;" in stripped_out and "if (_out > 0) ; else return 0;" in stripped_out

    # #if 0 skip, duplicate rejection, and void --fixed-width rejection
    with _tf.TemporaryDirectory(prefix="popt-kwf-rev-") as td:
        r_dir = Path(td)
        if0_c = r_dir / "if0.c"
        if0_c.write_text(
            "#if 0\nstatic inline int pick_me(const uint8_t *p) { return 1; }\n#endif\n"
            "static inline int pick_me(const uint8_t *p) { return 2; }\n",
            encoding="utf-8",
        )
        res_if0 = extract_standalone_kernel(if0_c, "pick_me")
        assert "return 2;" in res_if0["code"] and "return 1;" not in res_if0["code"]

        dup_c = r_dir / "dup.c"
        dup_c.write_text(
            "static inline int dup_fn(const uint8_t *p) { return 1; }\n"
            "static inline int dup_fn(const uint8_t *p) { return 2; }\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(dup_c, "dup_fn")
            raise AssertionError("duplicate active definitions must be rejected")
        except ValueError as exc:
            assert "ambiguous" in str(exc)

        void_c = r_dir / "void_fn.c"
        void_c.write_text("static inline void vfn(const uint8_t *p, size_t n) { (void)p; (void)n; }\n", encoding="utf-8")
        try:
            extract_standalone_kernel(void_c, "vfn", fixed_width=16)
            raise AssertionError("--fixed-width on void fn must be rejected")
        except ValueError:
            pass

        # O-KWF-4: 3-parameter (ptr, len, start) PAL scan function with --fixed-width & --start-arg
        three_p = r_dir / "three_param.h"
        three_p.write_text(
            "static inline size_t rtbdata_escape_end(_array const uint8_t *text, size_t len, size_t start)\n"
            "  _requires(start <= len) {\n"
            "  size_t i = start;\n"
            "  while (i < len) { uint8_t c = text[i]; if (c < 32U || c == 34U || c == 92U) return i; i++; }\n"
            "  return i;\n"
            "}\n"
            "static inline bool bad_3p(const uint8_t *a, size_t n, const uint8_t *b) {\n"
            "  return n > 0 && a[0] == b[0];\n"
            "}\n"
            "static inline bool bad_3p_arr(const uint8_t *a, size_t n, size_t start[]) {\n"
            "  return n > 0 && a[0] == start[0];\n"
            "}\n"
            "static inline size_t bad_3p_first(int a, size_t n, size_t start) {\n"
            "  return (size_t)a + n + start;\n"
            "}\n",
            encoding="utf-8",
        )
        res_3p = extract_standalone_kernel(three_p, "rtbdata_escape_end", fixed_width=16)
        assert res_3p["wrapper_fn"] == "rtbdata_escape_end_blk16"
        assert "rtbdata_escape_end(p, 16U, 0U)" in res_3p["code"]
        res_3p_off = extract_standalone_kernel(three_p, "rtbdata_escape_end", fixed_width=16, start_arg=2)
        assert "rtbdata_escape_end(p, 16U, 2U)" in res_3p_off["code"]
        for bad_fn, bad_fw, bad_start in (
            ("bad_3p", 16, None),
            ("bad_3p_arr", 16, 0),
            ("bad_3p_first", 16, 0),
            ("rtbdata_escape_end", 16, 16),
            ("rtbdata_escape_end", None, 2),
        ):
            try:
                extract_standalone_kernel(three_p, bad_fn, fixed_width=bad_fw, start_arg=bad_start)
                raise AssertionError(f"must reject invalid 3-param/start_arg: {bad_fn}, {bad_fw}, {bad_start}")
            except ValueError:
                pass

    # 1b. Unit checks for _build_scalar_fallback_body & _build_pal_caller_snippet across all 5 kinds
    from pulse_opt.kernel_workflow import _build_pal_caller_snippet, _build_scalar_fallback_body
    hs_ctl = set(range(32)) | {127}
    for knd, expected_sub in (
        ("any_true", "return 1U;"),
        ("all_false", "return 0U;"),
        ("first_pos", "return 16U;"),
        ("count_match", "cnt++"),
        ("match_mask", "1U << i"),
    ):
        sb = _build_scalar_fallback_body(knd, hs_ctl, 16)
        assert expected_sub in sb, f"scalar fallback missing {expected_sub} for {knd}: {sb}"
        cs = _build_pal_caller_snippet("demo_fn16", knd, 16)
        assert "demo_fn16(s + pos)" in cs, f"PAL caller snippet missing call for {knd}: {cs}"

    # 2. PICT-driven tests for extract-kernel and emit-suite --merge (18 rows when build/pict exists, else 8 seed rows)
    pict_tsv = REPO / "build" / "pict" / "kernel_workflow.tsv"
    if not pict_tsv.is_file():
        pict_tsv = REPO / "verification" / "pict" / "kernel_workflow.seed.tsv"
    rows = [ln.split("\t") for ln in pict_tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header, data_rows = rows[0], rows[1:]
    for idx, row in enumerate(data_rows):
        case = dict(zip(header, row))
        op = case["Operation"]
        with _tf.TemporaryDirectory(prefix=f"popt-kwf-{idx}-") as td:
            root = Path(td)
            if op.startswith("extract_"):
                src = root / "src.c"
                pal_q = "_array " if case["HasPalAnnotations"] == "yes" else ""
                pal_c = " _requires(len <= 4096U) _ensures(true)" if case["HasPalAnnotations"] == "yes" else ""
                helper_code = (
                    "static inline bool is_ctl(uint8_t b) { return b < 32U || b == 127U; }\n"
                    if op == "extract_with_helper"
                    else ""
                )
                cond = "is_ctl(s[j])" if op == "extract_with_helper" else "(s[j] < 32U || s[j] == 127U)"
                src.write_text(
                    "extern void external_tu_only(void);\n"
                    f"{helper_code}"
                    f"static inline bool scan_fn({pal_q}const uint8_t *s, size_t len){pal_c} {{\n"
                    "  for (size_t j = 0U; j < len; j++) { if (" + cond + ") return true; }\n"
                    "  return false;\n"
                    "}\n",
                    encoding="utf-8",
                )
                out_h = root / "out.h"
                if case["TargetExists"] == "yes":
                    out_h.write_text("/* existing */\n", encoding="utf-8")
                fw = 16 if case["IncludeFixedWrapper"] == "yes" else None
                force = case["ForceFlag"] == "yes"
                if case["ExpectedOutcome"] == "error_exists":
                    try:
                        extract_standalone_kernel(src, "scan_fn", out_path=out_h, fixed_width=fw, force=force)
                        raise AssertionError(f"PICT row {idx} must raise FileExistsError")
                    except FileExistsError:
                        pass
                else:
                    res = extract_standalone_kernel(src, "scan_fn", out_path=out_h, fixed_width=fw, force=force)
                    assert out_h.is_file() and "external_tu_only" not in res["code"]
                    assert "_requires(" not in res["code"] and "_array" not in res["code"]
                    if op == "extract_with_helper":
                        assert "is_ctl" in res["helpers_included"] and "is_ctl(" in res["code"]
                    if fw == 16:
                        assert res["wrapper_fn"] == "scan_fn_blk16" and "scan_fn_blk16(const uint8_t *p)" in res["code"]
            else:
                # merge_new, merge_update, merge_invalid_json
                hdr = root / "native" / "simd.h"
                hdr.parent.mkdir(parents=True)
                hdr.write_text(
                    "#ifndef DEMO_SCALAR_SCANS\n#endif\n"
                    "static inline uint32_t new_k16(const uint8_t *p) { return p[0]; }\n",
                    encoding="utf-8",
                )
                ver_dir = root / "verification"
                ver_dir.mkdir()
                pequiv_json = ver_dir / "pequiv.json"
                if op == "merge_invalid_json":
                    pequiv_json.write_text("{not valid json", encoding="utf-8")
                    try:
                        emit_pequiv_suite(hdr, fn_names=["new_k16"], merge_path=pequiv_json)
                        raise AssertionError(f"PICT row {idx} must reject invalid JSON")
                    except ValueError:
                        pass
                else:
                    existing = {
                        "schema_version": 1,
                        "suite": "custom-suite",
                        "base_dir": "..",
                        "extra_meta": "preserve_me",
                        "builds": {
                            "old_k16_neon": {"kind": "header", "header": "native/simd.h", "fn": "old_k16", "target": "arm64-apple-macos14"},
                        },
                        "checks": [
                            {"name": "old_k16 neon=scalar", "mode": "checked", "a": {"build": "old_k16_neon"}, "b": {"build": "old_k16_scalar"}, "bytes": 16, "expect": "Equal (checked)"},
                        ],
                    }
                    if op == "merge_update":
                        existing["builds"]["new_k16_neon"] = {"kind": "header", "header": "stale.h", "fn": "new_k16", "target": "old"}
                        existing["checks"].append({"name": "new_k16 neon=scalar", "mode": "checked", "bytes": 8})
                    pequiv_json.write_text(_json.dumps(existing, indent=2), encoding="utf-8")
                    merged = emit_pequiv_suite(hdr, fn_names=["new_k16"], merge_path=pequiv_json)
                    assert merged["suite"] == "custom-suite" and merged["extra_meta"] == "preserve_me"
                    assert "old_k16_neon" in merged["builds"] and "new_k16_neon" in merged["builds"]
                    assert merged["builds"]["new_k16_neon"]["header"] == "native/simd.h"
                    names = [c["name"] for c in merged["checks"]]
                    assert names[0] == "old_k16 neon=scalar"
                    assert names.count("new_k16 neon=scalar") == 1
                    assert merged["checks"][names.index("new_k16 neon=scalar")]["bytes"] == 16
                    if op == "merge_update":
                        # Merging into a different subdir recomputes base_dir and --no-cross-arch removes stale neon=sse2
                        alt_out = root / "other" / "sub" / "pequiv.json"
                        m2 = emit_pequiv_suite(
                            hdr,
                            fn_names=["new_k16"],
                            include_cross_arch=False,
                            merge_path=pequiv_json,
                            out_path=alt_out,
                        )
                        assert (alt_out.parent / m2["base_dir"]).resolve() == root.resolve()
                        assert not any(c["name"] == "new_k16 neon=sse2" for c in m2["checks"])

    # 3. Symlink rejection on extract-kernel & emit-suite --merge
    with _tf.TemporaryDirectory(prefix="popt-kwf-sym-") as td:
        root = Path(td)
        real_f = root / "real.json"
        real_f.write_text('{"schema_version":1,"builds":{},"checks":[]}', encoding="utf-8")
        sym_f = root / "link.json"
        sym_f.symlink_to(real_f)
        hdr = root / "k.h"
        hdr.write_text("#ifndef DEMO_SCALAR_SCANS\n#endif\nstatic inline uint32_t k16(const uint8_t *p) { return p[0]; }\n", encoding="utf-8")
        try:
            emit_pequiv_suite(hdr, fn_names=["k16"], merge_path=sym_f)
            raise AssertionError("emit-suite --merge must reject symlink")
        except ValueError:
            pass

    # 4. pulse-opt doctor exposes CLI binary path & version
    r_doc = _sp.run([sys.executable, str(REPO / "bin" / "pulse-opt"), "doctor", "--json"], capture_output=True, text=True, check=False)
    d_doc = _json.loads(r_doc.stdout)
    assert "cli" in d_doc and d_doc["cli"]["resolved"].endswith("pulse-opt") and d_doc["cli"]["package_dir"]


if __name__ == "__main__":
    raise SystemExit(main())
