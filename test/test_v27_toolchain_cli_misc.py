#!/usr/bin/env python3
"""Regression tests for v2.7 W4: CaDiCaL LRAT compat, doctor self-check, CLI errors, ir_pipeline, outbuf_opt, asm_verify, bench-caller."""

from __future__ import annotations

import argparse
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pulse_opt import cli, ir_pipeline, outbuf_opt  # noqa: E402
from pulse_opt.cegis_plug import _ProcResult  # noqa: E402
from pulse_opt.asm_verify import (  # noqa: E402
    UnsupportedAsmInsn,
    _extract_strict_aarch64_disasm,
    lift_aarch64_to_smt2,
    verify_asm_against_spec,
    verify_asm_from_source,
)
from pulse_opt.ir_pipeline import _extract_machine_fingerprint  # noqa: E402
from pulse_opt.toolchain import cadical_needs_ascii_lrat, load_toolchain, prove_subprocess_env  # noqa: E402


def _make_fake_cadical(directory: Path, version: str, body_extra: str = "") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "cadical"
    path.write_text(
        f"""#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "{version}"
  exit 0
fi
if [ "$1" = "--help" ]; then
  echo "cadical help"
  exit 0
fi
{body_extra}
echo "ARGS:$*"
exit 0
""",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def test_cadical_ascii_lrat_wrapper() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-t-cad-") as td:
        tmp = Path(td)
        old_bin = _make_fake_cadical(tmp / "old", "1.7.3")
        new_bin = _make_fake_cadical(tmp / "new", "3.1.0")

        assert cadical_needs_ascii_lrat(old_bin) is True
        assert cadical_needs_ascii_lrat(new_bin) is False
        assert cadical_needs_ascii_lrat(None) is False
        assert cadical_needs_ascii_lrat(tmp / "missing") is False

        env_old = prove_subprocess_env({"PATH": f"{old_bin.parent}{os.pathsep}/usr/bin:/bin"})
        first_dir = Path(env_old["PATH"].split(os.pathsep)[0])
        assert first_dir != old_bin.parent
        assert (stat.S_IMODE(first_dir.stat().st_mode)) == 0o700
        wrap = first_dir / "cadical"
        assert wrap.is_file()

        # Calling with --lrat or --lrat=... injects --no-binary; calling with --version does not.
        r_lrat = subprocess.run([str(wrap), "-q", "--lrat", "in.cnf", "out.lrat"], capture_output=True, text=True, check=True)
        assert r_lrat.stdout.strip() == "ARGS:--no-binary -q --lrat in.cnf out.lrat", r_lrat.stdout
        r_lrat_eq = subprocess.run([str(wrap), "-q", "--lrat=out.lrat", "in.cnf"], capture_output=True, text=True, check=True)
        assert r_lrat_eq.stdout.strip() == "ARGS:--no-binary -q --lrat=out.lrat in.cnf", r_lrat_eq.stdout
        r_ver = subprocess.run([str(wrap), "--version"], capture_output=True, text=True, check=True)
        assert r_ver.stdout.strip() == "1.7.3", r_ver.stdout

        # Calling prove_subprocess_env again with the wrapped env does not double-wrap.
        env_old_2 = prove_subprocess_env(env_old)
        assert env_old_2["PATH"] == env_old["PATH"]

        # CaDiCaL 3.1.0 passes through unchanged.
        base_new = {"PATH": f"{new_bin.parent}{os.pathsep}/usr/bin:/bin"}
        env_new = prove_subprocess_env(base_new)
        assert env_new["PATH"] == base_new["PATH"]
    print("OK   toolchain/cadical_ascii_lrat_wrapper")


def test_doctor_detects_broken_cadical_and_reports_versions() -> None:
    bin_p = ROOT / "bin" / "pulse-opt"
    with tempfile.TemporaryDirectory(prefix="popt-t-doc-") as td:
        fake_dir = Path(td) / "fakebin"
        _make_fake_cadical(
            fake_dir,
            "1.7.3",
            body_extra='eval "proof=\\${$#}"\n: > "$proof"\nexit 20\n',
        )
        env = dict(os.environ)
        env["PATH"] = f"{fake_dir}{os.pathsep}{env.get('PATH', '')}"
        r = subprocess.run(
            [sys.executable, str(bin_p), "doctor", "--json"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        data = json.loads(r.stdout)
        assert data["ready_for_prove"] is False, data
        assert data["prove_self_check"]["ok"] is False, data
        assert data["cadical"]["version"] == "1.7.3", data
        assert data["cadical"]["ascii_lrat_wrapper"] is True, data

        r_txt = subprocess.run(
            [sys.executable, str(bin_p), "doctor"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert "1.7.3" in r_txt.stdout, r_txt.stdout
        assert "prove_check : FAIL" in r_txt.stdout, r_txt.stdout
        assert "z3" in r_txt.stdout.lower(), r_txt.stdout

    # Real environment check (when cadical & pair-checker are available).
    r_real = subprocess.run(
        [sys.executable, str(bin_p), "doctor", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    real_data = json.loads(r_real.stdout)
    assert "cadical" in real_data and "z3" in real_data and "rustc" in real_data
    if real_data["ready_for_replay"] and real_data["cadical"]["version"]:
        assert real_data["ready_for_prove"] is True, real_data
        assert real_data["prove_self_check"]["ok"] is True, real_data
    print("OK   cli/doctor_self_check")


def test_inspect_and_replay_rs_clean_errors() -> None:
    bin_p = ROOT / "bin" / "pulse-opt"
    with tempfile.TemporaryDirectory(prefix="popt-t-cli-") as td:
        tmp = Path(td)
        bad_c = tmp / "bad.c"
        for extra in ([], ["--bytes", "17"]):
            result = subprocess.run([sys.executable, str(bin_p), "suggest", str(bad_c), "--fn", "f", *extra],
                                    text=True, capture_output=True)
            assert result.returncode == 4 and "Traceback" not in result.stderr, result
        with patch.object(cli, "load_toolchain", side_effect=cli.ToolchainError("missing compiler")):
            assert cli.main(["suggest", str(bin_p), "--fn", "f"]) == 4

        def fake_suggest(sub):
            if sub.fn == "win":
                sub._capture_result.append({"verified_candidates": ["candidate"]})
                return 0
            return 4 if sub.fn == "error" else 2

        batch = cli.cmd_suggest
        with patch.object(cli, "discover_ptr16_functions", return_value=["scan", "Scan"]), patch.object(cli, "cmd_suggest") as sub:
            assert batch(argparse.Namespace(source=str(bin_p), all_fns=True, out="out")) == 4
            sub.assert_not_called()
        link = bad_c.parent / "cert-link"
        link.symlink_to(bad_c)
        protected = cli._suggest_inputs(argparse.Namespace(pgs_cert=str(link)))
        assert {Path(f"{link}.sig"), Path(f"{bad_c.resolve()}.sig")} <= set(protected)
        out = bad_c.parent / "headers"
        out.mkdir()
        (out / "inner.h").touch()
        (bad_c.parent / "outer.h").write_text('#include "headers/inner.h"\n')
        bad_c.write_text('#include "outer.h"\n')
        with patch.object(cli, "compile_c_to_ll_for_r1") as compile_c:
            assert cli.cmd_refine(argparse.Namespace(cpu=None, out=str(out), force=True,
                                                     a=[str(bad_c), "f"], b=[str(bad_c), "g"])) == 4
            compile_c.assert_not_called()
        for names, fail, expected in [(["miss", "win"], True, 10), (["win", "miss"], False, 2),
                                      (["miss", "win", "error"], True, 4)]:
            with patch.object(cli, "discover_ptr16_functions", return_value=names), patch.object(cli, "cmd_suggest", fake_suggest):
                assert batch(argparse.Namespace(source=str(bin_p), all_fns=True, fn_regex=None,
                                                out=None, json=False, fail_on_improvement=fail)) == expected
        bad_c.write_text("int broken(const unsigned char *p) { return UNDEFINED_SYMBOL; }\n", encoding="utf-8")
        r_insp = subprocess.run(
            [sys.executable, str(bin_p), "inspect", str(bad_c), "--fn", "broken"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_insp.returncode == 4, (r_insp.returncode, r_insp.stderr)
        assert "Traceback" not in r_insp.stderr, r_insp.stderr
        assert "error:" in r_insp.stderr, r_insp.stderr

        # Minimal fake bundle to exercise replay --source foo.rs guard (check happens right after replay).
        rs_src = tmp / "foo.rs"
        rs_src.write_text("pub fn f(b: &[u8]) -> bool { b.iter().any(|&x| x == 0) }\n", encoding="utf-8")
        args = argparse.Namespace(
            bundle=str(tmp / "bundle"),
            source=str(rs_src),
            fn="f",
            cpu=None,
            include=[],
            bind_side="rhs",
            use_site="none",
            prove_drift=False,
            json=False,
            allow_unpinned_checker=False,
        )
        bundle = tmp / "bundle"
        bundle.mkdir()
        (bundle / "manifest.json").write_text(
            json.dumps({"fn_a": "f", "fn_b": "f", "bytes": 16, "footprint": "lhs-implied"}),
            encoding="utf-8",
        )
        (bundle / "a.ll").write_text("; a\n", encoding="utf-8")
        (bundle / "b.ll").write_text("; b\n", encoding="utf-8")
        fake_replay = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="verdict: Equal (replayed)\n", stderr=""
        )
        err_buf = io.StringIO()
        with (
            patch.object(cli, "resolve_pulse_equiv_root", return_value=tmp),
            patch.object(cli.subprocess, "run", return_value=fake_replay),
            redirect_stderr(err_buf),
        ):
            (tmp / "tools").mkdir(exist_ok=True)
            (tmp / "tools" / "pequiv-bundle.py").write_text("# stub\n", encoding="utf-8")
            rc = cli.cmd_replay(args)
        assert rc == 4, (rc, err_buf.getvalue())
        assert "Traceback" not in err_buf.getvalue()
        assert ".rs" in err_buf.getvalue() or "Rust" in err_buf.getvalue()

        args.source = str(bad_c)
        args.prove_drift = True
        current = tmp / "current.ll"
        current.write_text("define i32 @f() { ret i32 1 }\n")
        for side, expected in (("lhs", ("current.ll", "a.ll")), ("rhs", ("b.ll", "current.ll"))):
            args.bind_side = side
            with (
                patch.object(cli, "resolve_pulse_equiv_root", return_value=tmp),
                patch.object(cli, "load_toolchain", return_value=argparse.Namespace(pulse_equiv_root=tmp)),
                patch.object(cli, "compile_kernel", return_value=argparse.Namespace(ll_path=current)),
                patch.object(cli.subprocess, "run", return_value=fake_replay) as run,
                redirect_stderr(err_buf),
            ):
                cli.cmd_replay(args)
            proof = next(call.args[0] for call in run.call_args_list if "prove-pair" in call.args[0])
            assert tuple(Path(proof[proof.index(flag) + 1]).name for flag in ("--a", "--b")) == expected
            assert proof[proof.index("--footprint") + 1] == "lhs-implied"
    print("OK   cli/inspect_and_replay_rs_errors")


def test_suggest_rust_scope_and_lrat_hint() -> None:
    hint = cli._lrat_solver_hint(["cand0: clauses: 10; solver exit 20 | proof: 0 steps | verdict: Unknown (the proof was rejected)"])
    assert hint is not None and "pulse-opt doctor" in hint

    fake_res = {
        "arch": "aarch64",
        "width_bytes": 16,
        "semantics_kind": "any_true",
        "hit_set_size": 1,
        "verified_candidates": [
            {"name": "neon_any", "template": "neon_umaxv", "proof_verdict": "Equal (checked+replayed)"}
        ],
        "verifier_errors": [],
    }
    args = argparse.Namespace(
        source="demo.rs",
        fn="has_nul",
        cpu=None,
        bytes=16,
        reduction="auto",
        out=None,
        force=False,
        max_verify=4,
        json=False,
    )
    out_buf = io.StringIO()
    with (
        patch.object(cli, "load_toolchain", return_value=load_toolchain()),
        patch.object(cli, "suggest_rust_kernel", return_value=fake_res),
        redirect_stdout(out_buf),
    ):
        rc = cli.cmd_suggest_rust(args)
    assert rc == 0
    txt = out_buf.getvalue()
    assert "Proved scope: Fixed-width 16-byte kernel equivalence only" in txt, txt
    assert "Caller checks:" in txt, txt
    assert "slice length >= 16 bytes" in txt, txt
    print("OK   cli/suggest_rust_scope_and_lrat_hint")


def test_ir_pipeline_add_mnemonic_not_eaten() -> None:
    disasm_aarch64 = "\n".join(
        [
            "0000000000000000 <pulse_opt_target>:",
            "       0: 0b010000     add\tw0, w0, w1",
            "       4: 0b020000 add w0, w0, w2",
            "       8: 4ea11c20     \tadd\tv0.16b, v1.16b, v1.16b",
            "       c: d65f03c0     ret",
        ]
    )
    disasm_x86 = "\n".join(
        [
            "0000000000000000 <pulse_opt_target>:",
            "       0: 48 89 f8\tmovq\t%rdi, %rax",
            "       3: 01 f0\taddl\t%esi, %eax",
            "       5: c3\tretq",
        ]
    )
    with tempfile.TemporaryDirectory(prefix="popt-t-irp-") as td:
        obj = Path(td) / "dummy.o"
        obj.write_bytes(b"")

        def _run_side(dis_text: str):
            def _fake_run(cmd, *a, **kw):
                if "-s" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=dis_text, stderr="")
            return _fake_run

        with (
            patch.object(ir_pipeline.os, "uname", return_value=type("U", (), {"sysname": "Linux"})()),
            patch.object(ir_pipeline.subprocess, "run", side_effect=_run_side(disasm_aarch64)),
        ):
            norm, feats, _ = _extract_machine_fingerprint(Path("llvm-objdump"), obj, "pulse_opt_target")
        assert feats.insn_count == 4, feats
        assert feats.code_bytes == 16, f"expected 16 bytes for 4 AArch64 insns, got {feats.code_bytes}"
        assert norm[0].startswith("add "), norm
        assert norm[1].startswith("add "), norm
        assert norm[2].startswith("add "), norm

        with (
            patch.object(ir_pipeline.os, "uname", return_value=type("U", (), {"sysname": "Linux"})()),
            patch.object(ir_pipeline.subprocess, "run", side_effect=_run_side(disasm_x86)),
        ):
            norm_x, feats_x, _ = _extract_machine_fingerprint(Path("llvm-objdump"), obj, "pulse_opt_target")
        assert feats_x.insn_count == 3, feats_x
        assert feats_x.code_bytes == 6, feats_x
        assert norm_x[0].startswith("movq "), norm_x
    print("OK   ir_pipeline/add_mnemonic_code_bytes")


def test_outbuf_opt_records_verifier_errors() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-t-ob-") as td:
        tmp = Path(td)
        src = tmp / "xform.h"
        src.write_text(
            "#include <stdint.h>\n"
            "static inline void my_lower(const uint8_t *restrict in, uint8_t *restrict out) {\n"
            "  for (int i = 0; i < 16; i++) out[i] = (in[i] >= 'A' && in[i] <= 'Z') ? (uint8_t)(in[i] + 32) : in[i];\n"
            "}\n",
            encoding="utf-8",
        )
        tc = load_toolchain()
        fake_reject = _ProcResult(
            returncode=3,
            stdout="verdict: Refused (unsupported intrinsic: llvm.experimental.noalias.scope.decl)\n",
            stderr="",
            timed_out=False,
        )
        real_run_bounded = outbuf_opt._run_bounded

        def _selective_run_bounded(cmd, *a, **kw):
            if any("pequiv-bundle.py" in str(x) for x in cmd):
                return fake_reject
            return real_run_bounded(cmd, *a, **kw)

        with patch.object(outbuf_opt, "_run_bounded", side_effect=_selective_run_bounded):
            res = outbuf_opt.suggest_transform(src, "my_lower", 16, tc)
        assert res["verified_candidates"] == []
        assert res["verifier_errors"], res
        assert "llvm.experimental.noalias.scope.decl" in res["verifier_errors"][0], res["verifier_errors"]

        # Verify cmd_suggest_transform prints the error reason to stderr.
        args = argparse.Namespace(
            source=str(src), fn="my_lower", bytes=16, cpu=None, include=[], out=None, force=False, json=False
        )
        err_buf = io.StringIO()
        out_buf = io.StringIO()
        with (
            patch.object(cli, "load_toolchain", return_value=tc),
            patch.object(cli, "suggest_transform", return_value=res),
            redirect_stdout(out_buf),
            redirect_stderr(err_buf),
        ):
            rc = cli.cmd_suggest_transform(args)
        assert rc == 2
        assert "llvm.experimental.noalias.scope.decl" in err_buf.getvalue(), err_buf.getvalue()
    print("OK   outbuf_opt/verifier_errors")


def test_asm_verify_reloc_scope_and_cnt() -> None:
    tc = load_toolchain()
    # 1. Target pure leaf kernel coexisting with an unrelated function calling an external symbol.
    if tc.arch == "aarch64":
        with tempfile.TemporaryDirectory(prefix="popt-t-asm-") as td:
            tmp = Path(td)
            src = tmp / "tu.c"
            src.write_text(
                "#include <stdint.h>\n"
                "#include <stdio.h>\n"
                "#include <string.h>\n"
                "void unrelated_caller(const char *p) { puts(p); }\n"
                "uint32_t target_nul16(const uint8_t *p) {\n"
                "  uint64_t a, b;\n"
                "  memcpy(&a, p, 8);\n"
                "  memcpy(&b, p + 8, 8);\n"
                "  return (((a | b) & 0x8080808080808080ULL) != 0ULL) ? 1U : 0U;\n"
                "}\n",
                encoding="utf-8",
            )
            r = verify_asm_from_source(
                source_path=src,
                fn_name="target_nul16",
                tc=tc,
                width_bytes=16,
                use_site="none",
            )
            assert r.status == "VERIFIED_ASM", r

            # Also verify directly at object level with an unresolved external call in another function.
            tu2 = tmp / "tu2.c"
            tu2.write_text(
                "#include <stdint.h>\n"
                "extern void external_helper(const uint8_t *p);\n"
                "void unrelated_caller(const uint8_t *p) { external_helper(p); }\n"
                "uint32_t pure_leaf(const uint8_t *p) { return p[0] == 0U; }\n",
                encoding="utf-8",
            )
            obj2 = tmp / "tu2.o"
            subprocess.run(tc.clang_base_flags() + ["-c", str(tu2), "-o", str(obj2)], check=True)
            dis2, _, _ = _extract_strict_aarch64_disasm(tc.objdump, obj2, "pure_leaf")
            assert dis2 and "ret" in dis2[-1]
            # Conversely, verifying unrelated_caller itself must still fail-closed on its call relocation.
            try:
                _extract_strict_aarch64_disasm(tc.objdump, obj2, "unrelated_caller")
            except UnsupportedAsmInsn as exc:
                assert "relocation" in str(exc).lower(), exc
            else:
                raise AssertionError("expected unrelated_caller to be rejected for unresolved call relocation")

    # 2. NEON cnt.16b semantic model check (both positive proof and negative refutation).
    # Note: count bytes with odd parity or just count total set bits in a 16B vector using cnt + addv.
    # For a single-byte popcount hit_set test, check width_bytes=16 with cnt.16b + umaxv.16b:
    # A byte has popcount > 0 iff byte != 0!
    disasm_cnt_any_nonzero = [
        "ldr q0, [x0]",
        "cnt.16b v0, v0",
        "umaxv.16b b0, v0",
        "fmov w0, s0",
        "cmp w0, #0",
        "cset w0, ne",
        "ret",
    ]
    defs, ret_w0 = lift_aarch64_to_smt2(disasm_cnt_any_nonzero, width_bytes=16)
    assert defs and ret_w0
    r_ok = verify_asm_against_spec(
        disasm=disasm_cnt_any_nonzero,
        raw_code_sha256="test-cnt-ok",
        symbol="cnt_any_nonzero",
        hit_set=set(range(1, 256)),
        width_bytes=16,
        kind="any_true",
        arch="aarch64",
    )
    assert r_ok.status == "VERIFIED_ASM", r_ok
    r_bad = verify_asm_against_spec(
        disasm=disasm_cnt_any_nonzero,
        raw_code_sha256="test-cnt-bad",
        symbol="cnt_any_nonzero",
        hit_set=set(range(2, 256)),
        width_bytes=16,
        kind="any_true",
        arch="aarch64",
    )
    assert r_bad.status == "REFUTED_ASM", r_bad

    # Verify cnt.16b exact popcount: max popcount across 16 bytes equals 8 iff some byte is 0xFF.
    disasm_cnt_eq8 = [
        "ldr q0, [x0]",
        "cnt.16b v0, v0",
        "umaxv.16b b0, v0",
        "fmov w0, s0",
        "cmp w0, #8",
        "cset w0, eq",
        "ret",
    ]
    r_ff = verify_asm_against_spec(
        disasm=disasm_cnt_eq8,
        raw_code_sha256="test-cnt-eq8",
        symbol="cnt_eq8",
        hit_set={0xFF},
        width_bytes=16,
        kind="any_true",
        arch="aarch64",
    )
    assert r_ff.status == "VERIFIED_ASM", r_ff
    print("OK   asm_verify/reloc_scope_and_cnt")


def test_bench_caller_verdict_status_consistency() -> None:
    # Simulate CI strictly between (0, +min_sp) and (-min_sp, 0) using perf_counter_ns mock.
    def _run_case(old_ns: int, new_ns: int, min_sp: float) -> dict:
        ticks = [0]
        call_idx = [0]
        last_cmd = ["old"]

        def _fake_run(cmd, **kw):
            # Track whether running old or new command
            last_cmd[0] = cmd[0]
            return subprocess.CompletedProcess(cmd, 0)

        def _fake_ns() -> int:
            if call_idx[0] % 2 == 0:
                call_idx[0] += 1
                return ticks[0]
            call_idx[0] += 1
            dt = old_ns if last_cmd[0] == "old" else new_ns
            ticks[0] += dt
            return ticks[0]

        args = argparse.Namespace(
            cmd_old="old",
            cmd_new="new",
            runs=6,
            min_speedup_pct=min_sp,
            require_win=False,
            json=True,
        )
        out_buf = io.StringIO()
        with (
            patch.object(cli.subprocess, "run", side_effect=_fake_run),
            patch("time.perf_counter_ns", side_effect=_fake_ns),
            redirect_stdout(out_buf),
        ):
            rc = cli.cmd_bench_caller(args)
        data = json.loads(out_buf.getvalue())
        data["_rc"] = rc
        return data

    # +1.0% speedup with min_speedup_pct=2.0 -> must be TIE & NO_WIN (not WIN).
    d_pos = _run_case(101_000_000, 100_000_000, 2.0)
    assert d_pos["verdict"] == "TIE" and d_pos["status"] == "NO_WIN", d_pos
    # -1.0% significant regression with min_speedup_pct=2.0 -> must still be LOSS / REGRESSION / rc=2.
    d_neg = _run_case(100_000_000, 101_000_000, 2.0)
    assert d_neg["verdict"] == "LOSS" and d_neg["status"] == "REGRESSION" and d_neg["_rc"] == 2, d_neg
    # +5.0% speedup with min_speedup_pct=2.0 -> WIN & WIN.
    d_win = _run_case(105_000_000, 100_000_000, 2.0)
    assert d_win["verdict"] == "WIN" and d_win["status"] == "WIN", d_win
    # -5.0% regression with min_speedup_pct=2.0 -> LOSS & REGRESSION.
    d_loss = _run_case(100_000_000, 105_000_000, 2.0)
    assert d_loss["verdict"] == "LOSS" and d_loss["status"] == "REGRESSION" and d_loss["_rc"] == 2, d_loss
    print("OK   cli/bench_caller_verdict_status_consistency")


def test_pyproject_license_compat() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import importlib

        tomllib = importlib.import_module("tomllib")
    except ModuleNotFoundError:
        assert 'license = { text = "Apache-2.0" }' in text, text
        assert "license-files" not in text, text
        assert 'requires = ["setuptools>=68.0"]' in text, text
    else:
        data = tomllib.loads(text)
        assert data["project"]["license"] == {"text": "Apache-2.0"}, data["project"].get("license")
        assert "license-files" not in data["project"], data["project"].get("license-files")
        assert "68.0" in data["build-system"]["requires"][0], data["build-system"]["requires"]
    print("OK   pyproject/license_compat")


def test_span_cpu_flags() -> None:
    from pulse_opt import span_opt

    with tempfile.TemporaryDirectory() as td:
        hdr = Path(td) / "kernel.h"
        hdr.write_text("static inline int kernel(const unsigned char *p, unsigned long n) { return 0; }\n", encoding="utf-8")
        out_ll = Path(td) / "kernel.ll"
        for cpu, flag in (("apple-m5", "-mcpu=apple-m5"), ("x86-64-v3", "-march=x86-64-v3")):
            tc = load_toolchain(cpu_override=cpu)
            with patch.object(span_opt, "check_direct_target"), patch.object(span_opt, "normalize_ir_source"), patch.object(span_opt.subprocess, "run") as run:
                run.return_value = subprocess.CompletedProcess([], 0)
                span_opt._emit_span_ll(hdr, "kernel", out_ll, tc)
                probe, emit = run.call_args_list
                assert flag in probe.args[0] and flag in emit.args[0]
                run.reset_mock()
                run.return_value = subprocess.CompletedProcess([], 1, stderr="unsupported cpu")
                try:
                    span_opt._emit_span_ll(hdr, "kernel", out_ll, tc)
                except ValueError as exc:
                    assert flag in str(exc), exc
                else:
                    raise AssertionError("unsupported CPU accepted")
                assert run.call_count == 1


def test_output_boundaries() -> None:
    from unittest import TestCase
    from pulse_opt import span_opt
    from pulse_opt.reprove import validate_safe_out_dir

    check = TestCase()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "kernel.h"
        src.touch()
        bundle = root / "bundle"
        bundle.mkdir()
        for out, inp in ((src, src), (bundle / "child", bundle), (Path("."), src), (Path(".."), src), (Path("/"), src)):
            with check.assertRaises(ValueError):
                validate_safe_out_dir(out, [inp])
        assert validate_safe_out_dir(root / "safe", [src]) == root.resolve() / "safe"
        tc = load_toolchain()
        for suggest in (span_opt.suggest_span_loop, span_opt.suggest_span_index, span_opt.suggest_span_transform, span_opt.suggest_span_count):
            with check.assertRaisesRegex(ValueError, "overlap"):
                suggest(src, "kernel", tc=tc, width_bytes=16, out_dir=root, force=True)


def test_changed_proof_inputs() -> None:
    from types import SimpleNamespace
    from unittest import TestCase
    from pulse_opt import multiversion as mv

    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        headers = root / "gen'1'"
        headers.mkdir()
        header = headers / "config.h"
        header.touch()
        src = root / "kernel.c"
        src.write_text('#include <config.h>\n')
        out = root / "out"
        out.mkdir()
        keep = out / "keep"
        keep.touch()
        with patch.dict(os.environ, C_INCLUDE_PATH=str(headers)):
            with TestCase().assertRaisesRegex(ValueError, "overlap"):
                mv.synthesize_multiversion(src, "f", ["x86-64"], out_dir=headers, force=True)

            def mutate_source(*args, **kwargs):
                src.write_text("/* changed */\n" + src.read_text())
                return []

            with patch.object(cli, "compile_kernel") as compile_kernel, patch.object(
                cli, "extract_byte_truth_table", return_value=("any_true", {1})
            ), patch.object(cli, "synthesize_candidates", side_effect=mutate_source), redirect_stderr(io.StringIO()) as err:
                compile_kernel.return_value.to_dict.return_value = {"features": {}}
                assert cli.main(["suggest", str(src), "--fn", "f", "--out", str(out), "--force"]) == 4
                assert "changed during proof" in err.getvalue(), err.getvalue()
                assert keep.exists()

            def mutate_header(cmd, **kwargs):
                if "-d" in cmd:
                    header.write_text("/* changed */")
                return SimpleNamespace(timed_out=False, returncode=0, stdout=(
                    "verdict: Equal (checked)\nverdict: Equal (replayed)\n"
                    "0 <popt_mv_resolver>:\n0:\tc3\tret\n1 <f__popt_x86_64>:\n1:\tc3\tret\n"
                ))

            candidate = SimpleNamespace(name="test", c_code="/* test */")
            artifact = SimpleNamespace(ll_path=src, features=SimpleNamespace(avx512_insns=0, insn_count=1, code_bytes=1))
            with patch.object(mv, "compile_kernel", return_value=artifact), patch.object(
                mv, "extract_byte_truth_table", return_value=("any_true", {1})
            ), patch.object(mv, "synthesize_candidates", return_value=[candidate]), patch.object(
                mv, "compare_artifacts", return_value={"backend_undo": False}
            ), patch.object(mv, "_run_bounded", side_effect=mutate_header), TestCase().assertRaisesRegex(ValueError, "changed during proof"):
                mv.synthesize_multiversion(src, "f", ["x86-64"], out_dir=out, force=True)
            assert keep.exists()


def test_suggest_force_preserves_inputs() -> None:
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "work"
        work.mkdir()
        src = work / "kernel.h"
        sibling = work / "keep"
        src.write_text("/* input */")
        sibling.write_text("keep")
        for command in ("suggest", "suggest-span"):
            with redirect_stderr(io.StringIO()) as errors:
                rc = cli.main([command, str(src), "--fn", "kernel", "--out", str(work), "--force"])
            assert rc == 4 and "overlap" in errors.getvalue(), errors.getvalue()
            assert src.read_text() == "/* input */" and sibling.read_text() == "keep"


def test_force_inputs() -> None:
    from unittest import TestCase
    from pulse_opt.mutant_prove import prove_mutant_pair
    from pulse_opt.multiversion import synthesize_multiversion

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        work = root / "work"
        work.mkdir()
        src = root / "a.c"
        src.touch()
        other = work / "b.c"
        other.touch()
        with TestCase().assertRaisesRegex(ValueError, "overlap"):
            synthesize_multiversion(src, "f", ["znver5"], include_dirs=[work], out_dir=work, force=True)
        for handler, kwargs in [(cli.cmd_egraph, dict(k2_store=str(other))),
                                (cli.cmd_refine, dict(a=[str(src), "f"], b=[str(other), "f"]))]:
            with redirect_stderr(io.StringIO()) as err:
                assert handler(argparse.Namespace(cpu=None, out=str(work), force=True, **kwargs)) == 4
                assert "overlap" in err.getvalue()
        for flag in ("--k2-store", "--pgs-cert", "-I"):
            with redirect_stderr(io.StringIO()) as err:
                assert cli.main(["suggest", str(src), "--fn", "f", flag, str(other), "--out", str(work), "--force"]) == 4
                assert "overlap" in err.getvalue(), err.getvalue()
        from typing import Any, cast
        with TestCase().assertRaisesRegex(ValueError, "overlap"):
            prove_mutant_pair(src, "f", other, "f", cast(Any, None), out_dir=work, force=True)
        link = root / "link.c"
        link.symlink_to(other)
        with TestCase().assertRaisesRegex(ValueError, "overlap"):
            synthesize_multiversion(link, "f", ["znver5"], out_dir=work, force=True)
        intermediate = work / "intermediate"
        intermediate.symlink_to(src)
        outer = root / "outer"
        outer.symlink_to(intermediate)
        with TestCase().assertRaisesRegex(ValueError, "overlap"):
            cli.validate_safe_out_dir(work, [outer])
        safe = root / "output"
        assert cli.validate_safe_out_dir(safe, [outer]) == safe
        assert other.exists()


def test_checker_preservation() -> None:
    import tarfile
    from unittest import TestCase
    from pulse_opt.checker_setup import setup_checkers, sha256_file

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        work = root / "work"
        work.mkdir()
        keep = work / "keep"
        keep.write_text("keep")
        archive = root / "release.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name in ("bin/pequiv", "tools/pequiv-bundle.py"):
                tar.add(keep, arcname=name)
        digest = sha256_file(archive)
        with TestCase().assertRaises(FileExistsError):
            setup_checkers(work, archive, expected_sha256=digest)
        with TestCase().assertRaisesRegex(ValueError, "missing"):
            setup_checkers(work, archive, expected_sha256=digest, force=True)
        inside = archive.rename(work / archive.name)
        with TestCase().assertRaisesRegex(ValueError, "overlap"):
            setup_checkers(work, inside, expected_sha256=digest, force=True)
        assert inside.exists() and keep.read_text() == "keep"

        empty = root / "empty"
        empty.mkdir()
        with tarfile.open(archive, "w:gz") as tar:
            for name in ("bin/pequiv", "bin/pair-checker", "bin/span-checker", "tools/pequiv-bundle.py"):
                tar.add(keep, arcname=name)
        for status in ("installed", "already_installed"):
            result = setup_checkers(empty, archive, expected_sha256=sha256_file(archive))
            assert result["status"] == status and not result["missing_checkers"]


        from unittest.mock import patch
        from pulse_opt import checker_setup
        binary = empty / "bin/pequiv"
        original, mode = binary.read_bytes(), binary.stat().st_mode
        for tamper in ("content", "mode"):
            if tamper == "content":
                binary.write_bytes(b"xxxx")
            else:
                binary.chmod(mode ^ 0o100)
            for expected in (sha256_file(archive), "0" * 64):
                with TestCase().assertRaises(FileExistsError):
                    setup_checkers(empty, archive, expected_sha256=expected)
            binary.write_bytes(original)
            binary.chmod(mode)
        late = root / "late"
        extract = checker_setup._safe_extract_tar_gz

        def race(*args):
            late.mkdir()
            (late / "keep").touch()
            return extract(*args)

        with patch.object(checker_setup.fcntl, "flock", wraps=checker_setup.fcntl.flock) as lock:
            with patch.object(checker_setup, "_safe_extract_tar_gz", race), TestCase().assertRaises(FileExistsError):
                setup_checkers(late, archive, expected_sha256=sha256_file(archive))
            assert lock.call_args.args[1] == checker_setup.fcntl.LOCK_EX
        assert (late / "keep").is_file()
        meta = empty / ".install_meta.json"
        data = json.loads(meta.read_text())
        assert data["schema"] == "popt-checker-install-v1" and data["managed_files"]
        for change in ({"schema": "bad"}, {"archive_sha256": "x" * 64}, {"managed_files": ["../keep"]}):
            meta.write_text(json.dumps({**data, **change}))
            with TestCase().assertRaises(FileExistsError):
                setup_checkers(empty, archive, expected_sha256=sha256_file(archive))


def test_emit_overwrite() -> None:
    with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
        path = Path(tmp) / "kernel.c"
        for cmd in ("verify-dot-sdot", "verify-crc32c-3way"):
            path.write_text("keep")
            args = [cmd, "--emit-c", str(path)]
            assert cli.main(args) == 4 and path.read_text() == "keep"
            assert cli.main([*args, "--force"]) == 0 and path.read_text() != "keep"
            path.unlink()
            path.symlink_to("missing")
            assert cli.main([*args, "--force"]) == 4
            path.unlink()


def test_output_inputs() -> None:
    from unittest import TestCase
    from unittest.mock import patch
    from pulse_opt.multiversion import synthesize_multiversion
    with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()) as errors:
        root = Path(tmp).resolve()
        out = root / "out"
        out.mkdir()
        src = root / "a.c"
        src.write_text('#include "outer.h"\n')
        (root / "outer.h").write_text('#include "out/my file.h"\n')
        (out / "my file.h").touch()
        with TestCase().assertRaisesRegex(ValueError, "overlap"):
            synthesize_multiversion(src, "f", ["znver5"], out_dir=out, force=True)
        assert cli.main(["suggest", str(src), "--fn", "f", "--out", str(out), "--force"]) == 4
        assert "overlap" in errors.getvalue()
        link = root / "link"
        link.symlink_to(out)
        with patch.object(cli, "run_supercode", side_effect=ValueError) as call:
            assert cli.main(["supercode", "--expr", "x", "--out", str(link), "--force"]) == 4
            assert call.call_args.kwargs["out_dir"] == link


def test_replay_guards():
    with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()) as errors, \
            redirect_stdout(io.StringIO()), patch.object(cli, "resolve_pulse_equiv_root") as resolve:
        root = Path(directory)
        resolve.return_value = root
        (root / "tools").mkdir()
        (root / "tools" / "pequiv-bundle.py").touch()
        for source in (None, "", "  ", directory):
            for fn, drift in (("f", False), (None, True), ("f", True), (None, False), ("", False)):
                if source is None and fn is None and not drift:
                    continue
                args = argparse.Namespace(bundle=directory, source=source, fn=fn, prove_drift=drift)
                assert cli.cmd_replay(args) == 4
        with patch.object(Path, "is_file", return_value=True):
            assert cli.cmd_replay(argparse.Namespace(source="  ", bundle=directory)) == 4
        assert "requires --source" in errors.getvalue()
        resolve.assert_not_called()
        missing = str(root / "missing")
        assert cli.cmd_replay(argparse.Namespace(bundle=missing)) == 2
        assert cli.cmd_replay(argparse.Namespace(bundle=missing, source=__file__, fn="f")) == 2
        args = argparse.Namespace(bundle=str(root / "span"))
        ok = subprocess.CompletedProcess([], 0, "verdict: Equal (replayed, len < 2^63)")
        bad = subprocess.CompletedProcess([], 0, "no verdict")
        with patch.object(cli, "_snapshot_span"), patch.object(cli, "verify_span_bridge_binding"), \
                patch.object(cli, "find_span_bridge", return_value=(Path("lhs"), {})):
            failed = subprocess.CompletedProcess([], 7, ok.stdout)
            for results, expected in (([bad], 2), ([ok, bad], 2), ([ok, failed], 7), ([ok, ok], 0)):
                with patch.object(subprocess, "run", side_effect=results) as run:
                    assert cli.cmd_replay_span(args) == expected
                    assert run.call_count == len(results)
            assert "did not confirm Equal" in errors.getvalue()


def test_drift_contract():
    from unittest import TestCase

    flags = cli._drift_contract_flags(dict(bytes=0, footprint="none", out_param=0, out_bytes=8, out_init="zero"))
    assert flags == ["--bytes", "0", "--fuel", "256", "--footprint", "none",
                     "--out-param", "0", "--out-bytes", "8", "--out-init", "zero"]
    for width in (False, "0", -1):
        with TestCase().assertRaises(ValueError):
            cli._drift_contract_flags({"bytes": width})


def test_build_streams():
    with tempfile.TemporaryDirectory() as directory:
        src = Path(directory) / "probe.c"
        src.write_text("int item;")
        base = ["build", "--cache-dir", str(src.parent / "cache")]
        with patch.object(cli, "run_build_driver") as driver, redirect_stderr(io.StringIO()):
            assert cli.main([*base, "--emit-pgs-derived-cert", "bad", "--", "clang", "--version"]) == 4
            driver.assert_not_called()
        queries = ("-dumpmachine", "-dumpversion", "-dumpfullversion", "--version", "-print-search-dirs",
                   "-print-resource-dir", "-print-file-name=x", "-print-prog-name=ld")
        for flags in (*([q] for q in queries), ["-E"], ["-M"], ["-MM"], ["-S", "-o", "-"], ["-MF", "-"], ["-MF-"], ["@args.rsp"]):
            cmd = ["--", "clang", *flags, str(src)]
            with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                assert cli.main([*base, "--json", *cmd]) != 0
                assert cli.main([*base, "--pgs-key-file=", *cmd]) != 0
                with patch.object(cli, "run_build_driver", return_value=(0, dict(
                        cpu="test", evidence="lhs-implied", budget_sec=1, cached_only=False,
                        elapsed_sec=0, decisions=[]))) as driver:
                    assert cli.main([*base, *cmd]) == 0
                    assert driver.call_args.kwargs["passthrough_io"]
                assert not out.getvalue() and "pulse-opt build (" in err.getvalue()


def test_mutant_inputs():
    from unittest import TestCase
    from pulse_opt import mutant_prove as mp

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        a, b, dep = (root / n for n in ("a.c", "b.c", "dep.h"))
        dep.write_text("typedef int R;")
        a.write_text('#include "dep.h"\nR f(int x) { return x; }')
        b.write_text("typedef unsigned int R; R f(int x) { return x; }")
        tc = load_toolchain()
        assert "mismatched" in mp.prove_mutant_pair(a, "f", b, "f", tc)["reason"]
        overloaded = root / "overloaded.c"
        overloaded.write_text("__attribute__((overloadable)) int g(int x){return x;}\n"
                              "__attribute__((overloadable)) int _Z1gi(int x){return x+1;}")
        result = mp.prove_mutant_pair(overloaded, "_Z1gi", overloaded, "_Z1gi", tc)
        assert result["classification"] == "unknown" and "symbol" in result["reason"], result
        previous = Path.cwd()
        try:
            os.chdir(root)
            a.write_text("int f(void) { return sizeof(__FILE__) > 4; }")
            b.write_text("int f(void) { return 1; }")
            result = mp.prove_mutant_pair(Path("a.c"), "f", Path("b.c"), "f", tc)
            assert result["classification"] == "unknown" and "__FILE__" in result["reason"], result
        finally:
            os.chdir(previous)
        longer = root / "aa.c"
        for macro in ("__FILE__", "__BASE_FILE__", "__FILE_NAME__"):
            body = '#include "dep.h"\nR f(int x) { return sizeof(' + macro + ') - '
            a.write_text(body + '0; }')
            longer.write_text(body + '1; }')
            result = mp.prove_mutant_pair(a, "f", longer, "f", tc)
            assert result["classification"] == "unknown" and macro in result["reason"], result
        a.write_text('#include "dep.h"\nint f(int x) { return x; }')
        original = a.read_bytes()
        a.write_text("typedef int *P; int f(const P *p) { return 0; }")
        b.write_text("typedef const int *P; int f(P *p) { return 0; }")
        result = mp.prove_mutant_pair(a, "f", b, "f", tc)
        assert result["classification"] == "unknown" and "mismatched" in result["reason"], result
        for src, value in ((a, "-1"), (b, "0xffffffffU")):
            src.write_text(f"enum E {{ V = {value} }}; enum E f(void) {{ return V; }}")
        assert "mismatched" in mp.prove_mutant_pair(a, "f", b, "f", tc)["reason"]
        for kind in ("struct", "union"):
            for src, fields in ((a, "a, b"), (b, "b, a")):
                src.write_text(f"{kind} R {{ unsigned {fields}; }}; struct S {{ {kind} R r; }};"
                               "struct S f(struct S x) { return x; }")
            result = mp.prove_mutant_pair(a, "f", b, "f", tc)
            assert result["classification"] == "unknown" and "mismatched" in result["reason"]
        for variant in ("unsigned a:4;", "signed a:3;", "unsigned a:3;"):
            for src, fields in ((a, "unsigned a:3;"), (b, variant)):
                attr = "__attribute__((packed))" if src == b and fields == "unsigned a:3;" else ""
                src.write_text(f"struct {attr} R {{ {fields} }}; struct R f(struct R x) {{ return x; }}")
            assert "mismatched" in mp.prove_mutant_pair(a, "f", b, "f", tc)["reason"]
        ir = root / "mixed.ll"
        ir.touch()
        for lhs, rhs in ((a, ir), (ir, a)):
            result = mp.prove_mutant_pair(lhs, "f", rhs, "f", tc)
            assert result["classification"] == "unknown" and result["reason"] == "mixed_c_and_ir_unsupported"
        for body in ("struct R { char a; B b; }; int f(struct R *p) { return p->b; }",
                     "int f(B x) { return x; }", "B f(void) { return 0; }"):
            for src, attr in ((a, ""), (b, "__attribute__((aligned(2)))")):
                src.write_text(f"typedef unsigned char A {attr}; typedef A B; {body}")
            assert "mismatched" in mp.prove_mutant_pair(a, "f", b, "f", tc)["reason"]
        a.write_bytes(original)
        b.write_bytes(original)
        dep.write_text("typedef int R; const char *stamp = __TIMESTAMP__;")
        with TestCase().assertRaisesRegex(ValueError, "__TIMESTAMP__"):
            mp.prove_mutant_pair(a, "f", b, "f", tc)
        dep.write_text("typedef int R;")
        run = mp._run_bounded
        proved = []

        for fault in ("dependency set changed", "dependency set changed during AST", "timeout", "invalid AST"):
            def fail(cmd, **kwargs):
                assert "prove-pair" not in cmd
                if "-ast-dump=json" in cmd:
                    proc = run(cmd, **kwargs)
                    if fault == "dependency set changed during AST":
                        Path(cmd[cmd.index("-MF") + 1]).write_text("deps: extra.h\n")
                        return proc
                    return _ProcResult(0, "{", "", timed_out=fault == "timeout")
                proc = run(cmd, **kwargs)
                if "-emit-llvm" in cmd and fault == "dependency set changed":
                    Path(cmd[cmd.index("-MF") + 1]).write_text("deps: extra.h\n")
                return proc

            with patch.object(mp, "_run_bounded", fail):
                result = mp.prove_mutant_pair(a, "f", b, "f", tc)
                assert result["classification"] == "unknown" and fault in result["reason"], result
                assert result["bundle_dir"] is result["counterexample"] is None

        def change(cmd, **kwargs):
            if "prove-pair" in cmd:
                proved.append(True)
                return _ProcResult(1, "verdict: NotEqual", "")
            result = run(cmd, **kwargs)
            if "-emit-llvm" in cmd:
                dep.write_text("#error changed")
                b.write_text("#error changed")
            return result

        with patch.object(mp, "_run_bounded", change):
            result = mp.prove_mutant_pair(a, "f", b, "f", tc)
            assert result["classification"] == "unknown" and "changed" in result["reason"], result
        assert proved == [True]

        dep.write_text("typedef int R;")
        a.write_bytes(original)
        higher = root / "higher"
        higher.mkdir()
        b = higher / "b.c"
        for macro in ("__FILE_NAME__", "JOIN(__FI,LE__)"):
            b.write_text("#define JOIN(a,b) a##b\nint f(int x) { return sizeof(" + macro + "); }")
            result = mp.prove_mutant_pair(a, "f", b, "f", tc)
            assert result["classification"] == "unknown" and "poisoned identifier" in result["reason"], result
        b.write_bytes(original)

        def shadow_before_refutation(cmd, **kwargs):
            if "prove-pair" in cmd:
                (higher / "dep.h").write_text("typedef unsigned R;")
                return _ProcResult(1, "verdict: NotEqual", "")
            return run(cmd, **kwargs)

        with patch.object(mp, "_run_bounded", shadow_before_refutation):
            result = mp.prove_mutant_pair(a, "f", b, "f", tc, include_dirs=[root])
            assert result["classification"] == "unknown" and "dependency set changed" in result["reason"], result
        (higher / "dep.h").unlink()

        def shadow(cmd, **kwargs):
            if "replay-pair" in cmd:
                (higher / "dep.h").write_text("typedef unsigned R;")
            return run(cmd, **kwargs)

        with patch.object(mp, "_run_bounded", shadow):
            result = mp.prove_mutant_pair(a, "f", b, "f", tc, include_dirs=[root])
            assert result["classification"] == "unknown" and "dependency set changed" in result["reason"], result

        import hashlib
        a, b = root / "a.ll", root / "b.ll"
        a.write_bytes(b"lhs")
        b.write_bytes(b"rhs")

        alias = root / "alias.ll"
        alias.symlink_to(a)
        parent = root / "linked"
        parent.symlink_to(root, target_is_directory=True)
        for lhs, rhs in ((alias, b), (a, alias), (parent / a.name, b), (a, parent / b.name)):
            result = mp.prove_mutant_pair(lhs, "f", rhs, "g", tc)
            assert result["classification"] == "unknown" and result["reason"] == "symlink_input_unsupported"

        def pair(cmd, **kwargs):
            if "prove-pair" in cmd:
                stage = Path(cmd[-1])
                stage.mkdir()
                manifest = dict(schema="pequiv-bundle-v1", out_param=None, out_bytes=None, out_init=None,
                                fn_a="f", fn_b="g", bytes=0, footprint="none", bundle_digest="a" * 64)
                for side, src in (("a", a), ("b", b)):
                    data = src.read_bytes()
                    manifest[f"{side}_ll_sha256"] = hashlib.sha256(data).hexdigest()
                    (stage / f"{side}.ll").write_bytes(b"other" if bad == side else data)
                if bad in manifest:
                    manifest[bad] = False if bad == "bytes" else "wrong"
                (stage / "manifest.json").write_text(json.dumps(manifest))
                return _ProcResult(0, "verdict: Equal (checked)", "")
            return _ProcResult(0, "verdict: Equal (replayed)", "")

        with patch.object(mp, "_run_bounded", pair):
            bad = None
            out = root / "published"
            verify = mp.verify_inputs

            calls = 0

            def change_after_check(digests):
                nonlocal calls
                verify(digests)
                if calls == 1:
                    a.write_bytes(b"changed")
                calls += 1

            with patch.object(mp, "verify_inputs", change_after_check):
                result = mp.prove_mutant_pair(a, "f", b, "g", tc, out_dir=out)
                assert result["classification"] == "unknown" and "changed" in result["reason"], result
            assert not out.exists()
            a.write_bytes(b"lhs")
            for bad in (None, "schema", "out_param", "out_bytes", "out_init", "fn_a", "fn_b", "bytes", "footprint", "a_ll_sha256", "b_ll_sha256", "a", "b"):
                result = mp.prove_mutant_pair(a, "f", b, "g", tc)
                assert result["classification"] == ("unknown" if bad else "equivalent"), result


def test_directory_publication():
    import fcntl
    from concurrent.futures import ThreadPoolExecutor
    from unittest import TestCase

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        out = root / "out"
        out.write_text("keep")
        (root / "stage").mkdir()
        with TestCase().assertRaises((ValueError, FileExistsError)):
            cli._publish_directory(root / "stage", out, True, lambda: None, allow_empty=True)
        assert out.read_text() == "keep"
        out.unlink()
        with TestCase().assertRaises(FileExistsError):
            cli._publish_directory(root / "stage", out, True, lambda: out.write_text("late"))
        assert out.read_text() == "late"
        out.unlink()
        out.mkdir()

        def verify_locked():
            with (root / ".out.popt.lock").open("r+") as lock, TestCase().assertRaises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def publish(i):
            stage = root / str(i)
            stage.mkdir()
            (stage / "winner").write_text(str(i))
            try:
                cli._publish_directory(stage, out, False, verify_locked, allow_empty=True)
                return i
            except FileExistsError:
                return None

        with ThreadPoolExecutor(2) as pool:
            winners = [i for i in pool.map(publish, range(2)) if i is not None]
        assert winners == [int((out / "winner").read_text())]


def test_pass_replacement_contracts() -> None:
    import hashlib
    import importlib.util

    audit_path = Path(__file__).resolve().with_name("test_audit_soundness.py")
    spec = importlib.util.spec_from_file_location("_test_audit_soundness_helper", audit_path)
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit_mod)
    _build_pass_plugin = audit_mod._build_pass_plugin

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    tc = load_toolchain()
    with tempfile.TemporaryDirectory() as directory:
        td = Path(directory)
        plugin = _build_pass_plugin(tc, td)
        opt = [str(tc.clang.parent / "opt"), f"-load-pass-plugin={plugin}", "-passes=pulse-superopt", "-disable-output", "-"]
        dump, rhs, manifest = td / "dump.json", td / "b.ll", td / "apply.json"
        base = "define ptr @f(ptr %p) {\n ret ptr %p\n}\n"

        def check(reason, target=base, a=None, b=None, features="", arch="aarch64"):
            prefix = f'target datalayout = "e-p:64:64"\ntarget triple = "{arch}-unknown-linux-gnu"\n'

            def module(body):
                if features:
                    body = body.replace(") {", f') "target-features"="{features}" {{')
                return prefix + body

            lhs = module(target)
            subprocess.run(opt, input=lhs, text=True, check=True,
                           env={**os.environ, "PULSE_OPT_DUMP_LHS_FILE": str(dump), "PULSE_OPT_DUMP_LHS_HASH": "f"})
            (td / "a.ll").write_text(module(a or target))
            rhs.write_text(module((b or target).replace("@f(", "@g(")))
            entry = json.loads(dump.read_text())[0]
            dump.unlink()
            digest = sha(rhs.read_bytes())
            binding = json.dumps(dict(schema="pequiv-bundle-v1", fn_a="f", fn_b="g", b_ll_sha256=digest,
                                      footprint="lhs-implied", bytes=16)).encode()
            (td / "manifest.json").write_bytes(binding)
            key = f'm={sha(binding)}|a={sha((td / "a.ll").read_bytes())}|b={digest}|lhs={entry["lhs_ir_sha256"]}|fn=f'
            entry.update(rhs_ll_path=str(rhs), rhs_fn_name="g", rhs_ir_sha256=digest, footprint="lhs-implied",
                         use_site="none", window_bytes=16, bundle_dir=str(td), bundle_digest=sha(key.encode()))
            manifest.write_text(json.dumps(dict(schema_version=1, entries=[entry])))
            result = subprocess.run(opt, input=lhs, text=True, capture_output=True, check=True,
                                    env={**os.environ, "PULSE_OPT_MANIFEST": str(manifest), "PULSE_OPT_STRICT": "0"})
            assert reason in result.stderr and ("APPLIED" in result.stderr) == (reason == "APPLIED"), (lhs, a, b, result.stderr)

        for attr in ("nonnull", "noundef", "noalias", "align 8", "dereferenceable(8)", "dereferenceable_or_null(8)"):
            check("stronger bundle LHS", a=base.replace("ptr %p)", f"ptr {attr} %p)"))
        check("incompatible bundle LHS", a=base.replace("ret ptr %p", "%q = getelementptr i8, ptr %q, i64 1\n ret ptr %q"))
        for attr in ("captures(none)", "returned"):
            contracted = base.replace("ptr %p)", f"ptr {attr} %p)")
            check("argument contract", contracted, b=base)
            check("APPLIED", contracted)
        for attr in ("noundef", "nonnull", "align 8", "dereferenceable(8)", "dereferenceable_or_null(8)"):
            check("return contract", base.replace("define ptr", f"define {attr} ptr"), b=base)
        for ty, attr in (("i32", "range(i32 0, 16)"), ("float", "nofpclass(nan)")):
            scalar = base.replace("ptr", ty)
            check("stronger bundle LHS", scalar, a=scalar.replace(f"({ty} ", f"({ty} {attr} "))
            check("return contract", scalar.replace("define ", f"define {attr} "), b=scalar)
        check("noimplicitfloat", base.replace(") {", ") noimplicitfloat {"), b=base)

        def with_call(call):
            return base.replace("ret ptr", call + "\n ret ptr")

        check("APPLIED", b=with_call("%v = call i32 @llvm.ctpop.i32(i32 7)"))
        check("SIGILL guard", b=with_call("%v = call i64 @llvm.read_register.i64(metadata !{!\"sp\"})"))
        check("SIGILL guard", b=with_call("%v = call i64 @llvm.riscv.clmul.i64(i64 1, i64 2)"))
        mul = with_call("%v = call <4 x i32> @llvm.aarch64.neon.smmla.v4i32.v16i8("
                        "<4 x i32> zeroinitializer, <16 x i8> zeroinitializer, <16 x i8> zeroinitializer)")
        check("SIGILL guard", b=mul, features="+neon")
        check("SIGILL guard", b=mul, features="+i8mm,-neon")
        check("APPLIED", b=mul, features="+neon,+i8mm")
        avx = with_call("%v = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> zeroinitializer, <16 x i16> zeroinitializer)")
        check("SIGILL guard", b=avx, features="+avx2,-avx", arch="x86_64")


def main() -> int:
    test_replay_guards()
    test_drift_contract()
    test_build_streams()
    test_mutant_inputs()
    test_directory_publication()
    test_output_inputs()
    test_emit_overwrite()
    test_force_inputs()
    test_checker_preservation()
    test_span_cpu_flags()
    test_output_boundaries()
    test_changed_proof_inputs()
    test_suggest_force_preserves_inputs()
    from unittest.mock import patch
    from pulse_opt import cli
    with redirect_stderr(io.StringIO()):
        assert cli.main(["verify-crc32c-3way", "--stripe", "0"]) == 4
        args = ["emit-llvm-manifest", "--bundle", "missing", "--source", "s.c", "--fn", "f",
                "--plugin", "pass.so", "--out", "out.json"]
        assert cli.main(args) == 4
        with patch.object(cli, "emit_llvm_manifest", side_effect=cli.DirectLHSUnproved("unproved")):
            assert cli.main(args) == 2
    with patch("pulse_opt.repo_scan.load_toolchain", side_effect=cli.ToolchainError("missing clang")):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as errors:
            src = Path(td) / "test.c"
            src.write_text("int f(void) { return 0; }")
            assert cli.main(["scan", str(src)]) == 4
            assert "missing clang" in errors.getvalue()
    test_pass_replacement_contracts()
    test_cadical_ascii_lrat_wrapper()
    test_doctor_detects_broken_cadical_and_reports_versions()
    test_inspect_and_replay_rs_clean_errors()
    test_suggest_rust_scope_and_lrat_hint()
    test_ir_pipeline_add_mnemonic_not_eaten()
    test_outbuf_opt_records_verifier_errors()
    test_asm_verify_reloc_scope_and_cnt()
    test_bench_caller_verdict_status_consistency()
    test_pyproject_license_compat()
    print("ALL v27 toolchain/cli/misc tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
