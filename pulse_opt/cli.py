"""CLI entrypoint for pulse-opt (`inspect`, `suggest`, `replay`)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .asm_verify import verify_asm_from_source
from .assurance import EXIT_ERROR, EXIT_UNPROVED, make_assurance
from .bench import confirm_bench_dir
from .build_driver import _check_proof_bundle, _canonical_ir_sha256, _preprocessed_source_hash, discover_ptr16_functions, parse_duration, run_build_driver
from .caller_harness import build_caller_checklist, render_caller_cbmc_harness
from .cegis_plug import _check_no_symlinks_in_path, prove_expr_pair, run_cegis_loop, validate_params
from .checker_setup import inspect_checker_root, setup_checkers
from .compute_kernels import COMPUTE_KERNELS, verify_compute_kernel
from .egraph import C_BV_HELPERS, EGraph, expr_vars, parse_expr
from .fuse_scans import fuse_byte_scans, fuse_masks
from .gf2_verify import (
    CRC_POLYS, render_crc32c_3way_arm64_c, validate_crc32c_fn_name, verify_crc32c_3way_gf2,
    verify_crc_kway_gf2, verify_pmull_fold_gf2,
)
from .g1_synth import CandidateSpec, extract_byte_truth_table, synthesize_candidates
from .guarded_opt import synthesize_guarded_opt
from .ir_pipeline import (
    USE_SITE_EXPRESSIONS,
    KernelArtifact,
    WrapperInlineError,
    compare_artifacts,
    compile_kernel,
    validate_c_identifier,
)
from .llvm_manifest import DirectLHSUnproved, emit_llvm_manifest, snapshot_pair
from .k2_store import (
    _prove_conditional_expr_pair,
    classify_hit_set,
    instantiate_k2_candidates,
    learn_rules_from_result,
    load_k2_store,
    load_rewrite_rules,
    pareto_frontier,
    prove_and_store_rewrite_rule,
)
from .maintain import maintain_cache
from .multiversion import synthesize_multiversion
from .mutant_prove import prove_mutant_pair
from .outbuf_opt import suggest_transform
from .pal_contract import PalContract, PalContractError, certificate_signatures, load_pal_contract
from .r1_refine import compile_c_to_ll_for_r1, prove_r1_refinement
from .repo_scan import format_scan_text, scan_repository
from .reprove import c_dependencies, kernel_dependencies, reprove_bundle, snapshot_inputs, validate_safe_out_dir, verify_inputs
from .rust_frontend import suggest_rust_kernel
from .span_opt import SPAN_BRIDGE_ASSUMPTION, find_span_bridge, verify_span_bridge_binding
from .span_opt import _check_directory, _publish_directory, suggest_span_count, suggest_span_index, suggest_span_loop, suggest_span_transform
from .stateful_opt import suggest_stateful_scan
from .suite_gen import emit_pequiv_suite
from .kernel_workflow import SCALAR_LHS_FLAGS, _emit_undef_free_lhs_ll, emit_multibackend_kernel, extract_standalone_kernel
from .supercoder import run_supercode
from .ternlog_opt import synthesize_and_prove_narrow_div, synthesize_ternlog
from .toolchain import (
    ToolchainError,
    _probe_executable,
    cadical_needs_ascii_lrat,
    load_toolchain,
    prove_subprocess_env,
    resolve_pulse_equiv_root,
)
from .tv_validate import validate_tu_patch

RESULT_SCHEMA = "popt-result-v1"


def _format_compile_error(exc: Exception) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        raw = exc.stderr or exc.stdout or ""
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if lines:
            for ln in lines:
                if "error:" in ln.lower():
                    return ln[:300]
            return lines[-1][:300]
        return f"command failed (rc={exc.returncode}): {exc.cmd}"
    msg = str(exc).strip().splitlines()
    return msg[0][:300] if msg else exc.__class__.__name__


def _lrat_solver_hint(verifier_errors: list[str]) -> str | None:
    if not any(
        ("proof: 0 steps" in e or "the proof was rejected" in e or "solver exit 20" in e)
        for e in verifier_errors
    ):
        return None
    cadical_p = shutil.which("cadical")
    cadical_ver = _probe_executable(Path(cadical_p)) if cadical_p else "MISSING"
    return (
        f"LRAT proof rejection detected (cadical={cadical_ver}); this may indicate a solver/LRAT "
        "incompatibility (e.g. CaDiCaL 1.x binary LRAT) rather than an invalid candidate. "
        "Run 'pulse-opt doctor' to verify the proof toolchain."
    )


def _run_prove_self_check(pe_root: Path, prove_env: dict[str, str]) -> dict:
    """Verify end-to-end non-trivial LRAT proof generation and solver-free replay."""
    bundle_tool = pe_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        return {"ok": False, "detail": f"pequiv-bundle.py missing at {bundle_tool}"}
    dl = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\n'
    ll_a = dl + "define i8 @f(i8 %x, i8 %y) {\n  %1 = add i8 %x, %y\n  ret i8 %1\n}\n"
    ll_b = (
        dl
        + "define i8 @f(i8 %x, i8 %y) {\n"
        + "  %1 = xor i8 %x, %y\n"
        + "  %2 = and i8 %x, %y\n"
        + "  %3 = shl i8 %2, 1\n"
        + "  %4 = add i8 %1, %3\n"
        + "  ret i8 %4\n"
        + "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="pulse-opt-doctor-") as td:
        p = Path(td)
        a_ll = p / "a.ll"
        b_ll = p / "b.ll"
        bnd = p / "bundle"
        a_ll.write_text(ll_a, encoding="utf-8")
        b_ll.write_text(ll_b, encoding="utf-8")
        try:
            p_res = subprocess.run(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(pe_root),
                    "prove-pair",
                    "--a",
                    str(a_ll),
                    "f",
                    "--b",
                    str(b_ll),
                    "f",
                    "--bytes",
                    "0",
                    "--fuel",
                    "64",
                    "--emit-bundle",
                    str(bnd),
                ],
                capture_output=True,
                text=True,
                env=prove_env,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "detail": f"prove self-check failed: {exc}"}
        out_p = (p_res.stdout + "\n" + p_res.stderr).strip()
        if p_res.returncode != 0 or "verdict: Equal (checked)" not in p_res.stdout:
            summary = " | ".join(ln.strip() for ln in out_p.splitlines() if ln.strip())[:220]
            return {"ok": False, "detail": summary or f"prove exit={p_res.returncode}"}
        manifest_path = bnd / "manifest.json"
        if not manifest_path.is_file():
            return {"ok": False, "detail": "prove self-check bundle missing manifest.json"}
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"ok": False, "detail": f"invalid manifest.json: {exc}"}
        if manifest.get("trivial_empty_clause") is not False or not manifest.get("lrat_sha256"):
            return {"ok": False, "detail": "self-check proof did not exercise LRAT solver path"}
        env_nosolver = dict(os.environ)
        env_nosolver["PATH"] = "/usr/bin:/bin"
        try:
            r_res = subprocess.run(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(pe_root),
                    "replay-pair",
                    "--bundle",
                    str(bnd),
                ],
                capture_output=True,
                text=True,
                env=env_nosolver,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "detail": f"replay self-check failed: {exc}"}
        if r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
            out_r = (r_res.stdout + "\n" + r_res.stderr).strip()
            summary = " | ".join(ln.strip() for ln in out_r.splitlines() if ln.strip())[:220]
            return {"ok": False, "detail": f"replay failed: {summary or f'exit={r_res.returncode}'}"}
    return {"ok": True, "detail": "Equal (checked+replayed, non-trivial LRAT)"}


def cmd_inspect(args: argparse.Namespace) -> int:
    try:
        tc = load_toolchain(cpu_override=args.cpu)
        inc_dirs = [Path(p) for p in args.include]

        with tempfile.TemporaryDirectory(prefix="pulse-opt-inspect-") as tmp_str:
            tmp = Path(tmp_str)
            lhs = compile_kernel(
                source_path=Path(args.source),
                fn_name=args.fn,
                use_site=args.use_site,
                out_dir=tmp / "lhs",
                toolchain=tc,
                include_dirs=inc_dirs,
                sig=args.sig,
                wrapper_sym="pulse_opt_target",
            )
            payload: dict = {
                "cpu": tc.cpu,
                "lhs": lhs.to_dict(include_paths=False),
            }

            if args.compare:
                rhs_fn = args.rhs_fn or args.fn
                rhs_use_site = args.rhs_use_site if args.rhs_use_site is not None else args.use_site
                rhs = compile_kernel(
                    source_path=Path(args.compare),
                    fn_name=rhs_fn,
                    use_site=rhs_use_site,
                    out_dir=tmp / "rhs",
                    toolchain=tc,
                    include_dirs=inc_dirs,
                    sig=args.sig,
                    wrapper_sym="pulse_opt_target",
                )
                payload["rhs"] = rhs.to_dict(include_paths=False)
                payload["comparison"] = compare_artifacts(lhs, rhs)
    except (ToolchainError, WrapperInlineError):
        raise
    except (subprocess.CalledProcessError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {_format_compile_error(exc)}", file=sys.stderr)
        return 4

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    f = lhs.features
    print(f"LHS: {lhs.fn_name} (use_site={lhs.use_site}, cpu={tc.cpu})")
    print(
        f"  insns={f.insn_count} vec_gpr_xfers={f.vec_gpr_xfers} "
        f"branches={f.branch_count} code_bytes={f.code_bytes} mc_sha256={lhs.machine_code_sha256[:12]}"
    )
    if "rhs" in payload:
        rf = rhs.features
        cmp = payload["comparison"]
        print(f"RHS: {rhs.fn_name} (use_site={rhs.use_site}, cpu={tc.cpu})")
        print(
            f"  insns={rf.insn_count} vec_gpr_xfers={rf.vec_gpr_xfers} "
            f"branches={rf.branch_count} code_bytes={rf.code_bytes} mc_sha256={rhs.machine_code_sha256[:12]}"
        )
        print(
            f"Comparison: backend_undo={cmp['backend_undo']} "
            f"insn_delta={cmp['insn_delta']:+d} vec_gpr_delta={cmp['vec_gpr_xfer_delta']:+d} "
            f"code_bytes_delta={cmp['code_bytes_delta']:+d}"
        )
    return 0


def _suggest_inputs(args: argparse.Namespace) -> list[Path]:
    signatures = certificate_signatures(Path(args.pgs_cert)) if getattr(args, "pgs_cert", None) else ()
    return list(signatures) + [Path(value) for attr in ("source", "k2_store", "pgs_cert", "pgs_key_file")
            if (value := getattr(args, attr, None))] + [Path(p) for p in getattr(args, "include", [])]


def cmd_suggest(args: argparse.Namespace) -> int:
    if getattr(args, "all_fns", False) or getattr(args, "fn_regex", None):
        import re as _re

        src_p = Path(args.source).resolve()
        if not src_p.is_file():
            print(f"error: source file not found: {src_p}", file=sys.stderr)
            return 4
        discovered = discover_ptr16_functions(src_p.read_text(encoding="utf-8"))
        if getattr(args, "fn_regex", None):
            try:
                pat = _re.compile(args.fn_regex)
            except (_re.error, OverflowError, RecursionError) as exc:
                print(f"error: invalid --fn-regex {args.fn_regex!r}: {exc}", file=sys.stderr)
                return 4
            discovered = [f for f in discovered if pat.search(f)]
        if not discovered:
            print(f"error: no matching functions discovered in {src_p}", file=sys.stderr)
            return 4
        if args.out and len({name.casefold() for name in discovered}) != len(discovered):
            print("error: function output names collide ignoring case", file=sys.stderr)
            return EXIT_ERROR
        any_improved = False
        had_error = had_unproved = False
        summaries: list[dict] = []
        for fn in discovered:
            sub_args = argparse.Namespace(**vars(args))
            sub_args.fn = fn
            sub_args.all_fns = False
            sub_args.fn_regex = None
            if args.out:
                sub_args.out = str(Path(args.out) / fn)
            sub_args.fail_on_improvement = False
            sub_args._capture_result = []
            rc_i = cmd_suggest(sub_args)
            had_error |= rc_i not in (0, EXIT_UNPROVED)
            had_unproved |= rc_i == EXIT_UNPROVED
            if sub_args._capture_result:
                r_i = sub_args._capture_result[0]
                r_i["exit_code"] = rc_i
                summaries.append(r_i)
                if r_i.get("verified_candidates"):
                    any_improved = True
            else:
                summaries.append({"fn": fn, "exit_code": rc_i, "verified_candidates": []})
        if args.json:
            print(json.dumps({"schema": "popt-suggest-batch-v1", "source": str(src_p), "results": summaries}, indent=2))
        if had_error:
            return EXIT_ERROR
        if getattr(args, "fail_on_improvement", False) and any_improved:
            return 10
        return EXIT_UNPROVED if had_unproved else 0

    if not args.fn:
        print("error: --fn is required unless --all-fns or --fn-regex is specified", file=sys.stderr)
        return 4

    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    src_path = Path(args.source).resolve()
    if args.out:
        try:
            dependencies = kernel_dependencies(src_path, inc_dirs, tc)
            snapshot = snapshot_inputs([Path(args.source), src_path, *dependencies])
            validate_safe_out_dir(Path(args.out), [*_suggest_inputs(args), *dependencies])
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        print(f"error: pequiv-bundle.py not found at {bundle_tool}", file=sys.stderr)
        return 4

    pal_contract: PalContract | None = None
    if args.evidence == "pal-derived":
        if not args.pgs_cert:
            print("error: --evidence pal-derived requires --pgs-cert <path>", file=sys.stderr)
            return 4
        try:
            pp_sha = _preprocessed_source_hash(Path(args.source).resolve(), inc_dirs, [], tc)
            if pp_sha is None:
                raise PalContractError("cannot preprocess certified source")
            pal_contract = load_pal_contract(
                cert_path=Path(args.pgs_cert),
                source_path=src_path,
                fn_name=args.fn,
                required_window_bytes=args.bytes,
                key_file=Path(args.pgs_key_file) if args.pgs_key_file is not None else None,
                expected_abi_flags=[],
                expected_pp_sha256=pp_sha,
            )
        except PalContractError as exc:
            print(f"verdict: Refused (pal-derived contract failed: {exc})", file=sys.stderr)
            return EXIT_ERROR
        footprint_mode = "window"
    elif args.evidence == "lhs-implied":
        footprint_mode = "lhs-implied"
    else:
        footprint_mode = "window"

    if args.k2_only and not args.k2_store:
        print("error: --k2-only requires --k2-store <path>", file=sys.stderr)
        return 4
    if args.k2_only and args.bytes != 16:
        print("error: --k2-only currently supports --bytes 16 only", file=sys.stderr)
        return 4
    if args.k2_store and not args.k2_only:
        print("error: --k2-store currently requires --k2-only", file=sys.stderr)
        return 4
    k2_rules = None
    if args.k2_only:
        try:
            k2_rules = load_k2_store(Path(args.k2_store), require_exists=True)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 4

    import time as _time

    t_all0 = _time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pulse-opt-suggest-") as tmp_str:
        tmp = Path(tmp_str)
        t_lhs0 = _time.perf_counter()
        try:
            lhs = compile_kernel(
                source_path=src_path,
                fn_name=args.fn,
                use_site=args.use_site,
                out_dir=tmp / "lhs",
                toolchain=tc,
                include_dirs=inc_dirs,
                sig="ptr16",
                wrapper_sym="pulse_opt_target",
            )
        except (WrapperInlineError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        except subprocess.CalledProcessError as exc:
            err_txt = (exc.stderr or exc.stdout or str(exc)).strip()
            head = "\n".join(err_txt.splitlines()[:6])
            print(f"error: failed to compile target kernel `{args.fn}` from {src_path}:", file=sys.stderr)
            print(head, file=sys.stderr)
            if "too few arguments" in err_txt:
                print(
                    "hint: this function appears to take more than 1 argument (e.g. `(const uint8_t *p, size_t len)`). "
                    "Use `pulse-opt suggest-span`, `suggest-span-index`, or `suggest-span-count` instead of `suggest`.",
                    file=sys.stderr,
                )
            elif "file not found" in err_txt:
                print("hint: add include directories with `-I <dir>` so clang can resolve project headers.", file=sys.stderr)
            return 4
        ms_lhs = round((_time.perf_counter() - t_lhs0) * 1000.0, 2)

        t_probe0 = _time.perf_counter()
        try:
            kind, hit_set = extract_byte_truth_table(
                src_path,
                args.fn,
                args.use_site,
                tc,
                inc_dirs,
                width_bytes=args.bytes,
                reduction=getattr(args, "reduction", "auto"),
            )
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        ms_probe = round((_time.perf_counter() - t_probe0) * 1000.0, 2)
        t_synth0 = _time.perf_counter()
        hit_set_class = classify_hit_set(hit_set)
        if args.k2_only:
            assert k2_rules is not None
            raw_cands = instantiate_k2_candidates(k2_rules, tc.arch, kind, hit_set, fn_name="pulse_opt_cand")
        else:
            raw_cands = synthesize_candidates(
                kind, hit_set, fn_name="pulse_opt_cand", arch=tc.arch, cpu=tc.cpu, width_bytes=args.bytes
            )

        seen_mc = {lhs.machine_code_sha256}
        ranked: list[tuple[tuple[int, int, int], CandidateSpec, KernelArtifact, dict]] = []
        skipped_backend_undo = 0

        for idx, cand in enumerate(raw_cands):
            c_dir = tmp / f"cand_{idx:02d}"
            c_dir.mkdir(parents=True, exist_ok=True)
            c_hdr = c_dir / "cand.h"
            c_hdr.write_text(cand.c_code, encoding="utf-8")
            art = compile_kernel(
                source_path=c_hdr,
                fn_name="pulse_opt_cand",
                use_site="none",
                out_dir=c_dir / "build",
                toolchain=tc,
                include_dirs=inc_dirs,
                sig="ptr16",
                wrapper_sym="pulse_opt_target",
            )
            if art.machine_code_sha256 in seen_mc:
                skipped_backend_undo += 1
                continue
            seen_mc.add(art.machine_code_sha256)
            cmp = compare_artifacts(lhs, art)
            # Keep candidates that improve static insns, vec_gpr_xfers, code_bytes, or eliminate branches (unrolled loops).
            if (
                art.features.insn_count < lhs.features.insn_count
                or art.features.vec_gpr_xfers < lhs.features.vec_gpr_xfers
                or art.features.code_bytes < lhs.features.code_bytes
                or art.features.branch_count < lhs.features.branch_count
                or (
                    kind in ("count_match", "match_mask")
                    and art.features.insn_count <= lhs.features.insn_count
                    and art.features.code_bytes <= lhs.features.code_bytes
                    and art.features.branch_count <= lhs.features.branch_count
                )
            ):
                if args.k2_only:
                    # Preserve K2 PMU-confirmed WIN ranking order ahead of static tie-breakers
                    key = (idx, art.features.insn_count, art.features.code_bytes)
                elif args.objective == "size":
                    key = (art.features.code_bytes, art.features.insn_count, art.features.vec_gpr_xfers)
                elif args.objective == "uops":
                    key = (art.features.vec_gpr_xfers, art.features.insn_count, art.features.code_bytes)
                else:
                    key = (art.features.insn_count, art.features.vec_gpr_xfers, art.features.code_bytes)
                ranked.append((key, cand, art, cmp))

        ranked.sort(key=lambda item: item[0])
        ms_synth = round((_time.perf_counter() - t_synth0) * 1000.0, 2)
        t_prove0 = _time.perf_counter()

        out_dir = Path(args.out) if args.out else None
        if out_dir is not None:
            try:
                out_dir = validate_safe_out_dir(out_dir, [*_suggest_inputs(args), *dependencies])
                _check_directory(out_dir)
            except (ValueError, OSError, RuntimeError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_ERROR
            out_is_nonempty = out_dir.exists() and not (out_dir.is_dir() and not any(out_dir.iterdir()))
            if out_is_nonempty and not args.force:
                print(f"error: output directory already exists and is non-empty (use --force to replace): {out_dir}", file=sys.stderr)
                return 4

        # Stage all bundles, patches, and result.json in a private directory before publishing.
        stage_dir = tmp / "out_stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        verified_winners: list[dict] = []
        verifier_errors: list[str] = []
        counterexamples: list[dict[str, str]] = []

        lhs_novec = None
        for rank_idx, (_, cand, art, cmp) in enumerate(ranked[: args.max_verify]):
            b_rel = f"bundle_{rank_idx:02d}_{cand.name}"
            b_dir = stage_dir / b_rel
            eff_fuel = args.fuel if args.fuel is not None else max(256, args.bytes * 8)
            lhs_ll_used = lhs.ll_path
            lhs_ir_mode = "o3"

            def _run_prove(lhs_ll_arg: str) -> subprocess.CompletedProcess[str]:
                shutil.rmtree(b_dir, ignore_errors=True)
                return subprocess.run(
                    [
                        sys.executable,
                        str(bundle_tool),
                        "--root",
                        str(tc.pulse_equiv_root),
                        "prove-pair",
                        "--a",
                        str(lhs_ll_arg),
                        "pulse_opt_target",
                        "--b",
                        str(art.ll_path),
                        "pulse_opt_target",
                        "--bytes",
                        str(args.bytes),
                        "--fuel",
                        str(eff_fuel),
                        "--footprint",
                        footprint_mode,
                        "--emit-bundle",
                        str(b_dir),
                    ],
                    capture_output=True,
                    text=True,
                    env=prove_subprocess_env(),
                    check=False,
                )

            assert lhs_ll_used is not None
            p_res = _run_prove(lhs_ll_used)
            # If Clang -O3 auto-vectorized a scalar LHS loop with poison shufflevector operands,
            # retry proof against the unvectorized scalar LHS IR (keeping -O3 machine-code metrics).
            if (
                p_res.returncode != 0
                and (
                    "'poison' operands are not supported" in (p_res.stdout + p_res.stderr)
                    or "'undef' operands are not supported" in (p_res.stdout + p_res.stderr)
                )
                and "a.ll" in (p_res.stdout + p_res.stderr)
            ):
                if lhs_novec is None:
                    lhs_novec = compile_kernel(
                        source_path=src_path,
                        fn_name=args.fn,
                        use_site=args.use_site,
                        out_dir=tmp / "lhs_novec",
                        toolchain=tc,
                        include_dirs=inc_dirs,
                        sig="ptr16",
                        wrapper_sym="pulse_opt_target",
                        extra_flags=list(SCALAR_LHS_FLAGS),
                    )
                lhs_ll_used = lhs_novec.ll_path
                lhs_ir_mode = "scalar_no_vectorize"
                assert lhs_ll_used is not None
                p_res = _run_prove(lhs_ll_used)
                if (
                    p_res.returncode != 0
                    and (
                        "'poison' operands are not supported" in (p_res.stdout + p_res.stderr)
                        or "'undef' operands are not supported" in (p_res.stdout + p_res.stderr)
                    )
                    and "a.ll" in (p_res.stdout + p_res.stderr)
                ):
                    clean_ll = _emit_undef_free_lhs_ll(
                        src_path, args.fn, args.use_site, tmp / "lhs_undef_free", tc, include_dirs=inc_dirs
                    )
                    if clean_ll is not None:
                        lhs_ll_used = str(clean_ll)
                        lhs_ir_mode = "scalar_undef_free"
                        p_res = _run_prove(lhs_ll_used)
            if p_res.returncode != 0 or "verdict: Equal (checked)" not in p_res.stdout:
                err_txt = (p_res.stderr or p_res.stdout).strip()
                detail = (p_res.stdout + "\n" + p_res.stderr).strip()
                if "verdict: NotEqual" in detail:
                    counterexamples.append({"candidate": cand.name, "detail": detail})
                    continue
                if "binary not found" in err_txt or "No such file or directory" in err_txt or p_res.returncode not in (0, 1):
                    lines = [ln.strip() for ln in err_txt.splitlines() if ln.strip()]
                    if any("proof: 0 steps" in ln or "solver exit 20" in ln for ln in lines):
                        summary = " | ".join(
                            ln for ln in lines if ("solver exit" in ln or "proof:" in ln or "verdict:" in ln)
                        )
                    else:
                        summary = lines[-1] if lines else f"exit={p_res.returncode}"
                    verifier_errors.append(f"{cand.name}: {summary}")
                continue

            # Immediately self-verify solver-free replay before accepting.
            r_res = subprocess.run(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "replay-pair",
                    "--bundle",
                    str(b_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
                err_txt = (r_res.stderr or r_res.stdout).strip()
                verifier_errors.append(f"{cand.name} replay: {err_txt.splitlines()[-1] if err_txt else f'exit={r_res.returncode}'}")
                shutil.rmtree(b_dir, ignore_errors=True)
                continue

            from .assurance import verify_original_lhs_binding

            try:
                assert art.ll_path is not None
                _check_proof_bundle(b_dir, Path(lhs_ll_used), Path(art.ll_path), "pulse_opt_target",
                                    "pulse_opt_target", args.bytes, footprint_mode)
            except (ValueError, OSError) as exc:
                verifier_errors.append(f"{cand.name} binding: {exc}")
                shutil.rmtree(b_dir, ignore_errors=True)
                continue
            lhs_binding = verify_original_lhs_binding(
                b_dir, Path(lhs_ll_used), role="a", fn_name=args.fn, source_path=Path(args.source)
            )

            if lhs_ir_mode != "o3":
                (b_dir / "lhs_ir_mode.json").write_text(json.dumps({"lhs_ir_mode": lhs_ir_mode}) + "\n", encoding="utf-8")
            patch_rel = f"candidate_{rank_idx:02d}_{cand.name}.h"
            (stage_dir / patch_rel).write_text(cand.c_code, encoding="utf-8")

            verified_winners.append(
                {
                    "name": cand.name,
                    "template": cand.template,
                    "reduction": cand.reduction,
                    "lhs_origin": "original_function",
                    "lhs_binding": lhs_binding,
                    "features": art.to_dict(include_paths=False)["features"],
                    "comparison": cmp,
                    "bundle_dir": str(out_dir / b_rel) if out_dir else None,
                    "patch_file": str(out_dir / patch_rel) if out_dir else None,
                    "proof_verdict": (
                        "Equal (checked+replayed)"
                        if lhs_ir_mode == "o3"
                        else (
                            "Equal (checked+replayed, lhs=undef-free-ir)"
                            if lhs_ir_mode == "scalar_undef_free"
                            else "Equal (checked+replayed, lhs=-fno-vectorize)"
                        )
                    ),
                    "lhs_ir_mode": lhs_ir_mode,
                }
            )

        # Compute Pareto frontier over PROVED & REPLAYED winners (never prune before verification).
        if args.objective == "pareto" and verified_winners:
            p_in = [
                (
                    (
                        w["features"]["insn_count"],
                        w["features"]["vec_gpr_xfers"],
                        w["features"]["code_bytes"],
                    ),
                    w,
                )
                for w in verified_winners
            ]
            verified_winners = [payload for _, payload in pareto_frontier(p_in)]

        cbmc_harness_rel: str | None = None
        if getattr(args, "emit_cbmc_harness", False) and verified_winners:
            cbmc_harness_rel = "caller_cbmc_harness.c"
            (stage_dir / cbmc_harness_rel).write_text(
                render_caller_cbmc_harness(
                    fn_name=args.fn,
                    width_bytes=args.bytes,
                    kind=kind,
                    hit_set=hit_set,
                ),
                encoding="utf-8",
            )

        caller_checklist = (
            build_caller_checklist(
                fn_name=args.fn,
                width_bytes=args.bytes,
                kind=kind,
                evidence=args.evidence,
                cbmc_harness_rel=cbmc_harness_rel if out_dir else None,
            )
            if verified_winners
            else None
        )

        ms_prove = round((_time.perf_counter() - t_prove0) * 1000.0, 2)
        ms_total = round((_time.perf_counter() - t_all0) * 1000.0, 2)
        verifier_hints: list[str] = []
        if any("footprint contract violated: lhs-implied" in e for e in verifier_errors):
            verifier_hints.append(
                "LHS appears to contain early returns or conditional loads not covered by lhs-implied footprint; "
                f"if every caller guarantees a {args.bytes}-byte initialized readable buffer, re-run with "
                "--evidence user-asserted (or prove the precondition with --evidence pal-derived --pgs-cert <path>)."
            )
        lrat_hint = _lrat_solver_hint(verifier_errors)
        if not verified_winners and lrat_hint:
            verifier_hints.append(lrat_hint)

        result = {
            "schema": RESULT_SCHEMA,
            "compiler": str(tc.clang),
            "target_triple": tc.target_triple(),
            "cpu": tc.cpu,
            "objective": args.objective,
            "k2_only": args.k2_only,
            "source": str(src_path),
            "fn": args.fn,
            "use_site": args.use_site,
            "n_bytes": args.bytes,
            "evidence": args.evidence,
            "footprint_mode": footprint_mode,
            "timings_ms": {
                "compile_lhs": ms_lhs,
                "probe": ms_probe,
                "synth_compile": ms_synth,
                "prove_and_replay": ms_prove,
                "total": ms_total,
            },
            "assurance": (
                make_assurance(
                    "certificate_checked",
                    f"fixed_width_{args.bytes}B_kernel({tc.target_triple()}, cpu={tc.cpu})",
                    [f"evidence={args.evidence}", f"footprint_mode={footprint_mode}"]
                    + (
                        ["lhs_ir_mode=scalar_no_vectorize (proved against -fno-vectorize -fno-slp-vectorize LHS IR)"]
                        if any(w.get("lhs_ir_mode") == "scalar_no_vectorize" for w in verified_winners)
                        else []
                    ),
                )
                if verified_winners
                else None
            ),
            "pal_contract": pal_contract.to_dict() if pal_contract else None,
            "assumption_notice": (
                f"Proved under LHS-implied load footprint and {args.bytes}-byte initialized input contract (R0)."
                if args.evidence == "lhs-implied"
                else (
                    f"Proved under PAL-DERIVED PGS v3 certificate ({pal_contract.cert_sha256[:12]}..., "
                    f"{pal_contract.read_window_bytes}B window) and {args.bytes}-byte initialized input contract (R0)."
                    if pal_contract is not None
                    else f"Proved under USER-ASSERTED {args.bytes}-byte initialized read window assumption (R0)."
                )
            ),
            "semantics_kind": kind,
            "hit_set_size": len(hit_set),
            "hit_set_class": hit_set_class,
            "lhs_features": lhs.to_dict(include_paths=False)["features"],
            "generated_candidates": len(raw_cands),
            "skipped_backend_undo": skipped_backend_undo,
            "verifier_errors": verifier_errors,
            "counterexamples": counterexamples,
            "verifier_hints": verifier_hints,
            "verified_candidates": verified_winners,
            "caller_guidance": (
                "For callers that advance 1 byte at a time on hit (e.g. short strings of 1-16B), "
                "an `any_*` kernel can regress end-to-end throughput; synthesize a position-returning "
                "kernel with `--reduction first` instead and verify with `pulse-opt bench-caller`."
                if (verified_winners and kind in ("any_true", "all_false"))
                else None
            ),
            "caller_checklist": caller_checklist,
        }

        if out_dir is not None:
            # Write repository-portable relative paths into on-disk result.json (never leak host/home paths).
            disk_winners = []
            for w in verified_winners:
                dw = dict(w)
                if isinstance(dw.get("bundle_dir"), str):
                    dw["bundle_dir"] = os.path.relpath(Path(dw["bundle_dir"]), out_dir)
                if isinstance(dw.get("patch_file"), str):
                    dw["patch_file"] = os.path.relpath(Path(dw["patch_file"]), out_dir)
                disk_winners.append(dw)
            disk_pal = None
            raw_pal = result.get("pal_contract")
            if isinstance(raw_pal, dict):
                disk_pal = dict(raw_pal)
                for pkey in ("cert_path", "source_path"):
                    pval = disk_pal.get(pkey)
                    if isinstance(pval, str) and pval:
                        disk_pal[pkey] = os.path.relpath(Path(pval), out_dir)
            disk_result = {
                **result,
                "compiler": tc.clang.name,
                "source": os.path.relpath(src_path, out_dir),
                "pal_contract": disk_pal,
                "verified_candidates": disk_winners,
            }
            (stage_dir / "result.json").write_text(json.dumps(disk_result, indent=2) + "\n", encoding="utf-8")
            try:
                _publish_directory(stage_dir, out_dir, args.force, lambda: verify_inputs(snapshot), allow_empty=True)
            except (ValueError, OSError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_ERROR

    if hasattr(args, "_capture_result") and isinstance(args._capture_result, list):
        args._capture_result.append(result)
        if args.json:
            return 0 if verified_winners else 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Target: {args.fn} (use_site={args.use_site}, cpu={tc.cpu}, target={tc.target_triple()}, "
            f"kind={kind}, |S|={len(hit_set)})"
        )
        print(f"Contract: {result['assumption_notice']}")
        lf = result["lhs_features"]
        print(
            f"LHS: insns={lf['insn_count']} vec_gpr_xfers={lf['vec_gpr_xfers']} code_bytes={lf['code_bytes']} "
            f"(generated={len(raw_cands)}, backend_undo_skipped={skipped_backend_undo})"
        )
        for example in counterexamples:
            print(f"Counterexample for {example['candidate']}: {example['detail']}")
        if not verified_winners:
            if verifier_errors:
                print(
                    f"Result: 0 verified candidates due to verifier error(s): {verifier_errors[0]}",
                    file=sys.stderr,
                )
                for h in verifier_hints:
                    print(f"hint: {h}", file=sys.stderr)
            else:
                print("Result: no strictly improving verified candidates found.")
        else:
            for w in verified_winners:
                wf = w["features"]
                wc = w["comparison"]
                print(
                    f"  VERIFIED {w['name']}: insns={wf['insn_count']} ({wc['insn_delta']:+d}) "
                    f"vec_gpr_xfers={wf['vec_gpr_xfers']} ({wc['vec_gpr_xfer_delta']:+d}) "
                    f"code_bytes={wf['code_bytes']} ({wc['code_bytes_delta']:+d}) [{w['proof_verdict']}]"
                )
            if kind in ("any_true", "all_false"):
                print(
                    "  Note: for callers that advance 1 byte at a time on hit (e.g. short strings of 1-16B), "
                    "an `any_*` kernel can regress end-to-end throughput; consider `--reduction first` "
                    "(position-returning) and verify end-to-end with `pulse-opt bench-caller`."
                )
            if caller_checklist is not None:
                print(f"  Proved scope : {caller_checklist['proved_scope']}")
                print("  Caller checks:")
                for item in caller_checklist["caller_obligations"]:
                    print(f"    - {item}")
                print(f"  Caller bench : {caller_checklist['bench_caller_cmd']}")
                if cbmc_harness_rel and out_dir is not None:
                    print(f"  CBMC harness : {out_dir / cbmc_harness_rel}")
                    print(f"  CBMC verify  : {caller_checklist['cbmc_cmd']}")
    if not verified_winners:
        return 2
    if getattr(args, "fail_on_improvement", False) and verified_winners:
        return 10
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    sweep_list: list[int] | None = None
    if getattr(args, "sweep_runs", None) is not None:
        try:
            raw_tokens = args.sweep_runs.split(",")
            if not raw_tokens or any(not tok.strip() for tok in raw_tokens):
                raise ValueError("empty token in --sweep-runs (expected comma-separated integers like 0,16,4096)")
            sweep_list = [int(tok.strip()) for tok in raw_tokens]
        except ValueError as exc:
            print(f"error: invalid --sweep-runs value: {exc}", file=sys.stderr)
            return 4
    try:
        perf = confirm_bench_dir(
            out_dir=Path(args.dir).resolve(),
            tc=tc,
            blocks=args.blocks,
            lengths=args.len if args.len else [4096],
            confirm=args.confirm,
            sweep_runs=sweep_list,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(perf, indent=2))
        return 0
    print(f"Benchmark ({perf['cpu']}): {perf['fn']} (use_site={perf['use_site']}, blocks={perf['blocks']})")
    for c in perf["candidates"]:
        print(f"  Candidate: {c['name']}")
        for sc in c["scenarios"]:
            if sc["status"] == "INCONCLUSIVE":
                print(
                    f"    len={sc['len']} {sc['pattern']}: INCONCLUSIVE "
                    f"(canary_drop={sc['drop_rate']*100:.1f}%: host CPU noisy/throttled; "
                    "re-run under lower load or higher --blocks)"
                )
            else:
                print(
                    f"    len={sc['len']} {sc['pattern']}: {sc['speedup_pct']:+.2f}% "
                    f"[{sc['ci95_lo_pct']:+.2f}%, {sc['ci95_hi_pct']:+.2f}%] "
                    f"(canary_drop={sc['drop_rate']*100:.1f}%) [{sc['status']}]"
                )
        if c.get("sweep_results"):
            print("    Run-length sweep (hit position):")
            for sw in c["sweep_results"]:
                if sw["status"] == "INCONCLUSIVE":
                    print(
                        f"      run={sw['run_len']:>5d} B: INCONCLUSIVE "
                        f"(canary_drop={sw['drop_rate']*100:.1f}%: host CPU noisy/throttled)"
                    )
                else:
                    print(
                        f"      run={sw['run_len']:>5d} B: {sw['speedup_pct']:+.2f}% "
                        f"[{sw['ci95_lo_pct']:+.2f}%, {sw['ci95_hi_pct']:+.2f}%] [{sw['status']}]"
                    )
            be = c.get("break_even_run_bytes")
            print(
                f"    Tested break-even run length: "
                f"{f'>= {be} bytes (all tested runs >= {be} B are WIN)' if be is not None else 'none (no consistent WIN)'}"
            )
    print(
        '  Note: single-kernel bench is a microbenchmark; confirm end-to-end gain on real inputs with '
        '\'pulse-opt bench-caller --cmd-old "<old>" --cmd-new "<new>" --runs 15\'.'
    )
    return 0


def cmd_emit_suite(args: argparse.Namespace) -> int:
    fns = [f.strip() for f in args.fns.split(",") if f.strip()] if args.fns else None
    try:
        cfg = emit_pequiv_suite(
            source_path=Path(args.source),
            fn_names=fns,
            all_fns=args.all_fns,
            fn_regex=args.fn_regex,
            scalar_macro=args.scalar_macro,
            bytes_width=args.bytes,
            suite_name=args.suite_name,
            base_dir=Path(args.base_dir) if args.base_dir else None,
            target_os=args.target_os,
            include_cross_arch=not args.no_cross_arch,
            out_path=Path(args.out) if args.out else None,
            merge_path=Path(args.merge) if args.merge else None,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    dest = args.out or args.merge
    if args.json or not dest:
        print(json.dumps(cfg, indent=2))
    else:
        verb = "merged into" if args.merge and not args.out else "wrote"
        print(
            f"pulse-opt emit-suite: {verb} {dest} "
            f"(suite={cfg['suite']}, builds={len(cfg['builds'])}, checks={len(cfg['checks'])})"
        )
    return 0


def cmd_extract_kernel(args: argparse.Namespace) -> int:
    try:
        res = extract_standalone_kernel(
            source_path=Path(args.source),
            fn_name=args.fn,
            out_path=Path(args.out) if args.out else None,
            strip_pal=not args.no_strip_pal,
            fixed_width=args.fixed_width,
            start_arg=args.start_arg,
            force=args.force,
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    elif args.out:
        helpers_note = f", helpers={res['helpers_included']}" if res["helpers_included"] else ""
        wrap_note = f", wrapper={res['wrapper_fn']}" if res["wrapper_fn"] else ""
        print(f"pulse-opt extract-kernel: wrote {args.out} (fn={res['fn']}{helpers_note}{wrap_note})")
    else:
        print(res["code"], end="")
    return 0


def cmd_emit_kernel(args: argparse.Namespace) -> int:
    try:
        res = emit_multibackend_kernel(
            source_path=Path(args.source),
            fn_name=args.fn,
            out_fn_name=args.out_fn,
            width_bytes=args.bytes,
            reduction=args.reduction,
            use_site=args.use_site,
            evidence=args.evidence,
            neon_cpu=args.neon_cpu,
            x86_cpu=args.x86_cpu,
            neon_macro=args.neon_macro,
            sse2_macro=args.sse2_macro,
            scalar_macro=args.scalar_macro,
            include_dirs=[Path(p) for p in args.include],
            out_path=Path(args.out) if args.out else None,
            merge_suite_path=Path(args.merge_suite) if args.merge_suite else None,
            force=args.force,
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    except (RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        n_s = res["neon"]
        x_s = res["x86"]
        print(
            f"pulse-opt emit-kernel: `{res['out_fn']}` (kind={res['kind']}, width={res['width_bytes']}B, |S|={res['hit_set_size']})"
        )
        print(f"  ARM64 ({n_s['cpu']}): {n_s['name']} ({n_s['lhs_insn_count']}->{n_s['insn_count']} insns) [{n_s['proof_verdict']}]")
        print(f"  x86-64 ({x_s['cpu']}): {x_s['name']} ({x_s['lhs_insn_count']}->{x_s['insn_count']} insns) [{x_s['proof_verdict']}]")
        if res["out_path"]:
            print(f"  header      : {res['out_path']}")
        if res["merged_suite"]:
            ms = res["merged_suite"]
            print(f"  pequiv suite: merged into {ms['path']} (builds={ms['total_builds']}, checks={ms['total_checks']})")
        if not res["out_path"]:
            print()
            print(res["code"], end="")
        print()
        print(res["pal_caller_snippet"])
    return 0


def cmd_prove_span_multiloop(args: argparse.Namespace) -> int:
    from .span_multiloop import prove_multiloop_span_from_hit_set

    try:
        out = validate_safe_out_dir(args.out, [])
        hits = {int(token, 0) for token in args.hit_bytes.split(",")}
        if not all(0 <= byte <= 255 for byte in hits):
            raise ValueError("hit bytes must be in 0..255")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    tc = load_toolchain()
    try:
        result = prove_multiloop_span_from_hit_set(hits, args.reduction, args.bytes, tc, out, cpu=tc.cpu,
                                                    opt_level=args.opt_level, verify_naive_bridge=args.verify_naive_bridge)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, indent=2))
    return 0 if result["full_length_verified"] else EXIT_UNPROVED


def cmd_suggest_span(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    pal_meta: dict | None = None
    if args.pgs_cert:
        try:
            pp_sha = _preprocessed_source_hash(Path(args.source).resolve(), inc_dirs, [], tc)
            if pp_sha is None:
                raise PalContractError("cannot preprocess certified source")
            contract = load_pal_contract(
                cert_path=Path(args.pgs_cert),
                source_path=Path(args.source),
                fn_name=args.fn,
                required_window_bytes=0,
                key_file=Path(args.pgs_key_file) if args.pgs_key_file is not None else None,
                expected_abi_flags=[],
                expected_pp_sha256=pp_sha,
            )
            if not contract.has_param_len_read(ptr_param=0, len_param=1, elem_size=1):
                raise PalContractError(
                    f"PGS certificate does not certify a readable (ptr_param=0, len_param=1, elem_size=1) span region for {args.fn}"
                )
            pal_meta = contract.to_dict()
        except PalContractError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 4
    try:
        result = suggest_span_loop(
            source_path=Path(args.source),
            fn_name=args.fn,
            tc=tc,
            out_dir=Path(args.out) if args.out else None,
            include_dirs=inc_dirs,
            max_verify=args.max_verify,
            force=args.force,
            width_bytes=args.bytes,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    result["width_bytes"] = args.bytes
    result["cpu"] = tc.cpu
    result["arch"] = tc.arch
    if pal_meta is not None:
        result["pal_contract"] = pal_meta
    v_errs = result.get("verifier_errors") or []
    if args.json:
        print(json.dumps(result, indent=2))
        return 0 if result["verified_candidates"] else 2
    print(f"Span Target: {args.fn} (cpu={tc.cpu}, width={args.bytes}B, |S|={result['hit_set_size']})")
    if not result["verified_candidates"]:
        if v_errs:
            summary = "; ".join(f"{e['candidate']} ({e['stage']}): {e['detail']}" for e in v_errs[:3])
            print(f"Result: 0 verified candidates due to verifier error(s): {summary}")
            return 2
        print("Result: no verified arbitrary-length SIMD candidates found.")
        return 2
    else:
        for w in result["verified_candidates"]:
            print(f"  VERIFIED {w['name']}: [{w['proof_verdict']}]")
        if any(w.get("proof_mode") == "two_step_span_bridge" for w in result["verified_candidates"]):
            print(SPAN_BRIDGE_ASSUMPTION)
    return 0


def _copy_span_file(source: Path, dest: Path) -> None:
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as reader:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"irregular span file: {source}")
        with dest.open("xb") as writer:
            shutil.copyfileobj(reader, writer)


def _snapshot_span(source: Path, dest: Path) -> None:
    if source.is_symlink():
        raise ValueError(f"symlink span bundle: {source}")
    dest.mkdir()
    for entry in source.iterdir():
        if entry.name in {"manifest.json", "a.ll", "b.ll", "cert.fst"} or (
            entry.name.startswith("obl") and entry.name.endswith(".lrat")
        ):
            _copy_span_file(entry, dest / entry.name)


def cmd_replay_span(args: argparse.Namespace) -> int:
    pe_root = resolve_pulse_equiv_root()
    tool = pe_root / "tools" / "pequiv-bundle.py"
    if not tool.is_file():
        print(f"error: pequiv-bundle.py not found at {tool}", file=sys.stderr)
        return 4
    env_ns = dict(os.environ)
    env_ns["PATH"] = "/usr/bin:/bin"
    source = Path(args.bundle).absolute()
    try:
        with tempfile.TemporaryDirectory(prefix="popt-span-") as td:
            span = Path(td) / source.name
            _snapshot_span(source, span)
            result = source.parent / "result.json"
            if result.exists() or result.is_symlink():
                _copy_span_file(result, span.parent / "result.json")
            bundles = [span]
            bridge = find_span_bridge(span)
            if bridge:
                lhs, binding = bridge
                _snapshot_span(source.parent / lhs.name, lhs)
                verify_span_bridge_binding(lhs, span, binding)
                bundles.insert(0, lhs)
            else:
                print("Scope: standalone span bundle only. Link to the original one-loop function not verified.", flush=True)
            for bundle in bundles:
                res = subprocess.run(
                    [sys.executable, str(tool), "--root", str(pe_root), "replay-span", "--bundle", str(bundle)],
                    env=env_ns, stdout=subprocess.PIPE, text=True, check=False,
                )
                print(res.stdout, end="")
                if res.returncode:
                    return res.returncode
                if "verdict: Equal (replayed, len < 2^63)" not in res.stdout:
                    print("error: span replay did not confirm Equal", file=sys.stderr)
                    return 2
    except (OSError, ValueError, TypeError, ToolchainError) as exc:
        print(f"error: span replay failed: {exc}", file=sys.stderr)
        return 4
    if bridge:
        print("Both span bundles replayed and bridge binding verified.")
        print(SPAN_BRIDGE_ASSUMPTION)
    return 0


def _precheck_bundle_out(out_arg: str | None, force: bool) -> Path | None:
    if not out_arg:
        return None
    raw = Path(out_arg)
    _check_no_symlinks_in_path(raw)
    if raw.exists() and not force:
        raise ValueError(f"bundle output path already exists (pass --force to overwrite): {raw}")
    return raw


def cmd_egraph(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    try:
        out_raw = _precheck_bundle_out(args.out, args.force)
        if out_raw is not None:
            validate_safe_out_dir(out_raw, _suggest_inputs(args))
        expr = parse_expr(args.expr)
        params = sorted(expr_vars(expr))
        var_map = validate_params(params)
        internal_params = [var_map[p] for p in params]
        eg = EGraph(width=args.width)
        root = eg.add_expr(expr)
        preconds = list(getattr(args, "precond", None) or [])
        norm_preconds = {" ".join(c.split()) for c in preconds}
        k2_applied = 0
        rw_rules: list[tuple] = []
        if getattr(args, "k2_store", None):
            for r in load_rewrite_rules(Path(args.k2_store), require_exists=True):
                if r.width != args.width:
                    continue
                r_pre = {" ".join(c.split()) for c in r.preconds}
                # Allow unconditional rules OR conditional rules whose preconditions are satisfied by --precond
                if r_pre and not r_pre.issubset(norm_preconds):
                    continue
                lhs_p, rhs_p = parse_expr(r.lhs_expr), parse_expr(r.rhs_expr)
                if expr_vars(rhs_p).issubset(expr_vars(lhs_p)):
                    # Conditional rules require identity variable binding so `x <= 255` never binds onto `x + 1`
                    rw_rules.append((lhs_p, rhs_p, bool(r_pre)))
            if rw_rules:
                k2_applied = eg.apply_proved_rules(rw_rules)
        iters = eg.saturate(max_iters=args.max_iters)
        if rw_rules:
            k2_applied += eg.apply_proved_rules(rw_rules)
        cost, best = eg.extract_best(root)
        lhs_c = expr.to_c(width=args.width)
        rhs_c = best.to_c(width=args.width)
        lhs_c_int = expr.to_c(width=args.width, var_map=var_map)
        rhs_c_int = best.to_c(width=args.width, var_map=var_map)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4

    if preconds:
        try:
            st, _dig = _prove_conditional_expr_pair(
                expr, best, params, args.width, preconds, tc, bundle_out=out_raw, force=args.force
            )
            verified = st == "equal"
            verdict = "Equal (checked+replayed, precond-guarded)" if verified else f"Failed ({st})"
            published = out_raw if (verified and out_raw is not None) else None
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 4
    else:
        verified, verdict, published = prove_expr_pair(
            lhs_c_int,
            rhs_c_int,
            internal_params,
            tc,
            width=args.width,
            out_dir=out_raw,
            force=args.force,
        )

    # Check whether clang -O3 already lowers LHS and RHS to identical machine code (Backend-Undo)
    backend_undo: bool | None = None
    insn_delta: int | None = None
    bytes_delta: int | None = None
    try:
        from .ir_pipeline import _extract_machine_fingerprint

        ctype = "uint64_t" if args.width == 64 else "uint32_t"
        sig_c = ", ".join(f"{ctype} {p}" for p in internal_params)
        helpers_c = f"#include <stdint.h>\n{C_BV_HELPERS}"
        with tempfile.TemporaryDirectory(prefix="popt-eg-bu-") as bu_tmp:
            bp = Path(bu_tmp)
            for tag, body in (("lhs", lhs_c_int), ("rhs", rhs_c_int)):
                (bp / f"{tag}.c").write_text(f"{helpers_c}{ctype} popt_eg_fn({sig_c}) {{ return {body}; }}\n", encoding="utf-8")
                subprocess.run(tc.clang_base_flags() + ["-c", str(bp / f"{tag}.c"), "-o", str(bp / f"{tag}.o")], check=True, timeout=20)
            _, f_lhs, fp_lhs = _extract_machine_fingerprint(tc.objdump, bp / "lhs.o", "popt_eg_fn")
            _, f_rhs, fp_rhs = _extract_machine_fingerprint(tc.objdump, bp / "rhs.o", "popt_eg_fn")
            backend_undo = fp_lhs == fp_rhs
            insn_delta = f_rhs.insn_count - f_lhs.insn_count
            bytes_delta = f_rhs.code_bytes - f_lhs.code_bytes
    except Exception:
        pass

    payload = {
        "schema": "popt-egraph-v1",
        "width": args.width,
        "params": params,
        "preconds": preconds,
        "lhs_c": lhs_c,
        "rhs_c": rhs_c,
        "extracted_cost": cost,
        "saturation_iters": iters,
        "k2_rules_applied": k2_applied,
        "eclasses": len(eg.classes),
        "backend_undo": backend_undo,
        "insn_delta": insn_delta,
        "code_bytes_delta": bytes_delta,
        "verified": verified,
        "verdict": verdict,
        "bundle_dir": str(published) if published else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"E-Graph (width={args.width}, iters={iters}, eclasses={len(eg.classes)}):")
        print(f"  LHS: {lhs_c}")
        print(f"  RHS: {rhs_c} (cost={cost})")
        print(f"  Verdict: {verdict}")
    return 0 if verified else 2


def cmd_cegis(args: argparse.Namespace) -> int:
    import shlex

    tc = load_toolchain(cpu_override=args.cpu)
    try:
        out_raw = _precheck_bundle_out(args.out, args.force)
        params = [p.strip() for p in args.params.split(",") if p.strip()]
        if args.adapter == "builtin":
            pkg_parent = str(Path(__file__).resolve().parent.parent)
            gen_cmd = [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, {pkg_parent!r}); from pulse_opt.cegis_adapter import main; raise SystemExit(main())",
            ]
        elif args.generator:
            gen_cmd = shlex.split(args.generator)
        else:
            raise ValueError("either --generator <cmd> or --adapter builtin is required")
        if not gen_cmd:
            raise ValueError("generator command cannot be empty")
        res = run_cegis_loop(
            lhs_expr=args.expr,
            params=params,
            generator_cmd=gen_cmd,
            tc=tc,
            out_dir=out_raw,
            force=args.force,
            max_rounds=args.max_rounds,
            width=args.width,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4

    payload = {
        "schema": "popt-cegis-v1",
        "width": args.width,
        "verified": res.verified,
        "rounds": res.rounds,
        "counterexamples": res.counterexamples,
        "winning_expr": res.winning_expr,
        "bundle_dir": res.bundle_dir,
        "verdict": res.verdict,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"CEGIS (width={args.width}, rounds={res.rounds}, cex={len(res.counterexamples)}): {res.verdict}")
        if res.winning_expr:
            print(f"  Winner: {res.winning_expr}")
    return 0 if res.verified else 2


def cmd_k2_learn(args: argparse.Namespace) -> int:
    res_path = Path(args.dir) / "result.json" if Path(args.dir).is_dir() else Path(args.dir)
    try:
        added = learn_rules_from_result(res_path, Path(args.store))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps({"learned": [r.to_dict() for r in added]}, indent=2))
    else:
        print(f"K2 store updated ({args.store}): learned {len(added)} rule(s)")
        for r in added:
            print(f"  + {r.rule_id} (origin={r.origin_fn}, insn_delta={r.avg_insn_delta:+d})")
    return 0


def cmd_hybrid(args: argparse.Namespace) -> int:
    from .hybrid_opt import select_hybrid_thresholds, synthesize_hybrid_dispatch_c, verify_hybrid_dispatch

    try:
        hits = {int(b, 0) for b in args.hit_set.split(",")}
        params = dict(t_small=args.t_small, t_large=args.t_large, k_large=args.k_large)
        if args.tune:
            tc = load_toolchain(cpu_override=args.cpu)
            report = select_hybrid_thresholds(hits, args.reduction, tc, args.tune)
            print(json.dumps(report))
            return 0 if report["status"] == "selected" else 1
        if args.verify:
            tc = load_toolchain(cpu_override=args.cpu)
            report = verify_hybrid_dispatch(hits, args.reduction, tc, args.verify, cpu=tc.cpu, **params)
            print(json.dumps(report))
            return 0 if report["fixed_lengths_verified"] else 1
        print(synthesize_hybrid_dispatch_c(hits, args.reduction, cpu=args.cpu or "apple-m5", **params))
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


def cmd_build(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    cmd = list(args.compiler_cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("error: pulse-opt build requires a compiler command after '--'", file=sys.stderr)
        return 4
    try:
        if args.emit_pgs_derived_cert is not None and args.evidence != "pal-derived":
            raise ValueError("--emit-pgs-derived-cert requires --evidence pal-derived")
        queries = {"-dumpmachine", "-dumpversion", "-dumpfullversion", "--version", "-print-search-dirs",
                   "-print-resource-dir"}
        emits_stdout = any(t.startswith(("@", "-print-file-name=", "-print-prog-name=")) or t in queries
                           or t in ("-E", "-M", "-MM", "-o-", "-MF-") or
                           (t in ("-o", "-MF") and cmd[i + 1:i + 2] == ["-"]) for i, t in enumerate(cmd))
        if args.json and emits_stdout:
            raise ValueError("--json conflicts with compiler stdout")
        summary = sys.stderr if emits_stdout or "-fsyntax-only" in cmd else sys.stdout
        budget_sec = parse_duration(args.budget)
        rc, report = run_build_driver(
            compiler_cmd=cmd,
            tc=tc,
            budget_sec=budget_sec,
            cached_only=args.cached_only,
            require_proof=args.require_proof,
            require_perf=args.require_perf,
            perf_select=args.perf_select,
            perf_policy=args.perf_policy,
            allow_cpp_extern_c=args.allow_cpp_extern_c,
            validate_tu=args.validate_tu,
            objective=args.objective,
            evidence="assume-window" if args.evidence == "user-asserted" else args.evidence,
            width_bytes=args.bytes,
            pgs_cert=Path(args.pgs_cert) if args.pgs_cert else None,
            pgs_key_file=Path(args.pgs_key_file) if args.pgs_key_file is not None else None,
            emit_pgs_derived_cert_path=Path(args.emit_pgs_derived_cert) if args.emit_pgs_derived_cert else None,
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            profile_path=Path(args.profile) if args.profile else None,
            target_specs=args.target_fn,
            report_path=Path(args.report) if args.report else None,
            passthrough_io=not args.json,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"pulse-opt build (cpu={report['cpu']}, evidence={report['evidence']}, "
            f"budget={report['budget_sec']}s, cached_only={report['cached_only']}, "
            f"rc={rc}, elapsed={report['elapsed_sec']}s)", file=summary
        )
        if report.get("assumption_notice"):
            print(f"  [ASSUMPTION] {report['assumption_notice']}", file=summary)
        for d in report["decisions"]:
            reason_suffix = f" ({d['reason']})" if d.get("reason") else ""
            print(f"  {d['fn_name']}: {d['status']} cand={d['candidate']} insns={d['insn_delta']:+d} bytes={d['bytes_delta']:+d}{reason_suffix}", file=summary)
    return rc


def cmd_refine(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    try:
        out_raw = _precheck_bundle_out(args.out, args.force)
        if out_raw is not None:
            inputs = [Path(args.a[0]), Path(args.b[0])]
            for path in inputs.copy():
                if path.resolve().suffix == ".c":
                    inputs.extend(c_dependencies(path.resolve(), tc))
            validate_safe_out_dir(out_raw, inputs)
        a_path = Path(args.a[0]).resolve()
        a_fn = validate_c_identifier(args.a[1], "lhs_fn")
        b_path = Path(args.b[0]).resolve()
        b_fn = validate_c_identifier(args.b[1], "rhs_fn")
        if not a_path.is_file() or not b_path.is_file():
            raise ValueError("input file not found")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4

    with tempfile.TemporaryDirectory(prefix="popt-r1-") as tmp_str:
        tmp = Path(tmp_str)
        try:
            if a_path.suffix == ".c":
                a_ll = tmp / "a.ll"
                compile_c_to_ll_for_r1(a_path, a_ll, tc)
            else:
                a_ll = a_path
            if b_path.suffix == ".c":
                b_ll = tmp / "b.ll"
                compile_c_to_ll_for_r1(b_path, b_ll, tc)
            else:
                b_ll = b_path

            res = prove_r1_refinement(
                a_ll,
                a_fn,
                b_ll,
                b_fn,
                out_dir=out_raw,
                force=args.force,
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 4

    payload = {
        "schema": "popt-r1-result-v1",
        "lhs_fn": a_fn,
        "rhs_fn": b_fn,
        "refined": res.refined,
        "verdict": res.verdict,
        "counterexample": res.counterexample,
        "smt2_sha256": res.smt2_sha256,
        "cert_dir": res.cert_dir,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"R1 Refinement ({a_fn} <= {b_fn}): {res.verdict}")
        if res.counterexample:
            print(f"  Counterexample ({res.counterexample['violation']}): args={res.counterexample['args']}")
    if res.refined:
        return 0
    return 4 if res.verdict.startswith("Refused") else 2


def cmd_suggest_transform(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    try:
        out_raw = _precheck_bundle_out(args.out, args.force)
        res = suggest_transform(
            source_path=Path(args.source),
            fn_name=args.fn,
            width_bytes=args.bytes,
            tc=tc,
            include_dirs=inc_dirs,
            out_dir=out_raw,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"suggest-transform ({args.fn}, {args.bytes}B, cpu={tc.cpu}): {len(res['verified_candidates'])} winner(s)")
        print(f"  Contract: {res.get('contract')}")
        for c in res["verified_candidates"]:
            print(f"  + {c['name']}: insns={c['features']['insn_count']} bytes={c['features']['code_bytes']} [{c['proof_verdict']}]")
        v_errs = res.get("verifier_errors") or []
        if v_errs and not res["verified_candidates"]:
            print(f"  verifier error(s): {v_errs[0]}", file=sys.stderr)
            lrat_hint = _lrat_solver_hint(v_errs)
            if lrat_hint:
                print(f"hint: {lrat_hint}", file=sys.stderr)
    return 0 if res["verified_candidates"] else 2


def cmd_setup_checkers(args: argparse.Namespace) -> int:
    try:
        info = setup_checkers(
            dest_dir=Path(args.dir) if args.dir else None,
            archive_path=Path(args.archive) if args.archive else None,
            url=args.url,
            expected_sha256=args.sha256,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"pulse-opt setup-checkers ({info['status']}, version={info['version']})")
        print(f"  root        : {info['root']}")
        print(f"  pequiv      : {info['pequiv']}")
        print(f"  pair-checker: {info['pair_checker'] or 'MISSING (required for F* LRAT prove & replay)'}")
        print(f"  span-checker: {info['span_checker'] or 'MISSING (required for Span replay)'}")
        if not info.get("replay_ready"):
            print(
                "error: downloaded PulseEquiv release archive does not bundle pair-checker/span-checker; "
                "build them from https://github.com/t-k/pulse-equiv and set PULSE_EQUIV_ROOT.",
                file=sys.stderr,
            )
    return 0 if (info.get("replay_ready") or args.allow_partial) else 2


def cmd_reprove(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    try:
        res = reprove_bundle(
            bundle_dir=Path(args.bundle),
            out_dir=Path(args.out),
            tc=tc,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"pulse-opt reprove ({res['bundle_schema']}, replayed={res['replayed']})")
        print(f"  output: {res['output_bundle']}")
        print(f"  digest: {res['old_bundle_digest']} -> {res['new_bundle_digest']}")
    return 0


def cmd_k2_prove_rule(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    params = [p.strip() for p in args.params.split(",") if p.strip()]
    try:
        rule = prove_and_store_rewrite_rule(
            lhs_str=args.lhs,
            rhs_str=args.rhs,
            params=params,
            width=args.width,
            preconds=list(args.precond),
            store_path=Path(args.store),
            tc=tc,
            bundles_dir=Path(args.out_bundles) if args.out_bundles else None,
            verify_precond_necessity=args.verify_precond_necessity,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(rule.to_dict(), indent=2))
    else:
        print(f"Proved & stored K2 rewrite rule {rule.rule_id}: {rule.lhs_expr} => {rule.rhs_expr}")
        if rule.preconds:
            print(f"  preconds={rule.preconds} necessary={rule.preconds_necessary}")
    return 0


def cmd_multiversion(args: argparse.Namespace) -> int:
    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    inc_dirs = [Path(p) for p in args.include]
    try:
        res = synthesize_multiversion(
            source_path=Path(args.source),
            fn_name=args.fn,
            cpus=cpus,
            width_bytes=args.bytes,
            evidence=args.evidence,
            include_dirs=inc_dirs,
            out_dir=Path(args.out) if args.out else None,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"pulse-opt multiversion ({args.fn}, width={args.bytes}B, clones={len(res['verified_clones'])})")
        for c in res["verified_clones"]:
            print(f"  {c['cpu']:10s}: {c['candidate']} insns={c['lhs_insns']}->{c['rhs_insns']} avx512={c['avx512_insns']} [{c['proof_verdict']}]")
    return 0


def cmd_prove_mutant(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    try:
        res = prove_mutant_pair(
            orig_source=Path(args.orig[0]),
            orig_fn=args.orig[1],
            mutant_source=Path(args.mutant[0]),
            mutant_fn=args.mutant[1],
            tc=tc,
            width_bytes=args.bytes,
            footprint=args.footprint,
            include_dirs=inc_dirs,
            out_dir=Path(args.out) if args.out else None,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"pulse-opt prove-mutant: {res['classification']}")
        if res.get("counterexample"):
            print(f"  counterexample: {res['counterexample']}")
    return 0 if res["classification"] in ("equivalent", "non_equivalent") else 2


def cmd_suggest_span_index(args: argparse.Namespace) -> int:
    from .assurance import EXIT_BLOCK_ONLY, EXIT_ERROR, EXIT_UNPROVED

    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    try:
        res = suggest_span_index(
            source_path=Path(args.source),
            fn_name=args.fn,
            tc=tc,
            width_bytes=args.bytes,
            out_dir=Path(args.out) if args.out else None,
            include_dirs=inc_dirs,
            prove_composition=getattr(args, "prove_composition", False),
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    cands = res.get("block_verified_candidates") or []
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Span-Index: {args.fn} (cpu={tc.cpu}, width={args.bytes}B, |S|={res['hit_set_size']})")
        print(f"Scope: {res.get('assumption_notice', '')}")
        if not cands:
            print("Result: UNPROVED (no block-level equivalence proved against original function).")
        for w in cands:
            print(f"  BLOCK-ONLY {w['name']}: block insns={w['block_lhs_insns']}->{w['block_rhs_insns']} [{w['proof_verdict']}]")
    return EXIT_BLOCK_ONLY if cands else EXIT_UNPROVED


def cmd_suggest_span_transform(args: argparse.Namespace) -> int:
    from .assurance import EXIT_BLOCK_ONLY, EXIT_ERROR, EXIT_UNPROVED

    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    try:
        res = suggest_span_transform(
            source_path=Path(args.source),
            fn_name=args.fn,
            tc=tc,
            width_bytes=args.bytes,
            out_dir=Path(args.out) if args.out else None,
            include_dirs=inc_dirs,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    cands = res.get("block_verified_candidates") or []
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Span-Transform: {args.fn} (cpu={tc.cpu}, width={args.bytes}B, kind={res.get('transform_kind')})")
        print(f"Scope: {res.get('assumption_notice', '')}")
        if not cands:
            print("Result: UNPROVED (no block-level transform equivalence proved).")
        for w in cands:
            print(
                f"  BLOCK-ONLY {w['name']}: [{w['block_proof_verdict']}] | "
                f"sep2=[{w.get('separability_2block_verdict', 'n/a')}]"
            )
    return EXIT_BLOCK_ONLY if cands else EXIT_UNPROVED


def cmd_fixed_kernel(args: argparse.Namespace) -> int:
    from .ct_opt import prove_constant_time_kernel
    from .f64_opt import prove_f64_kernel

    try:
        tc = load_toolchain()
        if args.exp_cmd == "f64":
            result = prove_f64_kernel(args.op, args.count, tc, args.out, thresh=args.thresh, cpu=tc.cpu)
        else:
            result = prove_constant_time_kernel(args.op, args.bytes, tc, args.out, cpu=tc.cpu)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, indent=2))
    return 0 if result["verified"] else EXIT_UNPROVED


def cmd_ternlog(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    params = [p.strip() for p in args.params.split(",") if p.strip()]
    try:
        res = synthesize_ternlog(
            expr_str=args.expr,
            params=params,
            tc=tc,
            out_dir=Path(args.out) if args.out else None,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"pulse-opt ternlog: imm8={res['imm8_hex']} neon={res['neon_template']} proved={res['neon_proved']}")
    return 0 if res["neon_proved"] else 2


def cmd_narrow_div(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    try:
        res = synthesize_and_prove_narrow_div(
            divisor=args.divisor,
            max_val=args.max_val,
            tc=tc,
            out_dir=Path(args.out) if args.out else None,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"pulse-opt narrow-div (x <= {args.max_val}): x / {args.divisor} => {res['c_expr']} [{res['proof_verdict']}]")
    return 0


def cmd_tv_validate(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    fns = [f.strip() for f in args.fn.split(",") if f.strip()]
    compiler_cmd = [str(tc.clang)] + list(args.flag) + [args.orig]
    try:
        res = validate_tu_patch(
            orig_src=Path(args.orig),
            patched_src=Path(args.patched),
            fn_names=fns,
            compiler_cmd=compiler_cmd,
            tc=tc,
            width_bytes=args.bytes,
            fp_mode=args.footprint,
            out_dir=Path(args.out) if args.out else None,
            output_artifact=Path(args.artifact) if args.artifact else None,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"pulse-opt tv-validate (verified={res['verified']}, unchanged_preserved={res.get('unchanged_symbols_preserved')}):"
        )
        for fn_r in res.get("functions", []):
            print(f"  {fn_r['fn_name']} ({fn_r['ir_symbol']}): {fn_r['verdict']}")
    return 0 if res.get("verified") else 2


def cmd_codec(args: argparse.Namespace) -> int:
    from .assurance import EXIT_ERROR, EXIT_UNPROVED
    from .codec_opt import prove_codec

    try:
        remove = None
        if args.remove_bytes is not None:
            remove = {int(token, 0) for token in args.remove_bytes.split(",")}
        result = prove_codec(args.op, args.bytes, remove, tc=load_toolchain(), out_dir=args.out)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, indent=2))
    return 0 if result["verified"] else EXIT_UNPROVED


def cmd_multibyte(args: argparse.Namespace) -> int:
    from .assurance import EXIT_ERROR, EXIT_UNPROVED
    from .multibyte_opt import prove_multibyte, prove_subseq_or_delta

    try:
        tc = load_toolchain()
        if args.exp_cmd == "multibyte":
            result = prove_multibyte(args.op, args.type, args.count, lo=args.lo, hi=args.hi,
                                     cmp_op=args.cmp_op, thresh=args.thresh, tc=tc, cpu=tc.cpu, out_dir=args.out)
        else:
            result = prove_subseq_or_delta(args.op, args.bytes, needle=args.needle.encode(), tc=tc, cpu=tc.cpu, out_dir=args.out)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, indent=2))
    return 0 if result["verified"] else EXIT_UNPROVED


def cmd_two_buf(args: argparse.Namespace) -> int:
    from .assurance import EXIT_ERROR, EXIT_UNPROVED
    from .two_buf_opt import prove_two_buf_contract

    try:
        tc = load_toolchain()
        result = prove_two_buf_contract(args.op, args.bytes, tc, args.out, cpu=tc.cpu)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, indent=2))
    return 0 if result["all_contracts_verified"] else EXIT_UNPROVED


def cmd_partial_eval(args: argparse.Namespace) -> int:
    from .assurance import EXIT_ERROR, EXIT_UNPROVED
    from .partial_eval import prove_const_memcmp, prove_vertical_fusion

    try:
        tc = load_toolchain()
        if args.exp_cmd == "partial-eval":
            result = prove_const_memcmp(args.pattern.encode("utf-8"), tc, args.out, args.mode, cpu=tc.cpu)
        else:
            options = {"mode": args.mode}
            if args.mode == "scan_and_transform":
                options["hit_set"] = {int(b, 0) for b in ("10" if args.hit_set is None else args.hit_set).split(",")}
            elif args.hit_set is not None:
                raise ValueError("--hit-set requires scan_and_transform")
            result = prove_vertical_fusion(args.transform, options, args.bytes, tc, args.out, cpu=tc.cpu)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, indent=2))
    return 0 if result["verified"] else EXIT_UNPROVED


def cmd_guarded_buffer(args: argparse.Namespace) -> int:
    from .guarded_opt import synthesize_buffer_fastpath
    from .assurance import EXIT_ERROR, EXIT_UNPROVED

    try:
        presets = {"ascii": set(range(128, 256)), "json_escape": set(range(32)) | {34, 92}}
        rare = presets[args.preset] if args.preset else {int(b, 0) for b in args.rare_bytes.split(",")}
        tc = load_toolchain(cpu_override=args.cpu)
        result = synthesize_buffer_fastpath(rare, args.mode, args.bytes, cpu=tc.cpu, tc=tc, out_dir=args.out)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, indent=2))
    return 0 if result["verified"] else EXIT_UNPROVED


def cmd_guarded_opt(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    params = [p.strip() for p in args.params.split(",") if p.strip()] if args.params else None
    try:
        res = synthesize_guarded_opt(
            orig_expr=args.expr,
            fast_expr=args.fast_expr,
            guard_expr=args.guard,
            params=params,
            width=args.width,
            divisor=args.divisor,
            max_val=args.max_val,
            fn_name=args.fn_name,
            tc=tc,
            out_dir=Path(args.out) if args.out else None,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        cm = res["cost_model"]
        print(
            f"pulse-opt guarded-opt ({res['fn_name']}, verified={res['verified']}): "
            f"if ({res['guard_expr']}) {res['fast_expr']} else {res['orig_expr']} [{res['proof_verdict']}]"
        )
        print(
            f"  insns: orig={cm['orig_insns']} fast={cm['fast_insns']} guarded={cm['guarded_insns']} "
            f"break_even={cm['break_even_hit_rate']}"
        )
    return 0 if res.get("verified") else 2


def cmd_fuse_scans(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    fns = [f.strip() for f in args.fns.split(",") if f.strip()]
    inc_dirs = [Path(p) for p in args.include]
    mode = getattr(args, "mode", "any")
    try:
        if mode == "mask":
            res = fuse_masks(
                source_path=Path(args.source),
                fn_names=fns,
                tc=tc,
                width_bytes=args.bytes,
                evidence=args.evidence,
                fused_name=args.fused_name,
                include_dirs=inc_dirs,
                out_dir=Path(args.out) if args.out else None,
                force=args.force,
            )
        else:
            res = fuse_byte_scans(
                source_path=Path(args.source),
                fn_names=fns,
                tc=tc,
                width_bytes=args.bytes,
                evidence=args.evidence,
                fused_name=args.fused_name,
                include_dirs=inc_dirs,
                out_dir=Path(args.out) if args.out else None,
                force=args.force,
            )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"pulse-opt fuse-scans ({res['variant']}, verified={res['verified']}): "
            f"insns={res['separate_total_insns']}->{res['fused_insns']} ({res['insn_delta']:+d}), "
            f"bytes={res['separate_total_bytes']}->{res['fused_bytes']} ({res['bytes_delta']:+d})"
        )
        for p in res["projections"]:
            lbl = f"shift {p['lane_shift']}" if "lane_shift" in p else f"bit {p['bit_index']}"
            print(f"  {lbl} ({p['fn_name']}): {p['proof_verdict']}")
    return 0 if res.get("verified") else 2


def cmd_suggest_span_count(args: argparse.Namespace) -> int:
    from .assurance import EXIT_BLOCK_ONLY, EXIT_ERROR, EXIT_UNPROVED

    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    try:
        res = suggest_span_count(
            source_path=Path(args.source),
            fn_name=args.fn,
            width_bytes=args.bytes,
            tc=tc,
            include_dirs=inc_dirs,
            out_dir=Path(args.out) if args.out else None,
            prove_composition=getattr(args, "prove_composition", False),
            force=args.force,
            max_verify=args.max_verify,
            assume_additive=bool(getattr(args, "assume_additive", False)),
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    v_errs = res.get("verifier_errors") or []
    cands = res.get("block_verified_candidates") or []
    if args.json:
        print(json.dumps(res, indent=2))
        return EXIT_BLOCK_ONLY if cands else EXIT_UNPROVED
    print(f"Span-Count Target: {args.fn} (cpu={tc.cpu}, width={args.bytes}B, |S|={res['hit_set_size']})")
    print(f"Scope: {res['assumption_notice']}")
    if not cands:
        if v_errs:
            summary = "; ".join(f"{e['candidate']} ({e['stage']}): {e['detail']}" for e in v_errs[:3])
            print(f"Result: 0 block-verified candidates due to verifier error(s): {summary}")
            return EXIT_UNPROVED
        print("Result: no block-verified count candidates found.")
        return EXIT_UNPROVED
    tag = (
        "BLOCK-ONLY (user-assumed additivity; full-length UNPROVED)"
        if res.get("assume_additive")
        else "BLOCK-ONLY (full-length additivity UNPROVED)"
    )
    for w in cands:
        print(f"  {tag} {w['name']}: [{w['block_proof_verdict']}] | add2=[{w['additivity_2block_verdict']}]")
    return EXIT_BLOCK_ONLY


def cmd_suggest_stateful(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    try:
        res = suggest_stateful_scan(
            source_path=Path(args.source),
            fn_name=args.fn,
            tc=tc,
            include_dirs=inc_dirs,
            out_dir=Path(args.out) if args.out else None,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    v_errs = res.get("verifier_errors") or []
    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if res["verified_candidates"] else 2
    print(f"Stateful Target: {args.fn} (kind={res['state_kind']}, cpu={tc.cpu}, |S|={res['hit_set_size']})")
    if not res["verified_candidates"]:
        if v_errs:
            summary = "; ".join(f"{e['candidate']} ({e['stage']}): {e['detail']}" for e in v_errs[:3])
            print(f"Result: 0 verified candidates due to verifier error(s): {summary}")
            return 2
        print("Result: no verified stateful candidates found.")
        return 2
    else:
        for w in res["verified_candidates"]:
            print(
                f"  VERIFIED {w['name']}: insns_delta={w['insn_delta']:+d} bytes_delta={w['code_bytes_delta']:+d} "
                f"[{w['block_proof_verdict']}] | comp2=[{w['composition_2block_verdict']}]"
            )
    return 0


def cmd_maintain(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    try:
        res = maintain_cache(
            cache_dir=Path(args.cache_dir),
            tc=tc,
            compdb_path=Path(args.compdb) if args.compdb else None,
            apply_reprove=args.apply,
            prune_retired=args.prune_retired,
            reselect_perf=args.reselect_perf,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        s = res["summary"]
        print(
            f"pulse-opt maintain ({res['cache_dir']}, cpu={res['cpu']}): "
            f"KEEP={s['KEEP']} REPROVE={s['REPROVE']} RETIRE={s['RETIRE']} RESEARCH={s['RESEARCH']} INVALID={s['INVALID']}"
            + (f" RESELECT={s['RESELECT']}" if "RESELECT" in s else "")
        )
        for e in res["entries"]:
            print(f"  [{e['status']:8s}] {e['fn_name']} ({e['candidate']}): {e['reason']}")
    return 0 if res["summary"]["INVALID"] == 0 else 2


def _drift_contract_flags(manifest: dict) -> list[str]:
    width = manifest.get("bytes")
    if width is None:
        width = 16
    if type(width) is not int or width < 0:
        raise ValueError("invalid drift contract width")
    flags = ["--bytes", str(width), "--fuel", str(max(256, width * 8)),
             "--footprint", str(manifest.get("footprint") or "implied")]
    for field in ("out_param", "out_bytes", "out_init"):
        if manifest.get(field) is not None:
            flags.extend(["--" + field.replace("_", "-"), str(manifest[field])])
    return flags


def _drift_proof_inputs(side: str, current: Path, snapshot: Path) -> tuple[Path, Path]:
    # Compose directional read contracts as current LHS -> A -> B -> current RHS.
    return (current, snapshot) if side == "lhs" else (snapshot, current)


def cmd_replay(args: argparse.Namespace) -> int:
    import hashlib
    import re as _re

    source = getattr(args, "source", None)
    if source is not None or getattr(args, "fn", None) is not None or getattr(args, "prove_drift", False):
        if source is None or not str(source).strip() or not Path(source).is_file():
            print("error: source verification requires --source <existing file>", file=sys.stderr)
            return 4

    # Pure bundle replay does NOT need Clang or llvm-objdump; resolve PulseEquiv root directly.
    pe_root = resolve_pulse_equiv_root()
    tool = pe_root / "tools" / "pequiv-bundle.py"
    if not tool.is_file():
        print(f"error: pequiv-bundle.py not found at {tool}", file=sys.stderr)
        return 4

    bundle_dir = Path(args.bundle).resolve()
    if not bundle_dir.is_dir() or bundle_dir.is_symlink():
        print(f"error: invalid bundle directory: {bundle_dir}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="popt-replay-pair-") as directory:
        snap = Path(directory)
        try:
            snapshot_pair(bundle_dir, snap)
            orig_manifest = json.loads((snap / "manifest.json").read_bytes())
            a_ll_raw = (snap / "a.ll").read_bytes()
            b_ll_raw = (snap / "b.ll").read_bytes()
            lrat = snap / "proof.lrat"
            lrat_raw = lrat.read_bytes() if lrat.exists() else None
            mode_file = snap / "lhs_ir_mode.json"
            mode_raw = mode_file.read_bytes() if mode_file.exists() else None
        except (ValueError, OSError) as exc:
            print(f"error: failed to read regular bundle files in {bundle_dir}: {exc}", file=sys.stderr)
            return 2

        env_ns = dict(os.environ)
        env_ns["PATH"] = "/usr/bin:/bin"
        res = subprocess.run(
            [sys.executable, str(tool), "--root", str(pe_root), "replay-pair", "--bundle", str(snap)],
            capture_output=True, text=True, env=env_ns, check=False,
        )

    target_triple = "unknown"
    tm = _re.search(r'^target\s+triple\s*=\s*"([^"]+)"', a_ll_raw.decode("utf-8", errors="replace"), _re.MULTILINE)
    if tm:
        target_triple = tm.group(1)

    out_all = (res.stdout + "\n" + res.stderr).strip()
    checker_differs = False

    if res.returncode != 0 and "checker_id mismatch" in out_all:
        if getattr(args, "pin_checker", False):
            print(out_all)
            print(
                f"hint: run 'pulse-opt reprove --bundle {bundle_dir} --out <new-bundle>' to re-prove under the current checker.",
                file=sys.stderr,
            )
            return res.returncode

        # Re-verify LRAT under current checker using ONLY snapshotted regular files after checking bundle_digest
        try:
            orig_payload = {k: v for k, v in orig_manifest.items() if k != "bundle_digest"}
            expected_dig = hashlib.sha256(
                json.dumps(orig_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if orig_manifest.get("bundle_digest") != expected_dig:
                print("verdict: Rejected (original bundle_digest mismatch)", file=sys.stderr)
                return 2
            chk_info = inspect_checker_root(pe_root)
            if not chk_info.get("pequiv_sha256") or not chk_info.get("pair_checker_sha256"):
                print("error: current PulseEquiv root is missing pequiv or pair-checker", file=sys.stderr)
                return 2
            with tempfile.TemporaryDirectory(prefix="popt-replay-unpinned-") as tmp_str:
                tmp_b = Path(tmp_str) / "bundle"
                tmp_b.mkdir(mode=0o700)
                (tmp_b / "a.ll").write_bytes(a_ll_raw)
                (tmp_b / "b.ll").write_bytes(b_ll_raw)
                if lrat_raw is not None:
                    (tmp_b / "proof.lrat").write_bytes(lrat_raw)
                if mode_raw is not None:
                    (tmp_b / "lhs_ir_mode.json").write_bytes(mode_raw)
                patched_m = dict(orig_manifest)
                patched_m["checker_id"] = {
                    "pequiv_sha256": chk_info["pequiv_sha256"],
                    "pair_checker_sha256": chk_info["pair_checker_sha256"],
                }
                p_payload = {k: v for k, v in patched_m.items() if k != "bundle_digest"}
                patched_m["bundle_digest"] = hashlib.sha256(
                    json.dumps(p_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                (tmp_b / "manifest.json").write_text(json.dumps(patched_m, indent=2) + "\n", encoding="utf-8")
                res2 = subprocess.run(
                    [sys.executable, str(tool), "--root", str(pe_root), "replay-pair", "--bundle", str(tmp_b)],
                    capture_output=True,
                    text=True,
                    env=env_ns,
                    check=False,
                )
                if res2.returncode == 0 and "verdict: Equal (replayed)" in res2.stdout:
                    res = res2
                    checker_differs = True
                else:
                    print((res2.stdout + "\n" + res2.stderr).strip())
                    print(
                        f"hint: run 'pulse-opt reprove --bundle {bundle_dir} --out <new-bundle>' to re-prove under the current checker.",
                        file=sys.stderr,
                    )
                    return res2.returncode if res2.returncode != 0 else 2
        except Exception as exc:
            print(f"error: failed unpinned replay: {exc}", file=sys.stderr)
            return 2

    if res.returncode != 0 or "verdict: Equal (replayed)" not in res.stdout:
        print(out_all or "verdict: Rejected (replay did not confirm Equal (replayed))")
        return res.returncode if res.returncode != 0 else 2

    # Optional source-drift verification against the EXACT snapshotted IR & manifest target symbol
    source_bound: bool | None = None
    source_bound_mode: str | None = None
    perf_drift: dict | None = None
    if source is not None:
        if not getattr(args, "fn", None):
            print("error: --source requires --fn <function_name>", file=sys.stderr)
            return 4
        if Path(args.source).suffix.lower() == ".rs":
            print(
                f"error: replay --source currently supports C/C++ sources only (got Rust source: {args.source})",
                file=sys.stderr,
            )
            return 4
        try:
            tc = load_toolchain(cpu_override=getattr(args, "cpu", None))
        except ToolchainError:
            raise
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"error: {_format_compile_error(exc)}", file=sys.stderr)
            return 4
        inc_dirs = [Path(p) for p in getattr(args, "include", [])]
        side = getattr(args, "bind_side", "rhs")
        target_sym = str(orig_manifest.get("fn_a" if side == "lhs" else "fn_b") or "pulse_opt_target")
        snap_ll_bytes = a_ll_raw if side == "lhs" else b_ll_raw
        target_name = "a.ll" if side == "lhs" else "b.ll"
        prove_drift = bool(getattr(args, "prove_drift", False))
        semantic_err: str | None = None
        with tempfile.TemporaryDirectory(prefix="popt-replay-src-") as tmp_str:
            tmp_p = Path(tmp_str)
            try:
                mode = "o3"
                if side == "lhs":
                    metadata = json.loads(mode_raw) if mode_raw is not None else {"lhs_ir_mode": "o3"}
                    if not isinstance(metadata, dict) or metadata.get("lhs_ir_mode") not in (
                        "o3", "scalar_no_vectorize", "scalar_undef_free"
                    ):
                        raise ValueError("invalid lhs_ir_mode.json")
                    mode = metadata["lhs_ir_mode"]
                cur_art = compile_kernel(
                    source_path=Path(args.source).resolve(),
                    fn_name=args.fn,
                    use_site=getattr(args, "use_site", "none"),
                    out_dir=tmp_p / "cur",
                    toolchain=tc,
                    include_dirs=inc_dirs,
                    wrapper_sym=target_sym,
                    extra_flags=list(SCALAR_LHS_FLAGS) if mode == "scalar_no_vectorize" else [],
                )
                assert cur_art.ll_path is not None
                current_ll = Path(cur_art.ll_path)
                if mode == "scalar_undef_free":
                    clean = _emit_undef_free_lhs_ll(
                        Path(args.source).resolve(), args.fn, args.use_site, tmp_p / "lhs_undef_free",
                        tc, include_dirs=inc_dirs, wrapper_sym=target_sym,
                    )
                    if clean is None:
                        raise ValueError("cannot regenerate scalar_undef_free LHS IR (requires LLVM opt)")
                    current_ll = clean
            except (ToolchainError, WrapperInlineError):
                raise
            except (subprocess.CalledProcessError, ValueError, RuntimeError, OSError) as exc:
                print(f"error: {_format_compile_error(exc)}", file=sys.stderr)
                return 4
            snap_ll_p = tmp_p / target_name
            snap_ll_p.write_bytes(snap_ll_bytes)
            cur_sha = _canonical_ir_sha256(current_ll)
            bnd_sha = _canonical_ir_sha256(snap_ll_p)
            if cur_sha == bnd_sha:
                source_bound = True
                source_bound_mode = "ir_sha256"
            elif prove_drift:
                try:
                    contract_flags = _drift_contract_flags(orig_manifest)
                except ValueError as exc:
                    print(f"error: {exc}", file=sys.stderr)
                    return EXIT_ERROR
                drift_bnd = tmp_p / "drift_bundle"
                drift_a, drift_b = _drift_proof_inputs(side, current_ll, snap_ll_p)
                p_drift = subprocess.run(
                    [
                        sys.executable,
                        str(tool),
                        "--root",
                        str(tc.pulse_equiv_root),
                        "prove-pair",
                        "--a",
                        str(drift_a),
                        target_sym,
                        "--b",
                        str(drift_b),
                        target_sym,
                        *contract_flags,
                        "--emit-bundle",
                        str(drift_bnd),
                    ],
                    capture_output=True,
                    text=True,
                    env=prove_subprocess_env(),
                    check=False,
                )
                if p_drift.returncode == 0 and "verdict: Equal (checked)" in p_drift.stdout:
                    r_drift = subprocess.run(
                        [
                            sys.executable,
                            str(tool),
                            "--root",
                            str(tc.pulse_equiv_root),
                            "replay-pair",
                            "--bundle",
                            str(drift_bnd),
                        ],
                        capture_output=True,
                        text=True,
                        env=env_ns,
                        check=False,
                    )
                    if r_drift.returncode == 0 and "verdict: Equal (replayed)" in r_drift.stdout:
                        try:
                            _check_proof_bundle(drift_bnd, drift_a, drift_b, target_sym, target_sym,
                                                int(contract_flags[1]), contract_flags[5],
                                                *(orig_manifest.get(k) for k in ("out_param", "out_bytes", "out_init")))
                        except (ValueError, OSError) as exc:
                            print(f"error: drift proof binding failed: {exc}", file=sys.stderr)
                            return EXIT_ERROR
                        source_bound = True
                        source_bound_mode = "semantic_lrat"
                        try:
                            snap_ll_p = tmp_p / "snap_for_mc.ll"
                            snap_ll_p.write_bytes(snap_ll_bytes)
                            bnd_obj = tmp_p / "bnd.o"
                            subprocess.run(
                                tc.clang_host_flags() + ["-O3", "-c", str(snap_ll_p), "-o", str(bnd_obj)],
                                capture_output=True,
                                text=True,
                                check=True,
                            )
                            sym_b = f"_{target_sym}" if tc.sdk_path else target_sym
                            od_b = subprocess.run(
                                [str(tc.objdump), "-d", f"--disassemble-symbols={sym_b}", "--no-show-raw-insn", str(bnd_obj)],
                                capture_output=True,
                                text=True,
                                check=False,
                            )
                            bnd_insns = sum(
                                1
                                for ln in od_b.stdout.splitlines()
                                if ":" in ln
                                and not ln.strip().endswith(":")
                                and all(ch in "0123456789abcdefABCDEF" for ch in ln.strip().split(":", 1)[0].strip())
                            )
                            src_insns = len(cur_art.normalized_disasm)
                            if bnd_insns > 0 and src_insns > 0:
                                perf_drift = {
                                    "bundle_insns": bnd_insns,
                                    "source_insns": src_insns,
                                    "delta": src_insns - bnd_insns,
                                    "regressed": src_insns > bnd_insns,
                                }
                        except Exception:
                            perf_drift = None
                    else:
                        source_bound = False
                        semantic_err = (r_drift.stderr or r_drift.stdout).strip()
                else:
                    source_bound = False
                    semantic_err = (p_drift.stderr or p_drift.stdout).strip()
            else:
                source_bound = False
        if not source_bound:
            msg = (
                f"SOURCE DRIFT: current IR for {args.fn} ({args.source}, sym={target_sym}) "
                f"does not match snapshotted bundle {target_name}"
            )
            hint = (
                "If this is a semantics-preserving refactor (e.g. extracting an inline helper), "
                "re-run with --prove-drift to verify F* LRAT equivalence against the bundle IR."
                if not prove_drift
                else f"Semantic F* LRAT drift proof failed: {semantic_err.splitlines()[-1] if semantic_err else 'not equivalent'}"
            )
            if getattr(args, "json", False):
                print(
                    json.dumps(
                        {
                            "schema": "popt-replay-v1",
                            "bundle": str(bundle_dir),
                            "target_triple": target_triple,
                            "replayed": True,
                            "checker_id_differs": checker_differs,
                            "source_bound": False,
                            "source_bound_mode": None,
                            "error": msg,
                            "hint": hint,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"verdict: Rejected ({msg})", file=sys.stderr)
                print(f"hint: {hint}", file=sys.stderr)
            return 3

    import platform as _plat

    host_os = _plat.system().lower()
    host_arch = _plat.machine().lower()
    same_platform = (
        (host_os == "darwin" and "apple" in target_triple and host_arch in ("arm64", "aarch64") and ("arm64" in target_triple or "aarch64" in target_triple))
        or (host_os == "linux" and "linux" in target_triple and host_arch in ("x86_64", "amd64") and "x86_64" in target_triple)
    )
    if checker_differs:
        if same_platform:
            checker_differs_note = (
                f"Proof was fully re-verified by the current checker on the same OS/arch ({host_os}-{host_arch}); "
                "binary hash difference indicates a checker version upgrade or rebuild."
            )
            verdict_str = "Equal (replayed; verified by current checker — same OS/arch, checker version upgraded/rebuilt)"
        else:
            checker_differs_note = (
                f"Proof was fully re-verified by the current checker; binary hash difference is expected across OS/arch "
                f"(bundle={target_triple}, host={host_os}-{host_arch})."
            )
            verdict_str = "Equal (replayed; verified by current checker — cross-OS/arch binary difference)"
    else:
        checker_differs_note = None
        verdict_str = "Equal (replayed)"
    if source_bound_mode == "semantic_lrat":
        verdict_str += " + source semantically proved (F* LRAT)"
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "schema": "popt-replay-v1",
                    "bundle": str(bundle_dir),
                    "target_triple": target_triple,
                    "fn_a": orig_manifest.get("fn_a"),
                    "fn_b": orig_manifest.get("fn_b"),
                    "bytes": orig_manifest.get("bytes"),
                    "footprint": orig_manifest.get("footprint"),
                    "replayed": True,
                    "checker_id_differs": checker_differs,
                    "checker_id_differs_note": checker_differs_note,
                    "source_bound": source_bound,
                    "source_bound_mode": source_bound_mode,
                    "perf_drift": perf_drift,
                    "verdict": verdict_str,
                    "assurance": make_assurance(
                        "certificate_checked",
                        f"solver_free_lrat_replay(target={target_triple})",
                        ["checker_id_unpinned"] if checker_differs else [],
                    ),
                },
                indent=2,
            )
        )
    else:
        print(f"verdict: {verdict_str}")
        print(f"  target_triple : {target_triple}")
        if source_bound is True:
            print(f"  source_bound  : OK ({args.source}:{args.fn} matches bundle {'a.ll' if args.bind_side == 'lhs' else 'b.ll'})")
        if perf_drift is not None:
            if perf_drift["regressed"]:
                print(
                    f"  PERF DRIFT    : WARNING {perf_drift['bundle_insns']} -> {perf_drift['source_insns']} insns "
                    f"(+{perf_drift['delta']} insns vs bundle)"
                )
            else:
                print(f"  perf_drift    : OK ({perf_drift['bundle_insns']} -> {perf_drift['source_insns']} insns)")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    chk = inspect_checker_root(tc.pulse_equiv_root)
    z3_p = shutil.which("z3")
    cadical_p = shutil.which("cadical")
    rustc_p = shutil.which("rustc")
    z3_ver = _probe_executable(Path(z3_p)) if z3_p else None
    cadical_ver = _probe_executable(Path(cadical_p)) if cadical_p else None
    rustc_ver = _probe_executable(Path(rustc_p)) if rustc_p else None
    ascii_lrat_wrapper = bool(cadical_p and cadical_needs_ascii_lrat(cadical_p))
    if chk.get("replay_ready") and cadical_ver:
        prove_self_check = _run_prove_self_check(tc.pulse_equiv_root, prove_subprocess_env())
    else:
        prove_self_check = {"ok": False, "detail": "skipped (replay checker or cadical missing)"}
    argv0 = sys.argv[0] if sys.argv else ""
    cli_found = shutil.which(argv0) if argv0 and not Path(argv0).exists() else argv0
    cli_resolved = str(Path(cli_found).resolve()) if cli_found else ""
    payload = {
        "schema": "popt-doctor-v1",
        "version": __version__,
        "cli": {
            "argv0": argv0,
            "resolved": cli_resolved,
            "package_dir": str(Path(__file__).resolve().parent),
        },
        "cpu": tc.cpu,
        "arch": tc.arch,
        "target_triple": tc.target_triple(),
        "clang": {"path": str(tc.clang), "version": _probe_executable(tc.clang)},
        "objdump": {"path": str(tc.objdump), "version": _probe_executable(tc.objdump)},
        "sdk_path": tc.sdk_path,
        "pulse_equiv": chk,
        "z3": {"path": z3_p, "version": z3_ver},
        "cadical": {"path": cadical_p, "version": cadical_ver, "ascii_lrat_wrapper": ascii_lrat_wrapper},
        "rustc": {"path": rustc_p, "version": rustc_ver},
        "prove_self_check": prove_self_check,
        "ready_for_replay": bool(chk.get("replay_ready")),
        "ready_for_prove": bool(chk.get("replay_ready") and cadical_ver and prove_self_check["ok"]),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"pulse-superopt doctor (v{__version__}, cpu={tc.cpu}, target={tc.target_triple()})")
        print(f"  cli         : {cli_resolved or argv0} (v{__version__})")
        print(f"  clang       : {tc.clang} ({payload['clang']['version']})")
        print(f"  objdump     : {tc.objdump} ({payload['objdump']['version']})")
        print(f"  pulse-equiv : {tc.pulse_equiv_root}")
        print(f"  pequiv      : {chk['pequiv'] or 'MISSING'}")
        print(f"  pair-checker: {chk['pair_checker'] or 'MISSING'}")
        print(f"  span-checker: {chk['span_checker'] or 'MISSING'}")
        if cadical_p:
            wrap_note = " [ascii-lrat wrapper]" if ascii_lrat_wrapper else ""
            print(f"  cadical     : {cadical_p} ({cadical_ver}){wrap_note}")
        else:
            print("  cadical     : MISSING (needed for prove, not replay)")
        if z3_p:
            print(f"  z3          : {z3_p} ({z3_ver})")
        else:
            print("  z3          : MISSING (needed for refine / CEGIS)")
        if rustc_p:
            print(f"  rustc       : {rustc_p} ({rustc_ver})")
        else:
            print("  rustc       : MISSING (optional, needed for suggest-rust)")
        print(f"  prove_check : {'OK' if prove_self_check['ok'] else 'FAIL'} ({prove_self_check['detail']})")
        print(f"  replay_ready: {payload['ready_for_replay']}  prove_ready: {payload['ready_for_prove']}")
    return 0 if payload["ready_for_replay"] else 2


def cmd_bench_caller(args: argparse.Namespace) -> int:
    import math
    import random
    import shlex
    import statistics
    import time

    try:
        cmd_old = shlex.split(args.cmd_old)
        cmd_new = shlex.split(args.cmd_new)
    except ValueError as exc:
        print(f"error: invalid command syntax in --cmd-old/--cmd-new: {exc}", file=sys.stderr)
        return 4
    if not cmd_old or not cmd_new:
        print("error: --cmd-old and --cmd-new must be non-empty", file=sys.stderr)
        return 4
    min_sp = float(getattr(args, "min_speedup_pct", 2.0))
    if not math.isfinite(min_sp) or min_sp < 0.0:
        print(f"error: --min-speedup-pct must be finite and >= 0 (got {min_sp})", file=sys.stderr)
        return 4
    runs = max(3, int(args.runs))
    old_ms: list[float] = []
    new_ms: list[float] = []

    def _run_bench_cmd(c: list[str], stage: str) -> tuple[subprocess.CompletedProcess[bytes] | None, int]:
        try:
            proc = subprocess.run(c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except FileNotFoundError:
            if Path(c[0]).exists() or shutil.which(c[0]) is not None:
                print(
                    f"error: failed to execute {stage} command {c[0]!r}: interpreter or executable not found",
                    file=sys.stderr,
                )
            else:
                print(f"error: {stage} command not found: {c[0]}", file=sys.stderr)
            return None, 4
        except PermissionError:
            print(f"error: {stage} command is not executable (permission denied): {c[0]}", file=sys.stderr)
            return None, 4
        except OSError as exc:
            detail = exc.strerror or str(exc)
            print(f"error: failed to execute {stage} command {c[0]!r}: {detail}", file=sys.stderr)
            return None, 4
        if proc.returncode != 0:
            print(f"error: {stage} command failed (rc={proc.returncode}): {c}", file=sys.stderr)
            return None, 2
        return proc, 0

    # Warmup
    for c in (cmd_old, cmd_new):
        _, err_rc = _run_bench_cmd(c, "warmup")
        if err_rc != 0:
            return err_rc

    # Interleaved ABBA/BAAB measurement
    for i in range(runs):
        order = [("old", cmd_old, old_ms), ("new", cmd_new, new_ms)] if (i % 2 == 0) else [("new", cmd_new, new_ms), ("old", cmd_old, old_ms)]
        for _tag, c, lst in order:
            t0 = time.perf_counter_ns()
            _, err_rc = _run_bench_cmd(c, "benchmark")
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            if err_rc != 0:
                return err_rc
            lst.append(dt_ms)

    # Paired log-ratio bootstrap 95% CI
    ratios = [math.log(o / n) for o, n in zip(old_ms, new_ms) if o > 0 and n > 0]
    rng = random.Random(1337)
    boots: list[float] = []
    for _ in range(1000):
        sample = [ratios[rng.randrange(len(ratios))] for _ in range(len(ratios))]
        boots.append((math.exp(sum(sample) / len(sample)) - 1.0) * 100.0)
    boots.sort()
    speedup_pct = (math.exp(sum(ratios) / len(ratios)) - 1.0) * 100.0
    ci_lo = boots[25]
    ci_hi = boots[975]
    min_sp = float(getattr(args, "min_speedup_pct", 2.0))
    require_win = bool(getattr(args, "require_win", False))
    if ci_lo > min_sp:
        verdict = "WIN"
        status = "WIN"
    elif ci_hi < 0.0:
        verdict = "LOSS"
        status = "REGRESSION"
    else:
        verdict = "TIE"
        status = "NO_WIN"
    gate_passed = (verdict == "WIN") if require_win else (status != "REGRESSION")

    payload = {
        "schema": "popt-bench-caller-v2",
        "runs": runs,
        "paired_samples": len(ratios),
        "cmd_old": args.cmd_old,
        "cmd_new": args.cmd_new,
        "old_median_ms": round(statistics.median(old_ms), 4),
        "old_min_ms": round(min(old_ms), 4),
        "new_median_ms": round(statistics.median(new_ms), 4),
        "new_min_ms": round(min(new_ms), 4),
        "speedup_pct": round(speedup_pct, 2),
        "ci95_lo_pct": round(ci_lo, 2),
        "ci95_hi_pct": round(ci_hi, 2),
        "min_speedup_pct": min_sp,
        "require_win": require_win,
        "status": status,
        "verdict": verdict,
        "gate_passed": gate_passed,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"pulse-opt bench-caller (runs={runs}, min={min_sp:+.1f}%): {speedup_pct:+.2f}% "
            f"[{ci_lo:+.2f}%, {ci_hi:+.2f}%] [verdict={verdict}, status={status}, gate_passed={gate_passed}]"
        )
        print(f"  old: median={payload['old_median_ms']} ms (min={payload['old_min_ms']} ms)")
        print(f"  new: median={payload['new_median_ms']} ms (min={payload['new_min_ms']} ms)")
    if require_win:
        if verdict == "WIN":
            return 0
        if verdict == "LOSS":
            return 2
        return 3
    return 0 if status != "REGRESSION" else 2


def cmd_scan(args: argparse.Namespace) -> int:
    try:
        if args.compile_commands is not None and not args.compile_commands.strip():
            raise ValueError("compile_commands.json path must not be empty")
        if any(not path.strip() for path in args.include):
            raise ValueError("include directory path must not be empty")
        res = scan_repository(
            Path(args.target),
            lang=args.lang,
            min_score=args.min_score,
            top=args.top,
            all_candidates=args.all_candidates,
            include_simd=args.include_simd,
            include_dirs=[Path(p) for p in args.include],
            compile_commands_path=Path(args.compile_commands) if args.compile_commands is not None else None,
            use_ast=not getattr(args, "no_ast", False),
            verify_compile=not getattr(args, "no_compile_check", False),
            profile_path=Path(args.profile) if getattr(args, "profile", None) else None,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(format_scan_text(res), end="")
    return 0


def cmd_suggest_rust_two_slice(args: argparse.Namespace) -> int:
    from .rust_frontend import suggest_rust_two_slice

    try:
        source = Path(args.source)
        out = validate_safe_out_dir(Path(args.out), [source])
        result = suggest_rust_two_slice(source, args.fn, args.op, args.bytes,
                                        tc=load_toolchain(cpu_override=args.cpu), out_dir=out)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    print(json.dumps(result, indent=2))
    return 0 if result["verified"] else EXIT_UNPROVED


def cmd_suggest_rust(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    try:
        res = suggest_rust_kernel(
            source_path=Path(args.source),
            fn_name=args.fn,
            tc=tc,
            width_bytes=args.bytes,
            reduction=args.reduction,
            out_dir=Path(args.out) if args.out else None,
            force=args.force,
            max_verify=args.max_verify,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if res["verified_candidates"] else 2
    print(
        f"Rust Target: {args.fn} (arch={res['arch']}, width={res['width_bytes']}B, "
        f"kind={res['semantics_kind']}, |S|={res['hit_set_size']})"
    )
    if not res["verified_candidates"]:
        if res["verifier_errors"]:
            print(f"Result: 0 verified candidates due to verifier error(s): {res['verifier_errors'][0]}", file=sys.stderr)
            lrat_hint = _lrat_solver_hint(res["verifier_errors"])
            if lrat_hint:
                print(f"hint: {lrat_hint}", file=sys.stderr)
            return 2
        print("Result: no verified Rust candidates found.")
        return 2
    for w in res["verified_candidates"]:
        print(f"  VERIFIED {w['name']} ({w['template']}): [{w['proof_verdict']}]")
    print(f"  Proved scope: Fixed-width {res['width_bytes']}-byte kernel equivalence only ({args.fn})")
    print("  Caller checks:")
    print(
        f"    - Ensure slice length >= {res['width_bytes']} bytes before calling the kernel "
        f"(shorter slices require a scalar tail or bounds check to avoid out-of-bounds reads)."
    )
    print(f"    - Handle the remaining < {res['width_bytes']}-byte tail consistently with the scalar reference.")
    print("    - Confirm end-to-end throughput on real workloads with `pulse-opt bench-caller`.")
    return 0


def cmd_verify_asm(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    try:
        res = verify_asm_from_source(
            source_path=Path(args.source),
            fn_name=args.fn,
            tc=tc,
            width_bytes=args.bytes,
            use_site=args.use_site,
            include_dirs=inc_dirs,
            ref_source_path=Path(args.ref_source) if getattr(args, "ref_source", None) else None,
            ref_fn_name=getattr(args, "ref_fn", None),
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    d = res.to_dict()
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        print(
            f"verify-asm ({res.arch}, {res.symbol}, {res.width_bytes}B, {res.insn_count} insns): "
            f"{res.status} — {res.detail}"
        )
    if res.status == "VERIFIED_ASM":
        return 0
    if res.status == "REFUTED_ASM":
        return 2
    return 4


def cmd_supercode(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    params = [p.strip() for p in args.params.split(",") if p.strip()] if args.params else []
    out_dir = Path(args.out) if args.out else None
    try:
        res = run_supercode(
            lhs_expr_str=args.expr,
            params=params,
            tc=tc,
            width=args.width,
            engine=args.engine,
            steps=args.steps,
            max_insns=args.max_insns,
            beta=args.beta,
            seed=args.seed,
            llm_cmd=args.llm_cmd,
            llm_rounds=args.llm_rounds,
            cpu=args.cpu,
            out_dir=out_dir,
            force=args.force,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    d = {
        "schema": "popt-supercode-v1",
        "engine": res.engine,
        "lhs_expr": res.lhs_expr,
        "width": res.width,
        "params": res.params,
        "verified": res.verified,
        "winning_expr": res.winning_expr,
        "lhs_cost": res.lhs_cost,
        "winning_cost": res.winning_cost,
        "lhs_insns": res.lhs_insns,
        "winning_insns": res.winning_insns,
        "bundle_dir": res.bundle_dir,
        "mcmc_steps": res.mcmc_steps,
        "llm_rounds": res.llm_rounds,
        "candidates_tested": res.candidates_tested,
        "candidates_proved": res.candidates_proved,
        "counterexamples_added": res.counterexamples_added,
        "verifier_errors": res.verifier_errors,
        "elapsed_ms": res.elapsed_ms,
        "verdict": res.verdict,
        "assurance": res.assurance,
    }
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        print(
            f"supercode ({res.engine}, bv{res.width}): {res.verdict} "
            f"| lhs_cost={res.lhs_cost} -> win_cost={res.winning_cost} "
            f"| insns={res.lhs_insns}->{res.winning_insns} "
            f"| proved={res.candidates_proved}/{res.candidates_tested} cex={res.counterexamples_added} "
            f"({res.elapsed_ms} ms)"
        )
        if res.winning_expr:
            print(f"  winner: {res.winning_expr}")
        if res.bundle_dir:
            print(f"  bundle: {res.bundle_dir}")
    return 0 if res.verified else 1


def cmd_compute_verify(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    out_dir = Path(args.out) if args.out else None
    if args.kernel:
        if args.kernel not in COMPUTE_KERNELS:
            print(f"error: unknown compute kernel {args.kernel!r}; available: {sorted(COMPUTE_KERNELS)}", file=sys.stderr)
            return 4
        specs = [COMPUTE_KERNELS[args.kernel]]
    elif args.domain == "all":
        specs = list(COMPUTE_KERNELS.values())
    else:
        specs = [s for s in COMPUTE_KERNELS.values() if s.domain == args.domain]
    reports = []
    all_ok = True
    for spec in specs:
        try:
            rep = verify_compute_kernel(spec, tc, target_arch=args.arch, out_dir=out_dir, force=args.force)
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        all_ok = all_ok and rep.verified
        row = asdict(rep)
        # Older reports carry the footprint only in the verdict suffix.
        if "footprint_mode" not in row:
            _, marker, mode = rep.verdict.rpartition("footprint=")
            row["footprint_mode"] = mode.rstrip(")") if marker else None
        reports.append(row)
        if not args.json:
            print(f"{rep.name:22s} [{rep.domain:7s}] {rep.verdict:25s} insns={rep.lhs_insns}->{rep.rhs_insns}")
    if args.json:
        print(json.dumps({"schema": "popt-compute-verify-v1", "arch": args.arch, "all_verified": all_ok, "results": reports}, indent=2))
    return 0 if all_ok else 1


_CALLSITE_ALIASES = {"ne0": "ne_zero", "eq0": "eq_zero", "lt16": "lt_16", "ne16": "ne_16"}


def cmd_emit_llvm_manifest(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]
    try:
        doc = emit_llvm_manifest(
            bundle_dir=Path(args.bundle),
            source_path=Path(args.source),
            fn_name=args.fn,
            plugin_path=Path(args.plugin),
            out_manifest=Path(args.out),
            tc=tc,
            include_dirs=inc_dirs,
            extra_cflags=list(args.flag or []),
            use_site=(_CALLSITE_ALIASES.get(args.use_site, args.use_site)
                      if args.replace_mode == "callsite" else args.use_site),
            replace_mode=args.replace_mode,
            allow_window=args.allow_window,
        )
    except DirectLHSUnproved as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_UNPROVED
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if args.json:
        print(json.dumps(doc, indent=2))
    else:
        e = doc["entries"][0]
        print(
            f"emit-llvm-manifest: OK -> {args.out} "
            f"(fn={e['fn_name']} lhs={e['lhs_ir_sha256'][:12]} rhs={e['rhs_ir_sha256'][:12]} "
            f"bundle={e['bundle_digest'][:12]})"
        )
    return 0


def _emit_verified_c(path: Path, code: str, force: bool) -> None:
    _check_no_symlinks_in_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not force:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(code)
        return
    if path.exists() and not path.is_file():
        raise ValueError(f"not a regular file: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(code)
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def cmd_verify_crc_generic(args: argparse.Namespace) -> int:
    spec = CRC_POLYS[args.poly]
    if args.bytes < 0 or (args.pmull_fold and spec["width"] != 32):
        print("error: expected nonnegative --bytes and a CRC32 polynomial for --pmull-fold", file=sys.stderr)
        return EXIT_ERROR
    try:
        result = verify_crc_kway_gf2(args.bytes, k_ways=args.k_ways, **spec)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if args.pmull_fold:
        fold = verify_pmull_fold_gf2(args.bytes, poly=spec["poly"])
        result["pmull_fold"] = fold
        result["verified"] = result["verified"] and fold["verified"]
    print(json.dumps(result, sort_keys=True))
    return 0 if result["verified"] else EXIT_UNPROVED


def cmd_verify_crc32c_3way(args: argparse.Namespace) -> int:
    try:
        validate_crc32c_fn_name(args.fn, args.stripe)
        res = verify_crc32c_3way_gf2(nbytes=args.bytes, stripe_bytes=args.stripe)
        c_out = None
        if res.verified and args.emit_c:
            p = Path(args.emit_c)
            _emit_verified_c(p, render_crc32c_3way_arm64_c(args.stripe, fn_name=args.fn, state_arg=bool(args.state_arg)), args.force)
            c_out = str(p)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    d = {
        "schema": "popt-gf2-verify-v1",
        "fn_name": args.fn,
        "state_arg": bool(args.state_arg),
        "status": res.status,
        "verified": res.verified,
        "nbytes": res.nbytes,
        "stripe_bytes": res.stripe_bytes,
        "input_bits_proved": res.input_bits_proved,
        "basis_vectors_checked": res.basis_vectors_checked,
        "detail": res.detail,
        "emitted_c": c_out,
    }
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        print(f"verify-crc32c-3way ({res.nbytes}B, stripe={res.stripe_bytes}B): {res.status} — {res.detail}")
    return 0 if res.verified else 1


def cmd_verify_dot_sdot(args: argparse.Namespace) -> int:
    from .dot_verify import emit_q8_0_sdot_4way_c, verify_q8_0_sdot_equivalence, verify_sdot_llvm_ir

    try:
        if args.emit_c and args.ir:
            raise ValueError("--emit-c cannot be combined with --ir (input IR verification does not prove the fixed 4-way C template)")
        if args.emit_c and not args.ir and int(args.ways) != 4:
            raise ValueError(f"--emit-c only emits the 4-way SDOT kernel; pass --ways 4 (got {args.ways})")
        if args.ir:
            ir_text = Path(args.ir).read_text(encoding="utf-8")
            res = verify_sdot_llvm_ir(ir_text, args.fn, int(args.elems))
        else:
            res = verify_q8_0_sdot_equivalence(int(args.elems), ways=int(args.ways))
        c_out: str | None = None
        if res.verified and args.emit_c:
            c_code = emit_q8_0_sdot_4way_c()
            out_p = Path(args.emit_c)
            _emit_verified_c(out_p, c_code, args.force)
            c_out = str(out_p)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    d = {
        "schema": "popt-dot-verify-v1",
        "status": res.status,
        "verified": res.verified,
        "n_elems": res.n_elems,
        "ways": res.ways,
        "input_bits_proved": res.input_bits_proved,
        "monomials_checked": res.monomials_checked,
        "widening_lemma_proved": res.widening_lemma_proved,
        "ir_verified": res.ir_verified,
        "detail": res.detail,
        "emitted_c": c_out,
    }
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        print(f"verify-dot-sdot ({res.n_elems} elems, ways={res.ways}): {res.status} — {res.detail}")
    return 0 if res.verified else (EXIT_UNPROVED if res.status == "REFUTED_RING" else EXIT_ERROR)


CORE_COMMANDS = frozenset(
    {
        "scan",
        "suggest",
        "suggest-span",
        "bench",
        "bench-caller",
        "replay",
        "replay-span",
        "build",
        "inspect",
        "extract-kernel",
        "doctor",
        "setup-checkers",
        "experimental",
    }
)

EXPERIMENTAL_COMMANDS = frozenset(
    {
        "k2-learn",
        "k2-prove-rule",
        "egraph",
        "cegis",
        "emit-suite",
        "emit-kernel",
        "refine",
        "suggest-transform",
        "reprove",
        "multiversion",
        "prove-mutant",
        "suggest-span-index",
        "suggest-span-transform",
        "suggest-span-count",
        "suggest-stateful",
        "ternlog",
        "ct-prove",
        "f64",
        "narrow-div",
        "tv-validate",
        "guarded-opt",
        "guarded-buffer",
        "partial-eval",
        "vertical-fuse",
        "fuse-scans",
        "maintain",
        "suggest-rust",
        "suggest-rust-two-slice",
        "verify-asm",
        "supercode",
        "compute-verify",
        "emit-llvm-manifest",
        "verify-crc32c-3way",
        "verify-crc-generic",
        "verify-dot-sdot",
    }
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pulse-opt",
        description="Formally verified targeted superoptimizer (core workflow: scan -> suggest -> bench-caller -> replay)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser(
        "experimental",
        help="Experimental & specialized commands (supercode, k2-*, cegis, span-index/transform/count, verify-crc32c-3way, verify-dot-sdot, ...)",
    )
    exp_sub = p_exp.add_subparsers(dest="exp_cmd", required=True)

    from .multibyte_opt import BYTE_OPS, OPS, TYPES

    from .codec_opt import WIDTHS
    from .two_buf_opt import _OPS as two_buf_ops

    from .ct_opt import OPS as ct_ops
    from .f64_opt import OPS as f64_ops

    f64 = exp_sub.add_parser("f64", help="Prove a fixed binary64 kernel")
    f64.add_argument("--count", type=int, choices=(2, 4), required=True)
    f64.add_argument("--thresh", type=float, default=0.0)
    ct = exp_sub.add_parser("ct-prove", help="Prove a kernel and audit its machine code")
    ct.add_argument("--bytes", type=int, default=16)
    for parser_fixed, operations in ((f64, f64_ops), (ct, ct_ops)):
        parser_fixed.add_argument("--op", choices=operations, required=True)
        parser_fixed.add_argument("--out", type=Path, required=True)

    multi = exp_sub.add_parser("prove-span-multiloop", help="Check scalar vs SIMD scans for all lengths below 2^63")
    multi.add_argument("--opt-level", choices=["-O1", "-O3"], default="-O1")
    multi.add_argument("--verify-naive-bridge", action="store_true")
    multi.add_argument("--reduction", choices=("any", "first", "count"), required=True)
    multi.add_argument("--bytes", type=int, choices=(16, 32), required=True)
    multi.add_argument("--hit-bytes", required=True, help="Comma-separated byte values, e.g. 0x22,92")
    multi.add_argument("--out", type=Path, required=True, help="Fresh directory for C, LLVM IR and certificate")

    codec = exp_sub.add_parser("codec", help="Prove a fixed-width codec or stable compaction")
    codec.add_argument("--op", choices=tuple(WIDTHS), required=True)
    codec.add_argument("--bytes", type=int, help="Input width in bytes (default: smallest supported)")
    codec.add_argument("--remove-bytes", help="Comma-separated integers, e.g. 0x20,9,10,13 (compact_remove only)")
    codec.add_argument("--out", type=Path, required=True)

    mb = exp_sub.add_parser("multibyte", help="Prove a fixed-width typed SIMD kernel")
    mb.add_argument("--op", choices=OPS, required=True)
    mb.add_argument("--type", choices=TYPES, default="u32")
    mb.add_argument("--count", type=int, default=4)
    mb.add_argument("--lo", type=int, default=0)
    mb.add_argument("--hi", type=int, default=255)
    mb.add_argument("--cmp-op", default=">")
    mb.add_argument("--thresh", type=int, default=0)
    mb.add_argument("--out", type=Path, required=True)

    seq = exp_sub.add_parser("subseq", help="Prove a fixed-width byte scan or delta transform")
    seq.add_argument("--op", choices=BYTE_OPS, required=True)
    seq.add_argument("--bytes", type=int, choices=(16, 32), default=16)
    seq.add_argument("--needle", default="\r\n", help="Literal UTF-8 text (default CRLF)")
    seq.add_argument("--out", type=Path, required=True)

    two = exp_sub.add_parser("two-buf", help="Prove two read-only windows across alias layouts")
    two.add_argument("--op", choices=two_buf_ops, required=True)
    two.add_argument("--bytes", type=int, choices=(16, 32), default=16)
    two.add_argument("--out", type=Path, required=True)

    partial = exp_sub.add_parser("partial-eval", help="Prove a fixed UTF-8 pattern comparison")
    partial.add_argument("--pattern", required=True)
    partial.add_argument("--mode", choices=("eq", "ascii_ieq"), default="eq")
    partial.add_argument("--out", type=Path, required=True)

    vertical = exp_sub.add_parser("vertical-fuse", help="Prove a fused byte transform and scan or checksum")
    vertical.add_argument("--transform", choices=("ascii_tolower", "ascii_toupper"), required=True)
    vertical.add_argument("--mode", choices=("scan_and_transform", "transform_and_xor_checksum"), required=True)
    vertical.add_argument("--hit-set", help="Comma-separated input bytes for scan (default 10, LF)")
    vertical.add_argument("--bytes", type=int, choices=(16,), default=16)
    vertical.add_argument("--out", type=Path, required=True)

    buf = exp_sub.add_parser("guarded-buffer", help="Prove a fixed-window rare-byte bypass")
    events = buf.add_mutually_exclusive_group(required=True)
    events.add_argument("--rare-bytes", help="Comma-separated bytes, e.g. 34,0x5c")
    events.add_argument("--preset", choices=("ascii", "json_escape"))
    buf.add_argument("--mode", choices=("copy_if_clean", "skip_if_clean"), default="copy_if_clean",
                     help="Replace rare bytes with '?' or return first rare offset (width if clean)")
    buf.add_argument("--bytes", type=int, choices=(16, 32), default=16)
    buf.add_argument("--out", type=Path, required=True)
    buf.add_argument("--cpu")
    buf.add_argument("--json", action="store_true", help="Print JSON (default)")

    hybrid = exp_sub.add_parser("hybrid", help="Emit, verify or benchmark a hybrid byte scan")
    hybrid.add_argument("--hit-set", required=True, help="Comma-separated bytes, e.g. 0,0x80")
    hybrid.add_argument("--reduction", required=True, choices=("any", "first", "count"))
    hybrid.add_argument("--cpu")
    hybrid.add_argument("--t-small", type=int, default=16)
    hybrid.add_argument("--t-large", type=int, default=64)
    hybrid.add_argument("--k-large", type=int, default=4)
    mode = hybrid.add_mutually_exclusive_group()
    mode.add_argument("--verify", "--out", type=Path, metavar="BUNDLE_DIR")
    mode.add_argument("--tune", type=Path, metavar="WORK_DIR", help="Search the default threshold grid")

    def _add_cmd(name: str, *, help: str | None = None) -> argparse.ArgumentParser:
        target = sub if name in CORE_COMMANDS else exp_sub
        return target.add_parser(name, help=help)

    p_ins = _add_cmd("inspect", help="Inspect kernel IR, asm features, and optional Backend-Undo comparison")
    p_ins.add_argument("source", help="Path to C source or header containing the kernel")
    p_ins.add_argument("--fn", required=True, help="Target function name")
    p_ins.add_argument("--use-site", default="none", choices=sorted(USE_SITE_EXPRESSIONS))
    p_ins.add_argument("--sig", default="ptr16", choices=["ptr16", "u32_u32"])
    p_ins.add_argument("--cpu", default=None)
    p_ins.add_argument("-I", "--include", action="append", default=[])
    p_ins.add_argument("--compare", default=None, help="Optional RHS C source/header to compare against")
    p_ins.add_argument("--rhs-fn", default=None, help="RHS function name (defaults to --fn)")
    p_ins.add_argument("--rhs-use-site", default=None, choices=sorted(USE_SITE_EXPRESSIONS))
    p_ins.add_argument("--json", action="store_true")

    p_sug = _add_cmd(
        "suggest",
        help="Synthesize, filter, and formally prove candidate optimizations (executes trusted local probe binary)",
    )
    p_sug.add_argument("source", help="Path to C source or header containing the kernel")
    p_sug.add_argument("--fn", default=None, help="Target function name (or use --all-fns / --fn-regex)")
    p_sug.add_argument("--all-fns", action="store_true", help="Discover and check all eligible functions in source")
    p_sug.add_argument("--fn-regex", default=None, help="Discover and check functions matching this regex")
    p_sug.add_argument("--fail-on-improvement", action="store_true", help="Exit 10 when >=1 verified improvement is found (CI check)")
    p_sug.add_argument("--use-site", default="none", choices=sorted(USE_SITE_EXPRESSIONS))
    p_sug.add_argument(
        "--reduction",
        default="auto",
        choices=["auto", "any", "first", "count", "mask"],
        help="Target reduction semantics when --use-site none (default: auto via mixed-lane probe)",
    )
    p_sug.add_argument("--evidence", default="lhs-implied", choices=["lhs-implied", "user-asserted", "pal-derived"])
    p_sug.add_argument("--pgs-cert", default=None, help="Path to PGS v3 certificate JSON (required for pal-derived)")
    p_sug.add_argument("--pgs-key-file", default=None, help="Optional HMAC-SHA256 key file to authenticate PGS cert")
    p_sug.add_argument("--cpu", default=None)
    p_sug.add_argument("--bytes", type=int, default=16, choices=[16, 32, 64], help="Input block width in bytes (16, 32, or 64)")
    p_sug.add_argument("--objective", default="latency", choices=["latency", "size", "uops", "pareto"])
    p_sug.add_argument("--k2-store", default=None, help="Path to K2 cross-project rule store JSON")
    p_sug.add_argument("--k2-only", action="store_true", help="Only instantiate candidates matched by K2 store")
    p_sug.add_argument("--fuel", type=int, default=None, help="PulseEquiv symbolic fuel (default: 64 for 16B, bytes*6 for 32/64B)")
    p_sug.add_argument("--max-verify", type=int, default=6)
    p_sug.add_argument(
        "--emit-cbmc-harness",
        action="store_true",
        help="Emit caller_cbmc_harness.c into --out to verify caller buffer bounds and tail equivalence with CBMC",
    )
    p_sug.add_argument("-I", "--include", action="append", default=[])
    p_sug.add_argument("--out", default=None, help="Optional directory to emit patches, bundles, and result.json")
    p_sug.add_argument("--force", action="store_true", help="Overwrite existing --out directory")
    p_sug.add_argument("--json", action="store_true")

    p_rep = _add_cmd("replay", help="Replay a pequiv-bundle-v1 proof bundle without any SAT solver")
    p_rep.add_argument("--bundle", required=True)
    p_rep.add_argument("--pin-checker", action="store_true", help="Strictly require exact checker binary SHA-256 match")
    p_rep.add_argument("--source", default=None, help="Optional current C source/header to verify against bundle IR (detects source drift)")
    p_rep.add_argument("--fn", default=None, help="Function name in --source for drift check")
    p_rep.add_argument("--use-site", default="none", choices=sorted(USE_SITE_EXPRESSIONS))
    p_rep.add_argument("--bind-side", default="rhs", choices=["rhs", "lhs"], help="Which bundle IR side to compare --source against (default: rhs)")
    p_rep.add_argument(
        "--prove-drift",
        action="store_true",
        help="If --source IR hash differs (e.g. helper refactor), verify F* LRAT equivalence against the bundle IR",
    )
    p_rep.add_argument("-I", "--include", action="append", default=[])
    p_rep.add_argument("--cpu", default=None)
    p_rep.add_argument("--json", action="store_true")

    p_doc = _add_cmd("doctor", help="Inspect resolved clang, llvm-objdump, PulseEquiv, cadical, and z3 paths/versions")
    p_doc.add_argument("--cpu", default=None)
    p_doc.add_argument("--json", action="store_true")

    p_bc = _add_cmd("bench-caller", help="Interleaved ABBA/BAAB end-to-end caller benchmark & adoption gate")
    p_bc.add_argument("--cmd-old", required=True, help="Baseline command string")
    p_bc.add_argument("--cmd-new", required=True, help="Candidate command string")
    p_bc.add_argument("--runs", type=int, default=12, help="Number of paired ABBA/BAAB runs (default: 12)")
    p_bc.add_argument("--min-speedup-pct", type=float, default=2.0, help="Minimum 95%% CI lower-bound speedup %% for WIN verdict (default: 2.0)")
    p_bc.add_argument("--require-win", action="store_true", help="Adoption gate mode: exit 0 on WIN, 3 on TIE, 2 on LOSS")
    p_bc.add_argument("--json", action="store_true")

    p_sspan = _add_cmd(
        "suggest-span",
        help="Automatically SIMD-vectorize an arbitrary-length early-exit loop with F* Span induction proof",
    )
    p_sspan.add_argument("source", help="Path to C source or header containing `(const uint8_t *p, size_t n)` loop")
    p_sspan.add_argument("--fn", required=True)
    p_sspan.add_argument("--bytes", type=int, default=16, choices=[16, 32], help="Main vector stride in bytes (16 or 32)")
    p_sspan.add_argument("--cpu", default=None)
    p_sspan.add_argument("--max-verify", type=int, default=1)
    p_sspan.add_argument("--pgs-cert", default=None, help="Optional PGS v3 certificate certifying (ptr_param=0, len_param=1) span region")
    p_sspan.add_argument("--pgs-key-file", default=None, help="Optional HMAC-SHA256 key file for --pgs-cert")
    p_sspan.add_argument("-I", "--include", action="append", default=[])
    p_sspan.add_argument("--out", default=None)
    p_sspan.add_argument("--force", action="store_true")
    p_sspan.add_argument("--json", action="store_true")

    p_rspan = _add_cmd("replay-span", help="Replay a pequiv-span-bundle-v1 without any SAT solver")
    p_rspan.add_argument("--bundle", required=True, help="Span bundle directory (reads sibling result.json for two-step replay)")

    p_k2 = _add_cmd("k2-learn", help="Extract generalized K2 rules from verified suggest output")
    p_k2.add_argument("dir", help="suggest output directory or result.json")
    p_k2.add_argument("--store", required=True, help="Path to K2 rule store JSON")
    p_k2.add_argument("--json", action="store_true")

    p_k2p = _add_cmd(
        "k2-prove-rule",
        help="Prove a (possibly PGS-precondition-guarded) rewrite rule via F* LRAT and store in K2 store",
    )
    p_k2p.add_argument("--lhs", required=True, help="LHS bitvector expression")
    p_k2p.add_argument("--rhs", required=True, help="RHS bitvector expression")
    p_k2p.add_argument("--params", required=True, help="Comma-separated parameter names")
    p_k2p.add_argument("--width", type=int, default=32, choices=[32, 64])
    p_k2p.add_argument("--precond", action="append", default=[], help="Precondition guard (e.g. 'x <= 65535' or 'x <= y')")
    p_k2p.add_argument("--verify-precond-necessity", action="store_true", help="Verify dropping any single precondition invalidates the rule")
    p_k2p.add_argument("--store", required=True, help="Path to K2 rule store JSON")
    p_k2p.add_argument("--out-bundles", default=None, help="Optional directory to store proof bundle")
    p_k2p.add_argument("--cpu", default=None)
    p_k2p.add_argument("--json", action="store_true")

    p_eg = _add_cmd("egraph", help="Simplify bitwise/hash expression via E-Graph and prove with F* LRAT")
    p_eg.add_argument("--expr", required=True, help="Bitwise expression (e.g. '((x | y) - (x & y))')")
    p_eg.add_argument("--width", type=int, default=32, choices=[32, 64])
    p_eg.add_argument("--max-iters", type=int, default=8)
    p_eg.add_argument("--k2-store", default=None, help="Optional K2 store JSON with proved rewrite rules")
    p_eg.add_argument("--precond", action="append", default=[], help="Precondition guard enabling matching K2 conditional rules (e.g. 'x <= 255')")
    p_eg.add_argument("--cpu", default=None)
    p_eg.add_argument("--out", default=None, help="Optional bundle output directory")
    p_eg.add_argument("--force", action="store_true", help="Overwrite existing --out directory")
    p_eg.add_argument("--json", action="store_true")

    p_cg = _add_cmd("cegis", help="Run CEGIS loop with an external/LLM candidate generator gated by F* LRAT")
    p_cg.add_argument("--expr", required=True, help="Reference uint32/uint64 bitwise expression")
    p_cg.add_argument("--params", required=True, help="Comma-separated parameter names (e.g. 'a,b,c')")
    p_cg.add_argument("--width", type=int, default=32, choices=[32, 64])
    p_cg.add_argument("--generator", default=None, help="Trusted local adapter command (JSON stdin -> stdout; candidate expression is AST-restricted and F* LRAT-gated)")
    p_cg.add_argument("--adapter", default=None, choices=["builtin"], help="Use built-in zero-dependency local bitvector synthesizer adapter")
    p_cg.add_argument("--max-rounds", type=int, default=4)
    p_cg.add_argument("--cpu", default=None)
    p_cg.add_argument("--out", default=None, help="Optional bundle output directory")
    p_cg.add_argument("--force", action="store_true", help="Overwrite existing --out directory")
    p_cg.add_argument("--json", action="store_true")

    p_bnc = _add_cmd("bench", help="Run independent hardware confirmation benchmarks for suggest output")
    p_bnc.add_argument("dir", help="Output directory produced by `pulse-opt suggest --out`")
    p_bnc.add_argument("--confirm", action="store_true", help="Run full confirmation protocol (35+ blocks)")
    p_bnc.add_argument("--blocks", type=int, default=35)
    p_bnc.add_argument("--len", type=int, action="append", default=[])
    p_bnc.add_argument(
        "--sweep-runs",
        nargs="?",
        const="0,4,8,16,32,64,4096",
        default=None,
        help="Sweep clean run lengths before hit (default: 0,4,8,16,32,64,4096) to report break-even table",
    )
    p_bnc.add_argument("--cpu", default=None)
    p_bnc.add_argument("--json", action="store_true")

    p_es = _add_cmd(
        "emit-suite",
        help="Generate declarative pequiv-suite.py JSON config (neon=scalar, sse2=scalar, neon=sse2) from a multi-backend C header",
    )
    p_es.add_argument("source", help="Path to multi-backend SIMD C header")
    p_es.add_argument("--fns", default=None, help="Comma-separated function names (or use --all-fns / --fn-regex)")
    p_es.add_argument("--all-fns", action="store_true", help="Discover all eligible scan functions in header")
    p_es.add_argument("--fn-regex", default=None, help="Discover functions matching regex")
    p_es.add_argument("--scalar-macro", default=None, help="Scalar fallback macro (auto-detected if omitted, e.g. FEMU_SCALAR_SCANS)")
    p_es.add_argument("--bytes", type=int, default=16, help="Input pointer window width in bytes (default: 16)")
    p_es.add_argument("--suite-name", default=None, help="Suite name in output JSON")
    p_es.add_argument("--base-dir", default=None, help="Base directory for relative header paths")
    p_es.add_argument("--target-os", default="auto", choices=["auto", "macos", "linux"])
    p_es.add_argument("--no-cross-arch", action="store_true", help="Omit neon=sse2 cross-arch checks")
    p_es.add_argument("--out", default=None, help="Output JSON file path (prints to stdout if omitted)")
    p_es.add_argument("--merge", default=None, help="Existing pequiv.json to merge new/updated builds & checks into atomically")
    p_es.add_argument("--force", action="store_true")
    p_es.add_argument("--json", action="store_true")

    p_ek = _add_cmd(
        "extract-kernel",
        help="Extract a C function and its same-file helpers into a PAL-stripped standalone header",
    )
    p_ek.add_argument("source", help="Path to C source/header file")
    p_ek.add_argument("--fn", required=True, help="Target function name to extract")
    p_ek.add_argument("--out", default=None, help="Output standalone header path (prints to stdout if omitted)")
    p_ek.add_argument("--no-strip-pal", action="store_true", help="Keep PAL annotations (_array, _requires, _ensures, etc.)")
    p_ek.add_argument("--fixed-width", type=int, default=None, choices=[16, 32, 64], help="Also emit a fixed-width `<fn>_blk<W>(const uint8_t *p)` scalar wrapper")
    p_ek.add_argument("--start-arg", type=int, default=None, help="Start offset constant passed to 3-parameter `(ptr, len, start)` functions with --fixed-width (default: 0)")
    p_ek.add_argument("--force", action="store_true")
    p_ek.add_argument("--json", action="store_true")

    p_emk = _add_cmd(
        "emit-kernel",
        help="Synthesize & F* LRAT prove both ARM64 NEON and x86-64 SSE2/AVX2 variants into a multi-backend header (+ optional pequiv.json merge)",
    )
    p_emk.add_argument("source", help="Path to C source/header containing the reference kernel")
    p_emk.add_argument("--fn", required=True, help="Reference function name in source")
    p_emk.add_argument("--out-fn", default=None, help="Emitted multi-backend function name (default: same as --fn)")
    p_emk.add_argument("--bytes", type=int, default=16, choices=[16, 32], help="Kernel window width in bytes (default: 16)")
    p_emk.add_argument("--reduction", default="auto", choices=["auto", "any", "first", "count", "mask"])
    p_emk.add_argument("--use-site", default="none", choices=["none", "ne16", "lt16", "eq16"])
    p_emk.add_argument("--evidence", default="user-asserted", choices=["user-asserted", "lhs-implied"])
    p_emk.add_argument("--neon-cpu", default="apple-m5")
    p_emk.add_argument("--x86-cpu", default="x86-64-v3")
    p_emk.add_argument("--neon-macro", default="PULSE_SIMD_BACKEND_NEON")
    p_emk.add_argument("--sse2-macro", default="PULSE_SIMD_BACKEND_SSE2")
    p_emk.add_argument("--scalar-macro", default="PULSE_SCALAR_SCANS")
    p_emk.add_argument("-I", "--include", action="append", default=[])
    p_emk.add_argument("--out", default=None, help="Output multi-backend header path")
    p_emk.add_argument("--merge-suite", default=None, help="Existing pequiv.json to merge this kernel into (requires --out)")
    p_emk.add_argument("--force", action="store_true")
    p_emk.add_argument("--json", action="store_true")

    p_bld = _add_cmd(
        "build",
        help="Drop-in verified superoptimization build wrapper (--budget, --cached-only, --profile, --cpu, --objective)",
    )
    p_bld.add_argument("--budget", default="10s", help="Optimization time budget (e.g. 10s, 5m, 8h)")
    p_bld.add_argument("--cached-only", action="store_true", help="Regenerate and replay only previously proved candidates (no SAT solver). Cache I/O errors fall back to the original compiler command.")
    p_bld.add_argument("--require-proof", dest="require_proof", action="store_true", default=True, help="Require solver-free F* LRAT replay before applying")
    p_bld.add_argument("--allow-cpp-extern-c", action="store_true",
                       help="Report pure extern C candidates in C++ inputs without rewriting C++")
    p_bld.add_argument("--no-perf-select", dest="perf_select", action="store_false",
                       help="Use static ranking and a single-length gate with --objective speed --require-perf")
    p_bld.add_argument("--require-perf", action="store_true", help="Gate application on ABBA/BAAB non-regression benchmark check")
    p_bld.add_argument("--profile", default=None, help="Hot-function profile (JSON or `perf report --stdio`)")
    p_bld.add_argument("--cpu", default=None, help="Target CPU microarchitecture (e.g. apple-m5, znver5)")
    p_bld.add_argument("--bytes", type=int, default=16, choices=[16, 32, 64], help="Fixed-width kernel window in bytes (16, 32, or 64)")
    p_bld.add_argument(
        "--perf-policy",
        default="reject-regression",
        choices=["reject-regression", "non-inferior", "win"],
        help="Acceptance policy for --require-perf (default: reject-regression)",
    )
    p_bld.add_argument(
        "--validate-tu",
        dest="validate_tu",
        action="store_true",
        default=True,
        help="Run post-patch Translation Validation on the full TU under exact user compiler flags (default: enabled)",
    )
    p_bld.add_argument(
        "--no-validate-tu",
        dest="validate_tu",
        action="store_false",
        help="Disable post-patch Translation Validation on the full TU (not recommended)",
    )
    p_bld.add_argument("--objective", default="latency", choices=["latency", "speed", "size", "pareto"])
    p_bld.add_argument("--evidence", default="lhs-implied", choices=["lhs-implied", "user-asserted", "assume-window", "pal-derived"])
    p_bld.add_argument("--pgs-cert", default=None, help="PGS v3 certificate path for --evidence pal-derived")
    p_bld.add_argument("--pgs-key-file", default=None, help="Optional HMAC-SHA256 key file for --pgs-cert")
    p_bld.add_argument("--emit-pgs-derived-cert", default=None, help="Emit popt-pgs-bridge-v1 chained certificate JSON for downstream pgs-cc")
    p_bld.add_argument("--cache-dir", default=None, help="Persistent proof cache directory (default: .pulse-opt-cache)")
    p_bld.add_argument("--target-fn", action="append", default=[], help="Optional target function name (or fn:use_site)")
    p_bld.add_argument("--report", default=None, help="Optional path to write popt-build-report-v1 JSON")
    p_bld.add_argument("--json", action="store_true")
    p_bld.add_argument("compiler_cmd", nargs=argparse.REMAINDER, help="Wrapped compiler command after '--'")

    p_r1 = _add_cmd(
        "refine",
        help="Prove R1 directional refinement (PEquiv.Refine.fst: UB/poison/concrete) via QF_BV miter",
    )
    p_r1.add_argument("--a", nargs=2, metavar=("FILE", "FN"), required=True, help="LHS .ll or .c file and function name")
    p_r1.add_argument("--b", nargs=2, metavar=("FILE", "FN"), required=True, help="RHS .ll or .c file and function name")
    p_r1.add_argument("--cpu", default=None)
    p_r1.add_argument("--out", default=None, help="Optional directory to emit popt-r1-cert-v1 audit certificate")
    p_r1.add_argument("--force", action="store_true")
    p_r1.add_argument("--json", action="store_true")

    p_xf = _add_cmd(
        "suggest-transform",
        help="Synthesize & prove SIMD output-buffer transforms (contract: disjoint `restrict` in/out, 16B-aligned out)",
    )
    p_xf.add_argument("source", help="Path to C source or header")
    p_xf.add_argument("--fn", required=True)
    p_xf.add_argument("--bytes", type=int, default=16, choices=[16, 32, 64])
    p_xf.add_argument("--cpu", default=None)
    p_xf.add_argument("-I", "--include", action="append", default=[])
    p_xf.add_argument("--out", default=None)
    p_xf.add_argument("--force", action="store_true")
    p_xf.add_argument("--json", action="store_true")

    p_sc = _add_cmd(
        "setup-checkers",
        help="Download & SHA-256 verify pinned PulseEquiv verifier binaries into local cache",
    )
    p_sc.add_argument("--dir", default=None, help="Destination directory (default: ~/.cache/pulse-superopt/pulse-equiv/v0.10.2)")
    p_sc.add_argument("--archive", default=None, help="Optional local .tar.gz archive (requires --sha256)")
    p_sc.add_argument("--url", default=None, help="Optional HTTPS archive URL override")
    p_sc.add_argument("--sha256", default=None, help="Expected SHA-256 hex digest (defaults to pinned release digest)")
    p_sc.add_argument("--force", action="store_true")
    p_sc.add_argument("--allow-partial", action="store_true", help="Exit 0 even if pair-checker/span-checker are missing from archive")
    p_sc.add_argument("--json", action="store_true")

    p_rp = _add_cmd(
        "reprove",
        help="Re-prove an existing proof bundle under the current checker without re-searching",
    )
    p_rp.add_argument("--bundle", required=True, help="Existing pequiv-bundle-v1 or pequiv-span-bundle-v1 directory")
    p_rp.add_argument("--out", required=True, help="Output directory for the re-proved bundle")
    p_rp.add_argument("--cpu", default=None)
    p_rp.add_argument("--force", action="store_true")
    p_rp.add_argument("--json", action="store_true")

    p_mv = _add_cmd(
        "multiversion",
        help="Synthesize & F* LRAT-prove multi-ISA clones (SSE2/AVX2/AVX-512) with portable runtime dispatcher",
    )
    p_mv.add_argument("source", help="Path to portable scalar C source or header")
    p_mv.add_argument("--fn", required=True)
    p_mv.add_argument("--cpus", default="x86-64,x86-64-v3,znver5", help="Comma-separated x86-64 CPU targets")
    p_mv.add_argument("--bytes", type=int, default=16, choices=[16, 32, 64])
    p_mv.add_argument("--evidence", default="lhs-implied", choices=["lhs-implied", "user-asserted"])
    p_mv.add_argument("-I", "--include", action="append", default=[])
    p_mv.add_argument("--out", default=None, help="Output directory for dispatcher header & per-ISA proof bundles")
    p_mv.add_argument("--force", action="store_true")
    p_mv.add_argument("--json", action="store_true")

    p_pm = _add_cmd(
        "prove-mutant",
        help="Prove TMT-C mutant equivalence via F* LRAT or extract minimal counterexample for targeted-fuzzing",
    )
    p_pm.add_argument("--orig", nargs=2, metavar=("FILE", "FN"), required=True)
    p_pm.add_argument("--mutant", nargs=2, metavar=("FILE", "FN"), required=True)
    p_pm.add_argument("--bytes", type=int, default=0, help="Pointer window width in bytes (0 for scalar functions)")
    p_pm.add_argument("--footprint", default="lhs-implied", choices=["lhs-implied", "window"])
    p_pm.add_argument("-I", "--include", action="append", default=[])
    p_pm.add_argument("--cpu", default=None)
    p_pm.add_argument("--out", default=None, help="Optional directory to emit equivalent-mutant proof bundle")
    p_pm.add_argument("--force", action="store_true")
    p_pm.add_argument("--json", action="store_true")

    p_si = _add_cmd(
        "suggest-span-index",
        help="Synthesize arbitrary-length `size_t fn(const uint8_t *p, size_t len)` index scan with F* LRAT block proof",
    )
    p_si.add_argument("--prove-composition", action="store_true", help="Check generated 16/32B scan lemmas separately")
    p_si.add_argument("source", help="Path to C source or header")
    p_si.add_argument("--fn", required=True)
    p_si.add_argument("--bytes", type=int, default=16, choices=[16, 32, 64])
    p_si.add_argument("--cpu", default=None)
    p_si.add_argument("-I", "--include", action="append", default=[])
    p_si.add_argument("--out", default=None)
    p_si.add_argument("--force", action="store_true")
    p_si.add_argument("--json", action="store_true")

    p_st = _add_cmd(
        "suggest-span-transform",
        help="Synthesize arbitrary-length `void fn(const uint8_t *in, uint8_t *out, size_t len)` transform with F* LRAT block proof",
    )
    p_st.add_argument("source", help="Path to C source or header")
    p_st.add_argument("--fn", required=True)
    p_st.add_argument("--bytes", type=int, default=16, choices=[16, 32, 64])
    p_st.add_argument("--cpu", default=None)
    p_st.add_argument("-I", "--include", action="append", default=[])
    p_st.add_argument("--out", default=None)
    p_st.add_argument("--force", action="store_true")
    p_st.add_argument("--json", action="store_true")

    p_tl = _add_cmd(
        "ternlog",
        help="Synthesize 3-input Boolean expression to Zen 5 vpternlogd imm8 and F* LRAT-proved NEON vbsl/xor3",
    )
    p_tl.add_argument("--expr", required=True, help="3-variable bitwise expression (e.g. '((a & b) ^ ((~a) & c))')")
    p_tl.add_argument("--params", required=True, help="3 comma-separated variable names (e.g. 'a,b,c')")
    p_tl.add_argument("--cpu", default=None)
    p_tl.add_argument("--out", default=None)
    p_tl.add_argument("--force", action="store_true")
    p_tl.add_argument("--json", action="store_true")

    p_nd = _add_cmd(
        "narrow-div",
        help="Synthesize & F* LRAT-prove narrow-domain unsigned division `x / D => (x * M) >> S` under `x <= max_val`",
    )
    p_nd.add_argument("--divisor", type=int, required=True)
    p_nd.add_argument("--max-val", type=int, default=65535)
    p_nd.add_argument("--cpu", default=None)
    p_nd.add_argument("--out", default=None)
    p_nd.add_argument("--force", action="store_true")
    p_nd.add_argument("--json", action="store_true")

    p_tv = _add_cmd(
        "tv-validate",
        help="Final-artifact Translation Validation comparing original vs patched TU IR under exact compiler flags",
    )
    p_tv.add_argument("--orig", required=True, help="Original C source file")
    p_tv.add_argument("--patched", required=True, help="Patched C source file")
    p_tv.add_argument("--fn", required=True, help="Comma-separated target function name(s)")
    p_tv.add_argument("--bytes", type=int, default=16, help="Pointer window bytes (0 for scalar)")
    p_tv.add_argument("--footprint", default="lhs-implied", choices=["lhs-implied", "window"])
    p_tv.add_argument("--flag", action="append", default=[], help="C compiler flag (repeatable, e.g. --flag=-O3). Only -x c is supported.")
    p_tv.add_argument("--artifact", default=None, help="Optional final compiled object/binary path to SHA-256 bind")
    p_tv.add_argument("--cpu", default=None)
    p_tv.add_argument("--out", default=None)
    p_tv.add_argument("--force", action="store_true")
    p_tv.add_argument("--json", action="store_true")

    p_go = _add_cmd(
        "guarded-opt",
        help="Synthesize & unconditionally F* LRAT-prove runtime-guarded fast path `if (guard) fast else orig`",
    )
    p_go.add_argument("--expr", default=None, help="Original bitvector expression")
    p_go.add_argument("--fast-expr", default=None, help="Fast-path bitvector expression valid under --guard")
    p_go.add_argument("--guard", default=None, help="Runtime guard predicate (e.g. 'x <= 255')")
    p_go.add_argument("--params", default=None, help="Comma-separated parameter names (e.g. 'x')")
    p_go.add_argument("--width", type=int, default=32, choices=[32, 64])
    p_go.add_argument("--divisor", type=int, default=None, help="Shortcut: synthesize guarded narrow-div for x / D")
    p_go.add_argument("--max-val", type=int, default=65535, help="Fast-path upper bound for --divisor")
    p_go.add_argument("--fn-name", default="popt_guarded", help="Generated C function name")
    p_go.add_argument("--cpu", default=None)
    p_go.add_argument("--out", default=None)
    p_go.add_argument("--force", action="store_true")
    p_go.add_argument("--json", action="store_true")

    p_fs = _add_cmd(
        "fuse-scans",
        help="Fuse 2..4 read-only byte-scan predicates into a single-pass SIMD kernel with F* LRAT projection proofs",
    )
    p_fs.add_argument("source", help="Path to C source or header")
    p_fs.add_argument("--fns", required=True, help="Comma-separated 2..4 byte-scan function names")
    p_fs.add_argument("--mode", default="any", choices=["any", "mask"], help="Fusion mode: any (boolean bitflags) or mask (packed 16-bit lane masks)")
    p_fs.add_argument("--bytes", type=int, default=16, choices=[16, 32, 64])
    p_fs.add_argument("--evidence", default="lhs-implied", choices=["lhs-implied", "user-asserted"])
    p_fs.add_argument("--fused-name", default="popt_fused_scan")
    p_fs.add_argument("-I", "--include", action="append", default=[])
    p_fs.add_argument("--cpu", default=None)
    p_fs.add_argument("--out", default=None)
    p_fs.add_argument("--force", action="store_true")
    p_fs.add_argument("--json", action="store_true")

    p_scnt = _add_cmd(
        "suggest-span-count",
        help="Synthesize arbitrary-length SIMD byte-class count loop with F* LRAT block + 2-block additivity proofs (executes trusted local probe binary)",
    )
    p_scnt.add_argument("--prove-composition", action="store_true", help="Check generated 16/32B scan lemmas separately")
    p_scnt.add_argument("source", help="Path to C source or header containing `(const uint8_t *p, size_t len) -> size_t`")
    p_scnt.add_argument("--fn", required=True)
    p_scnt.add_argument("--bytes", type=int, default=16, metavar="{16,32}")
    p_scnt.add_argument("--max-verify", type=int, default=2)
    p_scnt.add_argument(
        "--assume-additive",
        action="store_true",
        help="Explicitly assert arbitrary-length count additivity (count(x++y) == count(x) + count(y))",
    )
    p_scnt.add_argument("-I", "--include", action="append", default=[])
    p_scnt.add_argument("--cpu", default=None)
    p_scnt.add_argument("--out", default=None)
    p_scnt.add_argument("--force", action="store_true")
    p_scnt.add_argument("--json", action="store_true")

    p_stf = _add_cmd(
        "suggest-stateful",
        help="Synthesize 16B stateful carry-in/carry-out SIMD block scan with F* LRAT 16B + 32B state+carry composition proofs (executes trusted local probe binary)",
    )
    p_stf.add_argument("source", help="Path to C source or header containing `uint32_t fn(const uint8_t *p, uint32_t carry_in)`")
    p_stf.add_argument("--fn", required=True)
    p_stf.add_argument("-I", "--include", action="append", default=[])
    p_stf.add_argument("--cpu", default=None)
    p_stf.add_argument("--out", default=None)
    p_stf.add_argument("--force", action="store_true")
    p_stf.add_argument("--json", action="store_true")

    p_mt = _add_cmd(
        "maintain",
        help="Audit persistent ProofCache against current compiler/checker (KEEP / REPROVE / RETIRE / RESEARCH / INVALID)",
    )
    p_mt.add_argument("--cache-dir", default=".pulse-opt-cache", help="ProofCache directory")
    p_mt.add_argument("--compdb", default=None, help="Optional compile_commands.json path")
    p_mt.add_argument("--apply", action="store_true", help="Atomically update bundles classified as REPROVE")
    p_mt.add_argument("--prune-retired", action="store_true", help="Move RETIRE entries out of active index into retired/")
    p_mt.add_argument("--reselect-perf", action="store_true", help="Flag stale performance measurements for reselection")
    p_mt.add_argument("--cpu", default=None)
    p_mt.add_argument("--json", action="store_true")

    p_scan = _add_cmd(
        "scan",
        help="Scan a C/C++/Rust repository with Clang AST typing + compile-check for actionable byte-scan loops",
    )
    p_scan.add_argument("target", help="File or directory to scan")
    p_scan.add_argument(
        "-I", "--include", action="append", default=[],
        help="Additional C/C++ header include directory (repeatable; used for Clang AST and compile-check)",
    )
    p_scan.add_argument(
        "--compile-commands", "--compdb", dest="compile_commands", default=None,
        help="Explicit path to compile_commands.json (overrides auto-discovery)",
    )
    p_scan.add_argument("--lang", default="auto", choices=["auto", "c", "rust"])
    p_scan.add_argument("--min-score", type=int, default=35)
    p_scan.add_argument("--all-candidates", action="store_true", help="Compile-check every candidate before limiting displayed results")
    p_scan.add_argument("--top", type=int, default=25)
    p_scan.add_argument("--include-simd", action="store_true", help="Include functions that already use SIMD intrinsics")
    p_scan.add_argument("--profile", default=None, help="Optional profile file (JSON or perf report --stdio) to rank by execution share")
    p_scan.add_argument("--no-ast", action="store_true", help="Disable Clang AST signature inspection (fall back to static regex)")
    p_scan.add_argument("--no-compile-check", action="store_true", help="Skip Clang compile+link verification of suggested candidates")
    p_scan.add_argument("--json", action="store_true")

    two = _add_cmd("suggest-rust-two-slice", help="Prove fixed-width Rust two-slice comparisons")
    two.add_argument("source")
    two.add_argument("--fn", required=True)
    two.add_argument("--op", choices=["bytes_eq", "ascii_ieq", "first_diff"], default="bytes_eq")
    two.add_argument("--bytes", type=int, choices=[8, 16], default=16)
    two.add_argument("--out", required=True)
    two.add_argument("--cpu")
    two.add_argument("--json", action="store_true")

    p_rs = _add_cmd(
        "suggest-rust",
        help="Synthesize & F* LRAT prove Rust byte-scan kernels via rustc --emit=llvm-ir (executes trusted local probe binary)",
    )
    p_rs.add_argument("source", help="Path to .rs source file")
    p_rs.add_argument("--fn", required=True, help="Target Rust function name")
    p_rs.add_argument("--bytes", type=int, default=16, choices=[16])
    p_rs.add_argument("--reduction", default="auto", choices=["auto", "any", "first", "count", "mask"])
    p_rs.add_argument("--max-verify", type=int, default=4)
    p_rs.add_argument("--cpu", default=None)
    p_rs.add_argument("--out", default=None)
    p_rs.add_argument("--force", action="store_true")
    p_rs.add_argument("--json", action="store_true")

    p_va = _add_cmd(
        "verify-asm",
        help="Verify emitted AArch64 machine code against probed byte-class spec via Z3 QF_BV (executes trusted local probe binary)",
    )
    p_va.add_argument("source", help="Path to C source or header")
    p_va.add_argument("--fn", required=True)
    p_va.add_argument("--bytes", type=int, default=16, choices=[16, 32])
    p_va.add_argument("--use-site", default="none", choices=sorted(USE_SITE_EXPRESSIONS))
    p_va.add_argument("--ref-source", default=None, help="Optional reference scalar C source to derive specification from (instead of self-probing)")
    p_va.add_argument("--ref-fn", default=None, help="Optional reference scalar function name for specification")
    p_va.add_argument("-I", "--include", action="append", default=[])
    p_va.add_argument("--cpu", default=None)
    p_va.add_argument("--json", action="store_true")

    p_sc = _add_cmd(
        "supercode",
        help="Verified SuperCoder: untrusted stochastic MCMC + pluggable LLM bitvector search gated by F* LRAT",
    )
    p_sc.add_argument("--expr", required=True, help="Target pure bitvector expression")
    p_sc.add_argument("--params", default="x", help="Comma-separated parameter names")
    p_sc.add_argument("--width", type=int, default=32, choices=[32, 64])
    p_sc.add_argument("--engine", default="mcmc", choices=["mcmc", "llm", "hybrid"])
    p_sc.add_argument("--steps", type=int, default=3000, help="MCMC steps")
    p_sc.add_argument("--max-insns", type=int, default=4, help="Max SSA instructions per MCMC candidate")
    p_sc.add_argument("--beta", type=float, default=1.5, help="MCMC inverse temperature")
    p_sc.add_argument("--seed", type=int, default=42)
    p_sc.add_argument("--llm-cmd", default=None, help="Trusted local LLM adapter command (JSON stdin/stdout)")
    p_sc.add_argument("--llm-rounds", type=int, default=4)
    p_sc.add_argument("--cpu", default=None)
    p_sc.add_argument("--out", default=None)
    p_sc.add_argument("--force", action="store_true")
    p_sc.add_argument("--json", action="store_true")

    p_cv = _add_cmd(
        "compute-verify",
        help="F* LRAT prove + solver-free replay built-in compute kernels (varint, bitpack, delta, Q4_0/Q4_K/Q8_0, CRC32C, xxHash, ChaCha20, SipHash)",
    )
    p_cv.add_argument("--domain", default="all", choices=["all", "varint", "bitpack", "delta", "quant", "crc", "hash", "crypto"])
    p_cv.add_argument("--kernel", default=None, help="Verify a single named compute kernel")
    p_cv.add_argument("--arch", default="arm64", choices=["arm64", "x86_64"])
    p_cv.add_argument("--cpu", default=None)
    p_cv.add_argument("--out", default=None, help="Optional directory to emit verified proof bundles")
    p_cv.add_argument("--force", action="store_true", help="Replace existing proof bundles")
    p_cv.add_argument("--json", action="store_true")

    p_elm = _add_cmd(
        "emit-llvm-manifest",
        help="Verify proof bundle + LHS binding and emit a fail-closed LLVM 22 PassPlugin manifest",
    )
    p_elm.add_argument("--bundle", required=True, help="Verified F* LRAT proof bundle directory")
    p_elm.add_argument("--source", required=True, help="C source file containing target LHS function")
    p_elm.add_argument("--fn", required=True, help="Target LHS function name")
    p_elm.add_argument("--plugin", required=True, help="Path to built libPulseSuperoptPass.dylib/.so")
    p_elm.add_argument("--out", required=True, help="Output manifest JSON path")
    p_elm.add_argument("--replace-mode", choices=["body", "callsite"], default="body")
    p_elm.add_argument("--use-site", default="none", choices=sorted(
        set(USE_SITE_EXPRESSIONS) | set(_CALLSITE_ALIASES) | set(_CALLSITE_ALIASES.values())))
    p_elm.add_argument("--allow-window", action="store_true", help="Explicitly opt in to bundles with footprint='window' (caller-guaranteed read window)")
    p_elm.add_argument("-I", "--include", action="append", default=[])
    p_elm.add_argument("--flag", action="append", default=[], help="Extra compiler flag (repeatable)")
    p_elm.add_argument("--cpu", default=None)
    p_elm.add_argument("--json", action="store_true")

    p_crc = _add_cmd("verify-crc-generic", help="Verify reflected K-way CRC and optional CRC32 folding over GF(2)")
    p_crc.add_argument("--poly", choices=sorted(CRC_POLYS), default="crc32c")
    p_crc.add_argument("--k-ways", type=int, choices=(2, 3, 4), default=3)
    p_crc.add_argument("--bytes", type=int, default=256)
    p_crc.add_argument("--pmull-fold", action="store_true")

    p_gf2 = _add_cmd(
        "verify-crc32c-3way",
        help="Prove 3-way pipelined CRC32C equivalence via GF(2) affine normal form (and optionally emit ARM64 C)",
    )
    p_gf2.add_argument("--bytes", type=int, default=1024, help="Message length in bytes to prove over all 2^(32+8*N) inputs")
    p_gf2.add_argument("--stripe", type=int, default=256, help="Per-stream stripe size in bytes (default: 256)")
    p_gf2.add_argument(
        "--state-arg", action="store_true",
        help="Emit streaming signature `uint32_t fn(uint32_t state, const uint8_t *p, size_t n)` with raw CRC32C register state (no final XOR)",
    )
    p_gf2.add_argument("--fn", default="crc32c_3way_arm64", help="Function name for emitted C kernel")
    p_gf2.add_argument("--force", action="store_true", help="Replace an existing regular C output file")
    p_gf2.add_argument("--emit-c", default=None, help="Optional path to write proved ARM64 3-way __crc32cd C kernel")
    p_gf2.add_argument("--json", action="store_true")

    p_dot = _add_cmd(
        "verify-dot-sdot",
        help="Prove ARM64 SDOT (vdotq_s32) Q8_0 int8 dot product via Z/2^32Z polynomial normal form",
    )
    p_dot.add_argument("--elems", type=int, default=1024, help="Number of int8 pairs to prove over all 2^(16*N) inputs")
    p_dot.add_argument("--ways", type=int, default=4, choices=[1, 2, 4], help="Parallel vdotq_s32 accumulator ways")
    p_dot.add_argument("--ir", default=None, help="Optional LLVM IR file to symbolically verify directly")
    p_dot.add_argument("--fn", default="dot64_sdot4", help="Function name inside --ir")
    p_dot.add_argument("--force", action="store_true", help="Replace an existing regular C output file")
    p_dot.add_argument("--emit-c", default=None, help="Optional path to write proved ARM64 4-way vdotq_s32 C kernel")
    p_dot.add_argument("--json", action="store_true")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in EXPERIMENTAL_COMMANDS:
        moved = raw_argv[0]
        print(
            f"note: '{moved}' has moved to 'pulse-opt experimental {moved}' (top-level alias deprecated in v2.6.0)",
            file=sys.stderr,
        )
        raw_argv = ["experimental", *raw_argv]

    # argparse otherwise treats a separate -O3 value as another option.
    if raw_argv[:2] == ["experimental", "prove-span-multiloop"]:
        for i in range(len(raw_argv) - 2, 1, -1):
            if raw_argv[i] == "--opt-level" and raw_argv[i + 1] in ("-O1", "-O3"):
                raw_argv[i:i + 2] = ["--opt-level=" + raw_argv[i + 1]]

    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        if exc.code == 2:
            return EXIT_ERROR
        raise
    if getattr(args, "pgs_key_file", None) is not None and not args.pgs_key_file.strip():
        print("error: --pgs-key-file requires a nonempty path", file=sys.stderr)
        return EXIT_ERROR
    eff_cmd = args.exp_cmd if args.cmd == "experimental" else args.cmd
    dispatch = {
        "inspect": cmd_inspect,
        "suggest": cmd_suggest,
        "suggest-transform": cmd_suggest_transform,
        "prove-span-multiloop": cmd_prove_span_multiloop,
        "suggest-span": cmd_suggest_span,
        "suggest-span-index": cmd_suggest_span_index,
        "suggest-span-transform": cmd_suggest_span_transform,
        "suggest-span-count": cmd_suggest_span_count,
        "suggest-stateful": cmd_suggest_stateful,
        "replay": cmd_replay,
        "replay-span": cmd_replay_span,
        "k2-learn": cmd_k2_learn,
        "k2-prove-rule": cmd_k2_prove_rule,
        "egraph": cmd_egraph,
        "cegis": cmd_cegis,
        "bench": cmd_bench,
        "emit-suite": cmd_emit_suite,
        "extract-kernel": cmd_extract_kernel,
        "emit-kernel": cmd_emit_kernel,
        "bench-caller": cmd_bench_caller,
        "build": cmd_build,
        "hybrid": cmd_hybrid,
        "refine": cmd_refine,
        "setup-checkers": cmd_setup_checkers,
        "doctor": cmd_doctor,
        "reprove": cmd_reprove,
        "multiversion": cmd_multiversion,
        "prove-mutant": cmd_prove_mutant,
        "ternlog": cmd_ternlog,
        "f64": cmd_fixed_kernel,
        "ct-prove": cmd_fixed_kernel,
        "narrow-div": cmd_narrow_div,
        "tv-validate": cmd_tv_validate,
        "guarded-opt": cmd_guarded_opt,
        "codec": cmd_codec,
        "multibyte": cmd_multibyte,
        "subseq": cmd_multibyte,
        "two-buf": cmd_two_buf,
        "partial-eval": cmd_partial_eval,
        "vertical-fuse": cmd_partial_eval,
        "guarded-buffer": cmd_guarded_buffer,
        "fuse-scans": cmd_fuse_scans,
        "maintain": cmd_maintain,
        "scan": cmd_scan,
        "suggest-rust": cmd_suggest_rust,
        "suggest-rust-two-slice": cmd_suggest_rust_two_slice,
        "verify-asm": cmd_verify_asm,
        "supercode": cmd_supercode,
        "compute-verify": cmd_compute_verify,
        "emit-llvm-manifest": cmd_emit_llvm_manifest,
        "verify-crc-generic": cmd_verify_crc_generic,
        "verify-crc32c-3way": cmd_verify_crc32c_3way,
        "verify-dot-sdot": cmd_verify_dot_sdot,
    }
    try:
        handler = dispatch.get(eff_cmd)
        if handler is None:
            print(f"error: unknown command {eff_cmd!r}", file=sys.stderr)
            return 4
        if eff_cmd in ("suggest-span-index", "suggest-span-count") and args.bytes not in (16, 32):
            if args.prove_composition or eff_cmd == "suggest-span-count":
                print(f"error: {eff_cmd} requires --bytes 16 or 32 for this request", file=sys.stderr)
                return EXIT_ERROR
        out = None
        if eff_cmd == "hybrid":
            out = args.verify or args.tune
        elif eff_cmd.startswith("suggest") or eff_cmd in (
            "prove-mutant", "fuse-scans", "codec", "multibyte", "subseq", "two-buf", "partial-eval", "vertical-fuse", "guarded-buffer"
        ):
            out = args.out
        if out:
            try:
                validate_safe_out_dir(Path(out), _suggest_inputs(args))
            except (ValueError, OSError, RuntimeError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_ERROR
        return handler(args)
    except (ToolchainError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except WrapperInlineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_UNPROVED


if __name__ == "__main__":
    raise SystemExit(main())
