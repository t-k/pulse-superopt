"""Proved multi-ISA dynamic dispatch synthesizer (`pulse-opt multiversion`).

Synthesizes per-ISA SIMD clones (e.g. x86-64 SSE2, x86-64-v3 AVX2, znver5 AVX-512) from a
single portable scalar C kernel, individually proves EVERY clone against the scalar spec via
F* LRAT + solver-free replay, verifies at the machine-code level that lower-ISA clones contain
zero higher-ISA (EVEX/AVX-512) instructions, and emits a portable C runtime dispatcher header.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from .assurance import make_assurance
from .reprove import kernel_dependencies, snapshot_inputs, validate_safe_out_dir, verify_inputs
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .g1_synth import AVX2_CPUS, AVX512_CPUS, CandidateSpec, extract_byte_truth_table, synthesize_candidates
from .ir_pipeline import KernelArtifact, compare_artifacts, compile_kernel, validate_c_identifier
from .toolchain import arch_for_cpu, load_toolchain

MULTIVERSION_SCHEMA = "popt-multiversion-v1"


def _target_attr_for_cpu(cpu: str) -> str:
    if cpu in AVX512_CPUS:
        return "avx512bw,avx512vl"
    if cpu in AVX2_CPUS:
        return "avx2"
    return "sse2"


def _runtime_guard_for_cpu(cpu: str) -> str | None:
    if cpu in AVX512_CPUS:
        return '__builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")'
    if cpu in AVX2_CPUS:
        return '__builtin_cpu_supports("avx2")'
    return None


def _cpu_priority(cpu: str) -> int:
    if cpu in AVX512_CPUS:
        return 3
    if cpu in AVX2_CPUS:
        return 2
    return 1


def _strip_includes(c_code: str) -> tuple[list[str], str]:
    incs: list[str] = []
    body_lines: list[str] = []
    for line in c_code.splitlines():
        if line.strip().startswith("#include"):
            incs.append(line.strip())
        else:
            body_lines.append(line)
    return incs, "\n".join(body_lines)


def synthesize_multiversion(
    source_path: Path,
    fn_name: str,
    cpus: list[str],
    *,
    width_bytes: int = 16,
    evidence: str = "lhs-implied",
    include_dirs: list[Path] | None = None,
    out_dir: Path | None = None,
    force: bool = False,
) -> dict:
    """Synthesize & individually F* LRAT prove multi-ISA clones and emit a runtime dispatcher header."""
    validate_c_identifier(fn_name, "fn_name")
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    if not cpus:
        raise ValueError("at least one CPU target is required")
    archs = {arch_for_cpu(c) for c in cpus}
    if len(archs) != 1 or next(iter(archs)) != "x86_64":
        raise ValueError(f"multiversion currently supports homogeneous x86-64 CPU lists, got {cpus}")

    src_resolved = source_path.resolve()
    if not src_resolved.is_file():
        raise FileNotFoundError(f"source not found: {src_resolved}")
    if out_dir is not None:
        _check_no_symlinks_in_path(out_dir)
        inputs = [source_path, src_resolved]
        for cpu in dict.fromkeys(cpus):
            inputs.extend(kernel_dependencies(src_resolved, include_dirs or [], load_toolchain(cpu_override=cpu)))
        snapshot = snapshot_inputs(inputs)
        out_dir = validate_safe_out_dir(out_dir, [*inputs, *(include_dirs or [])])
        if out_dir.exists() and not force:
            raise FileExistsError(f"output directory already exists (use --force): {out_dir}")

    fp_mode = "lhs-implied" if evidence == "lhs-implied" else "window"
    tc0 = load_toolchain(cpu_override=cpus[0])
    kind, hit_set = extract_byte_truth_table(
        src_resolved, fn_name, "none", tc0, include_dirs=include_dirs, width_bytes=width_bytes
    )
    bundle_tool = tc0.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {bundle_tool}")

    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"
    fuel = max(64, width_bytes * 4)

    clones: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="popt-mv-") as tmp_str:
        tmp = Path(tmp_str)
        stage = tmp / "stage"
        stage.mkdir(parents=True, exist_ok=True)

        # Deduplicate CPUs preserving order
        uniq_cpus = list(dict.fromkeys(cpus))
        for cpu in uniq_cpus:
            tc = load_toolchain(cpu_override=cpu)
            lhs = compile_kernel(
                source_path=src_resolved,
                fn_name=fn_name,
                use_site="none",
                out_dir=tmp / f"lhs_{cpu}",
                toolchain=tc,
                include_dirs=include_dirs,
                wrapper_sym="pulse_opt_target",
            )
            raw_cands = synthesize_candidates(
                kind, hit_set, fn_name="pulse_opt_cand", arch=tc.arch, cpu=cpu, width_bytes=width_bytes
            )
            ranked: list[tuple[tuple[int, int], CandidateSpec, KernelArtifact, dict]] = []
            for idx, cand in enumerate(raw_cands):
                c_hdr = tmp / f"cand_{cpu}_{idx}.h"
                c_hdr.write_text(cand.c_code, encoding="utf-8")
                try:
                    rhs = compile_kernel(
                        source_path=c_hdr,
                        fn_name="pulse_opt_cand",
                        use_site="none",
                        out_dir=tmp / f"rhs_{cpu}_{idx}",
                        toolchain=tc,
                        wrapper_sym="pulse_opt_target",
                    )
                except Exception:
                    continue
                # Fail-closed ISA safety gate: non-AVX-512 targets MUST have zero EVEX/AVX-512 instructions
                if cpu not in AVX512_CPUS and rhs.features.avx512_insns > 0:
                    continue
                cmp = compare_artifacts(lhs, rhs)
                if cmp["backend_undo"]:
                    continue
                ranked.append(((rhs.features.insn_count, rhs.features.code_bytes), cand, rhs, cmp))
            ranked.sort(key=lambda x: x[0])

            winner: dict | None = None
            for _, cand, rhs, cmp in ranked[:3]:
                b_rel = f"bundle_{cpu}_{cand.name}"
                b_stage = stage / b_rel
                p_res = _run_bounded(
                    [
                        sys.executable,
                        str(bundle_tool),
                        "--root",
                        str(tc.pulse_equiv_root),
                        "prove-pair",
                        "--a",
                        str(lhs.ll_path),
                        "pulse_opt_target",
                        "--b",
                        str(rhs.ll_path),
                        "pulse_opt_target",
                        "--bytes",
                        str(width_bytes),
                        "--fuel",
                        str(fuel),
                        "--footprint",
                        fp_mode,
                        "--emit-bundle",
                        str(b_stage),
                    ],
                    timeout=60,
                )
                if p_res.timed_out or p_res.returncode != 0 or "verdict: Equal (checked)" not in p_res.stdout:
                    continue
                r_res = _run_bounded(
                    [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(b_stage)],
                    env=env_nosolver,
                    timeout=30,
                )
                if r_res.timed_out or r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
                    continue
                winner = {
                    "cpu": cpu,
                    "target_attr": _target_attr_for_cpu(cpu),
                    "candidate": cand.name,
                    "c_code": cand.c_code,
                    "lhs_insns": lhs.features.insn_count,
                    "rhs_insns": rhs.features.insn_count,
                    "code_bytes": rhs.features.code_bytes,
                    "avx512_insns": rhs.features.avx512_insns,
                    "proof_verdict": "Equal (checked+replayed)",
                    "bundle_dir": str(out_dir / b_rel) if out_dir else None,
                }
                break
            if winner is not None:
                clones.append(winner)

        # Build single portable C multi-version dispatcher header ordered highest ISA -> baseline
        ordered = sorted(clones, key=lambda c: _cpu_priority(c["cpu"]), reverse=True)
        if not ordered:
            raise ValueError(f"multiversion failed: no ISA clone could be proved for {fn_name}")
        has_baseline = any(_runtime_guard_for_cpu(c["cpu"]) is None for c in ordered)
        if not has_baseline:
            raise ValueError(
                "multiversion requires a proved unguarded baseline clone (e.g. 'x86-64') "
                "to prevent SIGILL on CPUs lacking AVX2/AVX-512"
            )
        all_incs: list[str] = ["#include <stdint.h>"]
        clone_defs: list[str] = []
        dispatch_branches: list[str] = []

        for c in ordered:
            cpu_slug = re.sub(r"[^A-Za-z0-9_]", "_", c["cpu"])
            clone_fn = f"{fn_name}__popt_{cpu_slug}"
            incs, body = _strip_includes(c["c_code"])
            for inc in incs:
                if inc not in all_incs:
                    all_incs.append(inc)
            renamed = re.sub(r"\bpulse_opt_cand\b", clone_fn, body)
            attr = f'__attribute__((target("{c["target_attr"]}")))\n'
            clone_defs.append(f"/* Proved Equal (F* LRAT) for {c['cpu']}: {c['candidate']} ({c['lhs_insns']}->{c['rhs_insns']} insns) */\n{attr}{renamed}")
            guard = _runtime_guard_for_cpu(c["cpu"])
            if guard:
                dispatch_branches.append(f"  if ({guard}) return {clone_fn}(p);")
            else:
                dispatch_branches.append(f"  return {clone_fn}(p);")

        header_text = (
            "/* Auto-generated by pulse-superopt multiversion (every clone F* LRAT proved) */\n"
            + "\n".join(all_incs)
            + "\n\n"
            + "\n\n".join(clone_defs)
            + "\n\n"
            + f"static inline uint32_t {fn_name}_dispatch(const uint8_t *p) {{\n"
            + "\n".join(dispatch_branches)
            + "\n}\n"
        )

        # SF-4: Recompile the final generated dispatcher header under lowest baseline ISA (`x86-64`)
        # and audit machine code of the resolver and every clone to ensure zero ISA leakage.
        tc_base = load_toolchain(cpu_override="x86-64")
        audit_c = tmp / "mv_isa_audit.c"
        audit_o = tmp / "mv_isa_audit.o"
        # Force each clone & resolver to stay out-of-line so objdump can audit each symbol independently
        non_inline_clones = [
            re.sub(r"\bstatic\s+inline\b", "__attribute__((noinline)) static", cd, count=1) for cd in clone_defs
        ]
        audit_src = (
            "\n".join(all_incs)
            + "\n\n"
            + "\n\n".join(non_inline_clones)
            + "\n\n"
            + "__attribute__((noinline)) uint32_t popt_mv_resolver(const uint8_t *p) {\n"
            + "\n".join(dispatch_branches)
            + "\n}\n"
        )
        audit_c.write_text(audit_src, encoding="utf-8")
        a_res = _run_bounded(tc_base.clang_base_flags() + ["-c", str(audit_c), "-o", str(audit_o)], timeout=20)
        if a_res.timed_out or a_res.returncode != 0:
            raise ValueError(f"multiversion final dispatcher failed baseline x86-64 compile: {a_res.stderr[:200]}")

        od_res = _run_bounded([str(tc_base.objdump), "-d", str(audit_o)], timeout=15)
        if od_res.timed_out or od_res.returncode != 0:
            raise ValueError("multiversion final dispatcher objdump failed")

        # Split disassembly per symbol (strip Mach-O leading '_' only on Darwin so ELF/Mach-O both match)
        # Keep raw instruction bytes so EVEX prefix byte `62` is also caught even for XMM/YMM-only EVEX ops.
        is_darwin = os.uname().sysname == "Darwin"
        sym_insns: dict[str, list[tuple[str, str]]] = {}
        cur_sym: str | None = None
        for line in od_res.stdout.splitlines():
            sm = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:", line.strip())
            if sm:
                raw_sym = sm.group(1)
                cur_sym = raw_sym[1:] if (is_darwin and raw_sym.startswith("_")) else raw_sym
                sym_insns[cur_sym] = []
            elif cur_sym is not None and "\t" in line:
                parts = line.split("\t")
                raw_hex = parts[1].strip().lower() if len(parts) >= 2 else ""
                disasm = parts[2].strip().lower() if len(parts) >= 3 else raw_hex
                sym_insns[cur_sym].append((raw_hex, disasm))

        # Reject AVX/AVX2/AVX-512, BMI/BMI2/LZCNT/FMA instructions in baseline, and AVX-512/EVEX/BMI2/FMA in AVX2-only clones
        baseline_forbidden_re = re.compile(
            r"\b(ymm\d+|zmm\d+|k[0-7]|v[a-z0-9]+|tzcnt|lzcnt|blsi|blsr|blsmsk|bzhi|pext|pdep|shlx|shrx|sarx|rorx|mulx)\b|\{evex\}"
        )
        avx512_or_extra_re = re.compile(
            r"\b(zmm\d+|k[0-7]|kortest[a-z]*|kmov[a-z]*|vfmadd[a-z0-9]*|vfmsub[a-z0-9]*|pext|pdep|bzhi)\b|\{evex\}"
        )

        def _has_evex_byte(raw_hex: str) -> bool:
            toks = raw_hex.split()
            return bool(toks and toks[0] == "62")

        isa_audit: list[dict] = []
        dispatcher_verified = True

        # Check resolver itself (must be pure baseline x86-64)
        res_lines = sym_insns.get("popt_mv_resolver", [])
        res_viols = [dis for raw_h, dis in res_lines if baseline_forbidden_re.search(dis) or _has_evex_byte(raw_h)]
        if not res_lines or res_viols:
            dispatcher_verified = False
        isa_audit.append({"symbol": "popt_mv_resolver", "required_isa": "x86-64", "ok": bool(res_lines) and not res_viols, "violations": res_viols[:3]})

        for c in ordered:
            cpu_slug = re.sub(r"[^A-Za-z0-9_]", "_", c["cpu"])
            clone_fn = f"{fn_name}__popt_{cpu_slug}"
            guard = _runtime_guard_for_cpu(c["cpu"])
            cl_lines = sym_insns.get(clone_fn, [])
            viols: list[str] = []
            if guard is None:
                viols = [dis for raw_h, dis in cl_lines if baseline_forbidden_re.search(dis) or _has_evex_byte(raw_h)]
            elif "avx512" not in guard:
                viols = [dis for raw_h, dis in cl_lines if avx512_or_extra_re.search(dis) or _has_evex_byte(raw_h)]
            ok_c = bool(cl_lines) and not viols
            if not ok_c:
                dispatcher_verified = False
            isa_audit.append({"symbol": clone_fn, "cpu": c["cpu"], "guard": guard or "baseline", "ok": ok_c, "violations": viols[:3]})

        if not dispatcher_verified:
            raise ValueError(f"multiversion final dispatcher ISA audit failed: {isa_audit}")

        result = {
            "schema": MULTIVERSION_SCHEMA,
            "source": str(src_resolved),
            "fn": fn_name,
            "width_bytes": width_bytes,
            "evidence": evidence,
            "footprint_mode": fp_mode,
            "requested_cpus": uniq_cpus,
            "dispatcher_verified": dispatcher_verified,
            "isa_audit": isa_audit,
            "assurance": make_assurance(
                "certificate_checked",
                f"fixed_width_{width_bytes}B_multiversion_clones_and_baseline_isa_audit",
                [f"footprint_mode={fp_mode}", "runtime_dispatch_via___builtin_cpu_supports"],
            ),
            "verified_clones": [
                {k: v for k, v in c.items() if k != "c_code"} for c in ordered
            ],
            "dispatch_header": str(out_dir / f"{fn_name}_multiversion.h") if out_dir else None,
        }

        if out_dir is not None:
            (stage / f"{fn_name}_multiversion.h").write_text(header_text, encoding="utf-8")
            (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            verify_inputs(snapshot)
            publish_bundle_dir(stage, out_dir, force=force)

    return result
