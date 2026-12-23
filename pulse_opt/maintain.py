"""Compiler-upgrade optimization maintenance (`pulse-opt maintain`).

Evaluates entries stored in a persistent `ProofCache` against the current compiler
and PulseEquiv toolchain, classifying every cached optimization into one of:

- `KEEP`     : Solver-free proof replay passes AND candidate still improves over current `-O3`.
- `REPROVE`  : Replay failed (e.g. checker upgrade) but re-proving from `a.ll`/`b.ll` succeeds
               and the candidate still improves (atomically updated when `--apply` is set).
- `RETIRE`   : Current compiler now matches or beats the candidate (Backend-Undo or non-improving
               code size & instruction count). Optionally archived when `--prune-retired` is set.
- `RESEARCH` : Candidate no longer improves under current compiler and re-synthesis is recommended.
- `INVALID`  : Missing/symlinked/corrupted bundle or proof failure.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from .build_driver import ProofCache, _canonical_ir_sha256, _open_nofollow
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .ir_pipeline import _extract_machine_fingerprint, compile_kernel
from .reprove import reprove_bundle
from .toolchain import Toolchain

MAINTAIN_SCHEMA = "popt-maintain-report-v1"


def _compile_ll_to_obj_features(ll_path: Path, symbol: str, tc: Toolchain, tmp: Path, tag: str) -> tuple[bool, int, int, str]:
    """Lower an LLVM IR file to an object file using the current compiler and extract machine-code features."""
    o_path = tmp / f"{tag}.o"
    cmd = tc.clang_base_flags() + ["-x", "ir", "-c", str(ll_path), "-o", str(o_path)]
    res = _run_bounded(cmd, timeout=20)
    if res.timed_out or res.returncode != 0:
        return False, 0, 0, ""
    try:
        _, feat, fp = _extract_machine_fingerprint(tc.objdump, o_path, symbol)
        return True, feat.insn_count, feat.code_bytes, fp
    except Exception:
        return False, 0, 0, ""


def _replay_bundle_nosolver(bundle_dir: Path, tc: Toolchain, timeout: int = 20) -> tuple[bool, str]:
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"
    res = _run_bounded(
        [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(bundle_dir)],
        timeout=timeout,
        env=env_nosolver,
    )
    if res.timed_out:
        return False, "replay_timeout"
    if res.returncode == 0 and "verdict: Equal (replayed)" in res.stdout:
        return True, "Equal (replayed)"
    out = (res.stdout + "\n" + res.stderr).strip()
    return False, out.splitlines()[-1] if out else f"exit={res.returncode}"


def _load_compdb_files(compdb_path: Path) -> set[str]:
    _check_no_symlinks_in_path(compdb_path)
    raw = json.loads(compdb_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("compile_commands.json must be a JSON array")
    files: set[str] = set()
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("file"), str):
            base = Path(item["directory"]) if isinstance(item.get("directory"), str) else compdb_path.parent
            p = Path(item["file"])
            if not p.is_absolute():
                p = (base / p).resolve()
            files.add(str(p))
    return files


def maintain_cache(
    cache_dir: Path,
    tc: Toolchain,
    *,
    compdb_path: Path | None = None,
    apply_reprove: bool = False,
    prune_retired: bool = False,
    timeout: int = 25,
) -> dict:
    """Audit and maintain all entries in a persistent `ProofCache` under the current toolchain."""
    cache = ProofCache(cache_dir)
    compdb_files: set[str] | None = _load_compdb_files(compdb_path) if compdb_path is not None else None

    if not cache.root.exists() or (not cache.index_path.exists() and not cache.index_path.is_symlink()):
        return {
            "schema": MAINTAIN_SCHEMA,
            "cache_dir": str(cache.root),
            "cpu": tc.cpu,
            "arch": tc.arch,
            "compdb_files_count": len(compdb_files) if compdb_files is not None else None,
            "apply_reprove": apply_reprove,
            "prune_retired": prune_retired,
            "total_entries": 0,
            "summary": {"KEEP": 0, "REPROVE": 0, "RETIRE": 0, "RESEARCH": 0, "INVALID": 0},
            "entries": [],
        }

    # Read snapshot under shared lock
    fd = _open_nofollow(cache.lock_path, os.O_CREAT | os.O_RDWR)
    with os.fdopen(fd, "r+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
        try:
            idx = cache._read_index_unlocked()
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    entries_map = idx.get("entries", {})
    report_entries: list[dict] = []
    counts = {"KEEP": 0, "REPROVE": 0, "RETIRE": 0, "RESEARCH": 0, "INVALID": 0}
    to_reprove_publish: list[tuple[str, Path, dict]] = []
    to_prune: list[tuple[str, dict]] = []

    with tempfile.TemporaryDirectory(prefix="popt-maintain-") as tmp_str:
        tmp = Path(tmp_str)
        for key, entry in sorted(entries_map.items()):
            if not isinstance(entry, dict):
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": str(key),
                        "fn_name": "",
                        "candidate": "",
                        "status": "INVALID",
                        "reason": "corrupted_index_entry_not_object",
                    }
                )
                continue
            fn_name = str(entry.get("fn_name", ""))
            cand_name = str(entry.get("candidate", ""))
            try:
                b_dir = cache.bundle_path_for_key(key)
            except ValueError as exc:
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": key,
                        "fn_name": fn_name,
                        "candidate": cand_name,
                        "status": "INVALID",
                        "reason": str(exc),
                    }
                )
                continue

            manifest_p = b_dir / "manifest.json"
            a_ll = b_dir / "a.ll"
            b_ll = b_dir / "b.ll"
            if (
                not b_dir.is_dir()
                or b_dir.is_symlink()
                or not manifest_p.is_file()
                or manifest_p.is_symlink()
                or not a_ll.is_file()
                or a_ll.is_symlink()
                or not b_ll.is_file()
                or b_ll.is_symlink()
            ):
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": key,
                        "fn_name": fn_name,
                        "candidate": cand_name,
                        "status": "INVALID",
                        "reason": "missing_or_symlinked_bundle_files",
                    }
                )
                continue

            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                a_sym = str(manifest.get("fn_a") or manifest.get("a_fn") or "pulse_opt_target")
                b_sym = str(manifest.get("fn_b") or manifest.get("b_fn") or "pulse_opt_target")
            except Exception as exc:
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": key,
                        "fn_name": fn_name,
                        "candidate": cand_name,
                        "status": "INVALID",
                        "reason": f"corrupted_manifest: {exc}",
                    }
                )
                continue

            # 1. Re-evaluate machine code under current Clang
            e_tmp = tmp / f"e_{key}"
            e_tmp.mkdir(parents=True, exist_ok=True)
            ok_a, insns_a, bytes_a, fp_a = _compile_ll_to_obj_features(a_ll, a_sym, tc, e_tmp, "lhs")
            ok_b, insns_b, bytes_b, fp_b = _compile_ll_to_obj_features(b_ll, b_sym, tc, e_tmp, "rhs")

            # If candidate C code is stored, recompile with current Clang and bind its IR to bundle b.ll
            c_code = entry.get("c_code")
            c_code_ir_mismatch = False
            if isinstance(c_code, str) and c_code.strip():
                try:
                    c_hdr = e_tmp / "cand.h"
                    c_hdr.write_text(c_code, encoding="utf-8")
                    rhs_art = compile_kernel(
                        source_path=c_hdr,
                        fn_name="pulse_opt_cand",
                        use_site="none",
                        out_dir=e_tmp / "rhs_c",
                        toolchain=tc,
                        wrapper_sym="pulse_opt_target",
                    )
                    if rhs_art.ll_path is None or _canonical_ir_sha256(Path(rhs_art.ll_path)) != _canonical_ir_sha256(b_ll):
                        c_code_ir_mismatch = True
                    ok_b = True
                    insns_b = rhs_art.features.insn_count
                    bytes_b = rhs_art.features.code_bytes
                    fp_b = rhs_art.machine_code_sha256
                except Exception:
                    c_code_ir_mismatch = True

            if c_code_ir_mismatch:
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": key,
                        "fn_name": fn_name,
                        "candidate": cand_name,
                        "status": "INVALID",
                        "reason": "stored_c_code_ir_mismatch_with_bundle_b_ll",
                    }
                )
                continue

            if not (ok_a and ok_b):
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": key,
                        "fn_name": fn_name,
                        "candidate": cand_name,
                        "status": "INVALID",
                        "reason": "failed_to_lower_ir_under_current_compiler",
                    }
                )
                continue

            backend_undo = bool(fp_a) and fp_a == fp_b
            new_insn_delta = insns_b - insns_a
            new_bytes_delta = bytes_b - bytes_a
            still_improves = (not backend_undo) and (new_insn_delta < 0 or new_bytes_delta < 0)

            # 2. Check existing proof replay (solver-free)
            replayed, replay_note = _replay_bundle_nosolver(b_dir, tc, timeout=timeout)

            status: str
            reason: str
            action_taken = "none"

            if not replayed:
                # Attempt reprove under current checker
                reproved_dir = e_tmp / "reproved"
                try:
                    rp_res = reprove_bundle(b_dir, reproved_dir, tc, force=True)
                    if not isinstance(rp_res, dict) or not rp_res.get("replayed"):
                        raise RuntimeError(f"reprove did not confirm solver-free replay: {rp_res}")
                    if not still_improves:
                        status = "RETIRE"
                        reason = "backend_undo_or_non_improving_after_reprove"
                        if prune_retired:
                            to_prune.append((key, dict(entry)))
                            action_taken = "pruned_to_retired"
                    else:
                        status = "REPROVE"
                        reason = f"replay_failed({replay_note})_but_reproved_cleanly"
                        if apply_reprove:
                            to_reprove_publish.append((key, reproved_dir, dict(entry)))
                            action_taken = "reproved_and_updated"
                except Exception as exc:
                    status = "INVALID"
                    reason = f"replay_and_reprove_failed: {exc}"
            else:
                if backend_undo:
                    status = "RETIRE"
                    reason = "backend_undo_current_compiler_matches_candidate"
                    if prune_retired:
                        to_prune.append((key, dict(entry)))
                        action_taken = "pruned_to_retired"
                elif not still_improves:
                    status = "RESEARCH" if (new_insn_delta > 0 and new_bytes_delta > 0) else "RETIRE"
                    reason = (
                        f"candidate_regressed_under_current_compiler(insns={new_insn_delta:+d}, bytes={new_bytes_delta:+d})"
                        if status == "RESEARCH"
                        else f"no_longer_improves(insns={new_insn_delta:+d}, bytes={new_bytes_delta:+d})"
                    )
                    if status == "RETIRE" and prune_retired:
                        to_prune.append((key, dict(entry)))
                        action_taken = "pruned_to_retired"
                else:
                    status = "KEEP"
                    reason = f"proof_valid_and_improving(insns={new_insn_delta:+d}, bytes={new_bytes_delta:+d})"

            counts[status] += 1
            report_entries.append(
                {
                    "cache_key": key,
                    "fn_name": fn_name,
                    "use_site": entry.get("use_site", "none"),
                    "candidate": cand_name,
                    "status": status,
                    "reason": reason,
                    "action_taken": action_taken,
                    "old_insn_delta": entry.get("insn_delta"),
                    "new_insn_delta": new_insn_delta,
                    "old_bytes_delta": entry.get("bytes_delta"),
                    "new_bytes_delta": new_bytes_delta,
                    "backend_undo": backend_undo,
                    "replayed": replayed,
                }
            )

        # Apply mutations atomically under exclusive lock if requested
        if to_reprove_publish or to_prune:
            fd_w = _open_nofollow(cache.lock_path, os.O_CREAT | os.O_RDWR)
            with os.fdopen(fd_w, "r+", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    cur_idx = cache._read_index_unlocked()
                    for key, staged_dir, snap_entry in to_reprove_publish:
                        if cur_idx["entries"].get(key) != snap_entry:
                            continue
                        target_b = cache.bundle_path_for_key(key)
                        publish_bundle_dir(staged_dir, target_b, force=True)
                    moved_bundles: list[tuple[Path, Path]] = []
                    if to_prune:
                        retired_dir = cache.root / "retired"
                        if retired_dir.is_symlink():
                            raise ValueError(f"refusing symlink retired dir: {retired_dir}")
                        retired_dir.mkdir(exist_ok=True)
                        for key, snap_entry in to_prune:
                            if cur_idx["entries"].get(key) != snap_entry:
                                continue
                            cur_idx["entries"].pop(key, None)
                            moved_bundles.append((cache.bundle_path_for_key(key), retired_dir / key))
                    # Atomically persist updated index FIRST so an index-write failure never leaves dangling references
                    cache._write_index_unlocked(cur_idx)
                    for src_b, dst_b in moved_bundles:
                        if src_b.is_dir() and not src_b.is_symlink():
                            if dst_b.exists():
                                shutil.rmtree(dst_b)
                            shutil.move(str(src_b), str(dst_b))
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    return {
        "schema": MAINTAIN_SCHEMA,
        "cache_dir": str(cache.root),
        "cpu": tc.cpu,
        "arch": tc.arch,
        "compdb_files_count": len(compdb_files) if compdb_files is not None else None,
        "apply_reprove": apply_reprove,
        "prune_retired": prune_retired,
        "total_entries": len(report_entries),
        "summary": counts,
        "entries": report_entries,
    }
