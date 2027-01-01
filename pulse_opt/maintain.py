"""Compiler-upgrade optimization maintenance (`pulse-opt maintain`).

Evaluates entries stored in a persistent `ProofCache` against the current compiler
and PulseEquiv toolchain, classifying every cached optimization into one of:

- `KEEP`     : Solver-free proof replay passes AND candidate still improves over current `-O3`.
- `REPROVE`  : Replay failed (e.g. checker upgrade) but re-proving from `a.ll`/`b.ll` succeeds
               and the candidate still improves (atomically updated when `--apply` is set).
- `RETIRE`   : Current compiler now matches or beats the candidate (Backend-Undo or non-improving
               code size & instruction count). Optionally archived when `--prune-retired` is set.
- `RESEARCH` : Candidate no longer improves under current compiler and re-synthesis is recommended.
- `RESELECT`: Re-run measured selection after a toolchain change.
- `INVALID`  : Missing/symlinked/corrupted bundle or proof failure.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from .build_driver import ProofCache, _canonical_ir_sha256, _open_nofollow, _toolchain_fingerprint
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded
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


def _check_manifest(path: Path, entry: dict) -> dict[str, str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or symlinked manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    evidence = entry.get("evidence")
    if evidence not in ("lhs-implied", "user-asserted", "pal-derived"):
        raise ValueError("unknown cache evidence")
    mode = entry.get("footprint_mode", "lhs-implied" if evidence == "lhs-implied" else "window")
    if (not isinstance(manifest, dict) or manifest.get("schema") != "pequiv-bundle-v1"
            or manifest.get("fn_a") != "pulse_opt_target" or manifest.get("fn_b") != "pulse_opt_target"
            or type(entry.get("width_bytes")) is not int or type(manifest.get("bytes")) is not int
            or manifest["bytes"] != entry["width_bytes"] or mode not in ("lhs-implied", "window")
            or (evidence == "lhs-implied" and mode != "lhs-implied") or manifest.get("footprint") != mode):
        raise ValueError("manifest does not match cache proof conditions")
    hashes = {}
    for side, role in (("a", "lhs"), ("b", "rhs")):
        fields = (f"{side}_ll_sha256", f"{side}_sha256", f"{role}_ir_sha256")
        recorded = [obj[field] for obj in (manifest, entry) for field in fields if field in obj]
        actual = hashlib.sha256((path.parent / f"{side}.ll").read_bytes()).hexdigest()
        if not recorded or any(value != actual for value in recorded):
            raise ValueError(f"missing or mismatched {side}.ll SHA-256")
        hashes[side] = actual
    return hashes


def _reproved_key(cache: ProofCache, key: str, entry: dict, proof: dict, tc: Toolchain) -> str | None:
    old = proof.get("old_checker_id")
    if old and old == proof.get("new_checker_id"):
        return key
    # Legacy entries lack the preprocessed source digest needed to change keys.
    pp = entry.get("pp_sha256")
    if not isinstance(pp, str) or not re.fullmatch("[0-9a-f]{64}", pp):
        return None
    if not all(isinstance(entry.get(k), str) and entry[k] for k in ("fn_name", "use_site", "objective", "evidence")):
        return None
    if entry.get("cpu") != tc.cpu or type(entry.get("width_bytes")) is not int:
        return None
    fresh = cache.make_key(pp, entry["fn_name"], entry["use_site"], tc.cpu, entry["objective"],
                           entry["evidence"], _toolchain_fingerprint(tc), entry["width_bytes"], entry.get("lang", "c"))
    # The aggregate fingerprint cannot distinguish a checker upgrade from
    # a concurrent compiler change. Replaying stored IR cannot justify a new key.
    return key if fresh == key else None


def maintain_cache(
    cache_dir: Path,
    tc: Toolchain,
    *,
    compdb_path: Path | None = None,
    apply_reprove: bool = False,
    prune_retired: bool = False,
    reselect_perf: bool = False,
    timeout: int = 25,
) -> dict:
    """Audit and maintain all entries in a persistent `ProofCache` under the current toolchain."""
    counts = {"KEEP": 0, "REPROVE": 0, "RETIRE": 0, "RESEARCH": 0, "INVALID": 0}
    if reselect_perf:
        counts["RESELECT"] = 0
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
            "summary": counts,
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
    current_fp = None
    to_reprove_publish: list[tuple[str, str, Path, dict, dict]] = []
    to_prune: list[tuple[str, dict]] = []

    with tempfile.TemporaryDirectory(prefix="popt-maintain-") as tmp_str:
        tmp = Path(tmp_str)
        for key, entry in sorted(entries_map.items()):
            perf = entry.get("perf_summary") if isinstance(entry, dict) else None
            perf_status = "none"
            if isinstance(perf, dict) and isinstance(perf.get("compiler_fingerprint"), str) and perf["compiler_fingerprint"]:
                if current_fp is None:
                    current_fp = _toolchain_fingerprint(tc)
                perf_status = "preserved" if perf["compiler_fingerprint"] == current_fp else "stale_compiler"
            reselect = reselect_perf and perf_status == "stale_compiler"
            if not isinstance(entry, dict):
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": str(key),
                        "fn_name": "",
                        "candidate": "",
                        "status": "INVALID",
                        "perf_status": perf_status,
                        "reason": "corrupted_index_entry_not_object",
                    }
                )
                continue
            fn_name = str(entry.get("fn_name", ""))
            cand_name = str(entry.get("candidate", ""))
            try:
                b_dir = cache.bundle_for_entry(key, entry)
            except ValueError as exc:
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": key,
                        "fn_name": fn_name,
                        "candidate": cand_name,
                        "status": "INVALID",
                        "perf_status": perf_status,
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
                        "perf_status": perf_status,
                        "reason": "missing_or_symlinked_bundle_files",
                    }
                )
                continue

            try:
                original_ir = _check_manifest(manifest_p, entry)
                a_sym = b_sym = "pulse_opt_target"
            except Exception as exc:
                counts["INVALID"] += 1
                report_entries.append(
                    {
                        "cache_key": key,
                        "fn_name": fn_name,
                        "candidate": cand_name,
                        "status": "INVALID",
                        "perf_status": perf_status,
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
                        "perf_status": perf_status,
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
                        "perf_status": perf_status,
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

            measured_winner = perf_status == "preserved" or reselect
            if not replayed:
                # Attempt reprove under current checker
                reproved_dir = e_tmp / "reproved"
                try:
                    if _check_manifest(manifest_p, entry) != original_ir:
                        raise ValueError("IR changed before reproof")
                    rp_res = reprove_bundle(b_dir, reproved_dir, tc, force=True)
                    if not isinstance(rp_res, dict) or not rp_res.get("replayed"):
                        raise RuntimeError(f"reprove did not confirm solver-free replay: {rp_res}")
                    if _check_manifest(reproved_dir / "manifest.json", entry) != original_ir:
                        raise ValueError("IR changed during reproof")
                    if not still_improves and not measured_winner:
                        status = "RETIRE"
                        reason = "backend_undo_or_non_improving_after_reprove"
                        if prune_retired:
                            to_prune.append((key, dict(entry)))
                            action_taken = "pruned_to_retired"
                    else:
                        status = "REPROVE"
                        reason = f"replay_failed({replay_note})_but_reproved_cleanly"
                        if apply_reprove:
                            new_key = _reproved_key(cache, key, entry, rp_res, tc)
                            if new_key is None:
                                action_taken = "needs_rebuild"
                                reason = "checker_changed_without_verified_current_lhs"
                            else:
                                updated = dict(entry, tv_verified=None, tv_reason="", perf_verified=False,
                                               insn_delta=new_insn_delta, bytes_delta=new_bytes_delta)
                                to_reprove_publish.append((key, new_key, reproved_dir, dict(entry), updated))
                                action_taken = "reproved_and_updated"
                except Exception as exc:
                    status = "INVALID"
                    reason = f"replay_and_reprove_failed: {exc}"
            else:
                if measured_winner:
                    status = "KEEP"
                    reason = "proof_valid_measured_winner"
                elif backend_undo:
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

            if reselect and status in ("KEEP", "REPROVE"):
                status = "RESELECT"
                reason = "compiler_changed_rerun_perf_selection: " + reason
            counts[status] += 1
            report_entries.append(
                {
                    "cache_key": key,
                    "fn_name": fn_name,
                    "use_site": entry.get("use_site", "none"),
                    "candidate": cand_name,
                    "status": status,
                    "perf_status": perf_status,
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
                    replacements = []
                    obsolete: list[Path] = []
                    pending = set()
                    for key, new_key, staged_dir, snap_entry, updated in to_reprove_publish:
                        if cur_idx["entries"].get(key) != snap_entry or new_key in pending:
                            continue
                        if new_key != key:
                            if new_key in cur_idx["entries"]:
                                continue
                            obsolete.append(cache.bundle_for_entry(key, snap_entry))
                            del cur_idx["entries"][key]
                        replacements.append((new_key, updated, staged_dir))
                        pending.add(new_key)
                    if to_prune:
                        retired_dir = cache.root / "retired"
                        if retired_dir.is_symlink():
                            raise ValueError(f"refusing symlink retired dir: {retired_dir}")
                        retired_dir.mkdir(exist_ok=True)
                        for key, snap_entry in to_prune:
                            if cur_idx["entries"].get(key) != snap_entry:
                                continue
                            src = cache.bundle_for_entry(key, snap_entry)
                            _check_no_symlinks_in_path(src)
                            dst = retired_dir / f"{key}.gen-{uuid.uuid4().hex}"
                            with tempfile.TemporaryDirectory(dir=retired_dir) as stage:
                                archive = Path(stage) / "bundle"
                                shutil.copytree(src, archive, symlinks=True)
                                os.rename(archive, dst)
                            obsolete.append(src)
                            del cur_idx["entries"][key]
                    cache._publish_index_unlocked(cur_idx, replacements)
                    for src in obsolete:
                        shutil.rmtree(src, ignore_errors=True)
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
