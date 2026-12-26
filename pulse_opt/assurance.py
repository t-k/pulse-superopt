"""Unified assurance-level schema (SF-3) shared across all pulse-superopt commands.

Standardizes machine-readable proof/verification guarantees into explicit levels:
- `ir_identical`        : Self-contained LLVM IR identity.
- `mixed`               : IR identity and checked certificates for distinct functions.
- `sampled`             : Finite concrete input testing only.
- `solver_checked`      : SMT/SAT solver verdict (e.g., Z3 QF_BV miter) without an independent proof checker.
- `certificate_checked` : Independent F*-extracted proof checker (LRAT) verified the fixed-width/bounded scope.
- `inductive_checked`   : Independent F*-extracted inductive proof checker (Span induction for all `len < 2^63`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

EXIT_VERIFIED = 0
EXIT_UNPROVED = 2
EXIT_BLOCK_ONLY = 3
EXIT_ERROR = 4

ASSURANCE_LEVELS = frozenset({
    "ir_identical",
    "mixed",
    "sampled",
    "solver_checked",
    "certificate_checked",
    "inductive_checked",
})


def make_assurance(
    level: str,
    scope: str,
    assumptions: list[str] | None = None,
    *,
    verifier: str = "PulseEquiv F* LRAT",
) -> dict:
    """Construct a standardized `assurance` metadata block for JSON reports."""
    if level not in ASSURANCE_LEVELS:
        raise ValueError(f"invalid assurance level {level!r}; expected one of {sorted(ASSURANCE_LEVELS)}")
    return {
        "level": level,
        "scope": scope,
        "verifier": verifier,
        "assumptions": list(assumptions or []),
    }


def verify_original_lhs_binding(
    bundle_dir: Path,
    expected_lhs_ll: Path,
    *,
    role: str = "a",
    fn_name: str = "",
    source_path: Path | None = None,
) -> dict:
    """Verify that the proof bundle's LHS/original IR file matches `expected_lhs_ll` byte-for-byte.

    Prevents any command from publishing a proof whose LHS was silently substituted with a
    probe-reconstructed synthetic reference instead of the user's original function IR.
    """
    if role not in ("a", "b"):
        raise ValueError(f"invalid proof role {role!r}; expected 'a' or 'b'")
    expected_path = Path(expected_lhs_ll)
    if not expected_path.is_file():
        raise ValueError(f"expected original LHS IR file missing: {expected_path}")
    bundle_ll = Path(bundle_dir) / f"{role}.ll"
    if not bundle_ll.is_file():
        raise ValueError(f"proof bundle missing {role}.ll: {bundle_ll}")

    expected_sha = hashlib.sha256(expected_path.read_bytes()).hexdigest()
    bundle_sha = hashlib.sha256(bundle_ll.read_bytes()).hexdigest()
    if expected_sha != bundle_sha:
        raise ValueError(
            f"original LHS IR mismatch for {fn_name or '<fn>'} ({role}.ll): "
            f"expected {expected_sha[:12]}, bundle has {bundle_sha[:12]}"
        )

    manifest_path = Path(bundle_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"proof bundle missing manifest.json: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid proof bundle manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"invalid proof bundle manifest root (expected object): {manifest_path}")

    recorded_sha: str | None = None
    top_key = f"{role}_ll_sha256"
    if isinstance(manifest.get(top_key), str) and manifest.get(top_key):
        recorded_sha = str(manifest[top_key])
    else:
        files_map = manifest.get("files")
        if isinstance(files_map, dict):
            entry = files_map.get(f"{role}.ll")
            if isinstance(entry, dict) and isinstance(entry.get("sha256"), str):
                recorded_sha = entry["sha256"]
            elif isinstance(entry, str) and entry:
                recorded_sha = entry
    if not recorded_sha:
        raise ValueError(f"manifest missing LHS IR hash ({top_key}) in {manifest_path}")
    if recorded_sha != expected_sha:
        raise ValueError(
            f"manifest LHS IR hash mismatch for {role}.ll: "
            f"expected {expected_sha[:12]}, manifest has {recorded_sha[:12]}"
        )

    binding: dict = {
        "lhs_origin": "original_function",
        "role": role,
        "lhs_ir_sha256": expected_sha,
        "verified_binding": True,
    }
    if fn_name:
        binding["fn"] = fn_name
    if source_path is not None and Path(source_path).is_file():
        binding["source_sha256"] = hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
    return binding
