"""PGS x PulseSuperopt chained certificate emitter (`popt-pgs-bridge-v1`).

Cryptographically links an upstream Proof-Guided Sanitizer (PGS) v3 memory-safety certificate
with PulseEquiv F* LRAT equivalence bundles produced by `pulse-opt build --evidence pal-derived`,
allowing downstream `pgs-cc` / `libPgsPass` to preserve O(1) sanitizer elision on SIMD-rewritten kernels.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .cegis_plug import _check_no_symlinks_in_path
from .pal_contract import PalContract

PGS_BRIDGE_SCHEMA = "popt-pgs-bridge-v1"


def emit_pgs_derived_cert(
    out_path: Path,
    contracts_by_fn: dict[str, PalContract],
    decisions: list[dict],
) -> dict:
    """Emit an atomic `popt-pgs-bridge-v1` JSON chaining PGS v3 certificates with F* LRAT bundle digests."""
    _check_no_symlinks_in_path(out_path)
    entries: list[dict] = []
    for dec in decisions:
        fn = dec.get("fn_name")
        b_dir_raw = dec.get("bundle_dir")
        if dec.get("status") not in ("synthesized_applied", "cache_hit_applied") or not b_dir_raw:
            continue
        contract = contracts_by_fn.get(fn)
        if contract is None:
            continue
        b_dir = Path(b_dir_raw)
        man_p = b_dir / "manifest.json"
        if not man_p.is_file() or man_p.is_symlink():
            continue
        man = json.loads(man_p.read_text(encoding="utf-8"))
        chain_input = f"{contract.cert_sha256}|{man.get('bundle_digest')}|{man.get('footprint')}|{fn}"
        entries.append(
            {
                "fn_name": fn,
                "candidate": dec.get("candidate"),
                "upstream_pgs_cert_sha256": contract.cert_sha256,
                "upstream_hmac_verified": contract.hmac_verified,
                "certified_read_window_bytes": contract.read_window_bytes,
                "certified_read_align": contract.read_align,
                "equiv_bundle_dir": str(b_dir),
                "equiv_bundle_digest": man.get("bundle_digest"),
                "equiv_footprint_mode": man.get("footprint"),
                "equiv_checker_id": man.get("checker_id"),
                "chain_sha256": hashlib.sha256(chain_input.encode("utf-8")).hexdigest(),
            }
        )

    payload = {
        "schema": PGS_BRIDGE_SCHEMA,
        "derived_functions": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, out_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return payload
