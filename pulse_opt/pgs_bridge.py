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
from .pal_contract import PalContract, certificate_signatures

PGS_BRIDGE_SCHEMA = "popt-pgs-bridge-v1"


def emit_pgs_derived_cert(
    out_path: Path,
    contracts_by_key: dict[tuple[str, str], PalContract],
    decisions: list[dict],
) -> dict:
    """Emit an atomic `popt-pgs-bridge-v1` JSON chaining PGS v3 certificates with F* LRAT bundle digests.

    Security model: this file is an advisory index of verifiable evidence pointers; downstream
    consumers MUST verify upstream PGS HMAC signatures and replay `equiv_bundle_dir` solver-free.
    """
    _check_no_symlinks_in_path(out_path)
    output = out_path.resolve()

    def protect(source: Path) -> None:
        if output == source.resolve() or (out_path.exists() and source.exists() and out_path.samefile(source)):
            raise ValueError(f"derived certificate output collision: {source}")

    for contract in contracts_by_key.values():
        cert = Path(contract.cert_path)
        contract_paths = [cert, *certificate_signatures(cert)]
        contract_src = getattr(contract, "source_path", None)
        if contract_src:
            contract_paths.append(Path(contract_src))
        for source in contract_paths:
            protect(source)
    for decision in decisions:
        if decision.get("source_path"):
            protect(Path(decision["source_path"]))
        if decision.get("bundle_dir"):
            bundle = Path(decision["bundle_dir"]).resolve()
            protect(bundle)
            if bundle in output.parents:
                raise ValueError(f"derived certificate output collision: {bundle}")
            if bundle.is_dir():
                for parent in output.parents:
                    if parent.exists() and parent.samefile(bundle):
                        raise ValueError(f"derived certificate output collision: {bundle}")
                if out_path.exists():
                    for child in bundle.rglob("*"):
                        protect(child)
    entries: list[dict] = []
    for dec in decisions:
        fn = dec.get("fn_name")
        src_p = dec.get("source_path")
        b_dir_raw = dec.get("bundle_dir")
        if dec.get("status") not in ("synthesized_applied", "cache_hit_applied") or not b_dir_raw or not src_p:
            continue
        contract = contracts_by_key.get((str(src_p), str(fn)))
        if contract is None:
            continue
        b_dir = Path(b_dir_raw)
        man_p = b_dir / "manifest.json"
        if not man_p.is_file() or man_p.is_symlink():
            continue
        man = json.loads(man_p.read_text(encoding="utf-8"))
        b_digest = man.get("bundle_digest")
        fp_mode = man.get("footprint")
        chk_id = man.get("checker_id")
        if not b_digest or not fp_mode or not chk_id:
            continue
        use_site = dec.get("use_site", "none")
        chain_input = f"{src_p}|{fn}|{use_site}|{contract.cert_sha256}|{b_digest}|{fp_mode}"
        entries.append(
            {
                "source_path": str(src_p),
                "fn_name": fn,
                "use_site": use_site,
                "candidate": dec.get("candidate"),
                "upstream_pgs_cert_sha256": contract.cert_sha256,
                "upstream_hmac_verified": contract.hmac_verified,
                "certified_read_window_bytes": contract.read_window_bytes,
                "certified_read_align": contract.read_align,
                "equiv_bundle_dir": str(b_dir),
                "equiv_bundle_digest": b_digest,
                "equiv_footprint_mode": fp_mode,
                "equiv_checker_id": chk_id,
                "chain_sha256": hashlib.sha256(chain_input.encode("utf-8")).hexdigest(),
            }
        )

    payload = {
        "schema": PGS_BRIDGE_SCHEMA,
        "schema_version": 1,
        "verification_note": "Advisory evidence chain: downstream tools must verify upstream PGS cert HMAC and solver-free replay equiv_bundle_dir.",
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
