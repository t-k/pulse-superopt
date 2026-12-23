"""Cargo subcommand entrypoint (`cargo pulse-opt ...`) for Rust crates and workspaces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .cli import main as pulse_opt_main
from .repo_scan import scan_repository


def _find_workspace_root(manifest_path: Path | None) -> Path:
    if manifest_path is not None:
        p = manifest_path.resolve()
        return p.parent if p.is_file() else p
    cur = Path.cwd().resolve()
    for d in [cur, *cur.parents]:
        if (d / "Cargo.toml").is_file():
            return d
    return cur


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Cargo invokes `cargo-pulse-opt pulse-opt <subcmd> ...`; strip the leading subcommand name.
    if raw and raw[0] == "pulse-opt":
        raw = raw[1:]

    # Direct delegation BEFORE argparse so leading option flags (e.g. `replay --bundle ...`
    # or `suggest --help`) are forwarded verbatim without argparse interference.
    if raw and raw[0] == "suggest":
        return pulse_opt_main(["experimental", "suggest-rust", *raw[1:]])
    if raw and raw[0] == "replay":
        return pulse_opt_main(["replay", *raw[1:]])

    parser = argparse.ArgumentParser(
        prog="cargo pulse-opt",
        description="Formally verified Rust superoptimizer (Cargo subcommand)",
    )
    parser.add_argument("--version", action="version", version=f"cargo-pulse-opt {__version__}")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_scan = sub.add_parser("scan", help="Scan Rust crate/workspace for hot byte-scan kernels (profile-free)")
    p_scan.add_argument("--manifest-path", default=None, help="Path to Cargo.toml")
    p_scan.add_argument("--min-score", type=int, default=35)
    p_scan.add_argument("--top", type=int, default=20)
    p_scan.add_argument("--include-simd", action="store_true")
    p_scan.add_argument("--json", action="store_true")

    sub.add_parser("suggest", help="Synthesize & F* LRAT prove a Rust kernel (delegates to experimental suggest-rust)")
    sub.add_parser("replay", help="Solver-free F* LRAT replay of a proof bundle")

    args = parser.parse_args(raw)
    if args.subcmd == "scan":
        root = _find_workspace_root(Path(args.manifest_path) if args.manifest_path else None)
        res = scan_repository(
            target_path=root,
            lang="rust",
            min_score=args.min_score,
            top=args.top,
            include_simd=args.include_simd,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            cands = res.get("findings", [])
            print(f"cargo pulse-opt scan: {root} ({res.get('files_scanned', 0)} Rust files, {len(cands)} candidates)")
            if not cands:
                reasons = res.get("filtered_reasons") or []
                for item in reasons[:5]:
                    print(f"  filtered: {item.get('path')}:{item.get('fn_name')} ({item.get('reason')})")
                if len(reasons) > 5:
                    print(f"  ... and {len(reasons) - 5} more filtered item(s)")
            for c in cands:
                c_path = c.get("path") or c.get("file") or "<unknown>"
                c_fn = c.get("fn_name") or c.get("fn") or "<unknown>"
                c_cat = c.get("category") or c.get("kind") or "rust_byte_scan"
                print(f"  [{c.get('score', 0):3d}] {c_path}:{c.get('line')} {c_fn} ({c_cat})")
                rec = c.get("recommended_cmd") or ""
                if rec:
                    print(f"        -> {rec}")
                elif c.get("note"):
                    print(f"        -> (extraction needed: {c.get('note')})")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
