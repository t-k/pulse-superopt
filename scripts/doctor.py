#!/usr/bin/env python3
"""Verify that local compilers, pulse-equiv binaries, and solvers match toolchain.lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_first_line(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = (res.stdout or res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(f"command failed ({res.returncode}): {' '.join(cmd)}: {out}")
    return out.splitlines()[0].strip() if out else ""


def check_compiler(label: str, spec: dict, errors: list[str]) -> None:
    env_var = spec.get("env_override")
    path = Path(os.environ.get(env_var, spec["default_path"])) if env_var else Path(spec["default_path"])
    if not path.is_file() or not os.access(path, os.X_OK):
        errors.append(f"[{label}] executable not found: {path}")
        return
    try:
        ver = run_first_line([str(path), "--version"])
    except RuntimeError as exc:
        errors.append(f"[{label}] {exc}")
        return
    expected = spec["expected_version_prefix"]
    if not ver.startswith(expected):
        errors.append(f"[{label}] version mismatch: got {ver!r}, expected prefix {expected!r}")
    else:
        print(f"OK   {label}: {ver} ({path})")


def check_pulse_equiv(spec: dict, errors: list[str]) -> None:
    root = Path(os.environ.get(spec["env_override"], spec["default_root"]))
    if not root.is_dir():
        errors.append(f"[pulse-equiv] directory not found: {root}")
        return
    for name, bspec in spec["binaries"].items():
        bpath = root / bspec["relpath"]
        if not bpath.is_file() or not os.access(bpath, os.X_OK):
            errors.append(f"[pulse-equiv/{name}] executable not found: {bpath}")
            continue
        digest = sha256_file(bpath)
        if digest != bspec["sha256"]:
            errors.append(
                f"[pulse-equiv/{name}] sha256 mismatch: got {digest}, expected {bspec['sha256']}"
            )
            continue
        if name == "pequiv":
            try:
                ver = run_first_line([str(bpath), "--version"])
            except RuntimeError as exc:
                errors.append(f"[pulse-equiv/{name}] {exc}")
                continue
            if ver != spec["expected_version"]:
                errors.append(
                    f"[pulse-equiv/{name}] version mismatch: got {ver!r}, expected {spec['expected_version']!r}"
                )
                continue
        print(f"OK   pulse-equiv/{name}: sha256={digest[:12]}... ({bpath})")


def check_solvers(spec: dict, errors: list[str]) -> None:
    cadical = shutil.which("cadical")
    if not cadical:
        errors.append("[solver/cadical] not found in PATH")
    else:
        ver = run_first_line([cadical, "--version"])
        expected = spec["cadical"]["expected_version"]
        if ver != expected:
            errors.append(f"[solver/cadical] version mismatch: got {ver!r}, expected {expected!r}")
        else:
            print(f"OK   cadical: {ver} ({cadical})")

    z3 = shutil.which("z3")
    if not z3:
        errors.append("[solver/z3] not found in PATH")
    else:
        ver = run_first_line([z3, "--version"])
        expected = spec["z3"]["expected_version_prefix"]
        if not ver.startswith(expected):
            errors.append(f"[solver/z3] version mismatch: got {ver!r}, expected prefix {expected!r}")
        else:
            print(f"OK   z3: {ver} ({z3})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify pulse-opt toolchain against toolchain.lock")
    parser.add_argument(
        "--lock",
        default=str(Path(__file__).resolve().parent.parent / "toolchain.lock"),
        help="Path to toolchain.lock",
    )
    args = parser.parse_args()

    lock_path = Path(args.lock)
    if not lock_path.is_file():
        print(f"FAIL lock file not found: {lock_path}", file=sys.stderr)
        return 1

    data = json.loads(lock_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    check_compiler("primary_compiler", data["primary_compiler"], errors)
    check_compiler("secondary_compiler", data["secondary_compiler"], errors)
    check_pulse_equiv(data["pulse_equiv"], errors)
    check_solvers(data["solvers"], errors)

    if errors:
        for err in errors:
            print(f"FAIL {err}", file=sys.stderr)
        return 1
    print("PASS toolchain matches toolchain.lock")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
