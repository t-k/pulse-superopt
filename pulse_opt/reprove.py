"""Re-prove existing proof bundles under the current PulseEquiv/checker toolchain without re-searching."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .toolchain import Toolchain


def _run_subprocess_bounded(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 120):
    return _run_bounded(cmd, env=env, timeout=timeout)


def decode_make_dependencies(output: str) -> list[Path]:
    """Decode Clang's Make rules without interpreting shell quotes."""
    paths = []
    for line in output.replace("\\\n", " ").splitlines():
        target, sep, rule = line.partition(":")
        if not sep or target != "popt":
            continue
        for word in re.findall(r"(?:\\[ \t#]|[^ \t])+", rule):
            paths.append(Path(re.sub(r"\\([ \t#])", r"\1", word).replace("$$", "$")))
    return paths


def snapshot_inputs(paths: list[Path]) -> dict[Path, bytes]:
    return {p: hashlib.sha256(p.read_bytes()).digest() for p in set(paths)}


def verify_inputs(snapshot: dict[Path, bytes]) -> None:
    for path, digest in snapshot.items():
        if hashlib.sha256(path.read_bytes()).digest() != digest:
            raise ValueError(f"input changed during proof: {path}")


def c_dependencies(source: Path, tc: Toolchain) -> list[Path]:
    cmd = [*tc.clang_base_flags(), "-M", "-MT", "popt", "-MF", "-", str(source)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode or not result.stdout.startswith("popt:"):
        raise ValueError(f"cannot determine C dependencies: {result.stderr[:240]}")
    return decode_make_dependencies(result.stdout)


def kernel_dependencies(source: Path, include_dirs: list[Path], tc: Toolchain) -> list[Path]:
    """Scan both the host probe and the target wrapper with the same include order."""
    src = source.resolve()
    includes = [f"-I{src.parent}", *(f"-I{d.resolve()}" for d in include_dirs)]
    paths = set()
    for flags in (tc.clang_host_flags(), tc.clang_base_flags()):
        cmd = [*flags, *includes, "-M", "-MT", "popt", "-MF", "-", "-include", str(src), "-x", "c", "-"]
        result = subprocess.run(cmd, input="", capture_output=True, text=True, check=False)
        if result.returncode or not result.stdout.startswith("popt:"):
            raise ValueError(f"cannot determine kernel dependencies: {result.stderr[:240]}")
        paths.update(decode_make_dependencies(result.stdout))
    return sorted(paths)


def validate_safe_out_dir(out_dir: Path, input_paths: list[Path]) -> Path:
    """Reject replacements that could remove inputs or the working directory."""
    if out_dir.is_symlink():
        raise ValueError(f"refusing symlink out_dir: {out_dir}")
    _check_no_symlinks_in_path(out_dir)
    out = out_dir.resolve()

    def contains(parent: Path, child: Path) -> bool:
        if parent == child or parent in child.parents:
            return True
        # Case-insensitive filesystems can expose the same directory under different names.
        return parent.exists() and any(p.exists() and parent.samefile(p) for p in (child, *child.parents))

    if contains(out, Path.cwd().resolve()):
        raise ValueError(f"out_dir must not replace the working directory or its ancestors: {out}")
    for path in input_paths:
        # Protect intermediate links too, even when the final target is outside out.
        pending = list(reversed(path.absolute().parts))
        current = Path(pending.pop())
        links = 0
        while pending:
            current /= pending.pop()
            if current.is_symlink():
                links += 1
                if links > 64:
                    raise ValueError(f"too many symlinks in input: {path}")
                if contains(out, current.parent.resolve() / current.name):
                    raise ValueError(f"out_dir must not overlap with input: {path}")
                target = Path(os.readlink(current))
                current = current.parent
                pending.extend(reversed(target.parts))
        # Protect both the input directory entry and its symlink target.
        for src in (path.absolute(), path.parent.resolve() / path.name, path.resolve()):
            if contains(out, src) or contains(src, out):
                raise ValueError(f"out_dir must not overlap with input: {path}")
    return out


def reprove_bundle(
    bundle_dir: Path,
    out_dir: Path,
    tc: Toolchain,
    force: bool = False,
) -> dict:
    """Re-prove a `pequiv-bundle-v1` or `pequiv-span-bundle-v1` directly from its `a.ll`/`b.ll`."""
    if bundle_dir.is_symlink():
        raise ValueError(f"refusing symlink bundle_dir: {bundle_dir}")
    b_resolved = bundle_dir.resolve()
    manifest_p = b_resolved / "manifest.json"
    if not manifest_p.is_file() or manifest_p.is_symlink():
        raise ValueError(f"manifest.json not found in bundle: {b_resolved}")

    out_resolved = validate_safe_out_dir(out_dir, [bundle_dir])
    if out_resolved.exists() and not force:
        raise FileExistsError(f"output directory already exists (use --force): {out_resolved}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    schema = manifest.get("schema")
    if schema not in ("pequiv-bundle-v1", "pequiv-span-bundle-v1"):
        raise ValueError(f"unsupported bundle schema for reprove: {schema!r}")

    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {bundle_tool}")

    a_ll = b_resolved / "a.ll"
    b_ll = b_resolved / "b.ll"
    for ir_p in (a_ll, b_ll):
        if ir_p.is_symlink() or not ir_p.is_file():
            raise ValueError(f"bundle missing regular file {ir_p.name}: {b_resolved}")
        try:
            ir_p.resolve().relative_to(b_resolved)
        except ValueError as exc:
            raise ValueError(f"bundle IR escapes bundle_dir: {ir_p}") from exc

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".popt-reprove-", dir=str(out_resolved.parent)) as tmp_str:
        stage_dir = Path(tmp_str) / "bundle"
        env_nosolver = dict(os.environ)
        env_nosolver["PATH"] = "/usr/bin:/bin"

        if schema == "pequiv-bundle-v1":
            fn_a = str(manifest.get("fn_a") or "pulse_opt_target")
            fn_b = str(manifest.get("fn_b") or "pulse_opt_target")
            n_bytes = manifest.get("bytes")
            fuel = manifest.get("fuel")
            footprint = manifest.get("footprint")
            out_param = manifest.get("out_param")
            out_bytes = manifest.get("out_bytes")
            out_init = manifest.get("out_init")

            cmd = [
                sys.executable,
                str(bundle_tool),
                "--root",
                str(tc.pulse_equiv_root),
                "prove-pair",
                "--a",
                str(a_ll),
                fn_a,
                "--b",
                str(b_ll),
                fn_b,
            ]
            if n_bytes is not None:
                cmd.extend(["--bytes", str(n_bytes)])
            if fuel is not None:
                cmd.extend(["--fuel", str(fuel)])
            if footprint:
                cmd.extend(["--footprint", str(footprint)])
            if out_param is not None:
                cmd.extend(["--out-param", str(out_param)])
            if out_bytes is not None:
                cmd.extend(["--out-bytes", str(out_bytes)])
            if out_init is not None:
                cmd.extend(["--out-init", str(out_init)])
            cmd.extend(["--emit-bundle", str(stage_dir)])

            p_res = _run_subprocess_bounded(cmd, timeout=180)
            if p_res.returncode != 0 or "verdict: Equal (checked)" not in p_res.stdout:
                raise RuntimeError(f"reprove failed (rc={p_res.returncode}): {(p_res.stdout + p_res.stderr).strip()[:400]}")

            r_res = _run_subprocess_bounded(
                [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(stage_dir)],
                env=env_nosolver,
                timeout=60,
            )
            if r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
                raise RuntimeError(f"reprove solver-free replay failed: {(r_res.stdout + r_res.stderr).strip()[:400]}")
        else:
            fn_a = str(manifest.get("fn_a") or "pequiv_entry")
            fn_b = str(manifest.get("fn_b") or "pequiv_entry")
            cert_fst = b_resolved / "cert.fst"
            cmd = [
                sys.executable,
                str(bundle_tool),
                "--root",
                str(tc.pulse_equiv_root),
                "prove-span",
                "--a",
                str(a_ll),
                fn_a,
                "--b",
                str(b_ll),
                fn_b,
            ]
            if cert_fst.is_file() and not cert_fst.is_symlink():
                cmd.extend(["--cert", str(cert_fst)])
            else:
                cmd.append("--auto-synth")
            cmd.extend(["--emit-bundle", str(stage_dir)])
            p_res = _run_subprocess_bounded(cmd, timeout=180)
            if p_res.returncode != 0 or "verdict: Equal (checked, len < 2^63)" not in p_res.stdout:
                raise RuntimeError(f"span reprove failed (rc={p_res.returncode}): {(p_res.stdout + p_res.stderr).strip()[:400]}")

            r_res = _run_subprocess_bounded(
                [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-span", "--bundle", str(stage_dir)],
                env=env_nosolver,
                timeout=60,
            )
            if r_res.returncode != 0 or "verdict: Equal (replayed, len < 2^63)" not in r_res.stdout:
                raise RuntimeError(f"span reprove solver-free replay failed: {(r_res.stdout + r_res.stderr).strip()[:400]}")

        new_manifest = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
        mode_file = b_resolved / "lhs_ir_mode.json"
        if mode_file.is_symlink():
            raise ValueError(f"refusing symlink mode file: {mode_file}")
        if mode_file.is_file():
            (stage_dir / mode_file.name).write_bytes(mode_file.read_bytes())
        publish_bundle_dir(stage_dir, out_resolved, force=force)

    return {
        "schema": "popt-reprove-v1",
        "bundle_schema": schema,
        "input_bundle": str(b_resolved),
        "output_bundle": str(out_resolved),
        "old_bundle_digest": manifest.get("bundle_digest"),
        "new_bundle_digest": new_manifest.get("bundle_digest"),
        "old_checker_id": manifest.get("checker_id"),
        "new_checker_id": new_manifest.get("checker_id"),
        "replayed": True,
    }
