"""Pinned PulseEquiv verifier setup (`pulse-opt setup-checkers`) with SHA-256 verification."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

PINNED_PULSE_EQUIV_VERSION = "v0.5.0"

PINNED_ASSETS: dict[str, dict[str, str]] = {
    "linux-x86_64": {
        "filename": "pulse-equiv-v0.5.0-linux-x86_64.tar.gz",
        "url": "https://github.com/t-k/pulse-equiv/releases/download/v0.5.0/pulse-equiv-v0.5.0-linux-x86_64.tar.gz",
        "sha256": "687394c08323aaf1599d6f1f2ca0a7a8c37d8df154e422cec87450e9cf5782e6",
    },
    "macos-arm64": {
        "filename": "pulse-equiv-v0.5.0-macos-arm64.tar.gz",
        "url": "https://github.com/t-k/pulse-equiv/releases/download/v0.5.0/pulse-equiv-v0.5.0-macos-arm64.tar.gz",
        "sha256": "79da43010eb95314896555e470372cf1bb65893682711546c9a5acd93a2aa2eb",
    },
}


def detect_platform_key() -> str:
    sysname = platform.system().lower()
    machine = platform.machine().lower()
    if sysname == "darwin" and machine in ("arm64", "aarch64"):
        return "macos-arm64"
    if sysname == "linux" and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    raise ValueError(f"unsupported platform for prebuilt PulseEquiv archive: {sysname}/{machine}")


def default_checker_cache_dir(version: str = PINNED_PULSE_EQUIV_VERSION) -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "pulse-superopt" / "pulse-equiv" / version


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> Path:
    """Extract a .tar.gz strictly rejecting path traversal, absolute paths, and symlinks."""
    dest_resolved = dest_dir.resolve()
    top_dirs: set[str] = set()
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            if m.issym() or m.islnk() or m.isdev() or m.isfifo():
                raise ValueError(f"refusing unsafe tar entry (link/special): {m.name}")
            if not (m.isfile() or m.isdir()):
                raise ValueError(f"refusing unsupported tar entry type: {m.name}")
            rel = Path(m.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"refusing path traversal tar entry: {m.name}")
            target = (dest_resolved / rel).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"tar entry escapes destination: {m.name}") from exc
            if rel.parts:
                top_dirs.add(rel.parts[0])

        for m in members:
            target = dest_resolved / m.name
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    raise ValueError(f"failed to read tar entry: {m.name}")
                with src, target.open("wb") as out_f:
                    shutil.copyfileobj(src, out_f)
                mode = m.mode & 0o755
                os.chmod(target, mode if mode else 0o644)

    if len(top_dirs) == 1:
        only = dest_resolved / next(iter(top_dirs))
        if only.is_dir():
            return only
    return dest_resolved


def inspect_checker_root(root: Path) -> dict:
    """Return paths and SHA-256 digests of PulseEquiv binaries under `root`."""
    pequiv_candidates = [root / "build" / "pequiv", root / "bin" / "pequiv"]
    pequiv_bin = next((p for p in pequiv_candidates if p.is_file()), None)
    pair_checker = root / "build" / "pair-checker"
    if not pair_checker.is_file():
        alt = root / "bin" / "pair-checker"
        pair_checker = alt if alt.is_file() else pair_checker
    span_checker = root / "build" / "span-checker"
    if not span_checker.is_file():
        alt = root / "bin" / "span-checker"
        span_checker = alt if alt.is_file() else span_checker
    bundle_tool = root / "tools" / "pequiv-bundle.py"
    return {
        "root": str(root),
        "pequiv": str(pequiv_bin) if pequiv_bin else None,
        "pequiv_sha256": sha256_file(pequiv_bin) if pequiv_bin else None,
        "pair_checker": str(pair_checker) if pair_checker.is_file() else None,
        "pair_checker_sha256": sha256_file(pair_checker) if pair_checker.is_file() else None,
        "span_checker": str(span_checker) if span_checker.is_file() else None,
        "span_checker_sha256": sha256_file(span_checker) if span_checker.is_file() else None,
        "bundle_tool": str(bundle_tool) if bundle_tool.is_file() else None,
    }


def setup_checkers(
    dest_dir: Path | None = None,
    archive_path: Path | None = None,
    url: str | None = None,
    expected_sha256: str | None = None,
    force: bool = False,
) -> dict:
    """Download (or verify local archive), SHA-256 check, and atomically install PulseEquiv binaries."""
    target_dir = (dest_dir or default_checker_cache_dir()).expanduser()
    if target_dir.is_symlink():
        raise ValueError(f"refusing symlink destination: {target_dir}")
    target_dir = target_dir.parent.resolve() / target_dir.name

    if target_dir.exists() and not force:
        info = inspect_checker_root(target_dir)
        if info["pequiv"] and info["bundle_tool"]:
            info["status"] = "already_installed"
            info["version"] = PINNED_PULSE_EQUIV_VERSION
            return info

    if archive_path is not None:
        arch_p = archive_path.resolve()
        if not arch_p.is_file():
            raise FileNotFoundError(f"archive not found: {arch_p}")
        want_sha = expected_sha256
        if not want_sha:
            raise ValueError("--sha256 is required when installing from a local --archive")
    else:
        plat = detect_platform_key()
        asset = PINNED_ASSETS[plat]
        dl_url = url or asset["url"]
        want_sha = expected_sha256 or asset["sha256"]
        if not dl_url.startswith("https://"):
            raise ValueError(f"refusing non-HTTPS download URL: {dl_url}")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".popt-setup-", dir=str(target_dir.parent)) as tmp_str:
        tmp = Path(tmp_str)
        if archive_path is not None:
            local_arch = archive_path.resolve()
        else:
            local_arch = tmp / "pulse-equiv.tar.gz"
            with urllib.request.urlopen(dl_url, timeout=60) as resp, local_arch.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)

        actual_sha = sha256_file(local_arch)
        if actual_sha.lower() != want_sha.lower():
            raise ValueError(
                f"SHA-256 mismatch for PulseEquiv archive: expected {want_sha}, got {actual_sha}"
            )

        extract_root = tmp / "extract"
        extract_root.mkdir(parents=True, exist_ok=True)
        inner = _safe_extract_tar_gz(local_arch, extract_root)

        # Ensure `build/` layout expected by tools/pequiv-bundle.py mirrors `bin/`
        build_dir = inner / "build"
        bin_dir = inner / "bin"
        if bin_dir.is_dir():
            build_dir.mkdir(parents=True, exist_ok=True)
            for name in ("pequiv", "pair-checker", "span-checker"):
                src_bin = bin_dir / name
                dst_bin = build_dir / name
                if src_bin.is_file() and not dst_bin.exists():
                    shutil.copy2(src_bin, dst_bin)

        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(inner), str(target_dir))

    info = inspect_checker_root(target_dir)
    info["status"] = "installed"
    info["version"] = PINNED_PULSE_EQUIV_VERSION
    info["archive_sha256"] = actual_sha
    return info
