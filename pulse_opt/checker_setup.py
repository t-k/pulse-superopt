"""Pinned PulseEquiv verifier setup (`pulse-opt setup-checkers`) with SHA-256 verification."""

from __future__ import annotations

import fcntl
import hashlib
import os
import platform
import re
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

PINNED_PULSE_EQUIV_VERSION = "v0.10.2"

PINNED_ASSETS: dict[str, dict[str, str]] = {
    "linux-x86_64": {
        "filename": "pulse-equiv-v0.10.2-linux-x86_64.tar.gz",
        "url": "https://github.com/t-k/pulse-equiv/releases/download/v0.10.2/pulse-equiv-v0.10.2-linux-x86_64.tar.gz",
        "sha256": "0d43c5d481f8756bebd22965ef9c7c7f8732a2c780c22fef133fae05df91a489",
    },
    "macos-arm64": {
        "filename": "pulse-equiv-v0.10.2-macos-arm64.tar.gz",
        "url": "https://github.com/t-k/pulse-equiv/releases/download/v0.10.2/pulse-equiv-v0.10.2-macos-arm64.tar.gz",
        "sha256": "704e8782409ff8ee6c346388fcd2fe553c84b2a4a816948d012651265cbe51a2",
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
    """Return paths and SHA-256 digests of non-symlink PulseEquiv binaries under `root`."""
    root_res = root.resolve()

    def _safe_file(p: Path) -> Path | None:
        if not p.is_file() or p.is_symlink():
            return None
        try:
            p.resolve().relative_to(root_res)
        except ValueError:
            return None
        return p

    pequiv_bin = _safe_file(root / "build" / "pequiv") or _safe_file(root / "bin" / "pequiv")
    pair_checker = _safe_file(root / "build" / "pair-checker") or _safe_file(root / "bin" / "pair-checker")
    span_checker = _safe_file(root / "build" / "span-checker") or _safe_file(root / "bin" / "span-checker")
    bundle_tool = _safe_file(root / "tools" / "pequiv-bundle.py")
    missing_checkers: list[str] = []
    if not pequiv_bin:
        missing_checkers.append("pequiv")
    if not pair_checker:
        missing_checkers.append("pair-checker")
    if not span_checker:
        missing_checkers.append("span-checker")
    if not bundle_tool:
        missing_checkers.append("tools/pequiv-bundle.py")
    return {
        "root": str(root),
        "pequiv": str(pequiv_bin) if pequiv_bin else None,
        "pequiv_sha256": sha256_file(pequiv_bin) if pequiv_bin else None,
        "pair_checker": str(pair_checker) if pair_checker else None,
        "pair_checker_sha256": sha256_file(pair_checker) if pair_checker else None,
        "span_checker": str(span_checker) if span_checker else None,
        "span_checker_sha256": sha256_file(span_checker) if span_checker else None,
        "bundle_tool": str(bundle_tool) if bundle_tool else None,
        "replay_ready": bool(pequiv_bin and pair_checker and bundle_tool),
        "span_replay_ready": bool(pequiv_bin and span_checker and bundle_tool),
        "missing_checkers": missing_checkers,
    }


def _managed_files(root: Path) -> dict[str, dict]:
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise FileExistsError(f"unmanaged checker path: {path}")
        if path.is_file() and path != root / ".install_meta.json":
            files[path.relative_to(root).as_posix()] = {
                "sha256": sha256_file(path), "execute_bits": path.stat().st_mode & 0o111,
            }
    return files


def setup_checkers(
    dest_dir: Path | None = None,
    archive_path: Path | None = None,
    url: str | None = None,
    expected_sha256: str | None = None,
    force: bool = False,
) -> dict:
    """Download (or copy local archive), SHA-256 verify, stage-check, and atomically install PulseEquiv binaries."""
    import json

    from .reprove import validate_safe_out_dir

    target_dir = (dest_dir or default_checker_cache_dir()).expanduser()
    target_dir = validate_safe_out_dir(target_dir, [archive_path] if archive_path else [])
    if target_dir.exists() and not target_dir.is_dir():
        raise FileExistsError(f"checker destination is not a directory: {target_dir}")

    if archive_path is not None:
        arch_p = archive_path.resolve()
        if not arch_p.is_file() or arch_p.is_symlink():
            raise FileNotFoundError(f"archive not found or symlink: {arch_p}")
        want_sha = expected_sha256
        if not want_sha:
            raise ValueError("--sha256 is required when installing from a local --archive")
        dl_url = ""
    else:
        plat = detect_platform_key()
        asset = PINNED_ASSETS[plat]
        dl_url = url or asset["url"]
        want_sha = expected_sha256 or asset["sha256"]
        if not dl_url.startswith("https://"):
            raise ValueError(f"refusing non-HTTPS download URL: {dl_url}")

    def check_destination() -> dict | None:
        if target_dir.is_symlink() or (target_dir.exists() and not target_dir.is_dir()):
            raise FileExistsError(f"invalid checker destination: {target_dir}")
        if target_dir.exists() and not force:
            meta_p = target_dir / ".install_meta.json"
            if meta_p.is_file() and not meta_p.is_symlink():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
                if not (isinstance(meta, dict)
                        and meta.get("schema") == "popt-checker-install-v1"
                        and isinstance(meta.get("version"), str) and meta["version"].strip()
                        and isinstance(meta.get("archive_sha256"), str)
                        and re.fullmatch(r"[0-9a-fA-F]{64}", meta["archive_sha256"])
                        and meta.get("managed_files")
                        and meta["managed_files"] == _managed_files(target_dir)):
                    raise FileExistsError(f"invalid checker installation metadata: {target_dir}")
                info = inspect_checker_root(target_dir)
                if info["missing_checkers"]:
                    raise FileExistsError(f"incomplete checker installation: {target_dir}")
                if meta["archive_sha256"].lower() == want_sha.lower():
                    info["status"] = "already_installed" if info["replay_ready"] else "incomplete_missing_checkers"
                    info["version"] = PINNED_PULSE_EQUIV_VERSION
                    info["archive_sha256"] = meta["archive_sha256"]
                    return info
            elif any(target_dir.iterdir()):
                raise FileExistsError(f"unmanaged checker directory (use --force to replace): {target_dir}")

        return None

    existing = check_destination()
    if existing:
        return existing

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".popt-setup-", dir=str(target_dir.parent)) as tmp_str:
        tmp = Path(tmp_str)
        local_arch = tmp / "pulse-equiv.tar.gz"
        if archive_path is not None:
            # Copy into private staging before hashing & extracting (prevents TOCTOU)
            shutil.copyfile(archive_path.resolve(), local_arch)
        else:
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
                if src_bin.is_file() and not src_bin.is_symlink() and not dst_bin.exists():
                    shutil.copy2(src_bin, dst_bin)

        # Validate required layout inside staging BEFORE touching existing target_dir
        staged_info = inspect_checker_root(inner)
        if staged_info["missing_checkers"]:
            raise ValueError("PulseEquiv archive missing required files: " + ", ".join(staged_info["missing_checkers"]))
        (inner / ".install_meta.json").write_text(
            json.dumps({"schema": "popt-checker-install-v1", "managed_files": _managed_files(inner),
                        "version": PINNED_PULSE_EQUIV_VERSION, "archive_sha256": actual_sha}, indent=2) + "\n",
            encoding="utf-8",
        )

        # Serialize publishers on a stable inode outside the directory being replaced.
        lock = target_dir.parent / f".{target_dir.name}.install.lock"
        fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            existing = check_destination()
            if existing:
                return existing
            if target_dir.exists():
                backup = Path(tempfile.mkdtemp(prefix=".popt-setup-old-", dir=str(target_dir.parent)))
                backup.rmdir()
                target_dir.rename(backup)
                try:
                    inner.rename(target_dir)
                except BaseException:
                    backup.rename(target_dir)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            else:
                inner.rename(target_dir)
            info = inspect_checker_root(target_dir)
        finally:
            os.close(fd)

    info["status"] = "installed" if info["replay_ready"] else "incomplete_missing_checkers"
    info["version"] = PINNED_PULSE_EQUIV_VERSION
    info["archive_sha256"] = actual_sha
    return info
