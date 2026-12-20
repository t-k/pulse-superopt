"""Generate declarative `pequiv-suite.py` JSON configs for multi-backend SIMD headers (`pulse-opt emit-suite`).

Given a C header containing multi-backend implementations guarded by a scalar fallback macro
(e.g. `FEMU_SCALAR_SCANS`, `PTOK_SCALAR_SCANS`, or custom `--scalar-macro`), emits a
`schema_version: 1` JSON configuration directly consumable by `PulseEquiv`'s
`tools/pequiv-suite.py` with:
  - `neon = scalar` (AArch64)
  - `sse2 = scalar` (x86-64)
  - optional cross-architecture `neon = sse2`
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from .build_driver import _mask_c_comments_and_strings, discover_ptr16_functions
from .cegis_plug import _check_no_symlinks_in_path
from .ir_pipeline import validate_c_identifier

_DEFAULT_TARGETS: dict[str, dict[str, str]] = {
    "macos": {
        "arm64": "arm64-apple-macos14",
        "x86_64": "x86_64-apple-macos14",
    },
    "linux": {
        "arm64": "aarch64-unknown-linux-gnu",
        "x86_64": "x86_64-unknown-linux-gnu",
    },
}


def detect_scalar_macro(src_text: str) -> str | None:
    """Detect a unique `*SCALAR*` fallback macro in actual `#if`/`#elif`/`#ifdef`/`#ifndef` directives.

    Ignores C comments/strings and returns None if 0 or >1 distinct candidates exist (requiring `--scalar-macro`).
    """
    masked = _mask_c_comments_and_strings(src_text)
    found: set[str] = set()
    for line in masked.splitlines():
        if re.match(r"^\s*#\s*(?:if|elif|ifdef|ifndef)\b", line):
            for m in re.finditer(r"\b((?:[A-Z][A-Z0-9_]*)?SCALAR[A-Z0-9_]*)\b", line):
                found.add(m.group(1))
    if len(found) == 1:
        return next(iter(found))
    return None


def _rel_or_abs(target: Path, base: Path) -> str:
    try:
        return str(target.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(target.resolve())


def emit_pequiv_suite(
    source_path: Path,
    fn_names: list[str] | None = None,
    *,
    all_fns: bool = False,
    fn_regex: str | None = None,
    scalar_macro: str | None = None,
    bytes_width: int = 16,
    suite_name: str | None = None,
    base_dir: Path | None = None,
    target_os: str = "auto",
    include_cross_arch: bool = True,
    x86_extra_flags: list[str] | None = None,
    out_path: Path | None = None,
    merge_path: Path | None = None,
    force: bool = False,
) -> dict:
    """Build (and optionally atomically write) a `pequiv-suite.py` schema v1 JSON config."""
    src_resolved = source_path.resolve()
    if not src_resolved.is_file():
        raise ValueError(f"source header not found: {src_resolved}")
    if bytes_width < 0 or bytes_width > 256:
        raise ValueError(f"bytes_width out of range [0, 256]: {bytes_width}")

    src_text = src_resolved.read_text(encoding="utf-8")
    selected_fns: list[str] = []
    if fn_names:
        for fn in fn_names:
            validate_c_identifier(fn, "fn_name")
            if fn not in selected_fns:
                selected_fns.append(fn)
    elif all_fns or fn_regex:
        discovered = discover_ptr16_functions(src_text)
        if fn_regex:
            try:
                pat = re.compile(fn_regex)
            except re.error as exc:
                raise ValueError(f"invalid --fn-regex {fn_regex!r}: {exc}") from exc
            discovered = [f for f in discovered if pat.search(f)]
        selected_fns = discovered
    if not selected_fns:
        raise ValueError(f"no target functions selected or discovered in {src_resolved}")

    macro = scalar_macro or detect_scalar_macro(src_text)
    if not macro:
        raise ValueError(
            f"could not auto-detect scalar fallback macro in {src_resolved}; specify --scalar-macro <MACRO>"
        )
    validate_c_identifier(macro, "scalar_macro")

    eff_os = target_os
    if eff_os == "auto":
        eff_os = "macos" if os.uname().sysname == "Darwin" else "linux"
    if eff_os not in _DEFAULT_TARGETS:
        raise ValueError(f"unsupported target_os {eff_os!r} (expected macos, linux, or auto)")
    t_arm64 = _DEFAULT_TARGETS[eff_os]["arm64"]
    t_x86 = _DEFAULT_TARGETS[eff_os]["x86_64"]

    existing_cfg: dict | None = None
    if merge_path is not None:
        _check_no_symlinks_in_path(merge_path)
        if merge_path.is_symlink():
            raise ValueError(f"refusing symlink merge target: {merge_path}")
        if not merge_path.is_file():
            raise FileNotFoundError(f"merge suite file not found: {merge_path}")
        try:
            parsed = json.loads(merge_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"invalid JSON in merge suite {merge_path}: {exc}") from exc
        if (
            not isinstance(parsed, dict)
            or not isinstance(parsed.get("builds"), dict)
            or not isinstance(parsed.get("checks"), list)
        ):
            raise ValueError(
                f"invalid pequiv suite schema in {merge_path}: expected object with 'builds' dict and 'checks' list"
            )
        existing_cfg = parsed

    write_path = out_path if out_path is not None else merge_path
    in_place_merge = merge_path is not None and write_path is not None and write_path.resolve() == merge_path.resolve()

    if write_path is not None:
        _check_no_symlinks_in_path(write_path)
        if write_path.is_symlink():
            raise ValueError(f"refusing to overwrite symlink: {write_path}")
        if write_path.resolve() == src_resolved:
            raise ValueError(f"refusing to overwrite input source header: {write_path}")
        if write_path.exists() and not force and not in_place_merge:
            raise FileExistsError(f"output file already exists (use --force): {write_path}")

    # Determine base_dir and relative header path
    old_eff_base: Path | None = None
    if existing_cfg is not None and merge_path is not None:
        if isinstance(existing_cfg.get("base_dir"), str):
            old_eff_base = (merge_path.resolve().parent / existing_cfg["base_dir"]).resolve()
        else:
            old_eff_base = merge_path.resolve().parent

    if base_dir is not None:
        eff_base = base_dir.resolve()
    elif old_eff_base is not None:
        eff_base = old_eff_base
    elif write_path is not None:
        eff_base = write_path.resolve().parent
    else:
        eff_base = src_resolved.parent

    header_rel = _rel_or_abs(src_resolved, eff_base)
    if write_path is not None:
        try:
            base_dir_str = os.path.relpath(str(eff_base), str(write_path.resolve().parent))
        except ValueError:
            base_dir_str = str(eff_base)
    else:
        # Stdout destination is unknown; use absolute base_dir so redirected JSON resolves the header reliably
        base_dir_str = str(eff_base)

    builds: dict[str, dict] = {}
    checks: list[dict] = []

    for fn in selected_fns:
        b_neon = f"{fn}_neon"
        b_sse2 = f"{fn}_sse2"
        b_sc_arm = f"{fn}_scalar"
        b_sc_x86 = f"{fn}_scalar_x86"

        builds[b_neon] = {
            "kind": "header",
            "header": header_rel,
            "fn": fn,
            "target": t_arm64,
        }
        b_sse2_entry: dict = {
            "kind": "header",
            "header": header_rel,
            "fn": fn,
            "target": t_x86,
        }
        if x86_extra_flags:
            b_sse2_entry["flags"] = list(x86_extra_flags)
        builds[b_sse2] = b_sse2_entry
        builds[b_sc_arm] = {
            "kind": "header",
            "header": header_rel,
            "fn": fn,
            "target": t_arm64,
            "defines": [macro],
        }
        builds[b_sc_x86] = {
            "kind": "header",
            "header": header_rel,
            "fn": fn,
            "target": t_x86,
            "defines": [macro],
        }

        checks.append(
            {
                "name": f"{fn} neon=scalar",
                "mode": "checked",
                "a": {"build": b_neon},
                "b": {"build": b_sc_arm},
                "bytes": bytes_width,
                "expect": "Equal (checked)",
            }
        )
        checks.append(
            {
                "name": f"{fn} sse2=scalar",
                "mode": "checked",
                "a": {"build": b_sse2},
                "b": {"build": b_sc_x86},
                "bytes": bytes_width,
                "expect": "Equal (checked)",
            }
        )
        if include_cross_arch:
            checks.append(
                {
                    "name": f"{fn} neon=sse2",
                    "mode": "checked",
                    "a": {"build": b_neon},
                    "b": {"build": b_sse2},
                    "bytes": bytes_width,
                    "expect": "Equal (checked)",
                }
            )

    if existing_cfg is not None:
        merged_builds: dict[str, dict] = {}
        for k, v in existing_cfg["builds"].items():
            if isinstance(v, dict):
                entry = dict(v)
                # Rebase existing relative header paths if eff_base changed from old_eff_base
                if old_eff_base is not None and old_eff_base != eff_base and isinstance(entry.get("header"), str):
                    hp = Path(entry["header"])
                    if not hp.is_absolute():
                        entry["header"] = _rel_or_abs((old_eff_base / hp).resolve(), eff_base)
                merged_builds[k] = entry
            else:
                merged_builds[k] = v
        merged_builds.update(builds)
        stale_cross_names = (
            {f"{fn} neon=sse2" for fn in selected_fns} if not include_cross_arch else set()
        )
        merged_checks: list[dict] = [
            (dict(c) if isinstance(c, dict) else c)
            for c in existing_cfg["checks"]
            if not (isinstance(c, dict) and c.get("name") in stale_cross_names)
        ]
        name_to_idx = {
            c.get("name"): idx
            for idx, c in enumerate(merged_checks)
            if isinstance(c, dict) and isinstance(c.get("name"), str)
        }
        for chk in checks:
            cname = chk.get("name")
            if isinstance(cname, str) and cname in name_to_idx:
                merged_checks[name_to_idx[cname]] = chk
            else:
                if isinstance(cname, str):
                    name_to_idx[cname] = len(merged_checks)
                merged_checks.append(chk)
        suite_cfg = dict(existing_cfg)
        suite_cfg.setdefault("schema_version", 1)
        if suite_name is not None:
            suite_cfg["suite"] = suite_name
        elif "suite" not in suite_cfg:
            suite_cfg["suite"] = f"{src_resolved.stem}-equiv"
        # Recompute base_dir whenever writing to a different directory or base_dir was overridden/missing
        if (
            base_dir is not None
            or "base_dir" not in suite_cfg
            or (write_path is not None and merge_path is not None and write_path.resolve().parent != merge_path.resolve().parent)
        ):
            suite_cfg["base_dir"] = base_dir_str
        suite_cfg["builds"] = merged_builds
        suite_cfg["checks"] = merged_checks
    else:
        suite_cfg = {
            "schema_version": 1,
            "suite": suite_name or f"{src_resolved.stem}-equiv",
            "base_dir": base_dir_str,
            "builds": builds,
            "checks": checks,
        }

    if write_path is not None:
        write_path.parent.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps(suite_cfg, indent=2) + "\n"
        if not force and not in_place_merge:
            # Atomic exclusive creation with O_NOFOLLOW prevents TOCTOU overwrite/symlink attacks
            fd = os.open(str(write_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload_text)
        else:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{write_path.name}.", suffix=".tmp", dir=str(write_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload_text)
                os.replace(tmp_name, write_path)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise

    return suite_cfg
