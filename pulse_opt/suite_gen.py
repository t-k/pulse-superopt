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
    out_path: Path | None = None,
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

    if out_path is not None:
        _check_no_symlinks_in_path(out_path)
        if out_path.is_symlink():
            raise ValueError(f"refusing to overwrite symlink: {out_path}")
        if out_path.resolve() == src_resolved:
            raise ValueError(f"refusing to overwrite input source header: {out_path}")
        if out_path.exists() and not force:
            raise FileExistsError(f"output file already exists (use --force): {out_path}")

    # Determine base_dir and relative header path
    if base_dir is not None:
        eff_base = base_dir.resolve()
    elif out_path is not None:
        eff_base = out_path.resolve().parent
    else:
        eff_base = src_resolved.parent

    header_rel = _rel_or_abs(src_resolved, eff_base)
    if out_path is not None:
        try:
            base_dir_str = os.path.relpath(str(eff_base), str(out_path.resolve().parent))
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
        builds[b_sse2] = {
            "kind": "header",
            "header": header_rel,
            "fn": fn,
            "target": t_x86,
        }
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

    suite_cfg = {
        "schema_version": 1,
        "suite": suite_name or f"{src_resolved.stem}-equiv",
        "base_dir": base_dir_str,
        "builds": builds,
        "checks": checks,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps(suite_cfg, indent=2) + "\n"
        if not force:
            # Atomic exclusive creation with O_NOFOLLOW prevents TOCTOU overwrite/symlink attacks
            fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload_text)
        else:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload_text)
                os.replace(tmp_name, out_path)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise

    return suite_cfg
