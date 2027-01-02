"""Drop-in `pulse-opt build` driver with budget control, profile prioritization, and persistent proof cache.

Security & soundness invariants:
- Original user source files are NEVER modified in place; verified patches are applied into
  a private temporary copy mapped to the original input path by a Clang VFS overlay.
  The compiler retains the original dependency and default output names.
- Preprocessor flags (`-D`, `-U`, `-I`, `-iquote`, `-include`) are forwarded to proof
  compilation AND bound into the cache key via preprocessed source hash (`clang -E`).
- Every cached entry used under `--require-proof` (default True) is cryptographically bound
  to BOTH the current LHS IR and the cached candidate C IR: the driver derives the bundle
  path strictly from the cache key, replays the bundle solver-free, and verifies that
  `sha256(lhs.ll) == sha256(bundle/a.ll)`, `sha256(rhs.ll) == sha256(bundle/b.ll)`, and
  `manifest.footprint` matches the requested evidence mode.
- `--cached-only` regenerates recorded candidates without invoking a SAT solver.
- Cache directory & report output reject symlinks (`O_NOFOLLOW` / ancestor checks) and use
  `fcntl.flock` + atomic replace.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

from .ast_usesite import patch_use_site_calls_ast
from .bench import _analyze_tsv, render_driver_c
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .g1_synth import CandidateSpec, _classify_mixed_probe, extract_byte_truth_table, synthesize_candidates
from .ir_pipeline import (
    USE_SITE_EXPRESSIONS,
    KernelArtifact,
    compare_artifacts,
    compile_kernel,
    repair_backend_undo_c,
    validate_c_identifier,
)
from .k2_store import pareto_frontier
from .reprove import decode_make_dependencies, snapshot_inputs, verify_inputs
from .pal_contract import PalContract, PalContractError, certificate_signatures, load_pal_contract
from .pgs_bridge import emit_pgs_derived_cert
from .toolchain import Toolchain
from .tv_validate import (
    _compiler_driver_index,
    _detect_unsafe_wrapper,
    _is_cpp_std_flag,
    _source_overlay,
    _mask_c_comments_and_strings,
    extract_ir_build_flags,
    normalize_single_c_compiler_cmd,
)

CACHE_SCHEMA = "popt-proof-cache-v1"
REPORT_SCHEMA = "popt-build-report-v1"

# Compiler flags that consume the next argv token (so a following `.c` filename is NOT a source input)
_FLAGS_WITH_ARG = frozenset({
    "--config", "--sysroot", "-Xlinker", "-Xassembler", "-Xpreprocessor", "-iprefix", "-iwithprefix", "-iwithprefixbefore",
    "-o", "-I", "-iquote", "-isystem", "-idirafter", "-include", "-imacros", "-ivfsoverlay",
    "-D", "-U", "-arch", "--target", "-target", "-isysroot", "-MF", "-MT", "-MQ", "-MJ", "--serialize-diagnostics", "-x", "-Xclang", "-mllvm",
})
_PASSTHROUGH_ONLY_FLAGS = frozenset({"-E", "-M", "-MM", "-fsyntax-only"})
_C_LANG_MODES = frozenset({"c", "c-header", "c-cpp-output"})
_CPP_LANG_MODES = frozenset({
    "c++",
    "c++-header",
    "c++-cpp-output",
    "objective-c++",
    "objective-c++-header",
    "objective-c++-cpp-output",
})
_CPP_EXTENSIONS = frozenset({".cpp", ".cc", ".cxx", ".c++", ".cp", ".hpp", ".hh", ".hxx", ".mm"})
_OTHER_SOURCE_EXTENSIONS = frozenset({".m", ".i", ".ii", ".mi", ".mii", ".s", ".asm", ".sx", ".f", ".f90", ".f95", ".for", ".cu", ".cl"})
_OBJECT_OR_LIB_EXTENSIONS = frozenset({".o", ".obj", ".a", ".lib", ".so", ".dylib", ".dll"})
_CPP_DRIVER_RE = re.compile(
    r"(?:\+\+|(?:^|[-_])(?:[a-z0-9]*cxx|icpc|icpx))(?:-\d+(?:\.\d+)*)?(?:\.exe)?$"
)
_NON_CLANG_DRIVER_RE = re.compile(
    r"^(?:.*[-_])?(?:x?gcc|g\+\+|tcc|icc|icpc|icx|icpx|nvc|nvc\+\+|cl)(?:-\d+(?:\.\d+)*)?(?:\.exe)?$"
)
_CPP_DRIVER_MODES = frozenset({"--driver-mode=g++", "--driver-mode=c++"})
_CONTROL_KEYWORDS = frozenset({"if", "else", "while", "for", "switch", "return", "do", "case", "sizeof", "alignof", "_Alignof"})


def _resolve_driver_path(driver_tok: str) -> Path | None:
    """Resolve compiler driver token to a concrete executable path, or None if not found."""
    if not driver_tok:
        return None
    found = shutil.which(driver_tok)
    if found:
        return Path(found)
    if Path(driver_tok).is_file():
        return Path(driver_tok)
    return None


def _inspect_driver_clang(compiler_cmd: list[str], driver_idx: int) -> tuple[bool, str | None, Path | None]:
    """Verify that the real compiler driver at `driver_idx` is a Clang-family executable."""
    if not compiler_cmd or driver_idx < 0 or driver_idx >= len(compiler_cmd):
        return False, "missing_driver", None
    driver_tok = compiler_cmd[driver_idx]
    driver_name = Path(driver_tok).name.lower()
    if driver_idx > 0 and Path(compiler_cmd[driver_idx - 1]).name.lower() == "zig":
        return False, f"unsupported_zig_driver:{driver_name}", _resolve_driver_path(compiler_cmd[driver_idx - 1])
    if _NON_CLANG_DRIVER_RE.match(driver_name):
        return False, f"non_clang_driver_name:{driver_name}", _resolve_driver_path(driver_tok)
    driver_path = _resolve_driver_path(driver_tok)
    if driver_path is None:
        return False, f"driver_not_found:{driver_tok}", None
    fp_bytes = _clang_fingerprint_bytes(driver_path)
    ver_bytes = fp_bytes.split(b"\0", 1)[0]
    if b"clang" not in ver_bytes.lower():
        return False, f"non_clang_driver_version:{driver_name}", driver_path
    return True, None, driver_path


def _is_cpp_compiler_driver(argv0: str) -> bool:
    """Return True when the compiler executable invokes C++ mode by default (e.g. clang++, g++, c++, em++, mpicxx)."""
    name = Path(argv0).name.lower()
    return name in ("c++", "cc++", "g++", "clang++", "icpc", "icpx", "nvc++") or bool(_CPP_DRIVER_RE.search(name))


def _is_cpp_compiler_cmd(compiler_cmd: list[str]) -> bool:
    """Return True if a compiler invocation uses a C++ driver (including via ccache/sccache) or --driver-mode=g++."""
    if not compiler_cmd:
        return False
    driver_idx = _compiler_driver_index(compiler_cmd)
    if _is_cpp_compiler_driver(compiler_cmd[driver_idx]):
        return True
    i = driver_idx + 1
    while i < len(compiler_cmd):
        tok = compiler_cmd[i]
        if (tok in _FLAGS_WITH_ARG or tok in ("-l", "-L")) and i + 1 < len(compiler_cmd):
            i += 2
            continue
        if tok.lower() in _CPP_DRIVER_MODES:
            return True
        i += 1
    return False


def _probe_gc_flags() -> list[str]:
    """Return dead-code-stripping flags so truth-table probes ignore unrelated extern references in a TU."""
    if sys.platform == "darwin":
        return ["-ffunction-sections", "-fdata-sections", "-Wl,-dead_strip"]
    if sys.platform.startswith("linux"):
        return ["-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections"]
    return []


def _skip_balanced_parens(text: str, open_idx: int) -> int:
    """Given `text[open_idx] == '('`, return index of matching `')'`, or -1 if unbalanced."""
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _strip_gnu_attributes(decl: str) -> str:
    """Remove `__attribute__((...))` blocks from a C declaration header using balanced paren matching."""
    out: list[str] = []
    i = 0
    n = len(decl)
    while i < n:
        if decl.startswith("__attribute__", i):
            k = i + len("__attribute__")
            while k < n and decl[k].isspace():
                k += 1
            if k < n and decl[k] == "(":
                end_a = _skip_balanced_parens(decl, k)
                if end_a > 0:
                    out.append(" ")
                    i = end_a + 1
                    continue
        out.append(decl[i])
        i += 1
    return "".join(out)


def _strip_pp_lines(text: str) -> str:
    """Remove `#...` preprocessor directive lines (including `\\` line continuations)."""
    kept: list[str] = []
    in_pp = False
    for ln in text.splitlines():
        if in_pp:
            in_pp = ln.rstrip("\r\n").endswith("\\")
            continue
        if ln.lstrip().startswith("#"):
            in_pp = ln.rstrip("\r\n").endswith("\\")
            continue
        kept.append(ln)
    return "\n".join(kept)


def _has_c_function_definition(src_text: str, fn_name: str) -> bool:
    """Return True if `src_text` contains a C function definition body for `fn_name` outside comments/strings.

    Rejects call-site/control-flow patterns such as `if (my_fn(p)) {`, `while (my_fn(p)) {`,
    `switch (my_fn(p)) {`, and nested bodies, while accepting qualifiers and `__attribute__((...))`.
    """
    masked = _mask_c_comments_and_strings(src_text)
    name_re = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    n = len(masked)
    for m in name_re.finditer(masked):
        open_p = m.end() - 1
        close_p = _skip_balanced_parens(masked, open_p)
        if close_p < 0:
            continue
        params = masked[open_p:close_p]
        if ";" in params or "{" in params or "}" in params:
            continue

        # Allow trailing `__attribute__((...))` between `)` and `{`
        j = close_p + 1
        while j < n:
            while j < n and masked[j].isspace():
                j += 1
            if masked.startswith("__attribute__", j):
                k = j + len("__attribute__")
                while k < n and masked[k].isspace():
                    k += 1
                if k < n and masked[k] == "(":
                    end_a = _skip_balanced_parens(masked, k)
                    if end_a > 0:
                        j = end_a + 1
                        continue
            break
        if j >= n or masked[j] != "{":
            continue

        prefix_end = m.start()
        # Reject immediately if preceded by non-declaration punctuation like `(`, `,`, `=`, `!`, `?`, `&`, `|`
        ws_back = prefix_end - 1
        while ws_back >= 0 and masked[ws_back].isspace():
            ws_back -= 1
        if ws_back < 0:
            continue
        prev_ch = masked[ws_back]
        if not (prev_ch.isalnum() or prev_ch in ("_", "*", ")")):
            continue

        # Scan backward to previous `;` or `}` (reject if inside another `{` body)
        k = prefix_end - 1
        while k >= 0 and masked[k] not in (";", "}"):
            if masked[k] == "{":
                break
            k -= 1
        if k >= 0 and masked[k] == "{":
            continue

        raw_decl = _strip_pp_lines(masked[k + 1 : prefix_end])
        decl_clean = " ".join(_strip_gnu_attributes(raw_decl).split())
        if not decl_clean:
            continue
        if any(ch in decl_clean for ch in ("(", ")", "=", "?", ":", "&", "|", ",")):
            continue
        decl_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", decl_clean)
        if not decl_tokens or any(tok in _CONTROL_KEYWORDS for tok in decl_tokens):
            continue
        return True
    return False


def _preprocessed_source_text(
    src_path: Path, include_dirs: list[Path], pp_flags: list[str], tc: Toolchain, *, source_name: str | None = None
) -> str | None:
    """Run `clang -E -P` on `src_path` and return preprocessed text, or None on failure."""
    cmd = [str(tc.clang)]
    cmd.extend([f"-I{d}" for d in include_dirs] + pp_flags + ["-E", "-P", source_name or str(src_path)])
    res = _run_bounded(cmd, timeout=15)
    if res.returncode == 0 and not res.timed_out:
        return res.stdout
    return None


def _instrumentation(flag: str) -> bool:
    return flag.partition("=")[0] in {
        "-fprofile-instr-generate", "-fprofile-generate", "-fcs-profile-generate",
        "-fcoverage-mapping", "--coverage", "-coverage", "-fprofile-arcs", "-ftest-coverage",
        "-fcoverage-mcdc", "-fprofile-continuous",
    }


def _internal_flags(flags):
    tokens = iter(flags)
    for flag in tokens:
        if not _instrumentation(flag):
            yield flag
            if flag in _FLAGS_WITH_ARG:
                yield next(tokens, "")


def _profile_env(directory):
    return dict(os.environ, LLVM_PROFILE_FILE=str(directory / "internal-%p.profraw"),
                GCOV_PREFIX=str(directory))


def _host_probe_flags(flags: list[str]) -> list[str]:
    """Keep target ISA options out of the executable used only for candidate discovery."""
    result = []
    tokens = _internal_flags(flags)
    for token in tokens:
        if token in ("-arch", "-target", "--target", "-mllvm"):
            next(tokens, None)
        elif not token.startswith(("-m", "--target=", "-target=")):
            result.append(token)
            if token in _FLAGS_WITH_ARG:
                result.append(next(tokens, ""))
    return result


def _extract_truth_table_for_build(
    src_shadow: Path,
    fn_name: str,
    use_site: str,
    tc: Toolchain,
    *,
    include_dirs: list[Path],
    extra_flags: list[str],
    width_bytes: int,
    lhs_art: KernelArtifact | None = None,
) -> tuple[str, set[int]]:
    """Extract byte truth table while stripping unreachable TU symbols that reference other TUs.

    First links the probe with dead-section garbage collection (`-Wl,-dead_strip` / `-Wl,--gc-sections`)
    so unrelated functions calling `extern` helpers do not fail probe linking. If that fails on the host
    architecture and `lhs_art.ll_path` is available, falls back to linking the probe directly against the
    self-contained `pulse_opt_target` IR module.
    """
    validate_c_identifier(fn_name, "fn_name")
    if use_site not in USE_SITE_EXPRESSIONS:
        raise ValueError(f"unsupported use_site: {use_site!r}")
    expr = USE_SITE_EXPRESSIONS[use_site].format(fn=fn_name)
    gc_flags = _probe_gc_flags()

    def _probe_main(eval_expr: str, decl: str = "") -> str:
        return (
            "#include <stdint.h>\n"
            "#include <stdio.h>\n"
            "#include <string.h>\n"
            f"{decl}"
            f"static uint32_t probe_eval(const uint8_t *p) {{ return {eval_expr}; }}\n"
            "int main(void) {\n"
            f"  _Alignas(64) uint8_t buf[{width_bytes}];\n"
            "  uint32_t vals[256];\n"
            "  for (unsigned b = 0; b < 256U; b++) {\n"
            f"    memset(buf, (int)b, {width_bytes});\n"
            "    vals[b] = probe_eval(buf);\n"
            '    printf("%u\\n", vals[b]);\n'
            "  }\n"
            "  int b0 = 0, b1 = -1;\n"
            "  for (int b = 1; b < 256; b++) {\n"
            "    if (vals[b] != vals[b0]) { b1 = b; break; }\n"
            "  }\n"
            '  if (b1 < 0) {\n    printf("SAME\\n");\n  } else {\n'
            f"    memset(buf, b0, {width_bytes}); buf[0] = (uint8_t)b1; uint32_t r1 = probe_eval(buf);\n"
            f"    memset(buf, b0, {width_bytes}); buf[1] = (uint8_t)b1; uint32_t r2 = probe_eval(buf);\n"
            f"    memset(buf, b0, {width_bytes}); buf[0] = (uint8_t)b1; buf[2] = (uint8_t)b1; uint32_t r3 = probe_eval(buf);\n"
            f"    memset(buf, b1, {width_bytes}); buf[0] = (uint8_t)b0; uint32_t r4 = probe_eval(buf);\n"
            f"    memset(buf, b1, {width_bytes}); buf[1] = (uint8_t)b0; uint32_t r5 = probe_eval(buf);\n"
            f"    memset(buf, b1, {width_bytes}); buf[0] = (uint8_t)b0; buf[2] = (uint8_t)b0; uint32_t r6 = probe_eval(buf);\n"
            '    printf("MIX %d %d %u %u %u %u %u %u\\n", b0, b1, r1, r2, r3, r4, r5, r6);\n'
            "  }\n"
            "  return 0;\n"
            "}\n"
        )

    def _parse_probe_output(out: str) -> tuple[str, set[int]]:
        lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
        if len(lines) != 257:
            raise RuntimeError(f"probe_run_failed: expected 257 lines, got {len(lines)}")
        vals = [int(x) for x in lines[:256]]
        mixed: dict[str, int] | None = None
        if lines[256].startswith("MIX "):
            parts = [int(x) for x in lines[256].split()[1:]]
            mixed = {
                "b0": parts[0],
                "b1": parts[1],
                "b1_at_0": parts[2],
                "b1_at_1": parts[3],
                "b1_at_02": parts[4],
                "b0_at_0": parts[5],
                "b0_at_1": parts[6],
                "b0_at_02": parts[7],
            }
        uniq = set(vals)
        if use_site == "none":
            return _classify_mixed_probe(vals, mixed, width_bytes, "auto")
        if use_site in ("ne16", "lt16", "ne0"):
            if not (uniq <= {0, 1}):
                raise ValueError(f"expected boolean outputs for {use_site}, got {sorted(uniq)}")
            return "any_true", {b for b, v in enumerate(vals) if v == 1}
        if not (uniq <= {0, 1}):
            raise ValueError(f"expected boolean outputs for {use_site}, got {sorted(uniq)}")
        return "all_false", {b for b, v in enumerate(vals) if v == 0}

    with tempfile.TemporaryDirectory(prefix="popt-probe-") as tmp_str:
        tmp = Path(tmp_str)
        src_c = tmp / "probe.c"
        bin_p = tmp / "probe"
        src_c.write_text(_probe_main(expr), encoding="utf-8")
        inc_flags = [f"-I{src_shadow.resolve().parent}"] + [f"-I{d.resolve()}" for d in include_dirs]
        cmd = (
            tc.clang_host_flags()
            + inc_flags
            + _host_probe_flags(extra_flags)
            + gc_flags
            + ["-include", str(src_shadow.resolve()), str(src_c), "-o", str(bin_p)]
        )
        c_res = _run_bounded(cmd, timeout=30)
        if c_res.timed_out:
            raise RuntimeError("probe_link_failed: timed out compiling probe")
        first_err = ""
        if c_res.returncode == 0:
            r_res = _run_bounded([str(bin_p)], timeout=10, env=_profile_env(tmp))
            if r_res.timed_out or r_res.returncode != 0:
                raise RuntimeError(f"probe_run_failed: exit={r_res.returncode}")
            return _parse_probe_output(r_res.stdout)

        err_lines = [ln.strip() for ln in (c_res.stderr or c_res.stdout).splitlines() if ln.strip()]
        first_err = err_lines[0][:200] if err_lines else f"exit={c_res.returncode}"

        # Fallback: link probe directly against self-contained `pulse_opt_target` IR on host arch
        host_arch = "x86_64" if os.uname().machine.lower() in ("x86_64", "amd64") else "aarch64"
        if tc.arch == host_arch and lhs_art is not None and lhs_art.ll_path and Path(lhs_art.ll_path).is_file():
            ir_probe_c = tmp / "probe_ir.c"
            ir_bin_p = tmp / "probe_ir"
            decl = f"extern uint32_t {lhs_art.wrapper_symbol}(const uint8_t *p);\n"
            ir_probe_c.write_text(_probe_main(f"{lhs_art.wrapper_symbol}(p)", decl=decl), encoding="utf-8")
            ir_cmd = tc.clang_host_flags() + gc_flags + [str(ir_probe_c), str(lhs_art.ll_path), "-o", str(ir_bin_p)]
            ir_c_res = _run_bounded(ir_cmd, timeout=30)
            if not ir_c_res.timed_out and ir_c_res.returncode == 0:
                ir_r_res = _run_bounded([str(ir_bin_p)], timeout=10, env=_profile_env(tmp))
                if not ir_r_res.timed_out and ir_r_res.returncode == 0:
                    return _parse_probe_output(ir_r_res.stdout)
                raise RuntimeError(f"probe_run_failed: exit={ir_r_res.returncode}")

        raise RuntimeError(f"probe_link_failed: {first_err}")


def _tv_footprint(mode: str, source: Path, callers: list[str], width: int,
                  contracts: dict[tuple[str, str], PalContract]) -> str:
    """TV has one mode per batch. A callee's window never licenses a caller read."""
    for caller in callers:
        contract = contracts.get((str(source.resolve()), caller))
        if contract is None or contract.read_window_bytes < width:
            return "lhs-implied"
    return mode


def _summarize_tv_failure(tv_rep: dict) -> str:
    """Extract a concise single-line reason from a TV validation report (e.g. !tbaa hint)."""
    err = tv_rep.get("error")
    if isinstance(err, str) and err.strip():
        line = err.strip().splitlines()[0][:240]
        if "!tbaa" in line and "-fno-strict-aliasing" not in line:
            line += " (compile with -fno-strict-aliasing)"
        return line
    for fn_r in tv_rep.get("functions") or []:
        if isinstance(fn_r, dict) and not fn_r.get("verified"):
            verdict = str(fn_r.get("verdict") or "tv_failed").strip().splitlines()[0][:220]
            if "!tbaa" in verdict and "-fno-strict-aliasing" not in verdict:
                verdict += " (compile with -fno-strict-aliasing)"
            return f"{fn_r.get('fn_name', '?')}: {verdict}"
    diffs = tv_rep.get("unexpected_symbol_diffs") or []
    if diffs:
        return "unchanged_symbols_diff: " + ", ".join(str(x) for x in diffs[:3])
    return "tv_validation_failed"


def _tv_compiler_flags_hash(
    compiler_cmd: list[str],
    orig_src: Path,
    patched_src: Path | None = None,
    *,
    driver_path: Path | None = None,
) -> str:
    """Hash normalized single-C compilation flags, driver mode, and real driver binary fingerprint."""
    srcs = {orig_src.resolve()}
    if patched_src is not None:
        srcs.add(patched_src.resolve())
    norm_cmd = normalize_single_c_compiler_cmd(compiler_cmd, srcs)
    ir_flags = extract_ir_build_flags(norm_cmd, srcs)
    driver_kind = "cpp" if _is_cpp_compiler_cmd(compiler_cmd) else "c"
    eff_driver = driver_path
    d_idx = _compiler_driver_index(compiler_cmd) if compiler_cmd else 0
    if eff_driver is None and compiler_cmd and 0 <= d_idx < len(compiler_cmd):
        eff_driver = _resolve_driver_path(compiler_cmd[d_idx])
    driver_fp = _clang_fingerprint_bytes(eff_driver) if eff_driver is not None else b""
    if not driver_fp and compiler_cmd and 0 <= d_idx < len(compiler_cmd):
        driver_fp = f"unresolved:{compiler_cmd[d_idx]}".encode("utf-8")
    h = hashlib.sha256()
    h.update(f"driver={driver_kind}\0".encode("utf-8"))
    if 0 <= d_idx < len(compiler_cmd):
        h.update(os.fsencode(compiler_cmd[d_idx]) + b"\0")
    h.update(b"driver_fp\0" + driver_fp + b"\0")
    h.update(b"flags\0" + "\0".join(ir_flags).encode("utf-8"))
    return h.hexdigest()


def _driver_preprocess_hashes(
    driver_exe: Path | str,
    src_path: Path | str,
    ir_flags: list[str],
    *,
    timeout: int = 15,
) -> tuple[str, str] | None:
    """Return `(sha256(-E -P), sha256(sorted -dM -E))` for `driver_exe` on `src_path`, or None on failure."""
    base = [str(driver_exe)]
    base.extend(ir_flags)
    base.append("-Wno-unused-command-line-argument")
    res_ep = _run_bounded(base + ["-E", "-P", str(src_path)], timeout=timeout)
    if res_ep.returncode != 0 or res_ep.timed_out:
        return None
    res_dm = _run_bounded(base + ["-dM", "-E", str(src_path)], timeout=timeout)
    if res_dm.returncode != 0 or res_dm.timed_out:
        return None
    ep_sha = hashlib.sha256(res_ep.stdout.encode("utf-8")).hexdigest()
    dm_sorted = "\n".join(sorted(res_dm.stdout.splitlines()))
    dm_sha = hashlib.sha256(dm_sorted.encode("utf-8")).hexdigest()
    return ep_sha, dm_sha


def _collect_sibling_sources_and_flags(
    compiler_cmd: list[str],
    driver_idx: int,
) -> tuple[list[tuple[int, Path, str | None]], list[str]]:
    """Collect `(argv_idx, source_path, explicit_lang)` entries and shared preprocess flags."""
    sources: list[tuple[int, Path, str | None]] = []
    shared_flags: list[str] = []
    current_lang: str | None = None
    _drop_pp = frozenset({"-c", "-S", "-E", "-M", "-MM", "-MD", "-MMD", "-MP", "-fsyntax-only", "-emit-llvm"})
    _drop_with_arg = frozenset({"-o", "-MF", "-MT", "-MQ", "-MJ", "--serialize-diagnostics"})
    _skip_lang_modes = frozenset({"none", "assembler", "cpp-output", "c-cpp-output", "c++-cpp-output"})
    _preprocess_exts = _CPP_EXTENSIONS | frozenset({".c", ".m", ".s", ".sx", ".cu", ".cl"})

    i = driver_idx + 1
    while i < len(compiler_cmd):
        tok = compiler_cmd[i]
        if tok == "-x" and i + 1 < len(compiler_cmd):
            current_lang = compiler_cmd[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("-x") and len(tok) > 2:
            current_lang = tok[2:].strip().lower()
            i += 1
            continue
        if tok in _drop_pp or _auxiliary_flag(tok):
            i += 1
            continue
        if tok in _drop_with_arg and i + 1 < len(compiler_cmd):
            i += 2
            continue
        if tok.startswith(("-o", "-MF", "-MT", "-MQ", "-MJ", "--serialize-diagnostics=")) and len(tok) > 2:
            i += 1
            continue
        if tok in _FLAGS_WITH_ARG and i + 1 < len(compiler_cmd):
            shared_flags.extend([tok, compiler_cmd[i + 1]])
            i += 2
            continue
        if tok.startswith(("-l", "-L", "-Wl,")):
            i += 2 if tok in ("-l", "-L") else 1
            continue
        if not tok.startswith("-"):
            p = Path(tok)
            suf_raw = p.suffix
            suf_low = suf_raw.lower()
            if current_lang not in (None, "none"):
                if current_lang not in _skip_lang_modes and p.is_file():
                    sources.append((i, p.resolve(), current_lang))
                i += 1
                continue
            if suf_low in _OBJECT_OR_LIB_EXTENSIONS:
                i += 1
                continue
            is_known_src = (suf_raw in (".c", ".C", ".S")) or (suf_low in _preprocess_exts and suf_low != ".s")
            if is_known_src and p.is_file():
                sources.append((i, p.resolve(), current_lang))
                i += 1
                continue
            if suf_raw in (".c", ".C", ".S") or suf_low in _CPP_EXTENSIONS or suf_low in _OTHER_SOURCE_EXTENSIONS:
                i += 1
                continue
        shared_flags.append(tok)
        i += 1
    return sources, shared_flags


def _sibling_tu_preprocess_hash(
    driver_exe: Path | str,
    sib_path: str,
    sib_lang: str | None,
    shared_flags: list[str],
    extra_flags: list[str],
    *,
    reject_includes: set[Path] | None = None,
    timeout: int = 15,
) -> str | None:
    """Hash both `-E` and `-E -P` output for a sibling TU with/without `extra_flags`, or None on failure."""
    is_cpp = (
        (sib_lang in _CPP_LANG_MODES)
        if sib_lang is not None and sib_lang != "none"
        else (Path(sib_path).suffix == ".C" or Path(sib_path).suffix.lower() in _CPP_EXTENSIONS)
    )
    lang_flags: list[str] = []
    for tok in shared_flags:
        if tok.startswith("-std="):
            if is_cpp and not _is_cpp_std_flag(tok):
                continue
            if not is_cpp and _is_cpp_std_flag(tok):
                continue
        lang_flags.append(tok)
    cmd = [str(driver_exe)]
    cmd.extend(extra_flags)
    cmd.extend(lang_flags)
    if sib_lang is not None and sib_lang != "none":
        cmd.extend(["-x", sib_lang])
    digests = hashlib.sha256()
    for flags in (["-E"], ["-E", "-P"]):
        res = _run_bounded([*cmd, "-Wno-unused-command-line-argument", *flags, sib_path], timeout=timeout)
        if res.returncode != 0 or res.timed_out:
            return None
        if reject_includes and flags == ["-E"]:
            # Flag 1 denotes file entry. Flag 2 returns to the including file.
            for match in re.finditer(r'^# \d+ ("(?:[^"\\]|\\.)*") 1(?: |$)', res.stdout, re.M):
                try:
                    name = json.loads(match[1])
                    if not name.startswith("<") and Path(name).resolve() in reject_includes:
                        return None
                except (OSError, ValueError, RuntimeError):
                    return None
        digests.update(hashlib.sha256(res.stdout.encode("utf-8")).digest())
    return digests.hexdigest()


def _tv_preprocessed_sha256(
    src_path: Path,
    normalized_cmd: list[str],
    tc: Toolchain,
    *,
    orig_dir: Path | None = None,
    source_paths: set[Path] | None = None,
    include_orig_iquote: bool = True,
    overlay: list[str] | None = None,
    source_name: str | None = None,
    timeout: int = 15,
) -> str | None:
    """Hash preprocessed TU output under the exact `extract_ir_build_flags` used by TV, or None on failure.

    Never falls back to raw source bytes because TV cache verification must fail closed when
    preprocessing under the real TV build flags fails.
    """
    srcs = {p.resolve() for p in (source_paths or {src_path})}
    ir_flags = extract_ir_build_flags(normalized_cmd, srcs)
    cmd = [str(tc.clang)]
    if include_orig_iquote:
        eff_orig_dir = orig_dir if orig_dir is not None else src_path.parent
        cmd.append(f"-iquote{eff_orig_dir}")
    cmd.extend(ir_flags)
    cmd.append("-Wno-unused-command-line-argument")
    if "-P" in ir_flags:
        return None
    cmd.extend(overlay or [])
    cmd.append("-E")
    cmd.append(source_name or str(src_path))
    res = _run_bounded(cmd, timeout=timeout)
    if res.returncode != 0 or res.timed_out:
        return None
    h = hashlib.sha256(res.stdout.encode("utf-8"))
    h.update(b"\0flags\0" + "\0".join(ir_flags).encode("utf-8"))
    return h.hexdigest()


def format_build_summary(report: dict) -> str:
    """Format a human-readable build summary including skip/rejection reasons."""
    lines = [
        f"pulse-opt build (cpu={report['cpu']}, evidence={report['evidence']}, "
        f"budget={report['budget_sec']}s, cached_only={report['cached_only']}, "
        f"rc={report['compiler_rc']}, elapsed={report['elapsed_sec']}s)"
    ]
    if report.get("assumption_notice"):
        lines.append(f"  [ASSUMPTION] {report['assumption_notice']}")
    for cpp_path in report.get("skipped_cpp_inputs") or []:
        lines.append(f"  [skipped_cpp] {cpp_path}")
    for d in report.get("decisions") or []:
        reason_suffix = f" ({d['reason']})" if d.get("reason") else ""
        lines.append(
            f"  {d['fn_name']}: {d['status']} cand={d['candidate']} "
            f"insns={d['insn_delta']:+d} bytes={d['bytes_delta']:+d}{reason_suffix}"
        )
    return "\n".join(lines)


def parse_duration(spec: str) -> float:
    """Parse duration string such as '500ms', '10s', '5m', '2h' into seconds."""
    s = spec.strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|m|h)?", s)
    if not m:
        raise ValueError(f"invalid duration: {spec!r} (expected e.g. 10s, 5m, 2h, 500ms)")
    val = float(m.group(1))
    unit = m.group(2) or "s"
    if val < 0:
        raise ValueError(f"duration must be non-negative: {spec!r}")
    mult = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    return val * mult


def parse_profile(path: Path) -> dict[str, float]:
    """Parse hot-function weights from JSON (`{"functions": {"fn": w}}`) or `perf report --stdio`."""
    _check_no_symlinks_in_path(path)
    raw = path.read_text(encoding="utf-8")
    stripped = raw.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        if not isinstance(data, dict):
            raise ValueError("profile JSON must be an object")
        fns = data.get("functions", data)
        if not isinstance(fns, dict):
            raise ValueError("profile JSON 'functions' must be an object")
        out: dict[str, float] = {}
        for k, v in fns.items():
            if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = float(v)
        return out

    out = {}
    for line in raw.splitlines():
        m = re.match(r"^\s*(\d+(?:\.\d+)?)%\s+\S+\s+\S+\s+\[\.\]\s+([A-Za-z_][A-Za-z0-9_]*)", line)
        if m:
            pct = float(m.group(1))
            fn = m.group(2)
            out[fn] = max(out.get(fn, 0.0), pct)
    return out


def discover_extended_candidates(src_text: str) -> list[dict]:
    """Return advisory source locations only. These never authorize a patch."""
    masked = _mask_c_comments_and_strings(src_text)
    hits = []
    for call in re.finditer(r"\bmemcmp\s*\(", masked):
        if re.compile(r'\s*\w+\s*,\s*"(?:[^"\\\n]|\\.)*"\s*,\s*\d+[uUlL]*\s*\)\s*==\s*0\b').match(src_text, call.end()):
            hits.append((call.start(), "memcmp_literal", "experimental partial-eval"))
    byte_ptr = r"\bconst\s+uint8_t\s*\*\s*\w+"
    for fn in re.finditer(r"\b(\w+)\s*\(([^(){};]*)\)\s*\{", masked):
        params = fn[2]
        if len(re.findall(byte_ptr, params)) >= 2:
            hits.append((fn.start(), "two_buf_eq", "experimental two-buf"))
        elif re.search(byte_ptr, params) and re.search(r"\b(?:size_t|unsigned|int|uint\d+_t)\s+\w+", params):
            depth = 1
            for tok in re.compile(r"[{}]|\b(?:for|while)\s*\(").finditer(masked, fn.end()):
                if tok[0] == "{":
                    depth += 1
                elif tok[0] == "}":
                    depth -= 1
                    if not depth:
                        break
                else:
                    hits.append((fn.start(), "span_scan", "suggest-span"))
                    break
    return [{"offset": pos, "kind": kind, "command": cmd} for pos, kind, cmd in sorted(hits)]


def discover_ptr16_functions(src_text: str) -> list[str]:
    """Discover 32-bit/bool C functions taking `(const uint8_t *...)` (ignoring comments/strings and 64-bit `size_t`)."""
    masked = _mask_c_comments_and_strings(src_text)
    pattern = re.compile(
        r"(?:static\s+inline|static|extern)?\s*(?:int|uint32_t|bool)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*const\s+uint8_t\s*\*\s*[A-Za-z_][A-Za-z0-9_]*\s*\)\s*\{"
    )
    found: list[str] = []
    for m in pattern.finditer(masked):
        fn = m.group(1)
        if fn not in found:
            found.append(fn)
    return found


_ALLOWED_CACHE_INCLUDES = frozenset({
    "<arm_neon.h>",
    "<emmintrin.h>",
    "<immintrin.h>",
    "<stdint.h>",
    "<stddef.h>",
    "<string.h>",
})
_FORBIDDEN_CACHE_MACROS_RE = re.compile(
    r"\b(?:__INCLUDE_LEVEL__|__FILE__|__LINE__|__COUNTER__|__BASE_FILE__|__DATE__|__TIME__|__TIMESTAMP__|"
    r"__func__|__FUNCTION__|__PRETTY_FUNCTION__|__builtin_(?:LINE|FILE|FILE_NAME|FUNCTION|COLUMN|SOURCE_LOCATION)|"
    r"__STDC_VERSION__|__CHAR_UNSIGNED__)\b"
)


def _validate_cached_c_code(c_code: str) -> bool:
    """Reject cached candidate C code containing conditional/context-sensitive preprocessor directives or macros.

    Prevents attacks where `c_code` behaves differently when `#include`d during proof replay
    vs. spliced directly into a TU (e.g. `#if __INCLUDE_LEVEL__ > 0`, digraphs `%:`, trigraphs `??=`,
    or leading `enum`/helper declarations outside `pulse_opt_cand`).
    """
    if not c_code or not c_code.strip():
        return False
    # Reject line-splicing backslashes, C digraphs (`%:`), and trigraphs (`??`)
    if "\\\n" in c_code or "\\\r\n" in c_code or "%:" in c_code or "??" in c_code:
        return False
    masked = _mask_c_comments_and_strings(c_code)
    if _FORBIDDEN_CACHE_MACROS_RE.search(masked):
        return False
    for raw_ln in masked.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.fullmatch(r"#\s*include\s+(<[A-Za-z0-9_./-]+>)", s)
            if not m or m.group(1) not in _ALLOWED_CACHE_INCLUDES:
                return False
    # Verify exactly one `pulse_opt_cand` function definition with ONLY allowed `#include`s before it
    try:
        _extract_cand_function_body(c_code, strict_leading=True)
    except ValueError:
        return False
    return True


def _literal_candidate_code(pattern: bytes, tc: Toolchain) -> str:
    from .partial_eval import _HEADER, synthesize_const_memcmp_c

    # Both supported target triples are little-endian. Keep only cache-safe includes.
    if tc.arch not in ("aarch64", "x86_64"):
        raise ValueError("unsupported literal target")
    code = synthesize_const_memcmp_c(pattern, "pulse_opt_cand", cpu=tc.cpu)
    return "#include <stdint.h>\n" + code.removeprefix(_HEADER)


def _matches_generated_candidate(entry: dict, fn: str, use_site: str, width: int, tc: Toolchain,
                                 src_text: str = "") -> bool:
    hits = entry.get("hit_set")
    kind = entry.get("kind")
    if (not isinstance(kind, str) or entry.get("fn_name") != fn or entry.get("use_site") != use_site
            or entry.get("cpu") != tc.cpu or entry.get("width_bytes") != width
            or not isinstance(hits, list) or len(hits) > 256
            or any(type(b) is not int or not 0 <= b <= 255 for b in hits)
            or hits != sorted(set(hits))
            or not isinstance(entry.get("c_code"), str)
            or not all(type(entry.get(k)) is int for k in ("insn_delta", "bytes_delta"))):
        return False
    try:
        if kind == "memcmp_literal":
            definition = _literal_definition(src_text, fn)
            return (definition is not None and len(definition[0]) <= width and not hits
                    and use_site == "none" and entry.get("candidate") == "const_memcmp"
                    and entry["c_code"] == _literal_candidate_code(definition[0], tc))
        candidates = synthesize_candidates(kind, set(hits), fn_name="pulse_opt_cand",
                                           arch=tc.arch, cpu=tc.cpu, width_bytes=width)
        for cand in candidates:
            if cand.name == entry.get("candidate") and cand.c_code == entry["c_code"]:
                return True
            if any(entry.get("candidate") == f"{cand.name}_{tag}" and code == entry["c_code"]
                   for tag, code in repair_backend_undo_c(cand.c_code)):
                return True
        return False
    except (ValueError, TypeError, RuntimeError):
        return False


def _extract_cand_function_body(c_code: str, *, strict_leading: bool = False) -> str:
    """Extract the inner body of the unique `pulse_opt_cand` definition using comment/string-masked brace matching."""
    masked = _mask_c_comments_and_strings(c_code)
    sig_re = re.compile(
        r"(?:static\s+inline|static|inline|extern)?\s*(?:uint32_t|int|bool)\s+pulse_opt_cand\s*\([^)]*\)\s*\{"
    )
    matches = list(sig_re.finditer(masked))
    if len(matches) != 1:
        raise ValueError(f"expected unique pulse_opt_cand definition in candidate C, found {len(matches)}")
    if strict_leading:
        for raw_ln in masked[: matches[0].start()].splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            m = re.fullmatch(r"#\s*include\s+(<[A-Za-z0-9_./-]+>)", s)
            if not m or m.group(1) not in _ALLOWED_CACHE_INCLUDES:
                raise ValueError(f"unexpected leading declaration before pulse_opt_cand: {s!r}")
    open_brace = matches[0].end() - 1
    depth = 0
    end_idx = -1
    for i in range(open_brace, len(masked)):
        ch = masked[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break
    if end_idx <= open_brace:
        raise ValueError("unbalanced braces in candidate C function body")
    trailing = masked[end_idx + 1 :].strip()
    if trailing:
        raise ValueError("unexpected trailing declarations/code after pulse_opt_cand definition")
    return c_code[open_brace + 1 : end_idx]


def _find_safe_include_insert_offset(src_text: str) -> int:
    """Return char offset after leading comments, `#pragma once`, include guards, and feature-test `#define`s.

    Handles line continuations (`\\`) and guarded feature-test macros such as:
        #ifndef _GNU_SOURCE
        #define _GNU_SOURCE
        #endif
    Only inserts inside an outer conditional when it is a header include guard (`#ifndef X` + `#define X`),
    never inside platform conditionals like `#if defined(_WIN32)`.
    """
    masked = _mask_c_comments_and_strings(src_text)
    pos = 0
    insert_at = 0
    cond_depth = 0
    in_continuation = False
    guard_macro: str | None = None
    guard_defined = False
    lines = src_text.splitlines(keepends=True)
    masked_lines = masked.splitlines(keepends=True)
    for raw_ln, m_ln in zip(lines, masked_lines):
        s = m_ln.strip()
        line_end = pos + len(raw_ln)
        if in_continuation:
            in_continuation = raw_ln.rstrip("\r\n").endswith("\\")
            if cond_depth == 0 and not in_continuation:
                insert_at = line_end
            pos = line_end
            continue
        if not s:
            pos = line_end
            continue
        if re.match(r"^#\s*pragma\s+once\b", s):
            if cond_depth == 0:
                insert_at = line_end
            pos = line_end
            continue
        m_ifndef = re.match(r"^#\s*ifndef\s+([A-Za-z_][A-Za-z0-9_]*)\b", s)
        if m_ifndef:
            if cond_depth == 0:
                guard_macro = m_ifndef.group(1)
                guard_defined = False
            cond_depth += 1
            in_continuation = raw_ln.rstrip("\r\n").endswith("\\")
            pos = line_end
            continue
        if re.match(r"^#\s*(?:ifdef|if)\b", s):
            if cond_depth == 0:
                guard_macro = None
                guard_defined = False
            cond_depth += 1
            in_continuation = raw_ln.rstrip("\r\n").endswith("\\")
            pos = line_end
            continue
        m_def = re.match(r"^#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b", s)
        if m_def or re.match(r"^#\s*undef\b", s):
            in_continuation = raw_ln.rstrip("\r\n").endswith("\\")
            if cond_depth == 1 and guard_macro and m_def and m_def.group(1) == guard_macro:
                guard_defined = True
            if cond_depth == 0 and not in_continuation:
                insert_at = line_end
            pos = line_end
            continue
        if re.match(r"^#\s*endif\b", s) and cond_depth > 0:
            cond_depth -= 1
            if cond_depth == 0:
                guard_macro = None
                guard_defined = False
                insert_at = line_end
            pos = line_end
            continue
        # Only insert inside `cond_depth == 1` when it is an established header include guard
        if cond_depth == 1 and guard_defined and re.match(r"^#\s*include\b", s):
            return pos
        break
    return insert_at


def _rename_c_identifier_in_body(body: str, old_ident: str, new_ident: str) -> str:
    """Replace standalone identifier `old_ident` with `new_ident` outside C comments/strings and member accesses."""
    if old_ident == new_ident:
        return body
    masked = _mask_c_comments_and_strings(body)
    pat = re.compile(rf"(?<!\.)(?<!->)\b{re.escape(old_ident)}\b(?!\s*\()")
    spans = [(m.start(), m.end()) for m in pat.finditer(masked)]
    if not spans:
        return body
    parts: list[str] = []
    cur = 0
    for s, e in spans:
        parts.append(body[cur:s])
        parts.append(new_ident)
        cur = e
    parts.append(body[cur:])
    return "".join(parts)


def _precompile_check_tu(
    patched_src: Path,
    src_path: Path,
    compiler_cmd: list[str],
    source_name: str,
    probe_obj: Path,
) -> tuple[bool, str]:
    """Compile `patched_src` with the user's normalized single-C compilation flags to ensure patching never breaks a valid build."""
    norm_cmd = normalize_single_c_compiler_cmd(compiler_cmd, {src_path.resolve(), patched_src.resolve()})
    driver_idx = _compiler_driver_index(norm_cmd)
    check_cmd: list[str] = list(norm_cmd[: driver_idx + 1]) + _source_overlay(probe_obj.with_suffix(".yaml"), source_name, patched_src)
    i = driver_idx + 1
    skip_next = False
    while i < len(norm_cmd):
        tok = norm_cmd[i]
        if skip_next:
            skip_next = False
            i += 1
            continue
        if tok == "-o":
            skip_next = True
            i += 1
            continue
        if tok.startswith("-o") and len(tok) > 2:
            i += 1
            continue
        if tok in ("-c", "-shared", "-pie", "-rdynamic", "-M", "-MM", "-MD", "-MMD", "-MP", "-MG", "-MV"):
            i += 1
            continue
        if tok in ("-l", "-L", "-rpath", "-framework", "-MF", "-MT", "-MQ", "-MJ", "--serialize-diagnostics"):
            skip_next = True
            i += 1
            continue
        if tok.startswith(("-l", "-L", "-Wl,", "-MF", "-MT", "-MQ", "-MJ")):
            i += 1
            continue
        if tok in _FLAGS_WITH_ARG:
            check_cmd.append(tok)
            if i + 1 < len(norm_cmd):
                check_cmd.append(norm_cmd[i + 1])
                i += 2
                continue
        if not tok.startswith("-") and Path(tok).suffix.lower() in _OBJECT_OR_LIB_EXTENSIONS:
            i += 1
            continue
        check_cmd.append(tok)
        i += 1
    check_cmd.extend(["-Wno-unused-command-line-argument", "-c", source_name, "-o", str(probe_obj)])
    proc = subprocess.run(check_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[:400]
    return True, ""


def _replace_c_function_body(src_text: str, fn_name: str, new_body_fn_c: str) -> str:
    """Replace the unique definition of `fn_name` using comment/string-masked C lexing.

    Refuses to patch (raises ValueError) if 0 or >1 definitions exist (e.g. `#ifdef` duplicates).
    """
    masked = _mask_c_comments_and_strings(src_text)
    sig_re = re.compile(
        rf"((?:static\s+inline|static|extern)?\s*(?:int|uint32_t|bool)\s+{re.escape(fn_name)}\s*\([^)]*\)\s*)\{{"
    )
    matches = list(sig_re.finditer(masked))
    if len(matches) != 1:
        raise ValueError(f"expected unique definition of {fn_name!r}, found {len(matches)}")
    m = matches[0]
    open_brace = m.end() - 1
    depth = 0
    end_idx = -1
    for i in range(open_brace, len(masked)):
        ch = masked[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i + 1
                break
    if end_idx < 0:
        raise ValueError(f"unbalanced braces in definition of {fn_name!r}")

    if re.search(r"^\s*#|%:|\?\?=", masked[open_brace:end_idx], re.M):
        raise ValueError("function body contains preprocessor directives")
    cand_inner = _extract_cand_function_body(new_body_fn_c)
    if re.search(r"^\s*#|%:|\?\?=", _mask_c_comments_and_strings(cand_inner), re.M):
        raise ValueError("function body contains preprocessor directives")

    prefix = ""
    for hdr in ("<arm_neon.h>", "<emmintrin.h>", "<immintrin.h>", "<string.h>"):
        inc = f"#include {hdr}"
        if inc in new_body_fn_c and inc not in masked:
            prefix += inc + "\n"

    sig_head = src_text[m.start(1) : m.end(1)]
    pm = re.search(
        r"const\s+uint8_t\s*\*(?:\s*(?:restrict|__restrict|__restrict__|const)\b)*\s*([A-Za-z_][A-Za-z0-9_]*)",
        sig_head,
    )
    if not pm:
        raise ValueError(f"cannot determine pointer parameter name for {fn_name}")
    orig_param = pm.group(1)
    alias = "_popt_p" if orig_param != "_popt_p" else "_popt_p_arg"
    # Rename any local variable in the candidate body that would collide with `orig_param`
    if orig_param != "p":
        local_safe = f"_popt_l_{orig_param}"
        cand_inner = _rename_c_identifier_in_body(cand_inner, orig_param, local_safe)
    cand_inner = _rename_c_identifier_in_body(cand_inner, "p", alias)
    cand_body = "{\n  const uint8_t * const " + alias + " = " + orig_param + ";\n" + cand_inner + "\n}"

    # Preserve exact `__LINE__` numbering for all subsequent code in the TU
    orig_line_after_fn = src_text[:end_idx].count("\n") + 1
    suffix = src_text[end_idx:]
    if suffix.startswith("\n"):
        line_restore = f"\n#line {orig_line_after_fn + 1}"
    else:
        line_restore = f"\n#line {orig_line_after_fn}\n"
    replaced = src_text[:open_brace] + cand_body + line_restore + suffix
    if prefix:
        ins_off = _find_safe_include_insert_offset(replaced)
        orig_line_at_ins = src_text[:ins_off].count("\n") + 1
        replaced = replaced[:ins_off] + prefix + f"#line {orig_line_at_ins}\n" + replaced[ins_off:]
    return replaced


_USE_SITE_CALL_OPS: dict[str, tuple[str, str]] = {
    "ne16": (r"!=", r"16(?:[uUlL]{0,3})?"),
    "eq16": (r"==", r"16(?:[uUlL]{0,3})?"),
    "lt16": (r"<", r"16[uU](?:[lL]{0,2})?"),
    "ne0": (r"!=", r"0(?:[uUlL]{0,3})?"),
    "eq0": (r"==", r"0(?:[uUlL]{0,3})?"),
}


def _patch_use_site_calls(src_text: str, fn_name: str, use_site: str, cand_c_code: str) -> str:
    """Inject a verified fused helper `_popt_fused_<fn>_<use_site>` and rewrite standalone call-site comparisons.

    Enforces operator-precedence boundaries on both sides of the comparison so expressions such as
    `fn(p) != 16 + x` or `obj.fn(p) != 16` are never mis-rewritten.
    """
    if use_site not in _USE_SITE_CALL_OPS:
        raise ValueError(f"unsupported use_site for call-site patching: {use_site!r}")
    op_re, rhs_re = _USE_SITE_CALL_OPS[use_site]
    fused_name = f"_popt_fused_{fn_name}_{use_site}"
    masked = _mask_c_comments_and_strings(src_text)

    call_pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    cmp_pat = re.compile(rf"\s*{op_re}\s*{rhs_re}(?=\s*(?:[),;?:]|&&|\|\||$))")
    spans: list[tuple[int, int, str]] = []
    pos = 0
    while True:
        m = call_pat.search(masked, pos)
        if not m:
            break
        # Strict left-boundary allowlist so higher-precedence or chained expressions
        # (e.g. `x < fn(p) != 16`, `x == fn(p) != 16`, `obj.fn(p) != 16`, `!fn(p) != 16`)
        # are never mis-rewritten.
        prev_idx = m.start() - 1
        while prev_idx >= 0 and masked[prev_idx].isspace():
            prev_idx -= 1
        if prev_idx >= 0:
            prev_ch = masked[prev_idx]
            two_prev = masked[max(0, prev_idx - 1) : prev_idx + 1]
            left_ok = (
                prev_ch in ("(", "{", ";", ",", "?", ":")
                or two_prev in ("&&", "||")
                or (prev_ch == "=" and two_prev not in ("==", "!=", "<=", ">="))
                or bool(re.search(r"\breturn\s*$", masked[: m.start()]))
            )
            if not left_ok:
                pos = m.end()
                continue
        open_p = m.end() - 1
        depth = 0
        end_p = -1
        for i in range(open_p, len(masked)):
            ch = masked[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_p = i
                    break
        if end_p < 0:
            break
        cm = cmp_pat.match(masked, end_p + 1)
        if cm:
            arg_text = src_text[open_p + 1 : end_p].strip()
            spans.append((m.start(), cm.end(), arg_text))
            pos = cm.end()
        else:
            pos = end_p + 1

    if not spans:
        raise ValueError(f"no standalone call-site pattern `{fn_name}(...)` matching {use_site} found")

    out = src_text
    for s_start, s_end, arg_text in reversed(spans):
        out = out[:s_start] + f"({fused_name}({arg_text}) != 0U)" + out[s_end:]

    helper = re.sub(r"\bpulse_opt_cand\b", fused_name, cand_c_code)
    if fused_name not in src_text:
        ins_off = _find_safe_include_insert_offset(out)
        out = out[:ins_off] + helper + "\n" + out[ins_off:]
    return out


def _quick_perf_gate(
    src_shadow: Path,
    fn_name: str,
    use_site: str,
    cand_c_code: str,
    hit_set: set[int],
    width_bytes: int,
    eff_includes: list[Path],
    tc: Toolchain,
    work_dir: Path,
    extra_flags: list[str] | None = None,
    perf_policy: str = "reject-regression",
    *,
    kind: str,
    lengths: tuple[int, ...] = (2048,),
    measurements: list[dict] | None = None,
    deadline: float | None = None,
) -> tuple[bool, str]:
    """Run an ABBA/BAAB hardware confirmation gate; fail closed on cross-arch, regression, or INCONCLUSIVE."""
    host_arch = "x86_64" if os.uname().machine.lower() in ("x86_64", "amd64") else "aarch64"
    if tc.arch != host_arch:
        return False, "perf_cross_arch_unavailable"
    safe_byte = next((b for b in range(0x41, 0x7F) if b not in hit_set), None)
    if safe_byte is None:
        safe_byte = next((b for b in range(256) if b not in hit_set), None)
    if safe_byte is None or not hit_set:
        return False, "perf_constant_predicate"
    hit_byte = next(iter(sorted(hit_set)), 0x80)
    if kind == "all_false" or use_site in ("eq16", "eq0"):
        # For negated predicates (`== 16` / `== 0`), non-hit bytes return truthy and hit bytes return 0;
        # swap so the scan loop exercises full-buffer traversal instead of exiting on block 0.
        safe_byte, hit_byte = hit_byte, safe_byte
    lhs_expr = USE_SITE_EXPRESSIONS[use_site].format(fn=fn_name)
    cand_h = work_dir / "perf_cand.h"
    cand_h.write_text(cand_c_code, encoding="utf-8")
    drv_c = work_dir / "perf_drv.c"
    drv_c.write_text(
        render_driver_c(
            lhs_expr=lhs_expr,
            safe_byte=safe_byte,
            hit_byte=hit_byte,
            step_bytes=width_bytes,
            kind=kind,
            fill_hit_block=int(kind == "all_false"),
        ),
        encoding="utf-8",
    )
    drv_bin = work_dir / "perf_drv"
    perf_inc = tc.repo_root / "benchmarks"
    if not (perf_inc / "perf_linux.h").is_file():
        perf_inc = Path(__file__).resolve().parent / "data"
    inc_flags = [f"-I{d}" for d in eff_includes] + [f"-I{perf_inc}"]
    cmd = (
        tc.clang_base_flags()
        + list(_internal_flags(extra_flags or []))
        + _probe_gc_flags()
        + ["-D_GNU_SOURCE", *inc_flags, "-include", str(src_shadow), "-include", str(cand_h), str(drv_c), "-o", str(drv_bin)]
    )

    def remaining_timeout() -> int:
        remaining = 20.0 if deadline is None else deadline - time.monotonic()
        return 0 if remaining <= 0.5 else max(1, int(min(20.0, remaining)))

    timeout = remaining_timeout()
    if not timeout:
        return False, "perf_budget_exhausted"
    c_res = _run_bounded(cmd, timeout=timeout)
    if c_res.timed_out or c_res.returncode != 0:
        return False, "perf_compile_failed"
    if not lengths or any(type(n) is not int or n < width_bytes for n in lengths):
        raise ValueError("invalid benchmark lengths")
    notes = []
    for n in lengths:
        timeout = remaining_timeout()
        if not timeout:
            return False, "perf_budget_exhausted"
        r_res = _run_bounded([str(drv_bin), "--len", str(n), "--blocks", "21" if len(lengths) > 1 else "15",
                              "--seed", "1337"], timeout=timeout, env=_profile_env(work_dir))
        if r_res.timed_out or r_res.returncode != 0:
            return False, f"perf_run_failed(rc={r_res.returncode})"
        stats = _analyze_tsv(r_res.stdout, seed=1337)
        if measurements is not None:
            measurements.append(dict(stats, length=n))
        if not _perf_accepted(stats, perf_policy, len(lengths) > 1):
            return False, f"perf_rejected({n}B, {stats})"
        notes.append(f"{stats['status']}({stats['speedup_pct']:+.2f}%)")
    return True, ", ".join(notes)


def _perf_accepted(stats: dict, policy: str, multi: bool) -> bool:
    if stats.get("status") not in ("WIN", "NO_WIN"):
        return False
    lo, hi, sp = (stats.get(k) for k in ("ci95_lo_pct", "ci95_hi_pct", "speedup_pct"))
    if type(lo) is not int and type(lo) is not float:
        return False
    if type(hi) is not int and type(hi) is not float:
        return False
    if type(sp) is not int and type(sp) is not float:
        return False
    if not all(math.isfinite(x) for x in (lo, hi, sp)) or lo > hi or sp <= -100:
        return False
    if policy == "win":
        return stats["status"] == "WIN" and lo > 0
    if policy == "non-inferior":
        return lo >= -1
    return policy == "reject-regression" and hi >= (-2 if multi else 0)


def _select_best_by_perf(verified_rows, *, width_bytes, perf_policy="reject-regression",
                         deadline: float | None = None, **gate_args):
    """Rank up to three proven candidates. Stable ties preserve static order."""
    lengths = (max(width_bytes, 64), 256, 2048)
    best, best_score = None, 0.0
    evaluated = 0
    for row in verified_rows[:3]:
        if deadline is not None and deadline - time.monotonic() <= 0.5:
            row["perf_note"] = "perf_budget_exhausted"
            continue
        evaluated += 1
        samples = []
        ok, note = _quick_perf_gate(cand_c_code=row["cand"].c_code, width_bytes=width_bytes,
                                    lengths=lengths, measurements=samples, perf_policy=perf_policy,
                                    deadline=deadline, **gate_args)
        row["perf_note"] = note
        if not ok or len(samples) != len(lengths) or not all(_perf_accepted(s, perf_policy, True) for s in samples):
            continue
        score = math.expm1(sum(math.log1p(s["speedup_pct"] / 100) for s in samples) / len(samples))
        row["perf_speedup_pct"] = score * 100
        if score <= 0:
            row["perf_note"] = f"nonpositive_geomean({score * 100:+.2f}%)"
        elif score > best_score:
            best, best_score = row, score
    if best is not None:
        best["perf_summary"] = {
            "selection_mode": "perf_multi_len",
            "measured_lengths": list(lengths),
            "geomean_speedup_pct": best["perf_speedup_pct"],
            "candidates_evaluated": evaluated,
        }
    return best


_CLANG_VERSION_CACHE: dict[tuple[str, int, int], bytes] = {}


def _clang_fingerprint_bytes(clang_path: Path) -> bytes:
    """Return `clang --version` bytes combined with binary SHA-256 digest (memoized by path/mtime/size)."""
    clang_path = clang_path.resolve()
    cache_key: tuple[str, int, int] | None = None
    try:
        st = clang_path.stat()
        cache_key = (str(clang_path), st.st_mtime_ns, st.st_size)
        cached = _CLANG_VERSION_CACHE.get(cache_key)
        if cached is not None:
            return cached
    except OSError:
        cache_key = None
    res = _run_bounded([str(clang_path), "--version"], timeout=5)
    ver_bytes = (
        res.stdout.encode("utf-8")
        if (res.returncode == 0 and not res.timed_out and res.stdout.strip())
        else b""
    )
    bin_sha256_bytes = b""
    if clang_path.is_file():
        try:
            bh = hashlib.sha256()
            with clang_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    bh.update(chunk)
            bin_sha256_bytes = bh.digest()
        except OSError:
            bin_sha256_bytes = b""
    if ver_bytes or bin_sha256_bytes:
        data = ver_bytes + b"\0" + bin_sha256_bytes
    else:
        data = b""
    if cache_key is not None and data:
        _CLANG_VERSION_CACHE[cache_key] = data
    return data


def _toolchain_fingerprint(tc: Toolchain) -> str:
    h = hashlib.sha256()
    h.update(f"{tc.cpu}:{tc.arch}:{tc.clang}\0".encode("utf-8"))
    h.update(_clang_fingerprint_bytes(tc.clang))
    from . import __version__, tv_validate

    h.update(__version__.encode())
    root = tc.pulse_equiv_root
    for p in (Path(tv_validate.__file__), root / "tools" / "pequiv-bundle.py"):
        h.update(hashlib.sha256(p.read_bytes()).digest())
    for name in ("pequiv", "pair-checker"):
        for subdir in ("build", "bin"):
            p = root / subdir / name
            if p.is_file() and os.access(p, os.X_OK):
                h.update(hashlib.sha256(p.read_bytes()).digest())
                break
        else:
            raise FileNotFoundError(f"missing executable {name} in {root}/build or {root}/bin")
    return h.hexdigest()[:16]


def _open_nofollow(path: Path, flags: int, mode: int = 0o600) -> int:
    return os.open(str(path), flags | os.O_NOFOLLOW | os.O_CLOEXEC, mode)


class ProofCache:
    """Persistent, flock-protected, symlink-safe proof cache storing verified candidate C + pequiv bundles."""

    def __init__(self, cache_dir: Path) -> None:
        _check_no_symlinks_in_path(cache_dir)
        self.root = cache_dir.resolve()
        self.index_path = self.root / "index.json"
        self.lock_path = self.root / ".lock"
        self.bundles_dir = self.root / "bundles"
        if self.bundles_dir.is_symlink():
            raise ValueError(f"refusing symlink bundles dir: {self.bundles_dir}")
        if self.lock_path.is_symlink():
            raise ValueError(f"refusing symlink lock file: {self.lock_path}")

    def _ensure_dirs(self) -> None:
        _check_no_symlinks_in_path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        if self.bundles_dir.is_symlink():
            raise ValueError(f"refusing symlink bundles dir: {self.bundles_dir}")
        self.bundles_dir.mkdir(exist_ok=True)
        if self.lock_path.is_symlink():
            raise ValueError(f"refusing symlink lock file: {self.lock_path}")

    @staticmethod
    def make_key(
        pp_sha256: str,
        fn_name: str,
        use_site: str,
        cpu: str,
        objective: str,
        evidence: str,
        tc_fp: str,
        width_bytes: int = 16,
        lang: str = "c",
    ) -> str:
        raw = f"{lang}|{pp_sha256}|{fn_name}|{use_site}|{cpu}|{objective}|{evidence}|{tc_fp}|{width_bytes}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def make_tv_key(
        orig_tu_sha256: str,
        orig_pp_sha256: str,
        patched_tu_sha256: str,
        patched_pp_sha256: str,
        compiler_flags_hash: str,
        checker_digest: str,
        fp_mode: str,
        evidence: str,
        width_bytes: int,
        tv_targets: list[str] | tuple[str, ...],
    ) -> str:
        targets_norm = ",".join(sorted(set(tv_targets)))
        raw = (
            f"{orig_tu_sha256}|{orig_pp_sha256}|{patched_tu_sha256}|{patched_pp_sha256}|"
            f"{compiler_flags_hash}|{checker_digest}|{fp_mode}|{evidence}|"
            f"{width_bytes}|{targets_norm}|target-abi-v1"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def bundle_path_for_key(self, key: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{24}", key):
            raise ValueError(f"invalid cache key: {key!r}")
        return self.bundles_dir / key

    def bundle_for_entry(self, key: str, entry: dict) -> Path:
        legacy = self.bundle_path_for_key(key)
        if "bundle_dir" not in entry:
            return legacy
        value = entry["bundle_dir"]
        if not isinstance(value, str) or not re.fullmatch(rf"bundles/{key}\.gen-[0-9a-f]{{32}}", value):
            raise ValueError("invalid bundle generation")
        return self.root / value

    def tv_generation(self, key: str, relative: object) -> Path | None:
        if isinstance(relative, str) and re.fullmatch(rf"tv_bundles/{key}\.gen-[0-9a-f]{{32}}", relative):
            directory = self.root / relative
            _check_no_symlinks_in_path(directory)
            return directory
        return None

    def _publish_index_unlocked(self, idx: dict, replacements: list[tuple[str, dict, Path]]) -> list[Path]:
        """Switch all staged generations with one index replacement under LOCK_EX."""
        fresh, obsolete = [], []
        try:
            for key, entry, staged in replacements:
                previous = idx["entries"].get(key)
                if previous is not None:
                    obsolete.append(self.bundle_for_entry(key, previous))
                relative = f"bundles/{key}.gen-{uuid.uuid4().hex}"
                stored = dict(entry, cache_key=key, bundle_dir=relative)
                target = self.bundle_for_entry(key, stored)
                fresh.append(publish_bundle_dir(staged, target, force=False))
                idx["entries"][key] = stored
            self._write_index_unlocked(idx)
        except Exception:
            # A write may fail after the atomic index replacement.
            try:
                current = self._read_index_unlocked()["entries"]
                live = {self.bundle_for_entry(key, entry).resolve() for key, entry in current.items()}
            except Exception:
                live = set(fresh)
            for path in fresh:
                if path.resolve() not in live:
                    shutil.rmtree(path, ignore_errors=True)
            raise
        for path in obsolete:
            shutil.rmtree(path, ignore_errors=True)
        return fresh

    def _read_index_unlocked(self) -> dict:
        if not self.index_path.exists():
            return {"schema": CACHE_SCHEMA, "entries": {}, "tv_records": {}}
        fd = _open_nofollow(self.index_path, os.O_RDONLY)
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or data.get("schema") != CACHE_SCHEMA or not isinstance(data.get("entries"), dict):
            raise ValueError("corrupted proof cache index")
        for records in (data["entries"], data.setdefault("tv_records", {})):
            if not isinstance(records, dict) or any(not isinstance(v, dict) for v in records.values()):
                raise ValueError("corrupted proof cache entry")
        return data

    def _write_index_unlocked(self, data: dict) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=".index.", suffix=".tmp", dir=str(self.root))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, sort_keys=True)
            os.replace(tmp_name, self.index_path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def lookup(self, key: str) -> dict | None:
        if not self.index_path.exists():
            return None
        fd = _open_nofollow(self.lock_path, os.O_CREAT | os.O_RDWR)
        with os.fdopen(fd, "r+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            try:
                idx = self._read_index_unlocked()
                entry = idx["entries"].get(key)
                return dict(entry) if isinstance(entry, dict) else None
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def lookup_tv_record(self, tv_key: str) -> dict | None:
        if not self.index_path.exists():
            return None
        fd = _open_nofollow(self.lock_path, os.O_CREAT | os.O_RDWR)
        with os.fdopen(fd, "r+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            try:
                idx = self._read_index_unlocked()
                rec = idx.get("tv_records", {}).get(tv_key)
                return dict(rec) if isinstance(rec, dict) else None
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _validate_tv_generation(self, tv_key: str, tv_bundle_dir: str, tv_kinds: dict[str, str] | None) -> None:
        """Check publication completeness after TV verification, under the index lock."""
        live = self.tv_generation(tv_key, tv_bundle_dir)
        if live is None or not live.is_dir() or not tv_kinds:
            raise ValueError("missing verified TV generation")
        for name, kind in tv_kinds.items():
            if kind == "identical_ir":
                continue
            if kind != "bundle" or "/" in name:
                raise ValueError("invalid TV bundle metadata")
            bundle = live / f"tv_bundle_{name}"
            _check_no_symlinks_in_path(bundle)
            for leaf in ("manifest.json", "a.ll", "b.ll"):
                path = bundle / leaf
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"missing TV file: {path}")
            manifest = json.loads((bundle / "manifest.json").read_bytes())
            if not isinstance(manifest, dict):
                raise ValueError("invalid TV manifest")
            proof = bundle / "proof.lrat"
            if manifest.get("trivial_empty_clause") is not True and (proof.is_symlink() or not proof.is_file()):
                raise ValueError("missing TV proof")

    def record_tv_result(
        self,
        *,
        orig_tu_sha256: str,
        orig_pp_sha256: str,
        patched_tu_sha256: str,
        patched_pp_sha256: str,
        compiler_flags_hash: str,
        checker_digest: str,
        fp_mode: str,
        evidence: str,
        width_bytes: int,
        tv_targets: list[str] | tuple[str, ...],
        tv_verified: bool,
        reason: str = "",
        cache_keys: dict[str, str] | None = None,
        tv_bundle_dir: str | None = None,
        tv_kinds: dict[str, str] | None = None,
    ) -> str:
        """Persist TU Translation Validation pass/fail record bound to full preprocessed/patch/context digests."""
        if (
            not orig_pp_sha256
            or not patched_pp_sha256
            or orig_pp_sha256.startswith("raw_fallback:")
            or patched_pp_sha256.startswith("raw_fallback:")
        ):
            if tv_verified:
                raise ValueError("refusing to persist tv_verified=True without valid TV preprocessed hashes")
            return ""
        self._ensure_dirs()
        norm_targets = sorted(set(tv_targets))
        tv_key = self.make_tv_key(
            orig_tu_sha256,
            orig_pp_sha256,
            patched_tu_sha256,
            patched_pp_sha256,
            compiler_flags_hash,
            checker_digest,
            fp_mode,
            evidence,
            width_bytes,
            norm_targets,
        )
        fd = _open_nofollow(self.lock_path, os.O_CREAT | os.O_RDWR)
        with os.fdopen(fd, "r+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                idx = self._read_index_unlocked()
                previous = idx["tv_records"].get(tv_key)
                # A stale failure must never displace a successful verification.
                if not tv_verified and isinstance(previous, dict) and previous.get("tv_verified") is True:
                    return tv_key
                if tv_verified and tv_bundle_dir is not None:
                    self._validate_tv_generation(tv_key, tv_bundle_dir, tv_kinds)
                elif tv_verified and isinstance(previous, dict) and previous.get("tv_bundle_dir"):
                    raise ValueError("refusing to replace a TV generation without a bundle")
                idx["tv_records"][tv_key] = {
                    "orig_tu_sha256": orig_tu_sha256,
                    "orig_pp_sha256": orig_pp_sha256,
                    "patched_tu_sha256": patched_tu_sha256,
                    "patched_pp_sha256": patched_pp_sha256,
                    "compiler_flags_hash": compiler_flags_hash,
                    "checker_digest": checker_digest,
                    "fp_mode": fp_mode,
                    "evidence": evidence,
                    "width_bytes": int(width_bytes),
                    "tv_targets": norm_targets,
                    "tv_verified": bool(tv_verified),
                    "tv_bundle_dir": tv_bundle_dir,
                    "tv_kinds": tv_kinds,
                    "reason": str(reason)[:240],
                }
                # Legacy key-only callers cannot identify the verified generation.
                generations = cache_keys if isinstance(cache_keys, dict) else {}
                for ck, expected in generations.items():
                    ent = idx["entries"].get(ck)
                    if isinstance(ent, dict) and expected and ent.get("bundle_dir") == expected:
                        ent["tv_verified"] = bool(tv_verified)
                        ent["tv_reason"] = str(reason)[:240]
                self._write_index_unlocked(idx)
                if isinstance(previous, dict) and previous.get("tv_bundle_dir") != tv_bundle_dir:
                    try:
                        obsolete = self.tv_generation(tv_key, previous.get("tv_bundle_dir"))
                    except (OSError, ValueError):
                        obsolete = None
                    if obsolete:
                        shutil.rmtree(obsolete, ignore_errors=True)
                return tv_key
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def store(self, key: str, entry: dict, staged_bundle: Path, *, perf_summary: dict | None = None,
              opt_family: str = "g1_scan") -> Path:
        entry = dict(entry)
        entry.setdefault("opt_family", opt_family)
        if perf_summary is not None:
            entry["perf_summary"] = dict(perf_summary)
        self._ensure_dirs()
        fd = _open_nofollow(self.lock_path, os.O_CREAT | os.O_RDWR)
        with os.fdopen(fd, "r+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                idx = self._read_index_unlocked()
                return self._publish_index_unlocked(idx, [(key, entry, staged_bundle)])[0]
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _canonical_ir_sha256(ll_path: Path) -> str:
    """Hash LLVM IR ignoring only temp-path header lines (`; ModuleID =` and `source_filename =`)."""
    lines = [
        line
        for line in ll_path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("; ModuleID = ") and not line.startswith("source_filename = ")
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _check_proof_bundle(bundle: Path, a: Path, b: Path, fn_a: str, fn_b: str,
                        width: int | None, footprint: str | None, out_param=None, out_bytes=None, out_init=None) -> None:
    """Bind a newly replayed proof to both requested inputs and its exact contract."""
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    expected = dict(fn_a=fn_a, fn_b=fn_b, bytes=width, footprint=footprint,
                    out_param=out_param, out_bytes=out_bytes, out_init=out_init)
    if width is None:
        expected.update(schema="pequiv-span-bundle-v1", length_contract="len < 2^63 (initialized buffer)")
    else:
        expected.update(schema="pequiv-bundle-v1")
    for side, path in (("a", a), ("b", b)):
        ir = bundle / f"{side}.ll"
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if ir.is_symlink() or hashlib.sha256(ir.read_bytes()).hexdigest() != digest:
            raise ValueError(f"bundle {side}.ll mismatch")
        expected[f"{side}_ll_sha256"] = digest
    if not isinstance(manifest, dict) or any(type(manifest.get(k)) is not type(v) or manifest.get(k) != v
                                             for k, v in expected.items()):
        raise ValueError("bundle does not match requested proof")


def _replay_and_bind_bundle(
    bundle_dir: Path,
    lhs_ll_path: Path,
    rhs_ll_path: Path,
    expected_fp_mode: str,
    tc: Toolchain,
    *,
    width_bytes: int,
    fn_a: str = "pulse_opt_target",
    fn_b: str = "pulse_opt_target",
    timeout: int = 15,
) -> bool:
    """Bind and replay the same private copy even if the cache is replaced."""
    from .llvm_manifest import snapshot_pair

    try:
        with tempfile.TemporaryDirectory(prefix="popt-pair-") as td:
            snap = Path(td)
            snapshot_pair(bundle_dir, snap)
            return _replay_bound_snapshot(snap, lhs_ll_path, rhs_ll_path, expected_fp_mode, tc,
                                          width_bytes, fn_a, fn_b, timeout)
    except (OSError, ValueError):
        return False


def _replay_bound_snapshot(bundle_dir, lhs_ll_path, rhs_ll_path, expected_fp_mode, tc,
                           width_bytes, fn_a, fn_b, timeout) -> bool:
    manifest_p = bundle_dir / "manifest.json"
    a_ll_p = bundle_dir / "a.ll"
    b_ll_p = bundle_dir / "b.ll"
    if not (manifest_p.is_file() and a_ll_p.is_file() and b_ll_p.is_file()):
        return False
    if manifest_p.is_symlink() or a_ll_p.is_symlink() or b_ll_p.is_symlink():
        return False

    # 1. Verify current LHS IR and candidate RHS IR match bundle a.ll / b.ll (modulo temp-dir header lines)
    if _canonical_ir_sha256(lhs_ll_path) != _canonical_ir_sha256(a_ll_p):
        return False
    if _canonical_ir_sha256(rhs_ll_path) != _canonical_ir_sha256(b_ll_p):
        return False

    # 2. Verify manifest footprint mode matches requested evidence mode
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or manifest.get("schema") != "pequiv-bundle-v1"
                or manifest.get("fn_a") != fn_a or manifest.get("fn_b") != fn_b
                or type(manifest.get("bytes")) is not int or manifest["bytes"] != width_bytes
                or any(manifest.get(k) is not None for k in ("out_param", "out_bytes", "out_init"))
                or manifest.get("footprint") != expected_fp_mode):
            return False
    except Exception:
        return False

    # 3. Replay F* LRAT proof completely solver-free
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"
    res = _run_bounded(
        [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(bundle_dir)],
        timeout=timeout,
        env=env_nosolver,
    )
    return (not res.timed_out) and res.returncode == 0 and ("verdict: Equal (replayed)" in res.stdout)


@dataclass(frozen=True)
class BuildDecision:
    fn_name: str
    use_site: str
    status: str  # "cache_hit_applied", "synthesized_applied", "verified_not_patched", "cache_miss_skipped", "budget_exhausted", "no_winner", "tv_rejected", "skipped_cpp", "skipped_response_file", "skipped_wrapper_env", "skipped_non_clang_driver", "target_fn_not_found"
    candidate: str | None
    insn_delta: int
    bytes_delta: int
    bundle_dir: str | None
    source_path: str | None = None
    reason: str = ""
    perf_summary: dict | None = None


class _ProofInput(NamedTuple):
    ll_path: Path
    wrapper_symbol: str


def _prove_and_stage_candidate(
    lhs_art: KernelArtifact | _ProofInput,
    rhs_art: KernelArtifact | _ProofInput,
    fp_mode: str,
    tc: Toolchain,
    staged_bundle: Path,
    timeout: int = 20,
    width_bytes: int = 16,
) -> tuple[bool, str]:
    """Prove LHS vs candidate via F* Footprint + PulseEquiv LRAT and replay solver-free."""
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    p_res = _run_bounded(
        [
            sys.executable,
            str(bundle_tool),
            "--root",
            str(tc.pulse_equiv_root),
            "prove-pair",
            "--a",
            str(lhs_art.ll_path),
            lhs_art.wrapper_symbol,
            "--b",
            str(rhs_art.ll_path),
            rhs_art.wrapper_symbol,
            "--bytes",
            str(width_bytes),
            "--fuel",
            str(max(64, width_bytes * 4)),
            "--footprint",
            fp_mode,
            "--emit-bundle",
            str(staged_bundle),
        ],
        timeout=timeout,
    )
    if p_res.timed_out:
        return False, "proof timeout"
    out = (p_res.stdout + "\n" + p_res.stderr).strip()
    if p_res.returncode == 0 and "verdict: Equal (checked)" in out:
        if (
            lhs_art.ll_path is not None
            and rhs_art.ll_path is not None
            and _replay_and_bind_bundle(staged_bundle, Path(lhs_art.ll_path), Path(rhs_art.ll_path), fp_mode, tc,
                                        width_bytes=width_bytes, fn_a=lhs_art.wrapper_symbol, fn_b=rhs_art.wrapper_symbol)
        ):
            return True, "Equal (checked+replayed)"
        return False, "replay failed"
    return False, out.splitlines()[-1] if out else f"exit={p_res.returncode}"


@dataclass(frozen=True)
class ParsedCompilerArgv:
    c_indices: list[tuple[int, Path]]
    include_dirs: list[Path]
    pp_flags: list[str]
    passthrough_only: bool
    has_compile_only: bool
    has_output_flag: bool
    skipped_cpp_inputs: list[Path]
    is_cpp_driver: bool
    total_source_inputs: int = 0
    has_response_file: bool = False
    driver_idx: int = 0
    all_source_dirs: frozenset[Path] = frozenset()
    wrapper_skip_reason: str | None = None
    non_clang_driver_reason: str | None = None
    driver_path: Path | None = None


def _src_parent_dir(p: Path) -> Path:
    try:
        return p.resolve().parent
    except OSError:
        return p.parent.absolute()


def _parse_compiler_argv_ex(compiler_cmd: list[str]) -> ParsedCompilerArgv:
    """Parse compiler argv with language-mode, wrapper, response-file, and total source-input tracking."""
    c_indices: list[tuple[int, Path]] = []
    skipped_cpp_inputs: list[Path] = []
    all_source_dirs: set[Path] = set()
    include_dirs: list[Path] = []
    pp_flags: list[str] = []
    passthrough_only = False
    has_compile_only = False
    has_output_flag = False
    has_response_file = any(tok.startswith("@") and len(tok) > 1 for tok in compiler_cmd[1:])
    total_source_inputs = 0
    wrapper_skip_reason = _detect_unsafe_wrapper(compiler_cmd)
    driver_idx = _compiler_driver_index(compiler_cmd) if compiler_cmd else 0
    is_cpp_driver = _is_cpp_compiler_cmd(compiler_cmd)
    non_clang_driver_reason: str | None = None
    driver_path: Path | None = None
    reads_stdin = False
    current_lang: str | None = None

    i = driver_idx + 1
    while i < len(compiler_cmd):
        tok = compiler_cmd[i]
        if tok.startswith("@") and len(tok) > 1:
            has_response_file = True
            i += 1
            continue
        if tok == "-" or tok in _PASSTHROUGH_ONLY_FLAGS:
            reads_stdin |= tok == "-"
            passthrough_only = True
            i += 1
            continue
        if tok == "-c":
            has_compile_only = True
            i += 1
            continue
        if (tok in ("-MF-", "-MJ-", "-foptimization-record-file=-")
                or (tok in ("-MF", "-MJ") and compiler_cmd[i + 1:i + 2] == ["-"])):
            passthrough_only = True
        if tok == "-o":
            passthrough_only |= compiler_cmd[i + 1:i + 2] == ["-"]
            has_output_flag = True
            i += 2
            continue
        if tok.startswith("-o") and len(tok) > 2:
            passthrough_only |= tok == "-o-"
            has_output_flag = True
            i += 1
            continue
        if tok == "-x" and i + 1 < len(compiler_cmd):
            current_lang = compiler_cmd[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("-x") and len(tok) > 2:
            current_lang = tok[2:].strip().lower()
            i += 1
            continue
        if tok in ("-I", "-iquote", "-isystem") and i + 1 < len(compiler_cmd):
            val = compiler_cmd[i + 1]
            if tok == "-I":
                include_dirs.append(Path(val).resolve())
            else:
                pp_flags.extend([tok, val])
            i += 2
            continue
        if tok.startswith("-I") and len(tok) > 2:
            include_dirs.append(Path(tok[2:]).resolve())
            i += 1
            continue
        if tok in ("-D", "-U", "-include", "-imacros", "-idirafter", "-iprefix", "-iwithprefix",
                   "-iwithprefixbefore", "-isysroot", "--sysroot", "-arch", "-target", "--target", "-mllvm") and i + 1 < len(compiler_cmd):
            pp_flags.extend([tok, compiler_cmd[i + 1]])
            i += 2
            continue
        if tok.startswith(("-D", "-U", "-isysroot", "--sysroot=", "-include", "-imacros", "-iquote",
                           "-isystem", "-idirafter", "-iprefix", "-iwithprefix")) and len(tok) > 2:
            pp_flags.append(tok)
            i += 1
            continue
        if _auxiliary_flag(tok):
            i += 1
            continue
        if (tok.startswith(("-O", "-g", "-m", "-f", "--target=", "-target=", "-Wp,")) or tok in ("-pthread", "-undef")
                or (tok.startswith("-std=") and not _is_cpp_std_flag(tok))):
            pp_flags.append(tok)
            i += 1
            continue
        if (tok in _FLAGS_WITH_ARG or tok in ("-l", "-L")) and i + 1 < len(compiler_cmd):
            i += 2
            continue
        if not tok.startswith("-"):
            p = Path(tok)
            suffix_raw = p.suffix
            suffix_low = suffix_raw.lower()
            explicit_lang = current_lang not in (None, "none")
            is_cpp = (current_lang in _CPP_LANG_MODES if explicit_lang
                      else suffix_raw == ".C" or suffix_low in _CPP_EXTENSIONS)
            is_c = current_lang in _C_LANG_MODES if explicit_lang else suffix_raw == ".c"
            if explicit_lang or is_cpp or is_c or suffix_raw == ".S" or suffix_low in _OTHER_SOURCE_EXTENSIONS:
                total_source_inputs += 1
                all_source_dirs.add(_src_parent_dir(p))
                if is_cpp or (is_c and is_cpp_driver):
                    skipped_cpp_inputs.append(p.resolve() if p.is_file() else p)
                elif is_c and p.is_file():
                    c_indices.append((i, p.resolve()))
        i += 1

    if wrapper_skip_reason is None and not is_cpp_driver and compiler_cmd and not reads_stdin:
        is_clang_ok, non_clang_driver_reason, driver_path = _inspect_driver_clang(compiler_cmd, driver_idx)
        if is_clang_ok:
            non_clang_driver_reason = None
    return ParsedCompilerArgv(
        c_indices=c_indices,
        include_dirs=include_dirs,
        pp_flags=pp_flags,
        passthrough_only=passthrough_only,
        has_compile_only=has_compile_only,
        has_output_flag=has_output_flag,
        skipped_cpp_inputs=skipped_cpp_inputs,
        is_cpp_driver=is_cpp_driver,
        total_source_inputs=total_source_inputs,
        has_response_file=has_response_file,
        driver_idx=driver_idx,
        all_source_dirs=frozenset(all_source_dirs),
        wrapper_skip_reason=wrapper_skip_reason,
        non_clang_driver_reason=non_clang_driver_reason,
        driver_path=driver_path,
    )


def _parse_compiler_argv(compiler_cmd: list[str]) -> tuple[list[tuple[int, Path]], list[Path], list[str], bool, bool, bool]:
    """Extract C source inputs, include dirs, preprocessor flags, passthrough flag, -c flag, and -o presence."""
    parsed = _parse_compiler_argv_ex(compiler_cmd)
    return (
        parsed.c_indices,
        parsed.include_dirs,
        parsed.pp_flags,
        parsed.passthrough_only,
        parsed.has_compile_only,
        parsed.has_output_flag,
    )


def _preprocessed_source_hash(src_path: Path, include_dirs: list[Path], pp_flags: list[str], tc: Toolchain, *, source_name: str | None = None, frozen_flags=()) -> str | None:
    """Hash the preprocessed translation unit + semantic flags (binds headers, `-D`/`-U`, `-funsigned-char`, `-std=...`)."""
    cmd = [str(tc.clang)]
    # Standalone suggest/span callers use the toolchain SDK. Builds pass a driver-only toolchain.
    if tc.sdk_path and not any(f.startswith(("-isysroot", "--sysroot")) for f in pp_flags):
        cmd.extend(["-isysroot", tc.sdk_path])
    cmd.extend([f"-I{d}" for d in include_dirs] + pp_flags + [*frozen_flags, "-E", source_name or str(src_path)])
    res = _run_bounded(cmd, timeout=15)
    if res.returncode == 0 and not res.timed_out:
        h = hashlib.sha256(res.stdout.encode("utf-8"))
        h.update(b"\0flags\0" + "\0".join(pp_flags).encode("utf-8"))
        return h.hexdigest()
    return None


def _auxiliary_flag(token: str) -> bool:
    return token in ("-ftime-trace", "-fstack-usage", "-save-temps", "--save-temps") or token.startswith(
        ("-ftime-trace=", "-save-temps=", "--save-temps=", "-fsave-optimization-record", "-foptimization-record-")
    )


def _without_auxiliary_outputs(cmd: list[str]) -> list[str]:
    """Keep proof probes from writing compilation database or diagnostic files."""
    result = []
    tokens = iter(cmd)
    for token in tokens:
        if token in ("-MJ", "--serialize-diagnostics"):
            next(tokens, None)
        elif not _auxiliary_flag(token) and not token.startswith(("-MJ", "--serialize-diagnostics=")):
            result.append(token)
            if token in _FLAGS_WITH_ARG:
                result.extend([next(tokens, "")])
    return result


def _driver_options(args: list[str]) -> list[str]:
    """Keep driver options, joining output operands and excluding forwarded arguments."""
    options = []
    tokens = iter(args)
    for token in tokens:
        if token == "--":
            break
        if token in _FLAGS_WITH_ARG or token in ("-L", "-l"):
            value = next(tokens, "")
            if token in ("-o", "-MF"):
                options.append(token + value)
        elif token.startswith("-"):
            options.append(token)
    return options


def _implicit_suffix(args: list[str]) -> str:
    if "-emit-llvm" in args:
        return ".ll" if "-S" in args else ".bc"
    return ".s" if "-S" in args else ".o"


def _case_insensitive(path: Path) -> bool:
    for parent in path.parents:
        if parent.is_dir():
            probe = parent.with_name(parent.name.swapcase()) if parent.name else parent
            if probe != parent:
                return probe.exists() and parent.samefile(probe)
            for child in parent.iterdir():
                if child.name != child.name.swapcase() and child.exists():
                    probe = child.with_name(child.name.swapcase())
                    return probe.exists() and child.samefile(probe)
    return False


class _OutputCollision(ValueError):
    """A fallback compilation would overwrite a protected input."""


def _check_side_outputs(cmd: list[str], report: Path | None, cert: Path | None,
                        *, cache_root: Path, auxiliary: tuple[Path | None, ...], user_only: bool = False) -> list[Path]:
    prefix = cmd[:_compiler_driver_index(cmd) + 1]
    args = cmd[len(prefix):]
    if any(token.startswith("@") for token in args):
        if report or cert:
            raise ValueError("cannot exclude build output collision with response file arguments")
        expanded = []
        for token in args:
            if token.startswith("@") and Path(token[1:]).is_file():
                expanded.extend(shlex.split(Path(token[1:]).read_text()))
            else:
                expanded.append(token)
        if any(token.startswith("@") for token in expanded):
            raise ValueError("cannot exclude cache collision with unresolved response file")
        args = expanded
    forced = [path for token in prefix
              if (path := _resolve_driver_path(token)) is not None]
    reads_stdin = False
    inputs, outputs, deps = [], [], []
    explicit_output = False
    linker_args = []
    scan = []
    auxiliary_flags = []
    library_dirs, libraries = [], []

    def library_option(token, stream):
        for short, long, values in (("-L", "--library-path", library_dirs),
                                    ("-l", "--library", libraries)):
            if token in (short, long):
                value = next(stream, "")
            elif token.startswith(short):
                value = token[2:]
            elif token.startswith(long + "="):
                value = token.partition("=")[2]
            else:
                continue
            if value:
                values.append(value)
            return True
        return False

    tokens = iter(args)
    for token in tokens:
        if token.startswith("-Wl,"):
            linker_args.extend(token[4:].split(","))
            continue
        if token == "-Xlinker":
            linker_args.append(next(tokens, ""))
            continue
        if library_option(token, tokens):
            continue
        if _auxiliary_flag(token):
            auxiliary_flags.append(token)
            continue
        if token == "--":
            rest = list(tokens)
            reads_stdin |= "-" in rest
            inputs.extend(map(Path, rest))
            scan.extend([token, *rest])
            break
        output_flag = next((f for f in ("-MF", "-MJ", "-o", "--serialize-diagnostics")
                            if token.startswith(f)), None)
        if output_flag:
            explicit_output |= output_flag == "-o"
            value = token[len(output_flag):]
            if output_flag == "--serialize-diagnostics":
                value = value.lstrip("=")
            value = value or next(tokens, None)
            if value and value != "-":
                (outputs if output_flag == "-o" else deps).append(Path(value))
            continue
        if token in ("-MD", "-MMD", "-M", "-MM", "-MP", "-MV", "-c", "-S", "-E", "-emit-llvm"):
            continue
        if token.startswith(("-MT", "-MQ")):
            if len(token) == 3:
                next(tokens, None)
            continue
        scan.append(token)
        if token == "-":
            reads_stdin = True
        elif token.startswith(("--config=", "-ivfsoverlay=")):
            forced.append(Path(token.partition("=")[2]))
        elif token == "-Xclang" or token.startswith("-Xclang="):
            value = token.partition("=")[2]
            if token == "-Xclang":
                value = next(tokens, "")
                scan.append(value)
            if value.startswith("-"):
                value = value.partition("=")[2]
            if value:
                forced.append(Path(value))
        elif token.startswith("-ivfsoverlay") and token != "-ivfsoverlay":
            forced.append(Path(token[len("-ivfsoverlay"):]))
        elif token in _FLAGS_WITH_ARG:
            value = next(tokens, None)
            if value is not None:
                scan.append(value)
                if token in ("-include", "-imacros", "--config", "-ivfsoverlay"):
                    forced.append(Path(value))
        elif token.startswith(("-include", "-imacros")):
            forced.append(Path(token[8:]))
        elif not token.startswith("-"):
            inputs.append(Path(token))
    linker_input = False
    linker = iter(linker_args)
    for item in linker:
        if item.startswith("@"):
            raise ValueError("cannot exclude build output collision with linker response file")
        if library_option(item, linker):
            continue
        if item in ("-Map", "--Map", "-map", "-o", "--output"):
            value = next(linker, "")
        elif item.startswith(("-Map=", "--Map=", "-map=", "--output=")):
            value = item.partition("=")[2]
        elif item.startswith("-o"):
            value = item[2:]
        else:
            if "=" in item:
                item = item.partition("=")[2]
            elif item.startswith("-T"):
                item = item[2:]
            elif item.startswith("-"):
                continue
            if item:
                linker_input |= Path(item).suffix.lower() in _OBJECT_OR_LIB_EXTENSIONS
                forced.append(Path(item))
            continue
        if value and value != "-":
            deps.append(Path(value))
    modes = _driver_options(args)
    if not explicit_output and (inputs or libraries or linker_input):
        if "-c" in modes or "-S" in modes:
            suffix = _implicit_suffix(modes)
            outputs = [Path(src.stem + suffix) for src in inputs]
        elif not _PASSTHROUGH_ONLY_FLAGS.intersection(modes):
            outputs = [Path("a.out")]
    if not any(t.startswith("-MF") for t in modes) and ("-MD" in modes or "-MMD" in modes):
        # Without -o, Clang names depfiles after sources even for preprocessing,
        # syntax checks and implicit a.out links.
        bases = (outputs or [Path("-")]) if explicit_output else [Path(src.name) for src in inputs]
        deps.extend(out.with_suffix(".d") for out in bases)
    if any(flag in modes for flag in ("--coverage", "-ftest-coverage", "-fprofile-arcs")):
        deps.extend(out.with_suffix(".gcno") for out in outputs)
    record_files = [Path(f.partition("=")[2]) for f in auxiliary_flags
                    if f.startswith("-foptimization-record-file=")]
    deps.extend(path for path in record_files if path != Path("-"))
    for flag in auxiliary_flags:
        bases = [*outputs, *(Path(src.name) for src in inputs)]
        if flag.startswith("-fsave-optimization-record"):
            if not record_files:
                fmt = flag.partition("=")[2] or "yaml"
                deps.extend(base.with_suffix(f".opt.{fmt}") for base in bases)
        elif flag.startswith("-foptimization-record-"):
            continue
        elif flag.startswith("-ftime-trace="):
            trace = Path(flag.partition("=")[2])
            if trace.is_dir():
                deps.extend(trace / base.with_suffix(".json").name for base in bases)
            else:
                deps.append(trace)
        elif flag in ("-ftime-trace", "-fstack-usage"):
            suffix = ".json" if flag == "-ftime-trace" else ".su"
            deps.extend(base.with_suffix(suffix) for base in bases)
        else:
            bases.extend(out.parent / src.name for out in outputs for src in inputs)
            deps.extend(base.with_suffix(ext) for base in bases for ext in (".i", ".ii", ".bc", ".s", ".o"))
    cache = cache_root.resolve()
    for output in outputs + deps:
        resolved = output.resolve()
        if (resolved == cache or cache in resolved.parents
                or (cache.exists() and any(p.exists() and cache.samefile(p) for p in resolved.parents))):
            raise ValueError(f"compiler output collision with proof cache: {output}")
    for library in libraries:
        names = ([library[1:]] if library.startswith(":") else
                 [f"lib{library}.{suffix}" for suffix in ("a", "so", "dylib", "tbd")])
        for directory in library_dirs:
            for name in names:
                candidate = Path(directory) / name
                if candidate.is_file():
                    forced.append(candidate)
    protected = inputs + forced + [p for p in auxiliary if p is not None] + [cache_root]

    def check_collisions(paths, protected: list[Path]) -> None:
        for path in paths:
            if path is None:
                continue
            resolved = path.resolve()
            folded = Path(str(resolved).casefold()) if _case_insensitive(resolved) else None
            for other in protected:
                target = other.resolve()
                if folded is not None:
                    other_folded = Path(str(target).casefold())
                    if folded == other_folded or folded in other_folded.parents or other_folded in folded.parents:
                        raise _OutputCollision(f"build output collision: {path} and {other}")
                if (resolved == target or target in resolved.parents or resolved in target.parents
                        or path.parent.resolve() / path.name == other.parent.resolve() / other.name
                        or (path.exists() and other.exists() and os.path.samefile(path, other))):
                    raise _OutputCollision(f"build output collision: {path} and {other}")

    check_collisions(outputs + deps, protected)
    if reads_stdin and (report is not None or cert is not None):
        raise ValueError("cannot safely combine stdin source input with --report/--emit-pgs-derived-cert")
    side_inputs = protected + outputs + deps
    check_collisions([report], side_inputs)
    check_collisions([cert], side_inputs + ([report] if report else []))
    link_only = (all(src.suffix.lower() in _OBJECT_OR_LIB_EXTENSIONS for src in inputs)
                 and not any(arg.startswith("-x") for arg in scan))
    if inputs and not reads_stdin and not link_only:
        # Ask the actual driver to resolve forced includes and transitive dependencies.
        # Keep launcher options and the driver together.
        pos = scan.index("--") if "--" in scan else len(scan)
        scan[pos:pos] = ["-MM" if user_only else "-M", "-MT", "popt", "-MF", "-"]
        result = subprocess.run([*prefix, *scan],
                                capture_output=True, text=True, check=False)
        if result.returncode:
            raise ValueError(f"cannot exclude build output collision: {result.stderr[:240]}")
        deps_from_m = list(decode_make_dependencies(result.stdout))
        check_collisions([*outputs, *deps, report, cert], deps_from_m)
        return deps_from_m
    return []


def validate_tu_patch(*, frozen_flags, frozen_paths, **kwargs):
    """Bind the build snapshot without enabling user overlays in standalone TV."""
    from types import FunctionType
    from . import tv_validate as tv

    checked_headers = set()

    def scan(cmd, **options):
        if "-M" in cmd and "-ivfsoverlay" in cmd:
            cmd = [cmd[0], *frozen_flags, *cmd[1:]]
        return tv._run_clang(cmd, **options)

    def pinned_flags(flags):
        # Standalone TV normally appends its own, later snapshot of live headers.
        if len(flags) < 2 or flags[-2] != "-ivfsoverlay":
            raise ValueError("missing TV header overlay")
        headers = json.loads(Path(flags[-1]).read_text())["roots"]
        for entry in headers:
            path = Path(entry["name"]).absolute()
            if path not in frozen_paths:
                raise ValueError("TV dependency outside build snapshot")
            if path not in checked_headers:
                tv._reject_time_dependencies(Path(frozen_paths[path]["external-contents"]).read_bytes())
                checked_headers.add(path)
        return [*flags[:-2], *frozen_flags]

    def emit(src, directory, flags, *args, **options):
        return tv._emit_tu_ir(src, directory, pinned_flags(flags), *args, **options)

    def preprocess(src, name, directory, flags, *args, **options):
        return tv._non_target_pp(src, name, directory, pinned_flags(flags), *args, **options)

    # TV has no trusted-overlay argument. Keep these bindings local to this call,
    # including when multiple builds run concurrently in the same interpreter.
    fn = tv.validate_tu_patch
    bindings = dict(vars(tv), _run_clang=scan, _emit_tu_ir=emit, _non_target_pp=preprocess)
    validate = FunctionType(fn.__code__, bindings, fn.__name__, fn.__defaults__, fn.__closure__)
    validate.__kwdefaults__ = fn.__kwdefaults__
    report = validate(**kwargs)
    if report.get("verified"):
        original = frozen_paths[Path(kwargs["source_name"]).absolute()]
        for key, path in (("orig_src_sha256", Path(original["external-contents"])),
                          ("patched_src_sha256", kwargs["patched_src"])):
            if report.get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("TV source differs from build snapshot")
    return report


def run_build_driver(
    compiler_cmd: list[str],
    tc: Toolchain,
    *,
    budget_sec: float = 10.0,
    cached_only: bool = False,
    require_proof: bool = True,
    require_perf: bool = False,
    perf_select: bool = True,
    perf_policy: str = "reject-regression",
    validate_tu: bool = True,
    objective: str = "latency",
    evidence: str = "lhs-implied",
    width_bytes: int = 16,
    pgs_cert: Path | None = None,
    pgs_key_file: Path | None = None,
    emit_pgs_derived_cert_path: Path | None = None,
    cache_dir: Path | None = None,
    profile_path: Path | None = None,
    target_specs: list[str] | None = None,
    report_path: Path | None = None,
    allow_cpp_extern_c: bool = False,
    passthrough_io: bool = True,
) -> tuple[int, dict]:
    """Run drop-in verified superoptimization build wrapping `compiler_cmd`."""
    if evidence not in ("lhs-implied", "pal-derived", "assume-window", "user-asserted"):
        raise ValueError(f"unknown evidence: {evidence!r}")
    measured = objective == "speed" and require_perf and perf_select
    cache_objective = f"speed-multi-v1:{perf_policy}" if measured else objective
    # Preserve the existing cache keys, reports and explicit-target guard.
    if evidence == "assume-window":
        evidence = "user-asserted"
    if not compiler_cmd:
        raise ValueError("compiler command cannot be empty")
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    if cached_only and not validate_tu:
        raise ValueError(
            "build --cached-only cannot be combined with --no-validate-tu "
            "(refusing to apply cached patches without a persisted TV-pass record)"
        )
    cache_root = cache_dir or (Path.cwd() / ".pulse-opt-cache")

    patched_dependencies: set[Path] = set()
    verified_hashes: dict[Path, bytes] = {}

    real_scans = []

    def verify_real_inputs() -> None:
        for command, expected in real_scans:
            if set(check_outputs(command)) != expected:
                raise ValueError("dependency set changed during build")
        verify_inputs(verified_hashes)

    def verify_snapshot() -> None:
        if {p.resolve() for p in check_outputs(patched_cmd)} != patched_dependencies:
            raise ValueError("dependency set changed during final compilation")
        verify_real_inputs()

    def check_outputs(command: list[str] = compiler_cmd) -> list[Path]:
        signatures = certificate_signatures(pgs_cert) if pgs_cert else ()
        return _check_side_outputs(command, report_path, emit_pgs_derived_cert_path, cache_root=cache_root,
                                   auxiliary=(pgs_cert, *signatures, pgs_key_file, profile_path, *patched_dependencies))

    original_dependencies = set(check_outputs())
    if emit_pgs_derived_cert_path is not None:
        _check_no_symlinks_in_path(emit_pgs_derived_cert_path)
    if report_path is not None:
        _check_no_symlinks_in_path(report_path)

    weights = parse_profile(profile_path) if profile_path else {}
    fp_mode = "lhs-implied" if evidence == "lhs-implied" else "window"
    if evidence == "user-asserted" and not target_specs:
        raise ValueError(
            "build --evidence user-asserted requires at least one explicit --target-fn "
            "(refusing to silently apply window read assumptions to all auto-discovered functions)"
        )
    if evidence == "pal-derived" and pgs_cert is None:
        raise ValueError("build --evidence pal-derived requires --pgs-cert")
    assumption_notice = (
        f"PROVED UNDER USER-ASSERTED ASSUMPTION (footprint_mode={fp_mode}, width={width_bytes}B): "
        "callers must guarantee the full fixed-width byte window is readable at every call site"
        if evidence == "user-asserted"
        else None
    )

    parsed_argv = _parse_compiler_argv_ex(compiler_cmd)
    c_indices = parsed_argv.c_indices
    include_dirs = parsed_argv.include_dirs
    pp_flags = parsed_argv.pp_flags
    # Only trust the configured SDK when the driver explicitly selects it.
    tv_tc = tc
    if tc.sdk_path and not any(pp_flags[i:i+2] == ["-isysroot", tc.sdk_path] for i in range(len(pp_flags))):
        tv_tc = replace(tc, sdk_path=None)
    passthrough_only = parsed_argv.passthrough_only
    has_compile_only = parsed_argv.has_compile_only
    skipped_cpp_inputs = parsed_argv.skipped_cpp_inputs
    total_source_inputs = parsed_argv.total_source_inputs
    has_response_file = parsed_argv.has_response_file
    driver_idx = parsed_argv.driver_idx
    wrapper_skip_reason = parsed_argv.wrapper_skip_reason
    non_clang_driver_reason = parsed_argv.non_clang_driver_reason
    driver_path = parsed_argv.driver_path

    explicit_targets: list[tuple[str, str]] = []
    for spec in target_specs or []:
        if ":" in spec:
            fn, us = spec.split(":", 1)
        else:
            fn, us = spec, "none"
        validate_c_identifier(fn, "target-fn")
        if us not in USE_SITE_EXPRESSIONS:
            raise ValueError(f"invalid use-site {us!r} in --target-fn")
        explicit_targets.append((fn, us))

    start_t = time.monotonic()
    deadline = start_t + budget_sec
    decisions: list[BuildDecision] = []
    verified_pal_contracts: dict[tuple[str, str], PalContract] = {}
    extended_candidates: list[dict] = []
    tv_reports: list[dict] = []
    pal_hashes: dict[int, str] = {}
    patched_cmd = list(compiler_cmd)
    found_explicit_targets: set[tuple[str, str]] = set()

    cpp_skips = []
    for cpp_p in skipped_cpp_inputs:
        if allow_cpp_extern_c and cpp_p.is_file():
            try:
                subset = extract_cpp_extern_c_subset(cpp_p.read_text(encoding="utf-8"))
            except (OSError, UnicodeError):
                subset = []
            if subset:
                for hit in subset:
                    hit.pop("c_code")
                    extended_candidates.append(dict(hit, source_path=str(cpp_p)))
                    decisions.append(BuildDecision(hit["fn_name"], "none", "cpp_candidate", None,
                                                   0, 0, None, str(cpp_p), "advisory only, C++ TV unavailable"))
                continue
        cpp_skips.append(cpp_p)
        decisions.append(
            BuildDecision(
                fn_name=cpp_p.name,
                use_site="none",
                status="skipped_cpp",
                candidate=None,
                insn_delta=0,
                bytes_delta=0,
                bundle_dir=None,
                source_path=str(cpp_p),
                reason="skipped_cpp: C++ language mode is not supported for C kernel optimization",
            )
        )
    if has_response_file:
        decisions.append(
            BuildDecision(
                fn_name="@response_file",
                use_site="none",
                status="skipped_response_file",
                candidate=None,
                insn_delta=0,
                bytes_delta=0,
                bundle_dir=None,
                source_path=None,
                reason="skipped_response_file: @response files are not supported (fail-closed)",
            )
        )
    if wrapper_skip_reason is not None:
        decisions.append(
            BuildDecision(
                fn_name=Path(compiler_cmd[0]).name if compiler_cmd else "wrapper",
                use_site="none",
                status="skipped_wrapper_env",
                candidate=None,
                insn_delta=0,
                bytes_delta=0,
                bundle_dir=None,
                source_path=None,
                reason=f"skipped_wrapper_env: {wrapper_skip_reason} (fail-closed)",
            )
        )
    elif non_clang_driver_reason is not None:
        drv_name = Path(compiler_cmd[driver_idx]).name if driver_idx < len(compiler_cmd) else "compiler"
        decisions.append(
            BuildDecision(
                fn_name=drv_name,
                use_site="none",
                status="skipped_non_clang_driver",
                candidate=None,
                insn_delta=0,
                bytes_delta=0,
                bundle_dir=None,
                source_path=None,
                reason=f"skipped_non_clang_driver: {non_clang_driver_reason} (fail-closed)",
            )
        )

    def prepare(tmp: Path, cache: ProofCache) -> None:
        nonlocal decisions
        if passthrough_only and "-" in compiler_cmd:
            return
        if any(token.startswith("-ivfsoverlay") for token in compiler_cmd):
            raise ValueError("user -ivfsoverlay cannot be combined with generated overlays")
        tc_fp = _toolchain_fingerprint(tc)
        overlays: dict[int, dict[str, str]] = {}
        approved_pp: dict[int, tuple[Path, Path, list[str], str, str]] = {}
        overlay_checks: dict[int, tuple[str, list[str]]] = {}
        extra_iquotes: list[str] = []
        # Refuse response files, unsafe wrappers, non-Clang drivers, multi-directory patching
        # (across ALL source inputs), or multi-TU `-c` without `-o` to preserve exact header
        # search order & output `.o` names.
        distinct_src_dirs = {p.parent.resolve() for _, p in c_indices} | set(parsed_argv.all_source_dirs)
        safe_to_patch = (
            (not passthrough_only)
            and (not has_response_file)
            # Append-only records and implicit auxiliary files cannot be redirected safely.
            and not any(_instrumentation(t) or _auxiliary_flag(t) or t.startswith((
                "-MJ", "--serialize-diagnostics", "-gsplit-dwarf", "-fdiagnostics-serialize-file",
                "-dependency-file", "-fcallgraph-info", "-Xlinker", "-Wl,-Map", "-Wl,-map",
                "-Wl,--Map", "-Wl,-o", "-Wl,--output", "-Wp,-M",
            )) for t in compiler_cmd)
            and not (total_source_inputs > 1 and (has_compile_only or "-S" in modes))
            and (wrapper_skip_reason is None)
            and (non_clang_driver_reason is None)
            and len(distinct_src_dirs) <= 1
        )
        frozen = {}
        copies = {}
        frozen_flags = []

        def with_overlay(flags):
            return [*compiler_cmd[:driver_idx + 1], *flags, *compiler_cmd[driver_idx + 1:]]

        def freeze(paths):
            additions = []
            for path in sorted(paths):
                absolute = path.absolute()
                if absolute in frozen:
                    continue
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino)
                if identity not in copies:
                    copy = tmp / f"input-{len(copies)}"
                    shutil.copy2(path, copy)
                    copies[identity] = copy
                    verified_hashes.update(snapshot_inputs([copy]))
                copy = copies[identity]
                verified_hashes[absolute] = verified_hashes[copy]
                frozen[absolute] = {"type": "file", "name": str(absolute), "external-contents": str(copy)}
                additions.append(frozen[absolute])
            if additions:
                overlay = tmp / f"inputs-{len(frozen)}.yaml"
                overlay.write_text(json.dumps({"version": 0, "use-external-names": False,
                                               "roots": additions}))
                verified_hashes.update(snapshot_inputs([overlay]))
                frozen_flags.extend(["-ivfsoverlay", str(overlay)])

        if safe_to_patch:
            freeze(original_dependencies)
            real_scans.append((compiler_cmd, original_dependencies))
            verify_real_inputs()
            for arg_idx, src_path in c_indices:
                source_name = compiler_cmd[arg_idx]
                entry = frozen.get(Path(source_name).absolute())
                if entry is None:
                    raise ValueError("source missing from dependency scan")
                src_text = Path(entry["external-contents"]).read_text(encoding="utf-8")
                extended_candidates.extend(dict(hit, source_path=str(src_path.resolve()))
                                           for hit in discover_extended_candidates(src_text))
                proof_flags = [*pp_flags, *frozen_flags]
                pp_text = _preprocessed_source_text(src_path, include_dirs, proof_flags, tv_tc, source_name=source_name)
                pp_sha = _preprocessed_source_hash(src_path, include_dirs, pp_flags, tv_tc, source_name=source_name, frozen_flags=frozen_flags)
                windows = {m["name"]: (m, text) for m, text in _window_functions(src_text)
                           if m["ret"] == "uint32_t" and (m["b"] or m["bits"] == "32")}
                if explicit_targets:
                    targets = []
                    for fn_t, us_t in explicit_targets:
                        if _has_c_function_definition(src_text, fn_t) or (
                            pp_text is not None and _has_c_function_definition(pp_text, fn_t)
                        ):
                            found_explicit_targets.add((fn_t, us_t))
                            targets.append((fn_t, us_t))
                else:
                    targets = [(fn, "none") for fn in discover_ptr16_functions(src_text)]
                    targets.extend((fn, "none") for fn in windows if (fn, "none") not in targets)
                targets.sort(key=lambda t: weights.get(t[0], 0.0), reverse=True)

                cur_text = src_text
                modified = False
                patched_body_fns: list[str] = []
                patched_caller_fns: list[str] = []
                tu_cache_keys: dict[str, str] = {}
                pending_patches: list[tuple[str, str, str, str, int, Path]] = []
                eff_includes = [src_path.parent] + include_dirs

                for fn_name, use_site in targets:
                    if pp_sha is None:
                        decisions.append(BuildDecision(fn_name, use_site, "tv_rejected", None, 0, 0, None,
                                                       source_path=str(src_path), reason="preprocessing_failed"))
                        continue
                    if evidence == "pal-derived" and pgs_cert is not None:
                        try:
                            contract = load_pal_contract(
                                cert_path=pgs_cert,
                                source_path=src_path,
                                fn_name=fn_name,
                                required_window_bytes=width_bytes,
                                key_file=pgs_key_file,
                                expected_abi_flags=pp_flags,
                                expected_pp_sha256=pp_sha,
                            )
                            verified_pal_contracts[(str(src_path.resolve()), fn_name)] = contract
                            # load_pal_contract verified this exact digest against the certificate.
                            pal_hashes[arg_idx] = pp_sha
                        except PalContractError as exc:
                            decisions.append(
                                BuildDecision(
                                    fn_name, use_site, "pal_contract_rejected", None, 0, 0, None,
                                    source_path=str(src_path.resolve()),
                                    reason=str(exc).splitlines()[0][:200],
                                )
                            )
                            continue

                    fn_tmp = tmp / f"work_{arg_idx}_{fn_name}"
                    fn_tmp.mkdir(parents=True, exist_ok=True)
                    if fn_name in windows:
                        match, original = windows[fn_name]
                        patch = None
                        seconds = int(min(20, deadline - time.monotonic()))
                        if (validate_tu and not cached_only and not require_perf and seconds > 0
                                and use_site == "none" and evidence == "lhs-implied"):
                            if match["b"]:
                                patch = try_synthesize_two_buf_patch(src_text, fn_name, tc, fn_tmp,
                                                                     width_bytes=width_bytes, timeout=seconds)
                            elif width_bytes == 16:
                                patch = try_synthesize_multibyte_patch(src_text, fn_name, tc, fn_tmp, timeout=seconds)
                        if patch is None:
                            status = "cache_miss_skipped" if cached_only else "no_winner"
                            decisions.append(BuildDecision(fn_name, use_site, status, None, 0, 0, None,
                                                           str(src_path), "no eligible fixed-window proof"))
                            continue
                        from .guarded_opt import _measure_fn_cost

                        code = patch["c_code"].replace("pulse_opt_two_buf(", "pulse_opt_cand(")
                        base = _measure_fn_cost(_WINDOW_HEADERS + original, fn_name, tc, fn_tmp, "window_base")
                        cand = _measure_fn_cost(code, "pulse_opt_cand", tc, fn_tmp, "window_cand")
                        costs = [(base[k], cand[k]) for k in ("insn_count", "code_bytes")]
                        if (time.monotonic() >= deadline or not all(0 < new <= old for old, new in costs)
                                or not any(new < old for old, new in costs)):
                            decisions.append(BuildDecision(fn_name, use_site, "no_winner", patch["op"], 0, 0,
                                                           None, str(src_path), "no faster candidate within budget"))
                            continue
                        # Only strict whole-TU proof records are reusable. Slice
                        # certificates cannot stand in for source equivalence.
                        pending_patches.append((fn_name, use_site, code, "", len(decisions), fn_tmp))
                        decisions.append(BuildDecision(fn_name, use_site, "synthesized_applied", patch["op"],
                                                       cand["insn_count"] - base["insn_count"],
                                                       cand["code_bytes"] - base["code_bytes"], None, str(src_path)))
                        continue
                    shadow_src = re.sub(
                        rf"(static\s+(?:inline\s+)?)(?=(?:int|uint32_t|bool)\s+{re.escape(fn_name)}\s*\()",
                        r"static __attribute__((always_inline)) inline ",
                        src_text,
                        count=1,
                    )
                    src_shadow = fn_tmp / f"shadow_{src_path.name}"
                    escaped_orig_s = source_name.replace("\\", "\\\\").replace('"', '\\"')
                    proof_src = fn_tmp / f"proof_{src_path.name}"
                    proof_src.write_text(f'#line 1 "{escaped_orig_s}"\n' + shadow_src, encoding="utf-8")
                    src_shadow.write_text(
                        f'#define main _popt_shadowed_main\n#line 1 "{escaped_orig_s}"\n' + shadow_src + "\n#undef main\n",
                        encoding="utf-8",
                    )

                    cache_key = cache.make_key(pp_sha, fn_name, use_site, tc.cpu, cache_objective, evidence, tc_fp, width_bytes, lang="c")
                    cached = cache.lookup(cache_key)
                    if cached is not None:
                        b_dir = cache.bundle_for_entry(cache_key, cached)
                        cached_c = str(cached.get("c_code", ""))
                        proof_ok = _validate_cached_c_code(cached_c) and _matches_generated_candidate(
                            cached, fn_name, use_site, width_bytes, tc, src_text
                        )
                        if proof_ok and require_proof:
                            try:
                                lhs_art = compile_kernel(
                                    source_path=proof_src,
                                    fn_name=fn_name,
                                    use_site=use_site,
                                    out_dir=fn_tmp / "cache_lhs",
                                    toolchain=tc,
                                    include_dirs=eff_includes,
                                    wrapper_sym="pulse_opt_target",
                                    extra_flags=proof_flags,
                                )
                                c_hdr = fn_tmp / "cache_rhs.h"
                                c_hdr.write_text(cached_c, encoding="utf-8")
                                rhs_art = compile_kernel(
                                    source_path=c_hdr,
                                    fn_name="pulse_opt_cand",
                                    use_site="none",
                                    out_dir=fn_tmp / "cache_rhs",
                                    toolchain=tc,
                                    wrapper_sym="pulse_opt_target",
                                )
                                proof_ok = (
                                    lhs_art.ll_path is not None
                                    and rhs_art.ll_path is not None
                                    and _replay_and_bind_bundle(
                                        b_dir,
                                        Path(lhs_art.ll_path),
                                        Path(rhs_art.ll_path),
                                        fp_mode,
                                        tc,
                                        width_bytes=width_bytes,
                                    )
                                )
                            except Exception:
                                proof_ok = False
                        if proof_ok:
                            if require_perf and not (cached.get("perf_verified") is True and cached.get("perf_policy") == perf_policy):
                                cached_hit_set = (
                                    set(int(b) for b in cached["hit_set"])
                                    if "hit_set" in cached and cached["hit_set"] is not None
                                    else {0x80}
                                )
                                p_ok, p_note = _quick_perf_gate(
                                    src_shadow,
                                    fn_name,
                                    use_site,
                                    str(cached.get("c_code", "")),
                                    cached_hit_set,
                                    width_bytes,
                                    eff_includes,
                                    tc,
                                    fn_tmp,
                                    extra_flags=proof_flags,
                                    perf_policy=perf_policy,
                                    kind=cached["kind"], deadline=deadline,
                                    lengths=(max(width_bytes, 64), 256, 2048) if measured else (2048,),
                                )
                                if not p_ok:
                                    decisions.append(
                                        BuildDecision(
                                            fn_name,
                                            use_site,
                                            "perf_rejected",
                                            cached["candidate"],
                                            int(cached["insn_delta"]),
                                            int(cached["bytes_delta"]),
                                            str(b_dir),
                                            source_path=str(src_path.resolve()),
                                            reason=p_note,
                                        )
                                    )
                                    continue
                            dec_idx = len(decisions)
                            decisions.append(
                                BuildDecision(
                                    fn_name=fn_name,
                                    use_site=use_site,
                                    status="cache_hit_applied",
                                    candidate=cached["candidate"],
                                    perf_summary=cached.get("perf_summary"),
                                    insn_delta=int(cached["insn_delta"]),
                                    bytes_delta=int(cached["bytes_delta"]),
                                    bundle_dir=str(b_dir),
                                    source_path=str(src_path.resolve()),
                                    reason="",
                                )
                            )
                            pending_patches.append((fn_name, use_site, str(cached["c_code"]), cache_key, dec_idx, fn_tmp))
                            continue

                    if cached_only:
                        decisions.append(
                            BuildDecision(
                                fn_name, use_site, "cache_miss_skipped", None, 0, 0, None,
                                source_path=str(src_path.resolve()),
                                reason="cache_miss_or_proof_invalid",
                            )
                        )
                        continue

                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        decisions.append(
                            BuildDecision(
                                fn_name, use_site, "budget_exhausted", None, 0, 0, None,
                                source_path=str(src_path.resolve()),
                                reason="budget_exhausted",
                            )
                        )
                        continue

                    definition = _literal_definition(src_text, fn_name)
                    if definition is not None:
                        # A byte-class benchmark cannot model literal equality.
                        literal = None
                        if (validate_tu and not require_perf and use_site == "none"
                                and len(definition[0]) <= width_bytes):
                            literal = try_synthesize_const_memcmp_patch(
                                src_text, fn_name, tc, fn_tmp, timeout=int(min(20, deadline - time.monotonic())))
                        if literal is None:
                            decisions.append(BuildDecision(
                                fn_name, use_site, "no_winner", None, 0, 0, None,
                                source_path=str(src_path), reason="no_eligible_const_memcmp_patch",
                            ))
                            continue

                    try:
                        lhs_art = compile_kernel(
                            source_path=proof_src,
                            fn_name=fn_name,
                            use_site=use_site,
                            out_dir=fn_tmp / "lhs",
                            toolchain=tc,
                            include_dirs=eff_includes,
                            wrapper_sym="pulse_opt_target",
                            extra_flags=proof_flags,
                        )
                    except Exception as exc:
                        err_line = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else type(exc).__name__
                        decisions.append(
                            BuildDecision(
                                fn_name, use_site, "no_winner", None, 0, 0, None,
                                source_path=str(src_path.resolve()),
                                reason=f"lhs_compile_failed: {err_line}",
                            )
                        )
                        continue

                    if definition is not None:
                        kind, hit_set = "memcmp_literal", set()
                        cands = [CandidateSpec("const_memcmp", kind, "eq", literal["c_code"])]
                    else:
                        try:
                            kind, hit_set = _extract_truth_table_for_build(
                                src_shadow,
                                fn_name,
                                use_site,
                                tc,
                                include_dirs=eff_includes,
                                extra_flags=proof_flags,
                                width_bytes=width_bytes,
                                lhs_art=lhs_art,
                            )
                        except Exception as exc:
                            err_line = str(exc).strip().splitlines()[0][:220] if str(exc).strip() else type(exc).__name__
                            if not err_line.startswith(("probe_link_failed", "probe_run_failed")):
                                err_line = f"probe_link_failed: {err_line}"
                            decisions.append(
                                BuildDecision(
                                    fn_name, use_site, "no_winner", None, 0, 0, None,
                                    source_path=str(src_path.resolve()),
                                    reason=err_line,
                                )
                            )
                            continue

                        cands = synthesize_candidates(
                            kind,
                            hit_set,
                            fn_name="pulse_opt_cand",
                            arch=tc.arch,
                            cpu=tc.cpu,
                            width_bytes=width_bytes,
                        )
                    extras = []
                    shortlist: list[tuple[CandidateSpec, KernelArtifact, dict]] = []
                    queue = list(cands)
                    for c_idx, cand in enumerate(queue):
                        c_hdr = fn_tmp / f"cand_{c_idx}_{cand.name}.h"
                        c_hdr.write_text(cand.c_code, encoding="utf-8")
                        try:
                            rhs_art = compile_kernel(
                                source_path=c_hdr,
                                fn_name="pulse_opt_cand",
                                use_site="none",
                                out_dir=fn_tmp / f"rhs_{c_idx}",
                                toolchain=tc,
                                wrapper_sym="pulse_opt_target",
                            )
                        except Exception:
                            continue
                        cmp = compare_artifacts(lhs_art, rhs_art)
                        if cmp["backend_undo"]:
                            if c_idx < len(cands) and definition is None and validate_tu:
                                for tag, code in repair_backend_undo_c(cand.c_code):
                                    queue.append(replace(cand, name=f"{cand.name}_{tag}", c_code=code))
                            continue
                        if definition is not None and not (
                            cmp["insn_delta"] <= 0 and cmp["code_bytes_delta"] <= 0
                            and min(cmp["insn_delta"], cmp["code_bytes_delta"]) < 0
                        ):
                            continue
                        if (
                            cmp["insn_delta"] < 0
                            or cmp["code_bytes_delta"] < 0
                            or cmp["vec_gpr_xfer_delta"] < 0
                            or cmp.get("branch_delta", 0) < 0
                        ):
                            shortlist.append((cand, rhs_art, cmp))
                        elif measured:
                            extras.append((cand, rhs_art, cmp))

                    shortlist.sort(key=lambda x: (x[2]["insn_delta"], x[2]["code_bytes_delta"], x[2]["vec_gpr_xfer_delta"]))

                    shortlist = shortlist[:4]
                    if measured:
                        extras.sort(key=lambda x: (x[1].features.vec_gpr_xfers, x[1].features.branch_count))
                        shortlist.extend(extras[:2])
                    verified_rows: list[dict] = []
                    last_verdict = ""
                    for cand, rhs_art, cmp in shortlist:
                        rem = deadline - time.monotonic()
                        if rem <= 0.5:
                            break
                        staged = fn_tmp / f"bundle_{cand.name}"
                        ok, verdict = _prove_and_stage_candidate(
                            lhs_art,
                            rhs_art,
                            fp_mode,
                            tc,
                            staged,
                            timeout=max(1, int(min(20.0, rem))),
                            width_bytes=width_bytes,
                        )
                        if ok:
                            verified_rows.append(
                                {
                                    "name": cand.name,
                                    "cand": cand,
                                    "staged": staged,
                                    "comparison": cmp,
                                    "features": {
                                        "insn_count": rhs_art.features.insn_count,
                                        "code_bytes": rhs_art.features.code_bytes,
                                        "vec_gpr_xfers": rhs_art.features.vec_gpr_xfers,
                                        "branch_count": rhs_art.features.branch_count,
                                    },
                                }
                            )
                        else:
                            last_verdict = verdict

                    if not verified_rows:
                        if not cands:
                            nw_reason = "no_candidates_synthesized"
                        elif not shortlist:
                            nw_reason = "no_faster_candidate"
                        elif last_verdict:
                            nw_reason = f"proof_failed: {last_verdict[:180]}"
                        else:
                            nw_reason = "no_candidate_proved"
                        decisions.append(
                            BuildDecision(
                                fn_name, use_site, "no_winner", None, 0, 0, None,
                                source_path=str(src_path.resolve()),
                                reason=nw_reason,
                            )
                        )
                        continue

                    if objective == "size":
                        verified_rows.sort(key=lambda r: (r["features"]["code_bytes"], r["features"]["insn_count"]))
                        win = verified_rows[0]
                    elif objective == "pareto":
                        pairs = [
                            (
                                (r["features"]["insn_count"], r["features"]["code_bytes"], r["features"]["vec_gpr_xfers"]),
                                r,
                            )
                            for r in verified_rows
                        ]
                        win = pareto_frontier(pairs)[0][1]
                    else:
                        verified_rows.sort(
                            key=lambda r: (r["features"]["insn_count"], r["features"]["vec_gpr_xfers"], r["features"]["code_bytes"])
                        )
                        win = verified_rows[0]

                    if measured:
                        # Reserve one measurement for an expansion when the static top three exclude it.
                        extra_names = {c.name for c, _, _ in extras[:2]}
                        pool = verified_rows[:3]
                        expansion = next((r for r in verified_rows if r["name"] in extra_names), None)
                        if expansion and expansion not in pool:
                            pool[-1] = expansion
                        winner = _select_best_by_perf(
                            pool, deadline=deadline, src_shadow=src_shadow, fn_name=fn_name, use_site=use_site,
                            hit_set=hit_set, width_bytes=width_bytes, eff_includes=eff_includes,
                            tc=tc, work_dir=fn_tmp, extra_flags=proof_flags, perf_policy=perf_policy, kind=kind,
                        )
                        if winner is None:
                            decisions.append(BuildDecision(
                                fn_name, use_site, "perf_rejected", win["name"], win["comparison"]["insn_delta"],
                                win["comparison"]["code_bytes_delta"], None, source_path=str(src_path.resolve()),
                                reason=", ".join(f"{r['name']}: {r['perf_note']}" for r in pool),
                            ))
                            continue
                        win = winner
                        win["perf_summary"]["compiler_fingerprint"] = tc_fp

                    w_cand: CandidateSpec = win["cand"]
                    w_staged: Path = win["staged"]
                    insn_delta = int(win["comparison"]["insn_delta"])
                    bytes_delta = int(win["comparison"]["code_bytes_delta"])

                    if require_perf and not measured:
                        perf_ok, perf_note = _quick_perf_gate(
                            src_shadow,
                            fn_name,
                            use_site,
                            w_cand.c_code,
                            hit_set,
                            width_bytes,
                            eff_includes,
                            tc,
                            fn_tmp,
                            extra_flags=proof_flags,
                            perf_policy=perf_policy,
                            kind=kind,
                        )
                        if not perf_ok:
                            decisions.append(
                                BuildDecision(
                                    fn_name, use_site, "perf_rejected", w_cand.name, insn_delta, bytes_delta, None,
                                    source_path=str(src_path.resolve()),
                                    reason=perf_note,
                                )
                            )
                            continue

                    if _toolchain_fingerprint(tc) != tc_fp:
                        raise ValueError("checker fingerprint changed before cache publication")
                    verify_real_inputs()
                    published = cache.store(
                        cache_key,
                        {
                            "fn_name": fn_name,
                            "use_site": use_site,
                            "cpu": tc.cpu,
                            "objective": objective,
                            "evidence": evidence,
                            "width_bytes": width_bytes,
                            "kind": kind,
                            "hit_set": sorted(hit_set),
                            "perf_verified": bool(require_perf),
                            "perf_policy": perf_policy,
                            "tv_verified": None,
                            "candidate": w_cand.name,
                            "c_code": w_cand.c_code,
                            "insn_delta": insn_delta,
                            "bytes_delta": bytes_delta,
                        },
                        w_staged,
                        perf_summary=win.get("perf_summary"),
                    )
                    dec_idx = len(decisions)
                    decisions.append(
                        BuildDecision(
                            fn_name=fn_name,
                            use_site=use_site,
                            status="synthesized_applied",
                            candidate=w_cand.name,
                            perf_summary=win.get("perf_summary"),
                            insn_delta=insn_delta,
                            bytes_delta=bytes_delta,
                            bundle_dir=str(published),
                            source_path=str(src_path.resolve()),
                            reason="",
                        )
                    )
                    pending_patches.append((fn_name, use_site, w_cand.c_code, cache_key, dec_idx, fn_tmp))

                # Apply queued patches in canonical order so `patched_src` bytes (and `#line` offsets)
                # remain deterministic regardless of `--profile` priority order.
                for p_fn, p_us, p_code, p_ck, p_dec_idx, p_fn_tmp in sorted(
                    pending_patches, key=lambda item: (0 if item[1] == "none" else 1, item[0], item[1])
                ):
                    try:
                        if p_us == "none":
                            if p_fn in windows:
                                cur_text = _replace_window_body(cur_text, p_fn, p_code)
                            else:
                                cur_text = _replace_c_function_body(cur_text, p_fn, p_code)
                            patched_body_fns.append(p_fn)
                        else:
                            ast_src = p_fn_tmp / f"ast_cur_{src_path.name}"
                            ast_src.write_text(cur_text, encoding="utf-8")
                            ast_res = patch_use_site_calls_ast(
                                ast_src, cur_text, p_fn, p_us, p_code, eff_includes, proof_flags, tc
                            )
                            if ast_res is None or not ast_res[1]:
                                raise ValueError("use_site_tv_missing_ast_callers_fail_closed")
                            cur_text, callers = ast_res
                            for cfn in callers:
                                if cfn not in patched_caller_fns:
                                    patched_caller_fns.append(cfn)
                        modified = True
                        bundle = decisions[p_dec_idx].bundle_dir
                        if bundle:
                            tu_cache_keys[p_ck] = f"bundles/{Path(bundle).name}"
                    except ValueError as exc:
                        old_d = decisions[p_dec_idx]
                        decisions[p_dec_idx] = replace(old_d, status="verified_not_patched", reason=str(exc)[:200])

                if modified:
                    patched_src = tmp / f"patched_{arg_idx}_{src_path.name}"
                    # Preserve __FILE__ and relative quote-includes from original source directory
                    escaped_orig = source_name.replace("\\", "\\\\").replace('"', '\\"')
                    patched_src.write_text(f'#line 1 "{escaped_orig}"\n' + cur_text, encoding="utf-8")
                    source_flags = _source_overlay(tmp / f"tv_{arg_idx}.yaml", source_name, patched_src)
                    real_cmd = with_overlay(source_flags)
                    patched_inputs = set(check_outputs(real_cmd))
                    real_scans.append((real_cmd, patched_inputs))
                    freeze(original_dependencies | patched_inputs)
                    verified_hashes.update(snapshot_inputs([patched_src, Path(source_flags[1])]))
                    verify_real_inputs()
                    tv_overlay = [*frozen_flags, *source_flags]
                    if Path(source_name).absolute() not in frozen:
                        raise ValueError("source missing from dependency scan")
                    orig_tu_sha = verified_hashes[Path(source_name).absolute()].hex()
                    patched_tu_sha = hashlib.sha256(patched_src.read_bytes()).hexdigest()
                    norm_c_cmd = normalize_single_c_compiler_cmd(_without_auxiliary_outputs(compiler_cmd), {src_path.resolve(), patched_src.resolve()})
                    flags_hash = _tv_compiler_flags_hash(norm_c_cmd, src_path, patched_src, driver_path=driver_path)
                    tv_targets = list(dict.fromkeys(patched_body_fns + patched_caller_fns))
                    tv_mode = _tv_footprint(fp_mode, src_path, patched_caller_fns, width_bytes, verified_pal_contracts)
                    norm_tv_targets = sorted(set(tv_targets))
                    patched_pp_sha = None
                    tv_ok = True
                    tv_reason = ""
                    tv_src_set = {src_path.resolve(), patched_src.resolve()}
                    orig_pp_sha = _tv_preprocessed_sha256(
                        src_path,
                        norm_c_cmd,
                        tc,
                        orig_dir=src_path.parent,
                        source_paths=tv_src_set,
                        source_name=source_name,
                        include_orig_iquote=False, overlay=frozen_flags,
                    )
                    diagnostic_pp_sha = _tv_preprocessed_sha256(
                        src_path,
                        norm_c_cmd,
                        tc,
                        orig_dir=src_path.parent,
                        source_paths=tv_src_set,
                        source_name=source_name,
                        include_orig_iquote=True, overlay=frozen_flags,
                    )
                    orig_pp_valid = (
                        isinstance(diagnostic_pp_sha, str)
                        and isinstance(orig_pp_sha, str)
                        and bool(diagnostic_pp_sha)
                        and bool(orig_pp_sha)
                        and not diagnostic_pp_sha.startswith("raw_fallback:")
                        and not orig_pp_sha.startswith("raw_fallback:")
                    )
                    driver_tok = compiler_cmd[driver_idx] if driver_idx < len(compiler_cmd) else ""
                    eff_driver = driver_path if driver_path is not None else _resolve_driver_path(driver_tok)
                    driver_differs_from_tc = False
                    try:
                        tc_clang_resolved = tc.clang.resolve()
                    except OSError:
                        tc_clang_resolved = tc.clang
                    if (
                        driver_tok != str(tc.clang)
                        or eff_driver is None
                        or eff_driver.resolve() != tc_clang_resolved
                        or _clang_fingerprint_bytes(eff_driver) != _clang_fingerprint_bytes(tc.clang)
                    ):
                        driver_differs_from_tc = True
                    driver_mismatch = False
                    if driver_differs_from_tc:
                        if eff_driver is None:
                            driver_mismatch = True
                        else:
                            ir_flags_cmp = extract_ir_build_flags(norm_c_cmd, tv_src_set)
                            for path, flags in ((source_name, [*frozen_flags, *ir_flags_cmp]),
                                                (source_name, [*tv_overlay, *ir_flags_cmp])):
                                real_hashes = _driver_preprocess_hashes(driver_tok, path, flags)
                                tc_hashes = _driver_preprocess_hashes(tc.clang, path, flags)
                                if real_hashes is None or real_hashes != tc_hashes:
                                    driver_mismatch = True
                                    break
                    if driver_mismatch:
                        tv_reason = "driver_preprocess_mismatch_with_tv_clang"
                        tv_reports.append(
                            {
                                "schema": "popt-tv-report-v1",
                                "verified": False,
                                "mode": "driver_preprocess_check",
                                "error": tv_reason,
                            }
                        )
                        tv_ok = False
                    elif not orig_pp_valid:
                        tv_reason = "tv_preprocess_failed_cannot_verify_cache"
                        tv_reports.append(
                            {
                                "schema": "popt-tv-report-v1",
                                "verified": False,
                                "mode": "cached_only_solver_free" if cached_only else "tv_preprocess_failed",
                                "error": tv_reason,
                            }
                        )
                        tv_ok = False
                    elif diagnostic_pp_sha != orig_pp_sha:
                        tv_reason = "iquote_changed_include_resolution"
                        tv_reports.append(
                            {
                                "schema": "popt-tv-report-v1",
                                "verified": False,
                                "mode": "iquote_include_check",
                                "error": tv_reason,
                            }
                        )
                        tv_ok = False
                    elif validate_tu:
                        patched_pp_sha = _tv_preprocessed_sha256(
                            patched_src,
                            norm_c_cmd,
                            tc,
                            orig_dir=src_path.parent,
                            source_paths=tv_src_set,
                            source_name=source_name,
                            include_orig_iquote=False, overlay=tv_overlay,
                        )
                        pp_hashes_valid = (
                            isinstance(patched_pp_sha, str)
                            and bool(patched_pp_sha)
                            and not patched_pp_sha.startswith("raw_fallback:")
                        )
                        if not pp_hashes_valid:
                            tv_reason = "tv_preprocess_failed_cannot_verify_cache"
                            tv_reports.append(
                                {
                                    "schema": "popt-tv-report-v1",
                                    "verified": False,
                                    "mode": "cached_only_solver_free" if cached_only else "tv_preprocess_failed",
                                    "error": tv_reason,
                                }
                            )
                            tv_ok = False
                        elif cached_only:
                            # `--cached-only` must remain 100% solver-free: it cannot run `prove-pair` TV.
                            # Require `require_proof=True`, AST-verified callers, AND an exact persisted
                            # TV-pass record matching full TU/PP/patch/flags/checker/context digests.
                            if (not require_proof) or (not tv_targets):
                                tv_reason = (
                                    "cached_only_without_require_proof_refused"
                                    if not require_proof
                                    else "use_site_tv_missing_ast_callers_fail_closed"
                                )
                                tv_reports.append(
                                    {
                                        "schema": "popt-tv-report-v1",
                                        "verified": False,
                                        "mode": "cached_only_solver_free",
                                        "error": tv_reason,
                                        "patched_use_site_fns": [],
                                    }
                                )
                                tv_ok = False
                            else:
                                assert orig_pp_sha is not None and patched_pp_sha is not None
                                tv_key = ProofCache.make_tv_key(
                                    orig_tu_sha,
                                    orig_pp_sha,
                                    patched_tu_sha,
                                    patched_pp_sha,
                                    flags_hash,
                                    tc_fp,
                                    tv_mode,
                                    evidence,
                                    width_bytes,
                                    norm_tv_targets,
                                )
                                tv_rec = cache.lookup_tv_record(tv_key)
                                rec_match = (
                                    isinstance(tv_rec, dict)
                                    and tv_rec.get("tv_verified") is True
                                    and tv_rec.get("orig_tu_sha256") == orig_tu_sha
                                    and tv_rec.get("orig_pp_sha256") == orig_pp_sha
                                    and not str(tv_rec.get("orig_pp_sha256", "")).startswith("raw_fallback:")
                                    and tv_rec.get("patched_tu_sha256") == patched_tu_sha
                                    and tv_rec.get("patched_pp_sha256") == patched_pp_sha
                                    and not str(tv_rec.get("patched_pp_sha256", "")).startswith("raw_fallback:")
                                    and tv_rec.get("compiler_flags_hash") == flags_hash
                                    and tv_rec.get("checker_digest") == tc_fp
                                    and tv_rec.get("fp_mode") == tv_mode
                                    and tv_rec.get("evidence") == evidence
                                    and tv_rec.get("width_bytes") == int(width_bytes)
                                    and tv_rec.get("tv_targets") == norm_tv_targets
                                )
                                replay = None
                                if rec_match:
                                    relative = tv_rec.get("tv_bundle_dir")
                                    kinds = tv_rec.get("tv_kinds")
                                    if isinstance(kinds, dict) and set(norm_tv_targets).issubset(kinds.keys()):
                                        try:
                                            directory = cache.tv_generation(tv_key, relative)
                                            if directory is not None and directory.is_dir():
                                                replay = validate_tu_patch(
                                                    frozen_flags=frozen_flags, frozen_paths=frozen,
                                                    orig_src=src_path, source_name=source_name, patched_src=patched_src,
                                                    fn_names=tv_targets, compiler_cmd=norm_c_cmd, tc=tv_tc,
                                                    width_bytes=width_bytes, fp_mode=tv_mode,
                                                    replay_dir=directory, replay_kinds=kinds,
                                                )
                                        except (OSError, ValueError):
                                            replay = None
                                if replay and replay.get("verified") is True:
                                    tv_reports.append(dict(
                                        replay, mode="cached_only_tv_record_matched", tv_record_key=tv_key,
                                        tu_tv_skipped=False, orig_pp_sha256=orig_pp_sha, patched_pp_sha256=patched_pp_sha,
                                        compiler_flags_hash=flags_hash, checker_digest=tc_fp, fp_mode=tv_mode,
                                        evidence=evidence, tv_targets=norm_tv_targets,
                                    ))
                                    tv_ok = True
                                else:
                                    prior_reason = ""
                                    if isinstance(tv_rec, dict) and tv_rec.get("reason"):
                                        prior_reason = f": {tv_rec['reason']}"
                                    tv_reason = f"cached_only_missing_or_rejected_tv_record{prior_reason}"
                                    tv_reports.append(
                                        {
                                            "schema": "popt-tv-report-v1",
                                            "verified": False,
                                            "tu_tv_skipped": replay is None,
                                            "mode": "cached_only_tv_record_missing_or_rejected",
                                            "tv_record_key": tv_key,
                                            "error": tv_reason,
                                        }
                                    )
                                    tv_ok = False
                        else:
                            assert orig_pp_sha is not None and patched_pp_sha is not None
                            tv_relative = None
                            tv_kinds = None
                            if not tv_targets:
                                tv_reason = "use_site_tv_missing_ast_callers_fail_closed"
                                tv_reports.append(
                                    {
                                        "schema": "popt-tv-report-v1",
                                        "verified": False,
                                        "error": tv_reason,
                                        "patched_use_site_fns": [],
                                    }
                                )
                                tv_ok = False
                            else:
                                tv_key = cache.make_tv_key(
                                    orig_tu_sha, orig_pp_sha, patched_tu_sha, patched_pp_sha, flags_hash,
                                    tc_fp, tv_mode, evidence, width_bytes, norm_tv_targets,
                                )
                                generation = f"tv_bundles/{tv_key}.gen-{uuid.uuid4().hex}"
                                tv_rep = validate_tu_patch(
                                    frozen_flags=frozen_flags, frozen_paths=frozen,
                                    out_dir=cache.root / generation,
                                    orig_src=src_path,
                                    source_name=source_name,
                                    patched_src=patched_src,
                                    fn_names=tv_targets,
                                    compiler_cmd=norm_c_cmd,
                                    tc=tv_tc,
                                    width_bytes=width_bytes,
                                    fp_mode=tv_mode,
                                )
                                tv_reports.append(tv_rep)
                                tv_ok = bool(tv_rep.get("verified"))
                                if tv_ok:
                                    tv_relative = generation
                                    tv_kinds = {r.get("bundle_id", r["fn_name"]): ("bundle" if r["bundle_dir"] else "identical_ir")
                                                for r in tv_rep["functions"]}
                                else:
                                    shutil.rmtree(cache.root / generation, ignore_errors=True)
                                tv_reason = "" if tv_ok else _summarize_tv_failure(tv_rep)
                            if _toolchain_fingerprint(tc) != tc_fp:
                                if tv_relative:
                                    shutil.rmtree(cache.root / tv_relative, ignore_errors=True)
                                raise ValueError("checker fingerprint changed before TV publication")
                            verify_real_inputs()
                            cache.record_tv_result(
                                orig_tu_sha256=orig_tu_sha,
                                orig_pp_sha256=orig_pp_sha,
                                patched_tu_sha256=patched_tu_sha,
                                patched_pp_sha256=patched_pp_sha,
                                compiler_flags_hash=flags_hash,
                                checker_digest=tc_fp,
                                fp_mode=tv_mode,
                                evidence=evidence,
                                width_bytes=width_bytes,
                                tv_targets=norm_tv_targets,
                                tv_verified=tv_ok,
                                reason=tv_reason,
                                cache_keys=tu_cache_keys,
                                tv_bundle_dir=tv_relative, tv_kinds=tv_kinds,
                            )
                    if tv_ok:
                        iq = f"-iquote{src_path.parent}"
                        pre_ok, pre_err = _precompile_check_tu(
                            patched_src=patched_src,
                            src_path=src_path,
                            compiler_cmd=norm_c_cmd,
                            source_name=source_name,
                            probe_obj=tmp / f"precheck_{arg_idx}.o",
                        )
                        if pre_ok:
                            if driver_differs_from_tc:
                                assert eff_driver is not None
                                overlay_checks[arg_idx] = (driver_tok, ir_flags_cmp)
                            if validate_tu:
                                assert orig_pp_sha and patched_pp_sha
                                approved_pp[arg_idx] = (src_path, patched_src, norm_c_cmd, orig_pp_sha, patched_pp_sha)
                            overlays[arg_idx] = {
                                "type": "file", "name": os.path.abspath(compiler_cmd[arg_idx]),
                                "external-contents": str(patched_src),
                            }
                            if iq not in extra_iquotes:
                                extra_iquotes.append(iq)
                        else:
                            # Pre-compile failed (e.g. missing `-march` for target CPU intrinsics):
                            # revert to original source so a valid user build is never broken.
                            src_resolved = str(src_path.resolve())
                            pre_reason = pre_err.splitlines()[0][:180] if pre_err else "precompile_check_failed"
                            decisions = [
                                replace(d, status="compile_fallback_reverted", reason=pre_reason)
                                if (d.source_path == src_resolved and d.status in ("cache_hit_applied", "synthesized_applied"))
                                else d
                                for d in decisions
                            ]
                    else:
                        # Fail closed: downgrade any *_applied decisions for this TU to tv_rejected
                        # so neither build reports nor derived PGS certificates claim unvalidated patches.
                        src_resolved = str(src_path.resolve())
                        decisions = [
                            replace(d, status="tv_rejected", reason=tv_reason)
                            if (d.source_path == src_resolved and d.status in ("cache_hit_applied", "synthesized_applied"))
                            else d
                            for d in decisions
                        ]

            if overlays:
                overlay = tmp / "sources.yaml"
                overlay.write_text(json.dumps({
                    "version": 0, "use-external-names": False, "roots": list(overlays.values()),
                }), encoding="utf-8")
                overlay_flags = ["-ivfsoverlay", str(overlay)]
                patched_indices = set(overlays)
                changed_paths = {Path(item["name"]).resolve() for item in overlays.values()}
                all_sources, shared_pp_flags = _collect_sibling_sources_and_flags(compiler_cmd, driver_idx)
                real_cmd = with_overlay(overlay_flags)
                dependencies = set(check_outputs(real_cmd))
                real_scans.append((real_cmd, dependencies))
                if any(path.absolute() not in frozen for path in dependencies):
                    raise ValueError("new dependency after TV")
                patched_dependencies.update(path.resolve() for path in dependencies)
                verified_hashes.update(snapshot_inputs([overlay]))
                overlay_flags = [*frozen_flags, *overlay_flags]
                if set(check_outputs(with_overlay(overlay_flags))) != dependencies:
                    raise ValueError("dependency set changed during final snapshot")
                verify_real_inputs()
                # Preserve sibling diagnostics before checking the patched inputs.
                all_sources.sort(key=lambda item: item[0] in patched_indices)
                conflict = None
                mode = "iquote_sibling_check"
                reason = "iquote_changed_sibling_tu_resolution"
                for idx, s_path, s_lang in all_sources:
                    if driver_path is None:
                        conflict = s_path
                        break
                    args = (compiler_cmd[driver_idx], compiler_cmd[idx], s_lang, shared_pp_flags)
                    baseline = []
                    if idx in patched_indices:
                        single = tmp / f"single_{idx}.yaml"
                        single.write_text(json.dumps({
                            "version": 0, "use-external-names": False, "roots": [overlays[idx]],
                        }))
                        baseline = ["-ivfsoverlay", str(single)]
                    before = _sibling_tu_preprocess_hash(*args, baseline)
                    # Retain the legacy ambiguity diagnostic without modifying the build.
                    if idx not in patched_indices and before != _sibling_tu_preprocess_hash(*args, extra_iquotes):
                        conflict = s_path
                        break
                    after = _sibling_tu_preprocess_hash(
                        *args, overlay_flags,
                        reject_includes=changed_paths if idx in patched_indices else None,
                    )
                    if before is None or before != after:
                        conflict = s_path
                        if idx in patched_indices:
                            mode = "overlay_patched_check"
                            reason = "overlay_changed_patched_tu_resolution"
                        else:
                            mode = "overlay_sibling_check"
                            reason = "overlay_changed_sibling_tu_resolution"
                        break
                if conflict is None:
                    for idx, (driver, ir_flags) in overlay_checks.items():
                        flags = [*overlay_flags, *ir_flags]
                        real = _driver_preprocess_hashes(driver, compiler_cmd[idx], flags)
                        if real is None or real != _driver_preprocess_hashes(tc.clang, compiler_cmd[idx], flags):
                            conflict = Path(compiler_cmd[idx])
                            mode = "driver_preprocess_check"
                            reason = "driver_preprocess_mismatch_with_tv_clang"
                            break
                if conflict is None:
                    for idx, (src, patched, cmd, original_hash, patched_hash) in approved_pp.items():
                        sources = {src, patched}
                        original = _tv_preprocessed_sha256(
                            src, cmd, tc, source_paths=sources, source_name=compiler_cmd[idx], include_orig_iquote=False, overlay=frozen_flags,
                        )
                        final = _tv_preprocessed_sha256(
                            patched, cmd, tc, source_paths=sources, source_name=compiler_cmd[idx],
                            include_orig_iquote=False, overlay=overlay_flags,
                        )
                        if original != original_hash or final != patched_hash:
                            conflict = src
                            mode = "final_preprocess_check"
                            reason = "preprocessing_changed_after_tv"
                            break
                if conflict is not None:
                    tv_reports.append({
                        "schema": "popt-tv-report-v1",
                        "verified": False,
                        "mode": mode,
                        "error": reason,
                        "source_path" if mode in ("driver_preprocess_check", "final_preprocess_check") else "sibling_path": str(conflict),
                    })
                    decisions = [
                        replace(d, status="tv_rejected", reason=reason)
                        if d.status in ("cache_hit_applied", "synthesized_applied")
                        else d
                        for d in decisions
                    ]
                else:
                    ins_pos = driver_idx + 1
                    if _toolchain_fingerprint(tc) != tc_fp:
                        raise ValueError("checker fingerprint changed before apply")
                    patched_cmd[ins_pos:ins_pos] = overlay_flags

        if explicit_targets and not passthrough_only and safe_to_patch:
            for fn_t, us_t in explicit_targets:
                if (fn_t, us_t) not in found_explicit_targets:
                    decisions.append(
                        BuildDecision(
                            fn_name=fn_t,
                            use_site=us_t,
                            status="target_fn_not_found",
                            candidate=None,
                            insn_delta=0,
                            bytes_delta=0,
                            bundle_dir=None,
                            source_path=None,
                            reason="target_fn_not_found",
                        )
                    )

    class PatchedCompileFailed(ValueError):
        """The final compiler rejected a patched command."""

    def fallback(exc):
        nonlocal patched_cmd, decisions
        if isinstance(exc, _OutputCollision):
            raise exc
        check_outputs()
        reason = f"optimization skipped: {exc}"
        print(f"pulse-opt: warning: {reason}", file=sys.stderr)
        patched_cmd = list(compiler_cmd)
        if isinstance(exc, PatchedCompileFailed):
            decisions = [
                replace(d, status="compile_fallback_reverted", reason=reason)
                if d.status in ("cache_hit_applied", "synthesized_applied") else d
                for d in decisions
            ]
        else:
            decisions = [BuildDecision("<build>", "none", "optimization_skipped", None, 0, 0, None,
                                       source_path=None, reason=reason)]
        tv_reports.clear()
        verified_pal_contracts.clear()

    modes = _driver_options(compiler_cmd[driver_idx + 1:])
    explicit = next((f[2:] for f in reversed(modes) if f.startswith("-o")), None)

    def compile_command(command, dep_stream=None):
        # Execute the wrapped user compiler command without arbitrary short timeout
        if passthrough_io:
            c_proc = subprocess.run(command, stdout=dep_stream, check=False)
            c_rc = c_proc.returncode
            c_stderr = ""
        else:
            c_proc = subprocess.run(command, stdout=dep_stream or subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", check=False)
            c_rc = c_proc.returncode
            c_stderr = c_proc.stderr.strip()[:500]
        return c_rc, c_stderr

    with tempfile.TemporaryDirectory(prefix="popt-build-") as tmp_str, ExitStack() as staging:
        cache = None
        try:
            cache = ProofCache(cache_root)
            prepare(Path(tmp_str), cache)
        except (OSError, ValueError) as exc:
            if cache is None and isinstance(exc, ValueError):
                # Explicit symlink policy violations remain configuration errors.
                raise
            fallback(exc)

        if patched_cmd != compiler_cmd:
            for idx, expected in pal_hashes.items():
                source = compiler_cmd[idx]
                if _preprocessed_source_hash(Path(source).resolve(), include_dirs, pp_flags, tv_tc,
                                             source_name=source) != expected:
                    raise ValueError(f"PAL preprocessed_sha256 changed before apply: {source}")
            try:
                verify_snapshot()
            except (OSError, ValueError) as exc:
                fallback(exc)

        if patched_cmd == compiler_cmd:
            c_rc, c_stderr = compile_command(compiler_cmd)
        else:
            try:
                expected = real_scans[-1][1]
                depfile = Path(tmp_str) / "final.d"
                dep_mode = next((f for f in reversed(modes) if f in ("-MD", "-MMD")), None)
                mf = next((f[3:] for f in reversed(modes) if f.startswith("-MF")), None)
                if dep_mode and total_source_inputs != 1:
                    raise ValueError("cannot verify shared multi-source depfile")
                source = Path(compiler_cmd[c_indices[0][0]])
                implicit = source.with_suffix(_implicit_suffix(modes)).name if has_compile_only or "-S" in modes else "a.out"
                output = Path(explicit or implicit)
                dep_output = Path(mf) if mf else Path(explicit or source.name).with_suffix(".d")

                def stage(destination):
                    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
                        raise ValueError("cannot stage special output")
                    directory = staging.enter_context(tempfile.TemporaryDirectory(
                        prefix=".popt-", dir=destination.parent))
                    return Path(directory) / destination.name

                staged = stage(output)
                user_dep = stage(dep_output) if dep_mode else None
                if dep_mode == "-MD":
                    depfile = user_dep
                command = patched_cmd[:driver_idx + 1]
                tail = []
                tokens = iter(patched_cmd[driver_idx + 1:])
                for token in tokens:
                    if token == "--":
                        tail = [token, *tokens]
                        break
                    if token in ("-o", "-MF"):
                        next(tokens, None)
                    elif token not in ("-MD", "-MMD") and not token.startswith(("-o", "-MF")):
                        command.append(token)
                        if token in _FLAGS_WITH_ARG or token in ("-L", "-l"):
                            command.append(next(tokens, ""))
                if dep_mode and not any(t.startswith(("-MT", "-MQ")) for t in command):
                    command.extend(["-MQ", str(output) if explicit else source.with_suffix(".o").name])
                # The invocation producing the artifact must always record system headers.
                if dep_mode == "-MMD":
                    assert user_dep is not None
                    rc, err = compile_command([*command, "-MM", "-MF", str(user_dep), *tail])
                    if rc or not user_dep.is_file():
                        raise ValueError(err or "cannot generate user dependencies")
                assert depfile is not None
                command.extend(["-o", str(staged), "-MD", "-MF",
                                "-" if total_source_inputs > 1 else str(depfile), *tail])
                if total_source_inputs > 1:
                    with depfile.open("wb") as stream:
                        c_rc, c_stderr = compile_command(command, stream)
                else:
                    c_rc, c_stderr = compile_command(command)
                if c_rc != 0 and not passthrough_only:
                    raise PatchedCompileFailed(c_stderr or f"patched compiler exited with {c_rc}")
                if not staged.is_file():
                    raise ValueError("missing staged artifact")
                rules = depfile.read_text().replace("\\\n", " ").splitlines()
                actual = set(decode_make_dependencies("\n".join(
                    "popt:" + rule.partition(":")[2] for rule in rules if ":" in rule)))
                if actual != expected:
                    raise ValueError("dependency set changed during final compilation")
                verify_snapshot()
                if user_dep is not None:
                    os.replace(user_dep, dep_output)
                os.replace(staged, output)
            except (OSError, ValueError) as exc:
                fallback(exc)
                c_rc, c_stderr = compile_command(compiler_cmd)

    # Record SHA-256 of the final compiled artifact if determinable and present
    output_artifact_path: Path | None = None
    output_sha256: str | None = None
    if c_rc == 0 and not _PASSTHROUGH_ONLY_FLAGS.intersection(modes):
        if explicit:
            output_artifact_path = Path(explicit)
        if output_artifact_path is None and (has_compile_only or "-S" in modes) and total_source_inputs == 1 and len(c_indices) == 1:
            suffix = _implicit_suffix(modes)
            output_artifact_path = Path(Path(compiler_cmd[c_indices[0][0]]).with_suffix(suffix).name)
        if output_artifact_path is None and not has_compile_only and "-S" not in modes and total_source_inputs:
            output_artifact_path = Path("a.out")
        if output_artifact_path is not None and output_artifact_path.is_file() and not output_artifact_path.is_symlink():
            output_sha256 = hashlib.sha256(output_artifact_path.read_bytes()).hexdigest()

    applied_count = sum(1 for d in decisions if d.status in ("cache_hit_applied", "synthesized_applied"))
    if evidence == "user-asserted":
        if applied_count > 0:
            assumption_notice: str | None = (
                f"PROVED UNDER USER-ASSERTED ASSUMPTION (footprint_mode={fp_mode}, width={width_bytes}B): "
                "callers must guarantee the full fixed-width byte window is readable at every call site"
            )
        else:
            assumption_notice = (
                f"NOT APPLIED (0 patches applied; user-asserted mode requested, "
                f"footprint_mode={fp_mode}, width={width_bytes}B)"
            )
    else:
        assumption_notice = None
    if not validate_tu and applied_count > 0:
        tv_disabled_note = "TU TV disabled (--no-validate-tu)"
        assumption_notice = (
            f"{assumption_notice}; {tv_disabled_note}" if assumption_notice else tv_disabled_note
        )

    elapsed = round(time.monotonic() - start_t, 3)
    report = {
        "schema": REPORT_SCHEMA,
        "cpu": tc.cpu,
        "arch": tc.arch,
        "evidence": evidence,
        "footprint_mode": fp_mode,
        "assumption_notice": assumption_notice,
        "objective": objective,
        "budget_sec": budget_sec,
        "cached_only": cached_only,
        "require_proof": require_proof,
        "validate_tu": validate_tu,
        "tv_verified": (
            None
            if not tv_reports or all(r.get("verified") is None for r in tv_reports)
            else all(bool(r.get("verified")) for r in tv_reports if r.get("verified") is not None)
        ),
        "tv_reports": tv_reports,
        "extended_candidates": extended_candidates,
        "skipped_cpp_inputs": [str(p) for p in cpp_skips],
        "output_artifact": str(output_artifact_path) if output_artifact_path else None,
        "output_sha256": output_sha256,
        "elapsed_sec": elapsed,
        "compiler_rc": c_rc,
        "compiler_stderr": c_stderr,
        "decisions": [
            {
                "source_path": d.source_path,
                "fn_name": d.fn_name,
                "use_site": d.use_site,
                "status": d.status,
                "candidate": d.candidate,
                "insn_delta": d.insn_delta,
                "bytes_delta": d.bytes_delta,
                "bundle_dir": d.bundle_dir,
                "reason": d.reason,
                **({"perf_summary": d.perf_summary} if d.perf_summary else {}),
            }
            for d in decisions
        ],
    }
    if passthrough_io and not passthrough_only:
        for d in decisions:
            if d.reason and d.status in (
                "tv_rejected",
                "no_winner",
                "skipped_cpp",
                "skipped_response_file",
                "skipped_wrapper_env",
                "skipped_non_clang_driver",
                "target_fn_not_found",
                "compile_fallback_reverted",
                "pal_contract_rejected",
                "perf_rejected",
            ):
                print(f"  [pulse-opt] {d.fn_name}: {d.status} ({d.reason})", file=sys.stderr)
    if emit_pgs_derived_cert_path is not None and evidence == "pal-derived" and c_rc == 0 and require_proof:
        check_outputs()
        derived_cert = emit_pgs_derived_cert(emit_pgs_derived_cert_path, verified_pal_contracts, report["decisions"] if validate_tu else [])
        report["pgs_derived_cert"] = str(emit_pgs_derived_cert_path)
        report["pgs_derived_functions"] = len(derived_cert["derived_functions"])
    if report_path is not None:
        check_outputs()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_rep = tempfile.mkstemp(prefix=f".{report_path.name}.", suffix=".tmp", dir=str(report_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
            os.replace(tmp_rep, report_path)
        except BaseException:
            Path(tmp_rep).unlink(missing_ok=True)
            raise

    return c_rc, report


def _literal_definition(src_text: str, fn_name: str) -> tuple[bytes, str] | None:
    if not re.fullmatch(r"[A-Za-z_]\w*", fn_name, re.ASCII):
        return None
    masked = _mask_c_comments_and_strings(src_text)
    if len(re.findall(rf"\b{fn_name}\s*\([^;{{}}]*\)\s*{{", masked)) != 1:
        return None
    match = re.search(
        rf'(?m)^[ \t]*(?:static\s+)?(?:inline\s+)?(?P<signature>int|uint32_t)\s+{fn_name}\s*'
        r'\(\s*const\s+uint8_t\s*\*\s*(?P<param>[A-Za-z_]\w*)\s*\)\s*\{\s*return\s+'
        r'(?P<call>memcmp)\s*\(\s*(?P=param)\s*,\s*"([^"\\\n]{1,32})"\s*,\s*'
        r'([1-9][0-9]?)[uU]?\s*\)\s*==\s*0\s*;\s*\}', src_text)
    if not match or not any(hit["kind"] == "memcmp_literal" and hit["offset"] == match.start("call")
                            for hit in discover_extended_candidates(src_text)):
        return None
    literal = match[4]
    if literal.isascii() and literal.isprintable() and "??" not in literal and len(literal) == int(match[5]):
        return literal.encode("ascii"), src_text[match.start("signature"):match.end()]
    return None


def try_synthesize_const_memcmp_patch(src_text: str, fn_name: str, tc: Toolchain, work_dir: Path,
                                     timeout: int = 20) -> dict | None:
    """Prove specialization against the scalar reference. Actual source still requires TV."""
    from .partial_eval import prove_const_memcmp

    deadline = time.monotonic() + timeout
    definition = _literal_definition(src_text, fn_name)
    if not definition or time.monotonic() >= deadline:
        return None
    pattern, function = definition
    try:
        result = prove_const_memcmp(pattern, tc, work_dir, fn_name="pulse_opt_cand", cpu=tc.cpu)
        if time.monotonic() >= deadline or result["verified"] is not True or not Path(result["bundle_dir"]).is_dir():
            return None
        from .guarded_opt import _measure_fn_cost

        reference = "#include <stdint.h>\n#include <string.h>\n" + function
        baseline = _measure_fn_cost(reference, fn_name, tc, Path(result["bundle_dir"]).parent, "literal")
        if time.monotonic() >= deadline:
            return None
        candidate_cost = result["candidate_cost"]
        result = dict(result, literal_cost=baseline, c_code=_literal_candidate_code(pattern, tc))
        costs = [(baseline[key], candidate_cost[key])
                 for key in ("insn_count", "code_bytes")]
        if all(0 < new <= old for old, new in costs) and any(new < old for old, new in costs):
            return result
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return None
    return None


_WINDOW_FN = re.compile(
    r"\b(?P<ret>uint32_t|int|bool)\s+(?P<name>[A-Za-z_]\w*)\s*\("
    r"\s*const\s+uint(?P<bits>8|32)_t\s*\*\s*(?P<a>[A-Za-z_]\w*)"
    r"(?:\s*,\s*const\s+uint8_t\s*\*\s*(?P<b>[A-Za-z_]\w*))?\s*\)\s*\{", re.ASCII)
_WINDOW_HEADERS = "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <string.h>\n"


def _brace_end(masked, start):
    depth = 1
    for tok in re.compile("[{}]").finditer(masked, start):
        depth += 1 if tok[0] == "{" else -1
        if not depth:
            return tok.end()
    return None


_SCALAR_FN = re.compile(
    r"\b(?:uint32_t|int|unsigned|bool)\s+(?P<name>[A-Za-z_]\w*)\s*\("
    r"\s*(?:(?:uint32_t|int|unsigned|uint8_t)\s+\w+"
    r"(?:\s*,\s*(?:uint32_t|int|unsigned|uint8_t)\s+\w+)*|void)?\s*\)\s*\{", re.ASCII)


def _window_functions(src, pattern=_WINDOW_FN):
    masked = _mask_c_comments_and_strings(src)
    for m in pattern.finditer(masked):
        end = _brace_end(masked, m.end())
        if end is None or (pattern is _WINDOW_FN and m["b"] and m["bits"] != "8"):
            continue
        body = masked[m.end():end]
        # Compile only isolated definitions. No directives, persistent state,
        # inline assembly, arbitrary calls or C++ expressions.
        if re.search(r'[#\\"]|%:|\?\?|::|->|\[\[|\b(?:static|extern|volatile|asm|class|template|try|throw|new|delete|auto|using|namespace|this|struct|union|goto)\b', body):
            continue
        if any(word not in ("if", "for", "while", "return", "sizeof", "memcmp",
                            "__builtin_memcmp", "__builtin_popcount")
               for word in re.findall(r"\b(\w+)\s*\(", body)):
            continue
        if re.search(r"\b__(?!builtin_(?:memcmp|popcount)\b)", body):
            continue
        definition = src[m.start():end]
        if re.search(r"\\\r?\n|\?\?|%:|#", definition) or re.search(r"\*\s*\)", body):
            continue
        yield m, definition


def _isolated_c_subset(flags, definition, match):
    """Resolve parenthesized calls and casts before recommending a C++ definition."""
    symbol = "popt_isolated_kernel"
    start = match.start("name") - match.start()
    source = definition[:start] + symbol + definition[start + len(match["name"]):]
    check = subprocess.run([*flags, "-std=c11", "-pedantic-errors", "-Werror=cast-qual",
                            "-Werror=int-conversion", "-fsyntax-only", "-Xclang", "-ast-dump=json",
                            "-Xclang", "-ast-dump-filter=" + symbol, "-x", "c", "-"],
                           input=_WINDOW_HEADERS + source + "\n", text=True, capture_output=True, timeout=5)
    if check.returncode:
        return False
    root = json.loads(check.stdout)
    if root.get("kind") != "FunctionDecl" or root.get("name") != symbol:
        return False
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.get("inner", ()))
        if node.get("kind") == "DeclRefExpr":
            decl = node["referencedDecl"]
            if decl["kind"] == "FunctionDecl" and decl["name"] not in (
                    "memcmp", "__builtin_memcmp", "__builtin_popcount"):
                return False
        if node.get("kind") == "CStyleCastExpr":
            typ = node["type"]
            if "*" in typ.get("desugaredQualType", typ["qualType"]):
                return False
    return True


def extract_cpp_extern_c_subset(src_text: str) -> list[dict]:
    """Advisory only. C translation validation cannot certify a C++ TU."""
    masked = _mask_c_comments_and_strings(src_text)
    if re.search(r'\\\r?\n|\?\?|R"|%:|^\s*#(?!\s*include\b)', masked, re.M):
        return []
    blocks = []
    for link in re.finditer(r'\bextern\s+"C"\s*(\{)?', src_text):
        if masked[link.start():link.start()+6] != "extern":
            continue
        if masked[:link.start()].count("{") != masked[:link.start()].count("}"):
            continue
        end = _brace_end(masked, link.end()) if link[1] else link.end()
        if end is not None:
            blocks.append((link.end(), end))
    if not blocks:
        return []
    from .toolchain import load_toolchain
    try:
        flags = load_toolchain().clang_host_flags()
    except (OSError, RuntimeError, ValueError):
        return []
    hits = []
    definitions = [*_window_functions(src_text), *_window_functions(src_text, _SCALAR_FN)]
    for m, definition in sorted(definitions, key=lambda item: item[0].start()):
        if not any(lo <= m.start() <= hi and
                   re.fullmatch(r"(?:\s|;|(?:static|inline)\b)*", masked[lo:m.start()].split("}")[-1])
                   and masked[lo:m.start()].count("{") == masked[lo:m.start()].count("}")
                   for lo, hi in blocks):
            continue
        if len(re.findall(rf'\b{re.escape(m["name"])}\s*\(', masked)) != 1:
            continue
        # Reject undeclared globals, user types, pointer writes and C++-only syntax.
        try:
            safe = _isolated_c_subset(flags, definition, m)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            continue
        if safe:
            hits.append(dict(fn_name=m["name"], offset=m.start(), kind="cpp_extern_c",
                             command="review C-compatible kernel", c_code=definition))
    return hits


def _window_probe(definition, name, tc, width, pair, timeout):
    """Constant-fold concrete calls in Clang without executing source code."""
    src = _WINDOW_HEADERS + "static inline __attribute__((always_inline)) " + definition
    expected = {}
    if pair:
        base = bytes((i * 37 + 65) % 256 for i in range(width))
        samples = [(base, base), (b"A" * width, b"a" * width), (b"@" * width, b"`" * width),
                   (base, base[::-1]), (bytes(width), bytes([255]) * width)]
        for i in range(width):
            samples.append((base, base[:i] + bytes([base[i] ^ 3]) + base[i+1:]))
        for a, b in samples:
            answers = dict(bytes_eq=int(a == b), ascii_ieq=int(a.lower() == b.lower()),
                           first_diff=next((i for i in range(width) if a[i] != b[i]), width),
                           hamming_dist=sum(bin(x ^ y).count("1") for x, y in zip(a, b)),
                           sad_u8=sum(abs(x-y) for x, y in zip(a, b)))
            for key, value in answers.items():
                expected.setdefault(key, []).append(value)
        args = samples
    else:
        distinct = (17, 18, 19, 20)
        rows = [(1, 3, 2, 7), (0xffffffff, 2, 0, 11), (9, 9, 9, 9),
                *(distinct[j:] + distinct[:j] for j in range(4))]
        expected = dict(sum=[sum(r) & 0xffffffff for r in rows], min=list(map(min, rows)), max=list(map(max, rows)))
        args = [(r,) for r in rows]
    for i, row in enumerate(args):
        src += f"\nuint32_t probe_{i}(void) {{\n"
        for j, values in enumerate(row):
            src += f"static const uint{8 if pair else 32}_t p{j}[] = {{" + ",".join(map(str, values)) + "};\n"
        src += f"return {name}(" + ("p0,p1" if pair else "p0") + ");}\n"
    ir = subprocess.run([*tc.clang_host_flags(), "-O3", "-S", "-emit-llvm", "-x", "c", "-", "-o", "-"],
                        input=src, text=True, capture_output=True, check=True, timeout=timeout).stdout
    actual = []
    for i in range(len(args)):
        ret = re.search(rf"define [^\n]*@probe_{i}\([^\n]*\n\s*ret i32 (-?\d+)\s*\}}", ir)
        if not ret:
            return None
        actual.append(int(ret[1]) & 0xffffffff)
    matches = [op for op, values in expected.items() if values == actual]
    return matches[0] if len(matches) == 1 else None


def _window_patch(src_text, fn_name, tc, work_dir, width, timeout, pair):
    from .multibyte_opt import prove_multibyte
    from .two_buf_opt import prove_two_buf_contract

    deadline = time.monotonic() + timeout
    if timeout <= 0 or type(width) is not int or width not in (16, 32):
        return None
    defs = [(m, text) for m, text in _window_functions(src_text) if m["name"] == fn_name]
    if len(defs) != 1:
        return None
    m, text = defs[0]
    if m["ret"] != "uint32_t" or bool(m["b"]) != pair or m["bits"] != ("8" if pair else "32"):
        return None
    try:
        if not _isolated_c_subset(tc.clang_host_flags(), text, m):
            return None
        op = _window_probe(text, fn_name, tc, width, pair, timeout)
        if not op or time.monotonic() >= deadline:
            return None
        if pair:
            result = prove_two_buf_contract(op, width, tc, work_dir, cpu=tc.cpu)
            contracts = result["contracts"]
            if result["all_contracts_verified"] is not True or set(contracts) != {"disjoint", "identical", "overlap_1", "overlap_7"}:
                return None
            proofs = contracts.values()
            result = dict(result, verified=True, bundle_dir=contracts["disjoint"]["bundle_dir"])
        else:
            result = prove_multibyte(op, tc=tc, out_dir=work_dir, cpu=tc.cpu, fn_name="pulse_opt_cand")
            proofs = [result]
        if any(p["verified"] is not True or p["verdict"] != "Equal (checked+replayed)"
               or not Path(p["bundle_dir"]).is_dir() for p in proofs):
            return None
        if time.monotonic() < deadline:
            return dict(result, requires_tu_tv=True)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        pass
    return None


def try_synthesize_two_buf_patch(src_text: str, fn_name: str, tc: Toolchain, work_dir: Path, *,
                                 width_bytes: int = 16, timeout: int = 20) -> dict | None:
    """Only the generated fixed-window contracts are proved. Require TU TV before use."""
    return _window_patch(src_text, fn_name, tc, work_dir, width_bytes, timeout, True)


def try_synthesize_multibyte_patch(src_text: str, fn_name: str, tc: Toolchain, work_dir: Path, *,
                                   timeout: int = 20) -> dict | None:
    """Classify four unsigned words and certify the candidate against its reference."""
    return _window_patch(src_text, fn_name, tc, work_dir, 16, timeout, False)


def _replace_window_body(src, name, code):
    matches = [(m, text) for m, text in _window_functions(src) if m["name"] == name]
    if len(matches) != 1:
        raise ValueError("ambiguous window definition")
    m, text = matches[0]
    inner = _extract_cand_function_body(code, strict_leading=True)
    names = {"a": m["a"], "b": m["b"]} if m["b"] else {"p": m["a"]}
    for param in names.values():
        if param not in names and re.search(rf"\b{param}\b", inner):
            raise ValueError("candidate local shadows parameter")
    body = re.sub(r"\b(?:a|b|p)\b", lambda tok: names.get(tok[0], tok[0]), inner)
    end = m.start() + len(text)
    line = src[:end].count("\n") + 1
    replaced = src[:m.end()] + body + "}\n#line " + str(line) + "\n" + src[end:]
    for header in ("arm_neon.h", "immintrin.h"):
        include = f"#include <{header}>"
        if include in code and include not in _mask_c_comments_and_strings(src):
            pos = _find_safe_include_insert_offset(replaced)
            replaced = replaced[:pos] + include + f"\n#line {src[:pos].count(chr(10))+1}\n" + replaced[pos:]
    return replaced
