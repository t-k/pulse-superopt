"""Drop-in `pulse-opt build` driver with budget control, profile prioritization, and persistent proof cache.

Security & soundness invariants:
- Original user source files are NEVER modified in place; verified patches are applied into
  a private temporary copy with `#line 1 "<orig>"` and `-iquote <orig_dir>` (and explicit
  `-o <stem>.o` when `-c` is used without `-o`) so include resolution, `__FILE__`, and output
  object names match the original compiler invocation.
- Preprocessor flags (`-D`, `-U`, `-I`, `-iquote`, `-include`) are forwarded to proof
  compilation AND bound into the cache key via preprocessed source hash (`clang -E`).
- Every cached entry used under `--require-proof` (default True) is cryptographically bound
  to BOTH the current LHS IR and the cached candidate C IR: the driver derives the bundle
  path strictly from the cache key, replays the bundle solver-free, and verifies that
  `sha256(lhs.ll) == sha256(bundle/a.ll)`, `sha256(rhs.ll) == sha256(bundle/b.ll)`, and
  `manifest.footprint` matches the requested evidence mode.
- `--cached-only` never invokes any SAT solver or synthesizer.
- Cache directory & report output reject symlinks (`O_NOFOLLOW` / ancestor checks) and use
  `fcntl.flock` + atomic replace.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .ast_usesite import patch_use_site_calls_ast
from .bench import _analyze_tsv, render_driver_c
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .g1_synth import CandidateSpec, extract_byte_truth_table, synthesize_candidates
from .ir_pipeline import (
    USE_SITE_EXPRESSIONS,
    KernelArtifact,
    compare_artifacts,
    compile_kernel,
    validate_c_identifier,
)
from .k2_store import pareto_frontier
from .pal_contract import PalContract, PalContractError, load_pal_contract
from .pgs_bridge import emit_pgs_derived_cert
from .toolchain import Toolchain
from .tv_validate import validate_tu_patch

CACHE_SCHEMA = "popt-proof-cache-v1"
REPORT_SCHEMA = "popt-build-report-v1"

# Compiler flags that consume the next argv token (so a following `.c` filename is NOT a source input)
_FLAGS_WITH_ARG = frozenset({
    "-o", "-I", "-iquote", "-isystem", "-idirafter", "-include", "-imacros",
    "-D", "-U", "-target", "-isysroot", "-MF", "-MT", "-MQ", "-x", "-Xclang", "-mllvm",
})
_PASSTHROUGH_ONLY_FLAGS = frozenset({"-E", "-M", "-MM", "-fsyntax-only"})
_SEMANTIC_FLAGS = frozenset({
    "-funsigned-char",
    "-fsigned-char",
    "-fwrapv",
    "-fno-wrapv",
    "-fstrict-aliasing",
    "-fno-strict-aliasing",
    "-fshort-enums",
    "-fshort-wchar",
})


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


def _mask_c_comments_and_strings(src: str) -> str:
    """Replace C comments and string/char literal bodies with spaces (preserving exact indices)."""
    out = list(src)
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            if i + 1 < n:
                out[i] = " "
                out[i + 1] = " "
                i += 2
            else:
                break
        elif ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif src[i] == quote:
                    i += 1
                    break
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
        else:
            i += 1
    return "".join(out)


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
    r"\b(?:__INCLUDE_LEVEL__|__FILE__|__LINE__|__COUNTER__|__BASE_FILE__|__DATE__|__TIME__|__TIMESTAMP__)\b"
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
    extra_iquote: str,
    probe_obj: Path,
) -> tuple[bool, str]:
    """Compile `patched_src` with the user's compilation flags to ensure patching never breaks a valid build."""
    check_cmd: list[str] = [compiler_cmd[0], extra_iquote]
    i = 1
    skip_next = False
    while i < len(compiler_cmd):
        tok = compiler_cmd[i]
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
            if i + 1 < len(compiler_cmd):
                check_cmd.append(compiler_cmd[i + 1])
                i += 2
                continue
        if not tok.startswith("-") and tok.endswith((".c", ".cc", ".cpp", ".cxx", ".o", ".a", ".so", ".dylib", ".s", ".S")):
            i += 1
            continue
        check_cmd.append(tok)
        i += 1
    check_cmd.extend(["-Wno-unused-command-line-argument", "-c", str(patched_src), "-o", str(probe_obj)])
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

    cand_inner = _extract_cand_function_body(new_body_fn_c)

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
) -> tuple[bool, str]:
    """Run an ABBA/BAAB hardware confirmation gate; fail closed on cross-arch, regression, or INCONCLUSIVE."""
    host_arch = "x86_64" if os.uname().machine.lower() in ("x86_64", "amd64") else "aarch64"
    if tc.arch != host_arch:
        return False, "perf_cross_arch_unavailable"
    safe_byte = next((b for b in range(0x41, 0x7F) if b not in hit_set), 0x41)
    hit_byte = next(iter(sorted(hit_set)), 0x80)
    if use_site in ("eq16", "eq0"):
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
            kind="any_true",
            fill_hit_block=0,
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
        + list(extra_flags or [])
        + ["-D_GNU_SOURCE", *inc_flags, "-include", str(src_shadow), "-include", str(cand_h), str(drv_c), "-o", str(drv_bin)]
    )
    c_res = _run_bounded(cmd, timeout=20)
    if c_res.timed_out or c_res.returncode != 0:
        return False, "perf_compile_failed"
    r_res = _run_bounded([str(drv_bin), "--len", "2048", "--blocks", "15", "--seed", "1337"], timeout=20)
    if r_res.timed_out or r_res.returncode != 0:
        return False, f"perf_run_failed(rc={r_res.returncode})"
    stats = _analyze_tsv(r_res.stdout, seed=1337)
    status = stats.get("status", "INCONCLUSIVE")
    ci_lo = float(stats.get("ci95_lo_pct", -100.0))
    ci_hi = float(stats.get("ci95_hi_pct", -100.0))
    if perf_policy == "win":
        if status != "WIN" or ci_lo <= 0.0:
            return False, f"perf_rejected({status}, ci95=[{ci_lo:+.2f}%, {ci_hi:+.2f}%])"
    elif perf_policy == "non-inferior":
        if status == "INCONCLUSIVE" or ci_lo < -1.0:
            return False, f"perf_rejected({status}, ci95=[{ci_lo:+.2f}%, {ci_hi:+.2f}%])"
    else:
        if status == "INCONCLUSIVE" or ci_hi < 0.0:
            return False, f"perf_rejected({status}, ci95_hi={ci_hi:+.2f}%)"
    return True, f"{status}({stats.get('speedup_pct', 0.0):+.2f}%)"


def _toolchain_fingerprint(tc: Toolchain) -> str:
    h = hashlib.sha256()
    h.update(f"{tc.cpu}:{tc.arch}:{tc.clang}".encode("utf-8"))
    for rel in ("build/pequiv", "build/pair-checker"):
        p = tc.pulse_equiv_root / rel
        if p.is_file():
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def _open_nofollow(path: Path, flags: int, mode: int = 0o600) -> int:
    return os.open(str(path), flags | os.O_NOFOLLOW | os.O_CLOEXEC, mode)


class ProofCache:
    """Persistent, flock-protected, symlink-safe proof cache storing verified candidate C + pequiv bundles."""

    def __init__(self, cache_dir: Path) -> None:
        _check_no_symlinks_in_path(cache_dir)
        self.root = cache_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.lock_path = self.root / ".lock"
        self.bundles_dir = self.root / "bundles"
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
    ) -> str:
        raw = f"{pp_sha256}|{fn_name}|{use_site}|{cpu}|{objective}|{evidence}|{tc_fp}|{width_bytes}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def bundle_path_for_key(self, key: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{24}", key):
            raise ValueError(f"invalid cache key: {key!r}")
        return self.bundles_dir / key

    def _read_index_unlocked(self) -> dict:
        if not self.index_path.exists():
            return {"schema": CACHE_SCHEMA, "entries": {}}
        fd = _open_nofollow(self.index_path, os.O_RDONLY)
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or data.get("schema") != CACHE_SCHEMA or not isinstance(data.get("entries"), dict):
            raise ValueError("corrupted proof cache index")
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
        fd = _open_nofollow(self.lock_path, os.O_CREAT | os.O_RDWR)
        with os.fdopen(fd, "r+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            try:
                idx = self._read_index_unlocked()
                entry = idx["entries"].get(key)
                return dict(entry) if isinstance(entry, dict) else None
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def store(self, key: str, entry: dict, staged_bundle: Path) -> Path:
        target_bundle = self.bundle_path_for_key(key)
        fd = _open_nofollow(self.lock_path, os.O_CREAT | os.O_RDWR)
        with os.fdopen(fd, "r+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                published = publish_bundle_dir(staged_bundle, target_bundle, force=True)
                idx = self._read_index_unlocked()
                stored = dict(entry)
                stored["cache_key"] = key
                idx["entries"][key] = stored
                self._write_index_unlocked(idx)
                return published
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


def _replay_and_bind_bundle(
    bundle_dir: Path,
    lhs_ll_path: Path,
    rhs_ll_path: Path,
    expected_fp_mode: str,
    tc: Toolchain,
    timeout: int = 15,
) -> bool:
    """Replay bundle solver-free AND cryptographically bind (lhs.ll, rhs.ll, footprint) to bundle."""
    if not bundle_dir.is_dir() or bundle_dir.is_symlink():
        return False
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
        if manifest.get("footprint") != expected_fp_mode:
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
    status: str  # "cache_hit_applied", "synthesized_applied", "verified_not_patched", "cache_miss_skipped", "budget_exhausted", "no_winner"
    candidate: str | None
    insn_delta: int
    bytes_delta: int
    bundle_dir: str | None
    source_path: str | None = None


def _prove_and_stage_candidate(
    lhs_art: KernelArtifact,
    rhs_art: KernelArtifact,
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
            and _replay_and_bind_bundle(staged_bundle, Path(lhs_art.ll_path), Path(rhs_art.ll_path), fp_mode, tc)
        ):
            return True, "Equal (checked+replayed)"
        return False, "replay failed"
    return False, out.splitlines()[-1] if out else f"exit={p_res.returncode}"


def _parse_compiler_argv(compiler_cmd: list[str]) -> tuple[list[tuple[int, Path]], list[Path], list[str], bool, bool, bool]:
    """Extract C source inputs, include dirs, preprocessor flags, passthrough flag, -c flag, and -o presence."""
    c_indices: list[tuple[int, Path]] = []
    include_dirs: list[Path] = []
    pp_flags: list[str] = []
    passthrough_only = False
    has_compile_only = False
    has_output_flag = False

    i = 1
    while i < len(compiler_cmd):
        tok = compiler_cmd[i]
        if tok in _PASSTHROUGH_ONLY_FLAGS:
            passthrough_only = True
            i += 1
            continue
        if tok == "-c":
            has_compile_only = True
            i += 1
            continue
        if tok == "-o":
            has_output_flag = True
            i += 2
            continue
        if tok.startswith("-o") and len(tok) > 2:
            has_output_flag = True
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
        if tok in ("-D", "-U", "-include") and i + 1 < len(compiler_cmd):
            pp_flags.extend([tok, compiler_cmd[i + 1]])
            i += 2
            continue
        if tok.startswith(("-D", "-U")) and len(tok) > 2:
            pp_flags.append(tok)
            i += 1
            continue
        if tok in _SEMANTIC_FLAGS or tok.startswith("-std="):
            pp_flags.append(tok)
            i += 1
            continue
        if tok in _FLAGS_WITH_ARG and i + 1 < len(compiler_cmd):
            i += 2
            continue
        if not tok.startswith("-") and tok.endswith(".c"):
            p = Path(tok)
            if p.is_file():
                c_indices.append((i, p.resolve()))
        i += 1

    return c_indices, include_dirs, pp_flags, passthrough_only, has_compile_only, has_output_flag


def _preprocessed_source_hash(src_path: Path, include_dirs: list[Path], pp_flags: list[str], tc: Toolchain) -> str:
    """Hash the preprocessed translation unit + semantic flags (binds headers, `-D`/`-U`, `-funsigned-char`, `-std=...`)."""
    cmd = [str(tc.clang)]
    if tc.sdk_path:
        cmd.extend(["-isysroot", tc.sdk_path])
    cmd.extend([f"-I{src_path.parent}"] + [f"-I{d}" for d in include_dirs] + pp_flags + ["-E", "-P", str(src_path)])
    res = _run_bounded(cmd, timeout=15)
    if res.returncode == 0 and not res.timed_out:
        h = hashlib.sha256(res.stdout.encode("utf-8"))
        h.update(b"\0flags\0" + "\0".join(pp_flags).encode("utf-8"))
        return h.hexdigest()
    # Fallback to raw source + pp_flags hash
    h = hashlib.sha256(src_path.read_bytes())
    h.update(b"\0flags\0" + "\0".join(pp_flags).encode("utf-8"))
    return h.hexdigest()


def run_build_driver(
    compiler_cmd: list[str],
    tc: Toolchain,
    *,
    budget_sec: float = 10.0,
    cached_only: bool = False,
    require_proof: bool = True,
    require_perf: bool = False,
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
    passthrough_io: bool = True,
) -> tuple[int, dict]:
    """Run drop-in verified superoptimization build wrapping `compiler_cmd`."""
    if not compiler_cmd:
        raise ValueError("compiler command cannot be empty")
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    if emit_pgs_derived_cert_path is not None:
        _check_no_symlinks_in_path(emit_pgs_derived_cert_path)
    if report_path is not None:
        _check_no_symlinks_in_path(report_path)

    weights = parse_profile(profile_path) if profile_path else {}
    cache = ProofCache(cache_dir or (Path.cwd() / ".pulse-opt-cache"))
    tc_fp = _toolchain_fingerprint(tc)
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

    c_indices, include_dirs, pp_flags, passthrough_only, has_compile_only, has_output_flag = _parse_compiler_argv(compiler_cmd)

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
    tv_reports: list[dict] = []
    patched_cmd = list(compiler_cmd)

    with tempfile.TemporaryDirectory(prefix="popt-build-") as tmp_str:
        tmp = Path(tmp_str)
        extra_iquotes: list[str] = []
        # Refuse multi-directory patching or multi-TU `-c` without `-o` to preserve exact header search order & output `.o` names
        distinct_src_dirs = {p.parent.resolve() for _, p in c_indices}
        safe_to_patch = (not passthrough_only) and len(distinct_src_dirs) <= 1 and not (has_compile_only and not has_output_flag and len(c_indices) > 1)
        if safe_to_patch:
            for arg_idx, src_path in c_indices:
                src_text = src_path.read_text(encoding="utf-8")
                pp_sha = _preprocessed_source_hash(src_path, include_dirs, pp_flags, tc)
                if explicit_targets:
                    targets = list(explicit_targets)
                else:
                    targets = [(fn, "none") for fn in discover_ptr16_functions(src_text)]
                targets.sort(key=lambda t: weights.get(t[0], 0.0), reverse=True)

                cur_text = src_text
                modified = False
                patched_body_fns: list[str] = []
                patched_caller_fns: list[str] = []
                patched_use_site_unverified_callers: list[str] = []
                eff_includes = [src_path.parent] + include_dirs

                for fn_name, use_site in targets:
                    if evidence == "pal-derived" and pgs_cert is not None:
                        try:
                            contract = load_pal_contract(
                                cert_path=pgs_cert,
                                source_path=src_path,
                                fn_name=fn_name,
                                required_window_bytes=width_bytes,
                                key_file=pgs_key_file,
                            )
                            verified_pal_contracts[(str(src_path.resolve()), fn_name)] = contract
                        except PalContractError:
                            decisions.append(BuildDecision(fn_name, use_site, "pal_contract_rejected", None, 0, 0, None))
                            continue

                    fn_tmp = tmp / f"work_{arg_idx}_{fn_name}"
                    fn_tmp.mkdir(parents=True, exist_ok=True)
                    shadow_src = re.sub(
                        rf"(static\s+(?:inline\s+)?)(?=(?:int|uint32_t|bool)\s+{re.escape(fn_name)}\s*\()",
                        r"static __attribute__((always_inline)) inline ",
                        src_text,
                        count=1,
                    )
                    src_shadow = fn_tmp / f"shadow_{src_path.name}"
                    escaped_orig_s = str(src_path).replace("\\", "\\\\").replace('"', '\\"')
                    src_shadow.write_text(
                        f'#define main _popt_shadowed_main\n#line 1 "{escaped_orig_s}"\n' + shadow_src + "\n#undef main\n",
                        encoding="utf-8",
                    )

                    cache_key = cache.make_key(pp_sha, fn_name, use_site, tc.cpu, objective, evidence, tc_fp, width_bytes)
                    cached = cache.lookup(cache_key)
                    if cached is not None:
                        b_dir = cache.bundle_path_for_key(cache_key)
                        cached_c = str(cached.get("c_code", ""))
                        proof_ok = _validate_cached_c_code(cached_c)
                        if proof_ok and require_proof:
                            try:
                                lhs_art = compile_kernel(
                                    source_path=src_shadow,
                                    fn_name=fn_name,
                                    use_site=use_site,
                                    out_dir=fn_tmp / "cache_lhs",
                                    toolchain=tc,
                                    include_dirs=eff_includes,
                                    wrapper_sym="pulse_opt_target",
                                    extra_flags=pp_flags,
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
                                    )
                                )
                            except Exception:
                                proof_ok = False
                        if proof_ok:
                            if require_perf and not cached.get("perf_verified"):
                                cached_hit_set = (
                                    set(int(b) for b in cached["hit_set"])
                                    if isinstance(cached.get("hit_set"), list) and cached["hit_set"]
                                    else {0x80}
                                )
                                p_ok, _p_note = _quick_perf_gate(
                                    src_shadow,
                                    fn_name,
                                    use_site,
                                    str(cached.get("c_code", "")),
                                    cached_hit_set,
                                    width_bytes,
                                    eff_includes,
                                    tc,
                                    fn_tmp,
                                    extra_flags=pp_flags,
                                    perf_policy=perf_policy,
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
                                        )
                                    )
                                    continue
                            try:
                                if use_site == "none":
                                    cur_text = _replace_c_function_body(cur_text, fn_name, cached["c_code"])
                                    patched_body_fns.append(fn_name)
                                else:
                                    ast_src = fn_tmp / f"ast_cur_{src_path.name}"
                                    ast_src.write_text(cur_text, encoding="utf-8")
                                    ast_res = patch_use_site_calls_ast(
                                        ast_src, cur_text, fn_name, use_site, cached["c_code"], eff_includes, pp_flags, tc
                                    )
                                    if ast_res is not None:
                                        cur_text, callers = ast_res
                                        for cfn in callers:
                                            if cfn not in patched_caller_fns:
                                                patched_caller_fns.append(cfn)
                                    else:
                                        cur_text = _patch_use_site_calls(cur_text, fn_name, use_site, cached["c_code"])
                                        patched_use_site_unverified_callers.append(f"{fn_name}:{use_site}")
                                modified = True
                                status = "cache_hit_applied"
                            except ValueError:
                                status = "verified_not_patched"
                            decisions.append(
                                BuildDecision(
                                    fn_name=fn_name,
                                    use_site=use_site,
                                    status=status,
                                    candidate=cached["candidate"],
                                    insn_delta=int(cached["insn_delta"]),
                                    bytes_delta=int(cached["bytes_delta"]),
                                    bundle_dir=str(b_dir),
                                    source_path=str(src_path.resolve()),
                                )
                            )
                            continue

                    if cached_only:
                        decisions.append(BuildDecision(fn_name, use_site, "cache_miss_skipped", None, 0, 0, None))
                        continue

                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        decisions.append(BuildDecision(fn_name, use_site, "budget_exhausted", None, 0, 0, None))
                        continue

                    try:
                        lhs_art = compile_kernel(
                            source_path=src_shadow,
                            fn_name=fn_name,
                            use_site=use_site,
                            out_dir=fn_tmp / "lhs",
                            toolchain=tc,
                            include_dirs=eff_includes,
                            wrapper_sym="pulse_opt_target",
                            extra_flags=pp_flags,
                        )
                        kind, hit_set = extract_byte_truth_table(
                            src_shadow,
                            fn_name,
                            use_site,
                            tc,
                            include_dirs=eff_includes,
                            extra_flags=pp_flags,
                            width_bytes=width_bytes,
                        )
                    except Exception:
                        decisions.append(BuildDecision(fn_name, use_site, "no_winner", None, 0, 0, None))
                        continue

                    cands = synthesize_candidates(
                        kind,
                        hit_set,
                        fn_name="pulse_opt_cand",
                        arch=tc.arch,
                        cpu=tc.cpu,
                        width_bytes=width_bytes,
                    )
                    shortlist: list[tuple[CandidateSpec, KernelArtifact, dict]] = []
                    for c_idx, cand in enumerate(cands):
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
                            continue
                        if (
                            cmp["insn_delta"] < 0
                            or cmp["code_bytes_delta"] < 0
                            or cmp["vec_gpr_xfer_delta"] < 0
                            or cmp.get("branch_delta", 0) < 0
                        ):
                            shortlist.append((cand, rhs_art, cmp))

                    shortlist.sort(key=lambda x: (x[2]["insn_delta"], x[2]["code_bytes_delta"], x[2]["vec_gpr_xfer_delta"]))

                    verified_rows: list[dict] = []
                    for cand, rhs_art, cmp in shortlist[:4]:
                        rem = deadline - time.monotonic()
                        if rem <= 0.5:
                            break
                        staged = fn_tmp / f"bundle_{cand.name}"
                        ok, _verdict = _prove_and_stage_candidate(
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

                    if not verified_rows:
                        decisions.append(BuildDecision(fn_name, use_site, "no_winner", None, 0, 0, None))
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

                    w_cand: CandidateSpec = win["cand"]
                    w_staged: Path = win["staged"]
                    insn_delta = int(win["comparison"]["insn_delta"])
                    bytes_delta = int(win["comparison"]["code_bytes_delta"])

                    if require_perf:
                        perf_ok, _perf_note = _quick_perf_gate(
                            src_shadow,
                            fn_name,
                            use_site,
                            w_cand.c_code,
                            hit_set,
                            width_bytes,
                            eff_includes,
                            tc,
                            fn_tmp,
                            extra_flags=pp_flags,
                            perf_policy=perf_policy,
                        )
                        if not perf_ok:
                            decisions.append(
                                BuildDecision(fn_name, use_site, "perf_rejected", w_cand.name, insn_delta, bytes_delta, None)
                            )
                            continue

                    published = cache.store(
                        cache_key,
                        {
                            "fn_name": fn_name,
                            "use_site": use_site,
                            "cpu": tc.cpu,
                            "objective": objective,
                            "evidence": evidence,
                            "width_bytes": width_bytes,
                            "hit_set": sorted(hit_set),
                            "perf_verified": bool(require_perf),
                            "candidate": w_cand.name,
                            "c_code": w_cand.c_code,
                            "insn_delta": insn_delta,
                            "bytes_delta": bytes_delta,
                        },
                        w_staged,
                    )
                    try:
                        if use_site == "none":
                            cur_text = _replace_c_function_body(cur_text, fn_name, w_cand.c_code)
                            patched_body_fns.append(fn_name)
                        else:
                            ast_src = fn_tmp / f"ast_cur_s_{src_path.name}"
                            ast_src.write_text(cur_text, encoding="utf-8")
                            ast_res = patch_use_site_calls_ast(
                                ast_src, cur_text, fn_name, use_site, w_cand.c_code, eff_includes, pp_flags, tc
                            )
                            if ast_res is not None:
                                cur_text, callers = ast_res
                                for cfn in callers:
                                    if cfn not in patched_caller_fns:
                                        patched_caller_fns.append(cfn)
                            else:
                                cur_text = _patch_use_site_calls(cur_text, fn_name, use_site, w_cand.c_code)
                                patched_use_site_unverified_callers.append(f"{fn_name}:{use_site}")
                        modified = True
                        status = "synthesized_applied"
                    except ValueError:
                        status = "verified_not_patched"
                    decisions.append(
                        BuildDecision(
                            fn_name=fn_name,
                            use_site=use_site,
                            status=status,
                            candidate=w_cand.name,
                            insn_delta=insn_delta,
                            bytes_delta=bytes_delta,
                            bundle_dir=str(published),
                            source_path=str(src_path.resolve()),
                        )
                    )

                if modified:
                    patched_src = tmp / f"patched_{arg_idx}_{src_path.name}"
                    # Preserve __FILE__ and relative quote-includes from original source directory
                    escaped_orig = str(src_path).replace("\\", "\\\\").replace('"', '\\"')
                    patched_src.write_text(f'#line 1 "{escaped_orig}"\n' + cur_text, encoding="utf-8")
                    tv_ok = True
                    if validate_tu:
                        if cached_only:
                            # `--cached-only` must remain 100% solver-free: it cannot run `prove-pair` TV.
                            # Require `require_proof=True` (so solver-free LRAT replay + `_validate_cached_c_code`
                            # ran for every entry) and fail closed on lexical use-site fallback.
                            # Never falsely report `verified: True` for unexecuted full-TU TV.
                            if (not require_proof) or patched_use_site_unverified_callers:
                                tv_reports.append(
                                    {
                                        "schema": "popt-tv-report-v1",
                                        "verified": False,
                                        "mode": "cached_only_solver_free",
                                        "error": (
                                            "cached_only_without_require_proof_refused"
                                            if not require_proof
                                            else "use_site_tv_missing_ast_callers_fail_closed"
                                        ),
                                        "patched_use_site_fns": list(patched_use_site_unverified_callers),
                                    }
                                )
                                tv_ok = False
                            else:
                                tv_reports.append(
                                    {
                                        "schema": "popt-tv-report-v1",
                                        "verified": None,
                                        "tu_tv_skipped": True,
                                        "mode": "cached_only_replay_only",
                                    }
                                )
                        else:
                            tv_targets = list(dict.fromkeys(patched_body_fns + patched_caller_fns))
                            if patched_use_site_unverified_callers or not tv_targets:
                                # Fail closed if lexical fallback ran without AST caller discovery
                                tv_reports.append(
                                    {
                                        "schema": "popt-tv-report-v1",
                                        "verified": False,
                                        "error": "use_site_tv_missing_ast_callers_fail_closed",
                                        "patched_use_site_fns": list(patched_use_site_unverified_callers),
                                    }
                                )
                                tv_ok = False
                            else:
                                tv_rep = validate_tu_patch(
                                    orig_src=src_path,
                                    patched_src=patched_src,
                                    fn_names=tv_targets,
                                    compiler_cmd=compiler_cmd,
                                    tc=tc,
                                    width_bytes=width_bytes,
                                    fp_mode=fp_mode,
                                )
                                tv_reports.append(tv_rep)
                                tv_ok = bool(tv_rep.get("verified"))
                    if tv_ok:
                        iq = f"-iquote{src_path.parent}"
                        pre_ok, _pre_err = _precompile_check_tu(
                            patched_src=patched_src,
                            src_path=src_path,
                            compiler_cmd=compiler_cmd,
                            extra_iquote=iq,
                            probe_obj=tmp / f"precheck_{arg_idx}.o",
                        )
                        if pre_ok:
                            patched_cmd[arg_idx] = str(patched_src)
                            if iq not in extra_iquotes:
                                extra_iquotes.append(iq)
                            # If `-c` without `-o`, preserve default `<stem>.o` output filename
                            if has_compile_only and not has_output_flag and len(c_indices) == 1:
                                patched_cmd.extend(["-o", f"{src_path.stem}.o"])
                        else:
                            # Pre-compile failed (e.g. missing `-march` for target CPU intrinsics):
                            # revert to original source so a valid user build is never broken.
                            src_resolved = str(src_path.resolve())
                            decisions = [
                                BuildDecision(
                                    fn_name=d.fn_name,
                                    use_site=d.use_site,
                                    status="compile_fallback_reverted",
                                    candidate=d.candidate,
                                    insn_delta=d.insn_delta,
                                    bytes_delta=d.bytes_delta,
                                    bundle_dir=d.bundle_dir,
                                    source_path=d.source_path,
                                )
                                if (d.source_path == src_resolved and d.status in ("cache_hit_applied", "synthesized_applied"))
                                else d
                                for d in decisions
                            ]
                    else:
                        # Fail closed: downgrade any *_applied decisions for this TU to tv_rejected
                        # so neither build reports nor derived PGS certificates claim unvalidated patches.
                        src_resolved = str(src_path.resolve())
                        decisions = [
                            BuildDecision(
                                fn_name=d.fn_name,
                                use_site=d.use_site,
                                status="tv_rejected",
                                candidate=d.candidate,
                                insn_delta=d.insn_delta,
                                bytes_delta=d.bytes_delta,
                                bundle_dir=d.bundle_dir,
                                source_path=d.source_path,
                            )
                            if (d.source_path == src_resolved and d.status in ("cache_hit_applied", "synthesized_applied"))
                            else d
                            for d in decisions
                        ]

            if extra_iquotes:
                patched_cmd[1:1] = extra_iquotes

        # Execute the wrapped user compiler command without arbitrary short timeout
        if passthrough_io:
            c_proc = subprocess.run(patched_cmd, check=False)
            c_rc = c_proc.returncode
            c_stderr = ""
        else:
            c_proc = subprocess.run(patched_cmd, capture_output=True, text=True, check=False)
            c_rc = c_proc.returncode
            c_stderr = c_proc.stderr.strip()[:500]

    # Record SHA-256 of the final compiled artifact if determinable and present
    output_artifact_path: Path | None = None
    output_sha256: str | None = None
    if c_rc == 0:
        for idx_tok, tok in enumerate(patched_cmd):
            if tok == "-o" and idx_tok + 1 < len(patched_cmd):
                output_artifact_path = Path(patched_cmd[idx_tok + 1])
                break
            if tok.startswith("-o") and len(tok) > 2:
                output_artifact_path = Path(tok[2:])
                break
        if output_artifact_path is None and has_compile_only and len(c_indices) == 1:
            output_artifact_path = Path(f"{c_indices[0][1].stem}.o")
        if output_artifact_path is not None and output_artifact_path.is_file() and not output_artifact_path.is_symlink():
            output_sha256 = hashlib.sha256(output_artifact_path.read_bytes()).hexdigest()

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
            }
            for d in decisions
        ],
    }
    if emit_pgs_derived_cert_path is not None and evidence == "pal-derived" and c_rc == 0 and require_proof:
        derived_cert = emit_pgs_derived_cert(emit_pgs_derived_cert_path, verified_pal_contracts, report["decisions"])
        report["pgs_derived_cert"] = str(emit_pgs_derived_cert_path)
        report["pgs_derived_functions"] = len(derived_cert["derived_functions"])
    if report_path is not None:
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
