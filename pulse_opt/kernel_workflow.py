"""PAL-friendly kernel extraction (`extract-kernel`) and multi-backend SIMD emission (`emit-kernel`).

Reduces the manual design and integration friction between PAL-verified C codebases,
`pulse-opt` synthesis, and `PulseEquiv` declarative suites (`pequiv.json`):
  1. `extract_standalone_kernel`: extracts a target C function (and its same-file `static inline`
     helpers), strips PAL contract annotations (`_array`, `_requires`, `_ensures`, `_invariant`,
     `_decreases`), and optionally adds a fixed-width `blk16`/`blk32` scalar wrapper.
  2. `emit_multibackend_kernel`: synthesizes and F* LRAT-proves both ARM64 NEON and x86-64 SSE2/AVX2
     variants in a single command, emits a self-contained `#if NEON / #elif SSE2 / #else scalar`
     header + PAL caller chunk template, and optionally merges the kernel into `pequiv.json`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .build_driver import _mask_c_comments_and_strings
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded
from .g1_synth import CandidateSpec, extract_byte_truth_table, synthesize_candidates
from .ir_pipeline import (
    _generate_wrapper_c,
    compile_kernel,
    validate_c_identifier,
)
from .repo_scan import (
    _FEATURE_TEST_MACRO_NAMES,
    _detect_include_dirs,
    _extract_feature_test_macros,
    _extract_simple_typedefs,
    _find_c_func_body_open,
    _find_matching_brace,
    _find_matching_paren,
    _resolve_typedef_type,
)
from .span_opt import _build_scalar_byte_cond
from .suite_gen import emit_pequiv_suite
from .toolchain import Toolchain, load_toolchain, prove_subprocess_env

EXTRACT_SCHEMA = "popt-extract-kernel-v1"
EMIT_KERNEL_SCHEMA = "popt-emit-kernel-v1"

_PAL_CLAUSE_RE = re.compile(r"\b_(?:requires|ensures|invariant|decreases|assert|assume)\s*\(")
_PAL_QUAL_BEFORE_TYPE_RE = re.compile(
    r"\b(?:_array|_nullable|_out)\s+(?=(?:const|volatile|restrict|__restrict|__restrict__|"
    r"unsigned|signed|struct|enum|void|char|short|int|long|bool|_Bool|size_t|ssize_t|ptrdiff_t|"
    r"u?int(?:8|16|32|64)_t)\b)"
)
_ANY_C_FUNC_HEAD_RE = re.compile(
    r"(?:^|\n)[ \t]*"
    r"(?:[A-Za-z_][A-Za-z0-9_]*(?:\([^()]*(?:\([^()]*\)[^()]*)*\))?\s+){0,10}"
    r"[A-Za-z_][A-Za-z0-9_]*(?:\s*\*+\s*|\s+)"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.MULTILINE,
)
_SKIP_FN_NAMES = frozenset(
    {"if", "for", "while", "switch", "return", "sizeof", "else", "do", "case", "goto", "typedef", "alignof", "_Alignof", "decltype"}
)
_SKIP_LEAD_TOKENS = frozenset({"if", "for", "while", "switch", "return", "else", "do", "case", "goto", "typedef"})
_STD_INCLUDED_HEADERS = frozenset({"<stdbool.h>", "<stddef.h>", "<stdint.h>"})
_PAL_MACRO_NAMES = frozenset({"_requires", "_ensures", "_invariant", "_decreases", "_assert", "_assume", "_array", "_nullable", "_out"})
_FTM_NAME_SET = frozenset(_FEATURE_TEST_MACRO_NAMES)
_CLANG_CACHE: dict[tuple[str | None, str | None, str | None], tuple[str, str | None] | None] = {}


def strip_pal_annotations(c_src: str) -> str:
    """Remove PAL contract clauses (`_requires(...)`, `_ensures(...)`, etc.) and type-position qualifiers (`_array`)."""
    masked = _mask_c_comments_and_strings(c_src)
    replacements: list[tuple[int, int, str]] = []
    pos = 0
    while True:
        m = _PAL_CLAUSE_RE.search(masked, pos)
        if not m:
            break
        open_p = m.end() - 1
        close_p = _find_matching_paren(masked, open_p, max_len=4096)
        if close_p < 0:
            pos = m.end()
            continue
        end_idx = close_p + 1
        # For statement-level _invariant(...); / _assert(...); keep an empty statement `;`
        # so control-flow constructs like `if (x) _assert(y); else f();` stay syntactically valid.
        ws = end_idx
        while ws < len(masked) and masked[ws] in " \t":
            ws += 1
        if ws < len(masked) and masked[ws] == ";":
            replacements.append((m.start(), ws + 1, ";"))
            pos = ws + 1
        else:
            replacements.append((m.start(), end_idx, ""))
            pos = end_idx

    if replacements:
        out_parts: list[str] = []
        cursor = 0
        for s, e, rep in replacements:
            out_parts.append(c_src[cursor:s])
            out_parts.append(rep)
            cursor = e
        out_parts.append(c_src[cursor:])
        cleaned = "".join(out_parts)
    else:
        cleaned = c_src

    # Only strip PAL qualifiers in type position (never variable/parameter identifiers like `int _out`).
    masked2 = _mask_c_comments_and_strings(cleaned)
    qual_spans = [(m.start(), m.end()) for m in _PAL_QUAL_BEFORE_TYPE_RE.finditer(masked2)]
    if qual_spans:
        parts2: list[str] = []
        cursor = 0
        for s, e in qual_spans:
            parts2.append(cleaned[cursor:s])
            cursor = e
        parts2.append(cleaned[cursor:])
        cleaned = "".join(parts2)

    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() + "\n"


def _mask_if0_blocks(masked: str) -> str:
    """Replace lines inside `#if 0` preprocessor blocks with spaces (preserving line offsets).

    Matches only strict `#if 0` (trailing whitespace/comment only) so `#if 0 || 1` is not masked.
    When `#elif` appears at `depth == 1`, restores the `#if 0` header line and unmasks the rest
    of the conditional so the branch structure remains valid.
    """
    lines = masked.splitlines(keepends=True)
    out: list[str] = []
    if0_depth = 0
    if0_start_idx = -1
    if0_header_line = ""
    for ln in lines:
        s = ln.lstrip().rstrip("\r\n")
        if ln.endswith("\r\n"):
            nl = "\r\n"
        elif ln.endswith("\n"):
            nl = "\n"
        else:
            nl = ""
        blank = " " * (len(ln) - len(nl)) + nl
        if if0_depth == 0:
            if re.match(r"^#\s*if\s+0\s*(?://.*|/\*.*\*/\s*)?$", s):
                if0_depth = 1
                if0_start_idx = len(out)
                if0_header_line = ln
                out.append(blank)
            else:
                out.append(ln)
        else:
            if re.match(r"^#\s*if(?:def|ndef)?\b", s):
                if0_depth += 1
            elif re.match(r"^#\s*endif\b", s):
                if0_depth -= 1
            elif if0_depth == 1 and re.match(r"^#\s*elif\b", s):
                if if0_start_idx >= 0:
                    out[if0_start_idx] = if0_header_line
                if0_depth = 0
                if0_start_idx = -1
                if0_header_line = ""
                out.append(ln)
                continue
            elif if0_depth == 1 and re.match(r"^#\s*else\b", s):
                if0_depth = 0
                if0_start_idx = -1
                if0_header_line = ""
            out.append(blank)
    return "".join(out)


def _index_c_functions(raw: str) -> tuple[dict[str, dict], set[str]]:
    """Locate C function definitions in `raw` (skipping `#if 0` blocks), returning `(funcs, duplicates)`."""
    masked = _mask_if0_blocks(_mask_c_comments_and_strings(raw))
    funcs: dict[str, dict] = {}
    duplicates: set[str] = set()
    last_func_end = -1
    for m in _ANY_C_FUNC_HEAD_RE.finditer(masked):
        start = m.start()
        if start < len(raw) and raw[start] == "\n":
            start += 1
        if start < last_func_end:
            continue
        name = m.group(1)
        if name in _SKIP_FN_NAMES:
            continue
        lead_line = masked[start : m.start(1)].lstrip()
        if lead_line.startswith("#"):
            continue
        first_tok_m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", lead_line)
        if first_tok_m and first_tok_m.group(1) in _SKIP_LEAD_TOKENS:
            continue
        open_p = m.end() - 1
        close_p = _find_matching_paren(masked, open_p, max_len=1024)
        if close_p < 0:
            continue
        open_b = _find_c_func_body_open(masked, close_p + 1, max_scan=4096)
        if open_b < 0:
            continue
        close_b = _find_matching_brace(masked, open_b)
        if close_b < 0:
            continue
        last_func_end = close_b + 1
        if name in funcs:
            duplicates.add(name)
        else:
            funcs[name] = {
                "name": name,
                "start": start,
                "end": close_b + 1,
                "ret_header": masked[start : m.start(1)].strip(),
                "params": masked[open_p + 1 : close_p].strip(),
                "body_masked": masked[open_b : close_b + 1],
                "text": raw[start : close_b + 1],
            }
    return funcs, duplicates


def _strip_outer_include_guard(raw: str) -> str:
    """Strip an outer `#ifndef GUARD / #define GUARD ... #endif` wrapper if it spans to EOF.

    Allows leading blank lines and optional `#pragma once` directive(s). Refuses to strip
    when an `#else`/`#elif` exists at the guard level or when non-blank tokens follow `#endif`.
    """
    masked = _mask_c_comments_and_strings(raw)
    lines = raw.splitlines(keepends=True)
    m_lines = masked.splitlines(keepends=True)
    n = len(lines)
    i = 0
    while i < n and (
        not m_lines[i].strip() or re.match(r"^\s*#\s*pragma\s+once\b", m_lines[i])
    ):
        i += 1
    if i >= n:
        return raw
    m_ifndef = re.match(r"^\s*#\s*ifndef\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", m_lines[i])
    if not m_ifndef:
        return raw
    guard = m_ifndef.group(1)
    j = i + 1
    while j < n and not m_lines[j].strip():
        j += 1
    if j >= n or not re.match(rf"^\s*#\s*define\s+{re.escape(guard)}[ \t]*\r?\n?$", m_lines[j]):
        return raw
    # Confirm matching #endif is the last non-blank line in the file (and no top-level #else/#elif).
    depth = 1
    close_idx = -1
    for k in range(i + 1, n):
        s = m_lines[k].lstrip()
        if re.match(r"^#\s*if(?:def|ndef)?\b", s):
            depth += 1
        elif depth == 1 and re.match(r"^#\s*(?:else|elif)\b", s):
            return raw
        elif re.match(r"^#\s*endif\b", s):
            depth -= 1
            if depth == 0:
                close_idx = k
                break
    if close_idx < 0:
        return raw
    if any(m_lines[k].strip() for k in range(close_idx + 1, n)):
        return raw
    return "".join(lines[j + 1 : close_idx])


def _rewrite_quoted_include(line: str, src_resolved: Path, out_path: Path | None) -> str | None:
    """Drop self-includes and rebase relative quoted `#include`s when `out_path` moves directories."""
    m = re.match(r'^(\s*#\s*include\s*")([^"]+)(".*)$', line)
    if not m:
        return line
    inc = m.group(2).strip()
    if inc == src_resolved.name:
        return None
    if out_path is not None and not inc.startswith("/"):
        cand = (src_resolved.parent / inc).resolve()
        if cand.is_file():
            rel = os.path.relpath(cand, out_path.resolve().parent)
            return f"{m.group(1)}{rel}{m.group(3)}"
    return line


def _extract_c_preamble(
    raw: str,
    src_resolved: Path,
    out_path: Path | None,
    *,
    strip_pal: bool,
    target_names: set[str] | None = None,
) -> tuple[str, str]:
    """Extract `(feature_test_macros, preamble)` carrying `#include`, `typedef`, `#define`, `#undef`, `#pragma pack`, and `#pragma push_macro`/`pop_macro` from `raw`.

    Fail-closed scoping:
    - `#include`, feature-test macros, `typedef`, `#define`, `#undef`, `#pragma pack`, and
      `#pragma push_macro`/`pop_macro` at or after the first extracted function start are NOT
      hoisted into the preamble.
    - Any `#include`, `#define`, `#undef`, `#pragma pack`, or `#pragma push_macro`/`pop_macro`
      appearing between extracted functions (`min_fn_start <= offset < max_fn_end`, outside
      extracted function bodies) raises `ValueError`.
    - Any `#include`, `#define`, `#undef`, or `#pragma` inside a NON-target function body
      with `offset < max_fn_end` raises `ValueError`.
    - Any `_Pragma(...)` outside extracted function bodies with `offset < max_fn_end` raises
      `ValueError`.
    - `#pragma pack(push, ...)` / `#pragma pack(pop)` depth is tracked across conditionals;
      unbalanced `pop` or non-zero/ambiguous depth at `min_fn_start` raises `ValueError`.
    - `#undef` and `#pragma push_macro`/`pop_macro` occurring before the first extracted
      function are preserved in order.
    - Outer include-guard stripping requires the matching `#endif` to reach EOF (allowing
      leading `#pragma once`), so value-less feature flags like
      `#ifndef FEATURE / #define FEATURE / #endif` are preserved intact.
    """
    body = _strip_outer_include_guard(raw)
    funcs, _ = _index_c_functions(body)
    fn_ranges = sorted((info["start"], info["end"]) for info in funcs.values())
    target_spans = sorted((funcs[n]["start"], funcs[n]["end"]) for n in (target_names or ()) if n in funcs)
    min_fn_start = target_spans[0][0] if target_spans else None
    max_fn_end = target_spans[-1][1] if target_spans else None

    for n in sorted(target_names or ()):
        if n in funcs and re.search(r"\b_Pragma\s*\(", funcs[n]["ret_header"]):
            raise ValueError(
                f"_Pragma(...) appears immediately before extracted function {n!r} in {src_resolved.name}; "
                "refusing unsafe extraction"
            )

    ftm_source = body[:min_fn_start] if min_fn_start is not None else body
    ftm_list = _extract_feature_test_macros(ftm_source)
    ftm_names = {name for name, _ in ftm_list}
    ftm_block = "".join(
        f"#ifndef {name}\n#define {name}" + (f" {val}" if val else "") + "\n#endif\n"
        for name, val in ftm_list
    )

    def _in_ranges(offset: int, ranges: list[tuple[int, int]]) -> bool:
        for s, e in ranges:
            if s <= offset < e:
                return True
            if s > offset:
                break
        return False

    def _in_target_fn(offset: int) -> bool:
        return _in_ranges(offset, target_spans)

    def _in_any_fn(offset: int) -> bool:
        return _in_ranges(offset, fn_ranges)

    masked = _mask_if0_blocks(_mask_c_comments_and_strings(body))
    # Build line stream preserving offsets, filtering out extracted function bodies and `#if 0`.
    out_items: list[tuple[str, str]] = []  # (kind, text) where kind is 'pp_open'|'pp_mid'|'pp_close'|'decl'
    seen_top_includes: set[str] = set(_STD_INCLUDED_HEADERS)
    cond_stack: list[bool] = []  # tracks whether we're inside a preprocessor conditional
    pack_depth = 0
    pack_direct = False
    pack_ambiguous = False
    pack_checked = False
    cond_pack_stack: list[list] = []  # [entry_state, branch_end_states, has_else]
    push_macro_depths: dict[str, int] = {}
    macro_stack_ambiguous = False
    cond_macro_stack: list[list] = []  # [entry_snapshot, branch_end_snapshots, has_else]

    pos = 0
    n = len(body)
    while pos < n:
        nl = body.find("\n", pos)
        line_end = n if nl < 0 else nl + 1
        line_start = pos
        line = body[line_start:line_end]
        mline = masked[line_start:line_end]
        pos = line_end

        if not pack_checked and min_fn_start is not None and line_start >= min_fn_start:
            pack_checked = True
            if pack_ambiguous or pack_depth != 0 or pack_direct:
                raise ValueError(
                    f"unbalanced or active #pragma pack before extracted function in {src_resolved.name}; "
                    "refusing unsafe extraction"
                )
            if macro_stack_ambiguous or any(v > 0 for v in push_macro_depths.values()):
                raise ValueError(
                    f"unbalanced #pragma push_macro/pop_macro before extracted function in {src_resolved.name}; "
                    "refusing unsafe extraction"
                )

        if _in_target_fn(line_start):
            continue
        stripped = mline.lstrip()
        if not stripped:
            continue

        before_min_start = min_fn_start is None or line_start < min_fn_start
        before_max_end = max_fn_end is None or line_start < max_fn_end
        in_other_fn = _in_any_fn(line_start)

        # Preprocessor directives
        if stripped.startswith("#"):
            # Handle backslash line continuation for `#define` / directives
            full_line = line
            full_mline = mline
            while full_mline.rstrip("\r\n").endswith("\\") and pos < n:
                nl2 = body.find("\n", pos)
                le2 = n if nl2 < 0 else nl2 + 1
                full_line += body[pos:le2]
                full_mline += masked[pos:le2]
                pos = le2

            if before_max_end and re.search(r"\b_Pragma\s*\(", full_mline):
                raise ValueError(
                    f"_Pragma(...) directive appears before/between extracted functions in {src_resolved.name}; "
                    "refusing unsafe extraction"
                )

            if re.match(r"^#\s*if(?:def|ndef)?\b", stripped):
                cond_stack.append(True)
                if before_min_start:
                    cond_pack_stack.append([(pack_depth, pack_direct), [], False])
                    cond_macro_stack.append([frozenset(push_macro_depths.items()), [], False])
                if not in_other_fn:
                    out_items.append(("pp_open", full_line.rstrip("\n") + "\n"))
                continue
            if re.match(r"^#\s*elif\b", stripped):
                if before_min_start and cond_pack_stack:
                    frame = cond_pack_stack[-1]
                    frame[1].append((pack_depth, pack_direct))
                    pack_depth, pack_direct = frame[0]
                if before_min_start and cond_macro_stack:
                    mframe = cond_macro_stack[-1]
                    mframe[1].append(frozenset(push_macro_depths.items()))
                    push_macro_depths = dict(mframe[0])
                if not in_other_fn:
                    out_items.append(("pp_mid", full_line.rstrip("\n") + "\n"))
                continue
            if re.match(r"^#\s*else\b", stripped):
                if before_min_start and cond_pack_stack:
                    frame = cond_pack_stack[-1]
                    frame[1].append((pack_depth, pack_direct))
                    frame[2] = True
                    pack_depth, pack_direct = frame[0]
                if before_min_start and cond_macro_stack:
                    mframe = cond_macro_stack[-1]
                    mframe[1].append(frozenset(push_macro_depths.items()))
                    mframe[2] = True
                    push_macro_depths = dict(mframe[0])
                if not in_other_fn:
                    out_items.append(("pp_mid", full_line.rstrip("\n") + "\n"))
                continue
            if re.match(r"^#\s*endif\b", stripped):
                if cond_stack:
                    cond_stack.pop()
                    if before_min_start and cond_pack_stack:
                        entry_st, ends, has_else = cond_pack_stack.pop()
                        ends.append((pack_depth, pack_direct))
                        if not has_else:
                            ends.append(entry_st)
                        if len(set(ends)) == 1:
                            pack_depth, pack_direct = ends[0]
                        else:
                            pack_ambiguous = True
                    if before_min_start and cond_macro_stack:
                        entry_ms, m_ends, m_has_else = cond_macro_stack.pop()
                        m_ends.append(frozenset(push_macro_depths.items()))
                        if not m_has_else:
                            m_ends.append(entry_ms)
                        if len(set(m_ends)) == 1:
                            push_macro_depths = dict(m_ends[0])
                        else:
                            macro_stack_ambiguous = True
                    if not in_other_fn:
                        out_items.append(("pp_close", full_line.rstrip("\n") + "\n"))
                continue

            if in_other_fn:
                if before_max_end and re.match(r"^#\s*(?:define|undef|include|pragma)\b", stripped):
                    raise ValueError(
                        f"preprocessor directive inside non-target function body in {src_resolved.name}; "
                        "refusing unsafe extraction"
                    )
                continue

            if re.match(r"^#\s*include\b", stripped):
                if not before_min_start:
                    if before_max_end:
                        raise ValueError(
                            f"#include directive appears between extracted functions in {src_resolved.name}; "
                            "refusing unsafe extraction"
                        )
                    continue
                raw_stripped = full_line.lstrip()
                inc_m = re.match(r'^#\s*include\s*([<"][^>"]+[>"])', raw_stripped)
                if inc_m:
                    inc_tok = inc_m.group(1)
                    if not cond_stack and inc_tok in seen_top_includes:
                        continue
                    rewritten = _rewrite_quoted_include(full_line.rstrip("\n"), src_resolved, out_path)
                    if rewritten is None:
                        continue
                    if not cond_stack:
                        seen_top_includes.add(inc_tok)
                    out_items.append(("decl", rewritten + "\n"))
            elif re.match(r"^#\s*pragma\s+pack\b", stripped):
                if not before_min_start:
                    if before_max_end:
                        raise ValueError(
                            f"#pragma pack directive appears between extracted functions in {src_resolved.name}; "
                            "refusing unsafe extraction"
                        )
                    continue
                pm = re.match(r"^#\s*pragma\s+pack\s*\(([^)]*)\)", stripped)
                if pm:
                    p_args = pm.group(1).strip()
                    if not p_args:
                        pack_direct = False
                    elif re.match(r"^push\b", p_args):
                        pack_depth += 1
                    elif re.match(r"^pop\b", p_args):
                        if pack_depth <= 0:
                            raise ValueError(
                                f"unbalanced #pragma pack(pop) before extracted function in {src_resolved.name}; "
                                "refusing unsafe extraction"
                            )
                        pack_depth -= 1
                    elif re.match(r"^show\b", p_args):
                        pass
                    else:
                        pack_direct = True
                else:
                    pack_ambiguous = True
                out_items.append(("decl", full_line.rstrip("\n") + "\n"))
            elif re.match(r"^#\s*pragma\s+(?:push_macro|pop_macro)\b", stripped):
                if not before_min_start:
                    if before_max_end:
                        raise ValueError(
                            f"#pragma push_macro/pop_macro directive appears between extracted functions in {src_resolved.name}; "
                            "refusing unsafe extraction"
                        )
                    continue
                raw_stripped = full_line.lstrip()
                m_push = re.match(r'^#\s*pragma\s+push_macro\s*\(\s*"([^"]+)"\s*\)', raw_stripped)
                m_pop = re.match(r'^#\s*pragma\s+pop_macro\s*\(\s*"([^"]+)"\s*\)', raw_stripped)
                if m_push:
                    mname = m_push.group(1)
                    push_macro_depths[mname] = push_macro_depths.get(mname, 0) + 1
                elif m_pop:
                    mname = m_pop.group(1)
                    cur_d = push_macro_depths.get(mname, 0)
                    if cur_d <= 0:
                        raise ValueError(
                            f"unbalanced #pragma pop_macro({mname!r}) before extracted function in {src_resolved.name}; "
                            "refusing unsafe extraction"
                        )
                    if cur_d == 1:
                        push_macro_depths.pop(mname, None)
                    else:
                        push_macro_depths[mname] = cur_d - 1
                else:
                    macro_stack_ambiguous = True
                out_items.append(("decl", full_line.rstrip("\n") + "\n"))
            elif re.match(r"^#\s*define\b", stripped):
                dm = re.match(r"^#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)", stripped)
                dname = dm.group(1) if dm else None
                if not before_min_start:
                    if before_max_end:
                        raise ValueError(
                            f"macro {dname!r} is defined/redefined between extracted functions in {src_resolved.name}; "
                            "refusing unsafe extraction"
                        )
                    continue
                if dname is not None:
                    if dname in ftm_names and not cond_stack:
                        continue
                    if strip_pal and dname in _PAL_MACRO_NAMES:
                        continue
                out_items.append(("decl", full_line.rstrip("\n") + "\n"))
            elif re.match(r"^#\s*undef\b", stripped):
                um = re.match(r"^#\s*undef\s+([A-Za-z_][A-Za-z0-9_]*)", stripped)
                uname = um.group(1) if um else None
                if not before_min_start:
                    if before_max_end:
                        raise ValueError(
                            f"macro {uname!r} is #undef'd between extracted functions in {src_resolved.name}; "
                            "refusing unsafe extraction"
                        )
                    continue
                if uname is not None and uname in _FTM_NAME_SET:
                    raise ValueError(
                        f"feature-test macro {uname!r} is #undef'd before extracted function in {src_resolved.name}; "
                        "refusing unsafe extraction"
                    )
                if strip_pal and uname in _PAL_MACRO_NAMES:
                    continue
                out_items.append(("decl", full_line.rstrip("\n") + "\n"))
            continue

        if before_max_end and re.search(r"\b_Pragma\s*\(", mline):
            raise ValueError(
                f"_Pragma(...) appears before/between extracted functions in {src_resolved.name}; "
                "refusing unsafe extraction"
            )

        if in_other_fn or not before_min_start:
            continue

        # Top-level (or conditional-wrapped) `typedef ...;` strictly before min_fn_start
        if re.match(r"^typedef\b", stripped):
            stmt_start = line_start
            # Scan forward until matching top-level `;` (respecting `{ ... }` struct/enum typedefs).
            brace_depth = 0
            scan = line_start
            semi_end = -1
            while scan < n:
                ch = masked[scan]
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth = max(0, brace_depth - 1)
                elif ch == ";" and brace_depth == 0:
                    semi_end = scan + 1
                    break
                scan += 1
            if semi_end > stmt_start:
                stmt_text = body[stmt_start:semi_end]
                # Advance line cursor past the end of the typedef statement.
                next_nl = body.find("\n", semi_end - 1)
                pos = n if next_nl < 0 else next_nl + 1
                out_items.append(("decl", stmt_text.rstrip() + "\n"))

    if not pack_checked and (pack_ambiguous or pack_depth != 0 or pack_direct):
        raise ValueError(
            f"unbalanced or active #pragma pack before extracted function in {src_resolved.name}; "
            "refusing unsafe extraction"
        )
    if not pack_checked and (macro_stack_ambiguous or any(v > 0 for v in push_macro_depths.values())):
        raise ValueError(
            f"unbalanced #pragma push_macro/pop_macro before extracted function in {src_resolved.name}; "
            "refusing unsafe extraction"
        )

    # Prune empty `#if ... #else ... #endif` blocks that kept no decls.
    kept: list[tuple[str, str]] = []
    block_stack: list[tuple[int, bool]] = []  # (index in kept, has_decl)
    for kind, text in out_items:
        if kind == "pp_open":
            block_stack.append((len(kept), False))
            kept.append((kind, text))
        elif kind == "pp_mid":
            if block_stack:
                kept.append((kind, text))
        elif kind == "pp_close":
            if block_stack:
                start_i, has_decl = block_stack.pop()
                if has_decl:
                    kept.append((kind, text))
                    if block_stack:
                        ps, _ = block_stack[-1]
                        block_stack[-1] = (ps, True)
                else:
                    del kept[start_i:]
        else:
            if block_stack:
                ps, _ = block_stack[-1]
                block_stack[-1] = (ps, True)
            kept.append((kind, text))

    # Drop any unmatched pp_open left over from truncated input.
    while block_stack:
        start_i, _ = block_stack.pop()
        del kept[start_i:]

    preamble = "".join(text for _, text in kept)
    return ftm_block, (preamble + "\n" if preamble else "")


def _find_clang_for_syntax_check() -> tuple[str, str | None] | None:
    key = (
        os.environ.get("PULSE_OPT_CLANG"),
        os.environ.get("PULSE_OPT_SDKROOT"),
        os.environ.get("PULSE_OPT_CPU"),
    )
    if key in _CLANG_CACHE:
        return _CLANG_CACHE[key]
    res: tuple[str, str | None] | None = None
    try:
        tc = load_toolchain()
        res = (str(tc.clang), tc.sdk_path)
    except Exception:
        found = shutil.which("clang")
        if found:
            res = (found, None)
    _CLANG_CACHE[key] = res
    return res


def _verify_extracted_header_syntax(
    header_code: str,
    src_resolved: Path,
    fn_name: str,
    out_path: Path | None,
    *,
    timeout: int = 10,
) -> None:
    """Validate extracted header with `clang -fsyntax-only`; raise `ValueError` on error."""
    clang_info = _find_clang_for_syntax_check()
    if clang_info is None:
        raise ValueError(
            f"clang is required to syntax-check extracted kernel header for {fn_name!r}, but no clang binary was found"
        )
    clang_bin, sdk_path = clang_info
    inc_dirs: list[Path] = [src_resolved.parent]
    if out_path is not None:
        out_dir = out_path.resolve().parent
        if out_dir not in inc_dirs:
            inc_dirs.append(out_dir)
    for rel in _detect_include_dirs(src_resolved.parent):
        cand = (src_resolved.parent / rel).resolve()
        if cand not in inc_dirs:
            inc_dirs.append(cand)
    if src_resolved.parent.parent != src_resolved.parent:
        for rel in _detect_include_dirs(src_resolved.parent.parent):
            cand = (src_resolved.parent.parent / rel).resolve()
            if cand not in inc_dirs:
                inc_dirs.append(cand)

    with tempfile.TemporaryDirectory(prefix="popt-ext-chk-") as td:
        probe_h = Path(td) / "extracted_kernel.h"
        probe_h.write_text(header_code, encoding="utf-8")
        cmd = [clang_bin]
        if sdk_path:
            cmd.extend(["-isysroot", sdk_path])
        cmd.extend(["-x", "c", "-std=gnu11", "-Werror=macro-redefined", "-fsyntax-only", "-iquote", str(src_resolved.parent)])
        for d in inc_dirs:
            cmd.append(f"-I{d}")
        cmd.append(str(probe_h))
        res = _run_bounded(cmd, timeout=timeout)
        if res.timed_out:
            raise ValueError(f"extracted kernel header for {fn_name!r} timed out during clang -fsyntax-only check")
        if res.returncode != 0:
            err_lines = [ln.strip() for ln in (res.stderr or res.stdout).splitlines() if ln.strip()]
            summary = "\n".join(err_lines[:10]) if err_lines else f"rc={res.returncode}"
            raise ValueError(
                f"extracted kernel header for {fn_name!r} failed syntax check (clang -fsyntax-only):\n{summary}"
            )


def _atomic_write_text(path: Path, content: str, *, force: bool = False) -> None:
    _check_no_symlinks_in_path(path)
    if path.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {path}")
    if path.exists() and not force:
        raise FileExistsError(f"output file already exists (use --force): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not force:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
    else:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise


_INT_OFFSET_PARAM_RE = re.compile(
    r"\b(?:size_t|ssize_t|ptrdiff_t|uint32_t|uint64_t|int32_t|int64_t|unsigned|int|long)\b"
)


def _split_c_param_type(param: str) -> str:
    """Extract the type portion of a C parameter declaration (stripping name and qualifiers)."""
    p = param.strip()
    if not p:
        return ""
    if "[" in p:
        head = p.split("[", 1)[0].strip()
        parts = head.split()
        if len(parts) >= 2 and "*" not in parts[-1]:
            head = " ".join(parts[:-1])
        return head.strip()
    if "*" in p:
        before, after = p.rsplit("*", 1)
        # Keep trailing pointer qualifiers if any, drop parameter name identifier.
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", after.strip()):
            return f"{before.strip()} *"
        return f"{before.strip()} * {after.strip()}".strip()
    parts = p.split()
    if len(parts) >= 2 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", parts[-1]):
        return " ".join(parts[:-1]).strip()
    return p


def extract_standalone_kernel(
    source_path: Path,
    fn_name: str,
    *,
    out_path: Path | None = None,
    strip_pal: bool = True,
    fixed_width: int | None = None,
    start_arg: int | None = None,
    force: bool = False,
) -> dict:
    """Extract `fn_name` and its same-file `static inline` helpers into a standalone C header."""
    validate_c_identifier(fn_name, "fn_name")
    if fixed_width is not None and fixed_width not in (16, 32, 64):
        raise ValueError(f"fixed_width must be 16, 32, or 64, got {fixed_width}")
    if start_arg is not None and fixed_width is None:
        raise ValueError("--start-arg requires --fixed-width")
    eff_start = 0 if start_arg is None else start_arg
    if eff_start < 0 or (fixed_width is not None and eff_start >= fixed_width):
        raise ValueError(f"start_arg must be in [0, {fixed_width}), got {eff_start}")

    _check_no_symlinks_in_path(source_path)
    if source_path.is_symlink():
        raise ValueError(f"refusing symlink source path: {source_path}")
    src_resolved = source_path.resolve()
    if not src_resolved.is_file():
        raise FileNotFoundError(f"source file not found: {source_path}")
    if out_path is not None and out_path.resolve() == src_resolved:
        raise ValueError(f"refusing to overwrite input source file: {out_path}")

    raw = src_resolved.read_text(encoding="utf-8")
    funcs, duplicates = _index_c_functions(raw)
    if fn_name not in funcs:
        raise ValueError(f"function {fn_name!r} not found in {src_resolved}")
    if fn_name in duplicates:
        raise ValueError(f"ambiguous multiple definitions of {fn_name!r} in {src_resolved}")

    # Collect transitive same-file helpers referenced by fn_name
    needed: list[str] = []
    visited: set[str] = set()

    def _visit(name: str, depth: int = 0) -> None:
        if name in visited:
            return
        if depth > 16:
            raise ValueError(f"helper call chain from {fn_name!r} exceeds maximum depth (16)")
        visited.add(name)
        info = funcs[name]
        for cand_name in funcs:
            if cand_name == name or cand_name in visited:
                continue
            if re.search(rf"\b{re.escape(cand_name)}\s*\(", info["body_masked"]):
                if cand_name in duplicates:
                    raise ValueError(f"ambiguous multiple definitions of helper {cand_name!r} in {src_resolved}")
                _visit(cand_name, depth + 1)
        needed.append(name)

    _visit(fn_name)
    helpers = [n for n in needed if n != fn_name]
    ordered_names = sorted(needed, key=lambda n: funcs[n]["start"])

    target_name_set = set(needed)
    ftm_block, preamble_block = _extract_c_preamble(
        raw, src_resolved, out_path, strip_pal=strip_pal, target_names=target_name_set
    )
    typedef_map = _extract_simple_typedefs(raw)

    guard = f"POPT_EXTRACTED_{re.sub(r'[^A-Za-z0-9_]', '_', fn_name).upper()}_H"
    fn_chunks: list[str] = []
    for name in ordered_names:
        fn_text = funcs[name]["text"]
        if strip_pal:
            fn_text = strip_pal_annotations(fn_text)
        fn_chunks.append(fn_text.rstrip() + "\n\n")

    wrapper_fn: str | None = None
    wrapper_chunk = ""
    if fixed_width is not None:
        target_info = funcs[fn_name]
        clean_params = strip_pal_annotations(target_info["params"]) if strip_pal else target_info["params"]
        param_parts = [p.strip() for p in clean_params.split(",") if p.strip() and p.strip() != "void"]

        def _is_int_param(param: str) -> bool:
            if "*" in param or "[" in param:
                return False
            resolved = _resolve_typedef_type(_split_c_param_type(param), typedef_map)
            return "*" not in resolved and "[" not in resolved and bool(_INT_OFFSET_PARAM_RE.search(resolved))

        def _is_byte_ptr_param(param: str) -> bool:
            if "*" not in param and "[" not in param:
                return False
            raw_ty = _split_c_param_type(param)
            if "*" not in raw_ty and "[" in param:
                raw_ty = f"{raw_ty} *"
            resolved = _resolve_typedef_type(raw_ty, typedef_map)
            return bool(re.search(r"\b(?:uint8_t|int8_t|unsigned\s+char|signed\s+char|char)\b", resolved))

        if len(param_parts) not in (2, 3):
            raise ValueError(
                f"--fixed-width requires a 2-parameter `(const uint8_t *p, size_t len)` or "
                f"3-parameter `(const uint8_t *p, size_t len, size_t start)` function, "
                f"but {fn_name!r} has {len(param_parts)} parameter(s)"
            )
        if not _is_byte_ptr_param(param_parts[0]) or not _is_int_param(param_parts[1]):
            raise ValueError(
                f"--fixed-width requires `(const uint8_t *p, size_t len[, size_t start])`, "
                f"got ({param_parts[0]!r}, {param_parts[1]!r}, ...) in {fn_name!r}"
            )
        # Cast only when param0 is not already uint8_t* so plain uint8_t wrappers stay idiomatic.
        ptr_arg = "p" if re.search(r"\buint8_t\b", param_parts[0]) else "(const void *)p"
        if len(param_parts) == 2:
            if start_arg is not None:
                raise ValueError(f"--start-arg {start_arg} is only valid for 3-parameter `(ptr, len, start)` functions")
            call_args = f"{ptr_arg}, {fixed_width}U"
        else:
            p3 = param_parts[2]
            if not _is_int_param(p3):
                raise ValueError(
                    f"--fixed-width 3-parameter form requires an integer start offset as 3rd parameter, "
                    f"got {p3!r} in {fn_name!r}"
                )
            call_args = f"{ptr_arg}, {fixed_width}U, {eff_start}U"
        wrapper_fn = f"{fn_name}_blk{fixed_width}"
        ret_hdr = target_info["ret_header"]
        if re.search(r"\bvoid\b", ret_hdr) and "*" not in ret_hdr:
            raise ValueError(f"--fixed-width cannot wrap void-returning function {fn_name!r}")
        is_bool = bool(re.search(r"\b(?:bool|_Bool)\b", ret_hdr))
        call_expr = f"{fn_name}({call_args}) ? 1U : 0U" if is_bool else f"(uint32_t){fn_name}({call_args})"
        wrapper_chunk = (
            "#if defined(__clang__) || defined(__GNUC__)\n"
            "__attribute__((always_inline, flatten))\n"
            "#endif\n"
            f"static inline uint32_t {wrapper_fn}(const uint8_t *p) {{\n"
            f"  return {call_expr};\n"
            "}\n\n"
        )

    def _assemble_header(preamble: str) -> str:
        parts = [
            f"/* Standalone kernel extracted by pulse-superopt from {src_resolved.name} (`{fn_name}`). */\n",
            f"#ifndef {guard}\n#define {guard}\n\n",
        ]
        if ftm_block:
            parts.append(ftm_block + "\n")
        parts.append("#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n\n")
        if preamble:
            parts.append(preamble)
        parts.extend(fn_chunks)
        if wrapper_chunk:
            parts.append(wrapper_chunk)
        parts.append(f"#endif /* {guard} */\n")
        return "".join(parts)

    header_code = _assemble_header(preamble_block)
    # Keep relative `#include "..."` anchored to src_resolved.parent during syntax check
    # so validation succeeds even before out_path.parent exists.
    if out_path is not None:
        _, verify_preamble = _extract_c_preamble(
            raw, src_resolved, None, strip_pal=strip_pal, target_names=target_name_set
        )
        verify_header_code = _assemble_header(verify_preamble)
    else:
        verify_header_code = header_code

    # Fail closed before writing if the extracted header does not compile cleanly.
    _verify_extracted_header_syntax(verify_header_code, src_resolved, fn_name, out_path)

    if out_path is not None:
        _atomic_write_text(out_path, header_code, force=force)

    return {
        "schema": EXTRACT_SCHEMA,
        "source": str(src_resolved),
        "fn": fn_name,
        "helpers_included": helpers,
        "strip_pal": strip_pal,
        "fixed_width": fixed_width,
        "wrapper_fn": wrapper_fn,
        "out_path": str(out_path.resolve()) if out_path is not None else None,
        "code": header_code,
    }


def _extract_candidate_body(c_code: str, fn_name: str = "pulse_opt_cand") -> str:
    """Extract the indented inner body lines from a synthesized `CandidateSpec.c_code`."""
    funcs, _ = _index_c_functions(c_code)
    if fn_name not in funcs:
        raise ValueError(f"candidate function {fn_name!r} not found in generated C code")
    text = funcs[fn_name]["text"]
    open_b = text.find("{")
    close_b = text.rfind("}")
    if open_b < 0 or close_b <= open_b:
        raise ValueError(f"malformed candidate function body for {fn_name!r}")
    body = text[open_b + 1 : close_b].strip("\n")
    return body


def _build_scalar_fallback_body(kind: str, hit_set: set[int], width_bytes: int) -> str:
    cond = _build_scalar_byte_cond(hit_set)
    if kind == "any_true":
        return (
            f"  for (uint32_t i = 0U; i < {width_bytes}U; i++) {{\n"
            "    uint8_t b = p[i];\n"
            f"    if ({cond}) return 1U;\n"
            "  }\n"
            "  return 0U;"
        )
    if kind == "all_false":
        return (
            f"  for (uint32_t i = 0U; i < {width_bytes}U; i++) {{\n"
            "    uint8_t b = p[i];\n"
            f"    if ({cond}) return 0U;\n"
            "  }\n"
            "  return 1U;"
        )
    if kind == "first_pos":
        return (
            f"  for (uint32_t i = 0U; i < {width_bytes}U; i++) {{\n"
            "    uint8_t b = p[i];\n"
            f"    if ({cond}) return i;\n"
            "  }\n"
            f"  return {width_bytes}U;"
        )
    if kind == "count_match":
        return (
            "  uint32_t cnt = 0U;\n"
            f"  for (uint32_t i = 0U; i < {width_bytes}U; i++) {{\n"
            "    uint8_t b = p[i];\n"
            f"    if ({cond}) cnt++;\n"
            "  }\n"
            "  return cnt;"
        )
    if kind == "match_mask":
        return (
            "  uint32_t mask = 0U;\n"
            f"  for (uint32_t i = 0U; i < {width_bytes}U; i++) {{\n"
            "    uint8_t b = p[i];\n"
            f"    if ({cond}) mask |= (1U << i);\n"
            "  }\n"
            "  return mask;"
        )
    raise ValueError(f"unsupported kernel kind: {kind!r}")


def _build_pal_caller_snippet(out_fn_name: str, kind: str, width_bytes: int) -> str:
    if kind == "any_true":
        return (
            f"/* PAL-compatible {width_bytes}B chunk caller snippet for `{out_fn_name}` */\n"
            "size_t pos = 0U;\n"
            f"while (len - pos >= {width_bytes}U) {{\n"
            f"  if ({out_fn_name}(s + pos) != 0U) return true;\n"
            f"  pos += {width_bytes}U;\n"
            "}\n"
            "/* scalar tail for remaining (< width_bytes) bytes */"
        )
    if kind == "all_false":
        return (
            f"/* PAL-compatible {width_bytes}B chunk caller snippet for `{out_fn_name}` */\n"
            "size_t pos = 0U;\n"
            f"while (len - pos >= {width_bytes}U) {{\n"
            f"  if ({out_fn_name}(s + pos) == 0U) return false;\n"
            f"  pos += {width_bytes}U;\n"
            "}\n"
            "/* scalar tail for remaining (< width_bytes) bytes */"
        )
    if kind == "first_pos":
        return (
            f"/* PAL-compatible {width_bytes}B chunk caller snippet for `{out_fn_name}` */\n"
            "size_t pos = 0U;\n"
            f"while (len - pos >= {width_bytes}U) {{\n"
            f"  uint32_t hit = {out_fn_name}(s + pos);\n"
            f"  if (hit < {width_bytes}U) return pos + (size_t)hit;\n"
            f"  pos += {width_bytes}U;\n"
            "}\n"
            "/* scalar tail for remaining (< width_bytes) bytes */"
        )
    if kind == "count_match":
        return (
            f"/* PAL-compatible {width_bytes}B chunk caller snippet for `{out_fn_name}` */\n"
            "size_t pos = 0U, total = 0U;\n"
            f"while (len - pos >= {width_bytes}U) {{\n"
            f"  total += (size_t){out_fn_name}(s + pos);\n"
            f"  pos += {width_bytes}U;\n"
            "}\n"
            "/* scalar tail for remaining (< width_bytes) bytes */"
        )
    return (
        f"/* PAL-compatible {width_bytes}B chunk caller snippet for `{out_fn_name}` */\n"
        f"uint32_t mask = {out_fn_name}(s + pos);"
    )


SCALAR_LHS_FLAGS = ("-fno-vectorize", "-fno-slp-vectorize")


def _emit_undef_free_lhs_ll(
    source_path: Path,
    fn_name: str,
    use_site: str,
    out_dir: Path,
    tc: Toolchain,
    include_dirs: list[Path] | None = None,
    wrapper_sym: str = "pulse_opt_target",
) -> Path | None:
    """Emit an `undef`-free LHS LLVM IR preserving exact `-O3` preprocessing & target flags.

    Step 1 preprocesses with `tc.clang_base_flags() + ["-E"]` (preserving `__OPTIMIZE__`,
    `-mcpu`/`-march`, `__AVX2__`, `__ARM_NEON`, etc. identically to `-O3`).
    Step 2 lowers the preprocessed TU with `-O0 -Xclang -disable-O0-optnone` and runs
    `opt -passes=always-inline,inline,mem2reg,instcombine,globaldce` so SimplifyCFG/JumpThreading
    does not introduce `phi [... undef ...]` on early-return helper wrappers.
    """
    opt_bin = tc.clang.parent / "opt"
    if not opt_bin.is_file():
        found = shutil.which("opt")
        if not found:
            return None
        opt_bin = Path(found)
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper_c = out_dir / f"{wrapper_sym}.c"
    wrapper_c.write_text(_generate_wrapper_c(fn_name, use_site, sig="ptr16", wrapper_sym=wrapper_sym), encoding="utf-8")
    pp_path = out_dir / "lhs_pp.i"
    ll0 = out_dir / "lhs_o0.ll"
    ll1 = out_dir / "lhs_clean.ll"
    base_flags = tc.clang_base_flags()
    inc_flags = [f"-I{source_path.resolve().parent}"] + [f"-I{d.resolve()}" for d in (include_dirs or [])]
    try:
        r_pp = subprocess.run(
            base_flags + [*inc_flags, "-include", str(source_path.resolve()), "-E", str(wrapper_c), "-o", str(pp_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if r_pp.returncode != 0 or not pp_path.is_file():
            return None
        r_cc = subprocess.run(
            base_flags + ["-O0", "-Xclang", "-disable-O0-optnone", "-S", "-emit-llvm", str(pp_path), "-o", str(ll0)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if r_cc.returncode != 0 or not ll0.is_file():
            return None
        r_opt = subprocess.run(
            [str(opt_bin), "-passes=always-inline,inline,mem2reg,instcombine,globaldce", "-S", str(ll0), "-o", str(ll1)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if r_opt.returncode != 0 or not ll1.is_file():
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    return ll1


def _prove_best_backend_candidate(
    source_path: Path,
    fn_name: str,
    use_site: str,
    kind: str,
    hit_set: set[int],
    tc: Toolchain,
    *,
    width_bytes: int,
    evidence: str,
    include_dirs: list[Path] | None,
    work_dir: Path,
) -> tuple[CandidateSpec, dict]:
    """Synthesize and F* LRAT prove candidates for `tc`, returning the best verified `(cand, summary)`."""
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found at {bundle_tool}")

    lhs = compile_kernel(
        source_path,
        fn_name,
        use_site,
        work_dir / "lhs",
        tc,
        include_dirs=include_dirs,
        sig="ptr16",
    )
    lhs_novec = None
    lhs_clean_ll: Path | None = None
    lhs_clean_tried = False
    raw_cands = synthesize_candidates(
        kind,
        hit_set,
        fn_name="pulse_opt_cand",
        arch=tc.arch,
        cpu=tc.cpu,
        width_bytes=width_bytes,
    )
    if not raw_cands:
        raise RuntimeError(f"no candidates synthesized for arch={tc.arch}, cpu={tc.cpu}")

    footprint_mode = "window" if evidence == "user-asserted" else "lhs-implied"
    eff_fuel = max(256, width_bytes * 16)
    replay_env = dict(os.environ)
    replay_env["PATH"] = "/usr/bin:/bin"

    scored: list[tuple[tuple[int, int, int], CandidateSpec, dict]] = []
    errors: list[str] = []

    for idx, cand in enumerate(raw_cands):
        c_dir = work_dir / f"cand_{idx:02d}"
        c_dir.mkdir(parents=True, exist_ok=True)
        c_hdr = c_dir / "cand.h"
        c_hdr.write_text(cand.c_code, encoding="utf-8")
        try:
            rhs = compile_kernel(
                c_hdr,
                "pulse_opt_cand",
                "none",
                c_dir / "build",
                tc,
                include_dirs=include_dirs,
                sig="ptr16",
            )
        except Exception as exc:
            errors.append(f"{cand.name} compile: {exc}")
            continue

        b_dir = c_dir / "bundle"
        a_ll = lhs.ll_path
        p_cmd = [
            sys.executable,
            str(bundle_tool),
            "--root",
            str(tc.pulse_equiv_root),
            "prove-pair",
            "--a",
            str(a_ll),
            "pulse_opt_target",
            "--b",
            str(rhs.ll_path),
            "pulse_opt_target",
            "--bytes",
            str(width_bytes),
            "--fuel",
            str(eff_fuel),
            "--footprint",
            footprint_mode,
            "--emit-bundle",
            str(b_dir),
            "--force",
        ]
        p_res = subprocess.run(p_cmd, capture_output=True, text=True, check=False, env=prove_subprocess_env())
        combined = (p_res.stdout + "\n" + p_res.stderr).strip()
        if p_res.returncode != 0 and (
            "'poison' operands are not supported" in combined or "'undef' operands are not supported" in combined
        ):
            if lhs_novec is None:
                lhs_novec = compile_kernel(
                    source_path,
                    fn_name,
                    use_site,
                    work_dir / "lhs_novec",
                    tc,
                    include_dirs=include_dirs,
                    sig="ptr16",
                    extra_flags=["-fno-vectorize", "-fno-slp-vectorize"],
                )
            p_cmd[p_cmd.index("--a") + 1] = str(lhs_novec.ll_path)
            p_res = subprocess.run(p_cmd, capture_output=True, text=True, check=False, env=prove_subprocess_env())
            combined = (p_res.stdout + "\n" + p_res.stderr).strip()
            if p_res.returncode != 0 and (
                "'poison' operands are not supported" in combined or "'undef' operands are not supported" in combined
            ):
                if not lhs_clean_tried:
                    lhs_clean_tried = True
                    lhs_clean_ll = _emit_undef_free_lhs_ll(
                        source_path, fn_name, use_site, work_dir / "lhs_undef_free", tc, include_dirs=include_dirs
                    )
                if lhs_clean_ll is not None:
                    p_cmd[p_cmd.index("--a") + 1] = str(lhs_clean_ll)
                    p_res = subprocess.run(p_cmd, capture_output=True, text=True, check=False, env=prove_subprocess_env())
                    combined = (p_res.stdout + "\n" + p_res.stderr).strip()
        if p_res.returncode != 0 or "verdict: Equal (checked)" not in combined:
            tail = combined.splitlines()[-1] if combined.splitlines() else f"rc={p_res.returncode}"
            errors.append(f"{cand.name} prove: {tail}")
            continue

        r_res = subprocess.run(
            [
                sys.executable,
                str(bundle_tool),
                "--root",
                str(tc.pulse_equiv_root),
                "replay-pair",
                "--bundle",
                str(b_dir),
            ],
            capture_output=True,
            text=True,
            env=replay_env,
            check=False,
        )
        if r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
            errors.append(f"{cand.name} replay failed (rc={r_res.returncode})")
            continue

        key = (rhs.features.insn_count, rhs.features.vec_gpr_xfers, rhs.features.code_bytes)
        summary = {
            "name": cand.name,
            "template": cand.template,
            "reduction": cand.reduction,
            "cpu": tc.cpu,
            "arch": tc.arch,
            "insn_count": rhs.features.insn_count,
            "vec_gpr_xfers": rhs.features.vec_gpr_xfers,
            "code_bytes": rhs.features.code_bytes,
            "lhs_insn_count": lhs.features.insn_count,
            "proof_verdict": "Equal (checked+replayed)",
        }
        scored.append((key, cand, summary))

    if not scored:
        detail = errors[0] if errors else "no candidate passed prove-pair + replay-pair"
        raise RuntimeError(f"no verified candidate for {tc.arch}/{tc.cpu}: {detail}")

    scored.sort(key=lambda item: item[0])
    _, best_cand, best_summary = scored[0]
    return best_cand, best_summary


def emit_multibackend_kernel(
    source_path: Path,
    fn_name: str,
    *,
    out_fn_name: str | None = None,
    width_bytes: int = 16,
    reduction: str = "auto",
    use_site: str = "none",
    evidence: str = "user-asserted",
    neon_cpu: str = "apple-m5",
    x86_cpu: str = "x86-64-v3",
    neon_macro: str = "PULSE_SIMD_BACKEND_NEON",
    sse2_macro: str = "PULSE_SIMD_BACKEND_SSE2",
    scalar_macro: str = "PULSE_SCALAR_SCANS",
    include_dirs: list[Path] | None = None,
    out_path: Path | None = None,
    merge_suite_path: Path | None = None,
    force: bool = False,
) -> dict:
    """Synthesize and F* LRAT-prove NEON + SSE2/AVX2 variants and emit a multi-backend C header."""
    validate_c_identifier(fn_name, "fn_name")
    eff_out_fn = out_fn_name or fn_name
    validate_c_identifier(eff_out_fn, "out_fn_name")
    validate_c_identifier(neon_macro, "neon_macro")
    validate_c_identifier(sse2_macro, "sse2_macro")
    validate_c_identifier(scalar_macro, "scalar_macro")
    if width_bytes not in (16, 32):
        raise ValueError(f"emit-kernel supports width_bytes 16 or 32, got {width_bytes}")
    if evidence not in ("lhs-implied", "user-asserted"):
        raise ValueError(f"emit-kernel supports evidence 'lhs-implied' or 'user-asserted', got {evidence!r}")

    _check_no_symlinks_in_path(source_path)
    src_resolved = source_path.resolve()
    if not src_resolved.is_file():
        raise FileNotFoundError(f"source file not found: {source_path}")
    if out_path is not None and out_path.resolve() == src_resolved:
        raise ValueError(f"refusing to overwrite input source file: {out_path}")

    if use_site != "none" and out_fn_name is None:
        raise ValueError(
            f"--use-site {use_site!r} changes the return semantics; specify an explicit --out-fn name"
        )
    if out_path is not None and merge_suite_path is not None:
        if out_path.resolve() == merge_suite_path.resolve():
            raise ValueError("--out and --merge-suite cannot point to the same file")
    if merge_suite_path is not None:
        if out_path is None:
            raise ValueError("--merge-suite requires --out <header.h> so the suite points to the emitted header")
        _check_no_symlinks_in_path(merge_suite_path)
        if merge_suite_path.is_symlink():
            raise ValueError(f"refusing symlink merge target: {merge_suite_path}")
        if not merge_suite_path.is_file():
            raise FileNotFoundError(f"merge suite file not found: {merge_suite_path}")

    tc_neon = load_toolchain(cpu_override=neon_cpu)
    tc_x86 = load_toolchain(cpu_override=x86_cpu)
    kind, hit_set = extract_byte_truth_table(
        src_resolved,
        fn_name,
        use_site,
        tc_neon,
        include_dirs=include_dirs,
        width_bytes=width_bytes,
        reduction=reduction,
    )
    scalar_body = _build_scalar_fallback_body(kind, hit_set, width_bytes)

    with tempfile.TemporaryDirectory(prefix="popt-emit-kernel-") as tmp_str:
        tmp = Path(tmp_str)
        neon_cand, neon_summary = _prove_best_backend_candidate(
            src_resolved,
            fn_name,
            use_site,
            kind,
            hit_set,
            tc_neon,
            width_bytes=width_bytes,
            evidence=evidence,
            include_dirs=include_dirs,
            work_dir=tmp / "neon",
        )
        x86_cand, x86_summary = _prove_best_backend_candidate(
            src_resolved,
            fn_name,
            use_site,
            kind,
            hit_set,
            tc_x86,
            width_bytes=width_bytes,
            evidence=evidence,
            include_dirs=include_dirs,
            work_dir=tmp / "x86",
        )

        # Also formally prove that the emitted canonical scalar fallback is F* LRAT equivalent to the LHS!
        sc_dir = tmp / "scalar_proof"
        sc_dir.mkdir(parents=True, exist_ok=True)
        sc_hdr = sc_dir / "scalar.h"
        sc_hdr.write_text(
            "#include <stdint.h>\n"
            f"static inline uint32_t pulse_opt_cand(const uint8_t *p) {{\n{scalar_body}\n}}\n",
            encoding="utf-8",
        )
        sc_lhs = compile_kernel(
            src_resolved,
            fn_name,
            use_site,
            sc_dir / "lhs",
            tc_neon,
            include_dirs=include_dirs,
            sig="ptr16",
            extra_flags=["-fno-vectorize", "-fno-slp-vectorize"],
        )
        sc_rhs = compile_kernel(
            sc_hdr,
            "pulse_opt_cand",
            "none",
            sc_dir / "rhs",
            tc_neon,
            include_dirs=include_dirs,
            sig="ptr16",
            extra_flags=["-fno-vectorize", "-fno-slp-vectorize"],
        )
        bundle_tool = tc_neon.pulse_equiv_root / "tools" / "pequiv-bundle.py"
        sc_bdir = sc_dir / "bundle"
        eff_fuel = max(256, width_bytes * 16)
        sc_p_cmd = [
            sys.executable,
            str(bundle_tool),
            "--root",
            str(tc_neon.pulse_equiv_root),
            "prove-pair",
            "--a",
            str(sc_lhs.ll_path),
            "pulse_opt_target",
            "--b",
            str(sc_rhs.ll_path),
            "pulse_opt_target",
            "--bytes",
            str(width_bytes),
            "--fuel",
            str(eff_fuel),
            "--footprint",
            "none",
            "--emit-bundle",
            str(sc_bdir),
            "--force",
        ]
        sp_res = subprocess.run(sc_p_cmd, capture_output=True, text=True, check=False, env=prove_subprocess_env())
        sp_combined = ((sp_res.stdout or "") + "\n" + (sp_res.stderr or "")).strip()
        if sp_res.returncode != 0 and (
            "'undef' operands are not supported" in sp_combined or "'poison' operands are not supported" in sp_combined
        ):
            sc_clean_ll = _emit_undef_free_lhs_ll(
                src_resolved, fn_name, use_site, sc_dir / "lhs_undef_free", tc_neon, include_dirs=include_dirs
            )
            if sc_clean_ll is not None:
                sc_p_cmd[sc_p_cmd.index("--a") + 1] = str(sc_clean_ll)
                sp_res = subprocess.run(sc_p_cmd, capture_output=True, text=True, check=False, env=prove_subprocess_env())
                sp_combined = ((sp_res.stdout or "") + "\n" + (sp_res.stderr or "")).strip()
        if sp_res.returncode != 0 or "verdict: Equal (checked)" not in sp_res.stdout:
            detail = sp_combined.splitlines()
            tail = detail[-1] if detail else f"rc={sp_res.returncode}"
            raise RuntimeError(f"scalar fallback failed F* LRAT equivalence check against {fn_name!r}: {tail}")
        replay_env = dict(os.environ)
        replay_env["PATH"] = "/usr/bin:/bin"
        sr_res = subprocess.run(
            [
                sys.executable,
                str(bundle_tool),
                "--root",
                str(tc_neon.pulse_equiv_root),
                "replay-pair",
                "--bundle",
                str(sc_bdir),
            ],
            capture_output=True,
            text=True,
            env=replay_env,
            check=False,
        )
        if sr_res.returncode != 0 or "verdict: Equal (replayed)" not in sr_res.stdout:
            raise RuntimeError(f"scalar fallback failed solver-free replay for {fn_name!r}")

    neon_body = _extract_candidate_body(neon_cand.c_code)
    x86_body = _extract_candidate_body(x86_cand.c_code)
    x86_code_low = x86_cand.c_code
    if "_mm512_" in x86_code_low or "avx512" in x86_cand.template:
        x86_hdr = "#include <immintrin.h>"
        x86_arch_guard = "defined(__AVX512BW__) && defined(__AVX512VL__)"
        x86_extra_flags: list[str] = ["-mavx512bw", "-mavx512vl"]
    elif "_mm256_" in x86_code_low or "avx2" in x86_cand.template:
        x86_hdr = "#include <immintrin.h>"
        x86_arch_guard = "defined(__AVX2__)"
        x86_extra_flags = ["-mavx2"]
    else:
        x86_hdr = "#include <emmintrin.h>"
        x86_arch_guard = "defined(__SSE2__)"
        x86_extra_flags = []
    guard = f"POPT_KERNEL_{re.sub(r'[^A-Za-z0-9_]', '_', eff_out_fn).upper()}_H"

    if evidence == "user-asserted":
        assumption_comment = (
            f" * Assumption (evidence=user-asserted, footprint=window): caller MUST guarantee at least\n"
            f" * {width_bytes} readable bytes at `p` (SIMD backends read all {width_bytes} bytes unconditionally).\n"
        )
    else:
        assumption_comment = (
            f" * Assumption (evidence=lhs-implied, footprint=lhs-implied): no additional read footprint\n"
            f" * beyond the reference LHS over the {width_bytes}-byte block.\n"
        )

    header_code = (
        f"/* Multi-backend SIMD kernel `{eff_out_fn}` synthesized and F* LRAT proved by pulse-superopt.\n"
        f"{assumption_comment}"
        f" * ARM64 NEON ({neon_summary['cpu']}): {neon_summary['name']} ({neon_summary['insn_count']} insns)\n"
        f" * x86-64 ({x86_summary['cpu']}): {x86_summary['name']} ({x86_summary['insn_count']} insns)\n"
        " * Scalar fallback: F* LRAT proved equal to reference LHS.\n"
        " */\n"
        f"#ifndef {guard}\n#define {guard}\n\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#include <string.h>\n\n"
        f"#if !defined({scalar_macro})\n"
        f"#if defined(__aarch64__) && defined(__ARM_NEON) && !defined({neon_macro})\n"
        f"#define {neon_macro} 1\n"
        f"#elif defined(__x86_64__) && {x86_arch_guard} && !defined({sse2_macro})\n"
        f"#define {sse2_macro} 1\n"
        "#endif\n"
        "#endif\n\n"
        f"#if !defined({scalar_macro}) && defined({neon_macro}) && defined(__aarch64__) && defined(__ARM_NEON)\n"
        "#include <arm_neon.h>\n"
        f"#elif !defined({scalar_macro}) && defined({sse2_macro}) && defined(__x86_64__) && {x86_arch_guard}\n"
        f"{x86_hdr}\n"
        "#endif\n\n"
        f"static inline uint32_t {eff_out_fn}(const uint8_t *p) {{\n"
        f"#if !defined({scalar_macro}) && defined({neon_macro}) && defined(__aarch64__) && defined(__ARM_NEON)\n"
        f"{neon_body}\n"
        f"#elif !defined({scalar_macro}) && defined({sse2_macro}) && defined(__x86_64__) && {x86_arch_guard}\n"
        f"{x86_body}\n"
        "#else\n"
        f"{scalar_body}\n"
        "#endif\n"
        "}\n\n"
        f"#endif /* {guard} */\n"
    )

    if out_path is not None:
        _atomic_write_text(out_path, header_code, force=force)

    merged_suite_info: dict | None = None
    if merge_suite_path is not None and out_path is not None:
        merged_cfg = emit_pequiv_suite(
            out_path,
            fn_names=[eff_out_fn],
            scalar_macro=scalar_macro,
            bytes_width=width_bytes,
            x86_extra_flags=x86_extra_flags or None,
            merge_path=merge_suite_path,
        )
        merged_suite_info = {
            "path": str(merge_suite_path.resolve()),
            "total_builds": len(merged_cfg["builds"]),
            "total_checks": len(merged_cfg["checks"]),
        }

    return {
        "schema": EMIT_KERNEL_SCHEMA,
        "source": str(src_resolved),
        "fn": fn_name,
        "out_fn": eff_out_fn,
        "kind": kind,
        "width_bytes": width_bytes,
        "hit_set_size": len(hit_set),
        "neon": neon_summary,
        "x86": x86_summary,
        "macros": {
            "neon": neon_macro,
            "sse2": sse2_macro,
            "scalar": scalar_macro,
        },
        "out_path": str(out_path.resolve()) if out_path is not None else None,
        "merged_suite": merged_suite_info,
        "pal_caller_snippet": _build_pal_caller_snippet(eff_out_fn, kind, width_bytes),
        "code": header_code,
    }
