"""Static repository scanner (`pulse-opt scan`) for profile-free hot byte-scan discovery.

Walks C/C++ (`.c`, `.h`, `.cc`, `.cpp`) and Rust (`.rs`) source files without executing
any code or requiring a profiler, ranks candidate byte-scanning / parsing / transform
loops by optimization potential, and prints ready-to-run `pulse-opt` commands.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile

from .build_driver import _mask_c_comments_and_strings, parse_profile
from .cegis_plug import _run_bounded
from .toolchain import Toolchain, ToolchainError, load_toolchain

SCAN_SCHEMA = "popt-scan-v2"
MAX_COMPDB_BYTES = 64 * 1024 * 1024
MAX_SCAN_FILE_BYTES = 1024 * 1024  # 1 MiB safety limit for static scanning

DEFAULT_EXCLUDE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".worktree",
        ".venv",
        "venv",
        "node_modules",
        "target",
        "build",
        "dist",
        "__pycache__",
        "docs.local",
        "verification",
        "third_party",
        "vendor",
    }
)

C_EXTENSIONS = frozenset({".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"})
CPP_EXTENSIONS = frozenset({".cc", ".cpp", ".cxx", ".hpp", ".hh"})
RUST_EXTENSIONS = frozenset({".rs"})

_FEATURE_TEST_MACRO_NAMES = (
    "_POSIX_C_SOURCE",
    "_GNU_SOURCE",
    "_XOPEN_SOURCE",
    "_XOPEN_SOURCE_EXTENDED",
    "_DEFAULT_SOURCE",
    "_BSD_SOURCE",
    "_SVID_SOURCE",
    "_DARWIN_C_SOURCE",
)
_FEATURE_TEST_MACRO_RE = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+("
    + "|".join(_FEATURE_TEST_MACRO_NAMES)
    + r")(?:[ \t]+([^\n]*)|[ \t]*)$"
)
_PP_IF_RE = re.compile(r"^[ \t]*#[ \t]*if(?:def|ndef)?\b")
_PP_ENDIF_RE = re.compile(r"^[ \t]*#[ \t]*endif\b")
_PP_UNDEF_FTM_RE = re.compile(
    r"^[ \t]*#[ \t]*undef[ \t]+(" + "|".join(_FEATURE_TEST_MACRO_NAMES) + r")\b"
)

_CPP_INCLUDE_RE = re.compile(
    r"^\s*#\s*include\s*<(?:cctype|cstdint|cstddef|cstring|cstdlib|cstdio|climits|"
    r"string|string_view|vector|array|algorithm|memory|utility|type_traits|iostream|sstream|functional|optional|span)>",
    re.MULTILINE,
)
_CPP_SYNTAX_RE = re.compile(
    r"\b(?:namespace|class|template|nullptr)\b|\b(?:public|private|protected)\s*:|\bstd::"
)

_C_FUNC_HEAD_RE = re.compile(
    r"(?:^|\n)\s*"
    r"(?:(?:static|inline|extern|__inline__|__always_inline|const)\s+)*"
    r"(?:uint32_t|uint64_t|int32_t|int64_t|int|unsigned|size_t|ssize_t|ptrdiff_t|bool|_Bool|void|const\s+uint8_t\s*\*|const\s+char\s*\*)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.MULTILINE,
)

_C_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_PROJECT_MARKERS = (".git", "compile_commands.json", "CMakeLists.txt", "Makefile", "meson.build", "Cargo.toml")
_COMMON_INC_DIR_NAMES = frozenset({"include", "runtime", "src", "generated", "base"})
_HEADER_INDEX_EXTS = frozenset({".h", ".hpp", ".hh", ".inc"})

_RS_FUNC_RE = re.compile(
    r"(?:^|\n)[ \t]*"
    r"(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:const\s+)?"
    r"(?:unsafe\s+)?"
    r"(?:extern\s+\"C\"\s+)?"
    r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(<[^>{};]*>)?\s*\(((?:[^;{}()]|\[\s*[A-Za-z0-9_]+\s*;\s*\d+\s*\]){0,240})\)\s*(?:->\s*([^{;]+?))?\s*(?:where\s+[^{;]+)?\{",
    re.MULTILINE,
)

_SIMD_MARKER_RE = re.compile(
    r"\b(?:vld1q_u8|vceqq_u8|vqtbl1q_u8|_mm_loadu_si128|_mm256_loadu_si256|_mm512_loadu_si512|"
    r"__m128i|__m256i|__m512i|uint8x16_t|core::arch|std::arch|packed_simd)\b"
)


@dataclass(frozen=True)
class ScanFinding:
    path: str
    line: int
    lang: str
    fn_name: str
    category: str
    score: int
    already_simd: bool
    signals: list[str]
    recommended_argv: list[str]
    recommended_cmd: str
    extraction_needed: bool = False
    note: str = ""
    compile_verified: bool = False
    profile_pct: float | None = None
    signature_kind: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _detect_include_dirs(base_dir: Path) -> list[str]:
    """Detect common project include directories under `base_dir` (no symlinks)."""
    found: list[str] = []
    for name in ("include", "runtime", "src", "generated"):
        cand = base_dir / name
        try:
            st = cand.lstat()
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode):
            found.append(name)
    return found


def _safe_cli_path(rel_path: str) -> str:
    return f"./{rel_path}" if rel_path.startswith("-") else rel_path


def _find_matching_paren(masked: str, open_idx: int, max_len: int = 512) -> int:
    depth = 0
    end = min(len(masked), open_idx + max_len)
    for i in range(open_idx, end):
        ch = masked[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        elif ch in ";{}":
            return -1
    return -1


def _find_c_func_body_open(masked: str, after_paren: int, max_scan: int = 2048) -> int:
    """Skip whitespace and optional PAL/GCC contracts/attributes between `)` and `{`."""
    i = after_paren
    end = min(len(masked), after_paren + max_scan)
    while i < end:
        ch = masked[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "{":
            return i
        if ch == ";":
            return -1
        # Allow identifiers/keywords/attributes/PAL contracts like _requires(...) _ensures(...)
        if ch.isalpha() or ch == "_":
            while i < end and (masked[i].isalnum() or masked[i] == "_"):
                i += 1
            while i < end and masked[i].isspace():
                i += 1
            if i < end and masked[i] == "(":
                depth = 0
                while i < end:
                    if masked[i] == "(":
                        depth += 1
                    elif masked[i] == ")":
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                    elif masked[i] in "{}":
                        return -1
                    i += 1
                else:
                    return -1
            continue
        return -1
    return -1


def _strip_c_comments(src: str) -> str:
    """Strip C line and block comments while preserving string and char literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append(" ")
            out.append(" ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append(" ")
                    out.append(" ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append(src[i])
                    out.append(src[i + 1])
                    i += 2
                    continue
                out.append(src[i])
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_if0_lines(src: str) -> str:
    """Replace lines inside strict `#if 0` blocks (up to matching `#else`/`#elif`/`#endif`) with spaces."""
    lines = src.splitlines(keepends=True)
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


def _extract_feature_test_macros(raw_text: str) -> list[tuple[str, str]]:
    """Extract unique unconditional top-level `(name, value)` feature-test `#define`s.

    Only collects `#define`s at preprocessor conditional depth 0 (outside any
    `#if`/`#ifdef`/`#ifndef` block) so conditional feature flags such as
    `#ifdef ENABLE_GNU / #define _GNU_SOURCE` are never hoisted unconditionally.
    """
    cleaned = _strip_c_comments(raw_text).replace("\r\n", "\n").replace("\r", "\n")
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    pp_depth = 0
    lines = cleaned.split("\n")
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        while ln.endswith("\\") and i + 1 < n:
            i += 1
            ln = ln[:-1] + lines[i]
        i += 1
        stripped = ln.lstrip(" \t")
        if not stripped.startswith("#"):
            continue
        if _PP_IF_RE.match(ln):
            pp_depth += 1
            continue
        if _PP_ENDIF_RE.match(ln):
            if pp_depth > 0:
                pp_depth -= 1
            continue
        if pp_depth != 0:
            continue
        m_undef = _PP_UNDEF_FTM_RE.match(ln)
        if m_undef:
            uname = m_undef.group(1)
            if uname in seen:
                seen.discard(uname)
                found = [(k, v) for k, v in found if k != uname]
            continue
        m = _FEATURE_TEST_MACRO_RE.match(ln)
        if m:
            name = m.group(1)
            val = (m.group(2) or "").strip()
            if name not in seen:
                seen.add(name)
                found.append((name, val))
    return found


def _is_cpp_source(path: Path, raw_text: str | None = None) -> bool:
    """Return True if `path` is a C++ source or a `.h` header containing C++ syntax/includes."""
    ext = path.suffix.lower()
    if ext in CPP_EXTENSIONS:
        return True
    if ext != ".h" or not raw_text:
        return False
    no_comments = _strip_if0_lines(_strip_c_comments(raw_text))
    if _CPP_INCLUDE_RE.search(no_comments):
        return True
    masked = _strip_if0_lines(_mask_c_comments_and_strings(raw_text))
    # Ignore preprocessor lines so `#define utf8_constexpr14_impl constexpr` in C headers does not misfire.
    non_pp = "\n".join(ln for ln in masked.splitlines() if not ln.lstrip().startswith("#"))
    return bool(_CPP_SYNTAX_RE.search(non_pp))


def _extract_simple_typedefs(raw_text: str) -> dict[str, str]:
    """Extract simple single-line/top-level `typedef <type> <alias>;` mappings from C/C++ source."""
    cleaned = _strip_if0_lines(_mask_c_comments_and_strings(raw_text))
    tmap: dict[str, str] = {}
    for m in re.finditer(r"\btypedef\s+([^;{}\n]+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", cleaned):
        underlying = " ".join(m.group(1).split())
        alias = m.group(2)
        if underlying and alias and alias != underlying:
            tmap[alias] = underlying
    return tmap


_TOP_OP_RE = re.compile(
    r"<<=|>>=|<<|>>|->|<=|>=|==|!=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|[+\-*/%&|^~!<>=,?]"
)
_BOOL_LIT_RE = re.compile(r"(?:0|1)[uUlL]*|true|false")
_CMP_OPS = frozenset({"==", "!=", "<=", ">=", "<", ">"})
_NON_BOOL_OPS = frozenset({
    "<<=", ">>=", "<<", ">>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    "+", "-", "*", "/", "%",
    "&", "|", "^", "~", "=", ",", "++", "--",
})


def _strip_outer_parens(expr: str) -> str:
    cur = expr.strip()
    while cur.startswith("(") and cur.endswith(")"):
        if _find_matching_paren(cur, 0, max_len=len(cur) + 1) == len(cur) - 1:
            cur = cur[1:-1].strip()
        else:
            break
    return cur


def _split_top_level_op(expr: str, op: str) -> list[str]:
    """Split `expr` on `op` (`||` or `&&`) only at paren/bracket depth 0."""
    parts: list[str] = []
    depth_p = 0
    depth_b = 0
    start = 0
    i = 0
    n = len(expr)
    op_len = len(op)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        elif depth_p == 0 and depth_b == 0 and expr.startswith(op, i):
            parts.append(expr[start:i].strip())
            i += op_len
            start = i
            continue
        i += 1
    parts.append(expr[start:].strip())
    return parts


def _top_level_ops(expr: str) -> list[str]:
    """Return operators appearing at paren/bracket depth 0 in `expr`."""
    ops: list[str] = []
    depth_p = 0
    depth_b = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth_p += 1
            i += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
            i += 1
        elif ch == "[":
            depth_b += 1
            i += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
            i += 1
        elif depth_p == 0 and depth_b == 0:
            m = _TOP_OP_RE.match(expr, i)
            if m:
                ops.append(m.group(0))
                i = m.end()
            else:
                i += 1
        else:
            i += 1
    return ops


def _is_bool_01_expr(expr: str) -> bool:
    cur = _strip_outer_parens(expr)
    if not cur:
        return False
    if _BOOL_LIT_RE.fullmatch(cur):
        return True

    # Ternary at top level: only allow when both branches are strictly 0/1/true/false literals.
    depth_p = 0
    depth_b = 0
    q_idx = -1
    colon_idx = -1
    nested_q = False
    for i, ch in enumerate(cur):
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        elif depth_p == 0 and depth_b == 0:
            if ch == "?":
                if q_idx < 0:
                    q_idx = i
                else:
                    nested_q = True
            elif ch == ":" and q_idx >= 0 and colon_idx < 0:
                colon_idx = i
    if q_idx >= 0:
        if nested_q or colon_idx < 0:
            return False
        then_part = _strip_outer_parens(cur[q_idx + 1 : colon_idx])
        else_part = _strip_outer_parens(cur[colon_idx + 1 :])
        return bool(_BOOL_LIT_RE.fullmatch(then_part) and _BOOL_LIT_RE.fullmatch(else_part))

    or_parts = _split_top_level_op(cur, "||")
    if len(or_parts) > 1:
        return all(_is_bool_01_expr(p) for p in or_parts)

    and_parts = _split_top_level_op(cur, "&&")
    if len(and_parts) > 1:
        return all(_is_bool_01_expr(p) for p in and_parts)

    ops = _top_level_ops(cur)
    if not ops:
        return False
    if any(op in {"=", ",", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "++", "--"} for op in ops):
        return False
    # Leading unary `!` yields strictly 0/1 when no non-boolean top-level operators follow.
    if cur.startswith("!") and not cur.startswith("!="):
        rest_ops = ops[1:]
        if not any(op in _NON_BOOL_OPS for op in rest_ops):
            return True
    # Pure comparison (e.g. `p[i] == 'a'`, `(p[i] & 0xC0) == 0x80`, `(unsigned char)p[i] >= 0x80U`).
    # Reject expressions without a top-level comparison operator such as `p[0] >> 4`, `s->count`,
    # or `n + (a < b)`.
    has_cmp = any(op in _CMP_OPS for op in ops)
    if not has_cmp:
        return False
    if any(op in _NON_BOOL_OPS for op in ops):
        # Allow a comparison only when no arithmetic/bitwise/shift operator sits at the top level.
        return False
    return True


def _is_bool_or_01_predicate(body_masked: str, ret_kind: str) -> bool:
    """Return True if function returns `bool` or strictly 0/1/true/false predicate expressions."""
    if ret_kind == "bool":
        return True
    returns = [m.group(1).strip() for m in re.finditer(r"\breturn(?:\s+|\s*(?=\())([^;]+);", body_masked)]
    if not returns:
        return False
    return all(_is_bool_01_expr(expr) for expr in returns)


def _should_skip_c_ast(raw_text: str) -> bool:
    """Fast pre-filter: skip `clang -ast-dump=json` when no non-main function body has loops or indexing."""
    masked = _mask_c_comments_and_strings(raw_text)
    if "{" not in masked:
        return True
    has_loop = bool(re.search(r"\b(?:for|while)\s*\(", masked))
    has_index = bool(re.search(r"\[[A-Za-z0-9_+\s]+\]", masked))
    if not has_loop and not has_index:
        return True
    # If there is a `main(...) { ... }` and removing its body leaves no other `{`, AST scan would yield [].
    m_main = re.search(r"(?:^|\n)[ \t]*(?:int|void)[ \t]+main[ \t]*\(", masked)
    if m_main:
        open_p = m_main.end() - 1
        close_p = _find_matching_paren(masked, open_p)
        if close_p >= 0:
            open_b = _find_c_func_body_open(masked, close_p + 1)
            if open_b >= 0:
                close_b = _find_matching_brace(masked, open_b)
                if close_b >= 0:
                    outside = masked[:open_b] + masked[close_b + 1 :]
                    if "{" not in outside:
                        return True
    return False


def _classify_byte_ptr_params(params: str, typedef_map: dict[str, str] | None = None) -> tuple[list[str], list[str]]:
    """Return `(all_byte_ptr_names, writable_byte_ptr_names)` from a C parameter list.

    Distinguishes pointer-to-const (`const uint8_t *p`, `uint8_t const *p`,
    `const uint8_t * const p`, `const uint8_t p[]`) from writable byte buffers
    (`uint8_t *p`, `uint8_t * const p`, `uint8_t p[static 16]`).
    Rejects pointer-to-pointer (`uint8_t **p`) and arrays of pointers (`uint8_t *p[16]`).
    """
    all_ptrs: list[str] = []
    writable_ptrs: list[str] = []
    qualifiers = {"const", "restrict", "__restrict", "__restrict__", "volatile", "static"}
    for raw_p in params.split(","):
        p = raw_p.strip()
        if not p:
            continue
        has_brackets = "[" in p and "]" in p
        head = p.split("[", 1)[0] if has_brackets else p
        if "*" in head:
            if has_brackets:
                continue  # Reject array of pointers like `uint8_t *ptrs[4]`
            before_star, after_star = head.split("*", 1)
            if "*" in after_star:
                continue
            resolved_before = _resolve_typedef_type(before_star.strip(), typedef_map)
            if not re.search(r"\b(?:uint8_t|unsigned\s+char|signed\s+char|char)\b", resolved_before):
                continue
            is_const_target = bool(re.search(r"\bconst\b", resolved_before))
            tokens = [tok for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", after_star) if tok not in qualifiers]
            name = tokens[-1] if tokens else ""
            all_ptrs.append(name)
            if not is_const_target and name:
                writable_ptrs.append(name)
        elif has_brackets:
            # Split off parameter name before checking typedef
            parts = head.split()
            if not parts:
                continue
            name = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", parts[-1])
            param_name = name[-1] if name else ""
            type_part = head[: head.rfind(parts[-1])].strip()
            resolved_type = _resolve_typedef_type(type_part, typedef_map)
            if not re.search(r"\b(?:uint8_t|unsigned\s+char|signed\s+char|char)\b", resolved_type):
                continue
            is_const_target = bool(re.search(r"\bconst\b", resolved_type))
            if param_name:
                all_ptrs.append(param_name)
                if not is_const_target:
                    writable_ptrs.append(param_name)
    return all_ptrs, writable_ptrs


def _writes_to_param(body_masked: str, name: str) -> bool:
    """Return True if `body_masked` contains a write to byte-pointer parameter `name`."""
    esc = re.escape(name)
    idx_pat = r"\[(?:[^\[\]]|\[[^\[\]]*\])+\]"
    # dst[i] = ... (excluding ==), dst[idx[i]] = ..., dst[i] += ..., dst[i]++, ++dst[i]
    if re.search(rf"\b{esc}\s*{idx_pat}\s*(?:[+\-|^&*/%]|<<|>>)?=(?!=)", body_masked):
        return True
    if re.search(rf"\b{esc}\s*{idx_pat}\s*(?:\+\+|--)", body_masked):
        return True
    if re.search(rf"(?:\+\+|--)\s*{esc}\s*{idx_pat}", body_masked):
        return True
    # *dst = ..., *dst++ = ..., *(dst + i) = ..., (*dst)++
    if re.search(rf"\*\s*(?:\(\s*)?{esc}(?:\s*\+\s*[^)]+)?(?:\s*\))?\s*(?:\+\+|--)?\s*(?:[+\-|^&*/%]|<<|>>)?=(?!=)", body_masked):
        return True
    if re.search(rf"\(\s*\*\s*{esc}\s*\)\s*(?:\+\+|--)", body_masked):
        return True
    # memcpy(dst, ...), memmove(dst, ...), memset(dst, ...)
    if re.search(rf"\b(?:memcpy|memmove|memset)\s*\(\s*{esc}\b", body_masked):
        return True
    return False


def _has_no_symlink_components(path: Path, anchor: Path | None = None) -> bool:
    """Check that `path` and every component below `anchor` (if given) are not symlinks."""
    try:
        path.lstat()
    except OSError:
        return False
    if path.is_symlink():
        return False
    if anchor is not None:
        try:
            rel_parts = path.relative_to(anchor).parts
        except ValueError:
            rel_parts = ()
        cur = anchor
        for part in rel_parts:
            cur = cur / part
            try:
                st = cur.lstat()
            except OSError:
                return False
            if stat.S_ISLNK(st.st_mode):
                return False
    return True


def _is_non_symlink_dir(p: Path, anchor: Path | None = None) -> bool:
    if not _has_no_symlink_components(p, anchor=anchor):
        return False
    try:
        st = p.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode)


def _is_non_symlink_file(p: Path, anchor: Path | None = None) -> bool:
    if not _has_no_symlink_components(p, anchor=anchor):
        return False
    try:
        st = p.lstat()
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


def _find_project_root(base_dir: Path, max_up: int = 6) -> Path:
    """Walk upward from `base_dir` (bounded, symlink-free) to locate a project root marker."""
    cur = base_dir
    for _ in range(max_up + 1):
        if any((cur / marker).exists() for marker in _PROJECT_MARKERS):
            return cur
        parent = cur.parent
        if parent == cur or not _is_non_symlink_dir(parent):
            break
        cur = parent
    return base_dir


def _extract_compdb_include_dirs(entry: dict, project_root: Path | None = None) -> list[Path]:
    """Extract include dirs in Clang search order (`-I` -> `-iquote` -> `-isystem`), rejecting symlinks."""
    raw_dir = entry.get("directory")
    if not isinstance(raw_dir, str) or not raw_dir:
        return []
    entry_dir = Path(raw_dir)
    entry_anchor = project_root if (project_root is not None and str(entry_dir).startswith(str(project_root))) else None
    if not _is_non_symlink_dir(entry_dir, anchor=entry_anchor):
        return []
    argv: list[str]
    if isinstance(entry.get("arguments"), list):
        argv = [str(a) for a in entry["arguments"]]
    elif isinstance(entry.get("command"), str):
        try:
            argv = shlex.split(entry["command"])
        except ValueError:
            return []
    else:
        return []
    iquote_dirs: list[Path] = []
    i_dirs: list[Path] = []
    isystem_dirs: list[Path] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        kind: str | None = None
        inc_val: str | None = None
        if tok in ("-iquote", "-I", "-isystem") and i + 1 < len(argv):
            kind = tok
            inc_val = argv[i + 1]
            i += 2
        elif tok.startswith("-I") and len(tok) > 2:
            kind = "-I"
            inc_val = tok[2:]
            i += 1
        elif tok.startswith("-iquote") and len(tok) > 7:
            kind = "-iquote"
            inc_val = tok[7:]
            i += 1
        elif tok.startswith("-isystem") and len(tok) > 8:
            kind = "-isystem"
            inc_val = tok[8:]
            i += 1
        else:
            i += 1
        if inc_val and kind:
            raw_cand = Path(inc_val)
            if not raw_cand.is_absolute():
                # Check each relative component from entry_dir downward for symlinks (even through '..')
                cur = entry_dir
                sym_bad = False
                for part in raw_cand.parts:
                    if part in ("", "."):
                        continue
                    cur = cur / part
                    if part != "..":
                        try:
                            if stat.S_ISLNK(cur.lstat().st_mode):
                                sym_bad = True
                                break
                        except OSError:
                            sym_bad = True
                            break
                if sym_bad or not _is_non_symlink_dir(cur):
                    continue
                resolved = cur.resolve()
            else:
                anchor = project_root if (project_root is not None and str(raw_cand).startswith(str(project_root))) else None
                if not _is_non_symlink_dir(raw_cand, anchor=anchor):
                    continue
                resolved = raw_cand.resolve()
            if kind == "-iquote":
                iquote_dirs.append(resolved)
            elif kind == "-I":
                i_dirs.append(resolved)
            else:
                isystem_dirs.append(resolved)
    # Keep -I ahead of -iquote when flattening to `-I` flags so `#include <...>` is not shadowed by `-iquote`.
    return i_dirs + iquote_dirs + isystem_dirs


def _check_explicit_path_no_symlinks(p: Path, anchor: Path | None = None) -> None:
    if stat.S_ISLNK(p.lstat().st_mode):
        raise ValueError(f"refusing symlink: {p}")
    if p.is_absolute():
        if anchor is None or not p.is_relative_to(anchor):
            return
        current = anchor
        parts = p.relative_to(anchor).parts
    else:
        current = Path.cwd()
        parts = p.parts
    for part in parts[:-1]:
        current /= part
        if part != ".." and stat.S_ISLNK(current.lstat().st_mode):
            raise ValueError(f"refusing symlink: {current}")


def _read_explicit_compdb(path: Path) -> list:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"compile_commands.json is not a regular file: {path}")
    if info.st_size > MAX_COMPDB_BYTES:
        raise ValueError(f"compile_commands.json exceeds {MAX_COMPDB_BYTES} bytes: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"invalid compile_commands.json: {path}: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"compile_commands.json must be a JSON array: {path}")
    for idx, entry in enumerate(data):
        error = f"invalid entry #{idx} in compile_commands.json"
        if not isinstance(entry, dict):
            raise ValueError(f"{error}: expected an object")
        for key in ("file", "directory"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise ValueError(f"{error}: expected non-empty {key}")
        if "arguments" not in entry and "command" not in entry:
            raise ValueError(f"{error}: missing arguments or command")
        if "arguments" in entry:
            args = entry["arguments"]
            if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
                raise ValueError(f"{error}: expected an array of strings for arguments")
        if "command" in entry:
            if not isinstance(entry["command"], str) or not entry["command"].strip():
                raise ValueError(f"{error}: expected non-empty command")
            try:
                shlex.split(entry["command"])
            except ValueError as exc:
                raise ValueError(f"{error}: malformed command: {exc}") from exc
    return data


def _load_compdb_includes(
    base_dir: Path, project_root: Path, *, explicit_compdb: Path | None = None, explicit_data: list | None = None
) -> tuple[dict[Path, list[Path]], list[Path]]:
    """Load per-file and subtree include directories from `compile_commands.json` if present."""
    by_file: dict[Path, list[Path]] = {}
    subtree_incs: list[Path] = []
    seen_subtree: set[Path] = set()
    if explicit_compdb is not None:
        data = explicit_data if explicit_data is not None else _read_explicit_compdb(explicit_compdb)
    else:
        candidates: list[tuple[Path, Path]] = [
            (base_dir / "compile_commands.json", base_dir),
            (base_dir / "build" / "compile_commands.json", base_dir),
        ]
        if project_root != base_dir:
            candidates.extend(
                [
                    (project_root / "compile_commands.json", project_root),
                    (project_root / "build" / "compile_commands.json", project_root),
                ]
            )
        for compdb, anchor in candidates:
            if not _is_non_symlink_file(compdb, anchor=anchor):
                continue
            try:
                data = json.loads(compdb.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, list):
                continue
            break
        else:
            return by_file, subtree_incs
    for entry in data:
        if not isinstance(entry, dict):
            continue
        raw_file = entry.get("file")
        raw_dir = entry.get("directory")
        if not isinstance(raw_file, str) or not isinstance(raw_dir, str):
            continue
        fp = Path(raw_file)
        if not fp.is_absolute():
            fp = (Path(raw_dir) / fp).resolve()
        else:
            fp = fp.resolve()
        incs = _extract_compdb_include_dirs(entry, project_root=project_root)
        if not incs:
            continue
        by_file[fp] = incs
        try:
            fp.relative_to(base_dir)
            in_base = True
        except ValueError:
            in_base = False
        if in_base:
            for d in incs:
                if d not in seen_subtree:
                    seen_subtree.add(d)
                    subtree_incs.append(d)
    return by_file, subtree_incs


def _build_header_index(project_root: Path, max_files: int = 20000) -> dict[str, list[Path]]:
    """Build a bounded, symlink-free basename -> paths index of headers under `project_root`."""
    index: dict[str, list[Path]] = {}
    seen = 0
    for dirpath, dirnames, filenames in os.walk(project_root, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in DEFAULT_EXCLUDE_DIRS and not d.startswith(".") and not (Path(dirpath) / d).is_symlink()
        )
        for fname in sorted(filenames):
            fp = Path(dirpath) / fname
            if fp.suffix.lower() not in _HEADER_INDEX_EXTS:
                continue
            if not _is_non_symlink_file(fp):
                continue
            index.setdefault(fname, []).append(fp)
            seen += 1
            if seen >= max_files:
                return index
    return index


def _infer_file_include_dirs(
    fp: Path,
    raw: str,
    base_dir: Path,
    base_includes: list[str],
    compdb_by_file: dict[Path, list[Path]],
    compdb_subtree_incs: list[Path],
    header_index: dict[str, list[Path]],
    explicit_includes: list[Path] | None = None,
) -> list[str]:
    """Infer `-I` include directories (relative to `base_dir`) needed to compile `fp`."""
    out: list[str] = []
    seen: set[str] = set()

    def _add_dir(d: Path) -> None:
        if d.resolve() == fp.parent.resolve():
            return
        rel = os.path.relpath(d, base_dir)
        safe_rel = _safe_cli_path(rel)
        if safe_rel not in seen:
            seen.add(safe_rel)
            out.append(safe_rel)

    for directory in explicit_includes or []:
        rel = _safe_cli_path(os.path.relpath(directory, base_dir))
        if rel not in seen:
            seen.add(rel)
            out.append(rel)

    # Preserve build search order ahead of heuristic directories.
    fp_resolved = fp.resolve()
    if fp_resolved in compdb_by_file:
        for d in compdb_by_file[fp_resolved]:
            _add_dir(d)
    elif compdb_subtree_incs:
        for d in compdb_subtree_incs:
            _add_dir(d)

    for rel in base_includes:
        safe_rel = _safe_cli_path(rel)
        if safe_rel not in seen:
            seen.add(safe_rel)
            out.append(safe_rel)

    if header_index:
        no_comments = _strip_c_comments(raw)
        for m in _C_INCLUDE_RE.finditer(no_comments):
            inc_name = m.group(1).strip()
            if not inc_name or inc_name.startswith("/"):
                continue
            if (fp.parent / inc_name).is_file():
                continue
            inc_parts = Path(inc_name).parts
            if not inc_parts or ".." in inc_parts:
                continue
            cands = header_index.get(inc_parts[-1], [])
            roots: list[Path] = []
            for cand in cands:
                if len(cand.parts) >= len(inc_parts) and cand.parts[-len(inc_parts) :] == inc_parts:
                    root_dir = cand
                    for _ in inc_parts:
                        root_dir = root_dir.parent
                    roots.append(root_dir)
            if not roots:
                continue
            # Prefer common include dir names, then shortest relative path from fp.parent
            def _rank(d: Path) -> tuple[int, int, str]:
                common_bias = 0 if d.name in _COMMON_INC_DIR_NAMES else 1
                rel_from_fp = os.path.relpath(d, fp.parent)
                return (common_bias, len(Path(rel_from_fp).parts), str(d))

            roots.sort(key=_rank)
            _add_dir(roots[0])

    return out


def _find_matching_brace(masked: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(masked)):
        ch = masked[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _mask_rust_comments_and_strings(src: str) -> str:
    """Replace Rust comments and string literals with spaces (preserving newlines and offsets)."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            out.append(" ")
            out.append(" ")
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out.append(" ")
                    out.append(" ")
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out.append(" ")
                    out.append(" ")
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
            continue
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if src[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _analyze_c_file(
    path: Path,
    rel_path: str,
    include_dirs: list[str] | None = None,
    raw_text: str | None = None,
) -> list[ScanFinding]:
    if raw_text is not None:
        raw = raw_text
    else:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
    masked = _mask_c_comments_and_strings(raw)
    typedef_map = _extract_simple_typedefs(raw)
    is_cpp_file = _is_cpp_source(path, raw)
    findings: list[ScanFinding] = []
    for m in _C_FUNC_HEAD_RE.finditer(masked):
        fn_name = m.group(1)
        if fn_name in ("main", "if", "for", "while", "switch"):
            continue
        open_paren = m.end() - 1
        close_paren = _find_matching_paren(masked, open_paren)
        if close_paren < 0:
            continue
        open_idx = _find_c_func_body_open(masked, close_paren + 1)
        if open_idx < 0:
            continue
        params = masked[open_paren + 1 : close_paren]
        all_byte_ptrs, writable_byte_ptrs = _classify_byte_ptr_params(params, typedef_map=typedef_map)
        if not all_byte_ptrs:
            continue
        close_idx = _find_matching_brace(masked, open_idx)
        if close_idx < 0:
            continue
        body_raw = raw[open_idx : close_idx + 1]
        body_masked = masked[open_idx : close_idx + 1]
        body_no_comments = _strip_c_comments(body_raw)
        ret_header = masked[m.start() : m.start(1)]
        line_no = raw.count("\n", 0, m.start(1)) + 1
        has_loop = bool(re.search(r"\b(?:for|while)\s*\(", body_masked))
        already_simd = bool(_SIMD_MARKER_RE.search(body_masked))

        signals: list[str] = []
        score = 0
        has_len_param = bool(re.search(r"\b(?:size_t|int|unsigned|uint32_t|uint64_t)\s+[A-Za-z_]", params))
        has_out_ptr = any(_writes_to_param(body_masked, name) for name in writable_byte_ptrs)
        is_bool_ret = bool(re.search(r"\b(?:bool|_Bool)\b", ret_header))
        is_bool_pred = _is_bool_or_01_predicate(body_masked, "bool" if is_bool_ret else "int")
        is_void_ret = bool(re.search(r"\bvoid\b", ret_header)) and "*" not in ret_header
        returns_idx = bool(re.search(r"\breturn\s+(?:i|j|k|pos|idx|off|offset)\b", body_masked)) and not is_bool_pred
        has_fixed_w = bool(re.search(r"\b(?:16|32|64)U?\b", body_masked))
        has_byte_index = bool(re.search(r"\[[A-Za-z0-9_+\s]+\]", body_masked))

        if not has_loop and not has_byte_index:
            continue

        if has_loop:
            score += 25
            signals.append("byte_loop")
        if has_byte_index:
            score += 10
            signals.append("byte_indexing")

        # Domain pattern detection
        is_digits = bool(
            re.search(r"('0'|0x30|48).{0,30}('9'|0x39|57)", body_no_comments)
            or re.search(r"\*\s*10U?\s*\+", body_no_comments)
        )
        is_utf8 = bool(
            re.search(r"\b0x(?:80|C0|C2|E0|F0|F4)\b", body_no_comments, re.IGNORECASE)
            and len(re.findall(r"\b0x(?:80|BF|C0|C2|E0|ED|F0|F4)\b", body_no_comments, re.IGNORECASE)) >= 2
        )
        is_base64 = bool(
            re.search(r"('A'|0x41).{0,40}('Z'|0x5A)", body_no_comments)
            and re.search(r"('a'|0x61).{0,40}('z'|0x7A)", body_no_comments)
            and ("'+'" in body_no_comments or "'/'" in body_no_comments or "base64" in fn_name.lower())
        )
        is_json_or_esc = bool(
            ("0x20" in body_no_comments or "< 32" in body_no_comments or "<= 31" in body_no_comments)
            and (
                "'\"'" in body_no_comments
                or "0x22" in body_no_comments
                or "'\\\\'" in body_no_comments
                or "0x5C" in body_no_comments
            )
        )
        is_lut = bool(re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[A-Za-z0-9_]+\s*\]\s*\]", body_masked))
        is_count = bool(re.search(r"\+\+|--|\+=\s*1", body_masked) and re.search(r"\bsize_t\b|\buint(?:32|64)_t\b", ret_header))
        eq_cmps = len(re.findall(r"==\s*(?:'[^']+'|0x[0-9A-Fa-f]+|\d+)", body_no_comments))
        is_memchr_multi = eq_cmps >= 2

        category = "byte_scan"
        if is_utf8:
            category = "utf8_validate"
            score += 35
            signals.append("utf8_byte_ranges")
        elif is_base64:
            category = "base64_scan_or_decode"
            score += 35
            signals.append("base64_alphabet")
        elif is_digits:
            category = "digit_parse_or_scan"
            score += 30
            signals.append("ascii_digits")
        elif is_json_or_esc:
            category = "json_escape_scan"
            score += 30
            signals.append("control_and_quote_escape")
        elif is_lut and has_out_ptr:
            category = "lut_transform"
            score += 35
            signals.append("256B_table_transform")
        elif is_memchr_multi:
            category = "memchr_multi"
            score += 25
            signals.append(f"multi_byte_eq({eq_cmps})")
        elif re.search(r"\b0x80U?\b|\b0x7FU?\b|>= 128", body_no_comments, re.IGNORECASE):
            category = "ascii_scan"
            score += 25
            signals.append("ascii_msb_check")

        if has_out_ptr and category == "byte_scan":
            category = "byte_transform"
            score += 20
            signals.append("output_buffer")
        if has_fixed_w and not has_len_param:
            score += 15
            signals.append("fixed_width_block")
        elif has_len_param:
            score += 10
            signals.append("arbitrary_length_span")

        if already_simd:
            score = max(10, score - 25)
            signals.append("already_uses_simd")

        # Build concrete recommended argv & safely quoted shell command
        cli_path = _safe_cli_path(rel_path)
        param_list = [p.strip() for p in params.split(",") if p.strip() and p.strip() != "void"]
        if any(p == "..." or p.endswith("...") for p in param_list):
            continue
        param_count = len(param_list)
        int_param_count = sum(
            1
            for p in param_list
            if "*" not in p
            and "[" not in p
            and re.search(r"\b(?:size_t|ssize_t|ptrdiff_t|uint(?:32|64)_t|int(?:32|64)_t|unsigned|int)\b", p)
        )
        p3_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", param_list[2]) if param_count == 3 else []
        p3_tok = p3_tokens[-1].lower() if p3_tokens else ""
        is_three_param_start = (
            not has_out_ptr
            and len(all_byte_ptrs) == 1
            and param_count == 3
            and int_param_count == 2
            and p3_tok not in {"len", "length", "n", "size", "count", "cap", "limit", "needle", "ch", "c", "byte"}
        )
        extraction_needed = False
        notes: list[str] = []
        sig_kind = ""
        if has_out_ptr and has_len_param:
            argv = ["pulse-opt", "suggest-span-transform", cli_path, "--fn", fn_name, "--bytes", "16"]
            sig_kind = "span_transform"
            if param_count != 3:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 3: in, out, len); extract to standalone kernel")
            if not is_void_ret:
                extraction_needed = True
                notes.append("function returns non-void value while suggest-span-transform generates void; extract pure transform kernel")
        elif has_out_ptr:
            argv = ["pulse-opt", "suggest-transform", cli_path, "--fn", fn_name, "--bytes", "16"]
            sig_kind = "fixed_transform"
            if param_count != 2:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 2: in, out); extract to standalone kernel")
            if not is_void_ret:
                extraction_needed = True
                notes.append("function returns non-void value while suggest-transform generates void; extract pure transform kernel")
        elif is_three_param_start:
            sig_kind = "span_start_offset"
            signals.append("three_param_start_offset")
            argv = [
                "pulse-opt",
                "extract-kernel",
                cli_path,
                "--fn",
                fn_name,
                "--fixed-width",
                "16",
                "--start-arg",
                "0",
                "--out",
                "build/popt_kernel.h",
            ]
        elif has_len_param:
            if is_bool_pred:
                sig_kind = "span_bool"
                if is_bool_ret:
                    argv = ["pulse-opt", "suggest-span", cli_path, "--fn", fn_name, "--bytes", "16"]
                else:
                    argv = []
                    extraction_needed = True
                    notes.append(
                        "non-bool 0/1 predicate requires extracting a bool-returning wrapper "
                        "(`bool fn(const uint8_t *p, size_t len)`) before running `pulse-opt suggest-span`"
                    )
            elif is_count and not is_memchr_multi and not returns_idx:
                argv = ["pulse-opt", "suggest-span-count", cli_path, "--fn", fn_name, "--bytes", "16"]
                sig_kind = "span_count"
            elif returns_idx or (is_memchr_multi and not is_bool_pred):
                argv = ["pulse-opt", "suggest-span-index", cli_path, "--fn", fn_name, "--bytes", "16"]
                sig_kind = "span_index"
            else:
                sig_kind = "span_bool"
                if is_bool_ret:
                    argv = ["pulse-opt", "suggest-span", cli_path, "--fn", fn_name, "--bytes", "16"]
                else:
                    argv = []
                    extraction_needed = True
                    notes.append(
                        "non-bool 0/1 predicate requires extracting a bool-returning wrapper "
                        "(`bool fn(const uint8_t *p, size_t len)`) before running `pulse-opt suggest-span`"
                    )
            if param_count != 2:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 2: p, len); extract to standalone kernel")
        else:
            red = "first" if (not is_bool_pred and (returns_idx or is_memchr_multi)) else "auto"
            sig_kind = "fixed_scan"
            argv = [
                "pulse-opt",
                "suggest",
                cli_path,
                "--fn",
                fn_name,
                "--reduction",
                red,
                "--evidence",
                "user-asserted",
                "--emit-cbmc-harness",
                "--out",
                "build/popt_out",
            ]
            if param_count != 1:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 1: p); extract to standalone kernel")

        if is_cpp_file:
            extraction_needed = True
            signals.append("cpp_function")
            notes.append("C++ function requires extraction to a standalone C kernel before running pulse-opt suggest*")
            argv = ["pulse-opt", "extract-kernel", cli_path, "--fn", fn_name, "--out", "build/popt_kernel.h"]
            if sig_kind == "span_start_offset":
                argv.extend(["--fixed-width", "16", "--start-arg", "0"])
        elif sig_kind != "span_start_offset" and argv:
            for inc in include_dirs or []:
                argv.extend(["-I", inc])
        if path.suffix.lower() == ".c":
            notes.append("if TU links external symbols, extract kernel into a self-contained header before running")
        if extraction_needed:
            signals.append("extraction_needed")

        findings.append(
            ScanFinding(
                path=rel_path,
                line=line_no,
                lang="c",
                fn_name=fn_name,
                category=category,
                score=min(100, score),
                already_simd=already_simd,
                signals=signals,
                recommended_argv=argv,
                recommended_cmd=shlex.join(argv),
                extraction_needed=extraction_needed,
                note="; ".join(notes),
                signature_kind=sig_kind,
            )
        )
    return findings


def _ast_type_str(node: dict) -> str:
    t = node.get("type")
    if not isinstance(t, dict):
        return ""
    return str(t.get("desugaredQualType") or t.get("qualType") or "")


def _collect_typedef_map(nodes: list[dict]) -> dict[str, str]:
    """Collect `typedef_name -> underlying_qual_type` from a Clang JSON AST."""
    tmap: dict[str, str] = {}
    stack = list(nodes)
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        if node.get("kind") == "TypedefDecl":
            name = str(node.get("name") or "")
            ty = _ast_type_str(node)
            if name and ty and ty != name:
                tmap[name] = ty
        inner = node.get("inner")
        if isinstance(inner, list):
            stack.extend(inner)
    return tmap


def _resolve_typedef_type(ty: str, typedef_map: dict[str, str] | None, max_depth: int = 8) -> str:
    """Resolve chained typedef aliases while preserving `const` on pointee vs pointer."""
    s = " ".join(ty.split())
    if not typedef_map or not s:
        return s
    for _ in range(max_depth):
        # 1. Exact typedef match (e.g. `MD_CHAR`, `MD_SIZE`, `my_cstr_t`)
        if s in typedef_map:
            nxt = " ".join(typedef_map[s].split())
            if nxt == s:
                break
            s = nxt
            continue
        # 2. Qualified non-pointer typedef (e.g. `const utf8_int8_t`, `const my_cstr_t`)
        m_q = re.match(r"^((?:(?:const|volatile|restrict|__restrict|__restrict__)\s+)+)([A-Za-z_][A-Za-z0-9_]*)(.*)$", s)
        if m_q and m_q.group(2) in typedef_map:
            quals, ident, rest = m_q.group(1), m_q.group(2), m_q.group(3)
            target = " ".join(typedef_map[ident].split())
            if target == ident:
                break
            if "*" in target and not rest.strip().startswith("*"):
                # `const my_ptr_t` makes the pointer itself const, NOT the pointee.
                s = f"{target} {quals.strip()}{rest}"
            else:
                s = f"{quals}{target}{rest}"
            s = " ".join(s.split())
            continue
        # 3. Trailing-const pointee typedef (e.g. `utf8_int8_t const *`)
        m_tq = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s+((?:(?:const|volatile|restrict|__restrict|__restrict__)\s+)*\*.*)$", s)
        if m_tq and m_tq.group(1) in typedef_map:
            ident, rest = m_tq.group(1), m_tq.group(2)
            target = " ".join(typedef_map[ident].split())
            if target == ident:
                break
            s = f"{target} {rest}"
            s = " ".join(s.split())
            continue
        # 4. Unqualified pointer to typedef (e.g. `utf8_int8_t *`)
        m_p = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\*.*)$", s)
        if m_p and m_p.group(1) in typedef_map:
            ident, rest = m_p.group(1), m_p.group(2)
            target = " ".join(typedef_map[ident].split())
            if target == ident:
                break
            s = f"{target} {rest}"
            s = " ".join(s.split())
            continue
        break
    return s


def _ast_is_byte_ptr_type(ty: str, typedef_map: dict[str, str] | None = None) -> tuple[bool, bool]:
    """Return (is_byte_ptr, is_writable_byte_ptr) from a Clang qualType (resolving typedefs)."""
    s = _resolve_typedef_type(ty, typedef_map)
    if "**" in s or ")(" in s:
        return False, False
    m = re.match(
        r"^(const\s+|volatile\s+)*(?:unsigned\s+char|signed\s+char|char|uint8_t|int8_t)"
        r"(?:\s+(?:const|volatile))*\s*\*(?:\s*(?:const|volatile|restrict|__restrict|__restrict__))*$",
        s,
    )
    if not m:
        return False, False
    before_star = s.split("*", 1)[0]
    is_const_pointee = bool(re.search(r"\bconst\b", before_star))
    return True, (not is_const_pointee)


def _ast_is_int_len_type(ty: str, typedef_map: dict[str, str] | None = None) -> bool:
    s = _resolve_typedef_type(ty, typedef_map)
    if "*" in s or "[" in s:
        return False
    return s in {
        "unsigned long",
        "unsigned long long",
        "long",
        "long long",
        "unsigned int",
        "int",
        "size_t",
        "ssize_t",
        "ptrdiff_t",
        "uint32_t",
        "uint64_t",
        "int32_t",
        "int64_t",
    }


def _ast_ret_kind(fn_ty: str, typedef_map: dict[str, str] | None = None) -> str:
    """Classify Clang FunctionProtoType return type into 'void' | 'bool' | 'int' | 'other'."""
    head = _resolve_typedef_type(fn_ty.split("(", 1)[0].strip(), typedef_map)
    if head == "void":
        return "void"
    if head in ("bool", "_Bool"):
        return "bool"
    if _ast_is_int_len_type(head, typedef_map) or head in ("unsigned char", "signed char", "char", "uint8_t", "uint16_t", "int16_t"):
        return "int"
    return "other"


def _build_clang_include_flags(
    src_parent: Path,
    base_dir: Path,
    explicit_includes: list[Path] | None,
    extra_include_dirs: list[str] | None,
    *,
    argv_includes: list[str] | None = None,
) -> list[str]:
    dirs = [*(explicit_includes or []), src_parent]
    dirs.extend(base_dir / inc for inc in (argv_includes or []))
    dirs.extend(base_dir / inc for inc in (extra_include_dirs or []))
    return list(dict.fromkeys(f"-I{directory.resolve()}" for directory in dirs))


def _run_clang_ast_json(
    src_resolved: Path,
    tc: Toolchain,
    *,
    is_cpp: bool,
    base_dir: Path,
    include_dirs: list[str] | None,
    timeout: int,
    explicit_includes: list[Path] | None = None,
) -> tuple[dict | None, str | None]:
    cmd = [str(tc.clang)]
    if tc.sdk_path:
        cmd.extend(["-isysroot", tc.sdk_path])
    cmd.extend(["-x", "c++" if is_cpp else "c", "-std=c++17" if is_cpp else "-std=gnu11"])
    cmd.extend(_build_clang_include_flags(src_resolved.parent, base_dir, explicit_includes, include_dirs))
    cmd.extend(["-Xclang", "-ast-dump=json", "-fsyntax-only", str(src_resolved)])
    res = _run_bounded(cmd, timeout=timeout)
    if res.timed_out or res.returncode != 0 or not res.stdout.strip():
        err = "ast_timeout" if res.timed_out else ((res.stderr or "").strip().splitlines()[:1] or ["ast_failed"])[0]
        return None, err
    try:
        return json.loads(res.stdout), None
    except ValueError as exc:
        return None, f"ast_json_error: {exc}"


def _analyze_c_file_ast(
    path: Path,
    rel_path: str,
    tc: Toolchain,
    *,
    base_dir: Path,
    include_dirs: list[str] | None = None,
    explicit_includes: list[Path] | None = None,
    raw_text: str | None = None,
    timeout: int = 5,
    filtered_reasons: list[dict] | None = None,
) -> tuple[list[ScanFinding] | None, str | None]:
    """Parse C/C++ file with Clang JSON AST to classify exact function signatures.

    Returns `(findings, None)` on AST success, or `(None, reason)` if Clang AST dump fails.
    """
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return None, str(exc)

    text_for_prefilter = raw_text if raw_text is not None else raw_bytes.decode("utf-8", errors="replace")
    if _should_skip_c_ast(text_for_prefilter):
        return [], None

    src_resolved = path.resolve()
    is_cpp = _is_cpp_source(path, text_for_prefilter)
    ast, ast_err = _run_clang_ast_json(
        src_resolved, tc, is_cpp=is_cpp, base_dir=base_dir, include_dirs=include_dirs, explicit_includes=explicit_includes, timeout=timeout
    )
    if ast is None and not is_cpp and path.suffix.lower() == ".h":
        # Fallback: retry ambiguous `.h` headers as C++17.
        ast_cpp, ast_cpp_err = _run_clang_ast_json(
            src_resolved, tc, is_cpp=True, base_dir=base_dir, include_dirs=include_dirs, explicit_includes=explicit_includes, timeout=timeout
        )
        if ast_cpp is not None:
            ast = ast_cpp
            ast_err = None
            is_cpp = True
        elif ast_err is None:
            ast_err = ast_cpp_err
    if ast is None:
        return None, ast_err

    ast_inner = ast.get("inner", [])
    typedef_map = _collect_typedef_map(ast_inner)
    # Also supplement with simple regex typedefs from the file itself in case Clang sugar omitted them.
    for k, v in _extract_simple_typedefs(text_for_prefilter).items():
        typedef_map.setdefault(k, v)

    findings: list[ScanFinding] = []
    cur_file: str | None = None

    def _collect_fn_decls(
        nodes: list[dict],
        ns_prefix: str = "",
        *,
        in_template: bool = False,
    ) -> list[tuple[dict, str, bool, bool, bool]]:
        nonlocal cur_file
        out_decls: list[tuple[dict, str, bool, bool, bool]] = []
        for node in nodes:
            if not isinstance(node, dict):
                continue
            loc = node.get("loc")
            if isinstance(loc, dict) and isinstance(loc.get("file"), str):
                f_str = loc["file"]
                cur_file = str(Path(f_str).resolve()) if Path(f_str).exists() else f_str
            rng = node.get("range")
            if isinstance(rng, dict) and isinstance(rng.get("begin"), dict) and isinstance(rng["begin"].get("file"), str):
                f_str = rng["begin"]["file"]
                cur_file = str(Path(f_str).resolve()) if Path(f_str).exists() else f_str

            kind = node.get("kind")
            if kind == "FunctionDecl" and cur_file == str(src_resolved):
                out_decls.append((node, ns_prefix, False, False, in_template))
            elif kind == "CXXMethodDecl" and cur_file == str(src_resolved):
                if node.get("isImplicit"):
                    continue
                is_static = str(node.get("storageClass") or "") == "static"
                out_decls.append((node, ns_prefix, True, is_static, in_template))
            elif kind == "FunctionTemplateDecl":
                out_decls.extend(_collect_fn_decls(node.get("inner") or [], ns_prefix, in_template=True))
            elif kind == "CXXRecordDecl":
                cls_name = str(node.get("name") or "")
                child_prefix = f"{ns_prefix}{cls_name}::" if cls_name else ns_prefix
                out_decls.extend(_collect_fn_decls(node.get("inner") or [], child_prefix, in_template=in_template))
            elif kind == "NamespaceDecl":
                ns_name = str(node.get("name") or "")
                child_prefix = f"{ns_prefix}{ns_name}::" if ns_name else ns_prefix
                out_decls.extend(_collect_fn_decls(node.get("inner") or [], child_prefix, in_template=in_template))
            elif kind == "LinkageSpecDecl":
                out_decls.extend(_collect_fn_decls(node.get("inner") or [], ns_prefix, in_template=in_template))
        return out_decls

    for node, ns_prefix, is_method, is_static_method, is_template in _collect_fn_decls(ast_inner):
        raw_fn_name = str(node.get("name") or "")
        fn_name = f"{ns_prefix}{raw_fn_name}" if ns_prefix else raw_fn_name
        if not raw_fn_name or raw_fn_name == "main":
            continue
        inner = node.get("inner") or []
        body_node = next((c for c in inner if isinstance(c, dict) and c.get("kind") == "CompoundStmt"), None)
        if body_node is None:
            continue

        params_nodes = [c for c in inner if isinstance(c, dict) and c.get("kind") == "ParmVarDecl"]
        param_infos: list[tuple[str, bool, bool, bool]] = []
        for pn in params_nodes:
            pname = str(pn.get("name") or "")
            pty = _ast_type_str(pn)
            is_bp, is_wbp = _ast_is_byte_ptr_type(pty, typedef_map)
            is_int = _ast_is_int_len_type(pty, typedef_map)
            param_infos.append((pname, is_bp, is_wbp, is_int))

        byte_ptrs = [p for p in param_infos if p[1]]
        if not byte_ptrs:
            continue

        b_rng = body_node.get("range") or {}
        b_beg = b_rng.get("begin") or {}
        b_end = b_rng.get("end") or {}
        off_beg = b_beg.get("offset")
        off_end = b_end.get("offset")
        if not (isinstance(off_beg, int) and isinstance(off_end, int) and 0 <= off_beg <= off_end < len(raw_bytes)):
            continue
        body_raw = raw_bytes[off_beg : off_end + 1].decode("utf-8", errors="replace")
        body_masked = _mask_c_comments_and_strings(body_raw)
        body_no_comments = _strip_c_comments(body_raw)
        line_no = raw_bytes[:off_beg].count(b"\n") + 1

        has_loop = bool(re.search(r"\b(?:for|while)\s*\(", body_masked))
        has_byte_index = bool(re.search(r"\[[A-Za-z0-9_+\s]+\]", body_masked))
        if not has_loop and not has_byte_index:
            continue

        already_simd = bool(_SIMD_MARKER_RE.search(body_masked))
        ret_kind = _ast_ret_kind(_ast_type_str(node), typedef_map)
        is_bool_pred = _is_bool_or_01_predicate(body_masked, ret_kind)
        writable_ptrs = [p[0] for p in param_infos if p[2] and p[0]]
        has_out_ptr = any(_writes_to_param(body_masked, name) for name in writable_ptrs)
        returns_idx = bool(re.search(r"\breturn\s+(?:i|j|k|pos|idx|off|offset)\b", body_masked)) and not is_bool_pred
        has_fixed_w = bool(re.search(r"\b(?:16|32|64)U?\b", body_masked))

        # Exact AST signature classification
        sig_kind = ""
        extraction_needed = False
        notes: list[str] = []
        p_cnt = len(param_infos)
        int_cnt = sum(1 for p in param_infos if p[3])

        if p_cnt == 1 and param_infos[0][1] and not has_out_ptr and ret_kind in ("int", "bool"):
            sig_kind = "fixed_scan"
        elif p_cnt == 2 and param_infos[0][1] and param_infos[1][3] and not has_out_ptr and ret_kind in ("int", "bool"):
            is_count_sig = bool(re.search(r"\+\+|--|\+=\s*1", body_masked) and ret_kind == "int")
            eq_cmps_tmp = len(re.findall(r"==\s*(?:'[^']+'|0x[0-9A-Fa-f]+|\d+)", body_no_comments))
            if is_bool_pred:
                sig_kind = "span_bool"
            elif is_count_sig and eq_cmps_tmp < 2 and not returns_idx:
                sig_kind = "span_count"
            elif returns_idx or (eq_cmps_tmp >= 2 and not is_bool_pred):
                sig_kind = "span_index"
            else:
                sig_kind = "span_bool"
        elif p_cnt == 3 and param_infos[0][1] and param_infos[1][3] and param_infos[2][3] and not has_out_ptr and ret_kind in ("int", "bool"):
            p3_name = param_infos[2][0]
            p3_low = p3_name.lower()
            looks_like_start = (
                p3_low in {"start", "off", "offset", "pos", "idx", "begin", "from", "i", "j", "k", "cur"}
                or "start" in p3_low
                or "off" in p3_low
                or (bool(p3_name) and bool(re.search(rf"(?<![=!<>])=\s*{re.escape(p3_name)}\b", body_masked)))
            )
            if not looks_like_start:
                if filtered_reasons is not None:
                    filtered_reasons.append(
                        {"path": rel_path, "fn_name": fn_name, "reason": f"3rd param {p3_name!r} is not a start offset"}
                    )
                continue
            sig_kind = "span_start_offset"
        elif p_cnt == 2 and param_infos[0][1] and param_infos[1][2] and has_out_ptr and ret_kind == "void":
            sig_kind = "fixed_transform"
        elif p_cnt == 3 and param_infos[0][1] and param_infos[1][2] and param_infos[2][3] and has_out_ptr and ret_kind == "void":
            sig_kind = "span_transform"
        else:
            if filtered_reasons is not None:
                filtered_reasons.append(
                    {
                        "path": rel_path,
                        "fn_name": fn_name,
                        "reason": f"incompatible signature (params={p_cnt}, ret={ret_kind})",
                    }
                )
            continue

        signals: list[str] = ["ast_typed"]
        score = 0
        if has_loop:
            score += 25
            signals.append("byte_loop")
        if has_byte_index:
            score += 10
            signals.append("byte_indexing")

        is_digits = bool(
            re.search(r"('0'|0x30|48).{0,30}('9'|0x39|57)", body_no_comments)
            or re.search(r"\*\s*10U?\s*\+", body_no_comments)
        )
        is_utf8 = bool(
            re.search(r"\b0x(?:80|C0|C2|E0|F0|F4)\b", body_no_comments, re.IGNORECASE)
            and len(re.findall(r"\b0x(?:80|BF|C0|C2|E0|ED|F0|F4)\b", body_no_comments, re.IGNORECASE)) >= 2
        )
        is_base64 = bool(
            re.search(r"('A'|0x41).{0,40}('Z'|0x5A)", body_no_comments)
            and re.search(r"('a'|0x61).{0,40}('z'|0x7A)", body_no_comments)
            and ("'+'" in body_no_comments or "'/'" in body_no_comments or "base64" in fn_name.lower())
        )
        is_json_or_esc = bool(
            ("0x20" in body_no_comments or "< 32" in body_no_comments or "<= 31" in body_no_comments)
            and (
                "'\"'" in body_no_comments
                or "0x22" in body_no_comments
                or "'\\\\'" in body_no_comments
                or "0x5C" in body_no_comments
            )
        )
        is_lut = bool(re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[A-Za-z0-9_]+\s*\]\s*\]", body_masked))
        eq_cmps = len(re.findall(r"==\s*(?:'[^']+'|0x[0-9A-Fa-f]+|\d+)", body_no_comments))
        is_memchr_multi = eq_cmps >= 2

        category = "byte_scan"
        if is_utf8:
            category = "utf8_validate"
            score += 35
            signals.append("utf8_byte_ranges")
        elif is_base64:
            category = "base64_scan_or_decode"
            score += 35
            signals.append("base64_alphabet")
        elif is_digits:
            category = "digit_parse_or_scan"
            score += 30
            signals.append("ascii_digits")
        elif is_json_or_esc:
            category = "json_escape_scan"
            score += 30
            signals.append("control_and_quote_escape")
        elif is_lut and has_out_ptr:
            category = "lut_transform"
            score += 35
            signals.append("256B_table_transform")
        elif is_memchr_multi:
            category = "memchr_multi"
            score += 25
            signals.append(f"multi_byte_eq({eq_cmps})")
        elif re.search(r"\b0x80U?\b|\b0x7FU?\b|>= 128", body_no_comments, re.IGNORECASE):
            category = "ascii_scan"
            score += 25
            signals.append("ascii_msb_check")

        if has_out_ptr and category == "byte_scan":
            category = "byte_transform"
            score += 20
            signals.append("output_buffer")
        if has_fixed_w and int_cnt == 0:
            score += 15
            signals.append("fixed_width_block")
        elif int_cnt > 0:
            score += 10
            signals.append("arbitrary_length_span")
        if sig_kind == "span_start_offset":
            signals.append("three_param_start_offset")
        if already_simd:
            score = max(10, score - 25)
            signals.append("already_uses_simd")

        cli_path = _safe_cli_path(rel_path)
        is_cpp_decl = is_cpp or is_method or is_template or bool(ns_prefix)
        if is_cpp_decl:
            extraction_needed = True
            signals.append("extraction_needed")
            if is_template:
                signals.append("cpp_template")
                notes.append("C++ function template requires instantiation and extraction to a standalone C kernel")
                argv = []
            elif is_method and not is_static_method:
                signals.append("cpp_method")
                notes.append("C++ non-static method requires extraction to a standalone C kernel")
                argv = []
            else:
                signals.append("cpp_function")
                notes.append("C++ function requires extraction to a standalone C kernel before running pulse-opt suggest*")
                argv = ["pulse-opt", "extract-kernel", cli_path, "--fn", raw_fn_name, "--out", "build/popt_kernel.h"]
                if sig_kind == "span_start_offset":
                    argv.extend(["--fixed-width", "16", "--start-arg", "0"])
        elif sig_kind == "fixed_scan":
            red = "first" if (not is_bool_pred and (returns_idx or is_memchr_multi)) else "auto"
            argv = [
                "pulse-opt", "suggest", cli_path, "--fn", fn_name,
                "--reduction", red, "--evidence", "user-asserted",
                "--emit-cbmc-harness", "--out", "build/popt_out",
            ]
        elif sig_kind == "span_bool":
            if ret_kind == "bool":
                argv = ["pulse-opt", "suggest-span", cli_path, "--fn", fn_name, "--bytes", "16"]
            else:
                argv = []
                extraction_needed = True
                signals.append("extraction_needed")
                notes.append(
                    "non-bool 0/1 predicate requires extracting a bool-returning wrapper "
                    "(`bool fn(const uint8_t *p, size_t len)`) before running `pulse-opt suggest-span`"
                )
        elif sig_kind == "span_start_offset":
            argv = [
                "pulse-opt", "extract-kernel", cli_path, "--fn", fn_name,
                "--fixed-width", "16", "--start-arg", "0", "--out", "build/popt_kernel.h",
            ]
        elif sig_kind == "span_index":
            argv = ["pulse-opt", "experimental", "suggest-span-index", cli_path, "--fn", fn_name, "--bytes", "16"]
        elif sig_kind == "span_count":
            argv = ["pulse-opt", "experimental", "suggest-span-count", cli_path, "--fn", fn_name, "--bytes", "16"]
        elif sig_kind == "fixed_transform":
            argv = ["pulse-opt", "experimental", "suggest-transform", cli_path, "--fn", fn_name, "--bytes", "16"]
        else:
            argv = ["pulse-opt", "experimental", "suggest-span-transform", cli_path, "--fn", fn_name, "--bytes", "16"]

        if not is_cpp_decl and sig_kind != "span_start_offset" and argv:
            for inc in include_dirs or []:
                argv.extend(["-I", inc])

        findings.append(
            ScanFinding(
                path=rel_path,
                line=line_no,
                lang="c",
                fn_name=fn_name,
                category=category,
                score=min(100, score),
                already_simd=already_simd,
                signals=signals,
                recommended_argv=argv,
                recommended_cmd=shlex.join(argv),
                extraction_needed=extraction_needed,
                note="; ".join(notes),
                signature_kind=sig_kind,
            )
        )
    return findings, None


def _compile_check_c_candidate(
    finding: ScanFinding,
    base_dir: Path,
    tc: Toolchain,
    *,
    extra_include_dirs: list[str] | None = None,
    explicit_includes: list[Path] | None = None,
    timeout: int = 5,
) -> tuple[bool, str]:
    """Verify candidate compiles and links cleanly against a tiny probe harness (never executed)."""
    src_path = (base_dir / finding.path).resolve()
    if not src_path.is_file():
        return False, "missing_source"

    try:
        src_text = src_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return False, str(exc)

    is_cpp = _is_cpp_source(src_path, src_text) or any(
        s in finding.signals for s in ("cpp_function", "cpp_method", "cpp_template")
    )
    ftm_lines = "".join(
        f"#ifndef {name}\n#define {name}" + (f" {val}" if val else "") + "\n#endif\n"
        for name, val in _extract_feature_test_macros(src_text)
    )

    fn = finding.fn_name
    sk = finding.signature_kind
    is_non_callable_cpp = is_cpp and ("cpp_method" in finding.signals or "cpp_template" in finding.signals)
    if is_non_callable_cpp:
        return False, "non_callable_cpp_requires_extraction"

    def _build_harness(*, char_cast: bool) -> str:
        if is_non_callable_cpp:
            call_stmt = "/* non-static C++ method or template: syntax-check header only */"
        else:
            if is_cpp:
                b_arg = "reinterpret_cast<const char *>(buf)" if char_cast else "buf"
                o_arg = "reinterpret_cast<char *>(out)" if char_cast else "out"
            else:
                b_arg = "(void *)buf"
                o_arg = "(void *)out"
            if sk == "fixed_scan":
                call_stmt = f"volatile unsigned long long r = (unsigned long long){fn}({b_arg}); (void)r;"
            elif sk in ("span_bool", "span_index", "span_count"):
                call_stmt = f"volatile unsigned long long r = (unsigned long long){fn}({b_arg}, 16U); (void)r;"
            elif sk == "span_start_offset":
                call_stmt = f"volatile unsigned long long r = (unsigned long long){fn}({b_arg}, 16U, 0U); (void)r;"
            elif sk == "fixed_transform":
                call_stmt = f"{fn}({b_arg}, {o_arg});"
            elif sk == "span_transform":
                call_stmt = f"{fn}({b_arg}, {o_arg}, 16U);"
            else:
                call_stmt = ""
        return (
            ftm_lines
            + "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            + f'#include "{src_path}"\n'
            + "int main(void) {\n"
            + "  uint8_t buf[32] = {0};\n"
            + "  uint8_t out[32] = {0};\n"
            + "  (void)buf;\n"
            + "  (void)out;\n"
            + f"  {call_stmt}\n"
            + "  return 0;\n"
            + "}\n"
        )

    if not is_non_callable_cpp and sk not in (
        "fixed_scan",
        "span_bool",
        "span_index",
        "span_count",
        "span_start_offset",
        "fixed_transform",
        "span_transform",
    ):
        return False, f"unsupported_signature_kind:{sk}"

    argv = iter(finding.recommended_argv)
    argv_includes = []
    for arg in argv:
        if arg == "-I":
            directory = next(argv, None)
            if directory is not None:
                argv_includes.append(directory)
    inc_flags = _build_clang_include_flags(
        src_path.parent, base_dir, explicit_includes, extra_include_dirs, argv_includes=argv_includes
    )

    with tempfile.TemporaryDirectory(prefix="popt-scan-chk-") as td:
        tmp = Path(td)
        c_file = tmp / ("chk.cpp" if is_cpp else "chk.c")
        bin_file = tmp / "chk"
        std_flags = ["-x", "c++", "-std=c++17"] if is_cpp else ["-std=gnu11"]
        attempts = [False, True] if (is_cpp and not is_non_callable_cpp) else [False]
        last_err = ""
        for char_cast in attempts:
            c_file.write_text(_build_harness(char_cast=char_cast), encoding="utf-8")
            cmd = tc.clang_host_flags() + [
                *std_flags,
                *inc_flags,
                str(c_file),
                "-o",
                str(bin_file),
            ]
            res = _run_bounded(cmd, timeout=timeout)
            if res.timed_out:
                return False, "compile_timeout"
            if res.returncode == 0:
                return True, "ok"
            err_lines = [ln.strip() for ln in (res.stderr or res.stdout).splitlines() if ln.strip()]
            last_err = (err_lines[0] if err_lines else f"rc={res.returncode}")[:160]
        return False, last_err


def _rust_test_mod_spans(masked: str) -> list[tuple[int, int]]:
    """Return `(open_brace, close_brace)` spans for `#[cfg(test)] mod ... { ... }` blocks."""
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\s*\{", masked):
        open_b = m.end() - 1
        close_b = _find_matching_brace(masked, open_b)
        if close_b > open_b:
            spans.append((open_b, close_b))
    return spans


def _has_rust_test_attr(masked: str, fn_start: int) -> bool:
    """Return True if attributes immediately preceding `fn` include `#[test]` or `#[bench]`."""
    prefix = masked[:fn_start]
    lines = prefix.splitlines()
    for ln in reversed(lines):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#["):
            if re.search(r"\b(?:test|bench)\b", s):
                return True
            continue
        break
    return False


def _analyze_rust_file(
    path: Path,
    rel_path: str,
    filtered_reasons: list[dict] | None = None,
) -> list[ScanFinding]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    masked = _mask_rust_comments_and_strings(raw)
    test_spans = _rust_test_mod_spans(masked)
    findings: list[ScanFinding] = []
    for m in _RS_FUNC_RE.finditer(masked):
        fn_name = m.group(1)
        generics_str = (m.group(2) or "").strip()
        params = m.group(3) or ""
        ret_raw = (m.group(4) or "").strip()
        if fn_name == "main":
            continue
        fn_pos = m.start(1)
        has_supported_ptr = bool(
            re.search(r"&\s*(?:'[A-Za-z_][A-Za-z0-9_]*\s+)?\[\s*u8(?:\s*;\s*\d+)?\s*\]|\*\s*const\s+u8", params)
        )
        has_str_param = bool(re.search(r"&(?:'[A-Za-z_][A-Za-z0-9_]*\s+)?str\b", params))
        if not has_supported_ptr and not has_str_param:
            continue
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(masked, open_idx)
        if close_idx < 0:
            continue
        body_raw = raw[open_idx : close_idx + 1]
        body_masked = masked[open_idx : close_idx + 1]
        line_no = raw.count("\n", 0, fn_pos) + 1
        has_loop = bool(
            re.search(
                r"\b(?:for|while|loop)\b|\.(?:iter|bytes|chars)\(\)\.(?:position|any|all|filter|map|fold)\b",
                body_masked,
            )
        )
        if not has_loop:
            continue
        # Exclude #[test] functions and #[cfg(test)] modules.
        if any(s <= fn_pos <= e for s, e in test_spans) or _has_rust_test_attr(masked, m.start()):
            if filtered_reasons is not None:
                filtered_reasons.append({"path": rel_path, "fn_name": fn_name, "reason": "rust_test_function"})
            continue

        already_simd = bool(_SIMD_MARKER_RE.search(body_masked))
        signals = ["rust_byte_loop"]
        score = 35
        category = "rust_byte_scan"
        if re.search(r"0x80|128|is_ascii", body_raw):
            category = "rust_ascii_scan"
            score += 25
            signals.append("ascii_check")
        elif re.search(r"b'0'.{0,25}b'9'|'0'.{0,25}'9'|is_ascii_digit", body_raw):
            category = "rust_digit_scan"
            score += 25
            signals.append("digit_check")
        elif len(re.findall(r"==\s*b?'[^']+'|b?'[^']+'\s*\|", body_raw)) >= 2:
            category = "rust_memchr_multi"
            score += 25
            signals.append("multi_byte_match")
        if re.search(r"\.chars\(\)\.(?:all|any|position|filter|fold)\b", body_masked):
            signals.append("chars_iter")
        if already_simd:
            score = max(10, score - 25)
            signals.append("already_uses_simd")

        ret_norm = re.sub(r"\s+", "", ret_raw)
        is_supported_ret = ret_norm in {"bool", "u32", "Option<usize>"}
        is_method = bool(re.search(r"\bself\b", params))
        is_type_generic = bool(
            generics_str and re.search(r"(?<![A-Za-z0-9_'])[A-Z][A-Za-z0-9_]*|\bconst\s+", generics_str)
        )
        extraction_reasons: list[str] = []
        if is_method:
            extraction_reasons.append("method takes self receiver")
            signals.append("rust_method")
        if is_type_generic:
            extraction_reasons.append(f"generic parameters {generics_str}")
            signals.append("rust_generic")
        if not has_supported_ptr and has_str_param:
            extraction_reasons.append("parameter is &str (suggest-rust expects &[u8] or *const u8)")
            signals.append("rust_str_param")
        if not is_supported_ret:
            disp_ret = ret_raw or "()"
            extraction_reasons.append(
                f"unsupported return type {disp_ret!r} (supported: bool, u32, Option<usize>)"
            )
            signals.append("unsupported_return_type")

        cli_path = _safe_cli_path(rel_path)
        if extraction_reasons:
            extraction_needed = True
            signals.append("extraction_needed")
            note = "; ".join(extraction_reasons)
            argv: list[str] = []
            recommended_cmd = ""
            if filtered_reasons is not None:
                filtered_reasons.append({"path": rel_path, "fn_name": fn_name, "reason": note})
        else:
            extraction_needed = False
            note = ""
            argv = ["pulse-opt", "experimental", "suggest-rust", cli_path, "--fn", fn_name, "--out", "build/popt_rust"]
            recommended_cmd = shlex.join(argv)

        findings.append(
            ScanFinding(
                path=rel_path,
                line=line_no,
                lang="rust",
                fn_name=fn_name,
                category=category,
                score=min(100, score),
                already_simd=already_simd,
                signals=signals,
                recommended_argv=argv,
                recommended_cmd=recommended_cmd,
                extraction_needed=extraction_needed,
                note=note,
            )
        )
    return findings


def scan_repository(
    target_path: Path,
    *,
    lang: str = "auto",
    min_score: int = 35,
    top: int = 25,
    all_candidates: bool = False,
    include_simd: bool = False,
    use_ast: bool = False,
    verify_compile: bool = False,
    profile_path: Path | None = None,
    include_dirs: list[Path] | None = None,
    compile_commands_path: Path | None = None,
    tc: Toolchain | None = None,
) -> dict:
    """Scan a file or directory for high-potential byte-scanning / parsing / transform functions."""
    try:
        orig_st = target_path.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"scan target not found: {target_path}") from exc
    if stat.S_ISLNK(orig_st.st_mode):
        raise ValueError(f"refusing symlink scan target: {target_path}")
    root = target_path.resolve()

    anchor = target_path.absolute() if stat.S_ISDIR(orig_st.st_mode) else target_path.absolute().parent
    explicit_includes: list[Path] = []
    for p in include_dirs or []:
        if not str(p).strip():
            raise ValueError("include directory path must not be empty")
        _check_explicit_path_no_symlinks(p, anchor=anchor)
        if not p.is_dir():
            raise ValueError(f"include path is not a directory: {p}")
        resolved = p.resolve()
        if resolved not in explicit_includes:
            explicit_includes.append(resolved)
    explicit_data = None
    if compile_commands_path is not None:
        if not str(compile_commands_path).strip():
            raise ValueError("compile_commands.json path must not be empty")
        _check_explicit_path_no_symlinks(compile_commands_path, anchor=anchor)
        explicit_data = _read_explicit_compdb(compile_commands_path)

    profile_weights: dict[str, float] = {}
    if profile_path is not None:
        profile_weights = parse_profile(profile_path)

    files: list[Path] = []
    skipped_files = 0
    if stat.S_ISREG(orig_st.st_mode):
        if orig_st.st_size > MAX_SCAN_FILE_BYTES:
            skipped_files += 1
        else:
            files.append(root)
        base_dir = root.parent
    elif stat.S_ISDIR(orig_st.st_mode):
        base_dir = root
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in DEFAULT_EXCLUDE_DIRS and not d.startswith(".") and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                ext = fp.suffix.lower()
                if not (
                    (lang in ("auto", "c") and ext in C_EXTENSIONS)
                    or (lang in ("auto", "rust") and ext in RUST_EXTENSIONS)
                ):
                    continue
                try:
                    st = fp.lstat()
                except OSError:
                    skipped_files += 1
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_SCAN_FILE_BYTES:
                    skipped_files += 1
                    continue
                files.append(fp)
    else:
        raise ValueError(f"scan target must be a regular file or directory: {target_path}")

    base_includes = _detect_include_dirs(base_dir)
    has_c_files = any(fp.suffix.lower() in C_EXTENSIONS for fp in files) and lang in ("auto", "c")
    if has_c_files:
        project_root = _find_project_root(base_dir)
        compdb_by_file, compdb_subtree_incs = _load_compdb_includes(
            base_dir, project_root, explicit_compdb=compile_commands_path, explicit_data=explicit_data
        )
        header_index = _build_header_index(project_root)
    else:
        compdb_by_file, compdb_subtree_incs, header_index = {}, [], {}

    if (use_ast or verify_compile) and has_c_files and tc is None:
        try:
            tc = load_toolchain()
        except ToolchainError as exc:
            raise ToolchainError(
                f"Clang toolchain unavailable for AST/compile-checked scan (pass --no-ast --no-compile-check to fall back): {exc}"
            ) from exc

    explicit_paths = [_safe_cli_path(os.path.relpath(p, base_dir)) for p in explicit_includes]
    all_detected_includes = list(dict.fromkeys(explicit_paths + base_includes))
    seen_detected = set(all_detected_includes)
    file_incs_by_rel: dict[str, list[str]] = {}
    all_findings: list[ScanFinding] = []
    ast_failed_files = 0
    ast_failed_details: list[dict] = []
    filtered_reasons: list[dict] = []

    c_tasks: list[tuple[Path, str, list[str], str]] = []
    for fp in files:
        rel = os.path.relpath(fp, base_dir)
        ext = fp.suffix.lower()
        if ext in C_EXTENSIONS and lang in ("auto", "c"):
            try:
                raw_text = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            file_incs = _infer_file_include_dirs(
                fp,
                raw_text,
                base_dir,
                base_includes,
                compdb_by_file,
                compdb_subtree_incs,
                header_index,
                explicit_includes=explicit_includes,
            )
            file_incs_by_rel[rel] = file_incs
            for inc in file_incs:
                if inc not in seen_detected:
                    seen_detected.add(inc)
                    all_detected_includes.append(inc)
            c_tasks.append((fp, rel, file_incs, raw_text))
        elif ext in RUST_EXTENSIONS and lang in ("auto", "rust"):
            all_findings.extend(_analyze_rust_file(fp, rel, filtered_reasons=filtered_reasons))

    def _run_c_task(task: tuple[Path, str, list[str], str]) -> tuple[list[ScanFinding], dict | None, list[dict]]:
        fp, rel, file_incs, raw_text = task
        local_reasons: list[dict] = []
        if use_ast and tc is not None:
            ast_findings, ast_err = _analyze_c_file_ast(
                fp,
                rel,
                tc,
                base_dir=base_dir,
                include_dirs=file_incs,
                explicit_includes=explicit_includes,
                raw_text=raw_text,
                filtered_reasons=local_reasons,
            )
            if ast_findings is not None:
                return ast_findings, None, local_reasons
            fail_entry = {"path": rel, "error": (ast_err or "ast_failed")[:200]}
            if not verify_compile:
                return _analyze_c_file(fp, rel, include_dirs=file_incs, raw_text=raw_text), fail_entry, local_reasons
            return [], fail_entry, local_reasons
        return _analyze_c_file(fp, rel, include_dirs=file_incs, raw_text=raw_text), None, local_reasons

    if c_tasks:
        if use_ast and tc is not None and len(c_tasks) > 1:
            workers = min(4, os.cpu_count() or 2)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                task_results = list(pool.map(_run_c_task, c_tasks))
        else:
            task_results = [_run_c_task(t) for t in c_tasks]
        for found, fail_entry, local_reasons in task_results:
            all_findings.extend(found)
            filtered_reasons.extend(local_reasons)
            if fail_entry is not None:
                ast_failed_files += 1
                ast_failed_details.append(fail_entry)

    # Attach profile weights if provided
    enriched: list[ScanFinding] = []
    for f in all_findings:
        if f.score < min_score or (not include_simd and f.already_simd):
            continue
        pct = profile_weights.get(f"{f.path}:{f.fn_name}", profile_weights.get(f.fn_name))
        if pct is not None:
            enriched.append(
                ScanFinding(
                    path=f.path,
                    line=f.line,
                    lang=f.lang,
                    fn_name=f.fn_name,
                    category=f.category,
                    score=f.score,
                    already_simd=f.already_simd,
                    signals=list(f.signals) + [f"profile={pct:.2f}%"],
                    recommended_argv=f.recommended_argv,
                    recommended_cmd=f.recommended_cmd,
                    extraction_needed=f.extraction_needed,
                    note=f.note,
                    compile_verified=f.compile_verified,
                    profile_pct=pct,
                    signature_kind=f.signature_kind,
                )
            )
        else:
            enriched.append(f)

    if profile_weights:
        enriched.sort(key=lambda f: (-(f.profile_pct if f.profile_pct is not None else -1.0), -f.score, f.path, f.line, f.fn_name))
    else:
        enriched.sort(key=lambda f: (-f.score, f.path, f.line, f.fn_name))

    limit = max(1, top)
    unchecked = 0
    checked_count = 0
    filtered_uncompilable = 0
    if verify_compile and tc is not None:
        final_findings: list[ScanFinding] = []
        # Compile-check C candidates in parallel batches until we fill `limit` (bounded cap for speed)
        # Keep non-callable C++ methods/templates visible with compile_verified=False & empty command.
        c_callable_cands = [
            f for f in enriched if f.lang == "c" and not ("cpp_method" in f.signals or "cpp_template" in f.signals)
        ]
        c_non_callable_cands = [
            f for f in enriched if f.lang == "c" and ("cpp_method" in f.signals or "cpp_template" in f.signals)
        ]
        other_cands = [f for f in enriched if f.lang != "c"]
        max_checks = max(limit * 4, 40)
        batch = c_callable_cands if all_candidates else c_callable_cands[:max_checks]
        unchecked = len(c_callable_cands) - len(batch)
        checked_count = len(batch)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(
                pool.map(
                    lambda f: _compile_check_c_candidate(
                        f, base_dir, tc, extra_include_dirs=file_incs_by_rel.get(f.path), explicit_includes=explicit_includes
                    ),
                    batch,
                )
            )
        for f, (ok, reason) in zip(batch, results):
            if ok:
                final_findings.append(
                    ScanFinding(
                        path=f.path,
                        line=f.line,
                        lang=f.lang,
                        fn_name=f.fn_name,
                        category=f.category,
                        score=f.score,
                        already_simd=f.already_simd,
                        signals=list(f.signals) + ["compile_verified"],
                        recommended_argv=f.recommended_argv,
                        recommended_cmd=f.recommended_cmd,
                        extraction_needed=f.extraction_needed,
                        note=f.note,
                        compile_verified=True,
                        profile_pct=f.profile_pct,
                        signature_kind=f.signature_kind,
                    )
                )
            else:
                filtered_uncompilable += 1
                filtered_reasons.append({"path": f.path, "fn_name": f.fn_name, "reason": reason})
        final_findings.extend(c_non_callable_cands)
        final_findings.extend(other_cands)
        if profile_weights:
            final_findings.sort(key=lambda f: (-(f.profile_pct if f.profile_pct is not None else -1.0), -f.score, f.path, f.line, f.fn_name))
        else:
            final_findings.sort(key=lambda f: (-f.score, f.path, f.line, f.fn_name))
        shown = final_findings[:limit]
        total_matches = len(final_findings)
    else:
        shown = enriched[:limit]
        total_matches = len(enriched)

    return {
        "schema": SCAN_SCHEMA,
        "target": str(target_path),
        "cwd": str(base_dir),
        "lang": lang,
        "min_score": min_score,
        "ast_enabled": bool(use_ast and tc is not None),
        "compile_check_enabled": bool(verify_compile and tc is not None),
        "files_scanned": len(files),
        "skipped_files": skipped_files,
        "ast_failed_files": ast_failed_files,
        "ast_failed_details": ast_failed_details,
        "compile_checked": checked_count,
        "scan_truncated": unchecked > 0,
        "unchecked_candidates": unchecked,
        "filtered_uncompilable": filtered_uncompilable,
        "filtered_reasons": filtered_reasons,
        "detected_include_dirs": all_detected_includes,
        "explicit_include_dirs": [str(p) for p in explicit_includes],
        "compile_commands": str(compile_commands_path.resolve()) if compile_commands_path is not None else None,
        "caller_note": "SIMD can regress on short runs; confirm end-to-end speedup with `pulse-opt bench-caller --require-win`.",
        "total_matches": total_matches,
        "findings": [f.to_dict() for f in shown],
    }


def format_scan_text(res: dict) -> str:
    """Render a `scan_repository` result dict as concise human-readable text."""
    lines = [
        (
            f"pulse-opt scan ({res['target']}): scanned {res['files_scanned']} files "
            f"(skipped={res.get('skipped_files', 0)}, ast={res.get('ast_enabled')}, "
            f"ast_failed={res.get('ast_failed_files', 0)}, compile_checked={res.get('compile_checked', 0)}, "
            f"filtered_uncompilable={res.get('filtered_uncompilable', 0)}), "
            f"found {res['total_matches']} actionable candidate(s) (showing {len(res['findings'])})"
        ),
        f"  cwd: {res['cwd']} (run suggested commands from this directory)",
    ]
    if res.get("scan_truncated"):
        lines.append(
            f"  Scan truncated (compile_checked={res['compile_checked']}, "
            f"unchecked_candidates={res['unchecked_candidates']}). Rerun with --all-candidates."
        )
    ast_details = res.get("ast_failed_details") or []
    if ast_details:
        lines.append(f"  AST failed ({len(ast_details)} file(s)):")
        for item in ast_details[:5]:
            lines.append(f"    - {item.get('path')}: {item.get('error')}")
        if len(ast_details) > 5:
            lines.append(f"    ... and {len(ast_details) - 5} more AST failure(s)")
    if not res["findings"]:
        hints: list[str] = []
        min_score = res.get("min_score", 35)
        if isinstance(min_score, int) and min_score > 20:
            hints.append("--min-score 20")
        hints.append("--include-simd")
        hint_text = f" (try {' or '.join(hints)})" if hints else ""
        lines.append(f"  No compilable high-potential byte-scan loops found{hint_text}.")
        reasons = res.get("filtered_reasons") or []
        if reasons:
            lines.append(f"  filtered ({len(reasons)} item(s)):")
            for item in reasons[:10]:
                lines.append(f"    - {item.get('path')}:{item.get('fn_name')}: {item.get('reason')}")
            if len(reasons) > 10:
                lines.append(f"    ... and {len(reasons) - 10} more filtered item(s)")
        return "\n".join(lines) + "\n"
    for idx, f in enumerate(res["findings"], start=1):
        simd_tag = " [SIMD]" if f["already_simd"] else ""
        prof_tag = f" [prof={f['profile_pct']:.1f}%]" if f.get("profile_pct") is not None else ""
        sigs = ", ".join(f["signals"])
        lines.append(
            f"  {idx:2d}. [{f['score']:3d}]{prof_tag} {f['path']}:{f['line']} `{f['fn_name']}` ({f['category']}){simd_tag}"
        )
        lines.append(f"      signals: {sigs}")
        if f.get("note"):
            lines.append(f"      note   : {f['note']}")
        if f.get("recommended_cmd"):
            lines.append(f"      try    : {f['recommended_cmd']}")
        else:
            lines.append("      try    : (extraction needed before running pulse-opt)")
    return "\n".join(lines) + "\n"
