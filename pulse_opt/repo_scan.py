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
from dataclasses import asdict, dataclass
from pathlib import Path

from .build_driver import _mask_c_comments_and_strings

SCAN_SCHEMA = "popt-scan-v1"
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

C_EXTENSIONS = frozenset({".c", ".h", ".cc", ".cpp", ".hpp"})
RUST_EXTENSIONS = frozenset({".rs"})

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
_HEADER_INDEX_EXTS = frozenset({".h", ".hpp", ".inc"})

_RS_FUNC_RE = re.compile(
    r"(?:^|\n)\s*"
    r"(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:unsafe\s+)?"
    r"(?:extern\s+\"C\"\s+)?"
    r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(([^;{}]{1,240})\)\s*(?:->\s*[^{;]+)?\{",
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


def _classify_byte_ptr_params(params: str) -> tuple[list[str], list[str]]:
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
            if not re.search(r"\b(?:uint8_t|unsigned\s+char|char)\b", before_star):
                continue
            is_const_target = bool(re.search(r"\bconst\b", before_star))
            tokens = [tok for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", after_star) if tok not in qualifiers]
            name = tokens[-1] if tokens else ""
            all_ptrs.append(name)
            if not is_const_target and name:
                writable_ptrs.append(name)
        elif has_brackets:
            if not re.search(r"\b(?:uint8_t|unsigned\s+char|char)\b", head):
                continue
            is_const_target = bool(re.search(r"\bconst\b", head))
            cleaned = re.sub(r"\b(?:uint8_t|unsigned\s+char|char)\b", " ", head)
            tokens = [tok for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cleaned) if tok not in qualifiers]
            name = tokens[-1] if tokens else ""
            if name:
                all_ptrs.append(name)
                if not is_const_target:
                    writable_ptrs.append(name)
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


def _load_compdb_includes(base_dir: Path, project_root: Path) -> tuple[dict[Path, list[Path]], list[Path]]:
    """Load per-file and subtree include directories from `compile_commands.json` if present."""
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
    by_file: dict[Path, list[Path]] = {}
    subtree_incs: list[Path] = []
    seen_subtree: set[Path] = set()
    for compdb, anchor in candidates:
        if not _is_non_symlink_file(compdb, anchor=anchor):
            continue
        try:
            data = json.loads(compdb.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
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
        break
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

    # Preserve compile_commands.json search order FIRST so heuristic dirs cannot shadow real build headers.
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
        all_byte_ptrs, writable_byte_ptrs = _classify_byte_ptr_params(params)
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
        is_void_ret = bool(re.search(r"\bvoid\b", ret_header)) and "*" not in ret_header
        returns_idx = bool(re.search(r"\breturn\s+(?:i|pos)\b", body_masked))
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
        param_count = len([p for p in params.split(",") if p.strip() and p.strip() != "void"])
        extraction_needed = False
        notes: list[str] = []
        if has_out_ptr and has_len_param:
            argv = ["pulse-opt", "suggest-span-transform", cli_path, "--fn", fn_name, "--bytes", "16"]
            if param_count != 3:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 3: in, out, len); extract to standalone kernel")
            if not is_void_ret:
                extraction_needed = True
                notes.append("function returns non-void value while suggest-span-transform generates void; extract pure transform kernel")
        elif has_out_ptr:
            argv = ["pulse-opt", "suggest-transform", cli_path, "--fn", fn_name, "--bytes", "16"]
            if param_count != 2:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 2: in, out); extract to standalone kernel")
            if not is_void_ret:
                extraction_needed = True
                notes.append("function returns non-void value while suggest-transform generates void; extract pure transform kernel")
        elif has_len_param:
            if is_bool_ret:
                argv = ["pulse-opt", "suggest-span", cli_path, "--fn", fn_name, "--bytes", "16"]
            elif is_count and not is_memchr_multi and not returns_idx:
                argv = ["pulse-opt", "suggest-span-count", cli_path, "--fn", fn_name, "--bytes", "16"]
            elif returns_idx or is_memchr_multi:
                argv = ["pulse-opt", "suggest-span-index", cli_path, "--fn", fn_name, "--bytes", "16"]
            else:
                argv = ["pulse-opt", "suggest-span", cli_path, "--fn", fn_name, "--bytes", "16"]
            if param_count != 2:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 2: p, len); extract to standalone kernel")
        else:
            red = "first" if (returns_idx or is_memchr_multi) else "auto"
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
            )
        )
    return findings


def _analyze_rust_file(path: Path, rel_path: str) -> list[ScanFinding]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    masked = _mask_rust_comments_and_strings(raw)
    findings: list[ScanFinding] = []
    for m in _RS_FUNC_RE.finditer(masked):
        fn_name = m.group(1)
        params = m.group(2)
        if fn_name == "main":
            continue
        if not re.search(r"&\[u8\]|\*const\s+u8|&str", params):
            continue
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(masked, open_idx)
        if close_idx < 0:
            continue
        body_raw = raw[open_idx : close_idx + 1]
        body_masked = masked[open_idx : close_idx + 1]
        line_no = raw.count("\n", 0, m.start(1)) + 1
        has_loop = bool(
            re.search(r"\b(?:for|while|loop)\b|\.(?:iter|bytes)\(\)\.(?:position|any|all|filter|fold)\b", body_masked)
        )
        if not has_loop:
            continue
        already_simd = bool(_SIMD_MARKER_RE.search(body_masked))
        signals = ["rust_byte_loop"]
        score = 35
        category = "rust_byte_scan"
        if re.search(r"0x80|128|is_ascii", body_raw):
            category = "rust_ascii_scan"
            score += 25
            signals.append("ascii_check")
        elif re.search(r"b'0'.{0,25}b'9'|is_ascii_digit", body_raw):
            category = "rust_digit_scan"
            score += 25
            signals.append("digit_check")
        elif len(re.findall(r"==\s*b'[^']+'|b'[^']+'\s*\|", body_raw)) >= 2:
            category = "rust_memchr_multi"
            score += 25
            signals.append("multi_byte_match")
        if already_simd:
            score = max(10, score - 25)
            signals.append("already_uses_simd")
        cli_path = _safe_cli_path(rel_path)
        argv = ["pulse-opt", "suggest-rust", cli_path, "--fn", fn_name, "--out", "build/popt_rust"]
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
                recommended_cmd=shlex.join(argv),
            )
        )
    return findings


def scan_repository(
    target_path: Path,
    *,
    lang: str = "auto",
    min_score: int = 35,
    top: int = 25,
    include_simd: bool = False,
) -> dict:
    """Scan a file or directory for high-potential byte-scanning / parsing / transform functions."""
    try:
        orig_st = target_path.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"scan target not found: {target_path}") from exc
    if stat.S_ISLNK(orig_st.st_mode):
        raise ValueError(f"refusing symlink scan target: {target_path}")
    root = target_path.resolve()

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
        compdb_by_file, compdb_subtree_incs = _load_compdb_includes(base_dir, project_root)
        header_index = _build_header_index(project_root)
    else:
        compdb_by_file, compdb_subtree_incs, header_index = {}, [], {}

    all_detected_includes: list[str] = list(base_includes)
    seen_detected: set[str] = set(base_includes)
    all_findings: list[ScanFinding] = []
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
            )
            for inc in file_incs:
                if inc not in seen_detected:
                    seen_detected.add(inc)
                    all_detected_includes.append(inc)
            all_findings.extend(_analyze_c_file(fp, rel, include_dirs=file_incs, raw_text=raw_text))
        elif ext in RUST_EXTENSIONS and lang in ("auto", "rust"):
            all_findings.extend(_analyze_rust_file(fp, rel))

    filtered = [
        f
        for f in all_findings
        if f.score >= min_score and (include_simd or not f.already_simd)
    ]
    filtered.sort(key=lambda f: (-f.score, f.path, f.line, f.fn_name))
    shown = filtered[: max(1, top)]
    return {
        "schema": SCAN_SCHEMA,
        "target": str(target_path),
        "cwd": str(base_dir),
        "lang": lang,
        "files_scanned": len(files),
        "skipped_files": skipped_files,
        "detected_include_dirs": all_detected_includes,
        "caller_note": "SIMD can regress on short runs; confirm end-to-end speedup with `pulse-opt bench-caller`.",
        "total_matches": len(filtered),
        "findings": [f.to_dict() for f in shown],
    }
