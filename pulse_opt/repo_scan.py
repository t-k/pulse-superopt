"""Static repository scanner (`pulse-opt scan`) for profile-free hot byte-scan discovery.

Walks C/C++ (`.c`, `.h`, `.cc`, `.cpp`) and Rust (`.rs`) source files without executing
any code or requiring a profiler, ranks candidate byte-scanning / parsing / transform
loops by optimization potential, and prints ready-to-run `pulse-opt` commands.
"""

from __future__ import annotations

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

_C_FUNC_RE = re.compile(
    r"(?:^|\n)\s*"
    r"(?:(?:static|inline|extern|__inline__|__always_inline|const)\s+)*"
    r"(?:uint32_t|uint64_t|int32_t|int64_t|int|unsigned|size_t|ssize_t|bool|_Bool|void|const\s+uint8_t\s*\*|const\s+char\s*\*)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]{1,240})\)\s*\{",
    re.MULTILINE,
)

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


def _analyze_c_file(path: Path, rel_path: str, include_dirs: list[str] | None = None) -> list[ScanFinding]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    masked = _mask_c_comments_and_strings(raw)
    findings: list[ScanFinding] = []
    for m in _C_FUNC_RE.finditer(masked):
        fn_name = m.group(1)
        params = m.group(2)
        if fn_name in ("main", "if", "for", "while", "switch"):
            continue
        if not re.search(r"\b(?:uint8_t|unsigned\s+char|char)\s*\*", params):
            continue
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(masked, open_idx)
        if close_idx < 0:
            continue
        body_raw = raw[open_idx : close_idx + 1]
        body_masked = masked[open_idx : close_idx + 1]
        line_no = raw.count("\n", 0, m.start(1)) + 1
        has_loop = bool(re.search(r"\b(?:for|while)\s*\(", body_masked))
        already_simd = bool(_SIMD_MARKER_RE.search(body_masked))

        signals: list[str] = []
        score = 0
        has_len_param = bool(re.search(r"\b(?:size_t|int|unsigned|uint32_t|uint64_t)\s+[A-Za-z_]", params))
        has_out_ptr = len(re.findall(r"\b(?:uint8_t|unsigned\s+char|char)\s*\*", params)) >= 2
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
            re.search(r"('0'|0x30|48).{0,30}('9'|0x39|57)", body_raw)
            or re.search(r"\*\s*10U?\s*\+", body_raw)
        )
        is_utf8 = bool(
            re.search(r"\b0x(?:80|C0|C2|E0|F0|F4)\b", body_raw, re.IGNORECASE)
            and len(re.findall(r"\b0x(?:80|BF|C0|C2|E0|ED|F0|F4)\b", body_raw, re.IGNORECASE)) >= 2
        )
        is_base64 = bool(
            re.search(r"('A'|0x41).{0,40}('Z'|0x5A)", body_raw)
            and re.search(r"('a'|0x61).{0,40}('z'|0x7A)", body_raw)
            and ("'+'" in body_raw or "'/'" in body_raw or "base64" in fn_name.lower())
        )
        is_json_or_esc = bool(
            ("0x20" in body_raw or "< 32" in body_raw or "<= 31" in body_raw)
            and ("'\"'" in body_raw or "0x22" in body_raw or "'\\\\'" in body_raw or "0x5C" in body_raw)
        )
        is_lut = bool(re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[A-Za-z0-9_]+\s*\]\s*\]", body_masked))
        is_count = bool(re.search(r"\+\+|--|\+=\s*1", body_masked) and re.search(r"\bsize_t\b|\buint(?:32|64)_t\b", raw[m.start() : m.start(1)]))
        eq_cmps = len(re.findall(r"==\s*(?:'[^']+'|0x[0-9A-Fa-f]+|\d+)", body_raw))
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
        elif re.search(r"\b0x80U?\b|\b0x7FU?\b|>= 128", body_raw, re.IGNORECASE):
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
        elif has_out_ptr:
            argv = ["pulse-opt", "suggest-transform", cli_path, "--fn", fn_name, "--bytes", "16"]
            if param_count != 2:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 2: in, out); extract to standalone kernel")
        elif has_len_param:
            if is_count and not is_memchr_multi and "return i" not in body_raw and "return pos" not in body_raw:
                argv = ["pulse-opt", "suggest-span-count", cli_path, "--fn", fn_name, "--bytes", "16"]
            elif "return i" in body_raw or "return pos" in body_raw or is_memchr_multi:
                argv = ["pulse-opt", "suggest-span-index", cli_path, "--fn", fn_name, "--bytes", "16"]
            else:
                argv = ["pulse-opt", "suggest-span", cli_path, "--fn", fn_name, "--bytes", "16"]
            if param_count != 2:
                extraction_needed = True
                notes.append(f"signature has {param_count} params (expected 2: p, len); extract to standalone kernel")
        else:
            red = "first" if ("return i" in body_raw or is_memchr_multi) else "auto"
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

    detected_includes = _detect_include_dirs(base_dir)
    all_findings: list[ScanFinding] = []
    for fp in files:
        rel = os.path.relpath(fp, base_dir)
        ext = fp.suffix.lower()
        if ext in C_EXTENSIONS and lang in ("auto", "c"):
            all_findings.extend(_analyze_c_file(fp, rel, include_dirs=detected_includes))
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
        "detected_include_dirs": detected_includes,
        "caller_note": "SIMD can regress on short runs; confirm end-to-end speedup with `pulse-opt bench-caller`.",
        "total_matches": len(filtered),
        "findings": [f.to_dict() for f in shown],
    }
