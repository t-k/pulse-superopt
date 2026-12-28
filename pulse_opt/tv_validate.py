"""Final-artifact Translation Validation (TV) for `pulse-opt build` and standalone TU checks.

Compiles both the original translation unit and the patched translation unit under the
EXACT normalized user compiler flags, proves function-level equivalence via PulseEquiv
F* LRAT + solver-free replay, verifies that non-target functions in the TU are unchanged,
and binds the proof digest to the final compiled object SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from .assurance import make_assurance
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .ir_pipeline import _extract_non_intrinsic_call_callee, _strip_llvm_comment, canonical_metadata, strip_llvm_comments, unsafe_output_flag, validate_c_identifier, wrapper_macro_guard
from .llvm_manifest import _module_records
from .toolchain import Toolchain

TV_REPORT_SCHEMA = "popt-tv-report-v1"

# Compiler flags that take a separate following argument token
_DROP_WITH_ARG = frozenset({"-L", "-l", "-o", "-MF", "-MT", "-MQ", "-MJ", "--serialize-diagnostics", "-serialize-diagnostics", "-x"})
_FLAGS_WITH_ARG = _DROP_WITH_ARG | frozenset({
    "-I", "-iquote", "-isystem", "-idirafter", "-include", "-imacros",
    "-D", "-U", "-target", "-isysroot", "-Xclang", "-mllvm",
    "-F", "-iframework", "-iframeworkwithsysroot", "-iprefix", "-iwithprefix", "-iwithprefixbefore",
    "-imultilib", "-arch", "-Xlinker", "-Xpreprocessor", "-Xassembler", "-u", "-e", "-T", "-z",
    "-b", "-V", "-B", "--param", "--sysroot", "-resource-dir", "-include-pch", "-isystem-after",
    "-ivfsoverlay", "-iwithsysroot", "-framework", "-weak_framework", "-stdlib++-isystem",
    "-gcc-toolchain", "-working-directory", "-Xanalyzer", "-Xcuda-ptxas", "-Xcuda-fatbinary",
})

# Flags that should NOT be forwarded when emitting LLVM IR (`-S -emit-llvm`)
_DROP_FOR_IR = frozenset({"-c", "-S", "-E", "-M", "-MM", "-MD", "-MMD", "-MP", "-fsyntax-only", "-emit-llvm"})

# Compiler launcher wrappers that precede the actual driver executable
_COMPILER_WRAPPERS = frozenset({"ccache", "sccache", "distcc", "icecc"})
_ENV_FLAGS_WITH_ARG = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string", "-P", "--argv0"})

# Source/object extensions stripped when normalizing a command to a single C TU
_NON_C_SOURCE_EXTS_LOW = frozenset({
    ".cpp", ".cc", ".cxx", ".c++", ".cp", ".hpp", ".hh", ".hxx",
    ".mm", ".m", ".i", ".ii", ".mi", ".mii", ".s", ".asm", ".sx",
    ".f", ".f90", ".f95", ".for", ".cu", ".cl",
})
_OBJECT_OR_LIB_EXTS_LOW = frozenset({".o", ".obj", ".a", ".lib", ".so", ".dylib", ".dll"})


def _detect_unsafe_wrapper(compiler_cmd: list[str]) -> str | None:
    """Return a fail-closed skip reason when `compiler_cmd` uses `env` or a launcher wrapper with flags."""
    if not compiler_cmd:
        return None
    i = 0
    while i < len(compiler_cmd):
        name = Path(compiler_cmd[i]).name.lower()
        if name == "env":
            return "env_wrapper_not_supported"
        if name in _COMPILER_WRAPPERS:
            if i + 1 < len(compiler_cmd) and compiler_cmd[i + 1].startswith("-"):
                return f"wrapper_with_flags_not_supported:{name}"
            i += 1
            continue
        break
    return None


def _compiler_driver_index(compiler_cmd: list[str]) -> int:
    """Return index of the actual compiler driver inside `compiler_cmd`, skipping launcher wrappers."""
    i = 0
    while i < len(compiler_cmd):
        name = Path(compiler_cmd[i]).name.lower()
        if name in _COMPILER_WRAPPERS and i + 1 < len(compiler_cmd):
            i += 1
            continue
        if name == "env" and i + 1 < len(compiler_cmd):
            i += 1
            while i < len(compiler_cmd):
                tok = compiler_cmd[i]
                if tok == "--":
                    i += 1
                    continue
                if tok in _ENV_FLAGS_WITH_ARG and i + 1 < len(compiler_cmd):
                    i += 2
                    continue
                if tok.startswith("-") or "=" in tok:
                    i += 1
                    continue
                break
            continue
        if name == "zig" and i + 1 < len(compiler_cmd) and compiler_cmd[i + 1].lower() in ("c++", "cc"):
            return i + 1
        return i
    return 0


def _is_cpp_std_flag(tok: str) -> bool:
    """Return True for `-std=c++*` or `-std=gnu++*` flags."""
    return tok.startswith("-std=") and tok[5:].lower().startswith(("c++", "gnu++"))


def _is_source_input_token(tok: str, norm_srcs: set[Path] | None = None) -> bool:
    """Return True when a non-flag argv token is a C/C++/asm/other source input."""
    p = Path(tok)
    if p.suffix in (".c", ".C", ".S"):
        return True
    if p.suffix.lower() in _NON_C_SOURCE_EXTS_LOW:
        return True
    if norm_srcs and p.exists():
        try:
            if p.resolve() in norm_srcs:
                return True
        except OSError:
            pass
    return False


def _check_ambiguous_input(cmd, i, sources):
    # Never remove a possible operand and let the driver consume a later flag.
    option = cmd[i]
    if (i + 1 >= len(cmd) or not option.startswith("-") or "=" in option
            or option in _DROP_FOR_IR or option in {
                "-g", "-pthread", "-pipe", "-Wall", "-Wextra", "-Werror", "-w", "-v", "-undef", "-trigraphs",
                "-fno-strict-aliasing", "-fstrict-aliasing", "-fwrapv", "-funsigned-char", "-fsigned-char",
                "-fPIC", "-fpic", "-fPIE", "-fpie", "-ffast-math", "-ffreestanding", "-fno-builtin",
            }
            or re.fullmatch(r"-O(?:[0-9]+|fast|s|z|g)?", option)
            or option.startswith(("-D", "-U", "-I", "-Wl,", "-Wa,", "-Wp,"))):
        return
    arg = cmd[i + 1]
    if not arg.startswith("-") and (Path(arg).suffix.lower() in _OBJECT_OR_LIB_EXTS_LOW or _is_source_input_token(arg, sources)):
        raise ValueError(f"ambiguous compiler option before input: {option}")


def normalize_single_c_compiler_cmd(compiler_cmd: list[str], source_paths: set[Path] | None = None) -> list[str]:
    """Normalize a compiler invocation for validating/precompiling a single C translation unit.

    Removes language-override flags (`-x <lang>` / `-x<lang>`), C++ standard flags
    (`-std=c++*` / `-std=gnu++*`), and source input filenames (`.c`, `.cpp`, `.cc`, `.cxx`,
    `.C`, etc.) while preserving driver prefixes (`ccache clang`, etc.) and compilation flags.
    """
    if not compiler_cmd:
        return []
    driver_idx = _compiler_driver_index(compiler_cmd)
    out = list(compiler_cmd[: driver_idx + 1])
    norm_srcs = {p.resolve() for p in (source_paths or set())}
    i = driver_idx + 1
    while i < len(compiler_cmd):
        tok = compiler_cmd[i]
        if tok == "-x" and i + 1 < len(compiler_cmd):
            i += 2
            continue
        if tok.startswith("-x") and len(tok) > 2:
            i += 1
            continue
        if _is_cpp_std_flag(tok):
            i += 1
            continue
        if tok in _FLAGS_WITH_ARG and i + 1 < len(compiler_cmd):
            out.extend([tok, compiler_cmd[i + 1]])
            i += 2
            continue
        _check_ambiguous_input(compiler_cmd, i, norm_srcs)
        if not tok.startswith("-") and _is_source_input_token(tok, norm_srcs):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def extract_ir_build_flags(compiler_cmd: list[str], source_paths: set[Path] | None = None) -> list[str]:
    """Extract normalized compilation flags from a user compiler command for IR emission.

    Preserves optimization flags (`-O*`), preprocessor defines/includes (`-D`, `-U`, `-I`, `-iquote`,
    `-isystem`, `-idirafter`, `-include`, `-imacros`), language/semantic flags (`-std=c*`,
    `-funsigned-char`, `-fwrapv`, etc.), and target/arch flags (`-m*`, `-target`, `-isysroot`),
    while stripping `-c`, `-o <file>`, `-x <lang>`, `-std=c++*`/`-std=gnu++*`,
    dependency-generation flags (`-MF`/`-MT`/`-MQ`), and input source/object filenames.
    """
    if any(arg.startswith("--driver-mode=") and arg not in ("--driver-mode=gcc", "--driver-mode=cc")
           for arg in compiler_cmd):
        raise ValueError("unsupported --driver-mode")
    if any(arg.startswith("@") for arg in compiler_cmd):
        raise ValueError("response file unsupported")
    flags: list[str] = []
    norm_srcs = {p.resolve() for p in (source_paths or set())}
    driver_idx = _compiler_driver_index(compiler_cmd) if compiler_cmd else 0
    i = driver_idx + 1
    while i < len(compiler_cmd):
        tok = compiler_cmd[i]
        if tok in _DROP_FOR_IR:
            i += 1
            continue
        if tok in _FLAGS_WITH_ARG and i + 1 < len(compiler_cmd):
            if tok not in _DROP_WITH_ARG:
                flags.extend(compiler_cmd[i:i + 2])
            i += 2
            continue
        _check_ambiguous_input(compiler_cmd, i, norm_srcs)
        if unsafe_output_flag(tok) or (tok.startswith(("-o", "-x")) and len(tok) > 2):
            i += 1
            continue
        if _is_cpp_std_flag(tok):
            i += 1
            continue
        if not tok.startswith("-"):
            p = Path(tok)
            if p.suffix.lower() in _OBJECT_OR_LIB_EXTS_LOW or _is_source_input_token(tok, norm_srcs):
                i += 1
                continue
        if tok.startswith("-l") or tok.startswith("-L") or tok.startswith("-Wl,"):
            i += 1
            continue
        flags.append(tok)
        i += 1
    return flags


def _extract_defined_ir_functions(ll_text: str) -> dict[str, tuple[str, str]]:
    """Extract `{symbol: (canonical_body_sha256, body_text)}` for all `define ... @sym(...) { ... }`."""
    out: dict[str, tuple[str, str]] = {}
    lines = ll_text.splitlines()
    i = 0
    def_re = re.compile(r'^\s*define\b(?:[^"@]|"(?:\\.|[^"\\])*")*@(?:"((?:\\.|[^"\\])+)"|([-A-Za-z0-9_.$]+))\s*\(')
    while i < len(lines):
        m = def_re.match(lines[i])
        if m:
            sym = m.group(1) or m.group(2)
            if sym in out:
                raise ValueError(f"invalid or duplicate define: {sym}")
            start = i
            depth = 0
            params = 1
            opened = False
            while i < len(lines):
                if i > start and re.match(r"^\s*define\b", lines[i]):
                    raise ValueError(f"unterminated define: {sym}")
                code = _strip_llvm_comment(lines[i])
                if i == start:
                    code = code[m.end():]
                bare = re.sub(r'"(?:\\.|[^"\\])*"', "", code)
                if not opened and re.search(r"(?<![-@%.\w$])(?:prefix|prologue|personality)\b", bare):
                    raise ValueError(f"unsupported define clause: {sym}")
                for char in bare:
                    if params:
                        params += (char == "(") - (char == ")")
                        continue
                    if opened and not depth and not char.isspace():
                        raise ValueError(f"trailing tokens after define: {sym}")
                    opened |= char == "{"
                    depth += (char == "{") - (char == "}")
                    if depth < 0:
                        raise ValueError(f"unbalanced define: {sym}")
                i += 1
                if opened and not depth:
                    if not bare.rstrip().endswith("}"):
                        raise ValueError(f"invalid define: {sym}")
                    break
            else:
                raise ValueError(f"unterminated define: {sym}")
            body_text = "\n".join(lines[start:i])
            out[sym] = (hashlib.sha256(body_text.encode("utf-8")).hexdigest(), body_text)
        elif re.match(r"^\s*define\b", lines[i]):
            raise ValueError(f"unparsed define: {lines[i]}")
        else:
            i += 1
    return out


def _extract_named_types(ll_text: str) -> dict[str, str]:
    """Extract module-level named LLVM type definitions (`%name = type ...`)."""
    out = {}
    for line in _module_records(ll_text.splitlines(), tv=True):
        match = re.match(r'^%("(?:\\.|[^"\\])*"|[-\w.$]+)\s*=\s*type\b', line.lstrip())
        if match:
            if match[1] in out:
                raise ValueError("duplicate named type")
            out[match[1]] = line[match.end():].strip()
    return out


def _global_definitions(ir):
    for line in _module_records(ir.splitlines(), tv=True):
        match = re.match(r'^\s*@("(?:\\.|[^"\\])*"|[-\w.$]+)\s*=', line)
        if match:
            yield _global_key(match[1]), line


def _expand_attrs(text, attrs):
    return re.sub(r'"(?:\\.|[^"\\])*"|#\d+\b', lambda m: attrs.get(m[0], m[0]), text)


def _global_key(token: str) -> str:
    if token.isdigit():
        return str(int(token))
    if token.startswith('"'):
        name = re.sub(r'\\([0-9a-fA-F]{2})', lambda m: chr(int(m[1], 16)), token[1:-1])
        # Keep numeric names quoted and preserve readable LLVM escapes in reports.
        if name.isdigit():
            return f'"{name}"'
        return re.sub(r'[\x00-\x1f"\\]', lambda m: f"\\{ord(m[0]):02X}", name)
    return token


def _section_order(ir):
    sections = {}
    for sym, line in _global_definitions(ir):
        for section in re.findall(r',\s*section\s+"([^"]*)"', line):
            sections.setdefault(section, []).append(sym)
    return sections


def _extract_module_globals(ll_text: str) -> dict[str, str]:
    """Extract `{symbol: line_sha256}` for ALL module-level global definitions/aliases (`@sym = ...`),
    including private string literals (`@.str*`) and constant pools (`@__const.*`)."""
    out: dict[str, str] = {}
    attrs = _extract_attr_groups(ll_text)
    for sym, line in _global_definitions(ll_text):
        if sym in out:
            raise ValueError(f"duplicate global: {sym!r}")
        out[sym] = hashlib.sha256(_expand_attrs(line, attrs).encode("utf-8")).hexdigest()
    return out


def _extract_ir_declares(ll_text: str) -> list[str]:
    records = list(_module_records(ll_text.splitlines(), tv=True))
    groups = {}
    for line in records:
        group = re.fullmatch(r"attributes\s+(#\d+)\s*=\s*(\{.*\})", line)
        if group:
            if group[1] in groups:
                raise ValueError("duplicate attribute group")
            groups[group[1]] = group[2]
    declarations = []
    for line in records:
        if line.startswith("declare"):
            for ref in re.findall(r'"(?:\\.|[^"\\])*"|#\d+\b', line):
                if ref.startswith("#") and ref not in groups:
                    raise ValueError(f"unresolved attribute group: {ref}")
            if not re.match(r'^declare\s+[^@]*@"?llvm\.', line):
                declarations.append(_expand_attrs(line, groups))
    return sorted(declarations)


def _global_refs(text):
    # Consume whole quoted tokens before looking for the next symbol.
    tokens = re.finditer(r'@("[^"]*"|[-\w.$]+)|"[^"]*"', strip_llvm_comments(text))
    return {_global_key(m[1]) for m in tokens if m[1] is not None}


def _observable_globals(ir: str, roots: set[str] | None = None, *, public=True) -> set[str]:
    result = set(roots or ())
    edges = {}
    for name, line in _global_definitions(ir):
        body = re.sub(r'^\s*@(?:"[^"]*"|[-\w.$]+)\s*=\s*', '', line)
        edges[name] = _global_refs(body)
        if public and (re.search(r"\balias\b", body) or name in ("llvm.used", "llvm.compiler.used") or 'section "' in body
                or not body.startswith(("internal ", "private "))):
            result.add(name)
    pending = list(result)
    while pending:
        for child in edges.get(pending.pop(), set()) - result:
            result.add(child)
            pending.append(child)
    return result


def _module_metadata(ir: str) -> list[str]:
    lines = ir.splitlines()
    roots = sorted(line for line in lines if re.match(r"^![^0-9].*? =", line)
                   and not line.startswith(("!llvm.ident =", "!llvm.dbg.")))
    owner = ""
    for line in lines:
        if line.startswith(("define ", "declare ", "@")):
            owner = line.split("(", 1)[0].split("=", 1)[0].strip()
        elif line == "}":
            owner = ""
        if not owner or line.startswith(("!", ";")):
            continue
        # Keep attachment order and sharing across functions, globals and instructions.
        for match in re.finditer(r'"(?:\\.|[^"\\])*"|(![\w.-]+)\s+(!\d+)', line):
            if match[1] and match[1] not in ("!dbg", "!srcloc", "!prof"):
                roots.append(f"{owner} {match[1]} {match[2]}")
    return canonical_metadata(roots, lines)


def _extract_attr_groups(ll_text: str) -> dict[str, str]:
    """Hash balanced attribute records, including continuation lines."""
    out: dict[str, str] = {}
    for line in _module_records(ll_text.splitlines(), tv=True):
        if m := re.fullmatch(r"attributes\s+(#\d+)\s*=\s*\{.*\}", line):
            if m[1] in out:
                raise ValueError("duplicate attribute group")
            # Inlining SIMD code can raise this codegen hint even when the caller IR is identical.
            line = re.sub(r' "min-legal-vector-width"="[0-9]+"', '', line)
            out[m.group(1)] = hashlib.sha256(line.split("=", 1)[1].strip().encode("utf-8")).hexdigest()
    return out


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        elif ch.isdigit() and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            # C23 preprocessing numbers can contain apostrophes between digits.
            i += 1
            while i < n and (src[i].isalnum() or src[i] in "_." or
                             (src[i] == "'" and i + 1 < n and src[i + 1].isalnum())):
                i += 1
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


def _stub_functions_in_c(src_text: str, definitions: list[dict]) -> str:
    """Replace only active main-file definitions using Clang byte offsets."""
    data = src_text.encode()
    for node in sorted(definitions, key=lambda n: n["range"]["begin"]["offset"], reverse=True):
        start = node["range"]["begin"]["offset"]
        end = node["range"]["end"]["offset"] + 1
        name = node["loc"]["offset"]
        ret = node["type"]["qualType"].split("(", 1)[0].strip()
        if (not 0 <= start <= name < end <= len(data) or data[end-1:end] != b"}"
                or not data.startswith(node["name"].encode(), name)
                or not re.fullmatch(r"[\w\s*]+", ret)):
            raise ValueError("unsupported stub source range")
        # A shorter declaration would move column-sensitive expressions on this line.
        newline = data.find(b"\n", end)
        tail = data[end:newline if newline >= 0 else len(data)]
        if not re.fullmatch(rb"(?:[ \t\r\v\f]|/\*(?:[^*]|\*(?!/))*\*/)*(?://.*)?", tail):
            raise ValueError("tokens after function on the same line")
        body = next(c for c in node["inner"] if c["kind"] == "CompoundStmt")
        brace = body["range"]["begin"]["offset"]
        if not name < brace < end or data[brace:brace+1] != b"{":
            raise ValueError("unsupported stub body")
        signature = _mask_c_comments_and_strings(data[start:brace].decode())
        if "{" in signature or "<%" in signature:
            raise ValueError("unsupported tag definition in target declaration")
        masked = _mask_c_comments_and_strings(re.sub(r"\\\r?\n", "", data[start:end].decode()))
        if re.search(r"^\s*#|%:|\?\?=|\b(?:_Pragma|__COUNTER__)\b", masked, re.M):
            raise ValueError("function definition contains preprocessor directives")
        storage = b"static " if node.get("storageClass") == "static" else b"extern "
        decl = storage + ret.encode() + b" " + data[name:brace] + b";"
        data = data[:start] + decl + b"\n" * (data[start:end].count(b"\n") - decl.count(b"\n")) + data[end:]
    return data.decode()


def _outside_stub_lines(output, source_name, excluded):
    """Keep file and line identity even when Clang compresses blank lines."""
    result = []
    filename = ""
    number = 0
    seen = set()
    for line in output.removesuffix("\n").split("\n"):
        marker = re.fullmatch(r'# (\d+) ("(?:[^"\\]|\\.)*")(?: [1234])*', line)
        if marker:
            filename = json.loads(marker[2])
            number = int(marker[1])
            continue
        if filename == source_name and any(lo <= number <= hi for lo, hi in excluded):
            if number in seen:
                raise ValueError("ambiguous preprocessed stub lines")
            seen.add(number)
            if line.lstrip().startswith("#"):
                raise ValueError("directive expanded inside stub")
        elif line.strip():
            result.append((filename, number, line))
        number += 1
    return result


def _source_overlay(path: Path, source_name: str, contents: Path) -> list[str]:
    """Keep the same file identity for the main input and recursive includes."""
    path.write_text(json.dumps({
        "version": 0, "use-external-names": False,
        "roots": [{"type": "file", "name": os.path.abspath(source_name),
                   "external-contents": str(contents.resolve())}],
    }), encoding="utf-8")
    return ["-ivfsoverlay", str(path)]


_CONTEXT_DEP_AST_KINDS = frozenset({
    "SourceLocExpr",
    "ChooseExpr",
    "VAArgExpr",
    "GCCAsmStmt",
    "EnableIfAttr",
    "DiagnoseIfAttr",
    "OverloadableAttr",
    "ExpressionTraitExpr",
    "TypeTraitExpr",
    "GenericSelectionExpr",
})
_CONTEXT_DEP_BUILTINS = frozenset({
    "__builtin_assume",
    "__builtin_unreachable",
    "__builtin_constant_p",
    "__builtin_object_size",
    "__builtin_dynamic_object_size",
    "__builtin_return_address",
    "__builtin_frame_address",
    "__builtin_alloca",
    "__builtin_alloca_with_align",
    "__builtin_classify_type",
    "__builtin_types_compatible_p",
    "__builtin_choose_expr",
    "__builtin_LINE",
    "__builtin_COLUMN",
    "__builtin_FILE",
    "__builtin_FILE_NAME",
    "__builtin_FUNCTION",
    "__builtin_FUNCSIG",
    "__builtin_va_start",
    "__builtin_va_arg",
})


def _ast_has_inline_context_dep(nodes: list[dict], fn_names: list[str], data: bytes = b"") -> bool:
    """Return True if any target function (or transitive TU callee) uses inline-context-dependent constructs."""
    fn_defs: dict[str, list[dict]] = {}
    aliases = {}
    labels = {}

    def children(node):
        for value in node.values():
            if isinstance(value, dict):
                yield value
            elif isinstance(value, list):
                yield from (item for item in value if isinstance(item, dict))

    pending = list(nodes)
    while pending:
        n = pending.pop()
        pending.extend(children(n))
        if n.get("kind") == "FunctionDecl":
            for attr in n.get("inner", []):
                if attr.get("kind") == "AsmLabelAttr":
                    labels[n["name"]] = n.get("mangledName", "").lstrip("\x01")
                if attr.get("kind") == "AliasAttr":
                    span = attr.get("range", {})
                    begin, end = span.get("begin", {}), span.get("end", {})
                    target = None
                    if ("offset" in begin and "offset" in end and
                            "includedFrom" not in begin and "includedFrom" not in end):
                        spelling = data[begin["offset"]:end["offset"] + end["tokLen"]]
                        match = re.fullmatch(rb'(?:alias|__alias__)\s*\(\s*"([a-zA-Z_]\w*)"\s*\)', spelling)
                        if match:
                            target = match[1].decode()
                    aliases[n["name"]] = target
        if n.get("kind") == "FunctionDecl" and n.get("name") and any(
            c.get("kind") == "CompoundStmt" for c in n.get("inner", [])
        ):
            fn_defs.setdefault(n["name"], []).append(n)

    for name, label in labels.items():
        matches = {key for key, defs in fn_defs.items() if label and (
            key == label or "_" + key == label or any(d.get("mangledName") == label for d in defs))}
        if matches != {name}:
            aliases[name] = next(iter(matches)) if len(matches) == 1 else None

    visited: set[str] = set()
    queue = list(fn_names)
    # Scan remaining definitions for context-sensitive helpers hidden behind tables.
    remaining = list(fn_defs)
    while queue or remaining:
        reachable = bool(queue)
        cur = queue.pop() if reachable else remaining.pop()
        if cur in visited:
            continue
        visited.add(cur)
        if reachable and cur in aliases:
            target = aliases[cur]
            chain = {cur}
            while target in aliases:
                if target in chain:
                    return True
                chain.add(target)
                target = aliases[target]
            if target not in fn_defs:
                return True
            queue.append(target)
        defs = fn_defs.get(cur)
        if not defs:
            continue
        stack: list[dict] = list(defs)
        while stack:
            node = stack.pop()
            kind = node.get("kind")
            if kind in _CONTEXT_DEP_AST_KINDS:
                return True
            if reachable and (kind == "ArraySubscriptExpr"
                              or (kind in ("BinaryOperator", "CompoundAssignOperator")
                                  and node.get("opcode", "").rstrip("=") in ("/", "%", "<<", ">>"))
                              or (kind == "UnaryOperator" and node.get("opcode") == "*")
                              or (kind == "MemberExpr" and node.get("isArrow"))):
                return True
            if reachable and kind == "CallExpr":
                call_children = node.get("inner") or [{}]
                callee = call_children[0]
                while callee.get("kind") in ("ImplicitCastExpr", "ParenExpr"):
                    callee = (callee.get("inner") or [{}])[0]
                if (callee.get("kind") != "DeclRefExpr" or
                        (callee.get("referencedDecl") or {}).get("kind") != "FunctionDecl"):
                    return True
            if kind == "DeclRefExpr":
                ref = node.get("referencedDecl") or {}
                rname = ref.get("name")
                if rname in _CONTEXT_DEP_BUILTINS:
                    return True
                if reachable and isinstance(rname, str) and (rname in fn_defs or rname in aliases) and rname not in visited:
                    queue.append(rname)
            stack.extend(children(node))
    return False


def _run_clang(cmd, *, timeout):
    return _run_bounded(cmd, timeout=timeout, env={**os.environ, "SOURCE_DATE_EPOCH": "0"})


def _reject_time_dependencies(raw):
    if not re.search(rb"__TIMESTAMP__|__DATE__|__TIME__|date-time|\\", raw):
        return
    text = re.sub(r"\\\r?\n", "", raw.decode("utf-8", "replace"))
    masked = _mask_c_comments_and_strings(text)
    if (re.search(r"\b(?:__TIMESTAMP__|__DATE__|__TIME__)\b", masked)
            or re.search(r"(?:#\s*pragma\b|\b_Pragma\b)[^\n]*date-time", text)):
        raise ValueError("unsupported date-time dependency")


def _target_attributes(node, data):
    attrs = []
    for attr in node.get("inner", []):
        if attr["kind"] == "ParmVarDecl":
            begin, end = (attr["range"][key] for key in ("begin", "end"))
            start, stop = begin["offset"], end["offset"] + end["tokLen"]
            if "includedFrom" in begin or "includedFrom" in end or not 0 <= start < stop <= len(data):
                raise ValueError("cannot bind parameter spelling")
            ty = attr["type"]
            attrs.append(("ParmVarDecl", ty["qualType"], ty.get("desugaredQualType"),
                          data[start:stop], _target_attributes(attr, data)))
            continue
        if not attr["kind"].endswith("Attr"):
            continue
        begin, end = (attr["range"][key] for key in ("begin", "end"))
        spelling = b""
        if begin or end:
            if "includedFrom" in begin or "includedFrom" in end:
                raise ValueError("cannot bind external attribute spelling")
            start, stop = begin["offset"], end["offset"] + end["tokLen"]
            if not 0 <= start < stop <= len(data):
                raise ValueError("invalid attribute range")
            spelling = data[start:stop]
        attrs.append((attr["kind"], spelling, attr.get("visibility"), attr.get("implicit"),
                      tuple(c.get("value") for c in attr.get("inner", []))))
    return tuple(attrs)


def _dependency_paths(contents, main):
    if not contents.startswith("inputs:"):
        raise ValueError("invalid depfile")
    paths_seen = set()
    paths = contents[7:].replace("\\\n", " ")
    for token in re.findall(r"(?:\\.|[^\s\\])+", paths):
        path = Path(re.sub(r"\\([ #\t])", r"\1", token).replace("$$", "$"))
        paths_seen.add(path)
    if Path(main) not in paths_seen:
        raise ValueError("missing main input in depfile")
    return paths_seen - {Path(main)}


def _direct_callees(body):
    return {callee[1:] for line in body.splitlines()
            if (callee := _extract_non_intrinsic_call_callee(_strip_llvm_comment(line)))
            and callee.startswith("@")}


def _external_calls(body, defined, attrs, named_types=()):
    """Compare external calls with their SSA definitions and control flow."""
    body = strip_llvm_comments(body)
    # Anchor branch destinations to block order, not first use in a branch.
    labels = re.findall(r'^\s*("[^"]*"|[-\w.$]+):', body, re.M)
    locals_ = labels + re.findall(r'^\s*%("[^"]*"|[-\w.$]+)\s*=', body, re.M)
    if any(name.strip('"') in named_types for name in locals_):
        return None
    # Keep normalized locals outside the namespace of literal type tokens.
    names = {"%" + label: f"<bb{i}>" for i, label in enumerate(labels)}
    header = re.match(r'^\s*define\s+[^@\n]+@(?:"[^"]+"|[-\w.$]+)\(([^\n]*)\)[^()\n{]*\{', body)
    if not header:
        return None
    # Accept simple parameter attributes with balanced, non-nested arguments.
    params = re.sub(r'\([^()]*\)', '', header[1])
    slot = 0
    for i, part in enumerate(params.split(",") if params.strip() else []):
        part = part.strip()
        if not re.fullmatch(r'(?:ptr|i\d+|half|float|double|bfloat|%[-\w.$]+)(?:\s+[-\w.]+)*(?:\s+%(?:"[^"]+"|[-\w.$]+))?', part):
            return None
        param = re.search(r'\s(%(?:"[^"]+"|[-\w.$]+))$', part)
        token = param[1] if param else f"%{slot}"
        if token[1:].isdigit():
            if token != f"%{slot}":
                return None
            slot += 1
        if token in names or token[1:].strip('"') in named_types:
            return None
        names[token] = f"<p{i}>"

    def rename(match):
        token = match[0]
        if not token.startswith("%") or token[1:].strip('"') in named_types:
            return token
        return names.setdefault(token, f"<v{len(names)}>")

    external = False
    context = []
    for line in body.splitlines():
        code = line.strip()
        if not code:
            continue
        canonical = re.sub(r'%(?:"[^"]*"|[-\w.$]+)|"[^"]*"', rename, _expand_attrs(code, attrs))
        if not re.search(r"\b(?:call|invoke|callbr)\b", code):
            context.append(("", canonical))
            continue
        callee = _extract_non_intrinsic_call_callee(code)
        if not callee:
            if re.search(r'@llvm\.[\w.]+\(', code):
                context.append(("", canonical))
                continue
            return None
        if not callee.startswith("@") or not re.search(r"\)(?:\s+#\d+)?\s*$", code):
            return None
        if callee[1:] not in defined:
            external = True
        context.append((callee, canonical))
    return context if external else []


def _canonical_return_type(node, nodes):
    # Clang often emits only qualType on the function itself.
    ty = node["type"]
    ret = ty.get("desugaredQualType", ty["qualType"]).split("(", 1)[0].strip()
    for decl in nodes:
        if decl.get("kind") == "TypedefDecl" and decl.get("name") == ret:
            typ = decl["type"]
            return typ.get("desugaredQualType", typ["qualType"])
    return ret


def _record_abi(node, nodes, data):
    """Bind complete by-value record definitions, including nested field layouts."""
    records = {}

    def visit(ty):
        if "*" in ty:
            return
        for tag, name in re.findall(r"\b(struct|union)\s+(\w+)", ty):
            key = (tag, name)
            if key in records:
                continue
            matches = [n for n in nodes if n["kind"] == "RecordDecl" and n.get("completeDefinition")
                       and (n.get("tagUsed"), n.get("name")) == key]
            if len(matches) != 1:
                raise ValueError("unresolved ABI record")
            record = matches[0]
            if any(c["kind"] == "MaxFieldAlignmentAttr" for c in record.get("inner", [])):
                raise ValueError("unresolved pragma pack alignment")
            fields = []
            for field in record.get("inner", []):
                if field["kind"] != "FieldDecl":
                    continue
                typ = field["type"]
                canonical = typ.get("desugaredQualType", typ["qualType"])
                width = None
                if field.get("isBitfield"):
                    width = next((v["value"] for v in field["inner"] if v["kind"] == "ConstantExpr"), None)
                    if width is None:
                        raise ValueError("unresolved bitfield width")
                fields.append((field.get("name"), canonical, width, _target_attributes(field, data)))
                visit(canonical)
            records[key] = (_target_attributes(record, data), tuple(fields))
        if re.search(r"\b(?:struct|union)\s+\(", ty):
            raise ValueError("anonymous ABI record")

    visit(_canonical_return_type(node, nodes))
    for param in node["inner"]:
        if param["kind"] == "ParmVarDecl":
            typ = param["type"]
            visit(typ.get("desugaredQualType", typ["qualType"]))
    return tuple(records.items())


def _emit_tu_ir(src_path, orig_dir, ir_flags, tc, out_ll, **kwargs):
    if any(arg == "-working-directory" or arg.startswith("-working-directory=") for arg in ir_flags):
        return False, "unsupported working directory"
    with tempfile.TemporaryDirectory(prefix="popt-tv-emit-") as scratch:
        return _emit_tu_ir_in(src_path, orig_dir, ir_flags, tc, out_ll, aux=Path(scratch), **kwargs)


def _emit_tu_ir_in(
    src_path: Path,
    orig_dir: Path,
    ir_flags: list[str],
    tc: Toolchain,
    out_ll: Path,
    *,
    force_keep_fns: list[str] | None = None,
    timeout: int = 20,
    stub_fns: list[str] | None = None,
    source_name: str | None = None,
    context_dep_out: list[bool] | None = None,
    abi_out: dict | None = None,
    aux: Path,
    depfile_out: list[str] | None = None,
) -> tuple[bool, str]:
    """Compile a translation unit to LLVM IR using exact normalized flags.

    To guarantee `static` or `static inline` target functions remain present in the emitted IR
    without altering their semantics, appends `noinline`/`used` thin forwarding wrappers
    `__popt_tv_entry_<fn>` when requested.
    """
    source_name = source_name or str(src_path)
    for source in (src_path, Path(source_name)):
        if out_ll.resolve() == source.resolve() or (out_ll.exists() and source.exists() and out_ll.samefile(source)):
            return False, "output overlaps source"
    src_text = src_path.read_bytes().decode("utf-8")
    cmd = [str(tc.clang)]
    if tc.sdk_path and "-isysroot" not in ir_flags:
        cmd.extend(["-isysroot", tc.sdk_path])
    # The overlay preserves the source path and Clang’s quote search order.
    cmd.extend(ir_flags)
    wrappers: list[str] = []
    pre_deps = set()
    source_stat = src_path.stat()
    if force_keep_fns or stub_fns:
        snapshot = aux / "snapshot.c"
        snapshot.write_bytes(src_text.encode())
        os.utime(snapshot, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
        overlay = _source_overlay(aux / "source.ast.yaml", source_name, snapshot)
        if stub_fns:
            scan = _run_clang([*cmd, *overlay, "-M", "-MT", "inputs", "-MF", "-", "-x", "c", source_name],
                              timeout=timeout)
            if scan.timed_out or scan.returncode:
                return False, f"dependency scan failed: {scan.stderr[:300]}"
            try:
                pre_deps = _dependency_paths(scan.stdout, source_name)
            except ValueError as exc:
                return False, f"dependency scan failed: {exc}"
        ast = _run_clang([*cmd, *overlay, "-fsyntax-only", "-Xclang", "-ast-dump=json", "-x", "c", source_name], timeout=timeout)
        if ast.timed_out or ast.returncode:
            return False, f"ast_failed: {ast.stderr[:300]}"
        try:
            nodes = json.loads(ast.stdout)["inner"]
            targets = set(stub_fns or force_keep_fns or [])
            pending = list(nodes)
            while pending:
                decl = pending.pop()
                children = decl.get("inner", [])
                pending.extend(children)
                if decl.get("kind") == "FunctionDecl" and any(c.get("kind") == "AsmLabelAttr" for c in children):
                    label = decl.get("mangledName", "").lstrip("\x01")
                    if (decl.get("name") in targets or not label or label in targets
                            or label in {"_" + name for name in targets} or label.startswith(("__popt_tv_entry_", "___popt_tv_entry_"))):
                        return False, "unsupported_asm_label"
            definitions = []
            for fn in (stub_fns or force_keep_fns or []):
                validate_c_identifier(fn, "tv_fn")
                if not stub_fns and any(n.get("name") == f"__popt_tv_entry_{fn}" for n in nodes):
                    return False, f"existing_tv_entry: {fn}"
                matches = [n for n in nodes if n["kind"] == "FunctionDecl" and n.get("name") == fn
                           and any(c["kind"] == "CompoundStmt" for c in n.get("inner", []))]
                if len(matches) != 1 or matches[0].get("variadic"):
                    return False, f"ambiguous_or_unsupported_definition: {fn}"
                node = matches[0]
                if abi_out is not None:
                    # Internal functions may disappear entirely after inlining.
                    attrs = _target_attributes(node, src_text.encode())
                    abi_out[fn] = (node.get("storageClass"), node.get("inline"), node.get("isInlineSpecified"),
                                   node["type"]["qualType"], node["type"].get("desugaredQualType"),
                                   _canonical_return_type(node, nodes), attrs, _record_abi(node, nodes, src_text.encode()))
                if stub_fns:
                    if "includedFrom" in node["loc"]:
                        return False, f"header_definition: {fn}"
                    definitions.append(node)
                    continue
                ret = node["type"]["qualType"].split("(", 1)[0].strip()
                params = [c["type"]["qualType"] for c in node["inner"] if c["kind"] == "ParmVarDecl"]
                names = [f"__popt_arg_{i}" for i in range(len(params))]
                decl = ", ".join(f"{t} {n}" for t, n in zip(params, names)) or "void"
                keyword = "" if ret == "void" else "return "
                # Clang checks the reconstructed definition against the actual function type.
                wrappers.append(
                    wrapper_macro_guard(*re.findall(r"[A-Za-z_]\w*", f"{ret} {decl}"), f"__popt_tv_entry_{fn}")
                    + f"#ifdef {fn}\n#error ambiguous TV target macro\n#endif\n"
                    f"__typeof__({fn}) __popt_tv_entry_{fn};\n"
                    f"__attribute__((noinline, used)) {ret} __popt_tv_entry_{fn}({decl}) "
                    f"{{ {keyword}{fn}({', '.join(names)}); }}\n"
                )
            if stub_fns:
                if context_dep_out is not None and _ast_has_inline_context_dep(nodes, stub_fns, src_text.encode()):
                    context_dep_out.append(True)
                data = src_text.encode()
                src_text = _stub_functions_in_c(src_text, definitions)
                excluded = []
                boundaries = {}
                for node in sorted(definitions, key=lambda n: n["range"]["begin"]["offset"]):
                    start = node["range"]["begin"]["offset"]
                    end = node["range"]["end"]["offset"]
                    if data[data.rfind(b"\n", 0, start) + 1:start].strip():
                        raise ValueError("tokens before stub on the same line")
                    boundaries[data.count(b"\n", 0, start)] = True
                    boundaries[data.count(b"\n", 0, end) + 1] = False
                # Track contiguous physical runs without allocating by logical line number.
                number = 1
                runs = []
                stub = False
                for row, raw in enumerate(data.removesuffix(b"\n").split(b"\n")):
                    stub = boundaries.get(row, stub)
                    if not runs or row in boundaries or number != runs[-1][1] + 1:
                        runs.append([number, number, stub])
                    else:
                        runs[-1][1] = number
                    marker = re.match(rb"^\s*#\s*(?:line\s+)?(\d+)\b", raw)
                    if not marker and re.match(rb"^\s*#\s*line\b", raw):
                        raise ValueError("unresolved logical line directive")
                    number = int(marker[1]) if marker else number + 1
                for index, (lo, hi, stub) in enumerate(runs):
                    if stub:
                        if any(a <= hi and lo <= b for j, (a, b, _) in enumerate(runs) if j != index):
                            raise ValueError("ambiguous logical stub lines")
                        excluded.append((lo, hi))
                original = _run_clang([*cmd, *overlay, "-E", "-x", "c", source_name], timeout=timeout)
                if original.timed_out or original.returncode:
                    return False, "original preprocessing failed"
                outside = _outside_stub_lines(original.stdout, source_name, excluded)
        except (KeyError, ValueError, TypeError, RecursionError) as exc:
            return False, f"unsupported_ast: {exc}"

    if wrappers:
        src_text += "\n#if __INCLUDE_LEVEL__ == 0\n" + "".join(wrappers) + "#endif\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".c", dir=aux) as stream:
        tmp_src = Path(stream.name)
        if tmp_src.resolve() == src_path.resolve():
            return False, "temporary file overlaps source"
        stream.write(src_text)
        stream.flush()
        os.utime(tmp_src, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
        cmd.extend(_source_overlay(aux / "source.yaml", source_name, tmp_src))
        pp = [*cmd, "-E", "-x", "c", source_name]
        first = _run_clang(pp, timeout=timeout)
        second = _run_bounded(pp, timeout=timeout, env={**os.environ, "SOURCE_DATE_EPOCH": "86401"})
        for result in (first, second):
            if result.timed_out or result.returncode:
                return False, f"preprocessing failed: {result.stderr.strip()[:300]}"
        if stub_fns:
            try:
                if outside != _outside_stub_lines(first.stdout, source_name, excluded):
                    return False, "stubbing changed non-target preprocessing"
            except ValueError as exc:
                return False, f"unsupported preprocessing: {exc}"
        if first.stdout != second.stdout or re.search(r"^\s*#\s*pragma\b.*diagnostic.*date-time", first.stdout, re.M):
            return False, "unsupported date-time dependency"
        cmd.extend(["-Werror=date-time", "-MD", "-MT", "inputs", "-MF", str(aux / "inputs.d"),
                    "-Wno-unused-command-line-argument", "-S", "-emit-llvm", "-x", "c", source_name, "-o", str(aux / "fresh.ll")])

        res = _run_clang(cmd, timeout=timeout)
    if res.timed_out:
        return False, "ir_emit_timeout"
    if res.returncode != 0:
        return False, f"ir_emit_failed: {res.stderr.strip()[:300]}"
    try:
        fresh = (aux / "fresh.ll").read_text(encoding="utf-8")
        if not fresh.strip():
            return False, "ir_emit_failed: empty LLVM IR"
        check = _run_clang([str(tc.clang.parent / "llvm-as"), "-disable-output", str(aux / "fresh.ll")],
                           timeout=timeout)
        if check.timed_out or check.returncode:
            return False, f"ir_emit_failed: invalid LLVM IR: {check.stderr[:300]}"
        depfile = (aux / "inputs.d").read_text()
        protected = pre_deps | _dependency_paths(depfile, source_name) | {src_path, Path(source_name)}
        stream = tempfile.NamedTemporaryFile(dir=out_ll.parent, delete=False)
        staged = Path(stream.name)
        try:
            with stream:
                stream.write(fresh.encode())
            for path in protected:
                if out_ll.resolve() == path.resolve() or (out_ll.exists() and path.exists() and out_ll.samefile(path)):
                    return False, "output overlaps dependency"
            os.replace(staged, out_ll)
        finally:
            staged.unlink(missing_ok=True)
    except (ValueError, OSError) as exc:
        return False, f"ir_emit_failed: {exc}"
    if depfile_out is not None:
        depfile_out.append(depfile)
    return True, "ok"


def _non_target_pp(src, source_name, orig_dir, flags, tc, tmp_src, targets, timeout, trusted):
    """Compare raw preprocessor bytes outside unambiguous target definitions."""
    cmd = [str(tc.clang)]
    if tc.sdk_path and "-isysroot" not in flags:
        cmd.extend(["-isysroot", tc.sdk_path])
    cmd.extend(flags)
    with tempfile.TemporaryDirectory(prefix="popt-tv-pp-") as scratch:
        return _compare_pp(cmd, src, source_name, Path(scratch), targets, timeout, trusted)


def _compare_pp(cmd, src, source_name, scratch, targets, timeout, trusted):
    pp = scratch / "source.i"
    try:
        overlay = _source_overlay(scratch / "source.pp.yaml", source_name, src)
        res = _run_clang([*cmd, *overlay, "-E", "-x", "c", source_name, "-o", str(pp)], timeout=timeout)
        if res.timed_out or res.returncode:
            return None
        ast = _run_clang([*cmd, "-x", "cpp-output", "-fsyntax-only", "-Xclang", "-ast-dump=json", str(pp)], timeout=timeout)
        if ast.timed_out or ast.returncode:
            return None
        data = pp.read_bytes()
        ranges = {}
        expanded_attrs = {}
        nodes = json.loads(ast.stdout)["inner"]
        tags = [n["range"]["begin"]["offset"] for n in nodes if n["kind"] in ("EnumDecl", "RecordDecl")
                and "offset" in n.get("range", {}).get("begin", {})]
        for node in nodes:
            name = node.get("name")
            if node["kind"] != "FunctionDecl" or name not in targets:
                continue
            if not any(c["kind"] == "CompoundStmt" for c in node.get("inner", [])):
                continue
            start = node["range"]["begin"]["offset"]
            end = node["range"]["end"]["offset"] + 1
            pos = node["loc"]["offset"]
            if (name in ranges or not 0 <= start <= pos < end <= len(data)
                    or not data.startswith(name.encode(), pos) or data[end-1:end] != b"}"):
                return None
            body = next(c for c in node["inner"] if c["kind"] == "CompoundStmt")
            brace = body["range"]["begin"]["offset"]
            # Parameter tags need not appear among the top-level AST siblings.
            if any(start <= offset < brace for offset in tags) or re.search(rb"\{|<%", data[start:brace]):
                return None
            expanded_attrs[name] = _target_attributes(node, data)
            ranges[name] = (start, end)
        if set(ranges) != set(targets):
            return None
        parts = []
        cursor = 0
        for start, end in sorted(ranges.values()):
            spliced = re.sub(rb"\\\r?\n", b"", data[start:end])
            if start < cursor or re.search(rb"^\s*#|%:|\?\?=|\b_Pragma\b", spliced, re.M):
                return None
            parts.append(data[cursor:start])
            # Keep newline count of elided target definitions so subsequent line numbers stay aligned.
            parts.append(b"\n" * data[start:end].count(b"\n"))
            cursor = end
        parts.append(data[cursor:])
        joined = b"".join(parts)
        marker_re = re.compile(rb'^# (\d+) ("(?:[^"\\]|\\.)*")((?: [1234])*)\r?$')
        cur_file = b""
        cur_line = 0
        in_sys = False
        pp_lines = []
        files = set()
        sdk_files = set()
        simd_files = set()
        wrappers = set()
        simd_stack = [False]
        # Match the build driver's generated includes, including memcpy-based vector loads.
        simd_headers = {"arm_neon.h", "immintrin.h", "emmintrin.h", "string.h"}
        for raw_line in joined.splitlines():
            m = marker_re.match(raw_line)
            if m:
                cur_line = int(m.group(1))
                parent_file, cur_file = cur_file, m.group(2)
                markers = m.group(3).split()
                in_sys = b"3" in markers
                if in_sys and cur_file not in files:
                    header = Path(os.fsdecode(cur_file[1:-1])).resolve()
                    if any(root in header.parents for root in trusted):
                        sdk_files.add(cur_file)
                files.add(cur_file)
                if b"1" in markers:
                    path = Path(os.fsdecode(cur_file[1:-1]))
                    allowed = cur_file in sdk_files and path.name in simd_headers
                    # A direct intrinsic wrapper can forward to the same SDK
                    # header via include_next. Never treat its rows as trusted.
                    if allowed and len(simd_stack) == 2 and path.name != "string.h":
                        parent = Path(os.fsdecode(parent_file[1:-1]))
                        if parent.name == path.name:
                            wrappers.add(parent.resolve())
                    simd_stack.append(simd_stack[-1] or allowed)
                    # Macro-only headers contribute entry markers but no tokens.
                    if simd_stack[-1] and cur_file in sdk_files:
                        simd_files.add(path.resolve())
                elif b"2" in markers and len(simd_stack) > 1:
                    simd_stack.pop()
                continue
            if raw_line.strip():
                pp_lines.append(((cur_file, in_sys, cur_line, raw_line), simd_stack[-1]))
            cur_line += 1
        return pp_lines, files, sdk_files, simd_files, wrappers, expanded_attrs
    except (OSError, KeyError, ValueError, TypeError, RecursionError):
        return None


def validate_tu_patch(
    orig_src: Path,
    patched_src: Path,
    fn_names: list[str],
    compiler_cmd: list[str],
    tc: Toolchain,
    *,
    source_name: str | None = None,
    width_bytes: int = 16,
    fp_mode: str = "lhs-implied",
    out_dir: Path | None = None,
    replay_dir: Path | None = None,
    replay_kinds: dict[str, str] | None = None,
    output_artifact: Path | None = None,
    force: bool = False,
    timeout: int = 20,
) -> dict:
    """Validate that `patched_src` is IR-equivalent to `orig_src` under `compiler_cmd`.

    1. Emits LLVM IR for both `orig_src` and `patched_src` using the exact normalized build flags.
    2. For each function in `fn_names`, proves equivalence via PulseEquiv F* LRAT (`prove-pair`)
       and replays the resulting proof bundle completely solver-free (`replay-pair`).
    3. Checks that all non-target, non-helper functions defined in the TU have byte-identical IR.
    4. Records cryptographic hashes of `orig_src`, `patched_src`, normalized build flags,
       proof bundle manifests, and (if provided) the final compiled object/binary.
    """
    reason = _detect_unsafe_wrapper(compiler_cmd)
    driver = Path(compiler_cmd[_compiler_driver_index(compiler_cmd)]).name if compiler_cmd else ""
    if re.fullmatch(r"clang(?:-[0-9.]+)?", driver) is None and not reason:
        reason = "unsupported_non_clang_driver"
        if len(compiler_cmd) > 1 and Path(compiler_cmd[1]).name.startswith("clang"):
            reason = f"unsupported_wrapper_or_driver:{driver}"
    if any(arg.startswith("--driver-mode=") and arg not in ("--driver-mode=gcc", "--driver-mode=cc")
           for arg in compiler_cmd):
        reason = "unsupported --driver-mode"
    if any(arg.startswith("@") for arg in compiler_cmd):
        reason = "response file unsupported"
    if any(arg.startswith(("-Xclang", "-Xpreprocessor", "-Wp,", "-mllvm", "--config",
                           "-working-directory", "-dependency-file", "-ivfsoverlay", "--output", "-fplugin", "-fpass-plugin")) for arg in compiler_cmd):
        reason = "unsupported compiler forwarding or output flag"
    if reason:
        return {"schema": TV_REPORT_SCHEMA, "verified": False, "error": reason, "functions": []}
    executable = compiler_cmd[_compiler_driver_index(compiler_cmd)]
    resolved = shutil.which(executable)
    if not resolved or not tc.clang.samefile(resolved):
        return {"schema": TV_REPORT_SCHEMA, "verified": False, "error": "compiler identity mismatch", "functions": []}
    default_name = str(orig_src)
    inputs = (orig_src.absolute(), patched_src.absolute())
    orig_src = orig_src.resolve()
    patched_src = patched_src.resolve()
    if not orig_src.is_file():
        raise ValueError(f"original source not found: {orig_src}")
    if not patched_src.is_file():
        raise ValueError(f"patched source not found: {patched_src}")
    if not fn_names:
        raise ValueError("at least one function name is required for TV validation")
    for fn in fn_names:
        validate_c_identifier(fn, "tv_fn")
    if out_dir is not None:
        # Caller IDs contain a hyphen and cannot collide with C identifiers.
        if len({name.casefold() for name in fn_names}) != len(fn_names):
            raise ValueError("TV bundle name collision")
        _check_no_symlinks_in_path(out_dir)

    dependencies = {}

    def check_destination(name):
        from .reprove import validate_safe_out_dir

        assert out_dir is not None
        protected = [p for p in (*inputs, *dependencies, output_artifact, replay_dir) if p is not None]
        validate_safe_out_dir(out_dir / f"tv_bundle_{name}", protected)

    if out_dir is not None:
        for name in fn_names:
            check_destination(name)
    input_stats = [path.stat() for path in inputs]
    data = tuple(path.read_bytes() for path in inputs)
    time_macro = re.compile(rb"__TIMESTAMP__|__DATE__|__TIME__")
    mtimes = {path: st.st_mtime_ns for path, st, raw in zip(inputs, input_stats, data)
              if time_macro.search(raw)}
    hashes = tuple(hashlib.sha256(raw).hexdigest() for raw in data)

    # Mixed-language builds select the C invocation before entering standalone TV.
    active_lang = None
    input_lang = None
    seen_input = False
    i = _compiler_driver_index(compiler_cmd) + 1
    while i < len(compiler_cmd):
        tok = compiler_cmd[i]
        if not tok.startswith("-") and (_is_source_input_token(tok, {orig_src, patched_src})
                                        or (active_lang is not None and Path(tok).is_file())):
            if seen_input or (source_name is not None and source_name != tok):
                return {"schema": TV_REPORT_SCHEMA, "verified": False, "error": "source_name_mismatch",
                        "reason": "source_name_mismatch", "source_name": source_name, "functions": []}
            source_name = tok
            input_lang = active_lang
            seen_input = True
        if tok.startswith("-x"):
            lang = tok[2:]
            if tok == "-x" and i + 1 < len(compiler_cmd):
                lang = compiler_cmd[i + 1]
            active_lang = None if lang == "none" else lang
        if _is_cpp_std_flag(tok) or tok == "-P":
            raise ValueError(f"unsupported C TV flag: {tok}")
        i += 2 if tok in _FLAGS_WITH_ARG else 1

    source_name = source_name or default_name
    source_target = Path(source_name).resolve()
    if source_target not in (orig_src, patched_src):
        return {"schema": TV_REPORT_SCHEMA, "verified": False, "error": "source_name_mismatch",
                "reason": "source_name_mismatch", "source_name": source_name, "functions": []}
    source_hash = hashes[0 if source_target == orig_src else 1]
    effective = input_lang if seen_input else active_lang
    force_c = effective == "c"
    if effective is not None and not force_c:
        raise ValueError(f"TV supports only C, got -x {effective}")
    if not force_c and (Path(source_name).suffix != ".c" or "++" in Path(executable).name):
        return {"schema": TV_REPORT_SCHEMA, "verified": False, "error": "TV supports only C", "functions": []}
    norm_cmd = normalize_single_c_compiler_cmd(compiler_cmd, {orig_src, patched_src})
    ir_flags = extract_ir_build_flags(norm_cmd, {orig_src, patched_src})
    if force_c:
        ir_flags.extend(["-x", "c"])
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path and "-isysroot" not in ir_flags else []
    flags_sha = hashlib.sha256("\0".join([source_name, *sdk, *ir_flags]).encode("utf-8")).hexdigest()
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"

    results: list[dict] = []
    staged_tv_bundles: list[tuple[int, str, Path]] = []
    all_ok = True
    unchanged_preserved = True
    unexpected_diffs: list[str] = []

    with tempfile.TemporaryDirectory(prefix="popt-tv-") as tmp_str:
        tmp = Path(tmp_str)
        original, patched = tmp / "before.c", tmp / "after.c"
        for snapshot, raw, st in zip((original, patched), data, input_stats):
            snapshot.write_bytes(raw)
            os.utime(snapshot, ns=(st.st_atime_ns, st.st_mtime_ns))
        orig_ll = tmp / "orig.ll"
        patched_ll = tmp / "patched.ll"

        scanned = {}
        traces = {}

        def include_trace(result):
            return re.findall(r"^\.+ .+$", result.stderr, re.M)

        header_roots = []
        snapshots = {}
        try:
            for snapshot in (original, patched):
                _reject_time_dependencies(snapshot.read_bytes())
                overlay = _source_overlay(snapshot.with_suffix(".deps.yaml"), source_name, snapshot)
                deps = _run_clang([str(tc.clang), *sdk, *ir_flags, *overlay, "-H", "-M", "-MT", "inputs",
                                     "-MF", "-", "-x", "c", source_name], timeout=timeout)
                if deps.timed_out or deps.returncode or not deps.stdout.startswith("inputs:"):
                    raise ValueError(deps.stderr[:300] or "invalid dependency list")
                traces[snapshot] = include_trace(deps)
                scanned[snapshot] = _dependency_paths(deps.stdout, source_name)
                for path in scanned[snapshot]:
                    if path in dependencies:
                        continue
                    stat = path.stat()
                    identity = (stat.st_dev, stat.st_ino)
                    if identity not in snapshots:
                        copy = tmp / f"header-{len(snapshots)}"
                        raw = path.read_bytes()
                        _reject_time_dependencies(raw)
                        copy.write_bytes(raw)
                        os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                        snapshots[identity] = (copy, _sha256_file(copy), bool(time_macro.search(raw)))
                    copy, dependencies[path], time_sensitive = snapshots[identity]
                    if time_sensitive:
                        mtimes[path] = stat.st_mtime_ns
                    header_roots.append({"type": "file", "name": os.path.abspath(path),
                                         "external-contents": str(copy)})
            headers = tmp / "headers.yaml"
            headers.write_text(json.dumps({"version": 0, "use-external-names": False, "roots": header_roots}))
            build_flags = [*ir_flags, "-ivfsoverlay", str(headers)]
        except (OSError, ValueError) as exc:
            return {"schema": TV_REPORT_SCHEMA, "verified": False, "error": f"dependency scan failed: {exc}",
                    "functions": [], "source_name": source_name, "ir_flags": ir_flags, "ir_flags_sha256": flags_sha}

        if out_dir is not None:
            for name in fn_names:
                check_destination(name)

        def sources_match(*, rescan=True):
            try:
                if rescan:
                    for snapshot, path in zip((original, patched), inputs):
                        # Preserve the driver's spelling for the corresponding input only
                        # (e.g. /var vs /private/var in quoted include paths).
                        main = (source_name if path.resolve() == source_target
                                and path.parent.resolve() == Path(source_name).parent.resolve() else str(path))
                        if snapshot == patched and inputs[0] == inputs[1]:
                            continue
                        # Build stages patched inputs outside the original quote-search directory.
                        quote = []
                        if snapshot == patched and inputs[1].parent != inputs[0].parent:
                            quote = ["-iquote", str(Path(source_name).parent)]
                        deps = _run_clang([str(tc.clang), *sdk, *quote, *ir_flags, "-H", "-M", "-MT",
                                             "inputs", "-MF", "-", "-x", "c", main], timeout=timeout)
                        if deps.timed_out or deps.returncode:
                            return False, "dependency rescan failed"
                        paths = _dependency_paths(deps.stdout, main)
                        if {p.absolute() for p in paths} != {p.absolute() for p in scanned[snapshot]}:
                            return False, "dependency set changed"
                        if include_trace(deps) != traces[snapshot]:
                            return False, "dependency include order changed"
                if Path(source_name).resolve() != source_target or _sha256_file(Path(source_name)) != source_hash:
                    return False, "source_changed"
                if tuple(_sha256_file(path) for path in inputs) != hashes:
                    return False, "source_changed"
                if any(_sha256_file(path) != digest for path, digest in dependencies.items()):
                    return False, "dependency content changed"
                if any(path.stat().st_mtime_ns != stamp for path, stamp in mtimes.items()):
                    return False, "input mtime changed"
                return True, "ok"
            except (OSError, ValueError) as exc:
                return False, f"input check failed: {exc}"

        target_abi = {original: {}, patched: {}}

        def compile_checked(snapshot, ll, *, wrapped=True):
            ok, reason = sources_match(rescan=False)
            if not ok:
                return False, reason
            depfiles = []
            try:
                ok, note = _emit_tu_ir(snapshot, orig_src.parent, build_flags, tc, ll,
                                       force_keep_fns=fn_names if wrapped else [], timeout=timeout, source_name=source_name,
                                       depfile_out=depfiles, abi_out=target_abi[snapshot])
                if not ok:
                    return ok, note
                if not depfiles or _dependency_paths(depfiles[0], source_name) != scanned[snapshot]:
                    return False, "dependency set changed"
            except (OSError, ValueError) as exc:
                return False, f"invalid depfile: {exc}"
            return sources_match(rescan=False)

        for label, snapshot, ll in (("orig", original, orig_ll), ("patched", patched, patched_ll)):
            ok, note = compile_checked(snapshot, ll)
            if not ok:
                diffs = {"source_changed": ["source_changed"], "dependency content changed": ["source_changed"],
                         "dependency set changed": ["non_target_preprocessing"]}
                return {
                    "schema": TV_REPORT_SCHEMA,
                    "verified": False,
                    "error": f"{label}_{note}", "reason": note,
                    "orig_src_sha256": hashes[0], "patched_src_sha256": hashes[1],
                    "unchanged_symbols_preserved": False,
                    "unexpected_symbol_diffs": diffs.get(note, []),
                    "source_name": source_name, "ir_flags": ir_flags,
                    "ir_flags_sha256": flags_sha,
                    "functions": [],
                }

        def checked_globals(ir: str) -> dict[str, str]:
            nonlocal unchanged_preserved
            parsed = _extract_module_globals(ir)
            if len(re.findall(r"^[ \t]*@[^\n]*=", ir, re.M)) != len(parsed):
                unchanged_preserved = False
                if "unparsed_global" not in unexpected_diffs:
                    unexpected_diffs.append("unparsed_global")
            return parsed

        def read_ir(path):
            ir = path.read_text(encoding="utf-8")
            attrs = _extract_attr_groups(ir)
            defs = _extract_defined_ir_functions(ir)
            for _, body in defs.values():
                for ref in re.findall(r'"(?:\\.|[^"\\])*"|#\d+\b', body):
                    if ref.startswith("#") and ref not in attrs:
                        raise ValueError(f"unresolved attribute group: {ref}")
            return (ir, defs, checked_globals(ir), attrs,
                    (_module_metadata(ir), _extract_ir_declares(ir), _extract_named_types(ir), _section_order(ir)))

        def invalid_ir(exc):
            return {"schema": TV_REPORT_SCHEMA, "verified": False, "error": f"invalid IR: {exc}",
                    "source_name": source_name, "functions": [], "unchanged_symbols_preserved": False,
                    "unexpected_symbol_diffs": ["invalid_ir"]}

        try:
            orig_ll_text, orig_defs, orig_globals, orig_attrs, orig_info = read_ir(orig_ll)
            patched_ll_text, patched_defs, patched_globals, patched_attrs, patched_info = read_ir(patched_ll)
        except (OSError, ValueError) as exc:
            return invalid_ir(exc)
        for ir, defs in ((orig_ll_text, orig_defs), (patched_ll_text, patched_defs)):
            if len(re.findall(r"^define\b", ir, re.M)) != len(defs):
                unchanged_preserved = False
                unexpected_diffs.append("unparsed_define")
        def _extract_module_asm(ir_text: str) -> list[str]:
            """Extract top-level module asm directives (single-line, indented continuation, or braced blocks)."""
            out_asm: list[str] = []
            ir_lines = ir_text.splitlines()
            idx = 0
            in_define = False
            while idx < len(ir_lines):
                ln = ir_lines[idx]
                if ln.startswith("define "):
                    in_define = True
                if in_define:
                    if ln.strip() == "}":
                        in_define = False
                    idx += 1
                    continue
                if re.match(r"^\s*module\s+asm\b", ln):
                    blk = [ln]
                    idx += 1
                    while idx < len(ir_lines) and (
                        ir_lines[idx].startswith((" ", "\t")) or ir_lines[idx].strip() == "}"
                    ):
                        blk.append(ir_lines[idx])
                        if ir_lines[idx].strip() == "}":
                            idx += 1
                            break
                        idx += 1
                    out_asm.append("\n".join(blk))
                    continue
                if re.search(r"\basm\b", ln) and not ln.lstrip().startswith(";"):
                    out_asm.append(ln)
                idx += 1
            return out_asm

        def check_named_types(before, after) -> None:
            nonlocal unchanged_preserved
            if before[0] != after[0]:
                unchanged_preserved = False
                unexpected_diffs.append("module_metadata")
            if before[1] != after[1]:
                unchanged_preserved = False
                unexpected_diffs.append("declare")
            if before[3] != after[3]:
                unchanged_preserved = False
                unexpected_diffs.append("section_order")
            left, right = before[2], after[2]
            for name in sorted(left.keys() | right.keys()):
                if left.get(name) != right.get(name):
                    unchanged_preserved = False
                    if f"type:{name}" not in unexpected_diffs:
                        unexpected_diffs.append(f"type:{name}")

        # An unknown wrapper argument can inhibit interprocedural constant propagation.
        # Record real-build differences and reject any not covered by target proof
        # or modular-congruence caller exemption.
        unwrapped_diffs: list[tuple[str, str]] = []
        if any(abi[0] == "static" for targets in target_abi.values() for abi in targets.values()):
            real = []
            for snapshot, name in ((original, "orig_real.ll"), (patched, "patched_real.ll")):
                path = tmp / name
                ok, note = compile_checked(snapshot, path, wrapped=False)
                if not ok:
                    return invalid_ir(note)
                try:
                    ir, defs, storage, attrs, info = read_ir(path)
                except (OSError, ValueError) as exc:
                    return invalid_ir(exc)
                if len(re.findall(r"^define\b", ir, re.M)) != len(defs):
                    return invalid_ir("unparsed unwrapped definition")
                real.append((ir, defs, storage, attrs, info))
            left, right = real
            check_named_types(left[4], right[4])
            if _extract_module_asm(left[0]) != _extract_module_asm(right[0]):
                unchanged_preserved = False
                unexpected_diffs.append("unwrapped:module asm")

            def bodies(defs, attrs):
                return {sym: _expand_attrs(body, attrs) for sym, (_, body) in defs.items()}

            for prefix, old, new, wrapped_old, wrapped_new in (
                ("", bodies(left[1], left[3]), bodies(right[1], right[3]),
                 bodies(orig_defs, orig_attrs), bodies(patched_defs, patched_attrs)),
                ("global:", left[2], right[2], orig_globals, patched_globals),
            ):
                for sym in sorted(old.keys() | new.keys()):
                    pair = old.get(sym), new.get(sym)
                    if pair[0] != pair[1] and pair != (wrapped_old.get(sym), wrapped_new.get(sym)):
                        unwrapped_diffs.append((prefix, sym))

        check_named_types(orig_info, patched_info)
        if _extract_module_asm(orig_ll_text) != _extract_module_asm(patched_ll_text):
            unchanged_preserved = False
            unexpected_diffs.append("module asm")

        # Check non-target functions (modified, removed, or unexpectedly added) and module globals for drift
        allowed_changed = set(fn_names) | {f"__popt_tv_entry_{fn}" for fn in fn_names}
        # Clang emits the linkage, visibility, calling convention and types on
        # the define line. Expand groups without dropping trailing ABI clauses.
        def target_signature(defs, fn, attrs):
            if fn not in defs:
                return None
            header = defs[fn][1].split("\n", 1)[0]
            return _expand_attrs(header, attrs)

        for fn in fn_names:
            if (target_abi[original].get(fn) != target_abi[patched].get(fn)
                    or target_signature(orig_defs, fn, orig_attrs) != target_signature(patched_defs, fn, patched_attrs)):
                unchanged_preserved = False
                unexpected_diffs.append(f"target_abi:{fn}")
        non_target_fn_diffs: dict[str, str] = {}
        raw_global_diffs: list[str] = []
        for sym, (o_hash, o_body) in orig_defs.items():
            if sym in allowed_changed:
                continue
            p_entry = patched_defs.get(sym)
            if p_entry is None or _expand_attrs(o_body, orig_attrs) != _expand_attrs(p_entry[1], patched_attrs):
                non_target_fn_diffs[sym] = sym
        for sym in patched_defs:
            if sym in orig_defs or sym in allowed_changed:
                continue
            unchanged_preserved = False
            unexpected_diffs.append(f"added_fn:{sym}")
        for sym, o_ghash in orig_globals.items():
            if patched_globals.get(sym) != o_ghash:
                raw_global_diffs.append(f"global:{sym}")
        for sym in patched_globals:
            if sym not in orig_globals:
                raw_global_diffs.append(f"added_global:{sym}")

        # Stubbing a target can erase static storage still read by an inlined caller.
        roots = {ref for defs in (orig_defs, patched_defs)
                 for sym, (_, body) in defs.items() if sym not in allowed_changed
                 for ref in _global_refs(body)}
        try:
            observable = _observable_globals(orig_ll_text, roots) | _observable_globals(patched_ll_text, roots)
        except ValueError as exc:
            return invalid_ir(exc)
        changed_storage = set()
        if raw_global_diffs:
            for fn in fn_names:
                for ir, defs in ((orig_ll_text, orig_defs), (patched_ll_text, patched_defs)):
                    if fn in defs:
                        refs = _global_refs(defs[fn][1])
                        if any(orig_globals.get(g) != patched_globals.get(g)
                               for g in _observable_globals(ir, refs, public=False)):
                            changed_storage.add(fn)
        for sym in sorted(observable):
            if orig_globals.get(sym) != patched_globals.get(sym):
                unchanged_preserved = False
                unexpected_diffs.append(("global:" if sym in orig_globals else "added_global:") + sym)

        # Modular congruence check: if non-target callers or module globals drifted only because
        # `-O3` inlined/specialized a `static` target function or because target-local constants
        # (e.g. LUT tables / local string literals) changed inside `fn_names`, re-emit both TUs
        # with `fn_names` abstracted as external declarations (no bodies). If every non-target
        # function and every non-target global is byte-identical under abstraction, the drift is
        # proved to come solely from the verified target functions.
        # Generated SIMD includes may add trusted SDK dependencies. Require the
        # exact scan for each compile and check any delta against the PP trace.
        inline_context_dep: list[bool] = []
        exempt_callers: dict[str, set[str]] = {}
        added = scanned[patched] - scanned[original]
        removed = scanned[original] - scanned[patched]
        needs_stubs = bool(non_target_fn_diffs or raw_global_diffs)
        if needs_stubs or added or removed:
            trusted = []
            if tc.sdk_path:
                trusted.append(Path(tc.sdk_path).resolve())
            elif Path("/usr/include").is_dir():
                trusted.append(Path("/usr/include").resolve())
            resource = _run_clang([str(tc.clang), "-print-resource-dir"], timeout=timeout)
            if not resource.returncode and resource.stdout.strip():
                trusted.append(Path(resource.stdout.strip()).resolve())

            def outside_targets(src, ll):
                return _non_target_pp(src, source_name, orig_src.parent, build_flags, tc, ll.with_suffix(".c"), fn_names, timeout, trusted)

            before = outside_targets(original, orig_ll)
            after = outside_targets(patched, patched_ll) if before is not None else None
            pp_ok = False
            if before is not None and after is not None:
                existing = before[1]
                sdk_files = before[2] | after[2]

                def ordered(rows):
                    # Only adjacent SDK/resource headers can exchange positions.
                    result = []
                    group = {}
                    for row, simd in rows:
                        file, system, _, _ = row
                        if system and file in sdk_files:
                            if file in existing or not simd:
                                group.setdefault(file, []).append(row)
                        else:
                            if group:
                                result.append(group)
                                group = {}
                            result.append(row)
                    if group:
                        result.append(group)
                    return result

                permitted = after[3] if needs_stubs else after[3] | after[4]
                pp_ok = (before[5] == after[5] and not removed and all(path.resolve() in permitted for path in added)
                         and (not needs_stubs or ordered(before[0]) == ordered(after[0])))
            if not pp_ok:
                unchanged_preserved = False
                unexpected_diffs.extend([*non_target_fn_diffs.values(), *raw_global_diffs, "non_target_preprocessing"])
            elif needs_stubs:
                orig_st_ll = tmp / "orig_stub.ll"
                patched_st_ll = tmp / "patched_stub.ll"
                ok_ost, _ = _emit_tu_ir(
                    original, orig_src.parent, build_flags, tc, orig_st_ll,
                    force_keep_fns=[], timeout=timeout, stub_fns=fn_names, source_name=source_name,
                    context_dep_out=inline_context_dep,
                )
                ok_pst, _ = _emit_tu_ir(
                    patched, orig_src.parent, build_flags, tc, patched_st_ll,
                    force_keep_fns=[], timeout=timeout, stub_fns=fn_names, source_name=source_name,
                    context_dep_out=inline_context_dep,
                )
                if ok_ost and ok_pst:
                    try:
                        ost_text, ost_defs, ost_globals, ost_attrs, ost_info = read_ir(orig_st_ll)
                        pst_text, pst_defs, pst_globals, pst_attrs, pst_info = read_ir(patched_st_ll)
                    except (OSError, ValueError) as exc:
                        return invalid_ir(exc)
                    check_named_types(ost_info, pst_info)
                    if any(len(re.findall(r"^define\b", ir, re.M)) != len(defs)
                           for ir, defs in ((ost_text, ost_defs), (pst_text, pst_defs))):
                        unchanged_preserved = False
                        unexpected_diffs.append("unparsed_stub_define")
                    for sym, diff_item in non_target_fn_diffs.items():
                        o_st = ost_defs.get(sym)
                        p_st = pst_defs.get(sym)
                        if (o_st is None or p_st is None or
                                _expand_attrs(o_st[1], ost_attrs) != _expand_attrs(p_st[1], pst_attrs)):
                            unchanged_preserved = False
                            unexpected_diffs.append(diff_item)
                            continue
                        callees = _direct_callees(o_st[1]).intersection(fn_names)
                        if callees and sym in patched_defs:
                            before_ext = _external_calls(orig_defs[sym][1], orig_defs.keys() | set(fn_names), orig_attrs, orig_info[2])
                            after_ext = _external_calls(patched_defs[sym][1], patched_defs.keys() | set(fn_names), patched_attrs, patched_info[2])
                            if (before_ext and before_ext == after_ext and not inline_context_dep
                                    and not re.search(r"\b(poison|undef|unreachable)\b", orig_defs[sym][1] + "\n" + patched_defs[sym][1])):
                                exempt_callers[sym] = callees
                    for sym, o_ghash in ost_globals.items():
                        if pst_globals.get(sym) != o_ghash:
                            unchanged_preserved = False
                            unexpected_diffs.append(f"global:{sym}")
                    for sym in pst_globals:
                        if sym not in ost_globals:
                            unchanged_preserved = False
                            unexpected_diffs.append(f"added_global:{sym}")
                else:
                    unchanged_preserved = False
                    unexpected_diffs.extend(non_target_fn_diffs.values())
                    unexpected_diffs.extend(raw_global_diffs)

        for prefix, sym in unwrapped_diffs:
            if prefix == "" and not inline_context_dep and (sym in fn_names or sym in exempt_callers):
                continue
            unchanged_preserved = False
            unexpected_diffs.append(f"unwrapped:{prefix}{sym}")

        from .build_driver import _replay_and_bind_bundle

        # Prove target entries first; only exempt external-calling callers via modular
        # congruence when every target callee they depend on has been proved equivalent.
        target_entries: list[tuple[str, str, bool]] = [(fn, f"__popt_tv_entry_{fn}", False) for fn in fn_names]
        # A separately emitted body may differ even when its inlined wrapper is identical.
        target_entries.extend((fn, fn, False) for fn in fn_names
                              if fn in orig_defs and fn in patched_defs
                              and (fn in changed_storage or _expand_attrs(orig_defs[fn][1], orig_attrs)
                                   != _expand_attrs(patched_defs[fn][1], patched_attrs)))
        proved_targets: set[str] = set()
        failed_targets: set[str] = set()
        entries: list[tuple[str, str, bool]] = list(target_entries)
        idx_entry = 0
        callers_added = False
        while True:
            if idx_entry >= len(entries):
                if callers_added:
                    break
                callers_added = True
                for sym in non_target_fn_diffs:
                    callees = exempt_callers.get(sym)
                    if callees and callees.issubset(proved_targets) and not callees.intersection(failed_targets):
                        continue
                    entries.append((sym, sym, True))
                if idx_entry >= len(entries):
                    break
            fn, entry_sym, caller = entries[idx_entry]
            idx_entry += 1
            bundle_id = f"caller-{len(results)}" if caller else fn
            if not caller and entry_sym == fn:
                bundle_id = f"body-{fn}"
            if entry_sym not in orig_defs or entry_sym not in patched_defs:
                all_ok = False
                if caller:
                    unchanged_preserved = False
                    unexpected_diffs.append(fn)
                else:
                    failed_targets.add(fn)
                results.append(
                    {
                        "fn_name": fn,
                        "ir_symbol": entry_sym,
                        "bundle_id": bundle_id,
                        "verified": False,
                        "verdict": "symbol_missing_in_ir",
                        "bundle_dir": None,
                        "bundle_manifest_sha256": None,
                    }
                )
                continue

            # Only allow identical-IR fast path when the entry body contains NO calls and NO global refs
            # (so an identical forwarding wrapper calling a modified callee or reading a changed global never bypasses proof).
            o_hash, o_body = orig_defs[entry_sym]
            p_hash, p_body = patched_defs[entry_sym]
            has_call = any(re.search(r"\b(?:call|invoke|callbr|asm)\b", body) for body in (o_body, p_body))
            # Check for any `@symbol` reference inside body lines (after the `define` header line)
            body_lines_o = "\n".join(o_body.splitlines()[1:])
            body_lines_p = "\n".join(p_body.splitlines()[1:])
            has_global_ref = ("@" in body_lines_o) or ("@" in body_lines_p)
            identical_ir = (not caller and entry_sym not in changed_storage and not has_call and not has_global_ref
                            and _expand_attrs(o_body, orig_attrs) == _expand_attrs(p_body, patched_attrs))
            if replay_dir is not None:
                kind = "identical_ir" if identical_ir else "bundle"
                ok = replay_kinds is not None and replay_kinds.get(bundle_id) == kind
                bundle = replay_dir / f"tv_bundle_{bundle_id}"
                manifest_sha = None
                if ok and not identical_ir:
                    from .llvm_manifest import snapshot_pair

                    # Bind the reported digest to the exact replay input even on cache replacement.
                    try:
                        _check_no_symlinks_in_path(bundle)
                        with tempfile.TemporaryDirectory(dir=tmp) as replay_tmp:
                            snapshot_pair(bundle, Path(replay_tmp))
                            ok = _replay_and_bind_bundle(
                                Path(replay_tmp), orig_ll, patched_ll, fp_mode, tc, width_bytes=width_bytes,
                                fn_a=entry_sym, fn_b=entry_sym, timeout=timeout,
                            )
                            if ok:
                                manifest_sha = _sha256_file(Path(replay_tmp) / "manifest.json")
                    except (OSError, ValueError):
                        ok = False
                all_ok = all_ok and ok
                if caller and not ok:
                    unchanged_preserved = False
                    unexpected_diffs.append(fn)
                elif not caller:
                    (proved_targets if ok else failed_targets).add(fn)
                results.append(dict(fn_name=fn, ir_symbol=entry_sym, bundle_id=bundle_id, verified=ok,
                                    verdict=kind if ok else "cached_tv_replay_failed",
                                    bundle_dir=None if identical_ir else str(bundle),
                                    bundle_manifest_sha256=manifest_sha))
                continue
            if identical_ir:
                proved_targets.add(fn)
                results.append(
                    {
                        "fn_name": fn,
                        "ir_symbol": entry_sym,
                        "bundle_id": bundle_id,
                        "verified": True,
                        "verdict": "Equal (identical self-contained IR)",
                        "bundle_dir": None,
                        "bundle_manifest_sha256": None,
                    }
                )
                continue

            staged = tmp / f"bundle_{bundle_id}"
            prove_cmd = [
                sys.executable,
                str(bundle_tool),
                "--root",
                str(tc.pulse_equiv_root),
                "prove-pair",
                "--a",
                str(orig_ll),
                entry_sym,
                "--b",
                str(patched_ll),
                entry_sym,
                "--bytes",
                str(width_bytes),
                "--fuel",
                str(max(256, width_bytes * 16)),
                "--footprint",
                fp_mode,
                "--emit-bundle",
                str(staged),
            ]

            p_res = _run_bounded(prove_cmd, timeout=timeout)
            p_out = (p_res.stdout + "\n" + p_res.stderr).strip()
            proved = (not p_res.timed_out) and p_res.returncode == 0 and ("verdict: Equal (checked)" in p_out)
            replayed = False
            manifest_sha = None
            pub_path: str | None = None

            if proved:
                try:
                    replayed = _replay_and_bind_bundle(
                        staged, orig_ll, patched_ll, fp_mode, tc, width_bytes=width_bytes,
                        fn_a=entry_sym, fn_b=entry_sym, timeout=timeout,
                    )
                    if replayed:
                        manifest_sha = _sha256_file(staged / "manifest.json")
                        staged_tv_bundles.append((len(results), bundle_id, staged))
                except (OSError, ValueError):
                    replayed = False

            fn_ok = proved and replayed
            if not caller:
                (proved_targets if fn_ok else failed_targets).add(fn)
            if not fn_ok:
                all_ok = False
                if caller:
                    unchanged_preserved = False
                    unexpected_diffs.append(fn)
            verdict = "Equal (checked+replayed)" if fn_ok else (
                "replay_failed" if proved else (p_out.splitlines()[-1] if p_out else f"exit={p_res.returncode}")
            )
            results.append(
                {
                    "fn_name": fn,
                    "ir_symbol": entry_sym,
                    "bundle_id": bundle_id,
                    "verified": fn_ok,
                    "verdict": verdict,
                    "bundle_dir": None,
                    "bundle_manifest_sha256": manifest_sha,
                }
            )

        inputs_ok, reason = sources_match()
        all_ok = all_ok and inputs_ok
        # Publish TV bundles ONLY when every function and unchanged-symbol check passes
        if out_dir is not None and all_ok and unchanged_preserved:
            for _, name, _ in staged_tv_bundles:
                check_destination(name)
            out_dir.mkdir(parents=True, exist_ok=True)
            for res_idx, fn, staged in staged_tv_bundles:
                published = publish_bundle_dir(staged, out_dir / f"tv_bundle_{fn}", force=force)
                results[res_idx]["bundle_dir"] = str(published)

    identical = [r["fn_name"] for r in results if r["verified"] and not r["bundle_manifest_sha256"] and not r["bundle_dir"]]
    level, verifier = "certificate_checked", "PulseEquiv F* LRAT"
    assumptions = [f"footprint_mode={fp_mode}", "exact_normalized_ir_flags"]
    if identical:
        level, verifier = "ir_identical", "LLVM IR sha256 identity"
        if len(identical) != len(results):
            level = "mixed"
            verifier += " + PulseEquiv F* LRAT"
            assumptions.append("ir_identical=" + ",".join(identical))

    artifact_sha: str | None = None
    if output_artifact is not None and output_artifact.is_file():
        artifact_sha = _sha256_file(output_artifact)

    if inputs_ok:
        inputs_ok, reason = sources_match()
    if not inputs_ok:
        all_ok = False
        unexpected_diffs.append("source_changed")
    report = {
        "schema": TV_REPORT_SCHEMA,
        "cpu": tc.cpu,
        "arch": tc.arch,
        "orig_src": str(orig_src),
        "orig_src_sha256": hashes[0],
        "patched_src": str(patched_src),
        "patched_src_sha256": hashes[1],
        "source_name": source_name, "ir_flags": ir_flags,
        "ir_flags_sha256": flags_sha,
        "footprint_mode": fp_mode,
        "width_bytes": width_bytes,
        "unchanged_symbols_preserved": unchanged_preserved,
        "unexpected_symbol_diffs": unexpected_diffs,
        "output_artifact": str(output_artifact) if output_artifact else None,
        "output_artifact_sha256": artifact_sha,
        "output_artifact_provenance": "observed_file_hash_not_rebuilt_by_tv" if artifact_sha else None,
        "verified": all_ok and unchanged_preserved,
        "assurance": (
            make_assurance(
                level,
                f"translation_unit_ir_equivalence({width_bytes}B)",
                assumptions, verifier=verifier,
            )
            if (all_ok and unchanged_preserved)
            else None
        ),
        "functions": results,
    }
    if not inputs_ok:
        report["reason"] = reason
    return report
