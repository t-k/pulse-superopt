"""Verified LLVM 22 PassPlugin manifest builder (`pulse-opt emit-llvm-manifest`).

Enforces a complete chain of evidence before emitting a manifest entry:
1. Replays the proof bundle solver-free (`pequiv-bundle.py replay-pair`) to confirm `Equal (replayed)`.
2. Re-emits LHS IR from `--source` / `--fn` (with optional user build flags) and proves
   exact canonical IR SHA-256 agreement with the bundle's `a.ll` (rejecting wrong functions or `-D` drift).
3. Captures the exact early-pipeline LHS IR SHA-256, target triple, DataLayout, and calling convention
   via the PassPlugin's dedicated `PULSE_OPT_DUMP_LHS_FILE` output (immune to `#line` stderr spoofing).
4. Binds the bundle's `b.ll` exact raw SHA-256 (`rhs_ir_sha256`) and `bundle_digest` into a
   `schema_version: 1` manifest JSON consumable by `libPulseSuperoptPass`.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from .cegis_plug import _check_no_symlinks_in_path
from .ir_pipeline import (
    canonical_metadata, unsafe_output_flag, _extract_define_symbol, _extract_non_intrinsic_call_callee,
    _strip_llvm_comment, compile_kernel, validate_c_identifier,
)
from .toolchain import Toolchain, prove_subprocess_env


_CONTEXT_INTRINSIC = re.compile(
    r'@"?llvm\.(?:vscale|objectsize|is\.constant|returnaddress|frameaddress|stacksave|stackrestore|'
    r'eh\.|addressofreturnaddress|localescape|localrecover|preserve\.|bpf\.|type\.|public\.type\.)'
)


_QUOTED = r'"(?:\\.|[^"\\])*"'
_IDENT = rf'(?:{_QUOTED}|[-\w.$]+)'
_DECLARE = re.compile(rf'declare\s+(?:{_QUOTED}|[^"@])+(@{_IDENT})\s*\(')


def _ir_definition(lines, start, *, named_type=False):
    """Collect one LLVM definition, ignoring delimiters in strings and comments."""
    parts = []
    outer = []
    stack = []
    pairs = {")": "(", "]": "[", "}": "{", ">": "<"}
    for index in range(start, len(lines)):
        line = _strip_llvm_comment(lines[index]).strip()
        if not line:
            continue
        if '"' in re.sub(_QUOTED, '', line):
            raise ValueError(f"invalid LLVM string: {line}")
        bare = re.sub(_QUOTED, '""', line)
        if index != start and re.match(r'(?:define\b|declare\b|[@%]\S+\s*=)', bare):
            break
        parts.append(line)
        # Collapse each aggregate to its delimiters to distinguish type from initializer.
        if not stack:
            outer.append(" ")
        for char in bare:
            if not stack:
                outer.append(char)
            if char in "([{<":
                stack.append(char)
            elif char in pairs:
                if not stack or stack.pop() != pairs[char]:
                    raise ValueError(f"unbalanced LLVM definition: {lines[start]}")
                if not stack:
                    outer.append(char)
        if stack or bare.endswith(","):
            continue
        body = "".join(outer).partition("=")[2].strip()
        if named_type:
            body = re.sub(r"^type\b", "", body).strip()
            if body in ("{}", "[]", "<>") or re.fullmatch(
                    r"opaque|i\d+|half|bfloat|float|double|fp128|x86_fp80|ppc_fp128|ptr(?: addrspace\(\))?", body):
                return parts
            if body:
                break
        else:
            kind = re.search(r"\b(global|constant|alias|ifunc)\b\s+(.+)", body)
            if kind:
                value = kind[2].replace("ptr addrspace()", "ptr")
                if (re.search(r"\b(?:external|extern_weak)\b", body[:kind.start()])
                        or re.match(r"\S+\s+\S", value)):
                    return parts
    raise ValueError(f"incomplete LLVM definition: {lines[start]}")


def _check_single_record(tail):
    bare = re.sub(_QUOTED, '""', tail)
    if re.search(r'(?:^|\s)(?:define\s|declare\s|attributes\s*#|target\s|[@%](?:""|[-\w.$]+)\s*=)|=\s*type\b', bare):
        raise ValueError("multiple LLVM records on one line")


def _module_records(lines, *, tv=False):
    """Yield complete module records, skipping function bodies and quoted delimiters."""
    i = 0
    while i < len(lines):
        start = i
        line = _strip_llvm_comment(lines[i]).strip()
        i += 1
        if not line:
            continue
        if line.startswith(("@", "%")):
            named = line.startswith("%")
            pattern = rf'%{_IDENT}\s*=\s*type\b' if named else rf'@{_IDENT}\s*='
            if not re.match(pattern, line) and not (named and not tv and re.fullmatch(rf'%{_IDENT}\s*=', line)):
                raise ValueError(f"invalid module definition: {line}")
            parts = _ir_definition(lines, start, named_type=named)
            for _ in parts[1:]:
                while not _strip_llvm_comment(lines[i]).strip():
                    i += 1
                i += 1
            line = " ".join(parts)
            match = re.match(pattern, line)
            if named and not match:
                raise ValueError(f"invalid type: {line}")
            if re.search(r'\bgetelementptr(?:\s+inbounds)?$', line):
                raise ValueError(f"incomplete initializer: {line}")
            if match is None:
                raise ValueError(f"invalid record: {line}")
            _check_single_record(line[match.end():])
            yield line
            continue
        define = bool(re.match(r'define\s', line))
        declare = bool(re.match(r'declare\b', line))
        stack = []
        pairs = {')': '(', ']': '[', '}': '{', '>': '<'}
        part = line
        while True:
            bare = re.sub(_QUOTED, '', part)
            if '"' in bare:
                raise ValueError(f"invalid LLVM string: {part}")
            for char in bare:
                if char in '([{<':
                    stack.append(char)
                elif char in pairs and (not stack or stack.pop() != pairs[char]):
                    raise ValueError(f"unbalanced LLVM record: {part}")
            if not stack:
                if re.match(r"module\s+asm\b", line) and i < len(lines):
                    nxt = _strip_llvm_comment(lines[i]).strip()
                    if re.fullmatch(_QUOTED, nxt):
                        part = nxt
                        i += 1
                        line += " " + part
                        continue
                if not (declare and tv and i < len(lines)):
                    break
                nxt = _strip_llvm_comment(lines[i]).strip()
                if not nxt or re.match(r'(?:define|declare|attributes|target|module|source_filename)\b|[@%!$]', nxt):
                    break
            elif not (define or (tv and (declare or line.startswith("attributes ")))):
                raise ValueError(f"incomplete LLVM record: {line}")
            if i >= len(lines):
                raise ValueError(f"incomplete LLVM record: {line}")
            part = _strip_llvm_comment(lines[i]).strip()
            i += 1
            if not define:
                line += " " + part
        if define:
            if not re.search(rf'@{_IDENT}\s*\(', line) or not bare.rstrip().endswith("}"):
                raise ValueError(f"invalid function definition: {line}")
            continue
        if declare:
            _check_single_record(line[len("declare"):])
            if (not _DECLARE.match(line) or line.endswith((",", "="))
                    or re.search(r'#(?!\d+\b)', re.sub(_QUOTED, '', line))):
                raise ValueError(f"invalid declaration: {line}")
        elif not re.fullmatch(
                rf'(?:source_filename|target\s+(?:triple|datalayout))\s*=\s*{_QUOTED}'
                rf'|attributes\s+#\d+\s*=\s*\{{.*\}}|![\w.$-]+\s*=\s*.+'
                rf'|module\s+asm(?:\s+{_QUOTED}|\((?:[^"()]+|{_QUOTED})+\)(?:\s+{_QUOTED})*)|\${_IDENT}\s*=\s*comdat(?:\s+\w+)?', line):
            raise ValueError(f"unknown LLVM record: {line}")
        yield line


def _extract_fn_ir_sha256(ll_path: Path, fn_sym: str) -> str:
    """Bind the normalized definition to its identified types and target layout."""
    lines = ll_path.read_text(encoding="utf-8").split("\n")
    matches = [
        i for i, line in enumerate(lines)
        if _extract_define_symbol(_strip_llvm_comment(line).lstrip()) == fn_sym
    ]
    if not matches:
        raise ValueError(f"function @{fn_sym} definition not found in {ll_path}")
    if len(matches) != 1:
        raise ValueError(f"duplicate definition of @{fn_sym} in {ll_path}")
    start = matches[0]
    header = lines[start].strip()
    if re.match(r"define\s+(?:internal|private)\b", header):
        raise ValueError(f"local linkage is unsupported for @{fn_sym}")
    # Skip quoted strings and normalize only the defined function symbol.
    name = re.escape(fn_sym)
    symbol = re.match(rf'^(?:[^"@]|"(?:\\.|[^"\\])*")*(@(?:{name}|"{name}"))\s*\(', header)
    if not symbol:
        raise ValueError(f"cannot normalize definition of @{fn_sym}")
    header = header[:symbol.start(1)] + "@target(" + header[symbol.end():]

    def strip_annotations(line):
        return re.sub(r'"(?:\\.|[^"\\])*"|,?\s*!(?:dbg|srcloc|prof)\s+!\d+',
                      lambda match: match[0] if match[0].startswith('"') else "", _strip_llvm_comment(line)).rstrip()

    quoted = _QUOTED
    groups = {}
    globals_by_name = {}
    global_name = rf'@(?:{quoted}|[-a-zA-Z$._0-9]+)'
    global_token = re.compile(rf'{quoted}|({global_name})')
    def global_key(token):
        if token.startswith('@"'):
            raw = re.sub(rb'\\([0-9a-fA-F]{2}|\\)',
                         lambda m: b"\\" if m[1] == b"\\" else bytes([int(m[1], 16)]),
                         token[2:-1].encode("utf-8"))
            # Surrogate escapes keep arbitrary bytes distinct in string keys.
            return "@" + raw.decode("utf-8", "surrogateescape")
        return token[1:] if token[1:].isdigit() else token

    records = list(_module_records(lines))
    declarations = {}
    for line in records:
        decl = _DECLARE.match(line)
        if decl:
            key = global_key(decl[1])
            if key in declarations:
                raise ValueError(f"duplicate declaration: {key}")
            declarations[key] = line
        group = re.fullmatch(r"attributes\s+(#\d+)\s*=\s*\{(.*)\}", line)
        if group:
            if group[1] in groups:
                raise ValueError("duplicate attribute group")
            # Preserve spaces in string attributes and ignore only the width hint.
            tokens = re.findall(rf'(?:{quoted}|[^"\s])+', group[2])
            groups[group[1]] = " ".join(t for t in tokens if not re.fullmatch(
                r'"min-legal-vector-width"="\d+"', t))
        definition = re.match(rf'({global_name})\s*=', line)
        if definition:
            key = global_key(definition[1])
            if key in globals_by_name:
                raise ValueError(f"duplicate global definition: {definition[1]}")
            globals_by_name[key] = line

    def expand(match):
        ref = match[1]
        if not ref:
            return match[0]
        if ref not in groups:
            raise ValueError(f"unresolved LLVM attribute group: {ref}")
        return " { " + groups[ref] + " }" if groups[ref] else ""

    def normalize(line):
        return re.sub(rf'{quoted}|\s*(#\d+)\b', expand, strip_annotations(line))

    fn_lines = []
    depth = 0
    for index in range(start, len(lines)):
        stripped = header if index == start else lines[index].strip()
        code = _strip_llvm_comment(stripped)
        if _extract_non_intrinsic_call_callee(code) is not None:
            raise ValueError(f"non-intrinsic call in @{fn_sym} in {ll_path}")
        if _CONTEXT_INTRINSIC.search(code):
            raise ValueError(f"context-sensitive intrinsic in @{fn_sym} in {ll_path}")
        bare = re.sub(quoted, "", code)
        if (index == start and "{" not in bare) or (index > start and re.match(r"define\b", bare)):
            raise ValueError(f"missing or incomplete body of @{fn_sym}")
        fn_lines.append(normalize(stripped))
        for char in bare:
            depth += (char == "{") - (char == "}")
            if depth < 0:
                raise ValueError(f"unbalanced definition of @{fn_sym}")
        if not depth:
            if not bare.rstrip().endswith("}"):
                raise ValueError(f"invalid definition of @{fn_sym}")
            break
    else:
        raise ValueError(f"unterminated definition of @{fn_sym}")

    def references(text):
        names = (global_key(m[1]) for m in global_token.finditer(text) if m[1])
        result = set()
        for name in names:
            if _CONTEXT_INTRINSIC.search(name):
                raise ValueError(f"context-sensitive intrinsic {name}")
            result.add(name)
        return result

    pending = references("\n".join(fn_lines).replace("@target(", "(", 1))
    reachable = {}
    while pending:
        symbol = pending.pop()
        if symbol in reachable:
            continue
        if symbol in declarations and symbol in globals_by_name:
            raise ValueError(f"ambiguous LLVM reference: {symbol}")
        if symbol.startswith("@llvm.") and symbol in declarations:
            reachable[symbol] = normalize(declarations[symbol])
            continue
        if symbol not in globals_by_name:
            raise ValueError(f"unresolved or non-intrinsic reference {symbol} in @{fn_sym}")
        reachable[symbol] = normalize(globals_by_name[symbol])
        pending.update(references(reachable[symbol]))
    fn_lines.extend(sorted(reachable.values()))
    fn_lines = canonical_metadata(fn_lines, lines)
    type_ref = re.compile(rf'%(?:{quoted}|[-a-zA-Z$._0-9]+)')

    def type_key(token):
        # Reuse the global identifier decoder, preserving unnamed numeric slots.
        return global_key("@" + token[1:])

    definitions = {}
    for line in records:
        match = type_ref.match(line)
        if match and re.match(r"\s*=\s*(?:type\b|$)", line[match.end():]):
            key = type_key(match[0])
            if key in definitions:
                raise ValueError(f"duplicate type definition: {match[0]}")
            definitions[key] = line
        elif re.match(r"target\s+(?:datalayout|triple)\s*=", line):
            fn_lines.append(line)
    # SSA values and block labels share the percent prefix with identified types.
    token = re.compile(rf'{quoted}|({type_ref.pattern})')

    def percent_names(text):
        return {type_key(m[1]) for m in token.finditer(text) if m[1]}

    params = fn_lines[0].split("@target(", 1)[1]
    locals_ = {type_key(m[1]) for m in re.finditer(
        rf'(?<=[^,( ])\s+({type_ref.pattern})(?=\s*[,)])', params)}
    locals_.update(type_key(m[1]) for m in re.finditer(
        rf'{quoted}|\{{\s*({type_ref.pattern})\s*=', params) if m[1])
    # The unnamed entry block has no label definition in printed IR.
    entry = str(sum(name.isdigit() for name in locals_))
    if any(re.search(rf"\bphi\b.*[,]\s*%{entry}\s*\]", line) for line in fn_lines):
        locals_.add(entry)
    for line in fn_lines[1:]:
        local = re.match(rf'({type_ref.pattern})\s*=', line)
        label = re.match(rf'({quoted}|[-a-zA-Z$._0-9]+):', line)
        if local:
            locals_.add(type_key(local[1]))
        if label:
            locals_.add(type_key("%" + label[1]))
    pending = percent_names("\n".join(fn_lines))
    # An SSA argument cannot satisfy a type operand of the same spelling.
    array_element = r'[\[<]\s*(?:vscale\s+x\s+)?\d+\s+x\s+'
    struct_field = rf'(?:\{{|,)\s*(?={type_ref.pattern}\s*(?:\}}|,[^=!]*\}}))'
    operand = (r'\b(?:define|declare|alloca|load|store|phi|ret|getelementptr|byval|sret|byref|elementtype|extractvalue|insertvalue|call|to)\b'
               r'(?:\s+(?:inbounds|nuw|nusw|atomic|volatile))*[\s(]+')
    type_position = re.compile(rf'{quoted}|(?:{array_element}|{struct_field}|{operand})({type_ref.pattern})')
    for m in type_position.finditer("\n".join(fn_lines)):
        if m[1] and type_key(m[1]) not in definitions:
            raise ValueError(f"unresolved LLVM type: {m[1]}")
    selected = {}
    while pending:
        name = pending.pop()
        if name not in definitions:
            if name not in locals_:
                raise ValueError(f"unresolved LLVM type or value: {name}")
        elif name not in selected:
            selected[name] = definitions[name]
            refs = percent_names(selected[name])
            if refs - definitions.keys():
                raise ValueError(f"unresolved LLVM type in {name}")
            pending.update(refs)

    def normalize_type(match):
        if not match[1]:
            return match[0]
        key = type_key(match[1])
        if key in selected and re.fullmatch(r"@[-a-zA-Z$._][-a-zA-Z$._0-9]*", key):
            return "%" + key[1:]
        return match[0]

    def canonical_types(line):
        return re.sub(rf'{quoted}|(%{quoted})', normalize_type, line)

    fn_lines = [canonical_types(line) for line in fn_lines]
    fn_lines.extend(sorted(canonical_types(line) for line in selected.values()))
    return hashlib.sha256("\n".join(fn_lines).encode("utf-8")).hexdigest()


class DirectLHSUnproved(ValueError):
    """Direct compilation succeeded but the additional equality proof did not."""


def snapshot_pair(source: Path, dest: Path) -> None:
    """Reject concurrent replacement or in-place changes while copying a pair."""
    names = ("manifest.json", "a.ll", "b.ll", "proof.lrat", "lhs_ir_mode.json")

    def version(st: os.stat_result):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    directory = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        def versions():
            result = {}
            for name in names:
                try:
                    result[name] = version(os.stat(name, dir_fd=directory, follow_symlinks=False))
                except FileNotFoundError:
                    if name not in ("proof.lrat", "lhs_ir_mode.json"):
                        raise
            return result

        start = version(os.fstat(directory))
        before = versions()
        for name, expected in before.items():
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as reader:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or version(st) != expected:
                    raise ValueError(f"changed or irregular bundle file: {name}")
                copy = dest / name
                with copy.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
                copy.chmod(0o400)
        if before != versions() or version(os.fstat(directory)) != start:
            raise ValueError("bundle changed during snapshot")
    finally:
        os.close(directory)


def _check_dependencies(cmd: list[str], output: Path) -> None:
    deps = subprocess.run([*cmd, "-M", "-MT", "inputs", "-MF", "-"],
                          capture_output=True, text=True, check=True).stdout
    if not deps.startswith("inputs:"):
        raise ValueError("cannot identify out_manifest dependencies")
    paths = deps[7:].replace("\\\n", " ")
    for token in re.findall(r"(?:\\.|[^\s\\])+", paths):
        path = Path(re.sub(r"\\([ #\t])", r"\1", token).replace("$$", "$"))
        if not path.is_file() or path.resolve() == output or (output.exists() and output.samefile(path)):
            raise ValueError(f"out_manifest overlaps or cannot resolve dependency: {path}")


@contextmanager
def _manifest_parent(output: Path):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(output.anchor, flags)
    try:
        for part in output.parent.parts[1:]:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                os.mkdir(part, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _publish_manifest(output: Path, doc: dict, fd: int | None = None) -> None:
    if fd is None:
        with _manifest_parent(output) as parent:
            return _publish_manifest(output, doc, parent)
    if not os.path.samestat(os.fstat(fd), output.parent.lstat()):
        raise ValueError("out_manifest parent changed")
    tmp = ".manifest-" + secrets.token_hex(16)
    raw = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
    try:
        with os.fdopen(raw, "w", encoding="utf-8") as writer:
            writer.write(json.dumps(doc, indent=2) + "\n")
        os.replace(tmp, output.name, src_dir_fd=fd, dst_dir_fd=fd)
    except BaseException:
        os.unlink(tmp, dir_fd=fd)
        raise


_CALL_SITES = {"ne_zero": "ne0", "eq_zero": "eq0", "lt_16": "lt16", "ne_16": "ne16"}


def emit_llvm_manifest(
    *,
    bundle_dir: Path,
    source_path: Path,
    fn_name: str,
    plugin_path: Path,
    out_manifest: Path,
    tc: Toolchain,
    include_dirs: list[Path] | None = None,
    extra_cflags: list[str] | None = None,
    use_site: str = "none",
    replace_mode: str = "body",
    allow_window: bool = False,
) -> dict:
    """Verify bundle + LHS binding, capture early-pipeline metadata, and write PassPlugin manifest."""
    try:
        _check_no_symlinks_in_path(out_manifest)
    except ValueError as exc:
        raise ValueError("out_manifest must not traverse symlinks") from exc
    # Keep the lexical components for O_NOFOLLOW even if a parent is swapped.
    output = Path(os.path.abspath(out_manifest))
    if sys.platform == "darwin" and output.parts[1:2] in (("tmp",), ("var",), ("etc",)):
        output = Path("/private", *output.parts[1:])
    for flag in extra_cflags or []:
        if unsafe_output_flag(flag) or flag.startswith(("-o", "--output", "-Xclang", "-Xpreprocessor", "-Wp,",
                                                        "-mllvm", "-ivfsoverlay", "--config", "-fplugin", "-fpass-plugin")):
            raise ValueError(f"unsupported output flag: {flag}")
    tools = [tc.clang, tc.objdump, tc.pulse_equiv_root / "tools/pequiv-bundle.py"]
    tools.extend(tc.pulse_equiv_root / folder / name for folder in ("bin", "build")
                 for name in ("pequiv", "pair-checker", "span-checker"))
    protected = (source_path.resolve(), plugin_path.resolve(), bundle_dir.resolve(),
                 *(Path(tool).resolve() for tool in tools))
    if any(output == path or path in output.parents or output in path.parents for path in protected):
        raise ValueError("out_manifest overlaps a protected input")
    with _manifest_parent(output) as parent_fd:
        # Case-insensitive filesystems can give the same bundle directory multiple spellings.
        if bundle_dir.is_dir() and any(parent.exists() and parent.samefile(bundle_dir) for parent in output.parents):
            raise ValueError("out_manifest is inside the bundle")
        if output.exists():
            if not output.is_file() or any(output.samefile(path) for path in protected if path.exists()):
                raise ValueError("invalid or aliased out_manifest")
            if output.stat().st_nlink > 1 and any(
                output.samefile(path) for path in bundle_dir.rglob("*") if path.is_file()
            ):
                raise ValueError("out_manifest aliases a bundle file")
        validate_c_identifier(fn_name, "fn_name")
        if replace_mode not in ("body", "callsite"):
            raise ValueError("invalid replace_mode")
        if replace_mode == "callsite" and use_site not in _CALL_SITES:
            raise ValueError("invalid callsite use_site")
        if replace_mode == "body" and use_site != "none":
            raise ValueError(
                f"emit-llvm-manifest refuses use_site={use_site!r}: replacing the function body with a "
                f"use-site-fused proof would change the return semantics of {fn_name!r}; only use_site='none' is allowed"
            )
        bdir = bundle_dir.resolve()
        src_p = source_path.resolve()
        plug_p = plugin_path.resolve()
        if not bdir.is_dir():
            raise FileNotFoundError(f"bundle directory not found: {bdir}")
        if not plug_p.is_file():
            raise FileNotFoundError(f"LLVM PassPlugin not found: {plug_p}")

        flags = [f"-I{src_p.parent}", *(f"-I{d.resolve()}" for d in include_dirs or []), *(extra_cflags or [])]
        _check_dependencies([*tc.clang_host_flags(), "-O3", *flags, str(src_p)], output)
        with tempfile.TemporaryDirectory(prefix="popt-manifest-pair-") as directory:
            snap = Path(directory)
            snapshot_pair(bdir, snap)
            return _emit_snapshot(snap, bdir, src_p, fn_name, plug_p, output, tc,
                                  include_dirs, extra_cflags, allow_window, parent_fd, replace_mode, use_site)


def _emit_snapshot(snap: Path, bdir: Path, src_p: Path, fn_name: str, plug_p: Path,
                   out_manifest: Path, tc: Toolchain, include_dirs: list[Path] | None,
                   extra_cflags: list[str] | None, allow_window: bool, parent_fd: int,
                   replace_mode: str, use_site: str) -> dict:
    manifest_p = snap / "manifest.json"
    a_ll = snap / "a.ll"
    b_ll = snap / "b.ll"

    # 1. Solver-free F* LRAT replay of the bundle
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    rep = subprocess.run(
        [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(snap)],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        check=False,
    )
    if rep.returncode != 0 or "verdict: Equal (replayed)" not in rep.stdout:
        raise RuntimeError(f"bundle failed solver-free F* LRAT replay: {(rep.stderr or rep.stdout).strip()[:240]}")

    bnd_meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    if bnd_meta.get("schema") != "pequiv-bundle-v1":
        raise ValueError(f"unsupported proof bundle schema: {bnd_meta.get('schema')!r}")
    if bnd_meta.get("out_param") is not None:
        raise ValueError("emit-llvm-manifest does not support output-buffer transform bundles (out_param != null)")
    footprint = str(bnd_meta.get("footprint") or "")
    if footprint not in ("lhs-implied", "window"):
        raise ValueError(
            f"emit-llvm-manifest requires bundle footprint 'lhs-implied' or 'window' "
            f"(refusing unverified footprint={footprint!r}; pulse-equiv 'none' skips footprint checks)"
        )
    window_bytes = bnd_meta.get("bytes")
    if type(window_bytes) is not int or not 0 <= window_bytes < 2**63:
        raise ValueError("missing or invalid bundle bytes")
    if bnd_meta.get("use_site", "none") != "none":
        raise ValueError("unsupported bundle use_site")
    if footprint == "window":
        if not allow_window:
            raise ValueError(
                f"bundle assumes a caller-guaranteed {window_bytes}B read window (footprint='window'); "
                "pass allow_window=True / --allow-window to explicitly opt in"
            )
        if window_bytes <= 0:
            raise ValueError(f"bundle with footprint='window' must specify positive bytes, got {window_bytes}")

    fn_a = str(bnd_meta.get("fn_a") or "pulse_opt_target")
    fn_b = bnd_meta.get("fn_b")
    if not isinstance(fn_b, str) or not fn_b:
        raise ValueError("missing or invalid bundle fn_b")
    expected_a_sha = _extract_fn_ir_sha256(a_ll, fn_a)
    _extract_fn_ir_sha256(b_ll, fn_b)

    # 2. Prove `--source` / `--fn` matches the bundle's `a.ll` (prevents binding wrong fn or -D drift)
    with tempfile.TemporaryDirectory(prefix="popt-llvmm-") as tmp_str:
        tmp = Path(tmp_str)
        lhs_art = compile_kernel(
            source_path=src_p,
            fn_name=fn_name,
            use_site="none",
            out_dir=tmp / "lhs",
            toolchain=tc,
            include_dirs=include_dirs or [],
            wrapper_sym=fn_a,
            require_direct_target=True,
            extra_flags=list(extra_cflags or []),
        )
        assert lhs_art.ll_path is not None
        wrapper = Path(lhs_art.ll_path).with_suffix(".c")
        _check_dependencies([*tc.clang_base_flags(), f"-I{src_p.parent}",
                             *(f"-I{d.resolve()}" for d in include_dirs or []), *(extra_cflags or []),
                             "-include", str(src_p), str(wrapper)], out_manifest)
        actual_a_sha = _extract_fn_ir_sha256(Path(lhs_art.ll_path), fn_a)
        # Bind the direct function to the raw wrapper even when the bundle
        # proves the Boolean wrapper. Raw proofs retain the original comparison.
        raw_ll = Path(lhs_art.ll_path)
        raw_sha = actual_a_sha
        fused = replace_mode == "callsite" and raw_sha != expected_a_sha
        if fused:
            observed = compile_kernel(
                source_path=src_p, fn_name=fn_name, use_site=_CALL_SITES[use_site],
                out_dir=tmp / "observed", toolchain=tc, include_dirs=include_dirs or [],
                wrapper_sym=fn_a, require_direct_target=True, extra_flags=list(extra_cflags or []),
            )
            assert observed.ll_path is not None
            actual_a_sha = _extract_fn_ir_sha256(Path(observed.ll_path), fn_a)
        if actual_a_sha != expected_a_sha:
            raise ValueError(
                f"LHS source drift: {src_p.name}:{fn_name} canonical IR ({actual_a_sha[:12]}) "
                f"does not match bundle a.ll ({expected_a_sha[:12]}); refusing to emit unproved manifest"
            )

        # 2b. Ensure preprocessing context of `src_p` agrees between proof context (`clang_base_flags`
        #     with `-include`, matching `compile_kernel`) and PassPlugin direct compilation
        #     (`clang_host_flags`), catching CPU-macro (`#ifdef __AVX512F__`) and `__INCLUDE_LEVEL__`
        #     drift in both the source file and any transitively included headers.
        inc_flags = [f"-I{src_p.parent}"] + [f"-I{d}" for d in (include_dirs or [])]
        empty_c = tmp / "pp_probe.c"
        empty_c.write_text("\n", encoding="utf-8")
        pp_base_cmd = (
            tc.clang_base_flags() + [*inc_flags, *(extra_cflags or []), "-include", str(src_p), "-E", "-P", str(empty_c)]
        )
        pp_host_cmd = (
            tc.clang_host_flags() + [*inc_flags, *(extra_cflags or []), "-E", "-P", str(src_p)]
        )
        r_ppb = subprocess.run(pp_base_cmd, capture_output=True, text=True, check=False)
        r_pph = subprocess.run(pp_host_cmd, capture_output=True, text=True, check=False)
        if r_ppb.returncode != 0 or r_pph.returncode != 0:
            raise RuntimeError("failed to preprocess LHS source for context consistency check")
        if r_ppb.stdout.strip() != r_pph.stdout.strip():
            raise ValueError(
                f"LHS preprocessing drift between proof context ({tc.cpu}) and target build flags for {src_p.name}; "
                "pass matching -march/-mcpu via --flag and avoid __INCLUDE_LEVEL__-dependent code"
            )

        # Preprocessed tokens omit presumed locations used by __builtin_LINE().
        direct = tmp / "direct.ll"
        host = tc.clang_host_flags() + ["-O3", *inc_flags, *(extra_cflags or [])]
        dump_json = tmp / "lhs_meta.json"
        dump_env = dict(os.environ)
        dump_env.pop("PULSE_OPT_MANIFEST", None)
        dump_env.update(PULSE_OPT_DUMP_LHS_FILE=str(dump_json), PULSE_OPT_DUMP_LHS_HASH=fn_name)
        compiled = subprocess.run(
            host + [f"-fpass-plugin={plug_p}", "-S", "-emit-llvm", str(src_p), "-o", str(direct)],
            env=dump_env,
            capture_output=True, text=True,
        )
        if compiled.returncode:
            raise ValueError(f"direct LHS compilation failed: {compiled.stderr.strip()[:240]}")
        if _extract_fn_ir_sha256(direct, fn_name) != raw_sha:
            bridge = tmp / "direct-proof"
            tool = [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root)]
            proof = subprocess.run(
                tool + ["prove-pair", "--a", str(direct), fn_name, "--b", str(raw_ll), fn_a,
                        "--bytes", str(window_bytes), "--fuel", str(max(256, window_bytes * 8)),
                        "--footprint", footprint, "--emit-bundle", str(bridge)],
                capture_output=True, text=True, env=prove_subprocess_env(),
            )
            if proof.returncode or "verdict: Equal (checked)" not in proof.stdout:
                raise DirectLHSUnproved(f"direct LHS equivalence unproved: {(proof.stderr or proof.stdout).strip()[:240]}")
            replay = subprocess.run(
                tool + ["replay-pair", "--bundle", str(bridge)],
                capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"},
            )
            if replay.returncode or "verdict: Equal (replayed)" not in replay.stdout:
                raise DirectLHSUnproved(f"direct LHS replay failed: {(replay.stderr or replay.stdout).strip()[:240]}")

        dumped = json.loads(dump_json.read_text(encoding="utf-8"))
        matched = [m for m in dumped if m.get("fn_name") == fn_name]
        if not matched:
            raise ValueError(f"function {fn_name!r} not found in compiled module {src_p}")
        lhs_meta = matched[0]
        if lhs_meta.get("context_intrinsic") is not False:
            raise ValueError("pre-optimization context-sensitive intrinsic check failed or missing")

    rhs_bytes = b_ll.read_bytes()
    rhs_sha = hashlib.sha256(rhs_bytes).hexdigest()
    binding = f"|callsite={use_site}|fused={int(fused)}" if replace_mode == "callsite" else ""
    bundle_digest = hashlib.sha256(
        (f'm={hashlib.sha256(manifest_p.read_bytes()).hexdigest()}|a={hashlib.sha256(a_ll.read_bytes()).hexdigest()}'
         f'|b={hashlib.sha256(rhs_bytes).hexdigest()}|lhs={lhs_meta["lhs_ir_sha256"]}'
         f'|fn={fn_name}{binding}').encode("utf-8")
    ).hexdigest()

    entry = {
        "fn_name": fn_name,
        "lhs_ir_sha256": lhs_meta["lhs_ir_sha256"],
        "rhs_ll_path": str(bdir / "b.ll"),
        "rhs_fn_name": fn_b,
        "rhs_ir_sha256": rhs_sha,
        "target_triple": lhs_meta["target_triple"],
        "data_layout": lhs_meta["data_layout"],
        "calling_conv": lhs_meta["calling_conv"],
        "footprint": footprint,
        "window_bytes": window_bytes,
        "use_site": use_site,
        "replace_mode": replace_mode,
        "fused": fused,
        "bundle_dir": str(bdir),
        "bundle_digest": bundle_digest,
    }
    doc = {"schema_version": 1, "entries": [entry]}
    _publish_manifest(out_manifest, doc, parent_fd)
    return doc
