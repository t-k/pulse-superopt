"""Kernel IR compilation, use-site wrapper generation, asm feature extraction, and Backend-Undo detection."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from .toolchain import Toolchain

USE_SITE_EXPRESSIONS: dict[str, str] = {
    "none": "{fn}(p)",
    "ne16": "({fn}(p) != 16U ? 1U : 0U)",
    "lt16": "({fn}(p) < 16U ? 1U : 0U)",
    "eq16": "({fn}(p) == 16U ? 1U : 0U)",
    "ne0": "({fn}(p) != 0U ? 1U : 0U)",
    "eq0": "({fn}(p) == 0U ? 1U : 0U)",
}

C_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
GPR_REG_RE = re.compile(r"\b(?:[wx](?:[0-9]|[12][0-9]|30|zr)|sp)\b", re.IGNORECASE)
VEC_REG_RE = re.compile(r"\b(?:[bhsdqv](?:[0-9]|[12][0-9]|3[01]))\b", re.IGNORECASE)
X86_GPR_RE = re.compile(
    r"%?(?:r(?:ax|bx|cx|dx|si|di|bp|sp|(?:[89]|1[0-5])[dwb]?)|e(?:ax|bx|cx|dx|si|di|bp|sp))\b",
    re.IGNORECASE,
)
X86_VEC_RE = re.compile(r"%?(?:xmm|ymm|zmm)(?:[0-9]|[12][0-9]|3[01])\b", re.IGNORECASE)
X86_KMASK_RE = re.compile(r"%k[0-7]\b", re.IGNORECASE)
X86_ZMM_RE = re.compile(r"%zmm(?:[0-9]|[12][0-9]|3[01])\b", re.IGNORECASE)
BRANCH_OPS = {"b", "bl", "br", "blr", "cbz", "cbnz", "tbz", "tbnz", "jmp", "jmpq", "call", "callq"}

_WRAPPER_INLINE_PROLOGUE = (
    "#if defined(__clang__) && defined(__has_c_attribute)\n"
    "#if __has_c_attribute(clang::always_inline)\n"
    "#define _POPT_ALWAYS_INLINE_STMT [[clang::always_inline]]\n"
    "#endif\n"
    "#endif\n"
    "#ifndef _POPT_ALWAYS_INLINE_STMT\n"
    "#define _POPT_ALWAYS_INLINE_STMT\n"
    "#endif\n"
)


class WrapperInlineError(RuntimeError):
    """Raised when the generated wrapper fails to inline the target kernel function."""


@dataclass(frozen=True)
class AsmFeatures:
    insn_count: int
    vec_gpr_xfers: int
    branch_count: int
    code_bytes: int
    avx512_insns: int = 0


@dataclass(frozen=True)
class KernelArtifact:
    source: str
    fn_name: str
    use_site: str
    wrapper_symbol: str
    ir_sha256: str
    machine_code_sha256: str
    features: AsmFeatures
    normalized_disasm: list[str]
    ll_path: str | None = None
    asm_path: str | None = None
    obj_path: str | None = None

    def to_dict(self, include_paths: bool = False) -> dict:
        d = asdict(self)
        if not include_paths:
            d.pop("ll_path", None)
            d.pop("asm_path", None)
            d.pop("obj_path", None)
        return d


def validate_c_identifier(name: str, label: str) -> str:
    if not C_IDENT_RE.fullmatch(name):
        raise ValueError(f"invalid C identifier for {label}: {name!r}")
    return name


def wrapper_macro_guard(*extra: str) -> str:
    tokens = (
        "_POPT_ALWAYS_INLINE_STMT _POPT_ALWAYS_INLINE restrict "
        "return void uint32_t uint64_t uint8_t size_t const static inline if for sizeof "
        "int unsigned signed char short long float double _Bool _Static_assert __typeof__ "
        "__attribute__ noinline used __builtin_classify_type __builtin_types_compatible_p"
    ).split()
    return "".join(
        f'#ifdef {token}\n#error "pulse-opt: keyword/type macro interferes with wrapper"\n#endif\n'
        for token in dict.fromkeys([*tokens, *extra])
    )


def target_call_guard(fn_name: str, *, check_return: bool) -> str:
    guard = wrapper_macro_guard() + (
        f"#ifdef {fn_name}\n"
        '#error "pulse-opt: target function name is defined as a macro"\n'
        "#endif\n"
    )
    if check_return:
        call = f"{fn_name}((const uint8_t *)0)"
        # Unary plus promotes small integers (including bool) without narrowing wide types.
        guard += (
            f"_Static_assert(sizeof({call}) <= sizeof(uint32_t) && "
            f"__builtin_classify_type(+{call}) == __builtin_classify_type(0), "
            '"pulse-opt: expected a 32-bit or narrower integer or bool return type");\n'
        )
    return guard


def outbuf_call_guard(fn_name: str) -> str:
    call = f"{fn_name}((const uint8_t *)0, (uint8_t *)0)"
    return target_call_guard(fn_name, check_return=False) + (
        f"_Static_assert(__builtin_types_compatible_p(__typeof__({call}), void), "
        '"pulse-opt: expected void return type");\n'
    )


def _generate_wrapper_c(fn_name: str, use_site: str, wrapper_sym: str, sig: str) -> str:
    validate_c_identifier(fn_name, "fn_name")
    validate_c_identifier(wrapper_sym, "wrapper_sym")
    if use_site not in USE_SITE_EXPRESSIONS:
        raise ValueError(f"unsupported use_site: {use_site!r} (expected one of {sorted(USE_SITE_EXPRESSIONS)})")
    if sig == "u32_u32":
        if use_site != "none":
            raise ValueError("use_site wrappers other than 'none' are only supported for ptr16 kernels")
        body = f"uint32_t {wrapper_sym}(uint32_t x) {{ _POPT_ALWAYS_INLINE_STMT return {fn_name}(x); }}\n"
    elif sig == "outbuf":
        if use_site != "none":
            raise ValueError("use_site wrappers other than 'none' are not supported for outbuf kernels")
        body = f"void {wrapper_sym}(const uint8_t *restrict in, uint8_t *restrict out) {{ _POPT_ALWAYS_INLINE_STMT {fn_name}(in, out); }}\n"
    elif sig == "ptr_size":
        if use_site != "none":
            raise ValueError("use_site wrappers other than 'none' are not supported for ptr_size kernels")
        body = f"size_t {wrapper_sym}(const uint8_t *p) {{ _POPT_ALWAYS_INLINE_STMT return {fn_name}(p); }}\n"
    else:
        expr = USE_SITE_EXPRESSIONS[use_site].format(fn=fn_name)
        body = f"uint32_t {wrapper_sym}(const uint8_t *p) {{ _POPT_ALWAYS_INLINE_STMT return {expr}; }}\n"
    return (
        "#include <stddef.h>\n#include <stdint.h>\n"
        + "#if defined(__clang__)\n"
        + "#pragma clang diagnostic push\n"
        + '#pragma clang diagnostic ignored "-Wignored-attributes"\n'
        + "#if defined(__has_warning)\n"
        + '#if __has_warning("-Wc23-extensions")\n'
        + '#pragma clang diagnostic ignored "-Wc23-extensions"\n'
        + "#endif\n"
        + "#endif\n"
        + "#endif\n"
        + f'#ifdef {wrapper_sym}\n#error "pulse-opt: wrapper symbol is defined as a macro"\n#endif\n'
        + (outbuf_call_guard(fn_name) if sig == "outbuf" else target_call_guard(fn_name, check_return=sig == "ptr16" and use_site == "none"))
        + _WRAPPER_INLINE_PROLOGUE
        + body
        + "#if defined(__clang__)\n"
        + "#pragma clang diagnostic pop\n"
        + "#endif\n"
    )


def strip_llvm_comments(ir_text: str) -> str:
    """Blank comments without changing offsets, quoted text or line endings."""
    chars = list(ir_text)
    i = 0
    while i < len(chars):
        if chars[i] == '"':
            i += 1
            while i < len(chars) and chars[i] != '"':
                if chars[i] in "\r\n":
                    raise ValueError("Multiline LLVM string")
                # LLVM encodes quotes as \22. A backslash never hides a quote.
                i += 1
            if i == len(chars):
                raise ValueError("Unterminated LLVM string")
            i += 1
        elif chars[i] == ";":
            while i < len(chars) and chars[i] not in "\r\n":
                chars[i] = " "
                i += 1
        elif ir_text.startswith("/*", i):
            end = ir_text.find("*/", i + 2)
            if end < 0:
                raise ValueError("Unterminated LLVM block comment")
            while i < end + 2:
                if chars[i] not in "\r\n":
                    chars[i] = " "
                i += 1
        else:
            i += 1
    return "".join(chars)


def _strip_llvm_comment(line: str) -> str:
    in_str = False
    escaped = False
    for idx, ch in enumerate(line):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == ";":
                return line[:idx]
    return line


_LLVM_CALL_OP_RE = re.compile(r"(?:^|=)\s*(?:(?:tail|musttail|notail)\s+)?(?:call|invoke)\b")
_LLVM_INLINE_ASM_RE = re.compile(r'\basm\s+(?:(?:sideeffect|alignstack|inteldialect|unwind)\s+)*"')
_LLVM_CALLEE_RE = re.compile(r'(?:^|[\s,])((?:@|%)(?:[A-Za-z0-9_$.-]+|"(?:\\.|[^"\\])*"))\s*\(')
_LLVM_DEFINE_FIRST_SYM_RE = re.compile(r'(@(?:[A-Za-z0-9_$.-]+|"(?:\\.|[^"\\])*"))\s*\(')


def _extract_define_symbol(line: str) -> str | None:
    """Extract the defined function symbol (without leading '@') from an LLVM IR `define` header."""
    if not line.startswith("define ") and not line.startswith("define\t"):
        return None
    # Scan outside string literals for the first `@<sym>(` (skips return attrs such as `range(i32 0, 2)`
    # and ignores quoted attributes like `section "foo @wrapper("` that follow the parameter list).
    idx = 0
    n = len(line)
    while idx < n:
        ch = line[idx]
        if ch == '"':
            idx += 1
            while idx < n:
                if line[idx] == "\\":
                    idx += 2
                elif line[idx] == '"':
                    idx += 1
                    break
                else:
                    idx += 1
            continue
        if ch == "@":
            m = _LLVM_DEFINE_FIRST_SYM_RE.match(line, idx)
            if m:
                sym = m.group(1)[1:]
                if len(sym) >= 2 and sym[0] == '"' and sym[-1] == '"':
                    return sym[1:-1]
                return sym
        idx += 1
    return None


def _extract_non_intrinsic_call_callee(line: str) -> str | None:
    """Return the callee operand (e.g. '@fn' or '%fp') if `line` is a non-intrinsic call/invoke, else None."""
    op_m = _LLVM_CALL_OP_RE.search(line)
    if not op_m:
        return None
    rest = line[op_m.end() :]
    callee_m = _LLVM_CALLEE_RE.search(rest)
    asm_m = _LLVM_INLINE_ASM_RE.search(rest)
    if asm_m and (callee_m is None or asm_m.start() < callee_m.start()):
        return None
    if not callee_m:
        return None
    callee = callee_m.group(1)
    if callee.startswith("@llvm.") or callee.startswith('@"llvm.'):
        return None
    return callee


def _find_wrapper_non_intrinsic_calls(ll_txt: str, wrapper_sym: str) -> list[tuple[str, str]]:
    """Return `(callee, instruction_line)` pairs for non-intrinsic calls/invokes inside `wrapper_sym`."""
    in_wrapper_header = False
    in_wrapper_body = False
    hits: list[tuple[str, str]] = []
    for raw_line in ll_txt.splitlines():
        code = _strip_llvm_comment(raw_line)
        if not in_wrapper_body:
            if not in_wrapper_header:
                if _extract_define_symbol(code) == wrapper_sym:
                    if "{" in code:
                        in_wrapper_body = True
                    else:
                        in_wrapper_header = True
            else:
                if "{" in code:
                    in_wrapper_header = False
                    in_wrapper_body = True
            continue

        if code.startswith("}"):
            break

        stripped = code.strip()
        if not stripped:
            continue
        callee = _extract_non_intrinsic_call_callee(stripped)
        if callee is not None:
            hits.append((callee, stripped))
    return hits


def _extract_const_sections(objdump: Path, obj_path: Path) -> bytes:
    """Capture read-only constant / literal pool sections so constant diffs break Backend-Undo."""
    res = subprocess.run(
        [str(objdump), "-s", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out: list[str] = []
    capture = False
    for line in res.stdout.splitlines():
        if line.startswith("Contents of section "):
            sec = line[len("Contents of section ") :].strip().rstrip(":")
            capture = any(tok in sec for tok in ("__const", "__literal", "__cstring", ".rodata"))
            if capture:
                out.append(line)
        elif capture:
            out.append(line)
    return "\n".join(out).encode("utf-8")


def _extract_machine_fingerprint(
    objdump: Path, obj_path: Path, wrapper_sym: str
) -> tuple[list[str], AsmFeatures, str]:
    sym_name = f"_{wrapper_sym}" if os.uname().sysname == "Darwin" else wrapper_sym
    # Include raw instruction bytes AND relocations (`-d -r`) to prevent Backend-Undo false positives.
    res = subprocess.run(
        [str(objdump), "-d", "-r", f"--disassemble-symbols={sym_name}", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = res.stdout.splitlines()
    sym_pat = re.compile(rf"^([0-9a-fA-F]+)\s+<_?{re.escape(wrapper_sym)}>:$")
    other_sym_pat = re.compile(r"^[0-9a-fA-F]+\s+<[^>]+>:$")
    # Strict fixed-width hex encodings so hex-only mnemonics like AArch64 `add` are never absorbed into raw_hex:
    # - 8-hex-digit words (AArch64/RISC-V/ARM): "0: 0b010000     add w0, w0, w1" or "0: 0b010000\tadd\tw0, w0, w1"
    # - 2- or 4-hex-digit units (x86-64/Thumb): require tab or >=2 spaces before mnemonic ("0: 48 b8 ... \tmovabsq ...")
    insn_pat = re.compile(
        r"^\s*([0-9a-fA-F]+):\s+"
        r"(?:"
        r"([0-9a-fA-F]{8}(?: [0-9a-fA-F]{8})*)(?:\t+|\s+)"
        r"|"
        r"([0-9a-fA-F]{4}(?: [0-9a-fA-F]{4})*|[0-9a-fA-F]{2}(?: [0-9a-fA-F]{2})*)(?:\t+|\s{2,})"
        r")"
        r"(.+)$"
    )
    reloc_pat = re.compile(r"^\s*([0-9a-fA-F]+):\s+([A-Z0-9_]+)\s+(.+)$")

    in_fn = False
    base_addr: int | None = None
    norm_disasm: list[str] = []
    fingerprint_lines: list[str] = []
    total_code_bytes = 0
    vec_gpr = 0
    branches = 0
    avx512_insns = 0

    for line in lines:
        sm = sym_pat.match(line)
        if sm:
            in_fn = True
            base_addr = int(sm.group(1), 16)
            continue
        if not in_fn:
            continue
        if other_sym_pat.match(line):
            break

        rm = reloc_pat.match(line)
        if rm and not insn_pat.match(line):
            rel_off = int(rm.group(1), 16) - (base_addr or 0)
            fingerprint_lines.append(f"RELOC +0x{rel_off:x} {rm.group(2)} {rm.group(3).strip()}")
            continue

        m = insn_pat.match(line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        if base_addr is None:
            base_addr = addr
        rel_off = addr - base_addr
        raw_hex_grp = m.group(2) if m.group(2) is not None else m.group(3)
        raw_hex = "".join(raw_hex_grp.split()).lower()
        total_code_bytes += len(raw_hex) // 2

        body = re.split(r"\s*(?:;|//)", m.group(4), maxsplit=1)[0].strip()

        # Replace absolute hex target address with function-relative offset `<+0xNN>` instead of collapsing to `<REL>`.
        def _rel_target(match: re.Match) -> str:
            tgt_addr = int(match.group(1), 16)
            return f"<+0x{tgt_addr - base_addr:x}>"

        body_norm = re.sub(r"0x([0-9a-fA-F]+)\s+<[^>]+>", _rel_target, body)
        body_norm = re.sub(r"\s+", " ", body_norm)
        norm_disasm.append(body_norm)
        fingerprint_lines.append(f"+0x{rel_off:x}:{raw_hex}:{body_norm}")

        parts = body_norm.split(" ", 1)
        op = parts[0].lower()
        operands = parts[1] if len(parts) > 1 else ""
        if op in ("fmov", "umov", "smov", "ins"):
            if GPR_REG_RE.search(operands) and VEC_REG_RE.search(operands):
                vec_gpr += 1
        elif op in ("vmovd", "movd", "vmovq", "movq", "vpmovmskb", "pmovmskb", "vmovmskps", "vmovmskpd"):
            reg_ops = re.sub(r"\([^)]*\)", "", operands)
            if X86_GPR_RE.search(reg_ops) and X86_VEC_RE.search(reg_ops):
                vec_gpr += 1
        elif op in ("kmovb", "kmovw", "kmovd", "kmovq"):
            reg_ops = re.sub(r"\([^)]*\)", "", operands)
            if X86_GPR_RE.search(reg_ops) and X86_KMASK_RE.search(reg_ops):
                vec_gpr += 1
        if (
            raw_hex.startswith("62")
            or X86_KMASK_RE.search(operands)
            or X86_ZMM_RE.search(operands)
            or op.startswith(("kmov", "kortest", "ktest", "kor", "kand", "kxor"))
        ):
            avx512_insns += 1
        if op in BRANCH_OPS or op.startswith("b.") or (op.startswith("j") and len(op) >= 2):
            branches += 1

    if not norm_disasm:
        raise RuntimeError(f"failed to extract disassembled instructions for symbol {sym_name!r} in {obj_path}")

    const_bytes = _extract_const_sections(objdump, obj_path)
    h = hashlib.sha256()
    h.update("\n".join(fingerprint_lines).encode("utf-8"))
    h.update(b"\n--CONST--\n")
    h.update(const_bytes)

    return (
        norm_disasm,
        AsmFeatures(
            insn_count=len(norm_disasm),
            vec_gpr_xfers=vec_gpr,
            branch_count=branches,
            code_bytes=total_code_bytes,
            avx512_insns=avx512_insns,
        ),
        h.hexdigest(),
    )


def normalize_ir_source(ll_path: Path, logical_src: str) -> str:
    """Keep temporary wrapper paths out of proof hashes."""
    ll_txt = ll_path.read_text(encoding="utf-8")
    ll_txt = re.sub(r"^; ModuleID = '.*'$", f"; ModuleID = '{logical_src}'", ll_txt, count=1, flags=re.MULTILINE)
    ll_txt = re.sub(r'^source_filename = ".*"$', f'source_filename = "{logical_src}"', ll_txt, count=1, flags=re.MULTILINE)
    ll_path.write_text(ll_txt, encoding="utf-8")
    return ll_txt


def missing_target_headers(error: str) -> bool:
    error = error.lower()
    return ("file not found" in error or "no such file or directory" in error) and any(
        name in error for name in ("bits/", "libc", "stddef.h", "stdint.h")
    )


def _check_wrapper_ast(nodes, wrapper, target):
    definitions = [(decl, child) for decl in nodes if decl.get("kind") == "FunctionDecl"
                   and decl.get("name") == wrapper for child in decl.get("inner", [])
                   if child["kind"] == "CompoundStmt"]
    error = f"wrapper must directly call @{target} with unchanged parameters"
    if len(definitions) != 1:
        raise ValueError(error)
    decl, body = definitions[0]
    params = [n["id"] for n in decl["inner"] if n["kind"] == "ParmVarDecl"]
    statements = [n for n in body.get("inner", []) if n["kind"] != "DeclStmt" or
                  not all(d["kind"] == "StaticAssertDecl" for d in n.get("inner", []))]
    if len(statements) != 1:
        raise ValueError(error)
    calls = []
    pending = statements[:]
    while pending:
        node = pending.pop()
        if node["kind"] == "CallExpr":
            calls.append(node["inner"])
        if node["kind"] in ("UnaryOperator", "CompoundAssignOperator", "StmtExpr") or (
                node["kind"] == "BinaryOperator" and node["opcode"] in ("=", ",")):
            raise ValueError(error)
        pending.extend(node.get("inner", []))
    if len(calls) != 1:
        raise ValueError(error)

    def ref(expr):
        while expr["kind"] in ("ImplicitCastExpr", "ParenExpr"):
            expr = expr["inner"][0]
        return expr.get("referencedDecl", {}) if expr["kind"] == "DeclRefExpr" else {}

    callee, *args = calls[0]
    # Span wrappers append a constant byte count.
    if wrapper in ("pulse_opt_cnt", "pulse_opt_cnt2", "pulse_opt_sep") and len(args) == len(params) + 1:
        size = args.pop()
        while size["kind"] == "ImplicitCastExpr":
            size = size["inner"][0]
        if size["kind"] != "IntegerLiteral":
            raise ValueError(error)
    if ref(callee).get("name") != target or [ref(arg).get("id") for arg in args] != params:
        raise ValueError(error)


def check_direct_target(
    base: list[str], wrapper_c: str, wrapper_sym: str, fn_name: str,
    source: str | None = None, *, probe: bool = False, adapter_target: str | None = None,
) -> None:
    # Inspect the call before inlining erases the symbol used by the PassPlugin.
    try:
        raw = subprocess.run(
            base + ["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", wrapper_c, "-o", "-"],
            input=source, capture_output=True, text=True, timeout=30,
        )
    except subprocess.SubprocessError as exc:
        raise ValueError(f"cannot verify target symbol {fn_name} during direct-call check: {exc}") from exc
    if raw.returncode:
        err = (raw.stderr or raw.stdout or "").strip()
        hint = "cross-target headers missing: " if "-target" in base and missing_target_headers(err) else ""
        raise ValueError(f"cannot verify target symbol {fn_name}: {hint}{err}")
    _check_call(raw.stdout, wrapper_sym, fn_name, probe)
    if not probe:
        ast = subprocess.run(base + ["-fsyntax-only", "-Xclang", "-ast-dump=json", wrapper_c],
                             input=source, capture_output=True, text=True, timeout=30)
        if ast.returncode:
            raise ValueError(f"invalid wrapper: {ast.stderr}")
        _check_wrapper_ast(json.loads(ast.stdout)["inner"], wrapper_sym, fn_name)
    if adapter_target is not None:
        _check_call(raw.stdout, fn_name, adapter_target, False)


def _check_call(ir: str, wrapper_sym: str, fn_name: str, probe: bool) -> None:
    calls = _find_wrapper_non_intrinsic_calls(ir, wrapper_sym)
    callees = [callee for callee, _ in calls]
    # Probe main also calls printf and evaluates the target at several lengths.
    direct = f"@{fn_name}" in callees if probe else callees == [f"@{fn_name}"]
    if not direct or not any(
        _extract_define_symbol(line) == fn_name for line in ir.splitlines()
    ):
        raise ValueError(f"wrapper must directly call the definition of @{fn_name}")


def canonical_metadata(roots: list[str], lines: list[str]) -> list[str]:
    """Number reachable nodes in first-use order, preserving cycles and sharing."""
    nodes = {}
    for line in lines:
        match = re.match(r"^\s*(!\d+)\s*=\s*(.*)", line)
        if match:
            nodes[match[1]] = match[2]
    order = []
    ids = {}

    def replace(match):
        token = match[0]
        if token.startswith('"'):
            return token
        if token not in nodes:
            raise ValueError(f"unresolved LLVM metadata: {token}")
        if token not in ids:
            ids[token] = f"!{len(order)}"
            order.append(token)
        return ids[token]

    def normalize(line):
        return re.sub(r'"(?:\\.|[^"\\])*"|!\d+', replace, line)

    result = [normalize(line) for line in roots]
    for token in order:
        result.append(ids[token] + " = " + normalize(nodes[token]))
    return result


def unsafe_output_flag(flag: str) -> bool:
    return flag.startswith(("@", "-MJ", "-MF", "-MT", "-MQ", "-MD", "-MMD",
                            "--serialize-diagnostics", "-serialize-diagnostics", "-dependency-file",
                            "-save-temps", "--save-temps", "-ftime-trace", "-fdiagnostics-serialize-file",
                            "-foptimization-record-file", "-fsave-optimization-record", "-fmodules-cache-path=",
                            "-fprofile-instr-generate", "-fprofile-generate", "-fprofile-arcs", "--coverage",
                            "-ftest-coverage", "-fstack-usage", "-fcallgraph-info", "-fcrash-diagnostics-dir="))


def compile_kernel(
    source_path: Path,
    fn_name: str,
    use_site: str,
    out_dir: Path,
    toolchain: Toolchain,
    include_dirs: list[Path] | None = None,
    sig: str = "ptr16",
    wrapper_sym: str = "pulse_opt_target",
    extra_flags: list[str] | None = None,
    require_direct_target: bool = True,
    adapter_target: str | None = None,
) -> KernelArtifact:
    for flag in extra_flags or []:
        if unsafe_output_flag(flag):
            raise ValueError(f"unsupported output flag: {flag}")
    # Validate identifiers before creating any files.
    validate_c_identifier(fn_name, "fn_name")
    validate_c_identifier(wrapper_sym, "wrapper_sym")
    src_resolved = source_path.resolve()
    if not src_resolved.is_file():
        raise FileNotFoundError(f"source file not found: {src_resolved}")

    wrapper_src = _generate_wrapper_c(fn_name, use_site, wrapper_sym, sig)
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper_c = out_dir / f"{wrapper_sym}.c"

    ll_path = out_dir / f"{wrapper_sym}.ll"
    asm_path = out_dir / f"{wrapper_sym}.s"
    obj_path = out_dir / f"{wrapper_sym}.o"

    for output in (wrapper_c, ll_path, asm_path, obj_path):
        if output.resolve() == src_resolved or (output.exists() and output.samefile(src_resolved)):
            raise ValueError(f"kernel output overlaps source: {output}")
        if output.is_symlink() or (output.exists() and (not output.is_file() or output.stat().st_nlink > 1)):
            raise ValueError(f"unsafe kernel output: {output}")
    if any(path.exists() for path in (wrapper_c, ll_path, asm_path, obj_path)):
        # Preserve earlier artifacts when the caller reuses an output directory.
        fresh = Path(tempfile.mkdtemp(prefix="kernel-", dir=out_dir))
        wrapper_c, ll_path, asm_path, obj_path = (fresh / path.name for path in (wrapper_c, ll_path, asm_path, obj_path))
    with wrapper_c.open("x", encoding="utf-8") as writer:
        writer.write(wrapper_src)

    inc_flags = [f"-I{src_resolved.parent}"]
    for d in include_dirs or []:
        inc_flags.append(f"-I{d.resolve()}")
    # Pass target source via compiler argv (`-include`) instead of interpolating into C `#include`.
    base = toolchain.clang_base_flags() + inc_flags + (extra_flags or []) + ["-include", str(src_resolved)]
    if require_direct_target:
        check_direct_target(base, str(wrapper_c), wrapper_sym, fn_name, adapter_target=adapter_target)
    subprocess.run(base + ["-S", "-emit-llvm", str(wrapper_c), "-o", str(ll_path)], check=True)
    ll_txt = normalize_ir_source(ll_path, f"{wrapper_sym}.c")
    remaining_calls = _find_wrapper_non_intrinsic_calls(ll_txt, wrapper_sym)
    if remaining_calls:
        callee_sym, call_insn = remaining_calls[0]
        raise WrapperInlineError(
            f"wrapper '{wrapper_sym}' failed to inline target function '{fn_name}' "
            f"(remaining call to '{callee_sym}' in LLVM IR: {call_insn}). "
            f"Ensure '{fn_name}' and any helpers it calls have visible, inlinable definitions "
            f"in the same translation unit (not extern-only or recursive)."
        )
    subprocess.run(base + ["-S", str(wrapper_c), "-o", str(asm_path)], check=True)
    # Compile the exact emitted LLVM IR through the backend so IR and machine code stay bound.
    subprocess.run(toolchain.clang_base_flags() + ["-c", str(ll_path), "-o", str(obj_path)], check=True)

    norm_disasm, features, mc_sha256 = _extract_machine_fingerprint(toolchain.objdump, obj_path, wrapper_sym)
    ir_sha256 = hashlib.sha256(ll_path.read_bytes()).hexdigest()

    return KernelArtifact(
        source=str(src_resolved),
        fn_name=fn_name,
        use_site=use_site,
        wrapper_symbol=wrapper_sym,
        ll_path=str(ll_path),
        asm_path=str(asm_path),
        obj_path=str(obj_path),
        ir_sha256=ir_sha256,
        machine_code_sha256=mc_sha256,
        features=features,
        normalized_disasm=norm_disasm,
    )


def compare_artifacts(lhs: KernelArtifact, rhs: KernelArtifact) -> dict:
    return {
        "backend_undo": lhs.machine_code_sha256 == rhs.machine_code_sha256,
        "insn_delta": rhs.features.insn_count - lhs.features.insn_count,
        "vec_gpr_xfer_delta": rhs.features.vec_gpr_xfers - lhs.features.vec_gpr_xfers,
        "branch_delta": rhs.features.branch_count - lhs.features.branch_count,
        "code_bytes_delta": rhs.features.code_bytes - lhs.features.code_bytes,
    }


def repair_backend_undo_c(c_code: str, reason: str = "") -> list[tuple[str, str]]:
    """Propose untrusted variants. Sentinel insertion requires a fresh proof of the mask bound."""
    variants = []
    mask = r"(?P<mask>[A-Za-z_]\w*)"
    call = (r"(?:\(uint32_t\)\s*)?(?P<fn>__builtin_ctz(?:ll)?)\s*\(\s*"
            r"(?:\((?:unsigned int|unsigned long long|uint32_t|uint64_t)\)\s*)?(?P=mask)\s*\)")
    width = r"(?P<w>[1-9][0-9]?)[Uu]?\b"
    for pattern in (mask + r"\s*(?:!=\s*0[UuLl]*)?\s*\?\s*" + call + r"\s*:\s*" + width,
                    mask + r"\s*==\s*0[UuLl]*\s*\?\s*" + width + r"\s*:\s*" + call):
        match = re.search(pattern, c_code)
        if match:
            break
    if match:
        mask, fn, width = match["mask"], match["fn"], int(match["w"])
        start, end = match.span()
        cast = re.search(r"\(uint32_t\)\s*\(\s*$", c_code[:start])
        if cast and (close := re.match(r"\s*\)", c_code[end:])):
            start = cast.start()
            end += close.end()

        def propose(tag, expr):
            code = c_code[:start] + expr + c_code[end:]
            if code != c_code:
                variants.append((tag, code))
        propose("ctz_cast", f"({mask} ? (uint32_t){fn}({mask}) : {width}U)")
        wide = fn.endswith("ll")
        if width < (64 if wide else 32):
            one = "1ULL" if wide else "1U"
            propose("ctz_sentinel", f"(uint32_t){fn}({mask} | ({one} << {width}))")
    simplified = re.sub(r"\(uint32_t\)\s*\(\s*([^?;:{}]+?)\s*\?\s*1[Uu]?\s*:\s*0[Uu]?\s*\)",
                        r"(uint32_t)((\1) != 0)", c_code)
    if simplified != c_code:
        variants.append(("bool_cast", simplified))
    return variants
