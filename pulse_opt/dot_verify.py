"""Symbolic Z/2^32Z polynomial normal-form verifier for ARM64 SDOT / Q8_0 dot products.

CDCL/SAT bit-blasting struggles with wide integer dot products (`llvm.aarch64.neon.sdot`)
because 8-bit x 8-bit multipliers and differently-associated 32-bit addition trees explode
CNF size. However, an int8 dot product modulo 2^32:

    f(a, b) = sum_{i=0}^{N-1} sext(a[i]) * sext(b[i])   (mod 2^32)

is an exact bilinear polynomial in the commutative ring Z/2^32Z[a_0..a_{N-1}, b_0..b_{N-1}].
Two ring-preserving implementations (loads, sign-extensions, 16/32-bit multiplies,
additions, `sdot`, vector lane additions, and horizontal reductions) are bit-exact for
ALL 2^(16*N) inputs if and only if their canonical sparse polynomials in Z/2^32Z are
identical.

This module provides:
  1. Exhaustive verification of the 8-bit -> 16-bit -> 32-bit widening lemma (all 65,536 pairs).
  2. Symbolic polynomial equivalence checking for N-element multi-way `vdotq_s32` kernels.
  3. Direct LLVM IR symbolic polynomial verification of clang-compiled `sdot` functions
     (fail-closed on any unmodeled instruction, memory offset, or non-ring op).
  4. C code emission for the proved 4-way parallel ARM64 `vdotq_s32` Q8_0 dot product.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass

from .toolchain import Toolchain
from .ir_pipeline import _extract_define_symbol, strip_llvm_comments, validate_c_identifier

MASK32 = 0xFFFFFFFF
_MAX_TERMS = 65536
_MAX_DEGREE = 4

# Monomial key: sorted tuple of variable names (e.g. (), ("a0",), ("a0", "b0"))
Monomial = tuple[str, ...]


class Poly32:
    """Canonical sparse polynomial over Z / 2^32 Z."""

    __slots__ = ("terms",)

    def __init__(self, terms: dict[Monomial, int] | None = None) -> None:
        cleaned: dict[Monomial, int] = {}
        if terms:
            for k, v in terms.items():
                mv = v & MASK32
                if mv:
                    cleaned[k] = mv
        if len(cleaned) > _MAX_TERMS:
            raise ValueError("polynomial term limit exceeded")
        self.terms = cleaned

    @classmethod
    def const(cls, c: int) -> "Poly32":
        v = c & MASK32
        return cls({(): v} if v else {})

    @classmethod
    def var(cls, name: str) -> "Poly32":
        return cls({(name,): 1})

    def __add__(self, other: "Poly32") -> "Poly32":
        out = dict(self.terms)
        for k, v in other.terms.items():
            nv = (out.get(k, 0) + v) & MASK32
            if nv:
                out[k] = nv
            else:
                out.pop(k, None)
        return Poly32(out)

    def __sub__(self, other: "Poly32") -> "Poly32":
        out = dict(self.terms)
        for k, v in other.terms.items():
            nv = (out.get(k, 0) - v) & MASK32
            if nv:
                out[k] = nv
            else:
                out.pop(k, None)
        return Poly32(out)

    def __mul__(self, other: "Poly32") -> "Poly32":
        out: dict[Monomial, int] = {}
        if len(self.terms) * len(other.terms) > _MAX_TERMS:
            raise ValueError("polynomial product limit exceeded")
        for k1, v1 in self.terms.items():
            for k2, v2 in other.terms.items():
                if len(k1) + len(k2) > _MAX_DEGREE:
                    raise ValueError("polynomial degree limit exceeded")
                mk = tuple(sorted(k1 + k2))
                nv = (out.get(mk, 0) + v1 * v2) & MASK32
                if nv:
                    out[mk] = nv
                else:
                    out.pop(mk, None)
        return Poly32(out)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Poly32):
            return NotImplemented
        return self.terms == other.terms

    def diff_witness(self, other: "Poly32") -> str | None:
        for terms in (self.terms, other.terms):
            for k in terms:
                delta = (self.terms.get(k, 0) - other.terms.get(k, 0)) & MASK32
                if delta:
                    return f"monomial {k} differs by {delta} (mod 2^32)"
        return None


def verify_i8_mul_widening_lemma(*, signed: bool = True) -> bool:
    """Exhaustively prove that i8*i8 via i16 widening equals i32 widening for all 65,536 pairs."""
    lo, hi = (-128, 128) if signed else (0, 256)
    for x in range(lo, hi):
        for y in range(lo, hi):
            p16 = x * y
            if signed:
                if not (-32768 <= p16 <= 32767):
                    return False
            else:
                if not (0 <= p16 <= 65535):
                    return False
            if (p16 & MASK32) != ((x * y) & MASK32):
                return False
    return True


def _dot_ref_poly(n_elems: int) -> Poly32:
    terms: dict[Monomial, int] = {}
    for i in range(n_elems):
        terms[(f"a{i}", f"b{i}")] = 1
    return Poly32(terms)


def _sdot_v4i32(acc: list[Poly32], va: list[Poly32], vb: list[Poly32]) -> list[Poly32]:
    """Exact semantics of ARMv8.2-A `vdotq_s32` (`llvm.aarch64.neon.sdot.v4i32.v16i8`)."""
    if len(acc) != 4 or len(va) != 16 or len(vb) != 16:
        raise ValueError("vdotq_s32 requires acc:4, va:16, vb:16")
    out: list[Poly32] = []
    for lane in range(4):
        s = acc[lane]
        base = lane * 4
        for j in range(4):
            s = s + (va[base + j] * vb[base + j])
        out.append(s)
    return out


def _sdot_v2i32(acc: list[Poly32], va: list[Poly32], vb: list[Poly32]) -> list[Poly32]:
    """Exact semantics of ARMv8.2-A `vdot_s32` (`llvm.aarch64.neon.sdot.v2i32.v8i8`)."""
    if len(acc) != 2 or len(va) != 8 or len(vb) != 8:
        raise ValueError("vdot_s32 requires acc:2, va:8, vb:8")
    out: list[Poly32] = []
    for lane in range(2):
        s = acc[lane]
        base = lane * 4
        for j in range(4):
            s = s + (va[base + j] * vb[base + j])
        out.append(s)
    return out


def _vaddq_s32(x: list[Poly32], y: list[Poly32]) -> list[Poly32]:
    return [a + b for a, b in zip(x, y)]


def _vaddvq_s32(x: list[Poly32]) -> Poly32:
    s = Poly32.const(0)
    for lane in x:
        s = s + lane
    return s


@dataclass(frozen=True)
class DotVerifyResult:
    verified: bool
    status: str  # "VERIFIED_RING" | "REFUTED_RING" | "UNSUPPORTED_IR"
    n_elems: int
    ways: int
    input_bits_proved: int
    monomials_checked: int
    widening_lemma_proved: bool
    ir_verified: bool
    detail: str


def verify_q8_0_sdot_equivalence(
    n_elems: int = 1024,
    ways: int = 4,
    *,
    inject_bug: bool = False,
) -> DotVerifyResult:
    """Prove bit-exact equivalence of `ways`-way parallel ARM64 `vdotq_s32` vs scalar int8 dot product."""
    if n_elems < 0:
        raise ValueError("n_elems must be >= 0")
    if n_elems > _MAX_TERMS:
        return DotVerifyResult(False, "UNSUPPORTED_IR", n_elems, ways, 0, 0, False, False,
                               "Reference polynomial term limit exceeded")
    if ways not in (1, 2, 4):
        raise ValueError("ways must be 1, 2, or 4")

    widening_ok = verify_i8_mul_widening_lemma(signed=True)
    if not widening_ok:
        return DotVerifyResult(
            verified=False,
            status="REFUTED_RING",
            n_elems=n_elems,
            ways=ways,
            input_bits_proved=0,
            monomials_checked=0,
            widening_lemma_proved=False,
            ir_verified=False,
            detail="Exhaustive i8*i8 widening lemma failed",
        )

    if ways not in (1, 2, 4):
        raise ValueError(f"ways must be 1, 2, or 4, got {ways}")
    if n_elems < 16 * ways:
        raise ValueError(
            f"n_elems ({n_elems}) must be >= 16 * ways ({16 * ways}) so the {ways}-way SDOT loop is exercised"
        )
    a_syms = [Poly32.var(f"a{i}") for i in range(n_elems)]
    b_syms = [Poly32.var(f"b{i}") for i in range(n_elems)]

    # Execute ways-way parallel vdotq_s32
    accs = [[Poly32.const(0) for _ in range(4)] for _ in range(ways)]
    step = 16 * ways
    i = 0
    while i + step <= n_elems:
        for w in range(ways):
            off = i + w * 16
            va = a_syms[off : off + 16]
            vb = b_syms[off : off + 16]
            if inject_bug and i == 0 and w == 0:
                vb = list(vb)
                vb[0], vb[1] = vb[1], vb[0]
            accs[w] = _sdot_v4i32(accs[w], va, vb)
        i += step

    # Combine accumulators via tree reduction
    while len(accs) > 1:
        nxt: list[list[Poly32]] = []
        for k in range(0, len(accs), 2):
            if k + 1 < len(accs):
                nxt.append(_vaddq_s32(accs[k], accs[k + 1]))
            else:
                nxt.append(accs[k])
        accs = nxt

    vec_acc = accs[0]
    while i + 16 <= n_elems:
        vec_acc = _sdot_v4i32(vec_acc, a_syms[i : i + 16], b_syms[i : i + 16])
        i += 16

    total = _vaddvq_s32(vec_acc)
    while i < n_elems:
        total = total + (a_syms[i] * b_syms[i])
        i += 1

    ref = _dot_ref_poly(n_elems)
    witness = total.diff_witness(ref)
    if witness is not None:
        return DotVerifyResult(
            verified=False,
            status="REFUTED_RING",
            n_elems=n_elems,
            ways=ways,
            input_bits_proved=0,
            monomials_checked=len(ref.terms),
            widening_lemma_proved=True,
            ir_verified=False,
            detail=f"Polynomial mismatch over Z/2^32Z: {witness}",
        )

    return DotVerifyResult(
        verified=True,
        status="VERIFIED_RING",
        n_elems=n_elems,
        ways=ways,
        input_bits_proved=16 * n_elems,
        monomials_checked=len(ref.terms),
        widening_lemma_proved=True,
        ir_verified=False,
        detail=(
            f"Exact Z/2^32Z bilinear polynomial identity proved over all 2^{16 * n_elems} inputs "
            f"({n_elems} int8 pairs, {ways}-way vdotq_s32, 65,536-pair i8->i16->i32 widening lemma checked)"
        ),
    )


def _check_sdot_attrs(trailing: str, lines: list[str]) -> None:
    # Clang emits these function attributes in a numbered group at -O3.
    allowed = (
        r'mustprogress|nofree|norecurse|nosync|nounwind|ssp|willreturn|uwtable(?:\(sync\))?'
        r'|memory\(argmem:\s*read\)|"(?:frame-pointer|no-trapping-math|stack-protector-buffer-size'
        r'|target-cpu|target-features|tune-cpu)"="[^"]*"'
    )
    group_body = re.compile(rf"\s*(?:(?:{allowed})(?:\s+|$))*")
    tokens = trailing.split()
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token == "local_unnamed_addr":
            idx += 1
            continue
        if token == "!dbg" and idx + 1 < len(tokens) and re.fullmatch(r"!\d+", tokens[idx + 1]):
            idx += 2
            continue
        if not re.fullmatch(r"#\d+", token):
            raise ValueError(f"Unsupported function attribute: {token}")
        group = re.compile(rf"\s*attributes\s+{token}\s*=\s*\{{([^{{}}]*)\}}\s*")
        matches = [m.group(1) for line in lines if (m := group.fullmatch(line))]
        if len(matches) != 1 or not group_body.fullmatch(matches[0]):
            raise ValueError(f"Unsupported or missing attribute group: {token}")
        idx += 1


def _check_intrinsic_declarations(records, body):
    from .llvm_manifest import _DECLARE

    used = set(re.findall(r'@(llvm\.[\w.]+)\(', "\n".join(body)))
    if not used:
        return
    allowed = r'mustprogress|nocallback|nocreateundeforpoison|nofree|nosync|nounwind|speculatable|willreturn|memory\(none\)'
    seen = set()
    for line in records:
        decl = _DECLARE.match(line)
        if not decl:
            continue
        name = decl[1][1:].strip('"')
        if "\\" in name:
            raise ValueError("Escaped intrinsic name")
        if name not in used:
            continue
        dot = re.fullmatch(r"llvm\.aarch64\.neon\.sdot\.v(4|2)i32\.v(16|8)i8", name)
        reduce = re.fullmatch(r"llvm\.(?:vector\.reduce\.add\.v([1-9]\d*)|aarch64\.neon\.saddv\.i32\.v(4))i32", name)
        if dot and int(dot[2]) == 4 * int(dot[1]):
            ret = f"<{dot[1]} x i32>"
            args = [ret, f"<{dot[2]} x i8>", f"<{dot[2]} x i8>"]
        elif name in {"llvm.dbg.value", "llvm.dbg.declare", "llvm.dbg.addr", "llvm.dbg.assign", "llvm.dbg.label"}:
            count = {"llvm.dbg.label": 1, "llvm.dbg.assign": 6}.get(name, 3)
            ret, args = "void", ["metadata"] * count
        elif reduce:
            ret, args = "i32", [f"<{reduce[1] or reduce[2]} x i32>"]
        else:
            raise ValueError(f"Unsupported intrinsic: {name}")
        params = r",\s*".join(args)
        if name in seen or not re.fullmatch(
                rf'declare\s+{ret}\s+{re.escape(decl[1])}\s*\({params}\)(?:\s+(?:#\d+|{allowed}))*', line):
            raise ValueError(f"Unsupported intrinsic declaration: {line}")
        seen.add(name)
        for ref in re.findall(r'#\d+', line):
            groups = [m[1] for record in records
                      if (m := re.fullmatch(rf'attributes\s+{ref}\s*=\s*\{{(.*)\}}', record))]
            if len(groups) != 1 or any(not re.fullmatch(allowed, token) for token in groups[0].split()):
                raise ValueError(f"Unsupported intrinsic attributes: {ref}")
    if seen != used:
        raise ValueError("Missing intrinsic declaration")


_SSA = r'%(?:[0-9]+|[A-Za-z_.$][-A-Za-z0-9_.$]*|"[^"\\]+")'


def _extract_ir_function(lines: list[str], fn_name: str) -> tuple[list[tuple[str, str, int, tuple[int, ...]]], list[str]] | None:
    """Extract (typed_params, body_lines) for `define ... @fn_name(...)` from LLVM IR."""
    if not isinstance(fn_name, str) or not re.fullmatch(r"[A-Za-z_.$][-A-Za-z0-9_.$]*", fn_name):
        raise ValueError("Invalid LLVM function name")
    header_re = re.compile(rf"^\s*define\s+(?:dso_local\s+)?(?:noundef\s+)?i32\s+@{re.escape(fn_name)}\s*\(")
    if sum(_extract_define_symbol(line.lstrip()) == fn_name for line in lines) > 1:
        raise ValueError(f"Duplicate definition of @{fn_name}")
    start = None
    params_raw = ""
    for idx, line in enumerate(lines):
        m = header_re.match(line)
        if m:
            open_pos = m.end() - 1
            depth = 0
            close_pos = None
            for pos in range(open_pos, len(line)):
                ch = line[pos]
                if ch == '"':
                    raise ValueError("Quoted parameters are unsupported")
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        close_pos = pos
                        break
            if close_pos is None:
                continue
            params_raw = line[open_pos + 1 : close_pos]
            trailing, brace, first = line[close_pos + 1:].partition("{")
            if not brace:
                raise ValueError("Missing function body opening brace")
            _check_sdot_attrs(trailing, lines)
            lines[idx] = first
            start = idx
            break
    if start is None:
        return None
    params: list[tuple[str, str, int, tuple[int, ...]]] = []
    defined_locals = set()

    def define(name):
        key = "%" + str(int(name[1:])) if name[1:].isdigit() else name
        if key in defined_locals:
            raise ValueError(f"Duplicate local definition: {name}")
        defined_locals.add(key)

    # Split only at top-level commas, preserving implicit LLVM slot numbers.
    depth = slot = begin = 0
    for end, ch in enumerate(params_raw + ","):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            part = params_raw[begin:end].strip()
            begin = end + 1
            if not part:
                raise ValueError("Missing parameter")
            pm = re.search(rf"\s({_SSA})$", part)
            name = pm.group(1) if pm else f"%{slot}"
            define(name)
            if name[1:].isdigit():
                slot = int(name[1:]) + 1
            decl = part[:pm.start()] if pm else part
            capture = r"(?:ret:\s*)?(?:address|read_provenance|provenance|address_is_null)"
            if not re.fullmatch(
                r"ptr(?:\s+(?:noundef|readonly|nofree|nocapture|noalias|nonnull|align\s+\d+"
                rf"|dereferenceable(?:_or_null)?\(\d+\)|captures\((?:none|{capture}(?:,\s*{capture})*)\)))*", decl
            ):
                raise ValueError(f"Unsupported pointer parameter: {part}")
            aligns = re.findall(r"(?:^|\s)align\s+([0-9]+)(?=\s|$)", part)
            alignment = int(aligns[0]) if aligns else 1
            if len(aligns) > 1 or alignment < 1 or alignment & (alignment - 1):
                raise ValueError("Invalid pointer alignment")
            sizes = re.findall(r"\bdereferenceable(?:_or_null)?\((\d+)\)", decl)
            params.append((part.split()[0], name, alignment, tuple(map(int, sizes))))
    body: list[str] = []
    seen_label = False
    for line in lines[start:]:
        s = line.strip()
        if s == "}":
            break
        if not s:
            continue
        if s.endswith(":"):
            if not re.fullmatch(r'(?:[-A-Za-z0-9_.$]+|"[^"]+"):', s):
                raise ValueError(f"Invalid label: {s}")
            if body or seen_label:
                raise ValueError("Multiple basic blocks")
            if "\\" in s:
                raise ValueError("Escaped labels are unsupported")
            define("%" + s[:-1].strip('"'))
            seen_label = True
            continue
        if body and re.match(r"ret\b", body[-1]):
            raise ValueError("Instruction after return")
        if not seen_label and not body:
            define(f"%{slot}")
        if assignment := re.match(rf"({_SSA})\s*=", s):
            define(assignment[1])
        body.append(s)
    else:
        raise ValueError("Unterminated function")
    return params, body


def _llvm_as():
    from .toolchain import ToolchainError, load_toolchain

    binary = shutil.which("llvm-as")
    if binary:
        return binary
    try:
        sibling = load_toolchain().clang.with_name("llvm-as")
    except ToolchainError:
        return None
    return str(sibling) if sibling.is_file() else None


def verify_sdot_llvm_ir(ir_text: str, fn_name: str, n_elems: int, *, caller_align: int = 1) -> DotVerifyResult:
    """Directly verify a straight-line (unrolled) LLVM IR `sdot` function via Z/2^32Z symbolic execution.

    caller_align is the guaranteed byte alignment of both input pointers.
    Fail-closed: returns UNSUPPORTED_IR on any unmodeled opcode, control flow, or unknown pointer.
    Returns VERIFIED_RING iff the returned i32 polynomial is identically equal to
    sum_{i=0}^{n_elems-1} a_i * b_i (mod 2^32).
    """
    if not isinstance(n_elems, int) or isinstance(n_elems, bool) or n_elems <= 0:
        raise ValueError("n_elems must be a positive integer")
    try:
        if n_elems > _MAX_TERMS:
            raise ValueError("reference polynomial term limit exceeded")
        assembler = _llvm_as()
        if not assembler:
            raise ValueError("llvm_as_unavailable")
        try:
            result = subprocess.run([assembler, "-o", "/dev/null", "-"], input=ir_text.encode(),
                                    stderr=subprocess.PIPE, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"llvm_as_rejected: {exc}") from exc
        if result.returncode:
            raise ValueError("llvm_as_rejected: " + result.stderr[:300].decode(errors="replace"))
        clean = strip_llvm_comments(ir_text)
        lines = re.split(r"\r\n|\n|\r", clean)
        idx_bits = 64
        i8_align = 1
        for layout in re.findall(r'\btarget\s+datalayout\s*=\s*"([^"]*)"', clean):
            if "\\" in layout:
                raise ValueError("Escaped DataLayout is unsupported")
            for spec in layout.split("-"):
                if re.match(r"p0*:", spec):
                    fields = spec.split(":")
                    if len(fields) not in (3, 4, 5) or not all(x.isdecimal() for x in fields[1:]):
                        raise ValueError("Invalid pointer layout")
                    idx_bits = int(fields[4]) if len(fields) == 5 else int(fields[1])
                    if idx_bits < 32:
                        raise ValueError("Unsupported pointer index width")
                if spec.startswith("i8:"):
                    if spec not in ("i8:8", "i8:8:8"):
                        raise ValueError("Invalid i8 ABI alignment")
        extracted = _extract_ir_function(lines.copy(), fn_name)
        if extracted is None:
            raise ValueError(f"Function @{fn_name} not found in LLVM IR")
        params, body = extracted
        if type(caller_align) is not int or caller_align < 1 or caller_align & (caller_align - 1):
            raise ValueError("Invalid caller alignment")
        if any(alignment > caller_align for _, _, alignment, _ in params):
            raise ValueError("Parameter alignment exceeds caller guarantee")
        from .llvm_manifest import _module_records
        records = list(_module_records(lines))
        _check_intrinsic_declarations(records, body)
        metadata = {m[1]: m[2] for line in records if (m := re.match(r"^!(\d+)\s*=\s*(\S.*)", line))}
        if any(not 0 < size <= n_elems for _, _, _, sizes in params for size in sizes):
            raise ValueError("Invalid dereferenceable byte count for i8 input")
        if [ty for ty, _, _, _ in params] != ["ptr", "ptr"] or params[0][1] == params[1][1]:
            raise ValueError(f"Expected exactly two distinct pointer parameters, got {params}")
    except ValueError as exc:
        return DotVerifyResult(
            verified=False,
            status="UNSUPPORTED_IR",
            n_elems=n_elems,
            ways=0,
            input_bits_proved=0,
            monomials_checked=0,
            widening_lemma_proved=False,
            ir_verified=False,
            detail=str(exc),
        )

    # Environment maps SSA register -> either ("ptr", base_name, byte_offset), Poly32, or list[Poly32]
    env: dict[str, object] = {
        params[0][1]: ("ptr", "a", 0),
        params[1][1]: ("ptr", "b", 0),
    }


    def check_alignment(base: str, offset: int, required: int) -> None:
        if required < 1 or required & (required - 1) or caller_align % required or offset % required:
            raise ValueError(f"Cannot prove alignment {required} for {base}+{offset}")

    loaded_i8: set[str] = set()
    widened_i8: set[str] = set()
    exact_i16_products: set[str] = set()

    types: dict[str, tuple[object, ...]] = {name: ("ptr",) for name in env}

    def eval_val(tok: str, lanes: int | None = None, width: int = 32) -> object:
        expected = ("i", width) if lanes is None else ("v", lanes, width)
        if lanes is not None and not 0 < lanes <= 1024:
            raise ValueError("Invalid vector length")
        tok = tok.strip()
        if tok == "zeroinitializer":
            return [Poly32.const(0) for _ in range(lanes)] if lanes is not None else Poly32.const(0)
        if re.fullmatch(r"-?\d+", tok):
            return Poly32.const(int(tok))
        if tok not in env:
            raise ValueError(f"Unknown operand: {tok}")
        if types[tok] != expected:
            raise ValueError(f"Expected {expected} for {tok}, got {types[tok]}")
        return env[tok]

    sdot_count = 0
    ret_poly: Poly32 | None = None

    try:
        attachment = re.compile(r",\s*!(?:dbg|tbaa|prof|loop|llvm\.loop)\s+!(\d+)\s*$")
        char_type = None
        for stmt in body:
            while match := attachment.search(stmt):
                if match[1] not in metadata:
                    raise ValueError(f"Undefined metadata: !{match[1]}")
                if re.search(r"!(?:prof|llvm\.loop)\b", match[0]) and re.fullmatch(r"!\{\s*\}", metadata[match[1]]):
                    raise ValueError("Empty profiling or loop metadata")
                if "!tbaa" in match[0]:
                    tag = re.fullmatch(r"!\{\s*!(\d+),\s*!\1,\s*i64 0\s*\}", metadata[match[1]])
                    if not tag or char_type not in (None, tag[1]):
                        raise ValueError("Incompatible TBAA tag")
                    char_type = tag[1]
                    node = re.fullmatch(r'!\{\s*!"(?:omnipotent char|char)",\s*!(\d+),\s*i64 0\s*\}',
                                        metadata.get(char_type, ""))
                    if not node or not re.fullmatch(r'!\{\s*!"[^"]+"\s*\}', metadata.get(node[1], "")):
                        raise ValueError("Unsupported TBAA type")
                stmt = stmt[:match.start()].strip()
            if re.search(r",\s*![A-Za-z_]", stmt):
                raise ValueError(f"Unsupported metadata: {stmt}")
            if (re.match(rf"^(?:{_SSA}\s*=\s*)?(?:tail\s+)?call\s", stmt)
                    and (group := re.search(r"\s+(#\d+)$", stmt))):
                _check_sdot_attrs(group.group(1), lines)
                stmt = stmt[:group.start()]

            # Ignore only debug calls
            if debug := re.fullmatch(r"call void @llvm\.dbg\.(value|declare|addr|assign|label)\(([^()]*)\)", stmt):
                args = debug[2].split(",")
                if len(args) != {"label": 1, "assign": 6}.get(debug[1], 3):
                    raise ValueError("Invalid debug argument count")
                for arg in args:
                    ref = re.fullmatch(r"metadata\s+!(\d+)", arg.strip())
                    if ref and ref[1] in metadata:
                        continue
                    value = re.fullmatch(rf"metadata\s+(ptr|i\d+)\s+({_SSA})", arg.strip())
                    if not value or types.get(value[2]) != (("ptr",) if value[1] == "ptr" else ("i", int(value[1][1:]))):
                        raise ValueError("Invalid debug operand")
                continue

            # ret i32 %val
            m_ret = re.match(rf"^ret\s+i32\s+({_SSA}|-?\d+)\s*$", stmt)
            if m_ret:
                v = eval_val(m_ret.group(1))
                if not isinstance(v, Poly32):
                    raise ValueError("ret i32 operand is not scalar Poly32")
                ret_poly = v
                break

            # Assignment: %dst = ...
            m_asn = re.match(rf"^({_SSA})\s*=\s*(.+)$", stmt)
            if not m_asn:
                raise ValueError(f"Unsupported statement: {stmt}")
            dst, rhs = m_asn.group(1), m_asn.group(2)

            # getelementptr [inbounds] [nuw] i8, ptr %base, i64 <offset>
            m_gep = re.match(
                rf"^getelementptr\s+(?:(inbounds)\s+(?:(nuw)\s+)?)?i8,\s*ptr\s+({_SSA}),\s*i(32|64)\s+(-?\d+)\s*$",
                rhs,
            )
            if m_gep:
                base_val = env.get(m_gep.group(3))
                if not (isinstance(base_val, tuple) and len(base_val) == 3 and base_val[0] == "ptr"):
                    raise ValueError(f"GEP on non-pointer: {stmt}")
                limit = 1 << (min(idx_bits, int(m_gep.group(4))) - 1)
                delta = int(m_gep.group(5))
                if not -limit <= delta < limit:
                    raise ValueError(f"GEP index outside signed range: {stmt}")
                base_offset = int(base_val[2])
                offset = base_offset + delta
                index_limit = 1 << (min(idx_bits, 64) - 1)
                if not -index_limit <= offset < index_limit:
                    raise ValueError(f"GEP offset outside signed range: {stmt}")
                if m_gep.group(1) and not (0 <= base_offset <= n_elems and 0 <= offset <= n_elems):
                    raise ValueError(f"Out-of-bounds intermediate GEP: {stmt}")
                if m_gep.group(2) and delta < 0:
                    raise ValueError(f"Unsupported negative nuw GEP: {stmt}")
                types[dst] = ("ptr",)
                env[dst] = ("ptr", base_val[1], offset)
                continue

            # load <16 x i8>, ptr %p  OR  load <8 x i8>, ptr %p  OR  load i8, ptr %p
            m_vload = re.match(rf"^load\s+<(\d+)\s*x\s*i8>,\s*ptr\s+({_SSA})(?:\s*,\s*align\s+(\d+))?$", rhs)
            if m_vload:
                n_lanes = int(m_vload.group(1))
                ptr_val = env.get(m_vload.group(2))
                if not (isinstance(ptr_val, tuple) and len(ptr_val) == 3 and ptr_val[0] == "ptr"):
                    raise ValueError(f"Vector load from non-pointer: {stmt}")
                base_name, off = ptr_val[1], int(ptr_val[2])
                if m_vload.group(3) is None:
                    raise ValueError("Vector loads require explicit alignment")
                check_alignment(base_name, off, int(m_vload.group(3)))
                if not 0 < n_lanes <= 1024 or off < 0 or off + n_lanes > n_elems:
                    raise ValueError(f"Out-of-bounds vector load [{off}..{off + n_lanes}) for N={n_elems}")
                types[dst] = ("v", n_lanes, 8)
                env[dst] = [Poly32.var(f"{base_name}{off + j}") for j in range(n_lanes)]
                continue

            m_sload = re.match(rf"^load\s+i8,\s*ptr\s+({_SSA})(?:\s*,\s*align\s+(\d+))?$", rhs)
            if m_sload:
                ptr_val = env.get(m_sload.group(1))
                if not (isinstance(ptr_val, tuple) and len(ptr_val) == 3 and ptr_val[0] == "ptr"):
                    raise ValueError(f"Scalar load from non-pointer: {stmt}")
                base_name, off = ptr_val[1], int(ptr_val[2])
                check_alignment(base_name, off, int(m_sload.group(2) or i8_align))
                if off < 0 or off >= n_elems:
                    raise ValueError(f"Out-of-bounds scalar load {off} for N={n_elems}")
                loaded_i8.add(dst)
                types[dst] = ("i", 8)
                env[dst] = Poly32.var(f"{base_name}{off}")
                continue

            # sext i8 %x to i16/i32  OR  sext i16 %x to i32 (exact for i8 and i8*i8 values)
            m_sext = re.match(rf"^sext\s+i(8|16)\s+({_SSA})\s+to\s+i(16|32)\s*$", rhs)
            if m_sext:
                width, src, target = m_sext.groups()
                if width == "8":
                    if src not in loaded_i8:
                        raise ValueError(f"Unproven i8 source: {stmt}")
                    if target == "16":
                        widened_i8.add(dst)
                elif target != "32" or (src not in widened_i8 and src not in exact_i16_products):
                    raise ValueError(f"Unproven sext i16: {stmt}")
                types[dst] = ("i", int(target))
                env[dst] = eval_val(src, width=int(width))
                continue

            # call [tail] <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32> %acc, <16 x i8> %a, <16 x i8> %b)
            m_sdot4 = re.match(
                r"^(?:tail\s+)?call\s+(?:noundef\s+)?<4\s*x\s*i32>\s+@llvm\.aarch64\.neon\.sdot\.v4i32\.v16i8\("
                r"<4\s*x\s*i32>\s+(?:noundef\s+)?([^,]+),\s*"
                r"<16\s*x\s*i8>\s+(?:noundef\s+)?([^,]+),\s*"
                r"<16\s*x\s*i8>\s+(?:noundef\s+)?([^)]+)\)$",
                rhs,
            )
            if m_sdot4:
                acc_v = eval_val(m_sdot4.group(1), lanes=4)
                va_v = eval_val(m_sdot4.group(2), lanes=16, width=8)
                vb_v = eval_val(m_sdot4.group(3), lanes=16, width=8)
                if not (isinstance(acc_v, list) and isinstance(va_v, list) and isinstance(vb_v, list)):
                    raise ValueError(f"Type mismatch in sdot.v4i32: {stmt}")
                types[dst] = ("v", 4, 32)
                env[dst] = _sdot_v4i32(acc_v, va_v, vb_v)
                sdot_count += 1
                continue

            # call [tail] <2 x i32> @llvm.aarch64.neon.sdot.v2i32.v8i8(...)
            m_sdot2 = re.match(
                r"^(?:tail\s+)?call\s+(?:noundef\s+)?<2\s*x\s*i32>\s+@llvm\.aarch64\.neon\.sdot\.v2i32\.v8i8\("
                r"<2\s*x\s*i32>\s+(?:noundef\s+)?([^,]+),\s*"
                r"<8\s*x\s*i8>\s+(?:noundef\s+)?([^,]+),\s*"
                r"<8\s*x\s*i8>\s+(?:noundef\s+)?([^)]+)\)$",
                rhs,
            )
            if m_sdot2:
                acc_v = eval_val(m_sdot2.group(1), lanes=2)
                va_v = eval_val(m_sdot2.group(2), lanes=8, width=8)
                vb_v = eval_val(m_sdot2.group(3), lanes=8, width=8)
                if not (isinstance(acc_v, list) and isinstance(va_v, list) and isinstance(vb_v, list)):
                    raise ValueError(f"Type mismatch in sdot.v2i32: {stmt}")
                types[dst] = ("v", 2, 32)
                env[dst] = _sdot_v2i32(acc_v, va_v, vb_v)
                sdot_count += 1
                continue

            # Reject flagged adds: ring equality does not exclude poison.
            m_vadd = re.match(
                r"^add\s+<(\d+)\s*x\s*i32>\s+([^,]+),\s*([^,]+)\s*$",
                rhs,
            )
            if m_vadd:
                lanes = int(m_vadd.group(1))
                vx = eval_val(m_vadd.group(2), lanes=lanes)
                vy = eval_val(m_vadd.group(3), lanes=lanes)
                if not (isinstance(vx, list) and isinstance(vy, list)):
                    raise ValueError(f"Type mismatch in vector add: {stmt}")
                types[dst] = ("v", lanes, 32)
                env[dst] = _vaddq_s32(vx, vy)
                continue

            # add i32 %x, %y
            m_sadd = re.match(r"^add\s+i32\s+([^,]+),\s*([^,]+)\s*$", rhs)
            if m_sadd:
                vx = eval_val(m_sadd.group(1))
                vy = eval_val(m_sadd.group(2))
                if not (isinstance(vx, Poly32) and isinstance(vy, Poly32)):
                    raise ValueError(f"Type mismatch in scalar add: {stmt}")
                types[dst] = ("i", 32)
                env[dst] = vx + vy
                continue

            # mul [nsw] i16|i32 %x, %y
            m_smul = re.match(r"^mul\s+(nsw\s+)?i(16|32)\s+([^,]+),\s*([^,]+)\s*$", rhs)
            if m_smul:
                nsw, width, x, y = m_smul.groups()
                if nsw and width != "16":
                    raise ValueError(f"Unproven signed multiply: {stmt}")
                if width == "16":
                    # Only signed byte products are exact in [-16256, 16384].
                    if x.strip() not in widened_i8 or y.strip() not in widened_i8:
                        raise ValueError(f"Potentially wrapping mul i16: {stmt}")
                    exact_i16_products.add(dst)
                vx = eval_val(x, width=int(width))
                vy = eval_val(y, width=int(width))
                if not (isinstance(vx, Poly32) and isinstance(vy, Poly32)):
                    raise ValueError(f"Type mismatch in scalar mul: {stmt}")
                types[dst] = ("i", int(width))
                env[dst] = vx * vy
                continue

            # call [tail] i32 @llvm.vector.reduce.add.v4i32 / @llvm.aarch64.neon.saddv.i32.v4i32(<4 x i32> %x)
            m_red = re.match(
                r"^(?:tail\s+)?call\s+(?:noundef\s+)?i32\s+"
                r"@llvm\.(?:vector\.reduce\.add\.v([1-9]\d*)i32|aarch64\.neon\.saddv\.i32\.v(4)i32)\("
                r"<(\d+)\s*x\s*i32>\s+(?:noundef\s+)?([^)]+)\)$",
                rhs,
            )
            if m_red:
                lanes = int(m_red.group(1) or m_red.group(2))
                if int(m_red.group(3)) != lanes:
                    raise ValueError(f"Reduction lane mismatch: {stmt}")
                vx = eval_val(m_red.group(4), lanes=lanes)
                if not isinstance(vx, list):
                    raise ValueError(f"Type mismatch in reduce.add: {stmt}")
                types[dst] = ("i", 32)
                env[dst] = _vaddvq_s32(vx)
                continue

            # extractelement <4 x i32> %v, i64 <idx>
            m_ext = re.match(
                r"^extractelement\s+<(\d+)\s*x\s*i32>\s+([^,]+),\s*i(?:32|64)\s+(\d+)\s*$",
                rhs,
            )
            if m_ext:
                vx = eval_val(m_ext.group(2), lanes=int(m_ext.group(1)))
                idx = int(m_ext.group(3))
                if not isinstance(vx, list) or idx >= len(vx):
                    raise ValueError(f"Bad extractelement: {stmt}")
                types[dst] = ("i", 32)
                env[dst] = vx[idx]
                continue

            raise ValueError(f"Unmodeled LLVM IR instruction: {stmt}")

    except ValueError as e:
        return DotVerifyResult(
            verified=False,
            status="UNSUPPORTED_IR",
            n_elems=n_elems,
            ways=sdot_count,
            input_bits_proved=0,
            monomials_checked=0,
            widening_lemma_proved=False,
            ir_verified=False,
            detail=str(e),
        )

    if ret_poly is None:
        return DotVerifyResult(
            verified=False,
            status="UNSUPPORTED_IR",
            n_elems=n_elems,
            ways=sdot_count,
            input_bits_proved=0,
            monomials_checked=0,
            widening_lemma_proved=False,
            ir_verified=False,
            detail="No `ret i32` found in function",
        )

    widening_ok = verify_i8_mul_widening_lemma(signed=True)
    if not widening_ok:
        return DotVerifyResult(False, "UNSUPPORTED_IR", n_elems, sdot_count, 0, 0, False, False,
                               "Exhaustive i8 widening lemma failed")
    ref = _dot_ref_poly(n_elems)
    witness = ret_poly.diff_witness(ref)
    if witness is not None:
        # Only multilinear coefficient differences imply distinct functions on {0,1}^n.
        if any(len(set(term)) != len(term) for term in ret_poly.terms):
            return DotVerifyResult(False, "UNSUPPORTED_IR", n_elems, sdot_count, 0, 0, True, False,
                                   "Non-multilinear polynomial mismatch")
        return DotVerifyResult(
            verified=False,
            status="REFUTED_RING",
            n_elems=n_elems,
            ways=sdot_count,
            input_bits_proved=0,
            monomials_checked=len(ref.terms),
            widening_lemma_proved=widening_ok,
            ir_verified=True,
            detail=f"Compiled LLVM IR polynomial mismatch: {witness}",
        )

    return DotVerifyResult(
        verified=True,
        status="VERIFIED_RING",
        n_elems=n_elems,
        ways=sdot_count,
        input_bits_proved=16 * n_elems,
        monomials_checked=len(ref.terms),
        widening_lemma_proved=widening_ok,
        ir_verified=True,
        detail=(
            f"Compiled LLVM IR @{fn_name} ({sdot_count} sdot ops) proved bit-exact over all "
            f"2^{16 * n_elems} inputs via Z/2^32Z polynomial normal form"
        ),
    )


def emit_q8_0_sdot_4way_c(fn_name: str = "q8_0_dot_sdot_4way") -> str:
    """Emit proved 4-way parallel ARM64 vdotq_s32 Q8_0 int8 dot product C implementation."""
    validate_c_identifier(fn_name, "fn_name")
    return f"""/* Auto-generated by pulse-superopt (model-proved via Z/2^32Z polynomial normal form).
 * 4-way independent ARMv8.2-A NEON SDOT (`vdotq_s32`) dot product (64 bytes/iter).
 */
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

int32_t {fn_name}(const int8_t *a, const int8_t *b, size_t n) {{
    int32x4_t s0 = vdupq_n_s32(0);
    int32x4_t s1 = vdupq_n_s32(0);
    int32x4_t s2 = vdupq_n_s32(0);
    int32x4_t s3 = vdupq_n_s32(0);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {{
        int8x16_t a0 = vld1q_s8(a + i);
        int8x16_t b0 = vld1q_s8(b + i);
        int8x16_t a1 = vld1q_s8(a + i + 16);
        int8x16_t b1 = vld1q_s8(b + i + 16);
        int8x16_t a2 = vld1q_s8(a + i + 32);
        int8x16_t b2 = vld1q_s8(b + i + 32);
        int8x16_t a3 = vld1q_s8(a + i + 48);
        int8x16_t b3 = vld1q_s8(b + i + 48);
        s0 = vdotq_s32(s0, a0, b0);
        s1 = vdotq_s32(s1, a1, b1);
        s2 = vdotq_s32(s2, a2, b2);
        s3 = vdotq_s32(s3, a3, b3);
    }}
    int32x4_t sum = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
    if (__builtin_expect(i < n, 0)) {{
        for (; i + 16 <= n; i += 16) {{
            sum = vdotq_s32(sum, vld1q_s8(a + i), vld1q_s8(b + i));
        }}
        uint32_t acc = (uint32_t)vaddvq_s32(sum);
        for (; i < n; i++) {{
            acc += (uint32_t)((int32_t)(int16_t)a[i] * (int32_t)(int16_t)b[i]);
        }}
        return (int32_t)acc;
    }}
    return vaddvq_s32(sum);
}}
"""


def verify_generic_dot_poly32(elem_bits: int, n_elems: int, *, k_ways: int = 4,
                              signed_a: bool = True, signed_b: bool = True) -> dict:
    """Variables denote already sign- or zero-extended operands in the ring."""
    if (any(type(x) is not int for x in (elem_bits, n_elems, k_ways))
            or type(signed_a) is not bool or type(signed_b) is not bool
            or elem_bits not in (8, 16) or k_ways not in (1, 2, 4)):
        raise ValueError("unsupported element width or accumulator count")
    block = 32 // elem_bits
    if n_elems <= 0 or n_elems % (block * k_ways):
        raise ValueError("expected a positive whole number of K-way blocks")
    # Disjoint chunks keep both normal forms within the Poly32 term bound.
    verified = True
    for start in range(0, n_elems, _MAX_TERMS):
        count = min(n_elems - start, _MAX_TERMS)
        acc = [Poly32.const(0) for _ in range(k_ways)]
        for base in range(0, count, block * k_ways):
            for way, lane in enumerate(acc):
                first = base + way * block
                for i in range(first, first + block):
                    product = Poly32.var(f"a{i}") * Poly32.var(f"b{i}")
                    for term, coefficient in product.terms.items():
                        lane.terms[term] = lane.terms.get(term, 0) + coefficient
        verified = verified and sum(acc, Poly32.const(0)) == _dot_ref_poly(count)
    return {"verified": verified, "proof_scope": "z_mod_2_32_ring_identity_model_only",
            "assumptions": ["Z/2^32Z ring identity only. Generated C instruction selection, sign extension and tail handling require separate verification."],
            "elem_bits": elem_bits, "n_elems": n_elems, "k_ways": k_ways,
            "signed_a": signed_a, "signed_b": signed_b}


def _dot_step(arch: str, elem_bits: int) -> int:
    if arch == "x86_avx512_vnni":
        return 64
    return 8 if arch.startswith("arm") and elem_bits == 16 else 16


def emit_generic_dot_c(elem_bits: int, *, k_ways: int = 4, arch: str = "arm64_sdot",
                       fn_name: str = "pulse_opt_dot") -> str:
    """Emit a wrapping dot product. VNNI takes unsigned bytes on the left."""
    validate_c_identifier(fn_name, "fn_name")
    if k_ways not in (1, 2, 4) or arch not in ("arm64_sdot", "arm64_i8mm", "x86_avx2_i16", "x86_avx512_vnni"):
        raise ValueError("unsupported architecture or accumulator count")
    if not (arch == "arm64_sdot" and elem_bits == 16) and elem_bits != (16 if arch == "x86_avx2_i16" else 8):
        raise ValueError("element width incompatible with architecture")
    arm = arch.startswith("arm")
    vnni = arch == "x86_avx512_vnni"
    header = "arm_neon.h" if arm else "immintrin.h"
    left = "uint8_t" if vnni else f"int{elem_bits}_t"
    step = _dot_step(arch, elem_bits)
    if arm:
        vector, zero = "int32x4_t", "vdupq_n_s32(0)"
        intrinsic = "vmmlaq_s32" if arch == "arm64_i8mm" else "vdotq_s32"
        update = intrinsic + "(s[j], vld1q_s8(a + i), vld1q_s8(b + i))"
        # SMMLA computes a 2x2 matrix. Only its diagonal pairs matching halves.
        reduce = ("(uint32_t)vgetq_lane_s32(s[j], 0) + (uint32_t)vgetq_lane_s32(s[j], 3)"
                  if arch == "arm64_i8mm" else "vaddvq_u32(vreinterpretq_u32_s32(s[j]))")
        if elem_bits == 16:
            # SDOT accepts bytes only. Widen signed halfwords before adding.
            update = ("vmlal_high_s16(vmlal_s16(s[j], vld1_s16(a + i), vld1_s16(b + i)), "
                      "vld1q_s16(a + i), vld1q_s16(b + i))")
    elif vnni:
        vector, zero = "__m512i", "_mm512_setzero_si512()"
        update = "_mm512_dpbusd_epi32(s[j], _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i))"
        reduce = "(uint32_t)_mm512_reduce_add_epi32(s[j])"
    else:
        vector, zero = "__m256i", "_mm256_setzero_si256()"
        update = ("_mm256_add_epi32(s[j], _mm256_madd_epi16(_mm256_loadu_si256((const __m256i_u *)(a + i)), "
                  "_mm256_loadu_si256((const __m256i_u *)(b + i))))")
        reduce = " + ".join(f"(uint32_t)_mm256_extract_epi32(s[j], {i})" for i in range(8))
    return f"""#include <stdint.h>
#include <stddef.h>
#include <{header}>
uint32_t {fn_name}(const {left} *a, const int{elem_bits}_t *b, size_t n) {{
    {vector} s[{k_ways}];
    for (unsigned j = 0; j < {k_ways}; ++j) s[j] = {zero};
    size_t i = 0;
    while (n - i >= {step * k_ways}) {{
        for (unsigned j = 0; j < {k_ways}; ++j, i += {step})
            s[j] = {update};
    }}
    uint32_t total = 0;
    for (unsigned j = 0; j < {k_ways}; ++j) total += {reduce};
    for (; i < n; ++i) total += (uint32_t)a[i] * (uint32_t)b[i];
    return total;
}}
"""


def verify_generic_dot_c_execution(elem_bits: int, *, k_ways: int = 4, arch: str = "arm64_sdot",
                                   tc: Toolchain, lengths: tuple[int, ...] = (0, 1, 4, 15, 16, 17, 32, 64, 128, 131)) -> dict:
    """Compare native vector and tail paths with scalar modular arithmetic."""
    import platform
    from .gf2_verify import _compiled_boundary_oracle

    code = emit_generic_dot_c(elem_bits, k_ways=k_ways, arch=arch)
    flags = {"arm64_sdot": ["-march=armv8.2-a+dotprod"] if elem_bits == 8 else [],
             "arm64_i8mm": ["-march=armv8.6-a+i8mm"], "x86_avx2_i16": ["-mavx2"],
             "x86_avx512_vnni": ["-mavx512vnni"]}[arch]
    target = "aarch64" if arch.startswith("arm") else "x86_64"
    host = platform.machine().lower()
    if host in ("arm64", "amd64"):
        host = {"arm64": "aarch64", "amd64": "x86_64"}[host]
    if any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("expected nonnegative lengths")
    if host != target:
        return _compiled_boundary_oracle(tc, code, flags, "pulse_opt_dot", [], target + "-linux-gnu")

    vec_min = _dot_step(arch, elem_bits) * k_ways
    lengths = tuple(dict.fromkeys((*lengths, vec_min, vec_min + 1, vec_min + 3)))
    limit = 1 << (elem_bits - 1)
    lo, hi = (0, 255) if arch == "x86_avx512_vnni" else (-limit, limit - 1)

    def pack(values):
        return b"".join((x % (2 * limit)).to_bytes(elem_bits // 8, "little") for x in values).hex()

    cases = []
    for n in lengths:
        patterns = [([x] * n, [y] * n) for x in (lo, hi) for y in (-limit, limit - 1)]
        patterns.append(([lo + (i * 1031 + 17) % (2 * limit) for i in range(n)],
                         [((i * 719 + 7) % (2 * limit)) - limit for i in range(n)]))
        for a, b in patterns:
            cases.append((n, pack(a), pack(b), sum(x*y for x, y in zip(a, b)) & MASK32))
    return _compiled_boundary_oracle(tc, code, flags, "pulse_opt_dot", cases)
