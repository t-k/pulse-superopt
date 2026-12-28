"""Proof-grade straight-line x86-64 (Scalar + SSE2/AVX2/AVX-512) machine-code lifter for `verify-asm`.

Scope & TCB:
- Verifies straight-line System V AMD64 leaf kernels against a byte-class specification
  using Z3 QF_BV. The TCB comprises `llvm-objdump`, this lifter, the spec generator, and Z3.
- Strictly fail-closed on:
  * non-zero code relocations in `.text` / `__text`
  * non-contiguous instruction addresses or unparsed disassembly lines
  * callee-saved register clobbers (`rbx`, `rbp`, `r12`..`r15`)
  * reads of uninitialized registers, partial-register upper bits, or EFLAGS
  * out-of-bounds memory loads (only `[rdi + imm]` within `[0, width_bytes)` allowed)
- Exact architectural semantics modeled:
  * 32-bit GPR writes zero-extend to 64-bit; 8/16-bit writes preserve upper bits
  * Shift counts masked by 31 (32-bit) / 63 (64-bit)
  * `bsf`/`bsr` on zero input yield fresh unconstrained symbolic value (catches UB/undef!)
  * `tzcnt`/`lzcnt` yield width on zero input and record `bmi1`/`lzcnt` ISA requirement
  * `vzeroupper` explicitly zeroes bits `[511:128]` of `ZMM0..ZMM15` only (`ZMM16..ZMM31` preserved)
  * VEX/EVEX 128/256-bit vector writes zero upper bits `[511:128]` / `[511:256]`
  * `pshufb`/`vpshufb` operate strictly within independent 128-bit lanes
  * EVEX merge-mask `{kN}` and zero-mask `{kN}{z}` supported on byte vector operations
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .asm_verify import UnsupportedAsmInsn

# Leaf kernels must not clobber callee-saved GPRs or stack pointer `rsp`.
_X86_CALLEE_SAVED = frozenset({"rbx", "rbp", "rsp", "r12", "r13", "r14", "r15"})

# Map GPR alias -> (canonical_64_name, bit_width, is_high_byte)
_GPR_MAP: dict[str, tuple[str, int, bool]] = {}
for _base, _w32, _w16, _w8, _w8h in (
    ("rax", "eax", "ax", "al", "ah"),
    ("rbx", "ebx", "bx", "bl", "bh"),
    ("rcx", "ecx", "cx", "cl", "ch"),
    ("rdx", "edx", "dx", "dl", "dh"),
):
    _GPR_MAP[_base] = (_base, 64, False)
    _GPR_MAP[_w32] = (_base, 32, False)
    _GPR_MAP[_w16] = (_base, 16, False)
    _GPR_MAP[_w8] = (_base, 8, False)
    _GPR_MAP[_w8h] = (_base, 8, True)
for _base, _w32, _w16, _w8 in (
    ("rsi", "esi", "si", "sil"),
    ("rdi", "edi", "di", "dil"),
    ("rbp", "ebp", "bp", "bpl"),
    ("rsp", "esp", "sp", "spl"),
):
    _GPR_MAP[_base] = (_base, 64, False)
    _GPR_MAP[_w32] = (_base, 32, False)
    _GPR_MAP[_w16] = (_base, 16, False)
    _GPR_MAP[_w8] = (_base, 8, False)
for _i in range(8, 16):
    _b = f"r{_i}"
    _GPR_MAP[_b] = (_b, 64, False)
    _GPR_MAP[f"{_b}d"] = (_b, 32, False)
    _GPR_MAP[f"{_b}w"] = (_b, 16, False)
    _GPR_MAP[f"{_b}b"] = (_b, 8, False)

_VREG_RE = re.compile(r"^(xmm|ymm|zmm)([0-9]|[12][0-9]|3[01])$")
_KREG_RE = re.compile(r"^k([0-7])$")
_IMM_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|[0-9]+)$")
_MEM_RE = re.compile(
    r"^(?:(byte|word|dword|qword|xmmword|ymmword|zmmword)\s+ptr\s+)?\[([^\]]+)\]$",
    re.IGNORECASE,
)


def _bv(val: int, bits: int) -> str:
    return f"(_ bv{val & ((1 << bits) - 1)} {bits})"


def _parse_imm(tok: str) -> int | None:
    t = tok.strip()
    if not _IMM_RE.match(t):
        return None
    return int(t, 0)


def _vreg_info(tok: str) -> tuple[str, int] | None:
    m = _VREG_RE.match(tok.strip().lower())
    if not m:
        return None
    prefix, idx = m.group(1), int(m.group(2))
    width = 128 if prefix == "xmm" else (256 if prefix == "ymm" else 512)
    return (f"zmm{idx}", width)


def _kreg_info(tok: str) -> str | None:
    m = _KREG_RE.match(tok.strip().lower())
    return f"k{m.group(1)}" if m else None


def _split_x86_ops(rest: str) -> list[str]:
    ops: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in rest:
        if ch in "[{":
            depth += 1
            cur.append(ch)
        elif ch in "]}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            ops.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        ops.append("".join(cur).strip())
    return ops


def _extract_evex_mask(dst_op: str) -> tuple[str, str | None, bool]:
    """Parse `xmm0 {k1}{z}` -> (`xmm0`, `k1`, True)."""
    m = re.match(r"^([a-zA-Z0-9]+)\s*\{(k[1-7])\}(?:\{(z)\})?$", dst_op.strip())
    if not m:
        return dst_op.strip(), None, False
    return m.group(1), m.group(2).lower(), bool(m.group(3))


def _is_code_section(section: str) -> bool:
    return section in (".text", "__text", "__TEXT,__text") or section.startswith(".text.")


def extract_strict_x86_64_disasm(objdump: Path, obj_path: Path, sym_name: str) -> tuple[list[str], str]:
    """Proof-grade strict x86-64 disassembly extractor for a single symbol.

    Enforces:
    - Zero unresolved relocations in `.text` / `__text`.
    - Format-exact symbol name via magic bytes (ELF64 vs Mach-O64).
    - Strict variable-length instruction contiguity (`addr == prev_addr + prev_len`).
    - Zero unparsed lines inside the symbol body.
    """
    rel = subprocess.run([str(objdump), "-r", str(obj_path)], capture_output=True, text=True, check=False)
    if rel.returncode != 0:
        raise UnsupportedAsmInsn(f"failed to inspect relocations in {obj_path}: {rel.stderr.strip()[:200]}")
    in_code_sec = False
    for rline in rel.stdout.splitlines():
        rs = rline.strip()
        m_sec = re.fullmatch(r"RELOCATION RECORDS FOR \[(.+)\]:", rs)
        if m_sec:
            sec = m_sec.group(1)
            in_code_sec = _is_code_section(sec)
            continue
        if rs.startswith("RELOCATION RECORDS FOR"):
            raise UnsupportedAsmInsn(f"malformed relocation header: {rs}")
        if in_code_sec and re.match(r"^[0-9a-fA-F]+\s+[A-Z0-9_]+\s+", rs):
            raise UnsupportedAsmInsn(f"unresolved x86-64 code relocation in {obj_path.name}: {rs}")

    magic = obj_path.read_bytes()[:4]
    if magic == b"\x7fELF":
        target_sym = sym_name
    elif magic in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"):
        target_sym = f"_{sym_name}"
    else:
        raise UnsupportedAsmInsn(f"unsupported object file magic {magic.hex()!r} for {obj_path.name}")

    res = subprocess.run(
        [str(objdump), "-d", "--x86-asm-syntax=intel", f"--disassemble-symbols={target_sym}", str(obj_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or f"<{target_sym}>:" not in res.stdout:
        raise UnsupportedAsmInsn(f"x86-64 symbol {target_sym!r} not found in {obj_path.name}")

    sym_hdr_pat = re.compile(rf"^([0-9a-fA-F]+)\s+<{re.escape(target_sym)}>:")
    any_sym_pat = re.compile(r"^[0-9a-fA-F]+\s+<[^>]+>:")
    # Example: "       0: 48 8b 4f 08                  \tmov\trcx, qword ptr [rdi + 0x8]"
    insn_pat = re.compile(r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$")

    in_sym = False
    sym_start_addr: int | None = None
    expected_addr: int | None = None
    disasm: list[str] = []
    raw_bytes = bytearray()

    section = ""
    for line in res.stdout.splitlines():
        if line.startswith("Disassembly of section "):
            if in_sym:
                break
            section = line.removeprefix("Disassembly of section ").removesuffix(":")
            continue
        m_hdr = sym_hdr_pat.match(line)
        if m_hdr:
            if not _is_code_section(section):
                raise UnsupportedAsmInsn(f"Unsupported section {section!r} for {target_sym!r}")
            if in_sym:
                raise UnsupportedAsmInsn(f"duplicate symbol header for {target_sym!r}")
            in_sym = True
            sym_start_addr = int(m_hdr.group(1), 16)
            continue
        if not in_sym:
            continue
        if any_sym_pat.match(line):
            break
        stripped = line.strip()
        if not stripped:
            if disasm:
                break
            continue
        m = insn_pat.match(line)
        if not m:
            raise UnsupportedAsmInsn(f"unparsed x86-64 disassembly line in {target_sym!r}: {stripped}")
        addr = int(m.group(1), 16)
        bhex = m.group(2).strip().split()
        insn_bytes = bytes(int(b, 16) for b in bhex)
        body = m.group(3).split("#", 1)[0].split(";", 1)[0].strip()
        body_norm = re.sub(r"\s+", " ", body)

        if expected_addr is None:
            if sym_start_addr is not None and addr != sym_start_addr:
                raise UnsupportedAsmInsn(
                    f"first x86-64 insn addr 0x{addr:x} != symbol start 0x{sym_start_addr:x} in {target_sym!r}"
                )
        elif addr != expected_addr:
            raise UnsupportedAsmInsn(
                f"non-contiguous x86-64 insn addr in {target_sym!r}: expected 0x{expected_addr:x}, got 0x{addr:x}"
            )
        expected_addr = addr + len(insn_bytes)
        raw_bytes.extend(insn_bytes)
        if body_norm:
            disasm.append(body_norm)

    if not disasm:
        raise UnsupportedAsmInsn(f"empty x86-64 symbol body for {target_sym!r}")
    return disasm, hashlib.sha256(bytes(raw_bytes)).hexdigest()


@dataclass
class X86LiftOutput:
    defs: list[str]
    ret_eax: str
    required_isa_features: list[str]


def lift_x86_64_to_smt2(disasm: list[str] | tuple[str, ...], width_bytes: int) -> X86LiftOutput:
    """Symbolically lift straight-line Intel-syntax x86-64 instructions to QF_BV SMT-LIB2."""
    defs: list[str] = []
    # Track 64-bit GPR expressions; `known_bits[reg]` tracks how many low bits are initialized (0/8/16/64).
    gprs: dict[str, str] = {}
    gpr_known: dict[str, int] = {}
    ptr_off: dict[str, int] = {"rdi": 0}
    # Vector registers stored as 512-bit bitvectors (`zmm0..zmm31`);
    # `vreg_known[zname]` tracks how many low bits (128/256/512) are initialized.
    vregs: dict[str, str] = {}
    vreg_known: dict[str, int] = {}
    # AVX-512 opmask registers `k0..k7` stored as 64-bit bitvectors.
    kregs: dict[str, str] = {}
    # EFLAGS: individual flags may be None when architecturally undefined (fail-closed on read!)
    flags: dict[str, str | None] | None = None
    isa_features: set[str] = set()
    tmp_id = 0

    def fresh(prefix: str, sort: str, expr: str) -> str:
        nonlocal tmp_id
        name = f"x_{prefix}_{tmp_id}"
        tmp_id += 1
        defs.append(f"(define-fun {name} () {sort} {expr})")
        return name

    def fresh_undef(prefix: str, bits: int) -> str:
        nonlocal tmp_id
        name = f"undef_{prefix}_{tmp_id}"
        tmp_id += 1
        defs.append(f"(declare-const {name} (_ BitVec {bits}))")
        return name

    def load_le_bytes(offset: int, nbytes: int) -> str:
        if offset < 0 or offset + nbytes > width_bytes:
            raise UnsupportedAsmInsn(
                f"out-of-bounds x86-64 memory load [{offset}..{offset + nbytes}) for width {width_bytes}"
            )
        if nbytes == 1:
            return f"b{offset}"
        parts = [f"b{offset + i}" for i in range(nbytes - 1, -1, -1)]
        expr = parts[0]
        for p in parts[1:]:
            expr = f"(concat {expr} {p})"
        return fresh(f"ld{nbytes}", f"(_ BitVec {nbytes * 8})", expr)

    def parse_mem_load(op: str, default_bytes: int) -> str:
        m = _MEM_RE.match(op.strip())
        if not m:
            raise UnsupportedAsmInsn(f"invalid memory operand: {op!r}")
        sz_kw = (m.group(1) or "").lower()
        sz_map = {
            "": default_bytes,
            "byte": 1,
            "word": 2,
            "dword": 4,
            "qword": 8,
            "xmmword": 16,
            "ymmword": 32,
            "zmmword": 64,
        }
        nbytes = sz_map[sz_kw]
        inner = m.group(2).strip().lower()
        # Support `[reg]`, `[reg + imm]`, `[reg - imm]`
        m_addr = re.match(r"^([a-z0-9]+)(?:\s*([+-])\s*(0x[0-9a-fA-F]+|[0-9]+))?$", inner)
        if not m_addr:
            raise UnsupportedAsmInsn(f"unsupported x86-64 addressing mode: [{inner}]")
        base_reg = m_addr.group(1)
        if base_reg not in ptr_off:
            raise UnsupportedAsmInsn(f"memory load from non-input-pointer base {base_reg!r}: [{inner}]")
        off = ptr_off[base_reg]
        if m_addr.group(2) is not None:
            disp = int(m_addr.group(3), 0)
            off = off + disp if m_addr.group(2) == "+" else off - disp
        return load_le_bytes(off, nbytes)

    def read_gpr(tok: str) -> tuple[str, int]:
        key = tok.strip().lower()
        if key not in _GPR_MAP:
            raise UnsupportedAsmInsn(f"unknown GPR: {tok!r}")
        base, bits, is_hi = _GPR_MAP[key]
        if base not in gprs:
            raise UnsupportedAsmInsn(f"read of uninitialized GPR {tok!r} ({base})")
        known = gpr_known.get(base, 0)
        need = 16 if is_hi else bits
        if known < need:
            raise UnsupportedAsmInsn(
                f"read of partially uninitialized GPR {tok!r} (only {known} low bits initialized, need {need})"
            )
        v64 = gprs[base]
        if is_hi:
            return f"((_ extract 15 8) {v64})", 8
        if bits == 64:
            return v64, 64
        return f"((_ extract {bits - 1} 0) {v64})", bits

    def write_gpr(tok: str, expr: str, expr_bits: int) -> None:
        key = tok.strip().lower()
        if key not in _GPR_MAP:
            raise UnsupportedAsmInsn(f"unknown destination GPR: {tok!r}")
        base, bits, is_hi = _GPR_MAP[key]
        if base in _X86_CALLEE_SAVED:
            raise UnsupportedAsmInsn(f"leaf kernel clobbers callee-saved register {base}")
        if bits != expr_bits:
            raise UnsupportedAsmInsn(f"width mismatch writing {expr_bits}-bit value to {tok!r} ({bits}-bit)")
        ptr_off.pop(base, None)
        if bits == 64:
            gprs[base] = fresh(base, "(_ BitVec 64)", expr)
            gpr_known[base] = 64
        elif bits == 32:
            # Architectural x86-64 rule: 32-bit write zero-extends to 64-bit
            gprs[base] = fresh(base, "(_ BitVec 64)", f"(concat (_ bv0 32) {expr})")
            gpr_known[base] = 64
        elif bits == 16:
            prev = gprs.get(base, _bv(0, 64))
            gprs[base] = fresh(base, "(_ BitVec 64)", f"(concat ((_ extract 63 16) {prev}) {expr})")
            gpr_known[base] = max(gpr_known.get(base, 0), 16)
        elif bits == 8 and not is_hi:
            prev = gprs.get(base, _bv(0, 64))
            gprs[base] = fresh(base, "(_ BitVec 64)", f"(concat ((_ extract 63 8) {prev}) {expr})")
            gpr_known[base] = max(gpr_known.get(base, 0), 8)
        else:
            prev = gprs.get(base, _bv(0, 64))
            gprs[base] = fresh(
                base,
                "(_ BitVec 64)",
                f"(concat ((_ extract 63 16) {prev}) (concat {expr} ((_ extract 7 0) {prev})))",
            )
            if gpr_known.get(base, 0) >= 8:
                gpr_known[base] = max(gpr_known[base], 16)

    def read_src_gpr_or_imm_or_mem(op: str, bits: int) -> str:
        s = op.strip()
        imm = _parse_imm(s)
        if imm is not None:
            return _bv(imm, bits)
        if _MEM_RE.match(s):
            return parse_mem_load(s, bits // 8)
        val, w = read_gpr(s)
        if w != bits:
            raise UnsupportedAsmInsn(f"operand width mismatch: expected {bits}, got {w} ({op!r})")
        return val

    def read_vreg(tok: str) -> tuple[str, int]:
        info = _vreg_info(tok)
        if info is None:
            raise UnsupportedAsmInsn(f"unknown vector register: {tok!r}")
        zname, bits = info
        if zname not in vregs:
            raise UnsupportedAsmInsn(f"read of uninitialized vector register {tok!r}")
        known = vreg_known.get(zname, 0)
        if known < bits:
            raise UnsupportedAsmInsn(
                f"read of partially uninitialized vector register {tok!r} (only low {known}b initialized, need {bits}b)"
            )
        v512 = vregs[zname]
        if bits == 512:
            return v512, 512
        return f"((_ extract {bits - 1} 0) {v512})", bits

    def write_vreg(
        tok: str,
        expr: str,
        bits: int,
        *,
        zero_upper: bool,
        mask_k: str | None = None,
        zero_mask: bool = False,
        elem_bits: int = 8,
    ) -> None:
        info = _vreg_info(tok)
        if info is None:
            raise UnsupportedAsmInsn(f"unknown destination vector register: {tok!r}")
        zname, dst_bits = info
        if dst_bits != bits:
            raise UnsupportedAsmInsn(f"vector width mismatch writing {bits}b into {tok!r} ({dst_bits}b)")
        final_expr = expr
        if mask_k is not None:
            if elem_bits not in (8, 32, 64) or (bits % elem_bits) != 0:
                raise UnsupportedAsmInsn(f"unsupported EVEX mask element granularity {elem_bits}b for {bits}b vector")
            if bits < 512:
                isa_features.add("avx512vl")
            if mask_k not in kregs:
                raise UnsupportedAsmInsn(f"uninitialized EVEX opmask register {mask_k!r}")
            kv = kregs[mask_k]
            n_lanes = bits // elem_bits
            if not zero_mask and vreg_known.get(zname, 0) < bits:
                raise UnsupportedAsmInsn(f"EVEX merge-mask {{{mask_k}}} on uninitialized vector {tok!r}")
            old_v = vregs[zname] if (not zero_mask) else _bv(0, 512)
            lanes: list[str] = []
            for i in range(n_lanes - 1, -1, -1):
                bit_i = f"((_ extract {i} {i}) {kv})"
                hi_b = elem_bits * i + elem_bits - 1
                lo_b = elem_bits * i
                new_e = f"((_ extract {hi_b} {lo_b}) {expr})"
                old_e = _bv(0, elem_bits) if zero_mask else f"((_ extract {hi_b} {lo_b}) {old_v})"
                lanes.append(f"(ite (= {bit_i} #b1) {new_e} {old_e})")
            acc = lanes[0]
            for lb in lanes[1:]:
                acc = f"(concat {acc} {lb})"
            final_expr = fresh("evexm", f"(_ BitVec {bits})", acc)

        if bits == 512:
            vregs[zname] = fresh(zname, "(_ BitVec 512)", final_expr)
            vreg_known[zname] = 512
        elif zero_upper:
            vregs[zname] = fresh(zname, "(_ BitVec 512)", f"(concat (_ bv0 {512 - bits}) {final_expr})")
            vreg_known[zname] = 512
        else:
            # Legacy SSE write preserves upper bits; if upper bits were uninitialized, keep vreg_known at 128!
            prev = vregs.get(zname, _bv(0, 512))
            vregs[zname] = fresh(
                zname,
                "(_ BitVec 512)",
                f"(concat ((_ extract 511 {bits}) {prev}) {final_expr})",
            )
            vreg_known[zname] = max(vreg_known.get(zname, 0), bits)

    def read_v_src(op: str, bits: int) -> str:
        if _MEM_RE.match(op.strip()):
            return parse_mem_load(op, bits // 8)
        v, w = read_vreg(op)
        if w != bits:
            raise UnsupportedAsmInsn(f"vector source width mismatch: expected {bits}, got {w} ({op!r})")
        return v

    def set_logic_flags(res: str, bits: int) -> None:
        nonlocal flags
        flags = {
            "zf": f"(= {res} {_bv(0, bits)})",
            "sf": f"(= ((_ extract {bits - 1} {bits - 1}) {res}) #b1)",
            "cf": "false",
            "of": "false",
        }

    def set_sub_flags(a: str, b: str, res: str, bits: int) -> None:
        nonlocal flags
        sa = f"((_ extract {bits - 1} {bits - 1}) {a})"
        sb = f"((_ extract {bits - 1} {bits - 1}) {b})"
        sr = f"((_ extract {bits - 1} {bits - 1}) {res})"
        flags = {
            "zf": f"(= {res} {_bv(0, bits)})",
            "sf": f"(= {sr} #b1)",
            "cf": f"(bvult {a} {b})",
            "of": f"(and (not (= {sa} {sb})) (not (= {sr} {sa})))",
        }

    def eval_cc(cc: str) -> str:
        if flags is None:
            raise UnsupportedAsmInsn(f"condition code {cc!r} read with uninitialized EFLAGS")

        def req_flag(name: str) -> str:
            v = flags.get(name) if flags is not None else None
            if v is None:
                raise UnsupportedAsmInsn(f"condition code {cc!r} reads undefined EFLAGS.{name.upper()}")
            return v

        c = cc.lower()
        if c in ("e", "z"):
            return req_flag("zf")
        if c in ("ne", "nz"):
            return f"(not {req_flag('zf')})"
        if c in ("b", "c", "nae"):
            return req_flag("cf")
        if c in ("ae", "nb", "nc"):
            return f"(not {req_flag('cf')})"
        if c in ("be", "na"):
            return f"(or {req_flag('cf')} {req_flag('zf')})"
        if c in ("a", "nbe"):
            return f"(and (not {req_flag('cf')}) (not {req_flag('zf')}))"
        if c in ("l", "nge"):
            return f"(not (= {req_flag('sf')} {req_flag('of')}))"
        if c in ("ge", "nl"):
            return f"(= {req_flag('sf')} {req_flag('of')})"
        if c in ("le", "ng"):
            return f"(or {req_flag('zf')} (not (= {req_flag('sf')} {req_flag('of')})))"
        if c in ("g", "nle"):
            return f"(and (not {req_flag('zf')}) (= {req_flag('sf')} {req_flag('of')}))"
        raise UnsupportedAsmInsn(f"unsupported x86-64 condition code: {cc!r}")

    def smt_ctz(x: str, bits: int) -> str:
        expr = _bv(bits, bits)
        for i in range(bits - 1, -1, -1):
            expr = f"(ite (= ((_ extract {i} {i}) {x}) #b1) {_bv(i, bits)} {expr})"
        return fresh(f"ctz{bits}", f"(_ BitVec {bits})", expr)

    def smt_clz(x: str, bits: int) -> str:
        expr = _bv(bits, bits)
        for i in range(bits):
            expr = f"(ite (= ((_ extract {i} {i}) {x}) #b1) {_bv(bits - 1 - i, bits)} {expr})"
        return fresh(f"clz{bits}", f"(_ BitVec {bits})", expr)

    def smt_popcnt(x: str, bits: int) -> str:
        acc = f"(concat {_bv(0, bits - 1)} ((_ extract 0 0) {x}))"
        for i in range(1, bits):
            b = f"(concat {_bv(0, bits - 1)} ((_ extract {i} {i}) {x}))"
            acc = f"(bvadd {acc} {b})"
        return fresh(f"pop{bits}", f"(_ BitVec {bits})", acc)

    def smt_pshufb(src: str, ctrl: str, bits: int) -> str:
        """Exact 128-bit lane-independent pshufb/vpshufb semantics."""
        n_lanes = bits // 128
        lane_exprs: list[str] = []
        for lane in range(n_lanes - 1, -1, -1):
            base_bit = lane * 128
            out_bytes: list[str] = []
            for j in range(15, -1, -1):
                cb = f"((_ extract {base_bit + 8 * j + 7} {base_bit + 8 * j}) {ctrl})"
                idx4 = f"((_ extract 3 0) {cb})"
                sel = f"((_ extract {base_bit + 7} {base_bit}) {src})"
                for k in range(1, 16):
                    sb = f"((_ extract {base_bit + 8 * k + 7} {base_bit + 8 * k}) {src})"
                    sel = f"(ite (= {idx4} {_bv(k, 4)}) {sb} {sel})"
                out_bytes.append(f"(ite (= ((_ extract 7 7) {cb}) #b1) (_ bv0 8) {sel})")
            le = out_bytes[0]
            for b in out_bytes[1:]:
                le = f"(concat {le} {b})"
            lane_exprs.append(le)
        res = lane_exprs[0]
        for le in lane_exprs[1:]:
            res = f"(concat {res} {le})"
        return fresh("pshufb", f"(_ BitVec {bits})", res)

    def smt_byte_binop(a: str, b: str, bits: int, op: str) -> str:
        n = bits // 8
        lanes: list[str] = []
        for i in range(n - 1, -1, -1):
            ba = f"((_ extract {8 * i + 7} {8 * i}) {a})"
            bb = f"((_ extract {8 * i + 7} {8 * i}) {b})"
            if op == "cmpeq":
                lanes.append(f"(ite (= {ba} {bb}) (_ bv255 8) (_ bv0 8))")
            elif op == "cmpgt_s":
                lanes.append(f"(ite (bvsgt {ba} {bb}) (_ bv255 8) (_ bv0 8))")
            elif op == "maxu":
                lanes.append(f"(ite (bvugt {ba} {bb}) {ba} {bb})")
            elif op == "minu":
                lanes.append(f"(ite (bvult {ba} {bb}) {ba} {bb})")
            elif op == "add":
                lanes.append(f"(bvadd {ba} {bb})")
            elif op == "sub":
                lanes.append(f"(bvsub {ba} {bb})")
            else:
                raise UnsupportedAsmInsn(f"unsupported byte binop: {op}")
        acc = lanes[0]
        for lb in lanes[1:]:
            acc = f"(concat {acc} {lb})"
        return fresh(f"v{op}", f"(_ BitVec {bits})", acc)

    def smt_byte_cmpmask(a: str, b: str, bits: int, op: str) -> str:
        n = bits // 8
        mbits: list[str] = []
        for i in range(n - 1, -1, -1):
            ba = f"((_ extract {8 * i + 7} {8 * i}) {a})"
            bb = f"((_ extract {8 * i + 7} {8 * i}) {b})"
            if op == "eq":
                mbits.append(f"(ite (= {ba} {bb}) #b1 #b0)")
            elif op == "gt_s":
                mbits.append(f"(ite (bvsgt {ba} {bb}) #b1 #b0)")
            elif op == "lt_u":
                mbits.append(f"(ite (bvult {ba} {bb}) #b1 #b0)")
            else:
                raise UnsupportedAsmInsn(f"unsupported byte cmpmask op: {op}")
        acc = mbits[0]
        for mb in mbits[1:]:
            acc = f"(concat {acc} {mb})"
        if n < 64:
            acc = f"(concat (_ bv0 {64 - n}) {acc})"
        return fresh("kmask", "(_ BitVec 64)", acc)

    saw_ret = False
    frame_state = 0  # 0=no frame, 1=saw `push rbp`, 2=saw `mov rbp, rsp`, 3=saw `pop rbp`
    seen_body_insn = False
    for raw_line in disasm:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        mnem = parts[0].lower()
        ops = _split_x86_ops(parts[1]) if len(parts) > 1 else []

        if saw_ret:
            # Only alignment NOP padding is allowed after `ret`
            if mnem in ("nop", "endbr64"):
                continue
            raise UnsupportedAsmInsn(f"non-nop instruction after ret: {line}")

        if mnem in ("nop", "endbr64"):
            continue
        # Symmetric frame-pointer prologue/epilogue (e.g. Mach-O x86-64 default):
        # `push rbp; mov rbp, rsp; ...; pop rbp; ret`
        if not seen_body_insn and frame_state == 0 and mnem == "push" and len(ops) == 1 and ops[0].lower() == "rbp":
            frame_state = 1
            continue
        if not seen_body_insn and frame_state == 1 and mnem == "mov" and len(ops) == 2 and ops[0].lower() == "rbp" and ops[1].lower() == "rsp":
            frame_state = 2
            continue
        if frame_state in (1, 2) and mnem == "pop" and len(ops) == 1 and ops[0].lower() == "rbp":
            frame_state = 3
            continue
        if mnem == "ret":
            if ops:
                raise UnsupportedAsmInsn(f"ret with immediate stack pop is not supported: {line}")
            if frame_state in (1, 2):
                raise UnsupportedAsmInsn("unbalanced frame pointer: `push rbp` without matching `pop rbp` before `ret`")
            saw_ret = True
            continue
        if frame_state == 3:
            raise UnsupportedAsmInsn(f"instruction after `pop rbp` before `ret`: {line}")
        seen_body_insn = True

        # --- Exact `vzeroupper`: zeroes upper [511:128] of ZMM0..ZMM15 ONLY (ZMM16..ZMM31 preserved) ---
        if mnem == "vzeroupper":
            isa_features.add("avx")
            for idx in range(16):
                zn = f"zmm{idx}"
                if zn in vregs:
                    vregs[zn] = fresh(
                        f"{zn}_zup",
                        "(_ BitVec 512)",
                        f"(concat (_ bv0 384) ((_ extract 127 0) {vregs[zn]}))",
                    )
                    vreg_known[zn] = 512
            continue

        # --- Scalar data movement & arithmetic ---
        if mnem in ("mov", "movabs") and len(ops) == 2:
            dst, src = ops[0].lower(), ops[1]
            if dst not in _GPR_MAP:
                raise UnsupportedAsmInsn(f"unsupported mov dst: {line}")
            _, dbits, _ = _GPR_MAP[dst]
            if dbits == 64 and src.lower() in ptr_off:
                d_base = _GPR_MAP[dst][0]
                if d_base in _X86_CALLEE_SAVED:
                    raise UnsupportedAsmInsn(f"callee-saved register clobber: {d_base}")
                # Pointer state and integer state are mutually exclusive!
                gprs.pop(d_base, None)
                gpr_known.pop(d_base, None)
                ptr_off[d_base] = ptr_off[src.lower()]
                continue
            val = read_src_gpr_or_imm_or_mem(src, dbits)
            write_gpr(dst, val, dbits)
            continue

        if mnem in ("movzx", "movsx", "movsxd") and len(ops) == 2:
            dst, src = ops[0].lower(), ops[1]
            if dst not in _GPR_MAP:
                raise UnsupportedAsmInsn(f"unsupported {mnem} dst: {line}")
            _, dbits, _ = _GPR_MAP[dst]
            if _MEM_RE.match(src.strip()):
                m = _MEM_RE.match(src.strip())
                assert m is not None
                sz_kw = (m.group(1) or "").lower()
                sbytes = {"byte": 1, "word": 2, "dword": 4}.get(sz_kw, 0)
                if sbytes == 0:
                    raise UnsupportedAsmInsn(f"ambiguous memory width in {line}")
                sbits = sbytes * 8
                sval = parse_mem_load(src, sbytes)
            else:
                sval, sbits = read_gpr(src)
            if dbits <= sbits:
                raise UnsupportedAsmInsn(f"invalid extension {sbits}->{dbits} in {line}")
            ext = (
                f"((_ zero_extend {dbits - sbits}) {sval})"
                if mnem == "movzx"
                else f"((_ sign_extend {dbits - sbits}) {sval})"
            )
            write_gpr(dst, fresh(mnem, f"(_ BitVec {dbits})", ext), dbits)
            continue

        if mnem == "lea" and len(ops) == 2:
            dst, src = ops[0].lower(), ops[1].strip()
            if dst not in _GPR_MAP:
                raise UnsupportedAsmInsn(f"unsupported lea dst: {line}")
            d_base, dbits, _ = _GPR_MAP[dst]
            m = _MEM_RE.match(src)
            if not m:
                raise UnsupportedAsmInsn(f"unsupported lea operand: {line}")
            inner = m.group(2).strip().lower()
            # Pointer offset lea: `lea rcx, [rdi + 0x10]`
            m_ptr = re.match(r"^([a-z0-9]+)\s*([+-])\s*(0x[0-9a-fA-F]+|[0-9]+)$", inner)
            if m_ptr and dbits == 64 and m_ptr.group(1) in ptr_off:
                if d_base in _X86_CALLEE_SAVED:
                    raise UnsupportedAsmInsn(f"callee-saved register clobber: {d_base}")
                gprs.pop(d_base, None)
                gpr_known.pop(d_base, None)
                disp = int(m_ptr.group(3), 0)
                ptr_off[d_base] = ptr_off[m_ptr.group(1)] + (disp if m_ptr.group(2) == "+" else -disp)
                continue
            # Integer arithmetic lea: `[reg + imm]` or `[reg1 + reg2]`
            if m_ptr and m_ptr.group(1) in _GPR_MAP:
                rv, rw = read_gpr(m_ptr.group(1))
                if rw not in (32, 64) or dbits not in (16, 32, 64):
                    raise UnsupportedAsmInsn(f"unsupported lea width: {line}")
                disp = int(m_ptr.group(3), 0)
                op_f = "bvadd" if m_ptr.group(2) == "+" else "bvsub"
                # Wrap at address size before converting to the operand size.
                addr = fresh("lea", f"(_ BitVec {rw})", f"({op_f} {rv} {_bv(disp, rw)})")
                if rw > dbits:
                    addr = f"((_ extract {dbits - 1} 0) {addr})"
                elif rw < dbits:
                    addr = f"((_ zero_extend {dbits - rw}) {addr})"
                write_gpr(dst, addr, dbits)
                continue
            raise UnsupportedAsmInsn(f"unsupported lea expression: {line}")

        if mnem in ("xor", "or", "and", "add", "sub") and len(ops) == 2:
            dst, src = ops[0].lower(), ops[1]
            if dst not in _GPR_MAP:
                raise UnsupportedAsmInsn(f"unsupported {mnem} dst: {line}")
            _, dbits, _ = _GPR_MAP[dst]
            # Self-XOR zeroing idiom (`xor eax, eax`) works even on uninitialized registers!
            if mnem == "xor" and src.strip().lower() == dst:
                z = _bv(0, dbits)
                write_gpr(dst, z, dbits)
                set_logic_flags(z, dbits)
                continue
            va, _ = read_gpr(dst)
            vb = read_src_gpr_or_imm_or_mem(src, dbits)
            smt_op = {"xor": "bvxor", "or": "bvor", "and": "bvand", "add": "bvadd", "sub": "bvsub"}[mnem]
            res = fresh(mnem, f"(_ BitVec {dbits})", f"({smt_op} {va} {vb})")
            write_gpr(dst, res, dbits)
            if mnem in ("xor", "or", "and"):
                set_logic_flags(res, dbits)
            elif mnem == "sub":
                set_sub_flags(va, vb, res, dbits)
            else:
                flags = None
            continue

        if mnem in ("not", "neg") and len(ops) == 1:
            dst = ops[0].lower()
            va, dbits = read_gpr(dst)
            res = fresh(mnem, f"(_ BitVec {dbits})", f"(bv{mnem} {va})")
            write_gpr(dst, res, dbits)
            if mnem == "neg":
                set_sub_flags(_bv(0, dbits), va, res, dbits)
            continue

        if mnem in ("shl", "sal", "shr", "sar", "rol", "ror") and len(ops) == 2:
            dst, cnt_op = ops[0].lower(), ops[1].strip().lower()
            va, dbits = read_gpr(dst)
            sh_mask = 63 if dbits == 64 else 31
            imm = _parse_imm(cnt_op)
            if imm is not None:
                sc = _bv(imm & sh_mask, dbits)
            elif cnt_op == "cl":
                cl_v, _ = read_gpr("cl")
                sc = f"(bvand ((_ zero_extend {dbits - 8}) {cl_v}) {_bv(sh_mask, dbits)})"
            else:
                raise UnsupportedAsmInsn(f"unsupported shift count operand: {line}")
            if mnem in ("shl", "sal"):
                expr = f"(bvshl {va} {sc})"
            elif mnem == "shr":
                expr = f"(bvlshr {va} {sc})"
            elif mnem == "sar":
                expr = f"(bvashr {va} {sc})"
            elif mnem == "rol":
                rot_mask = dbits - 1
                rc = _bv(imm & rot_mask, dbits) if imm is not None else f"(bvand {sc} {_bv(rot_mask, dbits)})"
                inv = f"(bvsub {_bv(dbits, dbits)} {rc})"
                expr = f"(ite (= {rc} {_bv(0, dbits)}) {va} (bvor (bvshl {va} {rc}) (bvlshr {va} {inv})))"
            else:
                rot_mask = dbits - 1
                rc = _bv(imm & rot_mask, dbits) if imm is not None else f"(bvand {sc} {_bv(rot_mask, dbits)})"
                inv = f"(bvsub {_bv(dbits, dbits)} {rc})"
                expr = f"(ite (= {rc} {_bv(0, dbits)}) {va} (bvor (bvlshr {va} {rc}) (bvshl {va} {inv})))"
            res = fresh(mnem, f"(_ BitVec {dbits})", expr)
            write_gpr(dst, res, dbits)
            # Shift/rotate flags depend on count==0/1 and leave OF/CF/ZF/SF partially undefined;
            # fail-closed by clearing EFLAGS so any subsequent condition read without cmp/test is rejected.
            flags = None
            continue

        if mnem == "test" and len(ops) == 2:
            va, dbits = read_gpr(ops[0])
            vb = read_src_gpr_or_imm_or_mem(ops[1], dbits)
            res = fresh("test", f"(_ BitVec {dbits})", f"(bvand {va} {vb})")
            set_logic_flags(res, dbits)
            continue

        if mnem == "cmp" and len(ops) == 2:
            va, dbits = read_gpr(ops[0])
            vb = read_src_gpr_or_imm_or_mem(ops[1], dbits)
            res = fresh("cmp", f"(_ BitVec {dbits})", f"(bvsub {va} {vb})")
            set_sub_flags(va, vb, res, dbits)
            continue

        if mnem.startswith("set") and len(ops) == 1:
            cc = mnem[3:]
            cond = eval_cc(cc)
            write_gpr(ops[0], f"(ite {cond} (_ bv1 8) (_ bv0 8))", 8)
            continue

        if mnem.startswith("cmov") and len(ops) == 2:
            cc = mnem[4:]
            cond = eval_cc(cc)
            va, dbits = read_gpr(ops[0])
            vb = read_src_gpr_or_imm_or_mem(ops[1], dbits)
            write_gpr(ops[0], fresh("cmov", f"(_ BitVec {dbits})", f"(ite {cond} {vb} {va})"), dbits)
            continue

        if mnem in ("tzcnt", "lzcnt", "bsf", "bsr", "popcnt") and len(ops) == 2:
            dst = ops[0].lower()
            if dst not in _GPR_MAP:
                raise UnsupportedAsmInsn(f"unsupported {mnem} dst: {line}")
            _, dbits, _ = _GPR_MAP[dst]
            vb = read_src_gpr_or_imm_or_mem(ops[1], dbits)
            if mnem == "tzcnt":
                isa_features.add("bmi1")
                res = smt_ctz(vb, dbits)
                write_gpr(dst, res, dbits)
                # Architecturally: ZF=1 iff result==0, CF=1 iff src==0; SF/OF undefined.
                flags = {"zf": f"(= {res} {_bv(0, dbits)})", "cf": f"(= {vb} {_bv(0, dbits)})", "sf": None, "of": None}
            elif mnem == "lzcnt":
                isa_features.add("lzcnt")
                res = smt_clz(vb, dbits)
                write_gpr(dst, res, dbits)
                flags = {"zf": f"(= {res} {_bv(0, dbits)})", "cf": f"(= {vb} {_bv(0, dbits)})", "sf": None, "of": None}
            elif mnem == "popcnt":
                isa_features.add("popcnt")
                res = smt_popcnt(vb, dbits)
                write_gpr(dst, res, dbits)
                flags = {"zf": f"(= {vb} {_bv(0, dbits)})", "cf": "false", "sf": "false", "of": "false"}
            elif mnem == "bsf":
                # Architectural UB/undef on zero input: model with fresh unconstrained symbolic value!
                # Only ZF is defined (src==0); CF/SF/OF are architecturally undefined (None -> fail-closed).
                u = fresh_undef("bsf", dbits)
                res = fresh("bsf", f"(_ BitVec {dbits})", f"(ite (= {vb} {_bv(0, dbits)}) {u} {smt_ctz(vb, dbits)})")
                write_gpr(dst, res, dbits)
                flags = {"zf": f"(= {vb} {_bv(0, dbits)})", "cf": None, "sf": None, "of": None}
            else:
                u = fresh_undef("bsr", dbits)
                idx_hi = f"(bvsub {_bv(dbits - 1, dbits)} {smt_clz(vb, dbits)})"
                res = fresh("bsr", f"(_ BitVec {dbits})", f"(ite (= {vb} {_bv(0, dbits)}) {u} {idx_hi})")
                write_gpr(dst, res, dbits)
                flags = {"zf": f"(= {vb} {_bv(0, dbits)})", "cf": None, "sf": None, "of": None}
            continue

        if mnem == "bswap" and len(ops) == 1:
            va, dbits = read_gpr(ops[0])
            n = dbits // 8
            bs = [f"((_ extract {8 * i + 7} {8 * i}) {va})" for i in range(n)]
            acc = bs[0]
            for b in bs[1:]:
                acc = f"(concat {acc} {b})"
            write_gpr(ops[0], fresh("bswap", f"(_ BitVec {dbits})", acc), dbits)
            continue

        # --- Vector moves, broadcasts, and bitmasks (SSE2 / AVX2 / AVX-512) ---
        if mnem in ("movdqu", "movdqa", "vmovdqu", "vmovdqa", "vmovdqu8", "vmovdqu64") and len(ops) == 2:
            if mnem in ("movdqa", "vmovdqa") and _MEM_RE.match(ops[1].strip()):
                raise UnsupportedAsmInsn(f"aligned vector memory load {mnem} requires unproved pointer alignment: {line}")
            is_vex = mnem.startswith("v")
            dst_raw, mask_k, zero_m = _extract_evex_mask(ops[0])
            vinfo = _vreg_info(dst_raw)
            if vinfo is None:
                raise UnsupportedAsmInsn(f"unsupported vector move dst: {line}")
            _, vbits = vinfo
            if is_vex:
                if mnem == "vmovdqu8":
                    isa_features.add("avx512bw")
                    if vbits < 512:
                        isa_features.add("avx512vl")
                elif mnem == "vmovdqu64":
                    isa_features.add("avx512f")
                    if vbits < 512:
                        isa_features.add("avx512vl")
                else:
                    isa_features.add("avx")
            ebits = 64 if mnem == "vmovdqu64" else 8
            val = read_v_src(ops[1], vbits)
            write_vreg(dst_raw, val, vbits, zero_upper=is_vex, mask_k=mask_k, zero_mask=zero_m, elem_bits=ebits)
            continue

        if mnem in ("movd", "vmovd", "movq", "vmovq") and len(ops) == 2:
            is_vex = mnem.startswith("v")
            w_bits = 32 if mnem.endswith("d") else 64
            d_v = _vreg_info(ops[0])
            s_v = _vreg_info(ops[1])
            if d_v is not None:
                val = read_src_gpr_or_imm_or_mem(ops[1], w_bits)
                write_vreg(ops[0], f"(concat (_ bv0 {128 - w_bits}) {val})", 128, zero_upper=is_vex)
                continue
            if s_v is not None and ops[0].lower() in _GPR_MAP:
                vv, _ = read_vreg(ops[1])
                write_gpr(ops[0], f"((_ extract {w_bits - 1} 0) {vv})", w_bits)
                continue
            raise UnsupportedAsmInsn(f"unsupported {mnem}: {line}")

        if mnem == "vpbroadcastb" and len(ops) == 2:
            isa_features.add("avx2")
            dst_raw, mask_k, zero_m = _extract_evex_mask(ops[0])
            vinfo = _vreg_info(dst_raw)
            if vinfo is None:
                raise UnsupportedAsmInsn(f"unsupported vpbroadcastb dst: {line}")
            _, vbits = vinfo
            if _vreg_info(ops[1]) is not None:
                sv, _ = read_vreg(ops[1])
                b0 = f"((_ extract 7 0) {sv})"
            elif ops[1].strip().lower() in _GPR_MAP:
                isa_features.add("avx512bw")
                gv, _ = read_gpr(ops[1])
                b0 = f"((_ extract 7 0) {gv})"
            else:
                b0 = parse_mem_load(ops[1], 1)
            n = vbits // 8
            acc = b0
            for _ in range(n - 1):
                acc = f"(concat {acc} {b0})"
            write_vreg(dst_raw, fresh("bcastb", f"(_ BitVec {vbits})", acc), vbits, zero_upper=True, mask_k=mask_k, zero_mask=zero_m)
            continue

        # --- SSE2 2-operand vector ops ---
        if mnem in ("pcmpeqb", "pcmpgtb", "por", "pand", "pxor", "pandn", "pshufb", "pmaxub", "pminub", "paddb", "psubb") and len(ops) == 2:
            if _MEM_RE.match(ops[1].strip()):
                raise UnsupportedAsmInsn(f"legacy SSE memory operand requires proven 16-byte alignment: {line}")
            d_info = _vreg_info(ops[0])
            if d_info is None:
                raise UnsupportedAsmInsn(f"unsupported SSE2 dst: {line}")
            _, vbits = d_info
            if mnem == "pxor" and ops[1].strip().lower() == ops[0].strip().lower():
                write_vreg(ops[0], _bv(0, vbits), vbits, zero_upper=False)
                continue
            va, _ = read_vreg(ops[0])
            vb = read_v_src(ops[1], vbits)
            if mnem == "por":
                res = fresh("por", f"(_ BitVec {vbits})", f"(bvor {va} {vb})")
            elif mnem == "pand":
                res = fresh("pand", f"(_ BitVec {vbits})", f"(bvand {va} {vb})")
            elif mnem == "pxor":
                res = fresh("pxor", f"(_ BitVec {vbits})", f"(bvxor {va} {vb})")
            elif mnem == "pandn":
                res = fresh("pandn", f"(_ BitVec {vbits})", f"(bvand (bvnot {va}) {vb})")
            elif mnem == "pshufb":
                isa_features.add("ssse3")
                res = smt_pshufb(va, vb, vbits)
            elif mnem == "pcmpeqb":
                res = smt_byte_binop(va, vb, vbits, "cmpeq")
            elif mnem == "pcmpgtb":
                res = smt_byte_binop(va, vb, vbits, "cmpgt_s")
            elif mnem == "pmaxub":
                res = smt_byte_binop(va, vb, vbits, "maxu")
            elif mnem == "pminub":
                res = smt_byte_binop(va, vb, vbits, "minu")
            elif mnem == "paddb":
                res = smt_byte_binop(va, vb, vbits, "add")
            else:
                res = smt_byte_binop(va, vb, vbits, "sub")
            write_vreg(ops[0], res, vbits, zero_upper=False)
            continue

        # --- AVX / AVX2 / AVX-512 3-operand vector ops ---
        if mnem in (
            "vpcmpeqb", "vpcmpgtb", "vpor", "vpord", "vpand", "vpandd",
            "vpxor", "vpxord", "vpandn", "vpshufb", "vpmaxub", "vpminub", "vpaddb", "vpsubb",
        ) and len(ops) == 3:
            dst_raw, mask_k, zero_m = _extract_evex_mask(ops[0])
            k_dst = _kreg_info(dst_raw)
            if k_dst is not None and mnem in ("vpcmpeqb", "vpcmpgtb"):
                isa_features.add("avx512bw")
                va, vbits = read_vreg(ops[1])
                if vbits < 512:
                    isa_features.add("avx512vl")
                vb = read_v_src(ops[2], vbits)
                kval = smt_byte_cmpmask(va, vb, vbits, "eq" if mnem == "vpcmpeqb" else "gt_s")
                if mask_k is not None:
                    if mask_k not in kregs:
                        raise UnsupportedAsmInsn(f"uninitialized opmask {mask_k!r}")
                    kval = fresh("kmand", "(_ BitVec 64)", f"(bvand {kval} {kregs[mask_k]})")
                kregs[k_dst] = kval
                continue

            d_info = _vreg_info(dst_raw)
            if d_info is None:
                raise UnsupportedAsmInsn(f"unsupported AVX dst: {line}")
            _, vbits = d_info
            ebits = 32 if mnem in ("vpord", "vpandd", "vpxord") else 8
            if mnem in ("vpord", "vpandd", "vpxord"):
                isa_features.add("avx512f")
                if vbits < 512:
                    isa_features.add("avx512vl")
            elif vbits == 512:
                isa_features.add("avx512bw")
            elif vbits == 256:
                isa_features.add("avx2")
            else:
                isa_features.add("avx")
            if mnem in ("vpxor", "vpxord") and ops[1].strip().lower() == ops[2].strip().lower():
                write_vreg(dst_raw, _bv(0, vbits), vbits, zero_upper=True, mask_k=mask_k, zero_mask=zero_m, elem_bits=ebits)
                continue
            va, _ = read_vreg(ops[1])
            vb = read_v_src(ops[2], vbits)
            if mnem in ("vpor", "vpord"):
                res = fresh("vpor", f"(_ BitVec {vbits})", f"(bvor {va} {vb})")
            elif mnem in ("vpand", "vpandd"):
                res = fresh("vpand", f"(_ BitVec {vbits})", f"(bvand {va} {vb})")
            elif mnem in ("vpxor", "vpxord"):
                res = fresh("vpxor", f"(_ BitVec {vbits})", f"(bvxor {va} {vb})")
            elif mnem == "vpandn":
                res = fresh("vpandn", f"(_ BitVec {vbits})", f"(bvand (bvnot {va}) {vb})")
            elif mnem == "vpshufb":
                res = smt_pshufb(va, vb, vbits)
            elif mnem == "vpcmpeqb":
                res = smt_byte_binop(va, vb, vbits, "cmpeq")
            elif mnem == "vpcmpgtb":
                res = smt_byte_binop(va, vb, vbits, "cmpgt_s")
            elif mnem == "vpmaxub":
                res = smt_byte_binop(va, vb, vbits, "maxu")
            elif mnem == "vpminub":
                res = smt_byte_binop(va, vb, vbits, "minu")
            elif mnem == "vpaddb":
                res = smt_byte_binop(va, vb, vbits, "add")
            else:
                res = smt_byte_binop(va, vb, vbits, "sub")
            write_vreg(dst_raw, res, vbits, zero_upper=True, mask_k=mask_k, zero_mask=zero_m, elem_bits=ebits)
            continue

        # --- Mask extraction & AVX-512 opmask ops ---
        if mnem in ("pmovmskb", "vpmovmskb") and len(ops) == 2:
            vv, vbits = read_vreg(ops[1])
            if mnem == "vpmovmskb":
                isa_features.add("avx2" if vbits == 256 else "avx")
            n = vbits // 8
            mbits = [f"((_ extract {8 * i + 7} {8 * i + 7}) {vv})" for i in range(n - 1, -1, -1)]
            acc = mbits[0]
            for mb in mbits[1:]:
                acc = f"(concat {acc} {mb})"
            _, dbits, _ = _GPR_MAP[ops[0].lower()]
            if n < dbits:
                acc = f"(concat (_ bv0 {dbits - n}) {acc})"
            write_gpr(ops[0], fresh("pmovmskb", f"(_ BitVec {dbits})", acc), dbits)
            continue

        if mnem == "vpmovb2m" and len(ops) == 2:
            isa_features.add("avx512bw")
            kd = _kreg_info(ops[0])
            if kd is None:
                raise UnsupportedAsmInsn(f"invalid vpmovb2m dst: {line}")
            vv, vbits = read_vreg(ops[1])
            n = vbits // 8
            mbits = [f"((_ extract {8 * i + 7} {8 * i + 7}) {vv})" for i in range(n - 1, -1, -1)]
            acc = mbits[0]
            for mb in mbits[1:]:
                acc = f"(concat {acc} {mb})"
            if n < 64:
                acc = f"(concat (_ bv0 {64 - n}) {acc})"
            kregs[kd] = fresh("b2m", "(_ BitVec 64)", acc)
            continue

        if mnem in ("kmovw", "kmovd", "kmovq") and len(ops) == 2:
            isa_features.add("avx512bw")
            kw = 16 if mnem.endswith("w") else (32 if mnem.endswith("d") else 64)
            kd = _kreg_info(ops[0])
            ks = _kreg_info(ops[1])
            if kd is not None and ops[1].lower() in _GPR_MAP:
                gv, gb = read_gpr(ops[1])
                low = f"((_ extract {kw - 1} 0) {gv})" if gb > kw else gv
                kregs[kd] = fresh("kmov", "(_ BitVec 64)", f"(concat (_ bv0 {64 - kw}) {low})" if kw < 64 else low)
                continue
            if ks is not None and ops[0].lower() in _GPR_MAP:
                if ks not in kregs:
                    raise UnsupportedAsmInsn(f"read of uninitialized opmask {ks!r}")
                _, dbits, _ = _GPR_MAP[ops[0].lower()]
                low = f"((_ extract {kw - 1} 0) {kregs[ks]})"
                val = f"(concat (_ bv0 {dbits - kw}) {low})" if kw < dbits else f"((_ extract {dbits - 1} 0) {low})"
                write_gpr(ops[0], fresh("kmovg", f"(_ BitVec {dbits})", val), dbits)
                continue
            raise UnsupportedAsmInsn(f"unsupported {mnem}: {line}")

        if mnem in ("korw", "kord", "korq", "kandw", "kandd", "kandq", "kxorw", "kxord", "kxorq") and len(ops) == 3:
            isa_features.add("avx512bw")
            kw = 16 if mnem.endswith("w") else (32 if mnem.endswith("d") else 64)
            kd, k1, k2 = _kreg_info(ops[0]), _kreg_info(ops[1]), _kreg_info(ops[2])
            if not (kd and k1 and k2) or k1 not in kregs or k2 not in kregs:
                raise UnsupportedAsmInsn(f"invalid or uninitialized opmask in {line}")
            op_f = "bvor" if mnem.startswith("kor") else ("bvand" if mnem.startswith("kand") else "bvxor")
            raw = f"({op_f} {kregs[k1]} {kregs[k2]})"
            masked = f"(concat (_ bv0 {64 - kw}) ((_ extract {kw - 1} 0) {raw}))" if kw < 64 else raw
            kregs[kd] = fresh("kop", "(_ BitVec 64)", masked)
            continue

        if mnem in ("kortestw", "kortestd", "kortestq") and len(ops) == 2:
            isa_features.add("avx512bw")
            kw = 16 if mnem.endswith("w") else (32 if mnem.endswith("d") else 64)
            k1, k2 = _kreg_info(ops[0]), _kreg_info(ops[1])
            if not (k1 and k2) or k1 not in kregs or k2 not in kregs:
                raise UnsupportedAsmInsn(f"invalid or uninitialized opmask in {line}")
            lo1 = f"((_ extract {kw - 1} 0) {kregs[k1]})"
            lo2 = f"((_ extract {kw - 1} 0) {kregs[k2]})"
            orr = fresh("kort", f"(_ BitVec {kw})", f"(bvor {lo1} {lo2})")
            flags = {"zf": f"(= {orr} {_bv(0, kw)})", "cf": f"(= {orr} {_bv((1 << kw) - 1, kw)})", "sf": "false", "of": "false"}
            continue

        raise UnsupportedAsmInsn(f"unsupported x86-64 instruction: {line}")

    if not saw_ret:
        raise UnsupportedAsmInsn("x86-64 function body did not terminate with `ret`")
    ret_eax, _ = read_gpr("eax")
    return X86LiftOutput(defs=defs, ret_eax=ret_eax, required_isa_features=sorted(isa_features))
