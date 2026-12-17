"""Machine-code level translation verification (`pulse-opt verify-asm`) via Z3 QF_BV.

Closes the LLVM IR -> machine-code backend trust gap for straight-line AArch64 kernels
by lifting actual `llvm-objdump -d` disassembly into QF_BV bitvector semantics and proving
equivalence against the byte-level specification over all 2^(8*W) inputs (fail-closed on
any unmodeled instruction).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from .ir_pipeline import _extract_machine_fingerprint, compile_kernel, validate_c_identifier
from .toolchain import Toolchain

ASM_VERIFY_SCHEMA = "popt-asm-verify-v1"


class UnsupportedAsmInsn(ValueError):
    """Fail-closed error raised whenever an unmodeled machine instruction is encountered."""


@dataclass(frozen=True)
class AsmVerifyResult:
    schema: str
    status: str  # "VERIFIED_ASM" | "REFUTED_ASM" | "UNSUPPORTED_ASM"
    arch: str
    symbol: str
    width_bytes: int
    insn_count: int
    machine_code_sha256: str
    smt2_sha256: str | None
    detail: str
    disasm: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _reg_info(tok: str) -> tuple[str, int] | None:
    """Parse AArch64 GPR token (`x0`..`x30`, `w0`..`w30`, `xzr`, `wzr`) -> `(canon_name, width)`."""
    t = tok.strip().lower()
    if t in ("xzr", "wzr"):
        return ("zr", 64 if t == "xzr" else 32)
    m = re.fullmatch(r"([xw])(\d+)", t)
    if not m:
        return None
    idx = int(m.group(2))
    if not (0 <= idx <= 30):
        return None
    return (f"x{idx}", 64 if m.group(1) == "x" else 32)


def _parse_imm(tok: str) -> int:
    s = tok.strip()
    if s.startswith("#"):
        s = s[1:]
    return int(s, 0)


def _bv_const(val: int, width: int) -> str:
    mask = (1 << width) - 1
    return f"(_ bv{val & mask} {width})"


def _split_operands(op_str: str) -> list[str]:
    """Split comma-separated assembly operands while keeping `[...]` brackets intact."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in op_str:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _mem_bytes_expr(byte_vars: list[str], offset: int, nbytes: int) -> str:
    """Build little-endian QF_BV expression loading `nbytes` starting at `offset`."""
    if offset < 0 or offset + nbytes > len(byte_vars):
        raise UnsupportedAsmInsn(f"out-of-bounds memory load offset={offset} size={nbytes} (width={len(byte_vars)})")
    if nbytes == 1:
        return byte_vars[offset]
    # Little-endian: highest address byte is MSB in SMT-LIB2 `concat`
    expr = byte_vars[offset + nbytes - 1]
    for i in range(offset + nbytes - 2, offset - 1, -1):
        expr = f"(concat {expr} {byte_vars[i]})"
    return expr


def lift_aarch64_to_smt2(disasm: list[str], width_bytes: int) -> tuple[list[str], str]:
    """Symbolically execute straight-line AArch64 disassembly into QF_BV SMT2 definitions.

    Returns `(smt2_defs, ret_w0_expr)` where `b0..b{width_bytes-1}` are the symbolic input bytes.
    Raises `UnsupportedAsmInsn` fail-closed on any unmodeled opcode or addressing mode.
    """
    byte_vars = [f"b{i}" for i in range(width_bytes)]
    regs: dict[str, str] = {f"x{i}": _bv_const(0, 64) for i in range(31)}
    regs["x0"] = "base_ptr"  # sentinel for `[x0, #imm]`
    # NZCV flags (as Bool SMT2 expressions)
    flag_z = "false"
    flag_n = "false"
    flag_c = "false"
    flag_v = "false"

    defs: list[str] = []
    step = 0

    def bind(expr: str, width: int) -> str:
        nonlocal step
        step += 1
        name = f"t{step}"
        defs.append(f"(define-fun {name} () (_ BitVec {width}) {expr})")
        return name

    def bind_bool(expr: str) -> str:
        nonlocal step
        step += 1
        name = f"f{step}"
        defs.append(f"(define-fun {name} () Bool {expr})")
        return name

    def read_reg(tok: str) -> tuple[str, int]:
        info = _reg_info(tok)
        if info is None:
            raise UnsupportedAsmInsn(f"unsupported register operand: {tok!r}")
        cname, w = info
        if cname == "zr":
            return (_bv_const(0, w), w)
        val64 = regs[cname]
        if val64 == "base_ptr":
            raise UnsupportedAsmInsn(f"pointer register {tok!r} used in non-address context")
        if w == 64:
            return (val64, 64)
        return (f"((_ extract 31 0) {val64})", 32)

    def write_reg(tok: str, expr: str, w: int) -> None:
        info = _reg_info(tok)
        if info is None:
            raise UnsupportedAsmInsn(f"unsupported destination register: {tok!r}")
        cname, rw = info
        if cname == "zr":
            return
        v = bind(expr, w)
        if rw == 32 or w == 32:
            # AArch64 writing to wD zero-extends to xD
            regs[cname] = bind(f"((_ zero_extend 32) {v})", 64)
        else:
            regs[cname] = v

    def parse_addr(addr_tok: str) -> int:
        m = re.fullmatch(r"\[\s*x0\s*(?:,\s*(#-?(?:0x[0-9a-fA-F]+|\d+)))?\s*\]", addr_tok.strip())
        if not m:
            raise UnsupportedAsmInsn(f"unsupported memory addressing mode: {addr_tok!r}")
        return _parse_imm(m.group(1)) if m.group(1) else 0

    def apply_shift(expr: str, w: int, shift_tok: str) -> str:
        sm = re.fullmatch(r"(lsl|lsr|asr)\s+(#(?:0x[0-9a-fA-F]+|\d+))", shift_tok.strip().lower())
        if not sm:
            raise UnsupportedAsmInsn(f"unsupported shift modifier: {shift_tok!r}")
        sop, simm = sm.group(1), _parse_imm(sm.group(2))
        sv = _bv_const(simm, w)
        if sop == "lsl":
            return f"(bvshl {expr} {sv})"
        if sop == "lsr":
            return f"(bvlshr {expr} {sv})"
        return f"(bvashr {expr} {sv})"

    def eval_rhs(tok: str, w: int, shift_tok: str | None = None) -> str:
        t = tok.strip()
        if t.startswith("#"):
            return _bv_const(_parse_imm(t), w)
        val, rw = read_reg(t)
        if rw != w:
            raise UnsupportedAsmInsn(f"operand width mismatch: {tok!r} ({rw}) vs {w}")
        if shift_tok:
            val = apply_shift(val, w, shift_tok)
        return val

    def cond_expr(cond: str) -> str:
        c = cond.strip().lower()
        if c == "eq":
            return flag_z
        if c == "ne":
            return f"(not {flag_z})"
        if c in ("hs", "cs"):
            return flag_c
        if c in ("lo", "cc"):
            return f"(not {flag_c})"
        if c == "hi":
            return f"(and {flag_c} (not {flag_z}))"
        if c == "ls":
            return f"(or (not {flag_c}) {flag_z})"
        if c == "lt":
            return f"(not (= {flag_n} {flag_v}))"
        if c == "ge":
            return f"(= {flag_n} {flag_v})"
        if c == "gt":
            return f"(and (not {flag_z}) (= {flag_n} {flag_v}))"
        if c == "le":
            return f"(or {flag_z} (not (= {flag_n} {flag_v})))"
        raise UnsupportedAsmInsn(f"unsupported condition code: {cond!r}")

    saw_ret = False
    for raw_line in disasm:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(" ", 1)
        op = parts[0].lower()
        ops = _split_operands(parts[1]) if len(parts) > 1 else []

        if op == "ret":
            saw_ret = True
            break
        elif op == "nop":
            continue
        elif op == "ldp" and len(ops) == 3:
            off = parse_addr(ops[2])
            i1 = _reg_info(ops[0])
            i2 = _reg_info(ops[1])
            if i1 is None or i2 is None or i1[1] != i2[1]:
                raise UnsupportedAsmInsn(f"unsupported ldp registers: {line}")
            nb = i1[1] // 8
            write_reg(ops[0], _mem_bytes_expr(byte_vars, off, nb), i1[1])
            write_reg(ops[1], _mem_bytes_expr(byte_vars, off + nb, nb), i2[1])
        elif op == "ldr" and len(ops) == 2:
            off = parse_addr(ops[1])
            i1 = _reg_info(ops[0])
            if i1 is None:
                raise UnsupportedAsmInsn(f"unsupported ldr register: {line}")
            nb = i1[1] // 8
            write_reg(ops[0], _mem_bytes_expr(byte_vars, off, nb), i1[1])
        elif op == "ldrb" and len(ops) == 2:
            off = parse_addr(ops[1])
            b_expr = _mem_bytes_expr(byte_vars, off, 1)
            write_reg(ops[0], f"((_ zero_extend 24) {b_expr})", 32)
        elif op == "mov" and len(ops) == 2:
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported mov dst: {line}")
            rhs = eval_rhs(ops[1], dst_i[1])
            write_reg(ops[0], rhs, dst_i[1])
        elif op == "movz" and len(ops) in (2, 3):
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported movz dst: {line}")
            imm = _parse_imm(ops[1])
            sh = _parse_imm(ops[2].split()[-1]) if len(ops) == 3 else 0
            write_reg(ops[0], _bv_const(imm << sh, dst_i[1]), dst_i[1])
        elif op == "movk" and len(ops) in (2, 3):
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported movk dst: {line}")
            cur, w = read_reg(ops[0])
            imm = _parse_imm(ops[1]) & 0xFFFF
            sh = _parse_imm(ops[2].split()[-1]) if len(ops) == 3 else 0
            clear_mask = ~((0xFFFF) << sh)
            expr = f"(bvor (bvand {cur} {_bv_const(clear_mask, w)}) {_bv_const(imm << sh, w)})"
            write_reg(ops[0], expr, w)
        elif op == "movn" and len(ops) in (2, 3):
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported movn dst: {line}")
            imm = _parse_imm(ops[1])
            sh = _parse_imm(ops[2].split()[-1]) if len(ops) == 3 else 0
            write_reg(ops[0], _bv_const(~(imm << sh), dst_i[1]), dst_i[1])
        elif op in ("orr", "and", "eor", "bic", "orn", "add", "sub", "mul", "lsl", "lsr", "asr", "umin", "umax", "smin", "smax") and len(ops) in (3, 4):
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported {op} dst: {line}")
            w = dst_i[1]
            a, aw = read_reg(ops[1])
            if aw != w:
                raise UnsupportedAsmInsn(f"width mismatch in {line}")
            b = eval_rhs(ops[2], w, ops[3] if len(ops) == 4 else None)
            if op == "orr":
                e = f"(bvor {a} {b})"
            elif op == "and":
                e = f"(bvand {a} {b})"
            elif op == "eor":
                e = f"(bvxor {a} {b})"
            elif op == "bic":
                e = f"(bvand {a} (bvnot {b}))"
            elif op == "orn":
                e = f"(bvor {a} (bvnot {b}))"
            elif op == "add":
                e = f"(bvadd {a} {b})"
            elif op == "sub":
                e = f"(bvsub {a} {b})"
            elif op == "mul":
                e = f"(bvmul {a} {b})"
            elif op == "lsl":
                e = f"(bvshl {a} (bvand {b} {_bv_const(w - 1, w)}))"
            elif op == "lsr":
                e = f"(bvlshr {a} (bvand {b} {_bv_const(w - 1, w)}))"
            elif op == "asr":
                e = f"(bvashr {a} (bvand {b} {_bv_const(w - 1, w)}))"
            elif op == "umin":
                e = f"(ite (bvult {a} {b}) {a} {b})"
            elif op == "umax":
                e = f"(ite (bvugt {a} {b}) {a} {b})"
            elif op == "smin":
                e = f"(ite (bvslt {a} {b}) {a} {b})"
            else:
                e = f"(ite (bvsgt {a} {b}) {a} {b})"
            write_reg(ops[0], e, w)
        elif op == "mvn" and len(ops) in (2, 3):
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported mvn: {line}")
            b = eval_rhs(ops[1], dst_i[1], ops[2] if len(ops) == 3 else None)
            write_reg(ops[0], f"(bvnot {b})", dst_i[1])
        elif op == "tst" and len(ops) in (2, 3):
            a, w = read_reg(ops[0])
            b = eval_rhs(ops[1], w, ops[2] if len(ops) == 3 else None)
            res = bind(f"(bvand {a} {b})", w)
            flag_z = bind_bool(f"(= {res} {_bv_const(0, w)})")
            flag_n = bind_bool(f"(= ((_ extract {w - 1} {w - 1}) {res}) #b1)")
            flag_c = "false"
            flag_v = "false"
        elif op == "cmp" and len(ops) in (2, 3):
            a, w = read_reg(ops[0])
            b = eval_rhs(ops[1], w, ops[2] if len(ops) == 3 else None)
            res = bind(f"(bvsub {a} {b})", w)
            flag_z = bind_bool(f"(= {res} {_bv_const(0, w)})")
            flag_n = bind_bool(f"(= ((_ extract {w - 1} {w - 1}) {res}) #b1)")
            flag_c = bind_bool(f"(bvuge {a} {b})")
            flag_v = bind_bool(
                f"(and (not (= ((_ extract {w - 1} {w - 1}) {a}) ((_ extract {w - 1} {w - 1}) {b}))) "
                f"(not (= ((_ extract {w - 1} {w - 1}) {a}) ((_ extract {w - 1} {w - 1}) {res}))))"
            )
        elif op == "cset" and len(ops) == 2:
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported cset: {line}")
            c_e = cond_expr(ops[1])
            write_reg(ops[0], f"(ite {c_e} {_bv_const(1, dst_i[1])} {_bv_const(0, dst_i[1])})", dst_i[1])
        elif op == "csel" and len(ops) == 4:
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported csel: {line}")
            v1, w1 = read_reg(ops[1])
            v2, w2 = read_reg(ops[2])
            if w1 != dst_i[1] or w2 != dst_i[1]:
                raise UnsupportedAsmInsn(f"csel width mismatch: {line}")
            c_e = cond_expr(ops[3])
            write_reg(ops[0], f"(ite {c_e} {v1} {v2})", dst_i[1])
        else:
            raise UnsupportedAsmInsn(f"unmodeled AArch64 instruction: {line}")

    if not saw_ret:
        raise UnsupportedAsmInsn("disassembly ended without `ret` instruction")
    ret_w0, _ = read_reg("w0")
    return defs, ret_w0


def _spec_smt2_for_byte_class(hit_set: set[int], width_bytes: int, kind: str) -> str:
    """Build exact QF_BV 32-bit specification expression over symbolic bytes `b0..b{W-1}`."""
    def byte_hit(bvar: str) -> str:
        if not hit_set:
            return "false"
        if len(hit_set) == 256:
            return "true"
        if hit_set == set(range(0x80, 0x100)):
            return f"(bvuge {bvar} (_ bv128 8))"
        # Compact range disjunction
        vals = sorted(hit_set)
        ranges: list[tuple[int, int]] = []
        lo = hi = vals[0]
        for v in vals[1:]:
            if v == hi + 1:
                hi = v
            else:
                ranges.append((lo, hi))
                lo = hi = v
        ranges.append((lo, hi))
        terms: list[str] = []
        for r_lo, r_hi in ranges:
            if r_lo == r_hi:
                terms.append(f"(= {bvar} (_ bv{r_lo} 8))")
            else:
                terms.append(f"(and (bvuge {bvar} (_ bv{r_lo} 8)) (bvule {bvar} (_ bv{r_hi} 8)))")
        return terms[0] if len(terms) == 1 else f"(or {' '.join(terms)})"

    hits = [byte_hit(f"b{i}") for i in range(width_bytes)]
    if kind == "any_true":
        return f"(ite (or {' '.join(hits)}) (_ bv1 32) (_ bv0 32))"
    if kind == "all_false":
        return f"(ite (or {' '.join(hits)}) (_ bv0 32) (_ bv1 32))"
    if kind == "first_pos":
        expr = f"(_ bv{width_bytes} 32)"
        for i in range(width_bytes - 1, -1, -1):
            expr = f"(ite {hits[i]} (_ bv{i} 32) {expr})"
        return expr
    if kind == "count_match":
        terms = [f"(ite {h} (_ bv1 32) (_ bv0 32))" for h in hits]
        acc = terms[0]
        for t in terms[1:]:
            acc = f"(bvadd {acc} {t})"
        return acc
    raise ValueError(f"unsupported spec kind for verify-asm: {kind!r}")


def verify_asm_against_spec(
    *,
    disasm: list[str],
    machine_code_sha256: str,
    symbol: str,
    arch: str,
    width_bytes: int,
    hit_set: set[int],
    kind: str,
) -> AsmVerifyResult:
    """Verify AArch64 machine code disassembly against a byte-class specification using Z3 QF_BV."""
    if arch != "aarch64":
        return AsmVerifyResult(
            schema=ASM_VERIFY_SCHEMA,
            status="UNSUPPORTED_ASM",
            arch=arch,
            symbol=symbol,
            width_bytes=width_bytes,
            insn_count=len(disasm),
            machine_code_sha256=machine_code_sha256,
            smt2_sha256=None,
            detail=f"machine-code QF_BV lifting currently supports aarch64 (got {arch})",
            disasm=disasm,
        )
    z3_bin = shutil.which("z3")
    if not z3_bin:
        raise RuntimeError("z3 not found in PATH (required for verify-asm)")

    try:
        defs, ret_w0 = lift_aarch64_to_smt2(disasm, width_bytes)
    except UnsupportedAsmInsn as exc:
        return AsmVerifyResult(
            schema=ASM_VERIFY_SCHEMA,
            status="UNSUPPORTED_ASM",
            arch=arch,
            symbol=symbol,
            width_bytes=width_bytes,
            insn_count=len(disasm),
            machine_code_sha256=machine_code_sha256,
            smt2_sha256=None,
            detail=str(exc),
            disasm=disasm,
        )

    spec_expr = _spec_smt2_for_byte_class(hit_set, width_bytes, kind)
    smt_lines = [
        "(set-logic QF_BV)",
        *[f"(declare-const b{i} (_ BitVec 8))" for i in range(width_bytes)],
        *defs,
        f"(define-fun asm_ret () (_ BitVec 32) {ret_w0})",
        f"(define-fun spec_ret () (_ BitVec 32) {spec_expr})",
        "(assert (not (= asm_ret spec_ret)))",
        "(check-sat)",
    ]
    smt_text = "\n".join(smt_lines) + "\n"
    smt_sha = hashlib.sha256(smt_text.encode("utf-8")).hexdigest()

    res = subprocess.run([z3_bin, "-in"], input=smt_text, capture_output=True, text=True, timeout=30, check=False)
    out = (res.stdout + "\n" + res.stderr).strip()
    first = out.splitlines()[0].strip() if out else ""
    if res.returncode == 0 and first == "unsat":
        return AsmVerifyResult(
            schema=ASM_VERIFY_SCHEMA,
            status="VERIFIED_ASM",
            arch=arch,
            symbol=symbol,
            width_bytes=width_bytes,
            insn_count=len(disasm),
            machine_code_sha256=machine_code_sha256,
            smt2_sha256=smt_sha,
            detail=f"Z3 QF_BV proved all 2^{8 * width_bytes} inputs match specification ({len(disasm)} AArch64 insns)",
            disasm=disasm,
        )
    if res.returncode == 0 and first == "sat":
        return AsmVerifyResult(
            schema=ASM_VERIFY_SCHEMA,
            status="REFUTED_ASM",
            arch=arch,
            symbol=symbol,
            width_bytes=width_bytes,
            insn_count=len(disasm),
            machine_code_sha256=machine_code_sha256,
            smt2_sha256=smt_sha,
            detail="Z3 QF_BV found counterexample where emitted machine code disagrees with specification",
            disasm=disasm,
        )
    return AsmVerifyResult(
        schema=ASM_VERIFY_SCHEMA,
        status="UNSUPPORTED_ASM",
        arch=arch,
        symbol=symbol,
        width_bytes=width_bytes,
        insn_count=len(disasm),
        machine_code_sha256=machine_code_sha256,
        smt2_sha256=smt_sha,
        detail=f"z3 solver error: {out[:200]}",
        disasm=disasm,
    )


def verify_asm_from_source(
    *,
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    width_bytes: int = 16,
    use_site: str = "none",
    include_dirs: list[Path] | None = None,
) -> AsmVerifyResult:
    """Compile C kernel to object code, disassemble, and verify machine code via Z3 QF_BV."""
    from .g1_synth import extract_byte_truth_table

    validate_c_identifier(fn_name, "fn_name")
    kind, hit_set = extract_byte_truth_table(
        source_path=source_path,
        fn_name=fn_name,
        use_site=use_site,
        toolchain=tc,
        include_dirs=include_dirs,
        width_bytes=width_bytes,
    )
    with tempfile.TemporaryDirectory(prefix="popt-vasm-") as tmp_str:
        art = compile_kernel(
            source_path=source_path,
            fn_name=fn_name,
            use_site=use_site,
            out_dir=Path(tmp_str),
            toolchain=tc,
            include_dirs=include_dirs,
            wrapper_sym="pulse_opt_target",
        )
        return verify_asm_against_spec(
            disasm=art.normalized_disasm,
            machine_code_sha256=art.machine_code_sha256,
            symbol=art.wrapper_symbol,
            arch=tc.arch,
            width_bytes=width_bytes,
            hit_set=hit_set,
            kind=kind,
        )
