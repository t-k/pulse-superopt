"""Fixed-window equivalence and conservative instruction-pattern checks."""
from dataclasses import replace
from pathlib import Path
import re
import subprocess
import tempfile

from .cegis_plug import proof_input_paths
from .ir_pipeline import validate_c_identifier
from .reprove import validate_safe_out_dir
from .span_opt import _prove_generated_pair
from .toolchain import Toolchain, arch_for_cpu

OPS = ("ct_memeq", "ct_select_u32", "ct_lookup16")


def _arm_instruction(op, args, safe, violations):
    bad = op.startswith(("b.", "bc.", "cb", "tb", "br", "blr", "udiv", "sdiv", "fdiv", "fsqrt")) or op in (
        "b", "bl", "svc", "eret", "eretaa", "eretab")
    memory = re.search(r"\[\s*(\w+)([^\]]*)\](.*)", args)
    if memory:
        if memory[1] not in safe:
            violations.append("secret_derived_memory_access")
        if re.search(r",\s*[wxzv]\d+", memory[2] + memory[3]):
            bad = True

    fields = [field.strip() for field in args.split(",")]
    if op.startswith(("st", "cmp", "cmn", "tst")) and not op.startswith(("stxr", "stlxr", "stxp", "stlxp")):
        return bad
    public = (op in ("adr", "adrp") or
              op == "mov" and len(fields) == 2 and fields[1] in safe or
              op in ("add", "sub") and len(fields) >= 3 and fields[1] in safe and fields[2].startswith("#"))
    for dst in fields[:2 if op.startswith(("ldp", "ldnp", "ldaxp", "ldxp")) else 1]:
        safe.discard(re.sub(r"^w", "x", dst))
    if public and fields[0].startswith(("x", "sp")):
        safe.add(fields[0])
    return bad


def _x86_instruction(op, args, safe, violations):
    if op.startswith("nop"):
        return False
    bad = op.startswith(("j", "loop", "call", "lcall", "ljmp", "syscall", "sysenter", "int", "iret",
                         "retf", "lret", "rep", "cmps", "scas", "movs", "lods", "stos", "div", "idiv",
                         "vdiv", "sqrt", "vsqrt", "fdiv", "fsqrt"))
    if not op.startswith("lea"):
        if re.search(r"\([^)]*,\s*%", args):
            bad = True
        for base in re.findall(r"\(\s*%(\w+)", args):
            if base != "rip" and base not in safe:
                violations.append("secret_derived_memory_access")

    # AT&T syntax puts the destination last. Partial writes invalidate the full register.
    args = args.partition("#")[0].strip()
    if op.startswith(("cmp", "test", "push")) and not op.startswith("cmpxchg"):
        return bad
    if op.startswith(("mul", "imul")) and "," not in args:
        safe.difference_update(("rax", "rdx"))
    if op in ("cqto", "cltd", "cwd", "cdq", "cqo"):
        safe.discard("rdx")
    if op.startswith(("xchg", "xadd", "cmpxchg")):
        safe.clear()
    dst = re.search(r"(?:^|,\s*)%(\w+)$", args)
    if dst:
        reg = dst[1]
        full = re.sub(r"^(?:e)?(di|si|bp|sp|[abcd]x)l?$", r"r\1", reg)
        full = re.sub(r"^([abcd])[hl]$", r"r\1x", full)
        full = re.sub(r"^(r\d+)[dwb]$", r"\1", full)
        src = args.split(",")[0].strip()
        fixed = re.fullmatch(r"-?(?:0x[0-9a-f]+|[0-9]+)?\(%(\w+)\)", src)
        public = reg == full and (
            op in ("lea", "leaq") and fixed is not None and (fixed[1] == "rip" or fixed[1] in safe) or
            op in ("mov", "movq") and src.startswith("%") and src[1:] in safe or
            op in ("add", "addq", "sub", "subq") and src.startswith("$") and full in safe)
        if public:
            safe.add(full)
        else:
            safe.discard(full)
    return bad


def audit_asm_constant_time(obj_path: Path, fn_name: str, tc: Toolchain) -> dict:
    """Reject branch, division and indexed memory patterns, without inferring secrecy."""
    validate_c_identifier(fn_name, "fn_name")
    violations: list[str] = []
    count = 0
    arch = "unknown"
    try:
        with obj_path.open("rb") as obj:
            prefix = "_" if obj.read(4) == bytes.fromhex("cffaedfe") else ""
        dump = subprocess.run([str(tc.objdump), "-d", f"--disassemble-symbols={prefix}{fn_name}", "--no-show-raw-insn", str(obj_path.resolve())],
                              check=True, capture_output=True, text=True, timeout=30)
        listing = dump.stdout
        if dump.stderr.strip():
            violations.append(dump.stderr.strip())
    except (OSError, subprocess.SubprocessError) as exc:
        violations.append(str(exc))
        listing = ""
    fmt = re.search(r"file format ([^\n]+)", listing)
    if fmt:
        if re.search("arm64|aarch64", fmt[1]):
            arch = "aarch64"
        elif re.search("x86[-_]64", fmt[1]):
            arch = "x86_64"
    if arch == "unknown":
        violations.append("unsupported architecture")
    safe = {"x0", "x1", "x2", "sp"} if arch == "aarch64" else {"rdi", "rsi", "rdx", "rsp", "rbp"}
    inspect = _arm_instruction if arch == "aarch64" else _x86_instruction
    active = seen = returned = False
    for line in listing.splitlines():
        label = re.fullmatch(r"\s*[\da-fA-F]+ <(.+)>:", line)
        if label:
            active = label[1] in (fn_name, "_" + fn_name)
            if active and seen:
                violations.append("ambiguous function")
            seen |= active
            continue
        if not active or not line.strip():
            continue
        insn = re.fullmatch(r"\s*[\da-f]+:\s+([a-z][\w.]*)(.*)", line.lower())
        if not insn:
            violations.append(line)
            continue
        count += 1
        op, args = insn.groups()
        returned |= op in ("ret", "retq", "retaa", "retab")
        bad = inspect(op, args, safe, violations)
        if bad:
            violations.append(line.strip())
    if not count or not returned:
        violations.append("missing or incomplete function")
    return dict(constant_time_asm_verified=not violations, violations=violations,
                insn_count=count, arch=arch, proof_scope="static_machine_code_ct_audit")


def _sources(op: str, width: int):
    header = "#include <stdint.h>\nuint32_t kernel"
    if op == "ct_select_u32" and width in (4, 16, 32):
        header += "(uint32_t cond, uint32_t a, uint32_t b){"
        return (header + "return cond ? a : b;}",
                header + "uint32_t m = -(uint32_t)(cond != 0U); return (a & m) | (b & ~m);}")
    if op == "ct_lookup16" and width == 16:
        header += "(const uint8_t *tbl, uint32_t idx){return "
        ref = "".join(f"idx == {i} ? tbl[{i}] : " for i in range(16))
        rhs = " | ".join(f"(tbl[{i}] & -(uint32_t)(idx == {i}))" for i in range(16))
        return header + ref + "0;}", header + rhs + ";}"
    if op == "ct_memeq" and width in (16, 32):
        header += "(const uint8_t *a, const uint8_t *b){return "
        ref = " & ".join(f"(a[{i}] == b[{i}])" for i in range(width))
        rhs = " | ".join(f"(a[{i}] ^ b[{i}])" for i in range(width))
        return header + ref + ";}", header + "(" + rhs + ") == 0;}"
    raise ValueError("expected memeq (16/32), lookup16 (16) or select_u32 (scalar)")


def prove_constant_time_kernel(op: str, width_bytes: int, tc: Toolchain, out_dir: Path, *,
                               cpu: str = "apple-m5") -> dict:
    tc = replace(tc, cpu=cpu, arch=arch_for_cpu(cpu))
    lhs, rhs = _sources(op, width_bytes)
    out = validate_safe_out_dir(out_dir, [*proof_input_paths(tc), tc.objdump])
    out.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=out, prefix="ct-"))
    contracts = {}
    assumptions = ["Public buffer addresses. Static opcode checks do not prove hardware timing or data flow.",
                   "Only machine code in the generated object is audited. Recompilation with different flags or compilers is not covered."]
    layouts = {"direct": 0}
    symbol = "kernel"
    if op == "ct_memeq":
        layouts = {"disjoint": width_bytes, "identical": 0}
        symbol = "slices"
        assumptions.append("Two readable disjoint or identical windows")
    elif op == "ct_lookup16":
        assumptions.append("Readable 16-byte table and idx < 16")
    for name, delta in layouts.items():
        wrapper = (f"\nuint32_t slices(const uint8_t *p){{return kernel(p,p+{delta});}}"
                   if op == "ct_memeq" else "")
        n = 0 if op == "ct_select_u32" else width_bytes + delta
        ok, verdict = _prove_generated_pair(tc, lhs + wrapper, rhs + wrapper, symbol, n, root / name)
        contracts[name] = dict(verified=ok, verdict=verdict, bundle_dir=str(root / name) if ok else None)
    proved = all(c["verified"] for c in contracts.values())
    obj = root / "kernel.o"
    if proved:
        ir = root / next(iter(layouts)) / "b.ll"
        subprocess.run(tc.clang_base_flags() + ["-c", str(ir), "-o", str(obj)], check=True, timeout=30)
        audit = audit_asm_constant_time(obj, "kernel", tc)
    else:
        audit = dict(constant_time_asm_verified=False, violations=["lrat_proof_failed"],
                     insn_count=0, arch=tc.arch, proof_scope="static_machine_code_ct_audit")
    return dict(op=op, width_bytes=width_bytes, verified=proved and audit["constant_time_asm_verified"],
                lrat_verified=proved, ct_audit=audit, contracts=contracts, c_code=rhs,
                proof_scope="fixed_kernel_equivalence_and_static_opcode_audit", full_length_verified=False,
                assumptions=assumptions, bundle_dir=str(root) if proved else None)
