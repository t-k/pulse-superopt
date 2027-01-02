"""Fixed-window equivalence and conservative instruction-pattern checks."""
from dataclasses import replace
from pathlib import Path
import re
import subprocess
import tempfile

from .cegis_plug import proof_input_paths
from .reprove import validate_safe_out_dir
from .span_opt import _prove_generated_pair
from .toolchain import Toolchain, arch_for_cpu

OPS = ("ct_memeq", "ct_select_u32", "ct_lookup16")


def audit_asm_constant_time(obj_path: Path, fn_name: str, tc: Toolchain) -> dict:
    """Reject branch, division and indexed memory patterns, without inferring secrecy."""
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
        if arch == "aarch64":
            bad = (op.startswith(("b.", "bc.")) or
                   op in ("cbz", "cbnz", "tbz", "tbnz", "udiv", "sdiv", "bl", "blr", "br", "b") or
                   re.search(r"\[[^\]]*,\s*[wxzv]\d+", args))
        else:
            bad = ((op.startswith("j") and op not in ("jmp", "jmpq")) or op.startswith(("loop", "call")) or
                   re.fullmatch(r"i?div[bwlq]?", op) or re.search(r"\([^)]*,\s*%", args))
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
    assumptions = ["Public buffer addresses. Static opcode checks do not prove hardware timing or data flow."]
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
    return dict(op=op, width_bytes=width_bytes, verified=proved and audit["constant_time_asm_verified"],
                lrat_verified=proved, ct_audit=audit, contracts=contracts, c_code=rhs,
                proof_scope="fixed_kernel_equivalence_and_static_opcode_audit", full_length_verified=False,
                assumptions=assumptions, bundle_dir=str(root) if proved else None)
