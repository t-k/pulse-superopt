"""Machine-code level translation verification (`pulse-opt verify-asm`) via Z3 QF_BV.

Closes the LLVM IR -> machine-code backend trust gap for straight-line AArch64 kernels
by lifting actual `llvm-objdump -d` disassembly (with strict 4-byte address contiguity,
zero-unparsed-line, and zero-relocation checks) into QF_BV bitvector semantics and proving
equivalence against a byte-class specification over all 2^(8*W) inputs (fail-closed on
any unmodeled instruction, uninitialized register/flag read, or ABI violation).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .ir_pipeline import KernelArtifact, compile_kernel, validate_c_identifier
from .toolchain import Toolchain

_RelocTarget = tuple[str, str, int]
_Relocations = dict[int, tuple[str, _RelocTarget, bytes]]

ASM_VERIFY_SCHEMA = "popt-asm-verify-v1"

# Callee-saved registers in AAPCS64 (x19..x28, x29/fp, x30/lr; v8..v15 low 64b) must not be clobbered by leaf kernels.
_CALLEE_SAVED_REGS = frozenset(f"x{i}" for i in range(19, 31))
_CALLEE_SAVED_VREGS = frozenset(f"v{i}" for i in range(8, 16))


class UnsupportedAsmInsn(ValueError):
    """Fail-closed error raised whenever an unmodeled machine instruction or unsafe state occurs."""


@dataclass(frozen=True)
class AsmVerifyResult:
    schema: str
    status: str  # "VERIFIED_ASM" | "REFUTED_ASM" | "UNSUPPORTED_ASM" | "UNPROVED_REF"
    arch: str
    symbol: str
    width_bytes: int
    insn_count: int
    raw_code_sha256: str
    smt2_sha256: str | None
    spec_origin: str
    spec_kind: str
    hit_set_size: int
    use_site: str
    detail: str
    disasm: tuple[str, ...]

    def to_dict(self) -> dict:
        return dict(asdict(self), disasm=list(self.disasm), verified=self.verified)

    @property
    def verified(self) -> bool:
        return self.status == "VERIFIED_ASM"


_ALLOWED_AARCH64_PAGE_RELOCS = frozenset({"ARM64_RELOC_PAGE21", "R_AARCH64_ADR_PREL_PG_HI21"})
_ALLOWED_AARCH64_OFF_RELOCS = frozenset({"ARM64_RELOC_PAGEOFF12", "R_AARCH64_LDST128_ABS_LO12_NC"})
# Instruction relocations patch a whole instruction regardless of immediate size.
_RELOC_WIDTHS = {
    **dict.fromkeys(("R_AARCH64_ABS64", "R_AARCH64_PREL64", "ARM64_RELOC_UNSIGNED",
                     "IMAGE_REL_ARM64_ADDR64", "IMAGE_REL_BASED_DIR64", "DIR64"), 8),
    **dict.fromkeys((*_ALLOWED_AARCH64_PAGE_RELOCS, *_ALLOWED_AARCH64_OFF_RELOCS,
                     "R_AARCH64_ABS32", "R_AARCH64_PREL32", "R_AARCH64_CALL26", "R_AARCH64_JUMP26",
                     "R_AARCH64_CONDBR19", "R_AARCH64_TSTBR14", "R_AARCH64_LD_PREL_LO19",
                     "R_AARCH64_ADR_PREL_LO21", "R_AARCH64_ADR_PREL_PG_HI21_NC", "R_AARCH64_ADD_ABS_LO12_NC",
                     "R_AARCH64_LDST8_ABS_LO12_NC", "R_AARCH64_LDST16_ABS_LO12_NC",
                     "R_AARCH64_LDST32_ABS_LO12_NC", "R_AARCH64_LDST64_ABS_LO12_NC",
                     "ARM64_RELOC_BRANCH26", "IMAGE_REL_ARM64_ADDR32"), 4),
    "R_AARCH64_ABS16": 2, "R_AARCH64_PREL16": 2,
    "R_AARCH64_ABS8": 1, "R_AARCH64_PREL8": 1,
}
_ALLOWED_AARCH64_RO_SECTIONS_MACHO = frozenset({"__TEXT,__literal16", "__TEXT,__const"})


def _is_allowed_ro_section(sec_name: str, is_elf: bool) -> bool:
    if is_elf:
        return sec_name in (".rodata", ".rodata.cst16") or sec_name.startswith(".rodata.cst16.")
    return sec_name in _ALLOWED_AARCH64_RO_SECTIONS_MACHO


def _require_readonly_elf_section(objdump: Path, obj_path: Path, section: str) -> int:
    # Objdump labels both writable and immutable ELF data as DATA.
    try:
        result = subprocess.run([str(objdump.with_name("llvm-readelf")), "-SW", str(obj_path)],
                                capture_output=True, text=True, check=False)
    except (OSError, UnicodeError) as exc:
        raise UnsupportedAsmInsn(f"cannot verify read-only section {section!r}") from exc
    rows = re.findall(rf"^\s*\[ *[0-9]+\] +{re.escape(section)} +(.+)$", result.stdout, re.MULTILINE)
    fields = rows[0].split() if len(rows) == 1 else []
    if (result.returncode or result.stderr or len(fields) != 9 or fields[0] != "PROGBITS"
            or "A" not in fields[5] or not set(fields[5]) <= set("AMSGR")):
        raise UnsupportedAsmInsn(f"cannot verify read-only section {section!r}")
    alignment = int(fields[8]) if fields[8].isdecimal() else 0
    if alignment < 16 or alignment & (alignment - 1):
        raise UnsupportedAsmInsn("insufficient ELF constant section alignment")
    if "M" in fields[5]:
        stride = int(fields[4], 16) if re.fullmatch("[0-9a-fA-F]+", fields[4]) else 0
        if "S" in fields[5] or not stride or stride % 16:
            raise UnsupportedAsmInsn("unsafe mergeable constant section")
        return stride
    return 0


def _indexed_constants(objdump: Path, obj_path: Path, code: str, headers: str, is_elf: bool,
                       relocs: dict[int, tuple[str, str]], base: int,
                       start: int, end: int, sections: list[str]) -> dict[int, tuple[str, int, int, bool]]:
    """Resolve the relocation's actual symbol index, including unnamed ELF section symbols."""
    try:
        result = subprocess.run([str(objdump.with_name("llvm-readobj")), "--relocs", "--expand-relocs",
                                 "--symbols", str(obj_path)], capture_output=True, text=True, check=False)
    except (OSError, UnicodeError) as exc:
        raise UnsupportedAsmInsn("cannot inspect indexed relocations") from exc
    if result.returncode or result.stderr:
        raise UnsupportedAsmInsn("cannot inspect indexed relocations")
    def relocation_blocks(name: str) -> list[str]:
        prefix = r"\(\d+\) \.rela?" if is_elf else ""
        return re.findall(rf"^  Section {prefix}{re.escape(name)} \{{\n(.*?)^  \}}", result.stdout, re.M | re.S)

    def number(section: str, field: str) -> int:
        values = re.findall(rf"^    {field}: (0x[\da-fA-F]+|\d+)$", section, re.M)
        if len(values) != 1:
            raise UnsupportedAsmInsn(f"unverified relocation count: missing or ambiguous {field}")
        return int(values[0], 16 if values[0].startswith("0x") else 10)

    def expected_count(name: str) -> int:
        if not is_elf:
            matches = [sec for sec in sections if re.search(rf"^    Name: {re.escape(name)} \(", sec, re.M)]
            if len(matches) != 1:
                raise UnsupportedAsmInsn("unverified Mach-O relocation count")
            return number(matches[0], "RelocationCount")
        indices = re.findall(rf"^\s*(\d+)\s+{re.escape(name)}\s+", headers, re.M)
        if len(indices) != 1:
            raise UnsupportedAsmInsn("unverified ELF relocation count")
        count = 0
        for sec in sections:
            if not re.search(r"^    Type: SHT_RELA?\b", sec, re.M) or number(sec, "Info") != int(indices[0]):
                continue
            size, stride = number(sec, "Size"), number(sec, "EntrySize")
            if not stride or size % stride:
                raise UnsupportedAsmInsn("invalid ELF relocation count")
            count += size // stride
        return count

    blocks = relocation_blocks(code)
    records = [record for block in blocks for record in re.findall(r"^    Relocation \{\n(.*?)^    \}", block, re.M | re.S)]
    if len(records) != expected_count(code):
        raise UnsupportedAsmInsn("code relocation count mismatch")
    if not blocks and not relocs:
        return {}
    if len(blocks) != 1:
        raise UnsupportedAsmInsn("missing or ambiguous relocation section")
    symbols = re.findall(r"^  Symbol \{\n(.*?)^  \}", result.stdout, re.M | re.S)
    names = re.findall(r"^    Name: (.*) \(\d+\)$", result.stdout, re.M)
    if len(names) != len(symbols):
        raise UnsupportedAsmInsn("malformed symbol table")
    if not is_elf and relocs:
        with obj_path.open("rb") as stream:
            header = stream.read(32)
        if len(header) != 32:
            raise UnsupportedAsmInsn("missing Mach-O flags")
        subsections = int.from_bytes(header[24:28], "little") & 0x2000  # MH_SUBSECTIONS_VIA_SYMBOLS
    resolved = {}
    for record in records:
        offset = re.search(r"^      Offset: (0x[\da-fA-F]+)$", record, re.M)
        if not offset:
            raise UnsupportedAsmInsn("missing relocation offset")
        addr = base + int(offset[1], 16)
        if addr not in relocs:
            types = re.findall(r"^      Type: (\S+) \(", record, re.M)
            width = _RELOC_WIDTHS.get(types[0]) if len(types) == 1 else None
            if not is_elf:
                lengths = re.findall(r"^      Length: ([0-3])$", record, re.M)
                width = 1 << int(lengths[0]) if len(lengths) == 1 else None
            if addr < end and (width is None or addr + width > start):
                raise UnsupportedAsmInsn("unaccounted indexed code relocation")
            continue
        kind, target = relocs[addr]
        if not is_elf:
            pcrel = "1" if kind == "ARM64_RELOC_PAGE21" else "0"
            if (re.findall(r"^      Length: (.*)$", record, re.M) != ["2"]
                    or re.findall(r"^      PCRel: (.*)$", record, re.M) != [pcrel]):
                raise UnsupportedAsmInsn("invalid Mach-O relocation length or PC-relative flag")
        ref = re.search(r"^      Symbol: (\S+) \((\d+)\)$", record, re.M)
        if (not ref or addr in resolved or int(ref[2]) >= len(symbols)
                or not re.search(rf"^      Type: {re.escape(kind)} \(", record, re.M)):
            raise UnsupportedAsmInsn("unverified relocation symbol index")
        name, index = ref[1], int(ref[2])
        sym = symbols[index]
        sec = re.search(r"^    Section: (\S+) \((0x[\da-fA-F]+)\)$", sym, re.M)
        value = re.search(r"^    Value: (0x[\da-fA-F]+)$", sym, re.M)
        if not sec or not value or names[index] != name or names.count(name) != 1:
            raise UnsupportedAsmInsn("missing or ambiguous constant symbol")
        rows = re.findall(rf"^\s*(\d+)\s+{re.escape(sec[1])}\s+", headers, re.M)
        if len(rows) != 1 or int(rows[0]) + int(not is_elf) != int(sec[2], 16):
            raise UnsupportedAsmInsn("constant section index mismatch")
        if expected_count(sec[1]) or any(block.strip() for block in relocation_blocks(sec[1])):
            raise UnsupportedAsmInsn("indexed constant section contains relocation")
        addend = 0
        if is_elf:
            sym_type = re.search(r"^    Type: (None|Object|Section) \(", sym, re.M)
            add = re.search(r"^      Addend: (0x[\da-fA-F]+)$", record, re.M)
            if not add or "Binding: Local (0x0)" not in sym or not sym_type:
                raise UnsupportedAsmInsn("expected local ELF constant")
            addend = int(add[1], 16)
            section_name = sec[1]
        else:
            if re.search(r"^\s*(?:Private)?Extern(?:\s*:\s*Yes)?\s*$", sym, re.M) or "Type: Section (0xE)" not in sym:
                raise UnsupportedAsmInsn("expected local Mach-O constant")
            idx = int(rows[0])
            metadata = sections[idx] if idx < len(sections) else ""
            alignment = re.search(r"^    Alignment: (\d+)$", metadata, re.M)
            if (not alignment or int(alignment[1]) < 4 or f"    Index: {idx}\n" not in metadata
                    or "    Segment: __TEXT (" not in metadata or f"    Name: {sec[1]} (" not in metadata):
                raise UnsupportedAsmInsn("unverified Mach-O constant section alignment")
            # llvm-readobj reports flags & SECTION_TYPE separately from attributes.
            types = re.findall(r"^    Type: .* \((0x[\da-fA-F]+)\)$", metadata, re.M)
            if len(types) != 1 or int(types[0], 16) != {"__const": 0, "__literal16": 0xE}.get(sec[1]):
                raise UnsupportedAsmInsn("unsupported Mach-O constant section type")
            if subsections and sec[1] != "__literal16":
                for other in symbols:
                    origin = re.search(r"^    Section: .* \((0x[\da-fA-F]+)\)$", other, re.M)
                    address = re.search(r"^    Value: (0x[\da-fA-F]+)$", other, re.M)
                    if not origin or not address:
                        raise UnsupportedAsmInsn("cannot inspect Mach-O atom boundaries")
                    if int(origin[1], 16) == idx + 1 and 0 < int(address[1], 16) - int(value[1], 16) < 16:
                        raise UnsupportedAsmInsn("constant spans Mach-O atoms")
            section_name = "__TEXT," + sec[1]
        if ("+" in name or not _is_allowed_ro_section(section_name, is_elf)
                or target != name + (f"+0x{addend:x}" if addend else "")):
            raise UnsupportedAsmInsn("unverified constant relocation target")
        resolved[addr] = section_name, int(value[1], 16), addend, is_elf and sym_type[1] == "Section"
    if resolved.keys() != relocs.keys():
        raise UnsupportedAsmInsn("missing indexed relocation")
    return resolved


def _extract_section_bytes(objdump: Path, obj_path: Path, sec_name: str, is_elf: bool) -> tuple[int, bytes]:
    """Read raw section start address and bytes via `llvm-objdump -s --section=...`."""
    query_sec = sec_name if is_elf else sec_name.split(",", 1)[-1]
    res = subprocess.run(
        [str(objdump), "-s", f"--section={query_sec}", str(obj_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise UnsupportedAsmInsn(f"failed to dump read-only section {sec_name!r}: {res.stderr.strip()[:160]}")
    headers = subprocess.run([str(objdump), "--section-headers", str(obj_path)],
                             capture_output=True, text=True, check=False)
    sizes = re.findall(rf"^\s*\d+\s+{re.escape(query_sec)}\s+([0-9a-fA-F]+)\b", headers.stdout, re.M)
    if headers.returncode or len(sizes) != 1:
        raise UnsupportedAsmInsn(f"missing or ambiguous section size for {sec_name!r}")
    sec_start: int | None = None
    expected_addr: int | None = None
    buf = bytearray()
    in_sec = False
    for line in res.stdout.splitlines():
        if line.startswith("Contents of section "):
            in_sec = line.strip() == f"Contents of section {sec_name}:"
            continue
        if not in_sec:
            continue
        if not line.strip():
            continue
        data = re.split(r"\s{2,}", line.strip(), maxsplit=1)[0]
        m = re.fullmatch(r"([0-9a-fA-F]+)\s((?:[0-9a-fA-F]{8} ){0,3}(?:[0-9a-fA-F]{2}){1,4})", data)
        if not m:
            raise UnsupportedAsmInsn(f"malformed hex dump in section {sec_name!r}")
        addr = int(m.group(1), 16)
        hex_chunk = "".join(m.group(2).split())
        chunk_bytes = bytes.fromhex(hex_chunk)
        if sec_start is None:
            sec_start = addr
        elif expected_addr is not None and addr != expected_addr:
            raise UnsupportedAsmInsn(f"non-contiguous dump in section {sec_name!r}: 0x{expected_addr:x} -> 0x{addr:x}")
        expected_addr = addr + len(chunk_bytes)
        buf.extend(chunk_bytes)
    if sec_start is None or not buf:
        raise UnsupportedAsmInsn(f"empty or missing read-only section {sec_name!r}")
    if len(buf) != int(sizes[0], 16):
        raise UnsupportedAsmInsn(f"section size mismatch for {sec_name!r}")
    return sec_start, bytes(buf)


def _validate_object_header(obj_path: Path, machine: int) -> bool:
    """Return True for ELF and False for little-endian Mach-O64."""
    with obj_path.open("rb") as stream:
        header = stream.read(64)
    if header[:4] == b"\x7fELF":
        if len(header) < 64 or header[16:18] != b"\x01\x00" or header[4:6] != b"\x02\x01" or int.from_bytes(header[18:20], "little") != machine:
            raise UnsupportedAsmInsn(f"expected little-endian ELF64 machine {machine} for {obj_path.name}")
        return True
    if header[:4] == b"\xcf\xfa\xed\xfe":
        cpu = {183: 0x0100000C, 62: 0x01000007}.get(machine)
        if len(header) < 32 or int.from_bytes(header[4:8], "little") != cpu or int.from_bytes(header[12:16], "little") != 1:
            raise UnsupportedAsmInsn("expected matching Mach-O64 MH_OBJECT")
        return False
    raise UnsupportedAsmInsn(f"unsupported object file format magic {header[:4].hex()!r} for {obj_path.name}")


def _extract_strict_aarch64_disasm(
    objdump: Path, obj_path: Path, sym_name: str
) -> tuple[list[str], str, _Relocations]:
    """Proof-grade strict AArch64 disassembly extractor for a single symbol.

    Fail-closed guarantees:
    - Rejects any relocations except strictly verified AArch64 PAGE21/PAGEOFF12 (or ELF HI21/LO12)
      targeting local symbols inside read-only constant sections (`__TEXT,__literal16`,
      `__TEXT,__const`, `.rodata`, `.rodata.cst16`) that themselves have zero relocations.
    - Rejects any unparsed instruction/data line inside the target symbol body.
    - Verifies every AArch64 instruction is 4 bytes and addresses are strictly contiguous.
    - Returns `(normalized_disasm, raw_code_sha256, const_pool_relocs)` where `raw_code_sha256`
      binds BOTH the raw instruction bytes AND all resolved relocation records + 16B constants.
    """
    with tempfile.TemporaryDirectory() as directory:
        snapshot = Path(directory) / "input.o"
        snapshot.write_bytes(obj_path.read_bytes())
        return _extract_aarch64_snapshot(objdump, snapshot, sym_name)


def _extract_aarch64_snapshot(
    objdump: Path, obj_path: Path, sym_name: str
) -> tuple[list[str], str, _Relocations]:
    is_elf = _validate_object_header(obj_path, 183)
    target_sym = sym_name if is_elf else f"_{sym_name}"

    # 1. Disassemble target symbol strictly first so relocation checks are scoped to this symbol
    res = subprocess.run(
        [str(objdump), "-d", f"--disassemble-symbols={target_sym}", str(obj_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or f"<{target_sym}>:" not in res.stdout:
        raise UnsupportedAsmInsn(f"symbol {target_sym!r} not found in {obj_path.name}")
    out_txt = res.stdout

    sec_hdr_pat = re.compile(r"^Disassembly of section (.+):$")
    sym_hdr_pat = re.compile(rf"^([0-9a-fA-F]+)\s+<{re.escape(target_sym)}>:")
    any_sym_pat = re.compile(r"^[0-9a-fA-F]+\s+<[^>]+>:")
    insn_pat = re.compile(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{8})\s+(.*)$")

    cur_dis_sec = ""
    target_sec = ""
    in_sym = False
    sym_start_addr: int | None = None
    prev_addr: int | None = None
    disasm: list[str] = []
    insn_addrs: list[int] = []
    raw_bytes = bytearray()

    for line in out_txt.splitlines():
        m_sec = sec_hdr_pat.match(line)
        if m_sec:
            in_sym = False
            cur_dis_sec = m_sec.group(1)
            continue
        m_hdr = sym_hdr_pat.match(line)
        if m_hdr:
            if sym_start_addr is not None:
                raise UnsupportedAsmInsn(f"duplicate symbol header for {target_sym!r}")
            in_sym = True
            target_sec = cur_dis_sec
            sym_start_addr = int(m_hdr.group(1), 16)
            continue
        if not in_sym:
            continue
        if any_sym_pat.match(line):
            in_sym = False
            continue
        stripped = line.strip()
        if not stripped:
            continue
        m = insn_pat.match(line)
        if not m:
            raise UnsupportedAsmInsn(f"unparsed disassembly line inside symbol {target_sym!r}: {stripped}")
        addr = int(m.group(1), 16)
        word_hex = m.group(2).lower()
        body = m.group(3).split("//", 1)[0].split(";", 1)[0].strip()
        body_norm = re.sub(r"\s+", " ", body)
        if not body_norm:
            raise UnsupportedAsmInsn("empty instruction mnemonic")
        if prev_addr is None:
            if sym_start_addr is not None and addr != sym_start_addr:
                raise UnsupportedAsmInsn(
                    f"first instruction address 0x{addr:x} != symbol start 0x{sym_start_addr:x} in {target_sym!r}"
                )
        elif addr != prev_addr + 4:
            raise UnsupportedAsmInsn(
                f"non-contiguous AArch64 instruction address in {target_sym!r}: 0x{prev_addr:x} -> 0x{addr:x}"
            )
        prev_addr = addr
        raw_bytes.extend(int(word_hex, 16).to_bytes(4, "little"))
        insn_addrs.append(addr)
        disasm.append(body_norm)

    if not disasm or sym_start_addr is None or prev_addr is None:
        raise UnsupportedAsmInsn(f"symbol {target_sym!r} not found or empty in {obj_path.name}")
    sym_end_addr = prev_addr + 4

    def _norm_sec_name(sec_name: str) -> str:
        if is_elf:
            return sec_name
        return sec_name.split(",", 1)[-1]

    if not target_sec:
        raise UnsupportedAsmInsn("missing disassembly section")
    target_sec_norm = _norm_sec_name(target_sec)

    # 2. Inspect relocations scoped strictly to the target symbol's section and address range
    rel = subprocess.run([str(objdump), "-r", str(obj_path)], capture_output=True, text=True, check=False)
    if rel.returncode != 0 or rel.stderr:
        raise UnsupportedAsmInsn(f"failed to inspect relocations in {obj_path}: {rel.stderr.strip()[:200]}")
    headers = subprocess.run([str(objdump), "--section-headers", str(obj_path)], capture_output=True, text=True, check=False)
    bases = re.findall(rf"^\s*\d+\s+{re.escape(target_sec_norm)}\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\b", headers.stdout, re.M)
    if headers.returncode or headers.stderr or len(bases) != 1:
        raise UnsupportedAsmInsn("missing or ambiguous code section VMA")
    code_size, code_base = (int(value, 16) for value in bases[0])
    if sym_start_addr < code_base:
        raise UnsupportedAsmInsn("symbol precedes code section")
    if sym_start_addr % 4 or (sym_start_addr - code_base) % 4:
        raise UnsupportedAsmInsn("misaligned AArch64 function start")
    try:
        info = subprocess.run([str(objdump.with_name("llvm-readobj")), "--sections", "--symbols", str(obj_path)],
                              capture_output=True, text=True, check=False)
    except (OSError, UnicodeError) as exc:
        raise UnsupportedAsmInsn("cannot inspect code section alignment") from exc
    sections = re.findall(r"^  Section \{\n(.*?)^  \}", info.stdout, re.M | re.S)
    matches = [sec for sec in sections if re.search(rf"^    Name: {re.escape(target_sec_norm)} \(", sec, re.M)]
    field = "AddressAlignment" if is_elf else "Alignment"
    align = re.findall(rf"^    {field}: (\d+)$", matches[0], re.M) if len(matches) == 1 else []
    # Mach-O stores log2(alignment), ELF stores bytes.
    if info.returncode or info.stderr or len(align) != 1 or int(align[0]) < (4 if is_elf else 2):
        raise UnsupportedAsmInsn("unverified AArch64 code section alignment")
    if is_elf:
        alignment = int(align[0])
        if alignment & (alignment - 1):
            raise UnsupportedAsmInsn("invalid ELF code section alignment")
        flags = re.findall(r"^    Flags \[ \((0x[\da-fA-F]+)\)$", matches[0], re.M)
        bits = int(flags[0], 16) if len(flags) == 1 else 0
        # Require SHF_ALLOC | SHF_EXECINSTR and forbid SHF_MERGE | SHF_STRINGS.
        if (re.findall(r"^    Type: (.*)$", matches[0], re.M) != ["SHT_PROGBITS (0x1)"]
                or bits & 0x6 != 0x6 or bits & 0x30):
            raise UnsupportedAsmInsn("unsafe ELF code section type or flags")
    else:
        attrs = re.findall(r"^    Attributes \[ \((0x[\da-fA-F]+)\)$", matches[0], re.M)
        # llvm-readobj shifts Mach-O section attributes right by eight bits.
        if (re.findall(r"^    Segment: (\S+) \(", matches[0], re.M) != ["__TEXT"]
                or re.findall(r"^    Type: (.*)$", matches[0], re.M) != ["Regular (0x0)"]
                or len(attrs) != 1 or not int(attrs[0], 16) & 0x800004):
            raise UnsupportedAsmInsn("unsafe Mach-O code section segment, type or attributes")
    section_end = code_base + code_size
    expected_end = section_end
    found = False
    for sym in re.findall(r"^  Symbol \{\n(.*?)^  \}", info.stdout, re.M | re.S):
        if not re.search(rf"^    Section: {re.escape(target_sec_norm)} \(", sym, re.M):
            continue
        values = re.findall(r"^    Value: (0x[\da-fA-F]+)$", sym, re.M)
        if len(values) != 1:
            raise UnsupportedAsmInsn("invalid code symbol value")
        addr = int(values[0], 16)
        if not is_elf and addr > sym_start_addr:
            expected_end = min(expected_end, addr)
        if not re.search(rf"^    Name: {re.escape(target_sym)} \(\d+\)$", sym, re.M):
            continue
        if found or addr != sym_start_addr:
            raise UnsupportedAsmInsn("ambiguous or inconsistent code symbol")
        found = True
        if is_elf:
            sizes = re.findall(r"^    Size: (\d+)$", sym, re.M)
            if len(sizes) != 1:
                raise UnsupportedAsmInsn("missing ELF symbol size")
            expected_end = addr + int(sizes[0])
    if not found or sym_end_addr != expected_end or sym_end_addr > section_end:
        raise UnsupportedAsmInsn("disassembly does not cover the exact symbol span")

    code_relocs_by_addr: dict[int, tuple[str, str]] = {}
    ro_relocs_by_sec: dict[str, list[str]] = {}
    cur_sec = ""
    for rline in rel.stdout.splitlines():
        rs = rline.strip()
        m_sec = re.fullmatch(r"RELOCATION RECORDS FOR \[(.+)\]:", rs)
        if m_sec:
            cur_sec = m_sec.group(1)
            continue
        if rs.startswith("RELOCATION RECORDS"):
            raise UnsupportedAsmInsn(f"malformed relocation header: {rs}")
        m_rel = re.match(r"^([0-9a-fA-F]+)\s+([A-Z0-9_]+)\s+(.+)$", rs)
        if not m_rel:
            if cur_sec and rs and not rs.startswith("OFFSET"):
                raise UnsupportedAsmInsn(f"malformed relocation record: {rs}")
            continue
        if not cur_sec:
            raise UnsupportedAsmInsn(f"relocation without section: {rs}")
        r_addr = int(m_rel.group(1), 16)
        r_type = m_rel.group(2)
        r_target = m_rel.group(3).strip()
        cur_sec_norm = _norm_sec_name(cur_sec)
        if cur_sec_norm == target_sec_norm:
            r_addr += code_base
        if cur_sec_norm == target_sec_norm and r_addr < sym_end_addr:
            width = _RELOC_WIDTHS.get(r_type)
            if width is not None and r_addr + width <= sym_start_addr:
                continue
            if r_addr not in insn_addrs:
                raise UnsupportedAsmInsn(f"relocation outside instruction boundaries: {rs}")
            if r_type not in _ALLOWED_AARCH64_PAGE_RELOCS and r_type not in _ALLOWED_AARCH64_OFF_RELOCS:
                raise UnsupportedAsmInsn(f"unresolved code relocation in {obj_path.name} (not supported by verify-asm): {rs}")
            if r_addr in code_relocs_by_addr:
                raise UnsupportedAsmInsn(f"multiple relocations at code address 0x{r_addr:x}: {rs}")
            # Mach-O includes the encoded immediate in the relocation addend.
            if not is_elf:
                offset = r_addr - sym_start_addr
                word = int.from_bytes(raw_bytes[offset:offset + 4], "little")
                mask = 0x60FFFFE0 if r_type == "ARM64_RELOC_PAGE21" else 0x003FFC00
                if word & mask:
                    raise UnsupportedAsmInsn(f"nonzero embedded immediate at 0x{r_addr:x} for {r_type}")
            code_relocs_by_addr[r_addr] = (r_type, r_target)
        elif _is_allowed_ro_section(cur_sec, is_elf) or cur_sec_norm in ("__literal16", "__const"):
            ro_relocs_by_sec.setdefault(cur_sec_norm, []).append(rs)

    # 3. Resolve constant-pool relocations belonging to this symbol body
    const_pool_relocs: _Relocations = {}
    sym_reloc_addrs = [a for a in insn_addrs if a in code_relocs_by_addr]
    indexed = _indexed_constants(objdump, obj_path, target_sec_norm, headers.stdout, is_elf,
                                 code_relocs_by_addr, code_base, sym_start_addr, sym_end_addr, sections)
    if sym_reloc_addrs:
        merge_sizes = {}
        sec_cache: dict[str, tuple[int, bytes]] = {}
        addr_to_idx = {a: idx for idx, a in enumerate(insn_addrs)}
        for r_addr in sym_reloc_addrs:
            r_type, r_target = code_relocs_by_addr[r_addr]
            t_sec, t_sym_addr, addend, section_symbol = indexed[r_addr]
            t_sym = r_target.split("+", 1)[0]
            t_sec_norm = _norm_sec_name(t_sec)
            if t_sec_norm in ro_relocs_by_sec:
                raise UnsupportedAsmInsn(
                    f"read-only constant section {t_sec!r} contains relocation: {ro_relocs_by_sec[t_sec_norm][0]}"
                )
            if t_sec not in sec_cache:
                if is_elf:
                    merge_sizes[t_sec] = _require_readonly_elf_section(objdump, obj_path, t_sec)
                sec_cache[t_sec] = _extract_section_bytes(objdump, obj_path, t_sec, is_elf)
            sec_start, sec_bytes = sec_cache[t_sec]
            off = t_sym_addr + addend - (0 if is_elf else sec_start)
            if off % 16:
                raise UnsupportedAsmInsn("misaligned constant target")
            stride = merge_sizes.get(t_sec, 0)
            if stride and (len(sec_bytes) % stride or off % stride + 16 > stride or
                           (not section_symbol and (addend < 0 or t_sym_addr // stride != off // stride))):
                raise UnsupportedAsmInsn("constant load crosses mergeable entries")
            if off < 0 or off + 16 > len(sec_bytes):
                raise UnsupportedAsmInsn(
                    f"constant-pool target {r_target!r} offset {off}..{off + 16} out of bounds for {t_sec!r} ({len(sec_bytes)}B)"
                )
            c16 = sec_bytes[off : off + 16]
            kind_tag = "PAGE" if r_type in _ALLOWED_AARCH64_PAGE_RELOCS else "PAGEOFF"
            const_pool_relocs[addr_to_idx[r_addr]] = (kind_tag, (t_sec, t_sym, addend), c16)

    # Bind raw_code_sha256 to BOTH raw instruction bytes AND resolved constant-pool relocations + 16B values
    hasher = hashlib.sha256(bytes(raw_bytes))
    if const_pool_relocs:
        hasher.update(b"\x00RELOCS\x00")
        for idx in sorted(const_pool_relocs):
            ktag, tkey, c16 = const_pool_relocs[idx]
            hasher.update(json.dumps([idx, ktag, tkey], separators=(",", ":")).encode("utf-8"))
            hasher.update(c16)
    return disasm, hasher.hexdigest(), const_pool_relocs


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
    try:
        return int(s, 0)
    except ValueError as exc:
        raise UnsupportedAsmInsn(f"invalid immediate {tok!r}") from exc


def _bv_const(val: int, width: int) -> str:
    mask = (1 << width) - 1
    return f"(_ bv{val & mask} {width})"


def _split_operands(op_str: str) -> list[str]:
    """Split comma-separated assembly operands while keeping `[...]` brackets intact."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in op_str:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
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


def _parse_mov_wide_shift(shift_tok: str, width: int) -> int:
    """Strictly parse `lsl #N` for AArch64 `movz`/`movk`/`movn` (N in {0, 16} for 32-bit; {0, 16, 32, 48} for 64-bit)."""
    m = re.fullmatch(r"lsl\s+#(0x[0-9a-fA-F]+|\d+)", shift_tok.strip().lower())
    if not m:
        raise UnsupportedAsmInsn(f"unsupported movz/movk/movn shift modifier: {shift_tok!r}")
    sh = int(m.group(1), 0)
    allowed = (0, 16) if width == 32 else (0, 16, 32, 48)
    if sh not in allowed:
        raise UnsupportedAsmInsn(f"invalid movz/movk/movn shift amount {sh} for {width}-bit register")
    return sh


def _vreg_info(tok: str) -> tuple[str, int] | None:
    """Parse AArch64 SIMD/FP register token (`q0`..`q31`, `d0`..`d31`, `s0`..`s31`, `b0`..`b31`, `v0`..`v31`, `v0.16b`) -> `(canon_vN, bits)`."""
    t = tok.strip().lower().split(".", 1)[0]
    m = re.fullmatch(r"([vqdsb])(\d+)", t)
    if not m:
        return None
    idx = int(m.group(2))
    if not (0 <= idx <= 31):
        return None
    kind = m.group(1)
    bits = {"v": 128, "q": 128, "d": 64, "s": 32, "b": 8}[kind]
    return (f"v{idx}", bits)


def _norm_neon_op_and_arr(op: str, ops: list[str]) -> tuple[str, str | None]:
    """Normalize Apple (`cmeq.16b v0, v1, v2`) and ELF (`cmeq v0.16b, v1.16b, v2.16b`) NEON syntax."""
    if "." in op:
        base, arr = op.split(".", 1)
        return base, arr
    for o in ops:
        if "." in o:
            return op, o.strip().lower().split(".", 1)[1]
    return op, None


def _lane_extract(vec128: str, lane: int, lane_bits: int) -> str:
    lo = lane * lane_bits
    hi = lo + lane_bits - 1
    return f"((_ extract {hi} {lo}) {vec128})"


def _concat_lanes_le(lane_exprs: list[str]) -> str:
    """Concatenate lanes `[lane0, lane1, ...]` into little-endian SMT-LIB2 BitVec (lane0 is LSB)."""
    expr = lane_exprs[-1]
    for e in reversed(lane_exprs[:-1]):
        expr = f"(concat {expr} {e})"
    return expr


def _ctz_bv_expr(x: str, width: int) -> str:
    """Exact QF_BV count-trailing-zeros over `width`-bit BitVec `x` (returns `width` when `x == 0`)."""
    expr = _bv_const(width, width)
    for bit in range(width - 1, -1, -1):
        expr = f"(ite (= ((_ extract {bit} {bit}) {x}) #b1) {_bv_const(bit, width)} {expr})"
    return expr


def _clz_bv_expr(x: str, width: int) -> str:
    """Exact QF_BV count-leading-zeros over `width`-bit BitVec `x` (returns `width` when `x == 0`)."""
    expr = _bv_const(width, width)
    for bit in range(0, width):
        expr = f"(ite (= ((_ extract {bit} {bit}) {x}) #b1) {_bv_const(width - 1 - bit, width)} {expr})"
    return expr


def _rbit_bv_expr(x: str, width: int) -> str:
    """Exact QF_BV bit-reversal over `width`-bit BitVec `x`."""
    bits = [f"((_ extract {i} {i}) {x})" for i in range(width)]
    # Reverse: bit 0 becomes MSB
    expr = bits[0]
    for b in bits[1:]:
        expr = f"(concat {expr} {b})"
    return expr


def lift_aarch64_to_smt2(
    disasm: list[str] | tuple[str, ...],
    width_bytes: int,
    const_pool_relocs: _Relocations | None = None,
    is_darwin: bool = False,
) -> tuple[list[str], str]:
    """Symbolically execute straight-line AArch64 disassembly into QF_BV SMT2 definitions.

    Fail-closed invariants:
    - Only `x0` is initialized at entry (`base_ptr`); reading any undefined register (`x1..x30`)
      or undefined NZCV flag raises `UnsupportedAsmInsn`.
    - Loading from `[x0, #imm]` requires `regs["x0"] == "base_ptr"` (overwriting `x0`/`w0` invalidates it).
    - Callee-saved registers (`x19..x30`) cannot be written.
    - Immediate shift modifiers (`lsl #0` / `lsl #12` on `add`/`sub`/`cmp`) are strictly modeled or rejected.
    - Only bare `ret` (no explicit register operand) is accepted.
    """
    byte_vars = [f"b{i}" for i in range(width_bytes)]
    # P0-1: Only x0 is defined at entry; x1..x30, v0..v31, and NZCV start uninitialized (absent/None).
    regs: dict[str, str | _RelocTarget] = {"x0": "base_ptr"}
    vregs: dict[str, str] = {}
    flag_z: str | None = None
    flag_n: str | None = None
    flag_c: str | None = None
    flag_v: str | None = None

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
        if cname not in regs:
            raise UnsupportedAsmInsn(f"read of uninitialized register {tok!r}")
        val64 = regs[cname]
        if val64 == "base_ptr" or isinstance(val64, tuple):
            raise UnsupportedAsmInsn(f"pointer register {tok!r} used in non-address context")
        if w == 64:
            return (val64, 64)
        return (f"((_ extract 31 0) {val64})", 32)

    reserved = _CALLEE_SAVED_REGS | {"x18"}  # Platform register on multiple AArch64 ABIs.

    def write_reg(tok: str, expr: str, w: int) -> None:
        info = _reg_info(tok)
        if info is None:
            raise UnsupportedAsmInsn(f"unsupported destination register: {tok!r}")
        cname, rw = info
        if cname == "zr":
            return
        if cname in reserved:
            raise UnsupportedAsmInsn(f"write to reserved or callee-saved register {tok!r} is not supported")
        v = bind(expr, w)
        if rw == 32 or w == 32:
            # AArch64 writing to wD zero-extends to xD
            regs[cname] = bind(f"((_ zero_extend 32) {v})", 64)
        else:
            regs[cname] = v

    def read_vreg(tok: str) -> tuple[str, int]:
        info = _vreg_info(tok)
        if info is None:
            raise UnsupportedAsmInsn(f"unsupported SIMD register operand: {tok!r}")
        vname, bits = info
        if vname not in vregs:
            raise UnsupportedAsmInsn(f"read of uninitialized SIMD register {tok!r}")
        val128 = vregs[vname]
        if bits == 128:
            return (val128, 128)
        return (f"((_ extract {bits - 1} 0) {val128})", bits)

    def write_vreg(tok: str, expr: str, bits: int) -> None:
        info = _vreg_info(tok)
        if info is None:
            raise UnsupportedAsmInsn(f"unsupported destination SIMD register: {tok!r}")
        vname, _ = info
        if vname in _CALLEE_SAVED_VREGS:
            raise UnsupportedAsmInsn(f"write to callee-saved SIMD register {tok!r} is not supported")
        v = bind(expr, bits)
        if bits < 128:
            vregs[vname] = bind(f"((_ zero_extend {128 - bits}) {v})", 128)
        else:
            vregs[vname] = v

    def parse_addr(addr_tok: str) -> int:
        # P0-2: Ensure x0 still holds the untouched input buffer base pointer.
        if regs.get("x0") != "base_ptr":
            raise UnsupportedAsmInsn("input base register x0 was overwritten before memory load")
        m = re.fullmatch(r"\[\s*x0\s*(?:,\s*(#-?(?:0x[0-9a-fA-F]+|\d+)))?\s*\]", addr_tok.strip())
        if not m:
            raise UnsupportedAsmInsn(f"unsupported memory addressing mode: {addr_tok!r}")
        return _parse_imm(m.group(1)) if m.group(1) else 0

    def apply_reg_shift(expr: str, w: int, shift_tok: str) -> str:
        sm = re.fullmatch(r"(lsl|lsr|asr)\s+#(0x[0-9a-fA-F]+|\d+)", shift_tok.strip().lower())
        if not sm:
            raise UnsupportedAsmInsn(f"unsupported shift modifier: {shift_tok!r}")
        sop, simm = sm.group(1), int(sm.group(2), 0)
        if simm < 0 or simm >= w:
            raise UnsupportedAsmInsn(f"shift amount {simm} out of range for {w}-bit operand")
        sv = _bv_const(simm, w)
        if sop == "lsl":
            return f"(bvshl {expr} {sv})"
        if sop == "lsr":
            return f"(bvlshr {expr} {sv})"
        return f"(bvashr {expr} {sv})"

    def eval_rhs(tok: str, w: int, shift_tok: str | None = None, *, allow_imm_lsl12: bool = False) -> str:
        t = tok.strip()
        if t.startswith("#"):
            imm = _parse_imm(t)
            # P0-3: Never ignore shift_tok on immediate operands!
            if shift_tok is not None:
                if not allow_imm_lsl12:
                    raise UnsupportedAsmInsn(f"unsupported immediate shift modifier {shift_tok!r} on {tok!r}")
                sm = re.fullmatch(r"lsl\s+#(0x[0-9a-fA-F]+|\d+)", shift_tok.strip().lower())
                if not sm:
                    raise UnsupportedAsmInsn(f"unsupported immediate shift modifier: {shift_tok!r}")
                sh = int(sm.group(1), 0)
                if sh not in (0, 12):
                    raise UnsupportedAsmInsn(f"unsupported immediate lsl shift amount #{sh} (expected #0 or #12)")
                imm = imm << sh
            return _bv_const(imm, w)
        val, rw = read_reg(t)
        if rw != w:
            raise UnsupportedAsmInsn(f"operand width mismatch: {tok!r} ({rw}) vs {w}")
        if shift_tok:
            val = apply_reg_shift(val, w, shift_tok)
        return val

    def cond_expr(cond: str) -> str:
        c = cond.strip().lower()
        if c in ("al", "nv"):
            return "true"
        if c in ("mi", "pl"):
            if flag_n is None:
                raise UnsupportedAsmInsn(f"condition {cond!r} reads uninitialized N flag")
            return flag_n if c == "mi" else f"(not {flag_n})"
        if c in ("vs", "vc"):
            if flag_v is None:
                raise UnsupportedAsmInsn(f"condition {cond!r} reads uninitialized V flag")
            return flag_v if c == "vs" else f"(not {flag_v})"
        if c in ("eq", "ne"):
            if flag_z is None:
                raise UnsupportedAsmInsn(f"condition {cond!r} reads uninitialized Z flag")
            return flag_z if c == "eq" else f"(not {flag_z})"
        if c in ("hs", "cs", "lo", "cc"):
            if flag_c is None:
                raise UnsupportedAsmInsn(f"condition {cond!r} reads uninitialized C flag")
            return flag_c if c in ("hs", "cs") else f"(not {flag_c})"
        if c in ("hi", "ls"):
            if flag_c is None or flag_z is None:
                raise UnsupportedAsmInsn(f"condition {cond!r} reads uninitialized C/Z flag")
            return f"(and {flag_c} (not {flag_z}))" if c == "hi" else f"(or (not {flag_c}) {flag_z})"
        if c in ("lt", "ge"):
            if flag_n is None or flag_v is None:
                raise UnsupportedAsmInsn(f"condition {cond!r} reads uninitialized N/V flag")
            return f"(not (= {flag_n} {flag_v}))" if c == "lt" else f"(= {flag_n} {flag_v})"
        if c in ("gt", "le"):
            if flag_z is None or flag_n is None or flag_v is None:
                raise UnsupportedAsmInsn(f"condition {cond!r} reads uninitialized Z/N/V flag")
            return f"(and (not {flag_z}) (= {flag_n} {flag_v}))" if c == "gt" else f"(or {flag_z} (not (= {flag_n} {flag_v})))"
        raise UnsupportedAsmInsn(f"unsupported condition code: {cond!r}")

    reloc_map = const_pool_relocs or {}
    constants = {}
    for _, key, value in reloc_map.values():
        if not isinstance(key, tuple) or len(key) != 3:
            raise UnsupportedAsmInsn("expected structured constant relocation target")
        if not isinstance(value, (bytes, bytearray)) or len(value) != 16:
            raise UnsupportedAsmInsn("expected 16-byte constant")
        try:
            if constants.setdefault(key, bytes(value)) != bytes(value):
                raise UnsupportedAsmInsn("inconsistent constant relocation value")
        except TypeError as exc:
            raise UnsupportedAsmInsn("invalid constant relocation key") from exc
    consumed_relocs: set[int] = set()
    saw_ret = False
    for insn_idx, raw_line in enumerate(disasm):
        line = raw_line.strip()
        if not line:
            raise UnsupportedAsmInsn("empty instruction")
        parts = line.split(" ", 1)
        op = parts[0].lower()
        ops = _split_operands(parts[1]) if len(parts) > 1 else []

        if saw_ret:
            if line.lower() not in ("nop", "udf #0", "brk #0x1", "hint #0"):
                raise UnsupportedAsmInsn(f"unsupported instruction after ret: {line}")
            continue
        if op == "ret":
            if ops:
                raise UnsupportedAsmInsn(f"ret with explicit target register is not supported: {line}")
            saw_ret = True
            continue
        elif op == "nop" and not ops:
            continue
        elif op == "adrp" and len(ops) == 2:
            ri = _reg_info(ops[0])
            if ri is None or ri[1] != 64 or ri[0] == "zr" or ri[0] in reserved:
                raise UnsupportedAsmInsn(f"unsupported adrp destination register: {line}")
            rel_entry = reloc_map.get(insn_idx)
            if rel_entry is None or rel_entry[0] != "PAGE":
                raise UnsupportedAsmInsn(f"adrp without verified read-only PAGE relocation: {line}")
            regs[ri[0]] = rel_entry[1]
            consumed_relocs.add(insn_idx)
            continue
        elif op == "ldp" and len(ops) == 3:
            off = parse_addr(ops[2])
            i1 = _reg_info(ops[0])
            i2 = _reg_info(ops[1])
            if i1 is None or i2 is None or i1[1] != i2[1] or i1[0] == i2[0]:
                raise UnsupportedAsmInsn(f"unsupported ldp registers: {line}")
            nb = i1[1] // 8
            # Evaluate both loads before writing in case one destination is x0
            e1 = _mem_bytes_expr(byte_vars, off, nb)
            e2 = _mem_bytes_expr(byte_vars, off + nb, nb)
            write_reg(ops[0], e1, i1[1])
            write_reg(ops[1], e2, i2[1])
        elif op == "ldr" and len(ops) == 2:
            v1 = _vreg_info(ops[0])
            # Check if this is a verified 16B constant-pool load: `ldr qM, [xN]` / `ldr qM, [xN, #0]`
            m_cp = re.fullmatch(r"\[\s*(x\d+)\s*(?:,\s*#0x0|,\s*#0)?\s*\]", ops[1].strip().lower())
            if v1 is not None and v1[1] == 128 and m_cp and insn_idx in reloc_map:
                base_r = m_cp.group(1)
                rel_entry = reloc_map[insn_idx]
                if rel_entry[0] != "PAGEOFF":
                    raise UnsupportedAsmInsn(f"constant-pool ldr requires PAGEOFF relocation: {line}")
                expected_ptr = rel_entry[1]
                if regs.get(base_r) != expected_ptr:
                    raise UnsupportedAsmInsn(
                        f"constant-pool ldr base {base_r} ({regs.get(base_r)!r}) does not match relocation target {rel_entry[1]!r}"
                    )
                c16_val = int.from_bytes(constants[rel_entry[1]], "little")
                write_vreg(ops[0], _bv_const(c16_val, 128), 128)
                consumed_relocs.add(insn_idx)
                continue
            off = parse_addr(ops[1])
            i1 = _reg_info(ops[0])
            if i1 is not None:
                nb = i1[1] // 8
                write_reg(ops[0], _mem_bytes_expr(byte_vars, off, nb), i1[1])
            else:
                if v1 is None:
                    raise UnsupportedAsmInsn(f"unsupported ldr register: {line}")
                nb = v1[1] // 8
                write_vreg(ops[0], _mem_bytes_expr(byte_vars, off, nb), v1[1])
        elif op == "fmov" and len(ops) == 2:
            dst_g = _reg_info(ops[0])
            src_v = _vreg_info(ops[1])
            if dst_g is not None and src_v is not None and dst_g[1] == src_v[1]:
                sv, sb = read_vreg(ops[1])
                write_reg(ops[0], sv, sb)
            else:
                raise UnsupportedAsmInsn(f"unsupported fmov: {line}")
        elif op in ("ctz", "clz", "rbit") and len(ops) == 2:
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported {op} dst: {line}")
            sv, sw = read_reg(ops[1])
            if sw != dst_i[1]:
                raise UnsupportedAsmInsn(f"{op} width mismatch: {line}")
            if op == "ctz":
                write_reg(ops[0], _ctz_bv_expr(sv, sw), sw)
            elif op == "clz":
                write_reg(ops[0], _clz_bv_expr(sv, sw), sw)
            else:
                write_reg(ops[0], _rbit_bv_expr(sv, sw), sw)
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
            imm = _parse_imm(ops[1]) & 0xFFFF
            sh = _parse_mov_wide_shift(ops[2], dst_i[1]) if len(ops) == 3 else 0
            write_reg(ops[0], _bv_const(imm << sh, dst_i[1]), dst_i[1])
        elif op == "movk" and len(ops) in (2, 3):
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported movk dst: {line}")
            # P0-1: movk reads existing register value -> fails if uninitialized!
            cur, w = read_reg(ops[0])
            imm = _parse_imm(ops[1]) & 0xFFFF
            sh = _parse_mov_wide_shift(ops[2], w) if len(ops) == 3 else 0
            clear_mask = ~((0xFFFF) << sh)
            expr = f"(bvor (bvand {cur} {_bv_const(clear_mask, w)}) {_bv_const(imm << sh, w)})"
            write_reg(ops[0], expr, w)
        elif op == "movn" and len(ops) in (2, 3):
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported movn dst: {line}")
            imm = _parse_imm(ops[1]) & 0xFFFF
            sh = _parse_mov_wide_shift(ops[2], dst_i[1]) if len(ops) == 3 else 0
            write_reg(ops[0], _bv_const(~(imm << sh), dst_i[1]), dst_i[1])
        elif (
            op in ("orr", "and", "eor", "bic", "orn", "add", "sub", "mul", "lsl", "lsr", "asr", "umin", "umax", "smin", "smax")
            and len(ops) in (3, 4)
            and _reg_info(ops[0]) is not None
        ):
            dst_i = _reg_info(ops[0])
            if dst_i is None:
                raise UnsupportedAsmInsn(f"unsupported {op} dst: {line}")
            w = dst_i[1]
            a, aw = read_reg(ops[1])
            if aw != w:
                raise UnsupportedAsmInsn(f"width mismatch in {line}")
            b = eval_rhs(ops[2], w, ops[3] if len(ops) == 4 else None, allow_imm_lsl12=op in ("add", "sub"))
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
        elif op == "mvn" and len(ops) in (2, 3) and "." not in ops[0]:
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
        elif (op == "cmp" and len(ops) in (2, 3)) or (op in ("ccmp", "ccmn") and len(ops) == 4):
            a, w = read_reg(ops[0])
            guard = None
            nzcv = 0
            if op == "cmp":
                b = eval_rhs(ops[1], w, ops[2] if len(ops) == 3 else None, allow_imm_lsl12=True)
            else:
                guard = cond_expr(ops[3])  # Read the old flags before replacing any of them.
                if ops[1].startswith("#") and not 0 <= _parse_imm(ops[1]) <= 31:
                    raise UnsupportedAsmInsn(f"invalid imm5: {line}")
                nzcv = _parse_imm(ops[2])
                if not ops[2].startswith("#") or not 0 <= nzcv <= 15:
                    raise UnsupportedAsmInsn(f"invalid NZCV: {line}")
                b = eval_rhs(ops[1], w)

            adding = op == "ccmn"
            arithmetic = "bvadd" if adding else "bvsub"
            res = bind(f"({arithmetic} {a} {b})", w)
            msb = f"(_ extract {w - 1} {w - 1})"
            overflow_signs = "=" if adding else "distinct"
            computed = (
                f"(= ({msb} {res}) #b1)",
                f"(= {res} {_bv_const(0, w)})",
                f"(bvult {res} {a})" if adding else f"(bvuge {a} {b})",
                f"(and ({overflow_signs} ({msb} {a}) ({msb} {b})) (distinct ({msb} {a}) ({msb} {res})))",
            )
            if guard is None:
                flag_n, flag_z, flag_c, flag_v = map(bind_bool, computed)
            else:
                flag_n, flag_z, flag_c, flag_v = (
                    bind_bool(f"(ite {guard} {expr} {'true' if nzcv & mask else 'false'})")
                    for expr, mask in zip(computed, (8, 4, 2, 1))
                )
        elif op in ("cset", "csetm") and len(ops) == 2:
            dst_i = _reg_info(ops[0])
            if dst_i is None or ops[1].lower() in ("al", "nv"):
                raise UnsupportedAsmInsn(f"unsupported {op}: {line}")
            w = dst_i[1]
            c_e = cond_expr(ops[1])
            value = _bv_const(1 if op == "cset" else -1, w)
            write_reg(ops[0], f"(ite {c_e} {value} {_bv_const(0, w)})", w)
        elif (op in ("csel", "csinc", "csinv", "csneg") and len(ops) == 4) or (
            op in ("cinc", "cinv", "cneg") and len(ops) == 3
        ):
            alias = len(ops) == 3
            dst_i = _reg_info(ops[0])
            if dst_i is None or (alias and ops[-1].lower() in ("al", "nv")):
                raise UnsupportedAsmInsn(f"unsupported {op}: {line}")
            w = dst_i[1]
            v1, w1 = read_reg(ops[1])
            v2, w2 = (v1, w1) if alias else read_reg(ops[2])
            if w1 != w or w2 != w:
                raise UnsupportedAsmInsn(f"{op} width mismatch: {line}")
            c_e = cond_expr(ops[-1])
            if op in ("csinc", "cinc"):
                v2 = f"(bvadd {v2} {_bv_const(1, w)})"
            elif op in ("csinv", "cinv"):
                v2 = f"(bvnot {v2})"
            elif op in ("csneg", "cneg"):
                v2 = f"(bvneg {v2})"
            if alias:
                v1, v2 = v2, v1
            write_reg(ops[0], f"(ite {c_e} {v1} {v2})", w)
        else:
            # AArch64 NEON vector instructions (supports both Apple `op.16b v0, ...` and ELF `op v0.16b, ...`)
            nop, arr = _norm_neon_op_and_arr(op, ops)
            def _check_arr(tok: str, expected: str) -> None:
                if "." in tok and tok.strip().lower().split(".", 1)[1] != expected:
                    raise UnsupportedAsmInsn(f"mismatched NEON arrangement on {tok!r} (expected .{expected}): {line}")

            if nop == "movi" and arr == "16b" and len(ops) == 2 and ops[1].strip().startswith("#"):
                _check_arr(ops[0], "16b")
                imm8 = _parse_imm(ops[1]) & 0xFF
                rep = _bv_const(sum(imm8 << (8 * k) for k in range(16)), 128)
                write_vreg(ops[0], rep, 128)
            elif nop in ("mvn", "not") and arr in ("16b", "8b") and len(ops) == 2:
                _check_arr(ops[0], arr)
                _check_arr(ops[1], arr)
                va, _ = read_vreg(ops[1])
                vbits = 128 if arr == "16b" else 64
                if vbits == 64:
                    va = f"((_ extract 63 0) {va})"
                write_vreg(ops[0], f"(bvnot {va})", vbits)
            elif nop in ("orr", "and", "eor", "bic") and arr == "16b" and len(ops) == 3:
                for tok in ops:
                    _check_arr(tok, "16b")
                va, _ = read_vreg(ops[1])
                vb, _ = read_vreg(ops[2])
                if nop == "orr":
                    write_vreg(ops[0], f"(bvor {va} {vb})", 128)
                elif nop == "and":
                    write_vreg(ops[0], f"(bvand {va} {vb})", 128)
                elif nop == "eor":
                    write_vreg(ops[0], f"(bvxor {va} {vb})", 128)
                else:
                    write_vreg(ops[0], f"(bvand {va} (bvnot {vb}))", 128)
            elif nop in ("add", "sub") and arr == "16b" and len(ops) == 3:
                for tok in ops:
                    _check_arr(tok, "16b")
                va, _ = read_vreg(ops[1])
                vb, _ = read_vreg(ops[2])
                bv_op = "bvadd" if nop == "add" else "bvsub"
                lanes = [f"({bv_op} {_lane_extract(va, i, 8)} {_lane_extract(vb, i, 8)})" for i in range(16)]
                write_vreg(ops[0], _concat_lanes_le(lanes), 128)
            elif nop in ("cmeq", "cmhi", "cmhs", "cmgt", "cmge", "cmlt", "cmle", "cmtst") and arr == "16b" and len(ops) == 3:
                _check_arr(ops[0], "16b")
                _check_arr(ops[1], "16b")
                va, _ = read_vreg(ops[1])
                is_zero_cmp = ops[2].strip() in ("#0", "#0x0")
                if is_zero_cmp and nop not in ("cmeq", "cmgt", "cmge", "cmlt", "cmle"):
                    raise UnsupportedAsmInsn(f"immediate #0 is not valid for {nop}: {line}")
                if not is_zero_cmp and nop in ("cmlt", "cmle"):
                    raise UnsupportedAsmInsn(f"{nop} only supports immediate #0: {line}")
                if not is_zero_cmp:
                    _check_arr(ops[2], "16b")
                vb = _bv_const(0, 128) if is_zero_cmp else read_vreg(ops[2])[0]
                lanes = []
                for i in range(16):
                    la = _lane_extract(va, i, 8)
                    lb = _lane_extract(vb, i, 8)
                    if nop == "cmeq":
                        cond = f"(= {la} {lb})"
                    elif nop == "cmhi":
                        cond = f"(bvugt {la} {lb})"
                    elif nop == "cmhs":
                        cond = f"(bvuge {la} {lb})"
                    elif nop == "cmgt":
                        cond = f"(bvsgt {la} {lb})"
                    elif nop == "cmge":
                        cond = f"(bvsge {la} {lb})"
                    elif nop == "cmlt":
                        cond = f"(bvslt {la} {lb})"
                    elif nop == "cmle":
                        cond = f"(bvsle {la} {lb})"
                    else:
                        cond = f"(not (= (bvand {la} {lb}) (_ bv0 8)))"
                    lanes.append(f"(ite {cond} (_ bv255 8) (_ bv0 8))")
                write_vreg(ops[0], _concat_lanes_le(lanes), 128)
            elif nop == "ushr" and arr == "16b" and len(ops) == 3 and ops[2].strip().startswith("#"):
                _check_arr(ops[0], "16b")
                _check_arr(ops[1], "16b")
                sh = _parse_imm(ops[2])
                if not (1 <= sh <= 8):
                    raise UnsupportedAsmInsn(f"invalid ushr.16b shift #{sh}: {line}")
                va, _ = read_vreg(ops[1])
                lanes = [f"(bvlshr {_lane_extract(va, i, 8)} (_ bv{sh} 8))" for i in range(16)]
                write_vreg(ops[0], _concat_lanes_le(lanes), 128)
            elif nop in ("ext", "zip1", "zip2", "uzp1", "uzp2") and arr == "16b" and len(ops) == (4 if nop == "ext" else 3):
                if not all(re.fullmatch(r"v[0-9]+(?:\.16b)?", reg) for reg in ops[:3]):
                    raise UnsupportedAsmInsn(f"invalid shuffle registers: {line}")
                a, b = (read_vreg(reg)[0] for reg in ops[1:3])
                if nop == "ext":
                    if not re.fullmatch(r"#(?:0x[0-9a-f]+|[0-9]+)", ops[3]):
                        raise UnsupportedAsmInsn(f"invalid ext immediate: {line}")
                    start = _parse_imm(ops[3])
                    if not 0 <= start < 16:
                        raise UnsupportedAsmInsn(f"ext immediate out of range: {line}")
                    lanes = [_lane_extract(f"(concat {b} {a})", start + i, 8) for i in range(16)]
                else:
                    half = int(nop[-1]) - 1
                    if nop.startswith("zip"):
                        lanes = [_lane_extract(v, 8 * half + i, 8) for i in range(8) for v in (a, b)]
                    else:
                        lanes = [_lane_extract(v, 2 * i + half, 8) for v in (a, b) for i in range(8)]
                write_vreg(ops[0], _concat_lanes_le(lanes), 128)
            elif nop == "tbl" and arr == "16b" and len(ops) == 3:
                table = re.fullmatch(r"\{\s*v([0-9]+)(?:\.16b)?(?:\s*,\s*v([0-9]+)(?:\.16b)?)?\s*\}", ops[1])
                if not table or not all(re.fullmatch(r"v[0-9]+(?:\.16b)?", reg) for reg in ops[::2]):
                    raise UnsupportedAsmInsn(f"unsupported tbl operands: {line}")
                if table[2] and int(table[2]) != (int(table[1]) + 1) % 32:
                    raise UnsupportedAsmInsn(f"nonconsecutive tbl registers: {line}")
                vectors = [read_vreg("v" + n)[0] for n in table.groups() if n]
                vidx, _ = read_vreg(ops[2])
                tbl_bytes = [bind(_lane_extract(v, k, 8), 8) for v in vectors for k in range(16)]
                lanes = []
                for i in range(16):
                    idx_b = bind(_lane_extract(vidx, i, 8), 8)
                    # Architecturally: if index >= table length, result byte is 0
                    sel = "(_ bv0 8)"
                    for k in reversed(range(len(tbl_bytes))):
                        sel = f"(ite (= {idx_b} (_ bv{k} 8)) {tbl_bytes[k]} {sel})"
                    lanes.append(sel)
                write_vreg(ops[0], _concat_lanes_le(lanes), 128)
            elif nop == "shrn" and arr == "8b" and len(ops) == 3 and ops[2].strip().startswith("#"):
                _check_arr(ops[0], "8b")
                _check_arr(ops[1], "8h")
                sh = _parse_imm(ops[2])
                if not (1 <= sh <= 8):
                    raise UnsupportedAsmInsn(f"invalid shrn.8b shift #{sh}: {line}")
                va, _ = read_vreg(ops[1])
                lanes = [
                    f"((_ extract {sh + 7} {sh}) {_lane_extract(va, i, 16)})"
                    for i in range(8)
                ]
                write_vreg(ops[0], _concat_lanes_le(lanes), 64)
            elif nop == "umaxv" and arr in ("16b", "4s") and len(ops) == 2:
                dst_v = _vreg_info(ops[0])
                lbits = 8 if arr == "16b" else 32
                if dst_v is None or dst_v[1] != lbits:
                    raise UnsupportedAsmInsn(f"mismatched umaxv.{arr} destination width: {line}")
                _check_arr(ops[1], arr)
                va, _ = read_vreg(ops[1])
                nlanes = 16 if arr == "16b" else 4
                acc = _lane_extract(va, 0, lbits)
                for i in range(1, nlanes):
                    li = _lane_extract(va, i, lbits)
                    acc = bind(f"(ite (bvugt {li} {acc}) {li} {acc})", lbits)
                write_vreg(ops[0], acc, lbits)
            elif nop == "addv" and arr == "16b" and len(ops) == 2:
                dst_v = _vreg_info(ops[0])
                if dst_v is None or dst_v[1] != 8:
                    raise UnsupportedAsmInsn(f"mismatched addv.16b destination width: {line}")
                _check_arr(ops[1], "16b")
                va, _ = read_vreg(ops[1])
                acc = _lane_extract(va, 0, 8)
                for i in range(1, 16):
                    acc = bind(f"(bvadd {acc} {_lane_extract(va, i, 8)})", 8)
                write_vreg(ops[0], acc, 8)
            elif nop == "cnt" and arr in ("16b", "8b") and len(ops) == 2:
                _check_arr(ops[0], arr)
                _check_arr(ops[1], arr)
                va, _ = read_vreg(ops[1])
                nlanes = 16 if arr == "16b" else 8
                lanes = []
                for i in range(nlanes):
                    lb = bind(_lane_extract(va, i, 8), 8)
                    pop = "((_ zero_extend 7) ((_ extract 0 0) " + lb + "))"
                    for bit_idx in range(1, 8):
                        pop = f"(bvadd {pop} ((_ zero_extend 7) ((_ extract {bit_idx} {bit_idx}) {lb})))"
                    lanes.append(bind(pop, 8))
                write_vreg(ops[0], _concat_lanes_le(lanes), 128 if arr == "16b" else 64)
            else:
                raise UnsupportedAsmInsn(f"unmodeled AArch64 instruction: {line}")

    if not saw_ret:
        raise UnsupportedAsmInsn("disassembly ended without `ret` instruction")
    unconsumed = set(reloc_map.keys()) - consumed_relocs
    if unconsumed:
        raise UnsupportedAsmInsn(f"unconsumed constant-pool relocation(s) at instruction index(es): {sorted(unconsumed)}")
    ret_w0, _ = read_reg("w0")
    return defs, ret_w0


def _spec_smt2_for_byte_class(hit_set: set[int] | frozenset[int], width_bytes: int, kind: str) -> str:
    """Build exact QF_BV 32-bit specification expression over symbolic bytes `b0..b{W-1}`."""
    if not isinstance(width_bytes, int) or isinstance(width_bytes, bool) or not (1 <= width_bytes <= 64):
        raise UnsupportedAsmInsn(f"invalid width_bytes for verify-asm: {width_bytes!r}")
    for b in hit_set:
        if not isinstance(b, int) or isinstance(b, bool) or not (0 <= b <= 255):
            raise UnsupportedAsmInsn(f"hit_set contains out-of-range byte value: {b!r}")

    def byte_hit(bvar: str) -> str:
        if not hit_set:
            return "false"
        if hit_set == set(range(256)):
            return "true"
        if hit_set == set(range(0x80, 0x100)):
            return f"(bvuge {bvar} (_ bv128 8))"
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
    if kind == "match_mask" and width_bytes <= 32:
        terms = [f"(ite {h} (_ bv{1 << i} 32) (_ bv0 32))" for i, h in enumerate(hits)]
        acc = terms[0]
        for t in terms[1:]:
            acc = f"(bvor {acc} {t})"
        return acc
    raise UnsupportedAsmInsn(f"unsupported spec kind/width for verify-asm: kind={kind!r}, width={width_bytes}")


def verify_asm_against_spec(
    *,
    disasm: list[str] | tuple[str, ...],
    raw_code_sha256: str,
    symbol: str,
    arch: str,
    width_bytes: int,
    hit_set: set[int] | frozenset[int],
    kind: str,
    spec_origin: str = "explicit_spec",
    use_site: str = "none",
    const_pool_relocs: _Relocations | None = None,
    is_darwin: bool = False,
) -> AsmVerifyResult:
    """Verify AArch64 or x86-64 machine code disassembly against a byte-class specification using Z3 QF_BV."""
    disasm_snap = tuple(disasm)
    hit_set_snap = frozenset(hit_set)
    disasm = disasm_snap
    hit_set = hit_set_snap
    relocations = tuple((index, (kind_tag, target, bytes(data) if isinstance(data, bytearray) else data))
                        for index, (kind_tag, target, data) in (const_pool_relocs or {}).items())
    arch_norm = "x86_64" if arch.lower() in ("x86_64", "x86-64", "amd64") else arch.lower()
    if arch_norm not in ("aarch64", "x86_64"):
        return AsmVerifyResult(
            schema=ASM_VERIFY_SCHEMA,
            status="UNSUPPORTED_ASM",
            arch=arch,
            symbol=symbol,
            width_bytes=width_bytes,
            insn_count=len(disasm),
            raw_code_sha256=raw_code_sha256,
            smt2_sha256=None,
            spec_origin=spec_origin,
            spec_kind=kind,
            hit_set_size=len(hit_set),
            use_site=use_site,
            detail=f"machine-code QF_BV lifting supports aarch64 and x86_64 (got {arch})",
            disasm=tuple(disasm),
        )
    req_isa: list[str] = []
    try:
        # Validate width_bytes, hit_set, and kind BEFORE lifting or probing Z3.
        spec_expr = _spec_smt2_for_byte_class(hit_set, width_bytes, kind)
        if arch_norm == "aarch64":
            defs, ret_w0 = lift_aarch64_to_smt2(disasm, width_bytes, const_pool_relocs=dict(relocations), is_darwin=is_darwin)
        else:
            if relocations:
                raise UnsupportedAsmInsn("unsupported x86_64 constant-pool relocations")
            from .asm_verify_x86 import lift_x86_64_to_smt2

            x86_out = lift_x86_64_to_smt2(disasm, width_bytes)
            defs, ret_w0, req_isa = x86_out.defs, x86_out.ret_eax, x86_out.required_isa_features
    except UnsupportedAsmInsn as exc:
        return AsmVerifyResult(
            schema=ASM_VERIFY_SCHEMA,
            status="UNSUPPORTED_ASM",
            arch=arch,
            symbol=symbol,
            width_bytes=width_bytes,
            insn_count=len(disasm),
            raw_code_sha256=raw_code_sha256,
            smt2_sha256=None,
            spec_origin=spec_origin,
            spec_kind=kind,
            hit_set_size=len(hit_set),
            use_site=use_site,
            detail=str(exc),
            disasm=tuple(disasm),
        )

    z3_bin = shutil.which("z3")
    if not z3_bin:
        raise RuntimeError("z3 not found in PATH (required for verify-asm)")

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

    try:
        res = subprocess.run([z3_bin, "-in"], input=smt_text, capture_output=True, text=True, timeout=30, check=False)
    except subprocess.TimeoutExpired as exc:
        res = subprocess.CompletedProcess(exc.cmd, 1, "", f"timeout after {exc.timeout}s")
    out = (res.stdout + "\n" + res.stderr).strip()
    answer = res.stdout.strip()
    if res.returncode == 0 and answer == "unsat":
        return AsmVerifyResult(
            schema=ASM_VERIFY_SCHEMA,
            status="VERIFIED_ASM",
            arch=arch,
            symbol=symbol,
            width_bytes=width_bytes,
            insn_count=len(disasm),
            raw_code_sha256=raw_code_sha256,
            smt2_sha256=smt_sha,
            spec_origin=spec_origin,
            spec_kind=kind,
            hit_set_size=len(hit_set),
            use_site=use_site,
            detail=(
                f"Z3 QF_BV proved all 2^{8 * width_bytes} inputs match {spec_origin} "
                f"({kind}, |S|={len(hit_set)}, {len(disasm)} {arch_norm} insns"
                + (f", isa={','.join(req_isa)}" if req_isa else "")
                + "; TCB: objdump+lifter+spec+Z3)"
            ),
            disasm=tuple(disasm),
        )
    if res.returncode == 0 and answer == "sat":
        return AsmVerifyResult(
            schema=ASM_VERIFY_SCHEMA,
            status="REFUTED_ASM",
            arch=arch,
            symbol=symbol,
            width_bytes=width_bytes,
            insn_count=len(disasm),
            raw_code_sha256=raw_code_sha256,
            smt2_sha256=smt_sha,
            spec_origin=spec_origin,
            spec_kind=kind,
            hit_set_size=len(hit_set),
            use_site=use_site,
            detail="Z3 QF_BV found counterexample where emitted machine code disagrees with specification",
            disasm=tuple(disasm),
        )
    return AsmVerifyResult(
        schema=ASM_VERIFY_SCHEMA,
        status="UNSUPPORTED_ASM",
        arch=arch,
        symbol=symbol,
        width_bytes=width_bytes,
        insn_count=len(disasm),
        raw_code_sha256=raw_code_sha256,
        smt2_sha256=smt_sha,
        spec_origin=spec_origin,
        spec_kind=kind,
        hit_set_size=len(hit_set),
        use_site=use_site,
        detail=f"z3 solver error: {out[:200]}",
        disasm=tuple(disasm),
    )


def _equal_verdict(stdout: str, mode: str) -> bool:
    verdicts = [line.strip() for line in stdout.splitlines() if line.strip().startswith("verdict:")]
    return verdicts == [f"verdict: Equal ({mode})"]


def verify_asm_from_source(
    *,
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    width_bytes: int = 16,
    use_site: str = "none",
    include_dirs: list[Path] | None = None,
    ref_source_path: Path | None = None,
    ref_fn_name: str | None = None,
) -> AsmVerifyResult:
    """Compile C kernel to object code, strictly disassemble, and verify machine code via Z3 QF_BV.

    By default, the byte-class spec is probed from `source_path:fn_name` (`self_probed_byte_truth_table`).
    Pass `ref_source_path` / `ref_fn_name` to bind the spec to a separate scalar reference implementation.
    Note: object code is compiled with `pulse-opt`'s configured clang, not a pre-built project binary.
    """
    from .g1_synth import extract_byte_truth_table

    validate_c_identifier(fn_name, "fn_name")
    spec_src = ref_source_path or source_path
    spec_fn = fn_name if ref_fn_name is None else ref_fn_name
    validate_c_identifier(spec_fn, "ref_fn_name")
    spec_origin = (
        f"reference_source:{spec_src.name}:{spec_fn} (compiled by pulse-opt toolchain, not project build)"
        if (ref_source_path is not None or ref_fn_name is not None)
        else "self_probed_byte_truth_table (compiled by pulse-opt toolchain, not project build)"
    )
    from .reprove import decode_make_dependencies, snapshot_inputs

    def scan(src: Path, host: bool, *, generated: bool = False) -> set[Path]:
        # Include the headers added by the generated probe or kernel wrapper.
        headers = ("stdint.h", "stdio.h", "string.h") if host else ("stddef.h", "stdint.h")
        flags = tc.clang_host_flags() if host else tc.clang_base_flags()
        includes = [] if generated else [f"-I{src.parent}", *(f"-I{d.resolve()}" for d in include_dirs or [])]
        cmd = [*flags, *includes, "-M", "-MT", "popt", "-MF", "-", "-include", str(src), "-x", "c", "-"]
        result = subprocess.run(cmd, input="".join(f"#include <{h}>\n" for h in headers), capture_output=True, text=True)
        deps = set(decode_make_dependencies(result.stdout))
        if result.returncode or src not in deps:
            raise ValueError(f"cannot determine compilation dependencies: {result.stderr[:240]}")
        return deps

    def snapshot() -> tuple[dict[tuple[Path, bool], set[Path]], dict[Path, bytes]]:
        deps = {(src, False): scan(src, False) for src in {source_path, spec_src}}
        deps[spec_src, True] = scan(spec_src, True)
        return deps, snapshot_inputs(list(set().union(*deps.values())))

    def check_dependencies(depfile: Path, src: Path, host: bool, wrapper: Path | None = None,
                           overlay_manifest: Path | None = None) -> None:
        paths = decode_make_dependencies(depfile.read_text())
        resolved = [p.resolve() for p in paths]
        ignored = {overlay_manifest.resolve()} if overlay_manifest is not None else set()
        if wrapper is not None:
            wrapper_res = wrapper.resolve()
            matches = [p for p in resolved if p == wrapper_res]
        else:
            matches = [p for p in resolved if p.name == "probe.c"]
        if len(matches) != 1:
            raise ValueError(f"compilation dependencies missing target source for {src} ({depfile.name})")
        ignored.add(matches[0])
        actual = {p for p in resolved if p not in ignored}
        expected = {p.resolve() for p in dependencies[src, host]}
        if actual != expected:
            extra = sorted(str(p) for p in actual - expected)[:3]
            missing = sorted(str(p) for p in expected - actual)[:3]
            raise ValueError(
                f"compilation dependencies changed for {src} ({depfile.name}: extra={extra}, missing={missing})"
            )

    def checked_kernel(src: Path, name: str, out: Path, site: str = use_site, *, generated: bool = False):
        # compile_kernel reuses its compiler command for four frontend invocations.
        # Give each one its own depfile so the assembly pass cannot hide an IR change.
        driver = """
import os, sys
directory, clang, *args = sys.argv[1:]
if "-include" in args:
    stage = ("ast" if "-fsyntax-only" in args else "direct" if "-disable-llvm-passes" in args
             else "ir" if "-emit-llvm" in args else "asm")
    args.extend(["-MD", "-MT", "popt", "-MF", os.path.join(directory, stage + ".d")])
os.execv(clang, [clang, *args])
"""

        class RecordingToolchain(Toolchain):
            def __init__(self) -> None:
                self.__dict__.update(tc.__dict__)

            def clang_base_flags(self):
                return [sys.executable, "-I", "-S", "-c", driver, str(out), *tc.clang_base_flags()]

        art = compile_kernel(source_path=src, fn_name=name, use_site=site, out_dir=out,
                             toolchain=RecordingToolchain(), include_dirs=[] if generated else include_dirs,
                             extra_flags=overlay, wrapper_sym="pulse_opt_target")
        for stage in ("direct", "ast", "ir", "asm"):
            check_dependencies(out / f"{stage}.d", src, False, out / "pulse_opt_target.c", overlay_manifest=manifest)
        return art

    def prove(art: KernelArtifact) -> AsmVerifyResult:
        arch_norm = "x86_64" if tc.arch.lower() in ("x86_64", "x86-64", "amd64") else tc.arch.lower()
        if arch_norm not in ("aarch64", "x86_64"):
            return verify_asm_against_spec(
                disasm=art.normalized_disasm,
                raw_code_sha256=art.machine_code_sha256,
                symbol=art.wrapper_symbol,
                arch=tc.arch,
                width_bytes=width_bytes,
                hit_set=hit_set,
                kind=kind,
                spec_origin=spec_origin,
                use_site=use_site,
            )
        const_relocs: _Relocations | None = None
        try:
            if art.obj_path is None:
                raise UnsupportedAsmInsn("missing object for strict disassembly")
            if arch_norm == "aarch64":
                strict_disasm, raw_sha, const_relocs = _extract_strict_aarch64_disasm(
                    tc.objdump, Path(art.obj_path), art.wrapper_symbol
                )
            else:
                from .asm_verify_x86 import extract_strict_x86_64_disasm
                _validate_object_header(Path(art.obj_path), 62)
                strict_disasm, raw_sha = extract_strict_x86_64_disasm(
                    tc.objdump, Path(art.obj_path), art.wrapper_symbol
                )
        except UnsupportedAsmInsn as exc:
            return AsmVerifyResult(
                schema=ASM_VERIFY_SCHEMA,
                status="UNSUPPORTED_ASM",
                arch=tc.arch,
                symbol=art.wrapper_symbol,
                width_bytes=width_bytes,
                insn_count=len(art.normalized_disasm),
                raw_code_sha256="",
                smt2_sha256=None,
                spec_origin=spec_origin,
                spec_kind=kind,
                hit_set_size=len(hit_set),
                use_site=use_site,
                detail=str(exc),
                disasm=(),
            )
        return verify_asm_against_spec(
            disasm=strict_disasm,
            raw_code_sha256=raw_sha,
            symbol=art.wrapper_symbol,
            arch=tc.arch,
            width_bytes=width_bytes,
            hit_set=hit_set,
            kind=kind,
            spec_origin=spec_origin,
            use_site=use_site,
            const_pool_relocs=const_relocs,
        )
    def _prove_ref_ir_matches_spec(ref_ll: str | None) -> bool:
        """Prove reference C function IR equals the extracted byte-class spec via PulseEquiv F* LRAT."""
        from .toolchain import prove_subprocess_env

        bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
        if not bundle_tool.is_file():
            return False
        lut_vals = ", ".join("1U" if b in hit_set else "0U" for b in range(256))
        if kind == "any_true":
            body = (
                f"  uint32_t hit = 0U;\n"
                f"  for (int i = 0; i < {width_bytes}; i++) hit |= LUT[p[i]];\n"
                f"  return hit ? 1U : 0U;\n"
            )
        elif kind == "all_false":
            body = (
                f"  uint32_t hit = 0U;\n"
                f"  for (int i = 0; i < {width_bytes}; i++) hit |= LUT[p[i]];\n"
                f"  return hit ? 0U : 1U;\n"
            )
        elif kind == "first_pos":
            body = (
                f"  for (uint32_t i = 0U; i < {width_bytes}U; i++) if (LUT[p[i]]) return i;\n"
                f"  return {width_bytes}U;\n"
            )
        elif kind == "count_match":
            body = (
                f"  uint32_t acc = 0U;\n"
                f"  for (int i = 0; i < {width_bytes}; i++) acc += LUT[p[i]];\n"
                f"  return acc;\n"
            )
        elif kind == "match_mask" and width_bytes <= 32:
            body = (
                f"  uint32_t m = 0U;\n"
                f"  for (uint32_t i = 0U; i < {width_bytes}U; i++) m |= (((uint32_t)LUT[p[i]]) << i);\n"
                f"  return m;\n"
            )
        else:
            return False
        spec_c = (
            "#include <stdint.h>\n"
            f"static const uint8_t LUT[256] = {{{lut_vals}}};\n"
            "static inline uint32_t _popt_ref_spec(const uint8_t *p) {\n"
            f"{body}"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="popt-vasm-ref-") as td_str:
            td = Path(td_str)
            spec_h = td.resolve() / "spec.h"
            spec_h.write_text(spec_c, encoding="utf-8")
            spec_deps = scan(spec_h, False, generated=True)
            for path in spec_deps - {spec_h}:
                if any(path.resolve().is_relative_to(root.resolve()) for root in include_dirs or []):
                    raise ValueError("user include path in generated spec dependencies")
            before = snapshot_inputs(list(spec_deps))
            if (before[spec_h] != hashlib.sha256(spec_c.encode()).digest()
                    or any(initial.get(path) != before[path] for path in spec_deps - {spec_h})):
                raise ValueError("unexpected generated spec dependencies")
            pinned = Path(directory) / "spec.h"
            pinned.write_text(spec_c, encoding="utf-8")
            roots.append({"type": "file", "name": str(spec_h), "external-contents": str(pinned)})
            manifest.write_text(json.dumps({"version": 0, "use-external-names": False, "roots": roots}), encoding="utf-8")
            dependencies[spec_h, False] = spec_deps
            spec_art = checked_kernel(spec_h, "_popt_ref_spec", td / "spec", "none", generated=True)
            del dependencies[spec_h, False]
            if scan(spec_h, False, generated=True) != spec_deps or snapshot_inputs(list(spec_deps)) != before:
                raise ValueError("generated spec dependencies changed")
            if ref_ll is None or spec_art.ll_path is None:
                return False
            bdir = td / "bundle"
            p_res = subprocess.run(
                [
                    sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root),
                    "prove-pair",
                    "--a", ref_ll, "pulse_opt_target",
                    "--b", str(spec_art.ll_path), "pulse_opt_target",
                    "--bytes", str(width_bytes),
                    "--fuel", str(max(256, width_bytes * 16)),
                    "--footprint", "window",
                    "--emit-bundle", str(bdir),
                ],
                capture_output=True, text=True, check=False, env=prove_subprocess_env(), timeout=60,
            )
            if p_res.returncode != 0 or not _equal_verdict(p_res.stdout, "checked"):
                return False
            r_res = subprocess.run(
                [
                    sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root),
                    "replay-pair", "--bundle", str(bdir),
                ],
                capture_output=True, text=True, check=False, env={"PATH": "/usr/bin:/bin"}, timeout=30,
            )
            return r_res.returncode == 0 and _equal_verdict(r_res.stdout, "replayed")

    raw_source_path, raw_spec_src = source_path, spec_src
    source_path = source_path.resolve()
    spec_src = spec_src.resolve()
    dependencies, initial = snapshot()
    with tempfile.TemporaryDirectory(prefix="popt-asm-inputs-") as directory:
        roots = []
        for index, (path, digest) in enumerate(initial.items()):
            copy = Path(directory) / str(index)
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                data = stream.read()
            if hashlib.sha256(data).digest() != digest:
                raise ValueError(f"input changed while snapshotting: {path}")
            copy.write_bytes(data)
            os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            roots.append({"type": "file", "name": str(path.absolute()), "external-contents": str(copy)})
        manifest = Path(directory) / "inputs.json"
        manifest.write_text(json.dumps({"version": 0, "use-external-names": False, "roots": roots}), encoding="utf-8")
        overlay = ["-ivfsoverlay", str(manifest)]
        probe_deps = Path(directory) / "probe.d"
        kind, hit_set = extract_byte_truth_table(
            source_path=spec_src,
            fn_name=spec_fn,
            use_site=use_site,
            toolchain=tc,
            include_dirs=include_dirs,
            extra_flags=[*overlay, "-MD", "-MT", "popt", "-MF", str(probe_deps)],
            width_bytes=width_bytes,
        )
        check_dependencies(probe_deps, spec_src, True, overlay_manifest=manifest)

        if ref_source_path is not None or ref_fn_name is not None:
            ref_art = checked_kernel(spec_src, spec_fn, Path(directory) / "ref")
            reference = prove(ref_art)
            if not reference.verified:
                try:
                    proved = reference.status == "UNSUPPORTED_ASM" and _prove_ref_ir_matches_spec(ref_art.ll_path)
                except subprocess.TimeoutExpired as exc:
                    return replace(reference, status="UNPROVED_REF", detail=f"PulseEquiv timeout after {exc.timeout}s")
                if not proved:
                    return replace(reference, status="UNPROVED_REF", detail=f"reference {reference.status}: {reference.detail}")
        result = prove(checked_kernel(source_path, fn_name, Path(directory) / "candidate"))
        try:
            if (snapshot() != (dependencies, initial)
                    or raw_source_path.resolve() != source_path or raw_spec_src.resolve() != spec_src):
                return replace(result, status="UNPROVED_REF", detail="source or dependencies changed during verification")
        except (OSError, RuntimeError, ValueError) as exc:
            return replace(result, status="UNPROVED_REF", detail=f"cannot recheck source dependencies: {exc}")
        return result
