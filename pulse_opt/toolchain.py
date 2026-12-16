"""Toolchain loader backed by toolchain.lock with AArch64 (apple-m5) & x86-64 (znver5) cross support."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

X86_CPUS = {"znver5", "znver4", "znver3", "x86-64", "x86-64-v3", "x86-64-v4", "skylake", "sapphirerapids"}


def arch_for_cpu(cpu: str) -> str:
    if cpu in X86_CPUS or cpu.startswith("znver") or cpu.startswith("x86"):
        return "x86_64"
    return "aarch64"


@dataclass(frozen=True)
class Toolchain:
    repo_root: Path
    clang: Path
    objdump: Path
    cpu: str
    arch: str
    sdk_path: str | None
    pulse_equiv_root: Path

    def clang_base_flags(self) -> list[str]:
        flags = [str(self.clang)]
        if self.sdk_path:
            flags.extend(["-isysroot", self.sdk_path])
        is_darwin = os.uname().sysname == "Darwin"
        if self.arch == "x86_64":
            triple = "x86_64-apple-macosx14.0" if is_darwin else "x86_64-unknown-linux-gnu"
            flags.extend(["-target", triple, "-O3", "-fno-strict-aliasing", f"-march={self.cpu}"])
        else:
            triple = "arm64-apple-macosx14.0" if is_darwin else "aarch64-unknown-linux-gnu"
            flags.extend(["-target", triple, "-O3", "-fno-strict-aliasing", f"-mcpu={self.cpu}"])
        return flags

    def clang_host_flags(self) -> list[str]:
        """Native host compiler flags for running concrete truth-table probes."""
        flags = [str(self.clang)]
        if self.sdk_path:
            flags.extend(["-isysroot", self.sdk_path])
        flags.extend(["-O2", "-fno-strict-aliasing"])
        return flags


def load_toolchain(lock_path: Path | None = None, cpu_override: str | None = None) -> Toolchain:
    repo_root = Path(__file__).resolve().parent.parent
    lock_file = lock_path or (repo_root / "toolchain.lock")
    data = json.loads(lock_file.read_text(encoding="utf-8"))

    pc = data["primary_compiler"]
    clang = Path(os.environ.get(pc["env_override"], pc["default_path"]))
    objdump = clang.parent / "llvm-objdump"
    if not objdump.is_file():
        objdump = Path("/usr/bin/objdump")

    cpu = cpu_override or pc.get("expected_cpu", "apple-m5")
    arch = arch_for_cpu(cpu)

    sdk_path: str | None = None
    if os.uname().sysname == "Darwin":
        res = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            sdk_path = res.stdout.strip()

    pe = data["pulse_equiv"]
    pe_root = Path(os.environ.get(pe["env_override"], pe["default_root"]))

    return Toolchain(
        repo_root=repo_root,
        clang=clang,
        objdump=objdump,
        cpu=cpu,
        arch=arch,
        sdk_path=sdk_path,
        pulse_equiv_root=pe_root,
    )
