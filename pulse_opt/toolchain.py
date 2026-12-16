"""Toolchain loader backed by toolchain.lock with AArch64 (apple-m5) & x86-64 (znver5) cross support."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .checker_setup import default_checker_cache_dir

X86_CPUS = {
    "znver5",
    "znver4",
    "znver3",
    "znver2",
    "znver1",
    "x86-64",
    "x86-64-v3",
    "x86-64-v4",
    "haswell",
    "broadwell",
    "skylake",
    "skylake-avx512",
    "icelake-server",
    "sapphirerapids",
}


def arch_for_cpu(cpu: str) -> str:
    if cpu == "native":
        return "x86_64" if platform.machine().lower() in ("x86_64", "amd64") else "aarch64"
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


def _default_host_cpu() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "x86-64-v3"
    return "apple-m5" if os.uname().sysname == "Darwin" else "native"


def load_toolchain(lock_path: Path | None = None, cpu_override: str | None = None) -> Toolchain:
    repo_root = Path(__file__).resolve().parent.parent
    lock_file = lock_path or (repo_root / "toolchain.lock")
    if lock_file.is_file():
        data = json.loads(lock_file.read_text(encoding="utf-8"))
        pc = data["primary_compiler"]
        clang = Path(os.environ.get(pc["env_override"], pc["default_path"]))
        if not clang.is_file():
            found = shutil.which("clang")
            if found:
                clang = Path(found)
        lock_cpu = pc.get("expected_cpu", _default_host_cpu())
        host_cpu = _default_host_cpu()
        # Only default to toolchain.lock's expected_cpu when running on a matching host arch
        default_cpu = lock_cpu if arch_for_cpu(lock_cpu) == arch_for_cpu(host_cpu) else host_cpu
        pe = data["pulse_equiv"]
        env_pe = os.environ.get(pe["env_override"])
        if env_pe:
            pe_root = Path(env_pe)
        elif Path(pe["default_root"]).is_dir():
            pe_root = Path(pe["default_root"])
        elif default_checker_cache_dir().is_dir():
            pe_root = default_checker_cache_dir()
        else:
            pe_root = Path(pe["default_root"])
    else:
        # Installed package (e.g. via pip / uv tool) without a repo-local toolchain.lock
        env_clang = os.environ.get("PULSE_OPT_CLANG")
        found_clang = env_clang or shutil.which("clang") or "/usr/bin/clang"
        clang = Path(found_clang)
        default_cpu = _default_host_cpu()
        env_pe = os.environ.get("PULSE_EQUIV_ROOT")
        if env_pe:
            pe_root = Path(env_pe)
        elif default_checker_cache_dir().is_dir():
            pe_root = default_checker_cache_dir()
        else:
            pe_root = Path.home() / "work" / "pulse-equiv"

    objdump = clang.parent / "llvm-objdump"
    if not objdump.is_file():
        found_od = shutil.which("llvm-objdump") or shutil.which("objdump") or "/usr/bin/objdump"
        objdump = Path(found_od)

    cpu = cpu_override or default_cpu
    arch = arch_for_cpu(cpu)

    sdk_path: str | None = None
    if os.uname().sysname == "Darwin":
        res = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            sdk_path = res.stdout.strip()

    return Toolchain(
        repo_root=repo_root,
        clang=clang,
        objdump=objdump,
        cpu=cpu,
        arch=arch,
        sdk_path=sdk_path,
        pulse_equiv_root=pe_root,
    )
