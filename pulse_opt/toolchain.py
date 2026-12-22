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


class ToolchainError(RuntimeError):
    """Raised when a required external tool (`clang`, `llvm-objdump`) cannot be located or executed."""


def _probe_executable(path: Path) -> str | None:
    """Return the first line of `<path> --version` if the binary is runnable, else None."""
    if not path.is_file():
        return None
    try:
        res = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    out = (res.stdout or res.stderr).strip()
    return out.splitlines()[0] if out else "ok"


def _resolve_working_binary(candidates: list[Path], env_name: str, label: str) -> Path:
    tried: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        tried.append(key)
        if _probe_executable(cand) is not None:
            return cand
    raise ToolchainError(
        f"no working {label} found (tried: {', '.join(tried)})\n"
        f"hint: set {env_name}=/path/to/{label} or run 'pulse-opt doctor' to inspect toolchain discovery."
    )


@dataclass(frozen=True)
class Toolchain:
    repo_root: Path
    clang: Path
    objdump: Path
    cpu: str
    arch: str
    sdk_path: str | None
    pulse_equiv_root: Path

    def target_triple(self) -> str:
        is_darwin = os.uname().sysname == "Darwin"
        if self.arch == "x86_64":
            return "x86_64-apple-macosx14.0" if is_darwin else "x86_64-unknown-linux-gnu"
        return "arm64-apple-macosx14.0" if is_darwin else "aarch64-unknown-linux-gnu"

    def clang_base_flags(self) -> list[str]:
        flags = [str(self.clang)]
        if self.sdk_path:
            flags.extend(["-isysroot", self.sdk_path])
        triple = self.target_triple()
        if self.arch == "x86_64":
            flags.extend(["-target", triple, "-O3", "-fno-strict-aliasing", f"-march={self.cpu}"])
        else:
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


def resolve_pulse_equiv_root(lock_path: Path | None = None) -> Path:
    """Resolve the PulseEquiv root directory without requiring Clang or llvm-objdump (for solver/Clang-free replay)."""
    repo_root = Path(__file__).resolve().parent.parent
    lock_file = lock_path or (repo_root / "toolchain.lock")
    if lock_file.is_file():
        data = json.loads(lock_file.read_text(encoding="utf-8"))
        pe = data["pulse_equiv"]
        env_pe = os.environ.get(pe["env_override"])
        if env_pe:
            return Path(env_pe)
        if Path(pe["default_root"]).is_dir():
            return Path(pe["default_root"])
        if default_checker_cache_dir().is_dir():
            return default_checker_cache_dir()
        return Path(pe["default_root"])
    env_pe = os.environ.get("PULSE_EQUIV_ROOT")
    if env_pe:
        return Path(env_pe)
    if default_checker_cache_dir().is_dir():
        return default_checker_cache_dir()
    return Path.home() / "work" / "pulse-equiv"


def load_toolchain(lock_path: Path | None = None, cpu_override: str | None = None) -> Toolchain:
    repo_root = Path(__file__).resolve().parent.parent
    lock_file = lock_path or (repo_root / "toolchain.lock")
    pe_root = resolve_pulse_equiv_root(lock_path=lock_file)
    clang_candidates: list[Path] = []
    if os.environ.get("PULSE_OPT_CLANG"):
        clang_candidates.append(Path(os.environ["PULSE_OPT_CLANG"]))

    if lock_file.is_file():
        data = json.loads(lock_file.read_text(encoding="utf-8"))
        pc = data["primary_compiler"]
        if pc.get("env_override") and os.environ.get(pc["env_override"]):
            clang_candidates.append(Path(os.environ[pc["env_override"]]))
        clang_candidates.append(Path(pc["default_path"]))
        lock_cpu = pc.get("expected_cpu", _default_host_cpu())
        host_cpu = _default_host_cpu()
        # Only default to toolchain.lock's expected_cpu when running on a matching host arch
        default_cpu = lock_cpu if arch_for_cpu(lock_cpu) == arch_for_cpu(host_cpu) else host_cpu
    else:
        default_cpu = _default_host_cpu()

    # Well-known Homebrew LLVM & system fallbacks (avoids broken PATH shims such as ~/.swiftly/bin/clang)
    for well_known in (
        Path("/opt/homebrew/opt/llvm@22/bin/clang"),
        Path("/opt/homebrew/opt/llvm/bin/clang"),
        Path("/usr/local/opt/llvm/bin/clang"),
    ):
        clang_candidates.append(well_known)
    found_clang = shutil.which("clang")
    if found_clang:
        clang_candidates.append(Path(found_clang))
    clang_candidates.append(Path("/usr/bin/clang"))

    clang = _resolve_working_binary(clang_candidates, "PULSE_OPT_CLANG", "clang")

    objdump_candidates: list[Path] = []
    if os.environ.get("PULSE_OPT_OBJDUMP"):
        objdump_candidates.append(Path(os.environ["PULSE_OPT_OBJDUMP"]))
    # Always prefer llvm-objdump sibling next to the selected clang binary
    objdump_candidates.append(clang.parent / "llvm-objdump")
    for well_known_od in (
        Path("/opt/homebrew/opt/llvm@22/bin/llvm-objdump"),
        Path("/opt/homebrew/opt/llvm/bin/llvm-objdump"),
        Path("/usr/local/opt/llvm/bin/llvm-objdump"),
    ):
        objdump_candidates.append(well_known_od)
    for name in ("llvm-objdump", "objdump"):
        f_od = shutil.which(name)
        if f_od:
            objdump_candidates.append(Path(f_od))
    objdump_candidates.append(Path("/usr/bin/objdump"))

    objdump = _resolve_working_binary(objdump_candidates, "PULSE_OPT_OBJDUMP", "llvm-objdump")

    cpu = cpu_override or os.environ.get("PULSE_OPT_CPU") or default_cpu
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
