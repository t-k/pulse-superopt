"""Toolchain loader backed by toolchain.lock."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Toolchain:
    repo_root: Path
    clang: Path
    objdump: Path
    cpu: str
    sdk_path: str | None
    pulse_equiv_root: Path

    def clang_base_flags(self) -> list[str]:
        flags = [str(self.clang)]
        if self.sdk_path:
            flags.extend(["-isysroot", self.sdk_path])
        flags.extend(["-O3", "-fno-strict-aliasing", f"-mcpu={self.cpu}"])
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
        sdk_path=sdk_path,
        pulse_equiv_root=pe_root,
    )
