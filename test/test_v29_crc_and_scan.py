#!/usr/bin/env python3
"""CRC32C kernel and explicit scan include regression tests."""

from __future__ import annotations

import csv
import ctypes
import io
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pulse_opt import gf2_verify as gf
from pulse_opt.cli import main as cli
from pulse_opt.repo_scan import MAX_COMPDB_BYTES, scan_repository
from pulse_opt.toolchain import load_toolchain


def invoke(*args: str, error: bool = False, message: str = "") -> dict:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli([*args, "--json"])
    assert code == (4 if error else 0), (args, code, err.getvalue())
    if message:
        assert message in err.getvalue(), err.getvalue()
    assert "Traceback" not in err.getvalue(), err.getvalue()
    return {} if error else json.loads(out.getvalue())


def check_crc(tmp: Path) -> None:
    for stripe in (8, 64, 256, 1024):
        mat = gf.crc32c_zero_operator(stripe)
        lut = gf.crc32c_gf2_nibble_lut(stripe)
        assert len(lut) == 8 and all(len(row) == 16 for row in lut)
        for k, row in enumerate(lut):
            for v, entry in enumerate(row):
                assert entry == gf.gf2_matrix_times(mat, v << (4 * k))
        for x in [1 << i for i in range(32)] + [0, 0xFFFFFFFF, 0x12345678, 0x80000001]:
            acc = 0
            for k, row in enumerate(lut):
                acc ^= row[(x >> (4 * k)) & 15]
            assert acc == gf.gf2_matrix_times(mat, x)

    cmd = ("experimental", "verify-crc32c-3way")
    dest = tmp / "crc.c"
    for name in ("bad-name", "int", "main", "__crc32cd", "_popt_gf2_mul_256"):
        invoke(*cmd, "--fn", name, "--emit-c", str(dest), error=True)
        assert not dest.exists()
    damaged = lut[:-1] + (lut[-1][:-1] + (lut[-1][-1] ^ 1,),)
    try:
        gf._verify_nibble_lut_against_matrix(damaged, mat)
    except RuntimeError:
        pass
    else:
        raise AssertionError("accepted a corrupted LUT")
    result = invoke(*cmd, "--state-arg", "--fn", "update_crc", "--emit-c", str(dest))
    assert result["stripe_bytes"] == 256 and result["nbytes"] == 1024
    assert result["state_arg"] and result["fn_name"] == "update_crc"
    assert dest.read_text() == gf.render_crc32c_3way_arm64_c(256, "update_crc", state_arg=True)


def has_native_crc() -> bool:
    if platform.machine().lower() not in ("arm64", "aarch64"):
        return False
    if platform.system() == "Darwin":
        return True
    if platform.system() == "Linux":
        try:
            return "crc32" in Path("/proc/cpuinfo").read_text().lower().split()
        except OSError:
            return False
    return False


def check_native(tmp: Path, stripe: int, streaming: bool) -> None:
    name = f"crc_{stripe}_{int(streaming)}"
    src = tmp / f"{name}.c"
    lib = tmp / f"{name}.so"
    src.write_text(gf.render_crc32c_3way_arm64_c(stripe, name, state_arg=streaming))
    subprocess.run([*load_toolchain().clang_host_flags(), "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                    "-march=armv8-a+crc", "-shared", "-fPIC", str(src), "-o", str(lib)], check=True)
    fn = getattr(ctypes.CDLL(str(lib)), name)
    fn.restype = ctypes.c_uint32
    fn.argtypes = ([ctypes.c_uint32] if streaming else []) + [ctypes.c_char_p, ctypes.c_size_t]
    data = bytes((i * 37 + i // 17) & 255 for i in range(8192))
    for state in ((0, 0xFFFFFFFF, 0x12345678, 0x80000001) if streaming else (0xFFFFFFFF,)):
        for n in (0, 1, 7, 8, 63, 64, 191, 192, 193, 767, 768, 769, 1024, 3072, 4096,
                  6 * stripe - 1, 6 * stripe, 6 * stripe + 1):
            got = fn(state, data, n) if streaming else fn(data, n)
            assert got == gf.crc32c_serial(state, data[:n]), (name, state, n)
        if streaming:
            pos, got = 0, state
            for n in (stripe, 3 * stripe, 7, 3 * stripe + 1, 13):
                got = fn(got, data[pos:], n)
                pos += n
                assert got == gf.crc32c_serial(state, data[:pos])


def check_scan(result: dict) -> None:
    assert result["ast_failed_files"] == 0, result
    finding = result["findings"][0]
    assert finding["compile_verified"] is True
    assert "-I" in finding["recommended_argv"]
    assert shlex.split(finding["recommended_cmd"]) == finding["recommended_argv"]


def check_rows(tmp: Path) -> None:
    base, inc, extra = tmp / "project", tmp / "external headers", tmp / "extra"
    for d in (base, inc, extra):
        d.mkdir()
    src = base / "scan.c"
    src.write_text("""#include <v29_defs.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
bool is_ascii(const uint8_t *p, size_t len) {
  for (size_t i = 0; i < len; i++) if (p[i] >= LIMIT) return false;
  return true;
}
""")
    (inc / "v29_defs.h").write_text("#define LIMIT 128U\n")
    (extra / "v29_defs.h").write_text("#error wrong include order\n")
    db = tmp / "commands.json"
    db.write_text(json.dumps([dict(directory=str(base), file=src.name, arguments=["cc", "-I", str(inc), src.name])]))
    missing, link, db_link = tmp / "missing", tmp / "link", tmp / "db_link"
    link.symlink_to(inc)
    db_link.symlink_to(db)
    bad = tmp / "invalid"
    bad.write_text("{")
    empty = tmp / "empty"
    empty.write_text("{}")
    cmd = ("scan", str(base))
    assert invoke(*cmd)["ast_failed_files"] == 1
    for flag, paths in [("-I", [missing, link, src]), ("--compdb", [missing, db_link, inc, bad, empty])]:
        for path in paths:
            invoke(*cmd, flag, str(path), "--lang", "rust", error=True)
    direct = scan_repository(base, include_dirs=[inc, extra, inc], use_ast=True, verify_compile=True)
    check_scan(direct)
    assert direct["explicit_include_dirs"] == [str(inc), str(extra)]
    check_scan(scan_repository(base, compile_commands_path=db, use_ast=True, verify_compile=True))
    check_scan(invoke(*cmd, "--include", str(inc)))
    check_scan(invoke(*cmd, "-I", str(inc), "--include", str(extra)))
    nested = base / "local"
    nested.mkdir()
    (nested / "v29_defs.h").write_text("#include <v29_limit.h>\n")
    (extra / "v29_limit.h").write_text("#define LIMIT 128U\n")
    multi = invoke(*cmd, "-I", str(nested), "--include", str(extra))
    check_scan(multi)
    assert multi["detected_include_dirs"][:2] == ["local", "../extra"]
    auto = base / "compile_commands.json"
    auto.write_text(db.read_text().replace(str(inc), str(extra)))
    assert invoke(*cmd)["ast_failed_files"] == 1
    check_scan(invoke(*cmd, "-I", str(inc)))
    for flag in ("--compile-commands", "--compdb"):
        result = invoke(*cmd, flag, str(db))
        check_scan(result)
        assert result["compile_commands"] == str(db)
        assert "../extra" not in result["detected_include_dirs"]

    for flag in ("-I", "--compile-commands"):
        for blank in ("", "   "):
            invoke(*cmd, flag, blank, error=True)
    invalid = tmp / "invalid-db.json"
    for content in ("[{}]", "[1,2]", '[{"directory":".","file":"scan.c","arguments":[1]}]',
                    '[{"directory":".","file":"scan.c","command":"cc \\"unterminated"}]',
                    "[" * 5000 + "]" * 5000):
        invalid.write_text(content)
        invoke(*cmd, "--compile-commands", str(invalid), error=True)
    with invalid.open("wb") as stream:
        stream.truncate(MAX_COMPDB_BYTES + 1)
    invoke(*cmd, "--compile-commands", str(invalid), error=True, message="exceeds")
    (inc / "inc").mkdir()
    (inc / "compile_commands.json").write_text(db.read_text())
    local_link = base / "link"
    local_link.symlink_to(inc)
    invoke(*cmd, "-I", str(local_link / "inc"), error=True)
    invoke(*cmd, "--compile-commands", str(local_link / "compile_commands.json"), error=True)
    old = Path.cwd()
    try:
        os.chdir(tmp)
        invoke(*cmd, "-I", "link/inc", error=True)
        invoke(*cmd, "--compile-commands", "link/compile_commands.json", error=True)
    finally:
        os.chdir(old)

    conflict = tmp / "conflict"
    local, inferred = conflict / "src", conflict / "include"
    local.mkdir(parents=True)
    inferred.mkdir()
    (local / "scan.c").write_text(src.read_text().replace("v29_defs.h", "cfg.h"))
    (inferred / "cfg.h").write_text("#error inferred header selected")
    (local / "cfg.h").write_text("#define LIMIT 128U")
    check_scan(invoke("scan", str(conflict)))
    (local / "cfg.h").write_text("#error local header selected")
    (inc / "cfg.h").write_text("#define LIMIT 128U")
    check_scan(invoke("scan", str(conflict), "-I", str(inc)))

    table = ROOT / "build/pict/v29_crc_scan.tsv"
    model = ROOT / "verification/pict/v29_crc_scan"
    rows = table.read_text() if table.exists() else subprocess.check_output(
        ["pict", f"{model}.pict", f"/e:{model}.seed.tsv"], text=True)
    cases = list(csv.DictReader(io.StringIO(rows), delimiter="\t"))
    assert cases
    for row in cases:
        stripe = int(row["CrcStripe"])
        state = row["CrcStateArg"] == "true"
        name = {"default": "crc32c_3way_arm64", "custom": "update", "invalid": "bad-name"}[row["CrcFnName"]]
        try:
            if row["CrcFnName"] == "default":
                code = gf.render_crc32c_3way_arm64_c(stripe, state_arg=state)
            else:
                code = gf.render_crc32c_3way_arm64_c(stripe, name, state_arg=state)
        except ValueError:
            assert name == "bad-name"
        else:
            assert name != "bad-name" and "T[8][16]" in code and "i < 32" not in code
            prefix = "uint32_t state, " if state else ""
            assert f"uint32_t {name}({prefix}const uint8_t *p, size_t n)" in code
            assert ("uint32_t c = state;" if state else "uint32_t c = 0xFFFFFFFFU;") in code
        im, dm = row["ScanIncludeMode"], row["ScanCompdbMode"]
        dirs = {"none": [], "single_valid": [inc], "multi_valid": [inc, extra], "missing": [missing], "symlink": [link]}[im]
        path = {"none": None, "valid_explicit": db, "invalid_json": bad, "missing": missing, "symlink": db_link}[dm]
        args = [arg for d in dirs for arg in ("-I", str(d))]
        if path:
            args.extend(["--compdb", str(path)])
        ast = row["ScanAstMode"] == "ast_and_compile"
        if not ast:
            args.extend(["--no-ast", "--no-compile-check"])
        error = im in ("missing", "symlink") or dm not in ("none", "valid_explicit")
        result = invoke(*cmd, *args, error=error)
        if not error:
            assert result["ast_enabled"] == result["compile_check_enabled"] == ast
            if ast and (dirs or path):
                check_scan(result)
            elif ast:
                assert result["ast_failed_files"] == 1
    print(f"Checked {len(cases)} PICT rows")


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        check_crc(tmp)
        if has_native_crc():
            for stripe in (64, 256, 1024):
                for streaming in (False, True):
                    check_native(tmp, stripe, streaming)
        check_rows(tmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
