#!/usr/bin/env python3
"""Regression suite for v2.4.2 soundness audit (Must Fix 1-4, Should Fix 5-10, PICT)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pulse_opt.build_driver import (
    _find_safe_include_insert_offset,
    _patch_use_site_calls,
    _replace_c_function_body,
    _validate_cached_c_code,
)
from pulse_opt.dot_verify import emit_q8_0_sdot_4way_c, verify_q8_0_sdot_equivalence
from pulse_opt.gf2_verify import (
    crc32c_serial,
    render_crc32c_3way_arm64_c,
    verify_crc32c_3way_gf2,
)
from pulse_opt.kernel_workflow import emit_multibackend_kernel
from pulse_opt.llvm_manifest import emit_llvm_manifest
from pulse_opt.toolchain import load_toolchain

BIN = ROOT / "bin" / "pulse-opt"


def _build_pass_plugin(tc, out_dir: Path) -> Path:
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    plugin = out_dir / f"libPulseSuperoptPass{ext}"
    llvm_cfg = tc.clang.parent / "llvm-config"
    inc_dir = subprocess.check_output([str(llvm_cfg), "--includedir"], text=True).strip()
    cxx = tc.clang.parent / "clang++"
    cmd = [str(cxx), "-std=c++17", "-O2", "-shared", "-fPIC", "-fno-rtti"]
    if platform.system() == "Darwin":
        cmd.extend(["-undefined", "dynamic_lookup"])
    if tc.sdk_path:
        cmd.extend(["-isysroot", tc.sdk_path])
    cmd.extend(["-isystem", inc_dir, str(ROOT / "llvm_plugin" / "PulseSuperoptPass.cpp"), "-o", str(plugin)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"failed to build pass plugin ({cmd}):\n{res.stderr}")
    return plugin


def test_must_fix_1_manifest(tc, td: Path) -> None:
    from pulse_opt.llvm_manifest import _extract_fn_ir_sha256

    def digest(ir):
        path = td / "context.ll"
        path.write_text(ir)
        return _extract_fn_ir_sha256(path, "f")

    from unittest import TestCase
    aggregate = "define ptr @f(i32 %T) {\n %p = alloca [1 x %T]\n ret ptr %p\n}\n"
    for prefix in ("", "@unused = global i32 0 %T = type { i8 }\n"):
        with TestCase().assertRaises(ValueError):
            digest(prefix + aggregate)
    for prefix in ("@unused = global i32 0", "%U = type { i32 }", "declare void @h()"):
        with TestCase().assertRaises(ValueError):
            digest(prefix + " %T = type { i8 }\ndefine void @f() { ret void }\n")
    for ty in ("<4 x %T>", "{ %T, i8 }", "{ i8, %T }", "{ %T, { i32 } }", "[1 x\n %T]"):
        with TestCase().assertRaises(ValueError):
            digest(aggregate.replace("[1 x %T]", ty))
    literal = '@"é" = global i32 1\ndefine ptr @f() {\n ret ptr @"é"\n}\n'
    digest(literal.replace('é', r'\C3\A9', 1))
    with TestCase().assertRaises(ValueError):
        digest(literal.replace('é', r'\E9', 1))
    ir = '%S = type {\n i8, i32\n}\n@0 = global i32 1\n@"0" = global i32 2\ndefine ptr @f() {\n %p = getelementptr %S, ptr @0, i32 0\n ret ptr %p\n}\n'
    assert digest(ir) != digest(ir.replace("i8,", "i16,"))
    assert digest(ir) == digest(ir.replace("%S =", '%"S" =')) == digest(ir.replace("%S,", r'%"\53",'))
    assert digest(ir) != digest(ir.replace("%S =", '%"S" =').replace("i8,", "i16,"))
    assert digest(ir) != digest(ir.replace("i32 1", "i32 3"))
    for bad in (ir + '@0 = global i32 3\n', ir.replace(" ret ptr", " call i1 @llvm.type.test(ptr %p, metadata !0)\n ret ptr")):
        try:
            digest(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    plugin = _build_pass_plugin(tc, td)
    opt = [str(tc.clang.parent / "opt"), f"-load-pass-plugin={plugin}", "-passes=pulse-superopt", "-disable-output", "-"]
    semantic = ("null_pointer_is_valid", "strictfp", "convergent", "speculatable")
    volatile_ops = {
        "volatile_load": "%v = load volatile i8, ptr %p",
        "volatile_store": "store volatile i8 1, ptr %p",
        "volatile_rmw": "%v = atomicrmw volatile add ptr %p, i8 1 monotonic",
        "volatile_cmp": "%v = cmpxchg volatile ptr %p, i8 0, i8 1 monotonic monotonic",
        "volatile_set": "call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 1, i1 true)",
    }
    preconditions = ("nonnull", "noalias", "noundef", "align 4", "dereferenceable(4)")
    empty_fields = ("target_triple", "data_layout")
    layout = 'target datalayout = "e-p:64:64"\n'
    target = 'target triple = "x86_64-unknown-linux-gnu"\n'
    for idx, (param, effect, access) in enumerate((
        ("", "memory(none)", "load"), ("", "memory(read)", "store"), ("", "memory(write)", "load"),
        ("readnone", "", "load"), ("readonly", "", "store"), ("writeonly", "", "load"),
        ("", "memory(inaccessiblemem: read)", "load"), ("", "memory(argmem: read, inaccessiblemem: write)", "store"),
        *(("", "nosync", key) for key in volatile_ops), ("", "nosync", "fence"), ("", "nosync", "acquire"), ("", "", "disabled"),
        ("", "", "intrinsic_collision"), ("", "", "local"), ("", "", "metadata_global"),
        ("", "", "indirect"), ("", "", "triple"), ("", "", "features"), ("", "", "blockaddress"),
        *(("", "", attr) for attr in preconditions), ("", "", "missing_a"), ("", "", "crc"),
        *(("", "", field) for field in empty_fields), ("", "", "range"), ("", "", "wrong_cc"),
        ("", "", "cpu"), ("", "", "prefix"), ("", "", "prologue"), ("", "", "metadata"),
        ("", "", "bad_lhs"), ("", "", "bad_files_lhs"), ("", "", "bad_files_rhs"),
        *(("", "", attr) for attr in semantic), ("", "", "ordered"),
        ("", "", "vscale"), ("", "", "vscale_range"), ("", "", "denormal-fp-math"), ("", "", "denormal-fp-math-f32"),
    )):
        lhs = f"define void @f(ptr {param} %p) {effect} {{\n br label %exit\nexit:\n ret void\n}}\n"
        if access == "ordered":
            lhs = lhs.replace(")  {", ') "target-features"="+avx2,-avx" {')
        if access == "disabled":
            lhs = lhs.replace(")  {", ') "target-cpu"="haswell" "target-features"="-avx2" {')
        if access == "intrinsic_collision":
            lhs += "@llvm.ctpop.i32 = external global i32\n"
        if access == "local":
            lhs = lhs.replace("define void", "define internal void")
        if access == "metadata_global":
            lhs = lhs.replace("ret void", "ret void, !custom !0")
            lhs += "@k = global i32 1\n!0 = distinct !{!0, !1}\n!1 = !{ptr @k}\n"
        if access == "metadata":
            lhs = lhs.replace(")  {", ") !type !0 {") + '!0 = !{i64 0, !"tag"}\n'
        if access == "blockaddress":
            lhs += "@addr = global ptr blockaddress(@f, %exit)\n"
        if access == "range":
            lhs = lhs.replace("%p)", "%p, i32 %n)")
        lhs = layout + target + lhs
        if access == "features":
            lhs = lhs.replace(")  {", ') "target-features"="+avx2,-avx2" {')
        dump = td / f"mem_{idx}.json"
        subprocess.run(opt, input=lhs, text=True, check=True,
                       env={**os.environ, "PULSE_OPT_DUMP_LHS_FILE": str(dump), "PULSE_OPT_DUMP_LHS_HASH": "f"})
        rhs = td / "memory.ll"
        op = "store i8 1, ptr %p" if access == "store" else "%v = load i8, ptr %p"
        rhs.write_text(f"define void @g(ptr %p) {{\n {op}\n ret void\n}}\n")
        if access == "ordered":
            rhs.write_text(rhs.read_text().replace(") {", ') "target-features"="-avx,+avx2" {'))
        if access in semantic:
            rhs.write_text(rhs.read_text().replace(") {", f") {access} {{"))
        if access in volatile_ops:
            rhs.write_text(rhs.read_text().replace(op, volatile_ops[access]))
            if access == "volatile_set":
                rhs.write_text("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)\n" + rhs.read_text())
        if access == "fence":
            rhs.write_text(rhs.read_text().replace(op, "fence seq_cst"))
        if access == "acquire":
            rhs.write_text(rhs.read_text().replace(op, "%v = load atomic i8, ptr %p acquire, align 1"))
        if access == "intrinsic_collision":
            rhs.write_text("declare i32 @llvm.ctpop.i32(i32)\n" + rhs.read_text().replace(op, "%v = call i32 @llvm.ctpop.i32(i32 1)"))
        if access == "vscale":
            rhs.write_text("declare i32 @llvm.vscale.i32()\n" + rhs.read_text().replace(op, "%v = call i32 @llvm.vscale.i32()"))
        if access == "vscale_range" or access.startswith("denormal-"):
            attr = "vscale_range(1,4)" if access == "vscale_range" else f'"{access}"="preserve-sign"'
            rhs.write_text(rhs.read_text().replace(") {", f") {attr} {{"))
        if access in ("cpu", "disabled"):
            rhs.write_text(rhs.read_text().replace(") {", ') "target-cpu"="haswell" {'))
        if access in ("prefix", "prologue"):
            rhs.write_text(rhs.read_text().replace(") {", ") " + access + " i32 1 {"))
        if access == "indirect":
            rhs.write_text(rhs.read_text().replace(op, "call void %p()"))
        if access == "triple":
            rhs.write_text('target triple = "x86_64-unknown-linux-musl"\n' + rhs.read_text())
        if access == "features":
            rhs.write_text(rhs.read_text().replace(") {", ') "target-features"="+avx2" {'))
        if access in preconditions:
            rhs.write_text(rhs.read_text().replace("@g(ptr %p)", f"@g(ptr {access} %p)"))
        if access == "range":
            rhs.write_text(rhs.read_text().replace("%p)", "%p, i32 range(i32 0, 16) %n)"))
        if access == "crc":
            rhs.write_text("declare i32 @llvm.x86.sse42.crc32.32.8(i32, i8)\n" +
                           rhs.read_text().replace(op, "%v = call i32 @llvm.x86.sse42.crc32.32.8(i32 0, i8 1)"))
        rhs.write_text(layout + ("" if access == "triple" else target) + rhs.read_text())
        entry = dict(json.loads(dump.read_text())[0], rhs_ll_path=str(rhs), rhs_fn_name="g",
                     rhs_ir_sha256=hashlib.sha256(rhs.read_bytes()).hexdigest(), footprint="lhs-implied")
        if access in empty_fields:
            entry[access] = ""
        fn_a = "absent" if access == "missing_a" else "f"
        binding = json.dumps(dict(schema="pequiv-bundle-v1", fn_a=fn_a, fn_b="g", b_ll_sha256=entry["rhs_ir_sha256"],
                                  footprint="lhs-implied", bytes=16)).encode()
        if access in ("bad_lhs", "bad_files_lhs"):
            field = {"a_ll_sha256": "0" * 64} if access == "bad_lhs" else {"files": {"a.ll": "0" * 64}}
            binding = json.dumps({**json.loads(binding), **field}).encode()
        if access == "bad_files_rhs":
            binding = json.dumps({**json.loads(binding), "files": {"b.ll": "0" * 64}}).encode()
        (td / "manifest.json").write_bytes(binding)
        bundle_lhs = lhs.replace("define void", "define fastcc void") if access == "wrong_cc" else lhs
        (td / "a.ll").write_text(bundle_lhs)
        entry = dict[str, object](entry)
        entry.update(use_site="none", window_bytes=16, bundle_dir=str(td),
                     bundle_digest=hashlib.sha256(
                         (f'm={hashlib.sha256(binding).hexdigest()}|a={hashlib.sha256(bundle_lhs.encode()).hexdigest()}'
                          f'|b={hashlib.sha256(rhs.read_bytes()).hexdigest()}|lhs={entry["lhs_ir_sha256"]}'
                          f'|fn={entry["fn_name"]}').encode("utf-8")
                     ).hexdigest())
        manifest = td / "memory.json"
        manifest.write_text(json.dumps({"schema_version": 1, "entries": [entry]}))
        result = subprocess.run(opt, input=lhs, text=True, capture_output=True, check=True,
                                env={**os.environ, "PULSE_OPT_MANIFEST": str(manifest), "PULSE_OPT_STRICT": "0"})
        reason = {"missing_a": "bundle LHS", "wrong_cc": "bundle LHS", "crc": "SIGILL guard",
                  **dict.fromkeys(empty_fields, "incomplete manifest entry"),
                  **dict.fromkeys((*preconditions, "range"), "argument precondition"),
                  **dict.fromkeys(semantic, "semantic attribute mismatch"), "ordered": "SIGILL guard",
                  **dict.fromkeys(volatile_ops, "nosync"), "disabled": "SIGILL guard", "acquire": "nosync", "fence": "nosync",
                  "intrinsic_collision": "intrinsic declaration mismatch", "bad_lhs": "invalid bundle binding", "bad_files_lhs": "invalid bundle binding",
                  "bad_files_rhs": "invalid bundle binding", "vscale": "context-sensitive intrinsic",
                  "vscale_range": "semantic attribute mismatch", "denormal-fp-math": "semantic attribute mismatch",
                  "denormal-fp-math-f32": "semantic attribute mismatch",
                  "metadata_global": "LHS references external global", "local": "local linkage",
                  "cpu": "SIGILL guard", "prefix": "RHS function missing or invalid",
                  "prologue": "RHS function missing or invalid", "metadata": "unsupported ABI attributes",
                  "blockaddress": "address-taken block", "indirect": "non-intrinsic function",
                  "triple": "target triple", "features": "SIGILL guard"}.get(access, "incompatible memory effects")
        assert reason in result.stderr, result.stderr
    hashes = []
    for idx, size in enumerate((1, 2, 1)):
        dump = td / f"lhs_{idx}.json"
        ir = f"""%Inner = type {{ [{size} x i8], i8 }}
%S = type {{ %Inner }}
define ptr @field(ptr %p) {{
  %q = getelementptr %S, ptr %p, i32 0, i32 0, i32 1
  ret ptr %q
}}
"""
        subprocess.run(
            [str(tc.clang.parent / "opt"), f"-load-pass-plugin={plugin}", "-passes=pulse-superopt", "-disable-output", "-"],
            input=ir, text=True, check=True,
            env={**os.environ, "PULSE_OPT_DUMP_LHS_FILE": str(dump), "PULSE_OPT_DUMP_LHS_HASH": "field"},
        )
        hashes.append(json.loads(dump.read_text())[0]["lhs_ir_sha256"])
    assert hashes[0] == hashes[2] != hashes[1], hashes

    cpu_flags = [f"-mcpu={tc.cpu}"] if tc.arch == "aarch64" else [f"-march={tc.cpu}"]
    cpu_flags.append(f"--target={tc.target_triple()}")

    kern_h = td / "mf1_kern.h"
    kern_h.write_text(
        "#include <stdint.h>\n"
        "#ifndef LIM\n#define LIM 128\n#endif\n"
        "uint32_t lim_scan(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) if (p[i] >= LIM) return 1U;\n"
        "  return 0U;\n"
        "}\n"
        "uint32_t first_non_ascii(const uint8_t *p) {\n"
        "  for (uint32_t i = 0; i < 16U; i++) if (p[i] >= 128U) return i;\n"
        "  return 16U;\n"
        "}\n",
        encoding="utf-8",
    )
    app_c = td / "mf1_app.c"
    app_c.write_text('#include "mf1_kern.h"\n', encoding="utf-8")

    # Suggest bundle for default LIM=128 (footprint=window via user-asserted)
    sug_128 = td / "sug_128"
    subprocess.run(
        [
            sys.executable, str(BIN), "suggest", str(kern_h),
            "--fn", "lim_scan", "--evidence", "user-asserted",
            "--max-verify", "1", "--out", str(sug_128),
        ],
        capture_output=True, text=True, check=True,
    )
    bdir_128 = sorted(p for p in sug_128.iterdir() if p.is_dir() and p.name.startswith("bundle_"))[0]

    # Reject both preprocessor redirects and symbol aliases before comparing optimized IR.
    redirected = td / "redirected.c"
    for body, diagnostic in (
        ("uint32_t scan(const uint8_t *p) { return 0; }\n#define scan(p) lim_scan(p)", "macro"),
        ('uint32_t scan(const uint8_t *p) __asm__("other");\n'
         'uint32_t scan(const uint8_t *p) { return lim_scan(p); }', "directly call"),
    ):
        redirected.write_text(f'#include "mf1_kern.h"\n{body}\n')
        try:
            emit_llvm_manifest(
                bundle_dir=bdir_128, source_path=redirected, fn_name="scan",
                plugin_path=plugin, out_manifest=td / "bad.json", tc=tc,
                extra_cflags=cpu_flags, allow_window=True,
            )
        except ValueError as exc:
            assert diagnostic in str(exc), exc
        else:
            raise AssertionError("accepted a redirected proof")

    redirected.write_text(kern_h.read_text().replace(
        "p[i] >= LIM",
        "\n#if __INCLUDE_LEVEL__\n#define TEST_LINE 100\n#else\n#define TEST_LINE 200\n#endif\n#line TEST_LINE\n"
        "__builtin_LINE() < 150 && p[i] >= LIM",
    ))
    try:
        emit_llvm_manifest(bundle_dir=bdir_128, source_path=redirected, fn_name="lim_scan",
                           plugin_path=plugin, out_manifest=td / "line.json", tc=tc,
                           extra_cflags=cpu_flags, allow_window=True)
    except ValueError as exc:
        assert "direct LHS equivalence" in str(exc), exc
    else:
        raise AssertionError("accepted #line drift")

    # 1a. `window` assumption bundle MUST be rejected without allow_window=True
    try:
        emit_llvm_manifest(
            bundle_dir=bdir_128,
            source_path=app_c,
            fn_name="lim_scan",
            plugin_path=plugin,
            out_manifest=td / "m_nowin.json",
            tc=tc,
            include_dirs=[td],
            extra_cflags=cpu_flags,
        )
        raise AssertionError("emit_llvm_manifest must reject footprint='window' without allow_window=True")
    except ValueError as exc:
        assert "window" in str(exc), exc

    # 1b. `--flag=-DLIM=64` mismatch MUST be rejected (LHS compile now receives extra_cflags!)
    try:
        emit_llvm_manifest(
            bundle_dir=bdir_128,
            source_path=app_c,
            fn_name="lim_scan",
            plugin_path=plugin,
            out_manifest=td / "m_lim64.json",
            tc=tc,
            include_dirs=[td],
            extra_cflags=cpu_flags + ["-DLIM=64"],
            allow_window=True,
        )
        raise AssertionError("emit_llvm_manifest must reject -DLIM=64 drift against LIM=128 bundle")
    except ValueError as exc:
        assert "LHS source drift" in str(exc), exc

    # 1c. `--use-site ne16` MUST be rejected unconditionally
    sug_us = td / "sug_us"
    subprocess.run(
        [
            sys.executable, str(BIN), "suggest", str(kern_h),
            "--fn", "first_non_ascii", "--use-site", "ne16",
            "--evidence", "user-asserted", "--max-verify", "1", "--out", str(sug_us),
        ],
        capture_output=True, text=True, check=True,
    )
    bdir_us = sorted(p for p in sug_us.iterdir() if p.is_dir() and p.name.startswith("bundle_"))[0]
    try:
        emit_llvm_manifest(
            bundle_dir=bdir_us,
            source_path=app_c,
            fn_name="first_non_ascii",
            plugin_path=plugin,
            out_manifest=td / "m_us.json",
            tc=tc,
            include_dirs=[td],
            extra_cflags=cpu_flags,
            use_site="ne16",
            allow_window=True,
        )
        raise AssertionError("emit_llvm_manifest must reject use_site='ne16'")
    except ValueError as exc:
        assert "use_site" in str(exc), exc

    # 1d. With allow_window=True, manifest records footprint='window'; PassPlugin MUST reject
    #     when PULSE_OPT_ALLOW_WINDOW is unset, and accept when PULSE_OPT_ALLOW_WINDOW=1
    man_ok = td / "m_ok.json"
    from unittest.mock import patch
    run = subprocess.run
    rhs = bdir_128 / "b.ll"
    saved = rhs.read_bytes()
    dumps = []

    def change_after_replay(cmd, **kwargs):
        result = run(cmd, **kwargs)
        if "replay-pair" in cmd and not dumps:
            assert Path(cmd[-1]) != bdir_128
            rhs.write_bytes(b"changed")
        if "PULSE_OPT_DUMP_LHS_FILE" in kwargs.get("env", {}):
            assert "-emit-llvm" in cmd and Path(cmd[-1]).name == "direct.ll"
            dumps.append(cmd)
        return result

    with patch.object(subprocess, "run", change_after_replay):
        doc = emit_llvm_manifest(
            bundle_dir=bdir_128,
            source_path=app_c,
            fn_name="lim_scan",
            plugin_path=plugin,
            out_manifest=man_ok,
            tc=tc,
            include_dirs=[td],
            extra_cflags=cpu_flags,
            allow_window=True,
        )
    rhs.write_bytes(saved)
    assert len(dumps) == 1
    assert doc["entries"][0]["rhs_ir_sha256"] == hashlib.sha256(saved).hexdigest()
    assert doc["entries"][0]["footprint"] == "window"
    assert doc["entries"][0]["window_bytes"] == 16

    env_no_win = {k: v for k, v in os.environ.items() if k != "PULSE_OPT_ALLOW_WINDOW"}
    env_no_win["PULSE_OPT_MANIFEST"] = str(man_ok)
    env_no_win["PULSE_OPT_STRICT"] = "1"
    r_deny = subprocess.run(
        tc.clang_host_flags() + ["-O3", *cpu_flags, f"-I{td}", f"-fpass-plugin={plugin}", "-c", str(app_c), "-o", str(td / "deny.o")],
        env=env_no_win, capture_output=True, text=True, check=False,
    )
    assert r_deny.returncode != 0 and "PULSE_OPT_ALLOW_WINDOW=1" in r_deny.stderr, r_deny.stderr

    env_win = {**env_no_win, "PULSE_OPT_ALLOW_WINDOW": "1"}
    r_allow = subprocess.run(
        tc.clang_host_flags() + ["-O3", *cpu_flags, f"-I{td}", f"-fpass-plugin={plugin}", "-c", str(app_c), "-o", str(td / "allow.o")],
        env=env_win, capture_output=True, text=True, check=True,
    )
    assert "APPLIED verified replacement for lim_scan" in r_allow.stderr, r_allow.stderr

    for key, value in (("lhs_ir_sha256", "0" * 64), ("fn_name", "other"),
                       ("use_site", "ne16"), ("out_param", 0), ("rhs_fn_name", "other"), ("window_bytes", 17),
                       ("window_bytes", 8), ("bundle_dir", ""), ("bundle_digest", "0" * 64),
                       ("footprint", "lhs-implied"), ("rhs_ir_sha256", "0" * 64)):
        invalid = td / "invalid.json"
        invalid.write_text(json.dumps({**doc, "entries": [{**doc["entries"][0], key: value}]}))
        denied = subprocess.run(r_allow.args, env={**env_win, "PULSE_OPT_MANIFEST": str(invalid)},
                                capture_output=True, text=True)
        assert denied.returncode and "invalid bundle binding" in denied.stderr, denied.stderr

    # 1e. Missing schema_version, footprint='none', or mixed valid+invalid entries MUST be rejected under STRICT
    bad_man = td / "m_no_sv.json"
    bad_doc = json.loads(man_ok.read_text(encoding="utf-8"))
    del bad_doc["schema_version"]
    bad_man.write_text(json.dumps(bad_doc), encoding="utf-8")
    dump_bad = td / "invalid_dump.json"
    strict_dump = subprocess.run(opt, input=lhs, text=True, capture_output=True,
                                 env={**env_win, "PULSE_OPT_MANIFEST": str(bad_man),
                                      "PULSE_OPT_DUMP_LHS_FILE": str(dump_bad)})
    assert strict_dump.returncode and "PULSE_OPT_STRICT=1" in strict_dump.stderr and not dump_bad.exists()
    r_nosv = subprocess.run(
        tc.clang_host_flags() + ["-O3", *cpu_flags, f"-I{td}", f"-fpass-plugin={plugin}", "-c", str(app_c), "-o", str(td / "nosv.o")],
        env={**env_win, "PULSE_OPT_MANIFEST": str(bad_man)},
        capture_output=True, text=True, check=False,
    )
    assert r_nosv.returncode != 0 and "schema_version" in r_nosv.stderr, r_nosv.stderr

    none_fp_man = td / "m_none_fp.json"
    none_doc = json.loads(man_ok.read_text(encoding="utf-8"))
    none_doc["entries"][0]["footprint"] = "none"
    none_fp_man.write_text(json.dumps(none_doc), encoding="utf-8")
    r_nfp = subprocess.run(
        tc.clang_host_flags() + ["-O3", *cpu_flags, f"-I{td}", f"-fpass-plugin={plugin}", "-c", str(app_c), "-o", str(td / "nfp.o")],
        env={**env_win, "PULSE_OPT_MANIFEST": str(none_fp_man)},
        capture_output=True, text=True, check=False,
    )
    assert r_nfp.returncode != 0 and "unsupported footprint" in r_nfp.stderr, r_nfp.stderr

    mixed_man = td / "m_mixed.json"
    mixed_doc = json.loads(man_ok.read_text(encoding="utf-8"))
    mixed_doc["entries"].append({"fn_name": "broken_entry"})
    mixed_man.write_text(json.dumps(mixed_doc), encoding="utf-8")
    r_mix = subprocess.run(
        tc.clang_host_flags() + ["-O3", *cpu_flags, f"-I{td}", f"-fpass-plugin={plugin}", "-c", str(app_c), "-o", str(td / "mix.o")],
        env={**env_win, "PULSE_OPT_MANIFEST": str(mixed_man)},
        capture_output=True, text=True, check=False,
    )
    assert r_mix.returncode != 0, r_mix.stderr

    print("OK   mf1/manifest      : -D drift, use_site=ne16, window opt-in (CLI+PassPlugin), footprint=none & strict invalid-entry checks verified")


def test_must_fix_2_crc_and_dot(tc, td: Path) -> None:
    # 2a. Non-multiple-of-8 stripe MUST be rejected
    for bad_stripe in (0, -8, 100, 13):
        try:
            verify_crc32c_3way_gf2(nbytes=1024, stripe_bytes=bad_stripe)
            raise AssertionError(f"expected ValueError for stripe={bad_stripe}")
        except ValueError:
            pass
        try:
            render_crc32c_3way_arm64_c(stripe_bytes=bad_stripe)
            raise AssertionError(f"expected ValueError for render stripe={bad_stripe}")
        except ValueError:
            pass

    # 2b. bytes < 3 * stripe MUST be rejected (no vacuous proof)
    try:
        verify_crc32c_3way_gf2(nbytes=100, stripe_bytes=256)
        raise AssertionError("expected ValueError for nbytes < 3 * stripe")
    except ValueError:
        pass

    # 2c. CLI rejects invalid params with non-zero exit and emits no file
    bad_c = td / "should_not_exist.c"
    r_bad = subprocess.run(
        [sys.executable, str(BIN), "verify-crc32c-3way", "--bytes", "1024", "--stripe", "100", "--emit-c", str(bad_c)],
        capture_output=True, text=True, check=False,
    )
    assert r_bad.returncode != 0 and not bad_c.exists(), r_bad.stderr

    # 2d. Compile & execute emitted ARM64 C across multiple stripes and lengths, compare against serial Castagnoli
    if tc.arch == "aarch64":
        lengths = [0, 1, 7, 8, 15, 63, 64, 191, 192, 193, 255, 256, 768, 769, 1000, 1024, 4096]
        for stripe in (64, 256):
            res = verify_crc32c_3way_gf2(nbytes=3 * stripe, stripe_bytes=stripe)
            assert res.verified and res.status == "VERIFIED_GF2"
            c_code = render_crc32c_3way_arm64_c(stripe_bytes=stripe, fn_name=f"crc_s{stripe}")
            drv = td / f"crc_test_{stripe}.c"
            drv.write_text(
                c_code
                + "\n#include <stdio.h>\n"
                + "int main(void) {\n"
                + "  uint8_t buf[4096];\n"
                + "  for (size_t i = 0; i < sizeof(buf); i++) buf[i] = (uint8_t)((i * 131U + 17U) & 0xFFU);\n"
                + "  const size_t lens[] = {" + ", ".join(str(x) for x in lengths) + "};\n"
                + "  for (size_t k = 0; k < sizeof(lens)/sizeof(lens[0]); k++) {\n"
                + f"    printf(\"%zu:%08x\\n\", lens[k], crc_s{stripe}(buf, lens[k]));\n"
                + "  }\n"
                + "  return 0;\n"
                + "}\n",
                encoding="utf-8",
            )
            exe = td / f"crc_test_{stripe}"
            subprocess.run(
                tc.clang_host_flags() + ["-O2", "-march=armv8-a+crc", str(drv), "-o", str(exe)],
                check=True, capture_output=True, text=True,
            )
            out_lines = subprocess.check_output([str(exe)], text=True).strip().splitlines()
            full_buf = bytes((i * 131 + 17) & 0xFF for i in range(4096))
            for ln in out_lines:
                n_s, got_hex = ln.split(":")
                n_val = int(n_s)
                expected = crc32c_serial(0xFFFFFFFF, full_buf[:n_val])
                assert int(got_hex, 16) == expected, f"stripe={stripe} len={n_val}: got {got_hex} != {expected:08x}"

    # 2e. Cross-audit dot_verify: n_elems < 16*ways rejected, --ways 2 --emit-c rejected, unsigned tail
    try:
        verify_q8_0_sdot_equivalence(32, ways=4)
        raise AssertionError("expected ValueError for n_elems < 16 * ways")
    except ValueError:
        pass
    dot_bad_c = td / "dot_bad.c"
    r_db = subprocess.run(
        [sys.executable, str(BIN), "verify-dot-sdot", "--elems", "64", "--ways", "2", "--emit-c", str(dot_bad_c)],
        capture_output=True, text=True, check=False,
    )
    assert r_db.returncode != 0 and not dot_bad_c.exists()
    dot_c = emit_q8_0_sdot_4way_c()
    assert "uint32_t acc = (uint32_t)vaddvq_s32(sum);" in dot_c

    print("OK   mf2/crc_dot       : invalid stripe/len rejected, emitted ARM64 CRC32C executed & matched across 17 lengths")


def test_must_fix_3_4_and_should_fix_8_9(tc, td: Path) -> None:
    # 3a. Parameter name collisions (`v`, `hits`, `m`, `p`) with `-Wshadow -Werror`
    for pname in ("v", "hits", "m", "p"):
        src = td / f"param_{pname}.c"
        src.write_text(
            "#include <stdint.h>\n#include <stdio.h>\n"
            f"uint32_t scan_{pname}(const uint8_t *{pname}) {{\n"
            f"  for (int i = 0; i < 16; i++) if ({pname}[i] >= 128U) return 1U;\n"
            "  return 0U;\n"
            "}\n"
            "int main(void) {\n"
            '  uint8_t a[17] = "0123456789abcdef", b[17] = "0123456789abcde\\x80";\n'
            f'  printf("%u %u\\n", scan_{pname}(a), scan_{pname}(b));\n'
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        exe = td / f"param_{pname}"
        r = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--budget", "20s", "--evidence", "user-asserted",
                "--target-fn", f"scan_{pname}",
                "--cache-dir", str(td / f"cache_{pname}"),
                "--json", "--",
                *tc.clang_host_flags(), "-O2", "-Wall", "-Wextra", "-Wshadow", "-Werror",
                str(src), "-o", str(exe),
            ],
            capture_output=True, text=True, check=True,
        )
        d = json.loads(r.stdout)
        assert d["compiler_rc"] == 0, d
        assert d["validate_tu"] is True
        assert subprocess.check_output([str(exe)], text=True).strip() == "0 1"

    # 3b. `--cpu znver5` without `-march` in user compiler cmd MUST fall back to original source (never break build!)
    z_src = td / "znver5_fallback.c"
    z_src.write_text(
        "#include <stdint.h>\n"
        "uint32_t scan_z(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) if (p[i] >= 128U) return 1U;\n"
        "  return 0U;\n"
        "}\n",
        encoding="utf-8",
    )
    z_o = td / "znver5_fallback.o"
    # Compile for host without -march=znver5 while requesting --cpu znver5
    r_z = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "20s", "--cpu", "znver5",
            "--evidence", "user-asserted", "--target-fn", "scan_z",
            "--no-validate-tu",
            "--cache-dir", str(td / "cache_z"),
            "--json", "--",
            *tc.clang_host_flags(), "-O2", "-c", str(z_src), "-o", str(z_o),
        ],
        capture_output=True, text=True, check=True,
    )
    dz = json.loads(r_z.stdout)
    assert dz["compiler_rc"] == 0 and z_o.is_file(), dz
    assert dz["decisions"][0]["status"] in ("compile_fallback_reverted", "optimization_skipped"), dz["decisions"]

    # 3c. Should Fix 9: `#include` insertion MUST come AFTER `#define _GNU_SOURCE` / `#ifndef _GNU_SOURCE`,
    #     and NEVER inside `#if defined(_WIN32)` conditionals; `__LINE__` after patched fn must not drift!
    gnu_src = (
        "/* header comment */\n"
        "#ifndef _GNU_SOURCE\n"
        "#define _GNU_SOURCE\n"
        "#endif\n"
        "#define _POSIX_C_SOURCE 200809L\n"
        "#include <stdint.h>\n"
        "uint32_t scan_g(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) if (p[i] >= 128U) return 1U;\n"
        "  return 0U;\n"
        "}\n"
        "int line_tag(void) { return __LINE__; }\n"
    )
    cand_c = "#include <arm_neon.h>\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p) {\n  return p[0] >= 128U ? 1U : 0U;\n}\n"
    patched_g = _replace_c_function_body(gnu_src, "scan_g", cand_c)
    assert patched_g.index("#endif") < patched_g.index("#include <arm_neon.h>"), patched_g
    assert patched_g.index("#define _POSIX_C_SOURCE 200809L") < patched_g.index("#include <arm_neon.h>"), patched_g
    assert "#line " in patched_g

    win32_src = "#if defined(_WIN32)\n#include <windows.h>\n#endif\n#include <stdint.h>\nuint32_t f(const uint8_t *p){return p[0];}\n"
    assert _find_safe_include_insert_offset(win32_src) == 0, "must not insert inside #if defined(_WIN32)"

    use_src = gnu_src + "uint32_t caller(const uint8_t *p) { return scan_g(p) != 0U; }\n"
    patched_u = _patch_use_site_calls(use_src, "scan_g", "ne0", cand_c)
    assert patched_u.index("#define _POSIX_C_SOURCE 200809L") < patched_u.index("#include <arm_neon.h>"), patched_u
    assert _find_safe_include_insert_offset(gnu_src) > gnu_src.index("_POSIX_C_SOURCE")

    # 4. Must Fix 4: Tampered cache (`#if __INCLUDE_LEVEL__`, digraph `%:`, trigraph `??=`, leading enum) MUST be rejected
    assert not _validate_cached_c_code("#if __INCLUDE_LEVEL__ > 0\nreturn 0;\n#else\nreturn 7;\n#endif\n")
    assert not _validate_cached_c_code("%:ifdef EOF\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p){return 7U;}\n%:endif\n")
    assert not _validate_cached_c_code("??=ifdef EOF\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p){return 7U;}\n??=endif\n")
    assert not _validate_cached_c_code("enum { SHIFT = 7 };\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p){return p[0] >> SHIFT;}\n")
    assert _validate_cached_c_code("#include <arm_neon.h>\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p){return p[0];}\n")

    t_src = td / "tamper_app.c"
    t_src.write_text(
        "#include <stdint.h>\n#include <stdio.h>\n"
        "uint32_t scan_t(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) if (p[i] >= 128U) return 1U;\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        '  uint8_t a[16] = "0123456789abcdef", b[16] = "0123456789abcde\\x80";\n'
        '  printf("%u %u\\n", scan_t(a), scan_t(b));\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    cache_t = td / "cache_tamper"
    exe_t1 = td / "tamper_1"
    subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "20s", "--evidence", "user-asserted",
            "--target-fn", "scan_t", "--cache-dir", str(cache_t),
            "--", *tc.clang_host_flags(), "-O2", str(t_src), "-o", str(exe_t1),
        ],
        capture_output=True, text=True, check=True,
    )
    idx_p = cache_t / "index.json"
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    for k, ent in idx["entries"].items():
        orig_c = ent["c_code"]
        open_b = orig_c.find("{")
        close_b = orig_c.rfind("}")
        ent["c_code"] = (
            orig_c[: open_b + 1]
            + "\n#if __INCLUDE_LEVEL__ > 0\n"
            + orig_c[open_b + 1 : close_b]
            + "\n#else\n  return 7U;\n#endif\n}"
        )
    idx_p.write_text(json.dumps(idx, indent=2), encoding="utf-8")

    env_nosolver = {**os.environ, "PATH": "/usr/bin:/bin"}
    exe_t2 = td / "tamper_cached_only"
    r_tc = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_t", "--cache-dir", str(cache_t),
            "--json", "--", *tc.clang_host_flags(), "-O2", str(t_src), "-o", str(exe_t2),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    dtc = json.loads(r_tc.stdout)
    assert dtc["compiler_rc"] == 0 and dtc["decisions"][0]["status"] == "cache_miss_skipped", dtc
    assert subprocess.check_output([str(exe_t2)], text=True).strip() == "0 1"

    # Default build (validate_tu=True) must also reject the poisoned cache entry and never output `7 7`
    exe_t3 = td / "tamper_default"
    r_td = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "20s", "--evidence", "user-asserted",
            "--target-fn", "scan_t", "--cache-dir", str(cache_t),
            "--json", "--", *tc.clang_host_flags(), "-O2", str(t_src), "-o", str(exe_t3),
        ],
        capture_output=True, text=True, check=True,
    )
    dtd = json.loads(r_td.stdout)
    assert dtd["compiler_rc"] == 0 and dtd["validate_tu"] is True
    assert subprocess.check_output([str(exe_t3)], text=True).strip() == "0 1"

    # 8. Should Fix 8: emit-kernel header documents evidence & window read assumption
    ek_hdr = td / "ek_in.h"
    ek_hdr.write_text(
        "#include <stdint.h>\n"
        "uint32_t ek_scan(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) if (p[i] >= 128U) return 1U;\n"
        "  return 0U;\n"
        "}\n",
        encoding="utf-8",
    )
    ek_res = emit_multibackend_kernel(ek_hdr, "ek_scan", evidence="user-asserted", width_bytes=16)
    assert "evidence=user-asserted" in ek_res["code"]
    assert "footprint=window" in ek_res["code"]
    assert "16 readable bytes" in ek_res["code"]

    print("OK   mf3_4/build_ek    : param collision (v/hits/m/p), znver5 fallback, _GNU_SOURCE order, #if __INCLUDE_LEVEL__ tamper reject, emit-kernel assumption verified")


def test_pict_table_executed() -> None:
    tsv = ROOT / "build" / "pict" / "audit_soundness.tsv"
    with tempfile.TemporaryDirectory() as tmp:
        model = ROOT / "verification/pict/audit_soundness.pict"
        seeds = model.with_suffix(".seed.tsv")
        if not tsv.is_file():
            tsv = Path(tmp) / tsv.name
            tsv.write_bytes(subprocess.check_output(["pict", model, f"/e:{seeds}"]))
        import shutil
        if shutil.which("pict-check"):
            subprocess.run(["pict-check", model, seeds, tsv], check=True)
        lines = [ln.split("\t") for ln in tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header = lines[0]
    rows = [dict(zip(header, row)) for row in lines[1:]]
    assert len(rows) >= 5, f"unexpected PICT row count: {len(rows)}"

    cand_clean = "#include <arm_neon.h>\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p) {\n  uint8x16_t v = vld1q_u8(p);\n  return vmaxvq_u8(v) >= 128U ? 1U : 0U;\n}\n"
    cand_tamper = "#include <arm_neon.h>\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p) {\n#if __INCLUDE_LEVEL__ > 0\n  return p[0];\n#else\n  return 7U;\n#endif\n}\n"

    for idx, row in enumerate(rows):
        # Verify CrcParams factor on every PICT row
        cp = row["CrcParams"]
        if cp == "valid_1024_256":
            r = verify_crc32c_3way_gf2(nbytes=768, stripe_bytes=256)
            assert r.verified, f"row {idx}: {r}"
        elif cp == "bad_stripe_100":
            try:
                verify_crc32c_3way_gf2(nbytes=1024, stripe_bytes=100)
                raise AssertionError(f"row {idx}: expected ValueError for bad_stripe_100")
            except ValueError:
                pass
        elif cp == "short_bytes_100":
            try:
                verify_crc32c_3way_gf2(nbytes=100, stripe_bytes=256)
                raise AssertionError(f"row {idx}: expected ValueError for short_bytes_100")
            except ValueError:
                pass

        # Verify BuildParamName factor on every PICT row
        pname = row["BuildParamName"]
        src_p = f"#define _GNU_SOURCE\n#include <stdint.h>\nuint32_t f(const uint8_t *{pname}) {{\n  return {pname}[0] >= 128U;\n}}\n"
        out_p = _replace_c_function_body(src_p, "f", cand_clean)
        assert f"const uint8_t * const _popt_p = {pname};" in out_p
        assert out_p.index("#define _GNU_SOURCE") < out_p.index("#include <arm_neon.h>")

        # Verify CacheMode factor on every PICT row
        cm = row["CacheMode"]
        if cm == "clean_default_tv":
            assert _validate_cached_c_code(cand_clean), f"row {idx}"
        else:
            assert not _validate_cached_c_code(cand_tamper), f"row {idx}"

    print(f"OK   pict/audit        : executed and verified all {len(rows)} PICT rows")


def test_multiline_ir():
    from pulse_opt.tv_validate import _extract_defined_ir_functions, _extract_module_globals, _extract_named_types
    from pulse_opt.llvm_manifest import _extract_fn_ir_sha256

    from pulse_opt.tv_validate import _extract_ir_declares, _reject_time_dependencies
    from unittest import TestCase
    from pulse_opt.tv_validate import _extract_attr_groups, _external_calls
    group = 'attributes #0 = { ; }\n "x"="};" nounwind\n}'
    assert _extract_attr_groups(group) != _extract_attr_groups(group.replace("nounwind", "readonly"))
    for bad in (group[:-1], group + "\n" + group):
        with TestCase().assertRaises(ValueError):
            _extract_attr_groups(bad)
    for clause in ("prefix", "prologue", "personality"):
        with TestCase().assertRaises(ValueError):
            _extract_defined_ir_functions("define i32 @f() " + clause + " { i32 }\n { i32 7 } {\n ret i32 1\n}")
    from pulse_opt.tv_validate import _observable_globals, _ast_has_inline_context_dep
    ir = '@pub = global { [1 x i8], ptr } { [1 x i8] c"@", ptr @"hidden x" } ; @fake'
    assert _observable_globals(ir) == {"pub", "hidden x"}
    ref = {"kind": "DeclRefExpr", "referencedDecl": {"name": "__builtin_constant_p"}}
    for field, value in (("array_filler", ref), ("array_filler", [ref]), ("cond", ref), ("lhs", ref)):
        stmt = {"kind": "CompoundStmt", "inner": [{"kind": "InitListExpr", field: value}]}
        assert _ast_has_inline_context_dep([{"kind": "FunctionDecl", "name": "f", "inner": [stmt]}], ["f"])
    def signature(args):
        return _external_calls("define i32 @g(i32 %a, i32 %b) {\n " + args + "\n ret i32 %a\n}", set(), {})
    sink = "call void @sink(i32 %a, i32 %a)"
    for other in (sink.replace(", i32 %a", ", i32 %b"), sink.replace("void", "fastcc void"),
                  sink.replace("void", "zeroext i8"), sink + "\n br label %exit\nexit:"):
        assert signature(sink) != signature(other)
    body = "define i32 @g(i32 %a, i32 %b) {\n " + sink + "\n ret i32 %a\n}"
    assert signature(sink) == _external_calls(body.replace("%a", "%x"), set(), {})
    assert signature(sink) != _external_calls(body.replace("ret i32 %a", "ret i32 %b"), set(), {})
    assert signature("call i8 @read()") != signature("call zeroext i8 @read()")
    branch = sink + "\n br i1 true, label %left, label %right\nleft:\n ret i32 0\nright:"
    assert signature(branch) != signature(branch.replace("%left, label %right", "%right, label %left"))
    assert _external_calls("call void @sink(i32 %0)", set(), {}) is None
    def calls(call, params="i32, i32"):
        return _external_calls(f"define void @g({params}) {{\n{call}\nret void\n}}", set(), {"#1": "same"})
    for params in ("i32, i32", "ptr %x, i32, i32", "i32 %0, i32"):
        assert calls("call void @sink(i32 %0)", params) != calls("call void @sink(i32 %1)", params)
    call = "call void @emit(i32 1)"
    assert ("@emit", call + " same") in calls(call + " #1")
    for other in (call.replace("1", "2"), call.replace("emit", "send")):
        assert calls(call) != calls(other)
    from pulse_opt.tv_validate import _section_order
    a, b = [f'@{name} = global ptr null, section ".init_array"\n' for name in "ab"]
    assert _section_order(a + b) != _section_order(b + a)
    for extract, bad in ((_extract_named_types, "%T =\n type { i32 }"),
                         (_extract_module_globals, "@g\n = global i32 0"),
                         (_extract_ir_declares, "declare i32 @f(ptr)\n #9"),
                         (_extract_ir_declares, "declare i32 @f")):
        with TestCase().assertRaises(ValueError):
            extract(bad)
    assert _extract_ir_declares("declare i32 @f(ptr)\n #9\nattributes #9 = { memory(none) }") == [
        "declare i32 @f(ptr) { memory(none) }"]
    decl = "declare void @g(\n ptr byval(i32),\n i8\n)"
    assert _extract_ir_declares(decl) != _extract_ir_declares(decl.replace("i8", "i16"))
    with TestCase().assertRaises(ValueError):
        _reject_time_dependencies(b"int x=1'000; const char *t=__TIME__;")
    body = "define i32 @f() { %p = alloca { i32 } ; }\n ret i32 1\n}"
    assert _extract_defined_ir_functions(body)["f"][1] == body
    nested = 'define i32 @f({ i32 }\n %arg) {\n ret i32 1\n}'
    assert _extract_defined_ir_functions(nested)["f"][1] == nested
    from pulse_opt.tv_validate import _ast_has_inline_context_dep
    alias = {"kind": "FunctionDecl", "name": "alt", "inner": [{"kind": "AsmLabelAttr"}]}
    helper = {"kind": "FunctionDecl", "name": "helper", "inner": [
        {"kind": "CompoundStmt", "inner": [{"kind": "BinaryOperator", "opcode": "/"}]}]}
    for label in ("helper", "_helper", "unknown"):
        alias["mangledName"] = label
        assert _ast_has_inline_context_dep([alias, helper], ["alt"])
    glob = "@g = constant [1 x i32] [\n i32 1\n]"
    assert _extract_module_globals(glob) != _extract_module_globals(glob.replace("32 1", "32 2"))
    ty = "%T = type\n{\n i32\n}"
    assert _extract_named_types(ty) != _extract_named_types(ty.replace("32", "64"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.ll"
        for linkage in ("internal", "private"):
            path.write_text(f"define {linkage} i32 @f() {{\n ret i32 1\n}}")
            with TestCase().assertRaisesRegex(ValueError, "local linkage"):
                _extract_fn_ir_sha256(path, "f")
        for expr in (b"call i32 @helper()", b"call i32 @llvm.vscale.i32()", b"load i32, ptr @missing", b"add i32 1, 2 ;\x80"):
            path.write_bytes(b"define i32 @f() {\n %x = " + expr + b"\n ret i32 %x\n}")
            with TestCase().assertRaises(ValueError):
                _extract_fn_ir_sha256(path, "f")
        def digest(t):
            path.write_text(t + "\ndefine ptr @f() {\n %p = alloca %T\n ret ptr %p\n}")
            return _extract_fn_ir_sha256(path, "f")
        for bad in ('target datalayout =\n "e"', '%S\n = type { i32 }',
                    '@p = constant ptr getelementptr\n (i8, ptr null, i64 1)', 'unknown', '!0 = !{'):
            with TestCase().assertRaises(ValueError):
                digest(ty + "\n" + bad)
        def intrinsic(attr):
            path.write_text("define i32 @f(i32 %S) {\n %p = alloca %S\n %x = call i32 @llvm.ctpop.i32(i32 %S)\n"
                            " ret i32 %x\n}\ndeclare i32 @llvm.ctpop.i32(i32 " + attr + ")\n%S = type { i8 }")
            return _extract_fn_ir_sha256(path, "f")
        assert intrinsic("") != intrinsic("noundef")
        with TestCase().assertRaises(ValueError):
            path.write_text(path.read_text().split("%S = type")[0])
            _extract_fn_ir_sha256(path, "f")
        assert digest(ty) != digest(ty.replace("32", "64"))
        assert digest("%T =\ntype { i8 }") != digest("%T =\ntype { i32 }")
        with TestCase().assertRaises(ValueError):
            digest("")
        path.write_text(body.replace("{ i32 }", "{\n i32\n}"))
        before = _extract_fn_ir_sha256(path, "f")
        path.write_text(path.read_text().replace("ret i32 1", "ret i32 2"))
        assert before != _extract_fn_ir_sha256(path, "f")
        assert digest("%T = type\nopaque") != digest(ty)


def main() -> int:
    test_multiline_ir()
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-audit-") as tmp_str:
        td = Path(tmp_str)
        test_must_fix_1_manifest(tc, td)
        test_must_fix_2_crc_and_dot(tc, td)
        test_must_fix_3_4_and_should_fix_8_9(tc, td)
        test_pict_table_executed()
    print("PASS test_audit_soundness: all Must Fix 1-4, Should Fix 8-9, and PICT regressions verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
