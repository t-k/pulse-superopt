#!/usr/bin/env python3
"""End-to-end verification suite for pulse-superopt v2.1.0 (Fable review hardening + 4 items):
1. AArch64 verify-asm read-only constant-pool resolution (`adrp`+`ldr`+`tbl`+`ushr`),
   `raw_code_sha256` constant binding, and fail-closed negative tests.
2. GF(2) affine normal-form verifier for 3-way pipelined CRC32C (positive + 1-bit broken matrix).
3. LLVM 22 PassPlugin hardening (LHS attr preservation, RHS target-features subset SIGILL guard,
   PULSE_OPT_DUMP_LHS_FILE, PULSE_OPT_STRICT=1) + `emit-llvm-manifest` chain-of-evidence binding.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pulse_opt.asm_verify import verify_asm_against_spec, verify_asm_from_source
from pulse_opt.gf2_verify import crc32c_zero_operator, verify_crc32c_3way_gf2
from pulse_opt.llvm_manifest import emit_llvm_manifest
from pulse_opt.toolchain import load_toolchain


def test_1_verify_asm_const_pool(tc) -> None:
    ref_c = (
        "#include <stdint.h>\n"
        "uint32_t ref_b64_16(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) {\n"
        "    uint8_t c = p[i];\n"
        "    int ok = (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c == 43 || c == 47 || c == 61;\n"
        "    if (!ok) return 1U;\n"
        "  }\n"
        "  return 0U;\n"
        "}\n"
    )
    lut_c = (
        "#include <stdint.h>\n"
        "#include <arm_neon.h>\n"
        "uint32_t lut_b64_16(const uint8_t *p) {\n"
        "  static const uint8_t lo_tbl[16] = {0x0B,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x07,0x15,0x17,0x13,0x17,0x15};\n"
        "  static const uint8_t hi_tbl[16] = {0x01,0x01,0x02,0x04,0x08,0x10,0x08,0x10,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01};\n"
        "  uint8x16_t v = vld1q_u8(p);\n"
        "  uint8x16_t lo = vqtbl1q_u8(vld1q_u8(lo_tbl), vandq_u8(v, vdupq_n_u8(0x0F)));\n"
        "  uint8x16_t hi = vqtbl1q_u8(vld1q_u8(hi_tbl), vshrq_n_u8(v, 4));\n"
        "  return vmaxvq_u8(vandq_u8(lo, hi)) != 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="popt-v21-lut-") as d:
        td = Path(d)
        from pulse_opt import asm_verify, g1_synth

        ref, dep = td / "ref.h", td / "dep.h"
        ref.write_text('#include "dep.h"\n')
        dep.write_text(ref_c)

        def during_change(func):
            def run(**kwargs):
                if kwargs["source_path"].name == "spec.h":
                    assert "-ivfsoverlay" in kwargs["extra_flags"]
                    art = func(**kwargs)
                    assert (kwargs["out_dir"] / "ir.d").is_file()
                    return art
                if kwargs["source_path"] != ref.resolve():
                    return func(**kwargs)
                originals = {file: file.read_bytes() for file in (ref, dep)}
                try:
                    for file in originals:
                        file.write_text("#error transient input")
                    return func(**kwargs)
                finally:
                    for file, data in originals.items():
                        file.write_bytes(data)
            return run

        (td / "lut.h").write_text(lut_c, encoding="utf-8")
        (td / "lut_bad.h").write_text(lut_c.replace("0x0B,0x03", "0x0A,0x03"), encoding="utf-8")
        with patch.object(g1_synth, "extract_byte_truth_table", during_change(g1_synth.extract_byte_truth_table)), patch.object(
            asm_verify, "compile_kernel", during_change(asm_verify.compile_kernel)
        ):
            r_ok = verify_asm_from_source(
                source_path=td / "lut.h",
                fn_name="lut_b64_16",
                tc=tc,
                width_bytes=16,
                ref_source_path=td / "ref.h",
                ref_fn_name="ref_b64_16",
            )
        assert r_ok.status == "VERIFIED_ASM", r_ok
        r_bad = verify_asm_from_source(
            source_path=td / "lut_bad.h",
            fn_name="lut_b64_16",
            tc=tc,
            width_bytes=16,
            ref_source_path=td / "ref.h",
            ref_fn_name="ref_b64_16",
        )
        assert r_bad.status == "REFUTED_ASM", r_bad
        assert r_ok.raw_code_sha256 != r_bad.raw_code_sha256

        fallback = td / "fallback"
        fallback.mkdir()
        dep.rename(fallback / dep.name)
        real_run = subprocess.run
        (fallback / "stdint.h").write_text('#include_next <stdint.h>\n')
        real_compile = asm_verify.compile_kernel

        def record_compile(**kwargs):
            art = real_compile(**kwargs)
            if kwargs["source_path"] == ref.resolve():
                assert art.ll_path is not None
                reference_paths.append(Path(art.ll_path))
            if kwargs["source_path"].name == "spec.h":
                assert kwargs["include_dirs"] == []
                assert str(fallback.resolve()) not in (kwargs["out_dir"] / "ir.d").read_text()
            return art

        for phase in ("prove-pair", "replay-pair"):
            reference_paths = []

            def timeout(cmd, *args, **kwargs):
                if "prove-pair" in cmd:
                    assert reference_paths == [Path(cmd[cmd.index("--a") + 1])]
                    assert reference_paths[0].is_file()
                if phase in cmd:
                    raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
                if "prove-pair" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "verdict: Equal (checked)", "")
                return real_run(cmd, *args, **kwargs)

            with patch.object(subprocess, "run", timeout), patch.object(asm_verify, "compile_kernel", record_compile):
                result = verify_asm_from_source(source_path=td / "lut.h", fn_name="lut_b64_16", tc=tc,
                                                ref_source_path=ref, ref_fn_name="ref_b64_16", include_dirs=[fallback])
                assert result.status == "UNPROVED_REF" and "PulseEquiv timeout" in result.detail, result

        def change_spec_deps(**kwargs):
            art = real_compile(**kwargs)
            if kwargs["source_path"].name == "spec.h":
                (kwargs["out_dir"] / "ir.d").write_text("popt: unexpected.h\n")
            return art

        from unittest import TestCase
        with patch.object(asm_verify, "compile_kernel", change_spec_deps), TestCase().assertRaisesRegex(ValueError, "dependencies.*spec.h"):
            verify_asm_from_source(source_path=td / "lut.h", fn_name="lut_b64_16", tc=tc,
                                   ref_source_path=ref, ref_fn_name="ref_b64_16", include_dirs=[fallback])

        for stage in ("probe.c", "pulse_opt_target.ll"):
            observed = []

            def shadow(cmd, *args, **kwargs):
                if str(ref.resolve()) in cmd and any(str(arg).endswith(stage) for arg in cmd):
                    observed.append(stage)
                    dep.write_text(ref_c)
                    try:
                        return real_run(cmd, *args, **kwargs)
                    finally:
                        dep.unlink()
                return real_run(cmd, *args, **kwargs)

            with patch.object(subprocess, "run", shadow):
                try:
                    result = verify_asm_from_source(source_path=td / "lut.h", fn_name="lut_b64_16", tc=tc,
                                                    ref_source_path=ref, ref_fn_name="ref_b64_16", include_dirs=[fallback])
                except ValueError as exc:
                    assert "dependencies" in str(exc), exc
                else:
                    assert result.status == "UNPROVED_REF", result
            assert observed

    # Negative: adrp result used in arithmetic must fail closed
    r_arith = verify_asm_against_spec(
        disasm=["adrp x8, 0x0", "add x0, x8, #1", "ret"],
        raw_code_sha256="0" * 64,
        symbol="adrp_arith",
        arch="aarch64",
        width_bytes=16,
        hit_set=set(),
        kind="any_true",
        const_pool_relocs={0: ("PAGE", ("ro", "lCPI0_0", 0), bytes(16))},
    )
    assert r_arith.status == "UNSUPPORTED_ASM", r_arith

    # Negative: multi-register tbl `{ v1, v2 }` must fail closed
    r_mtbl = verify_asm_against_spec(
        disasm=["ldr q0, [x0]", "movi.16b v1, #0", "movi.16b v2, #0", "tbl.16b v0, { v1, v2 }, v0", "ret"],
        raw_code_sha256="0" * 64,
        symbol="multi_tbl",
        arch="aarch64",
        width_bytes=16,
        hit_set=set(),
        kind="any_true",
    )
    assert r_mtbl.status == "UNSUPPORTED_ASM", r_mtbl
    print("OK   v21/verify_asm_lut: 2-nibble NEON TBL VERIFIED_ASM + LUT tamper REFUTED_ASM + fail-closed negatives")


def test_2_gf2_crc32c() -> None:
    r_ok = verify_crc32c_3way_gf2(nbytes=512, stripe_bytes=128)
    assert r_ok.verified and r_ok.status == "VERIFIED_GF2", r_ok
    bad = list(crc32c_zero_operator(128))
    bad[3] ^= 1
    r_bad = verify_crc32c_3way_gf2(nbytes=512, stripe_bytes=128, mat_override=bad)
    assert not r_bad.verified and r_bad.status == "REFUTED_GF2", r_bad
    print(f"OK   v21/gf2_crc32c    : 3-way CRC32C VERIFIED_GF2 (2^{r_ok.input_bits_proved} inputs) + 1-bit break REFUTED_GF2")


def test_3_llvm_manifest_and_plugin_hardening(tc) -> None:
    llvm_cfg = tc.clang.parent / "llvm-config"
    clangxx = tc.clang.parent / "clang++"
    if not (llvm_cfg.is_file() and clangxx.is_file()):
        print("SKIP v21/llvm_manifest : llvm-config/clang++ not found")
        return
    inc_dir = subprocess.run([str(llvm_cfg), "--includedir"], capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="popt-v21-llvm-") as d:
        td = Path(d)
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        plugin = td / f"libPulseSuperoptPass{ext}"
        build_cmd = [str(clangxx)]
        if tc.sdk_path:
            build_cmd.extend(["-isysroot", tc.sdk_path])
        build_cmd.extend(["-std=c++17", "-fno-rtti", "-shared"])
        if sys.platform == "darwin":
            build_cmd.extend(["-undefined", "dynamic_lookup"])
        build_cmd.extend(["-isystem", inc_dir, str(ROOT / "llvm_plugin" / "PulseSuperoptPass.cpp"), "-o", str(plugin)])
        subprocess.run(build_cmd, check=True)

        numbered = td / "numbered.ll"
        metadata = td / "numbered.json"
        hashes = []
        for ty in ("i8", "i8", "i64"):
            metadata.unlink(missing_ok=True)
            numbered.write_text(f"%0 = type {{ {ty}, i32 }}\n"
                                "define ptr @offset(ptr %p) noinline optnone {\n"
                                "  %q = getelementptr %0, ptr %p, i32 0, i32 1\n  ret ptr %q\n}\n")
            subprocess.run([str(tc.clang), "-O3", f"-fpass-plugin={plugin}", "-S", str(numbered),
                            "-o", os.devnull], check=True,
                           env=dict(os.environ, PULSE_OPT_DUMP_LHS_FILE=str(metadata)))
            hashes.append(json.loads(metadata.read_text())[0]["lhs_ir_sha256"])
        assert hashes[0] == hashes[1] != hashes[2], hashes

        def dump_ir(body):
            numbered.write_text(body)
            metadata.unlink(missing_ok=True)
            subprocess.run([str(tc.clang), "-O3", f"-fpass-plugin={plugin}", "-S", "-emit-llvm", str(numbered),
                            "-o", os.devnull], check=True,
                           env=dict(os.environ, PULSE_OPT_DUMP_LHS_FILE=str(metadata)))
            return json.loads(metadata.read_text())[0]

        for header, call in ((" #0", ""), ("", " #0")):
            grouped = (f"define i32 @f() noinline optnone{header} {{\n  %v = call i32 @g(){call}\n"
                       '  ret i32 %v\n}\ndeclare i32 @g()\nattributes #0 = { "test-attr"="one" }\n')
            assert dump_ir(grouped)["lhs_ir_sha256"] != dump_ir(grouped.replace('"one"', '"two"'))["lhs_ir_sha256"]

        ranged = ("define i8 @f(ptr %p) noinline optnone {\n  %v = load i8, ptr %p, !range !0\n"
                  "  ret i8 %v\n}\n!0 = !{i8 0, i8 4}\n")
        assert dump_ir(ranged)["lhs_ir_sha256"] != dump_ir(ranged.replace("i8 4", "i8 5"))["lhs_ir_sha256"]
        typed = "%T = type { i8 }\ndefine void @f(ptr byval(%T) %p) {\n  ret void\n}\n"
        assert dump_ir(typed)["lhs_ir_sha256"] != dump_ir(typed.replace("i8", "i64"))["lhs_ir_sha256"]
        preserve = ("%T = type { i8 }\ndeclare ptr @llvm.preserve.struct.access.index.p0.p0(ptr, i32, i32)\n"
                    "define ptr @f(ptr %p) {\n  %v = call ptr @llvm.preserve.struct.access.index.p0.p0("
                    "ptr elementtype(%T) %p, i32 0, i32 0)\n  ret ptr %v\n}\n")
        info = dump_ir(preserve)
        assert info["context_intrinsic"]
        assert info["lhs_ir_sha256"] != dump_ir(preserve.replace("i8", "i64"))["lhs_ir_sha256"]

        # Build a real F* LRAT proof bundle for `ascii16_fn`
        kern_h = td / "kernels.h"
        kern_h.write_text(
            "#include <stdint.h>\n"
            "uint32_t ascii16_fn(const uint8_t *p) {\n"
            "  for (int i = 0; i < 16; i++) if (p[i] >= 128) return 1U;\n"
            "  return 0U;\n"
            "}\n"
            "uint32_t other_fn(const uint8_t *p) {\n"
            "  for (int i = 0; i < 16; i++) if (p[i] >= 64) return 1U;\n"
            "  return 0U;\n"
            "}\n",
            encoding="utf-8",
        )
        src_c = td / "app.c"
        src_c.write_text(
            '#include <stdio.h>\n#include "kernels.h"\n'
            'int main(void){uint8_t a[16]="0123456789abcdef",b[16]="0123456789abcde\\x80";'
            'printf("%u %u\\n",ascii16_fn(a),ascii16_fn(b));return 0;}\n',
            encoding="utf-8",
        )
        sug_out = td / "sug"
        rs = subprocess.run(
            [
                sys.executable,
                str(ROOT / "bin" / "pulse-opt"),
                "suggest",
                str(kern_h),
                "--fn",
                "ascii16_fn",
                "--evidence",
                "user-asserted",
                "--max-verify",
                "1",
                "--out",
                str(sug_out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        bundles = sorted(p for p in sug_out.iterdir() if p.is_dir() and p.name.startswith("bundle_"))
        assert bundles, rs.stdout + rs.stderr
        bdir = bundles[0]

        # 1. Valid chain-of-evidence manifest creation & PassPlugin application (matching target CPU)
        cpu_flags = [f"-mcpu={tc.cpu}"] if tc.arch == "aarch64" else [f"-march={tc.cpu}"]
        cpu_flags.append(f"--target={tc.target_triple()}")
        man_p = td / "manifest.json"
        man_p.write_text("previous manifest")
        link = td / "linked"
        link.symlink_to(td)
        forced = td / "forced header.h"
        forced.write_text("// forced\n")
        from dataclasses import replace
        tools = [td / "clang", td / "objdump", td / "tools/pequiv-bundle.py", td / "build/pair-checker"]
        for tool in tools:
            tool.parent.mkdir(exist_ok=True)
            tool.write_text("protected")
        fake = replace(tc, clang=tools[0], objdump=tools[1], pulse_equiv_root=td)
        for output in (*tools, kern_h, forced, link / "out.json"):
            try:
                emit_llvm_manifest(bundle_dir=bdir, source_path=src_c, fn_name="ascii16_fn",
                                   plugin_path=plugin, out_manifest=output, tc=fake if output in tools else tc, allow_window=True,
                                   extra_cflags=[*cpu_flags, "-imacros", str(forced)])
            except ValueError as exc:
                assert "out_manifest" in str(exc), exc
            else:
                raise AssertionError(output)
        dump = td / "dump.json"
        os.link(forced, dump)
        for same in (True, False):
            env = dict(os.environ, PULSE_OPT_DUMP_LHS_FILE=str(dump))
            if same:
                env["PULSE_OPT_MANIFEST"] = str(dump)
            attempt = subprocess.run(tc.clang_host_flags() + ["-O3", f"-fpass-plugin={plugin}", "-S", str(src_c),
                                     "-o", os.devnull], env=env, capture_output=True)
            assert attempt.returncode and b"already exists" in attempt.stderr, attempt
            assert forced.read_text() == "// forced\n"
            assert dump.samefile(forced)
        previous = man_p.stat()
        doc = emit_llvm_manifest(
            bundle_dir=bdir,
            source_path=src_c,
            fn_name="ascii16_fn",
            plugin_path=plugin,
            out_manifest=man_p,
            tc=tc,
            include_dirs=[td],
            extra_cflags=cpu_flags,
            allow_window=True,
        )
        from pulse_opt.llvm_manifest import _publish_manifest, _manifest_parent
        rhs = Path(doc["entries"][0]["rhs_ll_path"])
        for dest in (src_c, man_p, bdir / "a.ll", bdir / "manifest.json", bdir / "new.json"):
            saved = dest.read_bytes() if dest.exists() else None
            env = dict(os.environ, PULSE_OPT_DUMP_LHS_FILE=str(dest), PULSE_OPT_MANIFEST=str(man_p))
            attempt = subprocess.run(tc.clang_host_flags() + ["-O3", f"-fpass-plugin={plugin}", "-S", str(src_c),
                                     "-o", os.devnull], env=env, capture_output=True)
            assert bool(attempt.returncode) == dest.exists(), attempt
            assert (dest.read_bytes() if dest.exists() else None) == saved, dest
        before = rhs.read_bytes()
        link = td / "metadata-link"
        link.symlink_to(rhs)
        for dest in (rhs, link):
            env = dict(os.environ, PULSE_OPT_DUMP_LHS_FILE=str(dest))
            if dest == rhs:
                env["PULSE_OPT_MANIFEST"] = str(man_p)
            attempt = subprocess.run(tc.clang_host_flags() + ["-O3", f"-fpass-plugin={plugin}", "-S", str(src_c),
                                     "-o", os.devnull], env=env, capture_output=True)
            assert bool(attempt.returncode) == dest.exists(), attempt
            assert rhs.read_bytes() == before and link.is_symlink()
        real = td.resolve() / "real"
        with _manifest_parent(real / "out") as fd:
            real.rename(td / "old")
            real.mkdir()
            (real / "out").write_text("protected")
            try:
                _publish_manifest(real / "out", doc, fd)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted changed parent")
            assert (real / "out").read_text() == "protected"
        parent = td.resolve() / "parent"
        saved = td / "saved"
        replace = os.replace

        def swap(src, dst, **kwargs):
            parent.rename(saved)
            parent.symlink_to(bdir)
            return replace(src, dst, **kwargs)

        with patch("pulse_opt.llvm_manifest.os.replace", side_effect=swap):
            _publish_manifest(parent / "race.json", doc)
        assert not (bdir / "race.json").exists()
        assert json.loads((saved / "race.json").read_text()) == doc
        assert not os.path.samestat(previous, man_p.stat())
        assert json.loads(man_p.read_text()) == doc
        assert doc["schema_version"] == 1 and len(doc["entries"]) == 1
        assert doc["entries"][0]["footprint"] == "window" and doc["entries"][0]["window_bytes"] == 16
        sensitive = td / "context.c"
        sensitive.write_text("unsigned ascii16_fn(const unsigned char *p) {\n"
                             "  if (__builtin_object_size(p, 0) == 16) return 7U;\n"
                             "  for (int i = 0; i < 16; i++) if (p[i] >= 128) return 1U;\n"
                             "  return 0U;\n}\n")
        dump = td / "context.json"
        subprocess.run(
            tc.clang_host_flags() + ["-O3", *cpu_flags, f"-fpass-plugin={plugin}", "-S", "-emit-llvm",
                                     str(sensitive), "-o", str(td / "context.ll")],
            env={**os.environ, "PULSE_OPT_DUMP_LHS_FILE": str(dump), "PULSE_OPT_DUMP_LHS_HASH": "ascii16_fn"},
            check=True,
        )
        assert json.loads(dump.read_text())[0]["context_intrinsic"] is True
        rejected = subprocess.run(
            tc.clang_host_flags() + ["-O3", *cpu_flags, f"-fpass-plugin={plugin}", "-c", str(sensitive),
                                     "-o", str(td / "unsafe.o")],
            env={**os.environ, "PULSE_OPT_MANIFEST": str(man_p), "PULSE_OPT_STRICT": "1", "PULSE_OPT_ALLOW_WINDOW": "1"},
            capture_output=True, text=True,
        )
        assert rejected.returncode and "context-sensitive intrinsic" in rejected.stderr, rejected.stderr
        r_apply = subprocess.run(
            tc.clang_host_flags() + ["-O3", *cpu_flags, f"-I{td}", f"-fpass-plugin={plugin}", str(src_c), "-o", str(td / "app_opt")],
            env={**os.environ, "PULSE_OPT_MANIFEST": str(man_p), "PULSE_OPT_STRICT": "1", "PULSE_OPT_ALLOW_WINDOW": "1"},
            capture_output=True,
            text=True,
            check=True,
        )
        assert "APPLIED verified replacement for ascii16_fn" in r_apply.stderr, r_apply.stderr
        assert subprocess.run([str(td / "app_opt")], capture_output=True, text=True, check=True).stdout.strip() == "0 1"

        # 2. SIGILL guard: applying an apple-m5 RHS to a lower-baseline build (without -mcpu=apple-m5) MUST be rejected!
        man_low = td / "manifest_low.json"
        # CPU attributes can already block manifest generation. Isolate the plugin guard
        # by pairing the actual low-baseline hash with the high-baseline RHS.
        low_dump = td / "low.json"
        subprocess.run(tc.clang_host_flags() + ["-O3", f"--target={tc.target_triple()}", f"-I{td}", f"-fpass-plugin={plugin}", "-S",
                       "-emit-llvm", str(src_c), "-o", os.devnull], check=True,
                       env=dict(os.environ, PULSE_OPT_DUMP_LHS_FILE=str(low_dump),
                                PULSE_OPT_DUMP_LHS_HASH="ascii16_fn"))
        low_doc = json.loads(man_p.read_text())
        low_doc["entries"][0]["lhs_ir_sha256"] = json.loads(low_dump.read_text())[0]["lhs_ir_sha256"]
        import hashlib
        entry = low_doc["entries"][0]
        entry["bundle_digest"] = hashlib.sha256(
            (f'm={hashlib.sha256((bdir / "manifest.json").read_bytes()).hexdigest()}|a={hashlib.sha256((bdir / "a.ll").read_bytes()).hexdigest()}'
             f'|b={hashlib.sha256(rhs.read_bytes()).hexdigest()}|lhs={entry["lhs_ir_sha256"]}'
             f'|fn={entry["fn_name"]}').encode("utf-8")
        ).hexdigest()
        man_low.write_text(json.dumps(low_doc))
        r_sigill = subprocess.run(
            tc.clang_host_flags() + ["-O3", f"--target={tc.target_triple()}", f"-I{td}", f"-fpass-plugin={plugin}", "-c", str(src_c), "-o", str(td / "low.o")],
            env={**os.environ, "PULSE_OPT_MANIFEST": str(man_low), "PULSE_OPT_STRICT": "1", "PULSE_OPT_ALLOW_WINDOW": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_sigill.returncode != 0 and "SIGILL guard" in r_sigill.stderr, r_sigill.stderr

        # 3. Wrong function (`other_fn`) MUST be rejected by emit_llvm_manifest (LHS source drift!)
        try:
            emit_llvm_manifest(
                bundle_dir=bdir,
                source_path=src_c,
                fn_name="other_fn",
                plugin_path=plugin,
                out_manifest=td / "bad_man.json",
                tc=tc,
                include_dirs=[td],
                extra_cflags=cpu_flags,
                allow_window=True,
            )
            raise AssertionError("emit_llvm_manifest should have rejected mismatched function `other_fn`")
        except ValueError as exc:
            assert "LHS source drift" in str(exc), exc

        # 4. PULSE_OPT_STRICT=1 MUST fail compilation when manifest hash mismatches
        bad_doc = json.loads(man_p.read_text(encoding="utf-8"))
        bad_doc["entries"][0]["lhs_ir_sha256"] = "0" * 64
        bad_man = td / "strict_fail.json"
        bad_man.write_text(json.dumps(bad_doc), encoding="utf-8")
        r_strict = subprocess.run(
            tc.clang_host_flags() + ["-O3", *cpu_flags, f"-I{td}", f"-fpass-plugin={plugin}", "-c", str(src_c), "-o", str(td / "fail.o")],
            env={**os.environ, "PULSE_OPT_MANIFEST": str(bad_man), "PULSE_OPT_STRICT": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_strict.returncode != 0 and "PULSE_OPT_STRICT=1" in r_strict.stderr, r_strict.stderr
    print("OK   v21/llvm_manifest : chain-of-evidence manifest + PassPlugin strict/attr-preserved E2E passed")


def test_manifest_symbol() -> None:
    from pulse_opt.llvm_manifest import _extract_fn_ir_sha256

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "input.ll"
        def digest_of(ir):
            path.write_text(ir)
            return _extract_fn_ir_sha256(path, "f")

        quoted = ('define i8 @f(i8 %"v #1", i8 %"v #2") {\n  ret i8 %"v #1"\n}\n')
        assert digest_of(quoted) != digest_of(quoted.replace('ret i8 %"v #1"', 'ret i8 %"v #2"'))
        for header, call in ((" #0", ""), ("", " #0")):
            grouped = (f"define i8 @f(){header} {{\n  %v = call i8 @llvm.ctpop.i8(i8 7){call}\n  ret i8 %v\n}}\n"
                       "declare i8 @llvm.ctpop.i8(i8)\nattributes #0 = { vscale_range(1,1) }\n")
            assert digest_of(grouped) == digest_of(grouped.replace("#0", "#7"))
            assert digest_of(grouped) != digest_of(grouped.replace("1,1", "2,2"))
        for prefix in ("", "@P = private constant ptr @K\n"):
            load = "  %p = load ptr, ptr @P\n" if prefix else ""
            ir = (prefix + "@K = private constant i32 1\n" + "define i32 @f() {\n" + load
                  + "  %x = load i32, ptr " + ("%p" if prefix else "@K") + "\n  ret i32 %x\n}\n")
            assert digest_of(ir) != digest_of(ir.replace("i32 1", "i32 2"))
            assert digest_of(ir) == digest_of(ir + "@unused = constant i32 2\n")

        target = 'define i8 @f() section "@f(" {\n  ret i8 1\n}\n'
        annotated = target.replace("ret i8 1", "%v = load i8, ptr null, !range !4\n  ret i8 %v") + "!4 = !{i8 0, i8 5}\n"
        path.write_text(annotated)
        digest = _extract_fn_ir_sha256(path, "f")
        path.write_text(annotated.replace("!4", "!9"))
        assert _extract_fn_ir_sha256(path, "f") == digest
        path.write_text(annotated.replace("i8 5", "i8 6"))
        assert _extract_fn_ir_sha256(path, "f") != digest
        decoy = 'define i8 @other() section "@pulse_opt_target ( @f (" {\n  ret i8 0\n}\n'
        layout = 'target datalayout = "e"\n%0 = type { %S }\n%S = type { i8 }\n'
        body = target.replace("ret", "%p = alloca %0\n  ret")
        for kind in ("alias.scope", "noalias", "tbaa", "align", "nonnull", "noundef", "dereferenceable", "dbg", "srcloc", "prof"):
            nested = annotated.replace("!range", "!" + kind).replace("!{i8 0, i8 5}", "!{!6}\n!6 = distinct !{!6, i8 5}")
            path.write_text(nested)
            digest = _extract_fn_ir_sha256(path, "f")
            path.write_text(nested.replace("i8 5", "i8 6"))
            assert (_extract_fn_ir_sha256(path, "f") == digest) == (kind in ("dbg", "srcloc", "prof")), kind
        path.write_text(layout + body)
        digest = _extract_fn_ir_sha256(path, "f")
        for changed in (layout.replace("i8", "i32"), layout.replace('"e"', '"E"')):
            path.write_text(changed + body)
            assert _extract_fn_ir_sha256(path, "f") != digest
        path.write_text(target)
        expected = _extract_fn_ir_sha256(path, "f")
        path.write_text(decoy + target)
        assert _extract_fn_ir_sha256(path, "f") == expected
        path.write_text(target.replace("@f(", '@"g"(', 1))
        assert _extract_fn_ir_sha256(path, "g") == expected
        for intrinsic in ("objectsize.i64.p0", "is.constant.i8", "returnaddress", "frameaddress.p0",
                          "stacksave.p0", "stackrestore.p0", "eh.typeid.for"):
            path.write_text(target.replace("ret i8 1", f'call void @"llvm.{intrinsic}"()'))
            try:
                _extract_fn_ir_sha256(path, "f")
            except ValueError as exc:
                assert "intrinsic" in str(exc)
            else:
                raise AssertionError(intrinsic)
        for invalid in (decoy, target + target):
            path.write_text(invalid)
            try:
                _extract_fn_ir_sha256(path, "f")
            except ValueError:
                continue
            raise AssertionError(invalid)


def test_object_constants(tc) -> None:
    from unittest import TestCase
    from pulse_opt import asm_verify as asm

    check = TestCase()
    with tempfile.TemporaryDirectory() as directory:
        obj = Path(directory) / "kernel.o"
        for header in (b"\xcf\xfa\xed\xfe", bytes.fromhex("cffaedfe07000001") + bytes(4) + b"\x01" + bytes(19),
                       bytes.fromhex("cffaedfe0c000001") + bytes(24), b"\x7fELF\x02\x01" + bytes(12) + b"\xb7" + bytes(45)):
            obj.write_bytes(header)
            with check.assertRaises(asm.UnsupportedAsmInsn):
                asm._validate_object_header(obj, 183)

        source = ".section __TEXT,__padding,regular\n.space 64\n.section __TEXT,__code,regular,pure_instructions\n.p2align 2\n.globl _f\n_f:\nbl _external\nret\n"
        subprocess.run([str(tc.clang), "-target", "arm64-apple-macos", "-x", "assembler", "-c", "-", "-o", str(obj)],
                       input=source, text=True, check=True)
        with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "unresolved code"):
            asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")

        source = (".text\n.globl f\nf:\nadrp x8, c+16\nldr q0, [x8, :lo12:c+16]\nret\n.size f, .-f\n"
                  '.section .rodata.cst16.test,"aM",@progbits,16\n.p2align 4\n.type c,@object\nc: .space 32\n')
        subprocess.run([str(tc.clang), "-target", "aarch64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
                       input=source, text=True, check=True)
        with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "mergeable"):
            asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")

        for alignment, offset in ((0, 0), (4, 1)):
            source = (".text\n.globl f\nf:\nadrp x8, c\nldr q0, [x8, :lo12:c]\nret\n.size f, .-f\n"
                      f".section .rodata\n.p2align {alignment}\n.space {offset}\nc: .space 16\n")
            subprocess.run([str(tc.clang), "-target", "aarch64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
                           input=source, text=True, check=True)
            with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "align"):
                asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")

        for name, kind, accepted in (
            ("__const", "4byte_literals", False), ("__const", "16byte_literals", False),
            ("__literal16", "regular", False), ("__literal16", "16byte_literals", True),
        ):
            source = (".text\n.p2align 2\n.globl _f\n_f:\nadrp x8, c@PAGE\nldr q0, [x8, c@PAGEOFF]\nret\n"
                      f".section __TEXT,__fixture,{kind}\n.p2align 4\nc: .space 16\n")
            subprocess.run([str(tc.clang), "-target", "arm64-apple-macos", "-x", "assembler", "-c", "-", "-o", str(obj)],
                           input=source, text=True, check=True)
            # Clang forces canonical types for known section names. Rename the section after assembly.
            data = obj.read_bytes()
            field = b"__fixture".ljust(16, b"\0")
            assert data.count(field) == 1
            obj.write_bytes(data.replace(field, name.encode().ljust(16, b"\0")))
            if accepted:
                asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")
                real_run = subprocess.run

                def extra_constant_reloc(cmd, **kwargs):
                    result = real_run(cmd, **kwargs)
                    if "--expand-relocs" in cmd:
                        result.stdout = result.stdout.replace("Relocations [", "Relocations [\n  Section __literal16 {\n    Relocation {\n      Offset: 0x0\n    }\n  }")
                    return result

                with patch.object(subprocess, "run", extra_constant_reloc), check.assertRaisesRegex(asm.UnsupportedAsmInsn, "constant section"):
                    asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")
                valid = obj.read_bytes()
                # Flip r_pcrel and one r_length bit independently in each relocation.
                for tag in (0x3D, 0x4C):
                    record = bytes([0 if tag == 0x3D else 4]) + bytes(3)
                    positions = [i for i in range(7, len(valid)) if valid[i] == tag and valid[i-7:i-3] == record]
                    assert len(positions) == 1
                    for bit in (1, 2):
                        mutated = bytearray(valid)
                        mutated[positions[0]] ^= bit
                        obj.write_bytes(mutated)
                        with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "Mach-O relocation"):
                            asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")
            else:
                with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "section type"):
                    asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")

        source = ".section __TEXT,__code,regular,pure_instructions\n.p2align 1\n.globl _f\n_f:\nret\n"
        subprocess.run([str(tc.clang), "-target", "arm64-apple-macos", "-x", "assembler", "-c", "-", "-o", str(obj)],
                       input=source, text=True, check=True)
        with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "code section alignment"):
            asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")

        for alignment, split, external in ((3, 16, False), (4, 8, False), (4, 16, False), (4, 16, True)):
            source = (".text\n.p2align 2\n.globl _f\n_f:\nadrp x8, lExternalTable@PAGE\nldr q0, [x8, lExternalTable@PAGEOFF]\nret\n"
                      f".section __TEXT,__const\n.p2align {alignment}\nlExternalTable: .space {split}\nd: .space 16\n.subsections_via_symbols\n")
            if external:
                source = ".globl lExternalTable\n" + source
            subprocess.run([str(tc.clang), "-target", "arm64-apple-macos", "-x", "assembler", "-c", "-", "-o", str(obj)],
                           input=source, text=True, check=True)
            if external:
                with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "expected local Mach-O constant"):
                    asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")
            elif alignment == 4 and split == 16:
                asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")
            else:
                with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "align|atom"):
                    asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")

        # Both targets used to serialize as ".rodata.cst16.a:b:c+16".
        source = ('.text\n.globl f\nf:\nadrp x8, "b:c"+16\nldr q0, [x8, :lo12:c+16]\nmov w0, #0\nret\n.size f, .-f\n'
                  '.section .rodata.cst16.a,"aM",@progbits,32\n.p2align 4\n"b:c": .space 32\n'
                  '.section ".rodata.cst16.a:b","aM",@progbits,32\n.p2align 4\nc: .space 32\n')
        subprocess.run([str(tc.clang), "-target", "aarch64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
                       input=source, text=True, check=True)
        disasm, _, relocs = asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")
        with check.assertRaisesRegex(asm.UnsupportedAsmInsn, "does not match relocation target"):
            asm.lift_aarch64_to_smt2(disasm, 16, relocs)

        for flags, stride, offset, global_symbol, accepted in (
            ("aM", 16, 16, False, True), ("aM", 8, 0, False, False),
            ("aMS", 16, 0, False, False), ("aM", 16, 8, False, False),
            ("aM", 16, 0, True, False),
        ):
            source = (".text\n.globl f\nf:\nadrp x8, c\nldr q0, [x8, :lo12:c]\nret\n.size f, .-f\n"
                      f'.section .rodata.cst16.test,"{flags}",@progbits,{stride}\n.p2align 4\n'
                      + (".globl c\n" if global_symbol else "") + f".space {offset}\nc: .space 32\n")
            subprocess.run([str(tc.clang), "-target", "aarch64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
                           input=source, text=True, check=True)
            if accepted:
                validate = asm._validate_object_header

                def swap_after_header(path, machine):
                    elf = validate(path, machine)
                    obj.write_bytes(b"replaced")
                    return elf

                original = obj.read_bytes()
                with patch.object(asm, "_validate_object_header", side_effect=swap_after_header) as header:
                    reloc = asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")[2][1]
                assert not header.call_args.args[0].exists()
                obj.write_bytes(original)
                assert isinstance(reloc[1], tuple) and reloc[2] == bytes(16)
                with patch.object(asm, "_extract_section_bytes", return_value=(0, bytes(49))), check.assertRaisesRegex(asm.UnsupportedAsmInsn, "mergeable"):
                    asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")
            else:
                with check.assertRaises(asm.UnsupportedAsmInsn):
                    asm._extract_strict_aarch64_disasm(tc.objdump, obj, "f")


@patch.object(Path, "read_bytes", new=lambda self: b"mock object")
def test_relocation_overlap() -> None:
    from unittest import TestCase
    from pulse_opt import asm_verify as asm

    dis = "Disassembly of section .text:\n4 <f>:\n4: d65f03c0 ret"
    sections = "  Section {\n    Name: .text (1)\n    Type: SHT_PROGBITS (0x1)\n    Flags [ (0x6)\n    ]\n    AddressAlignment: 4\n  }"
    sections += "\n  Symbol {\n    Name: f (1)\n    Section: .text (0x1)\n    Value: 0x4\n    Size: 4\n  }"
    for tail in ("", "\n\n8: d503201f nop", "\n\n..."):
        outputs = (dis + tail, "", "1 .text c 0 TEXT", sections.replace("Size: 4", "Size: 8"), "Relocations [\n]")
        responses = [subprocess.CompletedProcess([], 0, out) for out in outputs]
        with patch.object(asm, "_validate_object_header", return_value=True), patch.object(subprocess, "run", side_effect=responses):
            if "nop" in tail:
                assert asm._extract_strict_aarch64_disasm(Path("objdump"), Path("f.o"), "f")[0] == ["ret", "nop"]
            else:
                with TestCase().assertRaises(asm.UnsupportedAsmInsn):
                    asm._extract_strict_aarch64_disasm(Path("objdump"), Path("f.o"), "f")
    from typing import Any, cast
    with TestCase().assertRaisesRegex(ValueError, "ref_fn_name"):
        verify_asm_from_source(source_path=Path("f.c"), fn_name="f", ref_fn_name="", tc=cast(Any, None))

    from itertools import product
    macho_symbol = "\n  Symbol {\n    Name: _f (1)\n    Section: __text (0x1)\n    Value: 0x4\n  }"
    for segment, typ, attrs in product(("__TEXT", "__DATA"), (0, 3), (0, 4, 0x800000)):
        metadata = ("  Section {\n"
            f"    Name: __text (1)\n    RelocationCount: 0\n    Segment: {segment} (2)\n    Alignment: 2\n"
            f"    Type: {'Regular' if not typ else '4ByteLiterals'} (0x{typ:x})\n    Attributes [ (0x{attrs:x})\n    ]\n  }}")
        metadata += macho_symbol
        outputs = (dis.replace(".text", "__TEXT,__text").replace("<f>", "<_f>"), "", "1 __text 8 0 TEXT", metadata, "Relocations [\n]")
        responses = [subprocess.CompletedProcess([], 0, out) for out in outputs]
        with patch.object(asm, "_validate_object_header", return_value=False), patch.object(subprocess, "run", side_effect=responses):
            args = (Path("objdump"), Path("f.o"), "f")
            if segment == "__TEXT" and not typ and attrs:
                asm._extract_strict_aarch64_disasm(*args)
            else:
                with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "Mach-O code section"):
                    asm._extract_strict_aarch64_disasm(*args)

    for comment in ("// mnemonic missing", "; missing"):
        response = subprocess.CompletedProcess([], 0, dis.replace("ret", comment))
        with patch.object(asm, "_validate_object_header", return_value=True), patch.object(subprocess, "run", return_value=response):
            with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "empty instruction mnemonic"):
                asm._extract_strict_aarch64_disasm(*args)

    rela = ("\n  Section {\n    Type: SHT_RELA (0x4)\n    Info: 1\n"
            "    Size: 24\n    EntrySize: 24\n  }")
    macho = ("  Section {\n    Name: __text (1)\n    Segment: __TEXT (2)\n    Alignment: 2\n"
             "    Type: Regular (0x0)\n    Attributes [ (0x4)\n    ]\n  }")
    macho += macho_symbol
    next_symbol = macho_symbol.replace("_f", "_g").replace("0x4", "0x8")
    for suffix in ("", next_symbol):
        outputs = (dis.replace(".text", "__TEXT,__text").replace("<f>", "<_f>"), "", "1 __text c 0 TEXT", macho.replace("    Segment:", "    RelocationCount: 0\n    Segment:") + suffix, "Relocations [\n]")
        responses = [subprocess.CompletedProcess([], 0, out) for out in outputs]
        with patch.object(asm, "_validate_object_header", return_value=False), patch.object(subprocess, "run", side_effect=responses):
            if suffix:
                asm._extract_strict_aarch64_disasm(*args)
            else:
                with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "symbol span"):
                    asm._extract_strict_aarch64_disasm(*args)

    for kind, base_word, mnemonic, bits in (
        ("ARM64_RELOC_PAGE21", 0x90000008, "adrp x8, 0", [*range(5, 24), 29, 30]),
        ("ARM64_RELOC_PAGEOFF12", 0x3DC00101, "ldr q1, [x8]", range(10, 22)),
    ):
        reloc = f"RELOCATION RECORDS FOR [__text]:\n4 {kind} c"
        for word in ("", "zzzzzzzz", f"{base_word:08x}", *(f"{base_word | (1 << bit):08x}" for bit in bits)):
            body = f"Disassembly of section __TEXT,__text:\n4 <_f>:\n4: {word} {mnemonic}"
            outputs = (body, reloc, "1 __text 8 0 TEXT", macho)
            responses = [subprocess.CompletedProcess([], 0, out) for out in outputs]
            with (patch.object(asm, "_validate_object_header", return_value=False),
                  patch.object(subprocess, "run", side_effect=responses),
                  patch.object(asm, "_indexed_constants", return_value={4: ("__const", 0, 0, False)}),
                  patch.object(asm, "_extract_section_bytes", return_value=(0, bytes(16)))):
                if word == f"{base_word:08x}":
                    assert 0 in asm._extract_strict_aarch64_disasm(*args)[2]
                else:
                    with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "unparsed disassembly|embedded immediate"):
                        asm._extract_strict_aarch64_disasm(*args)

    for elf, metadata in ((True, sections + rela), (True, sections + rela.replace("RELA", "REL")),
                          (False, macho), (False, macho.replace("  }", "    RelocationCount: 1\n  }"))):
        body = dis if elf else dis.replace(".text", "__TEXT,__text").replace("<f>", "<_f>")
        outputs = (body, "", "1 .text 8 0 TEXT" if elf else "1 __text 8 0 TEXT", metadata, "Relocations [\n]")
        responses = [subprocess.CompletedProcess([], 0, out) for out in outputs]
        with patch.object(asm, "_validate_object_header", return_value=elf), patch.object(subprocess, "run", side_effect=responses):
            with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "relocation count"):
                asm._extract_strict_aarch64_disasm(*args)

    from unittest.mock import mock_open

    # The referenced constant has a relocation in the header only.
    for elf in (True, False):
        code, const = (".text", ".rodata") if elf else ("__text", "__const")
        kind = "R_AARCH64_ADR_PREL_PG_HI21" if elf else "ARM64_RELOC_PAGE21"
        prefix = "(3) .rela" if elf else ""
        indexed = (f"  Section {prefix}{code} {{\n    Relocation {{\n      Offset: 0x0\n"
                   f"      Type: {kind} (1)\n      Length: 2\n      PCRel: 1\n      Symbol: c (0)\n    }}\n  }}\n"
                   f"  Symbol {{\n    Name: c (1)\n    Section: {const} (0x2)\n    Value: 0x0\n  }}")
        metadata = ([rela, rela.replace("Info: 1", "Info: 2")] if elf else
                    [f"    Name: {name} (1)\n    RelocationCount: 1\n" for name in (code, const)])
        headers = f"{int(elf)} {code} 8 0 TEXT\n{1 + int(elf)} {const} 16 0 DATA"
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, indexed)):
            with patch.object(Path, "open", mock_open(read_data=bytes(32))):
                inputs = (Path("objdump"), Path("f.o"), code, headers, elf, {0: (kind, "c")}, 0, 0, 8)
                with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "constant section contains relocation"):
                    asm._indexed_constants(*inputs, metadata)
                with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "code relocation count mismatch"):
                    asm._indexed_constants(*inputs, [] if elf else [metadata[0].replace("Count: 1", "Count: 0")])

    for offset in (0, 4, 7):
        indexed = ("  Section (2) .rela.text {\n    Relocation {\n"
                   f"      Offset: 0x{offset:x}\n      Type: R_AARCH64_ABS64 (257)\n    }}\n  }}")
        outputs = (dis, "", "1 .text 8 0 TEXT", sections + rela, indexed)
        responses = [subprocess.CompletedProcess([], 0, out) for out in outputs]
        with patch.object(asm, "_validate_object_header", return_value=True), patch.object(subprocess, "run", side_effect=responses):
            with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "unaccounted"):
                asm._extract_strict_aarch64_disasm(Path("objdump"), Path("f.o"), "f")
    for start, base, alignment, reason in (
        (2, 2, 4, "misaligned"), (4, 2, 4, "misaligned"), (2, 0, 4, "misaligned"),
        (4, 0, 2, "code section alignment"), (4, 0, 6, "code section alignment"),
    ):
        body = dis.replace("4", str(start))
        outputs = (body, "", f"1 .text 00000008 {base} TEXT", sections.replace(": 4", f": {alignment}"), "Relocations [\n]")
        responses = [subprocess.CompletedProcess([], 0, out) for out in outputs]
        with patch.object(asm, "_validate_object_header", return_value=True), patch.object(subprocess, "run", side_effect=responses), TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, reason):
            asm._extract_strict_aarch64_disasm(Path("objdump"), Path("f.o"), "f")
    for op in ("mov w18, #1", "mov x18, #1", "ldr w18, [x0]", "adrp x18, 0"):
        pool = {0: ("PAGE", ("ro", "key", 0), bytes(16))} if op.startswith("adrp") else {}
        for darwin in (False, True):
            with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "reserved|adrp destination"):
                asm.lift_aarch64_to_smt2([op, "mov w0, #0", "ret"], 16, pool, is_darwin=darwin)
    asm.lift_aarch64_to_smt2(["mov w17, #1", "mov w0, w17", "ret"], 16)
    for metadata in (sections.replace("SHT_PROGBITS (0x1)", "SHT_NOBITS (0x8)"),
                     *(sections.replace("0x6", flags) for flags in ("0x2", "0x4", "0x16", "0x26"))):
        outputs = (dis, "", "1 .text 00000008 00000000 TEXT", metadata)
        responses = [subprocess.CompletedProcess([], 0, out) for out in outputs]
        with patch.object(asm, "_validate_object_header", return_value=True), patch.object(subprocess, "run", side_effect=responses):
            with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "ELF code section"):
                asm._extract_strict_aarch64_disasm(Path("objdump"), Path("f.o"), "f")
    for stride, alignment in ((24, 16), (16, 24), (32, 32)):
        row = f"  [ 1] .rodata PROGBITS 0 0 60 {stride:x} AM 0 0 {alignment}"
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, row)):
            args = (Path("objdump"), Path("f.o"), ".rodata")
            if stride == 32:
                assert asm._require_readonly_elf_section(*args) == 32
            else:
                with TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, "mergeable|alignment"):
                    asm._require_readonly_elf_section(*args)
    for body, records, reason in (
        (dis + "\n\n8 <f>:", "", "duplicate symbol"),
        (dis.replace("4", "40"), "RELOCATION RECORDS FOR [.text]:\n0 R_AARCH64_ABS64 external", "unresolved code"),
    ):
        responses = [subprocess.CompletedProcess([], 0, out) for out in (body, records, "1 .text 00000008 00000040 TEXT", sections.replace("0x4", "0x40"))]
        with patch.object(asm, "_validate_object_header", return_value=True), patch.object(subprocess, "run", side_effect=responses), TestCase().assertRaisesRegex(asm.UnsupportedAsmInsn, reason):
            asm._extract_strict_aarch64_disasm(Path("objdump"), Path("f.o"), "f")
    for kind, offset, rejected in (
        ("R_AARCH64_ABS64", 0, True), ("R_AARCH64_ABS32", 0, False),
        ("R_AARCH64_ABS16", 2, False), ("R_AARCH64_ABS16", 3, True),
        ("R_AARCH64_UNKNOWN32", 0, True), ("R_AARCH64_UNKNOWN32", 8, False),
    ):
        rel = f"RELOCATION RECORDS FOR [.text]:\n{offset:x} {kind} external"
        responses = [subprocess.CompletedProcess([], 0, out) for out in (dis, rel, "  1 .text 00000008 0000000000000000 TEXT", sections, "Relocations [\n]")]
        with patch.object(asm, "_validate_object_header", return_value=True), patch.object(subprocess, "run", side_effect=responses):
            args = (Path("objdump"), Path("f.o"), "f")
            if rejected:
                with TestCase().assertRaises(asm.UnsupportedAsmInsn):
                    asm._extract_strict_aarch64_disasm(*args)
            else:
                asm._extract_strict_aarch64_disasm(*args)


def test_tv_real_callers(tc):
    from pulse_opt import tv_validate as tv

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        a, b = tmp / "a.c", tmp / "b.c"
        cmd = [str(tc.clang), "-O3", "-c", str(a)]
        for path, value in ((a, 1), (b, 2)):
            path.write_text(f"static int f(int x) {{ return x + {value}; }}\n"
                            "extern void tick(void); int g(int x) { tick(); return f(x); }\n")
        with patch.object(tv, "_external_calls", return_value=["same"]):
            report = tv.validate_tu_patch(a, b, ["f"], cmd, tc, replay_dir=tmp, replay_kinds={})
        assert any(row["ir_symbol"] == "g" for row in report["functions"]), report

        for path, value in ((a, 1), (b, 2)):
            path.write_text(f"static __attribute__((noinline)) int f(int x) {{ return __builtin_constant_p(x) ? {value} : x; }}\n"
                            "int g(void) { return f(7); }\n")
        report = tv.validate_tu_patch(a, b, ["f"], cmd, tc, replay_dir=tmp, replay_kinds={"f": "bundle"})
        assert not report["verified"] and "unwrapped:g" in report["unexpected_symbol_diffs"], report


def main() -> int:
    test_relocation_overlap()
    from pulse_opt import asm_verify as asm
    from unittest import TestCase
    key = (".rodata", "c", 0)
    code = ["adrp x8, 0", "ldr q0, [x8]", "ldr q1, [x8]", "mov w0, #0", "ret"]
    from typing import Any, cast
    pool: dict[int, Any] = {0: ("PAGE", key, bytes(16)), 1: ("PAGEOFF", key, bytes(16)), 2: ("PAGEOFF", key, bytearray(16))}
    asm.lift_aarch64_to_smt2(code, 16, pool)
    for bad in (bytes(15), bytes(17), [0] * 16, b"x" * 16):
        with TestCase().assertRaises(asm.UnsupportedAsmInsn):
            asm.lift_aarch64_to_smt2(code, 16, cast(Any, {**pool, 2: ("PAGEOFF", key, bad)}))
    with patch.object(asm.subprocess, "run", side_effect=subprocess.TimeoutExpired("z3", 30)):
        instructions = ["mov w0, #0", "ret"]
        result = verify_asm_against_spec(disasm=instructions, raw_code_sha256="0"*64, symbol="f",
                                         arch="aarch64", width_bytes=16, hit_set=set(), kind="any_true")
        assert result.status == "UNSUPPORTED_ASM" and "timeout" in result.detail
        instructions.clear()
        assert result.disasm == ("mov w0, #0", "ret")
        assert result.to_dict()["disasm"] == list(result.disasm)
    for stdout, stderr in (("", "unsat"), ("unsat\nsat", "")):
        with patch.object(asm.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout, stderr)):
            assert not verify_asm_against_spec(disasm=["mov w0, #0", "ret"], raw_code_sha256="0"*64, symbol="f",
                                               arch="aarch64", width_bytes=16, hit_set=set(), kind="any_true").verified
    assert not asm._equal_verdict("verdict: Equal (checked)\nverdict: NotEqual", "checked")
    assert not asm._equal_verdict("log verdict: Equal (checked)", "checked")
    assert asm._equal_verdict("log\nverdict: Equal (replayed)", "replayed")
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        bundle = base / "proof"
        bundle.mkdir()
        src, plugin, proof = base / "input.c", base / "plugin", bundle / "manifest.json"
        for file in (src, plugin, proof):
            file.write_text("protected")
        for flag in ("-MJx", "-MD", "-MMD", "-MF", "--serialize-diagnostics", "@rsp", "-ivfsoverlay", "-ivfsoverlay=x", "-Xclang"):
            try:
                emit_llvm_manifest(bundle_dir=bundle, source_path=src, fn_name="f", plugin_path=plugin,
                                   out_manifest=base / "out", extra_cflags=[flag], tc=cast(Any, None))
            except ValueError as exc:
                assert "flag" in str(exc)
            else:
                raise AssertionError(flag)
        (base / "link").symlink_to(base / "missing")
        os.link(proof, base / "alias")
        for output in (src, plugin, bundle, proof, bundle / "new", base / "link", base / "alias"):
            try:
                emit_llvm_manifest(bundle_dir=bundle, source_path=src, fn_name="f", plugin_path=plugin,
                                   out_manifest=output, tc=load_toolchain())
            except ValueError as exc:
                assert "out_manifest" in str(exc), exc
            else:
                raise AssertionError(output)
        assert all(file.read_text() == "protected" for file in (src, plugin, proof))
    test_manifest_symbol()
    tc = load_toolchain()
    test_tv_real_callers(tc)
    test_object_constants(tc)
    test_1_verify_asm_const_pool(tc)
    test_2_gf2_crc32c()
    test_3_llvm_manifest_and_plugin_hardening(tc)
    print("PASS test_v21_evidence: all v2.1.0 evidence-chain & verification tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
