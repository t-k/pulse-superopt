#!/usr/bin/env python3
"""End-to-end verification suite for pulse-superopt v2.0 (all 4 tracks):
- Track 1: Verified SuperCoder (MCMC + untrusted LLM adapter rejection + CEGIS + F* LRAT)
- Track 2: Compute kernels (varint, bitpack, delta, Q4_0, Q4_K, Q8_0, CRC32C, xxHash32, ChaCha20, SipHash)
- Track 3: x86-64 verify-asm (real ELF object, AVX2, AVX-512, vzeroupper bug, bsf zero-input UB, pshufb lane boundary)
- Track 4: GitHub Action YAML, cargo-pulse-opt subcommand, LLVM 22 PassPlugin E2E (valid + 3 fail-closed rejections)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pulse_opt.asm_verify import verify_asm_against_spec
from pulse_opt.asm_verify_x86 import extract_strict_x86_64_disasm
from pulse_opt.cargo_subcommand import main as cargo_main
from pulse_opt.compute_kernels import COMPUTE_KERNELS, verify_compute_kernel
from pulse_opt.supercoder import run_supercode
from pulse_opt.toolchain import load_toolchain


def test_track1_supercoder(tc) -> None:
    # 1. Pure MCMC discovery + F* LRAT proof + solver-free replay
    res = run_supercode(
        "((x | y) - (x & y))",
        ["x", "y"],
        tc,
        width=32,
        engine="mcmc",
        steps=2000,
        seed=42,
    )
    assert res.verified and res.verdict == "VERIFIED_SUPERCODE", res
    assert res.winning_cost is not None and res.winning_cost < res.lhs_cost, res
    print(f"OK   track1/mcmc       : {res.lhs_expr} -> {res.winning_expr} (cost {res.lhs_cost}->{res.winning_cost})")

    # 2. Untrusted LLM adapter: first emits malicious/invalid AST + wrong expr, then valid winner
    with tempfile.TemporaryDirectory(prefix="popt-t1-llm-") as d:
        adapter = Path(d) / "mock_llm.py"
        adapter.write_text(
            "import json, sys\n"
            "req = json.load(sys.stdin)\n"
            "r = req['round']\n"
            "if r == 0:\n"
            "    print(json.dumps({'candidates': ['__import__(\"os\").system(\"id\")', 'x + z', '(x & y)']}))\n"
            "else:\n"
            "    print(json.dumps({'rhs_expr': '(x ^ y)'}))\n",
            encoding="utf-8",
        )
        res_llm = run_supercode(
            "((x | y) - (x & y))",
            ["x", "y"],
            tc,
            width=32,
            engine="llm",
            llm_cmd=f"{sys.executable} {adapter}",
            llm_rounds=2,
            out_dir=Path(d) / "out_llm",
        )
        assert res_llm.verified and res_llm.winning_expr == "(x ^ y)", res_llm
        assert res_llm.bundle_dir is not None and Path(res_llm.bundle_dir).is_dir()
        marker = Path(res_llm.bundle_dir) / "previous"
        marker.touch()
        adapter.write_text("""print('{"rhs_expr": "x + 0"}')""")
        rejected = run_supercode("x", ["x"], tc, engine="llm", llm_cmd=f"{sys.executable} {adapter}",
                                 llm_rounds=1, out_dir=Path(d) / "out_llm", force=True)
        assert rejected.candidates_proved == 1 and rejected.verdict == "NO_IMPROVEMENT", rejected
        assert marker.exists()
        from unittest import TestCase
        with TestCase().assertRaises(ValueError):
            run_supercode("x", ["x"], tc, steps=0, out_dir=Path.cwd(), force=True)
        protected = Path(d) / "out" / "cand_00" / "adapter script.py"
        protected.parent.mkdir(parents=True)
        protected.write_bytes(adapter.read_bytes())
        with TestCase().assertRaises(ValueError):
            run_supercode("x + 0", ["x"], tc, engine="llm", llm_cmd=f'{sys.executable} "{protected}"',
                          out_dir=Path(d) / "out", force=True)
        from dataclasses import replace
        from pulse_opt.cegis_plug import run_cegis_loop

        out = protected.parent.parent
        for arg in (f"--config={protected}", str(protected.parent), f"--dir={protected.parent}"):
            with TestCase().assertRaises(ValueError):
                run_supercode("x", ["x"], tc, engine="llm", llm_cmd=f'{sys.executable} "{arg}"', out_dir=out, force=True)
            with TestCase().assertRaises(ValueError):
                run_cegis_loop("x", ["x"], [sys.executable, arg], tc, out_dir=out, max_rounds=0)
        for tools in (replace(tc, clang=protected), replace(tc, pulse_equiv_root=protected.parent)):
            with TestCase().assertRaises(ValueError):
                run_cegis_loop("x", ["x"], [sys.executable], tools, out_dir=out, max_rounds=0)
        assert protected.read_bytes() == adapter.read_bytes()
        print("OK   track1/llm_gate   : malicious AST + undeclared var + wrong expr rejected; valid winner F* LRAT proved")


def test_track2_compute_kernels(tc) -> None:
    # Verify representative kernels across all 3 compute domains (compression, quant, crc/crypto)
    for name in ("varint_len_u32", "bitunpack_4bit_16", "dequant_q4_0_i8x32", "unpack_q4_k_scales", "dot_q8_0_i8x4", "crc32c_u32", "chacha20_qr"):
        spec = COMPUTE_KERNELS[name]
        rep = verify_compute_kernel(spec, tc, target_arch="arm64")
        assert rep.verified and rep.replayed, f"{name} failed: {rep}"
    print("OK   track2/compute    : 7 representative compute kernels (varint/bitpack/Q4_0/Q4_K/Q8_0/CRC32C/ChaCha20) F* LRAT proved + replayed")


def test_track3_x86_verify_asm(tc) -> None:
    code = (
        "#include <stdint.h>\n"
        "uint32_t swar_ascii16(const uint8_t *p) {\n"
        "  uint64_t a, b;\n"
        "  __builtin_memcpy(&a, p, 8);\n"
        "  __builtin_memcpy(&b, p + 8, 8);\n"
        "  return ((a | b) & 0x8080808080808080ULL) != 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="popt-t3-x86-") as d:
        c = Path(d) / "t.c"
        o = Path(d) / "t.o"
        c.write_text(code, encoding="utf-8")
        subprocess.run(
            [str(tc.clang), "--target=x86_64-linux-gnu", "-O3", "-march=znver5", "-c", str(c), "-o", str(o)],
            check=True,
        )
        from unittest import TestCase
        from pulse_opt.asm_verify import UnsupportedAsmInsn, _validate_object_header

        assert _validate_object_header(o, 62)
        with TestCase().assertRaises(UnsupportedAsmInsn):
            _validate_object_header(o, 183)
        header = o.read_bytes()
        o.write_bytes(header[:5] + b"\x02" + header[6:])
        with TestCase().assertRaises(UnsupportedAsmInsn):
            _validate_object_header(o, 62)
        o.write_bytes(header)
        dis, sha = extract_strict_x86_64_disasm(tc.objdump, o, "swar_ascii16")
        r1 = verify_asm_against_spec(
            disasm=dis,
            raw_code_sha256=sha,
            symbol="swar_ascii16",
            arch="x86_64",
            width_bytes=16,
            hit_set=set(range(128, 256)),
            kind="any_true",
        )
        assert r1.status == "VERIFIED_ASM", r1

    # vzeroupper bug detection
    dis_vzu = [
        "vmovdqu ymm0, ymmword ptr [rdi]",
        "vzeroupper",
        "vpmovmskb eax, ymm0",
        "xor ecx, ecx",
        "test eax, eax",
        "setne cl",
        "mov eax, ecx",
        "ret",
    ]
    r2 = verify_asm_against_spec(
        disasm=dis_vzu,
        raw_code_sha256="0" * 64,
        symbol="vzu_bug",
        arch="x86_64",
        width_bytes=32,
        hit_set=set(range(128, 256)),
        kind="any_true",
    )
    assert r2.status == "REFUTED_ASM", r2

    # bsf zero-input UB detection
    dis_bsf = [
        "vmovdqu xmm0, xmmword ptr [rdi]",
        "vpmovmskb eax, xmm0",
        "bsf eax, eax",
        "ret",
    ]
    r3 = verify_asm_against_spec(
        disasm=dis_bsf,
        raw_code_sha256="0" * 64,
        symbol="bsf_bug",
        arch="x86_64",
        width_bytes=16,
        hit_set=set(range(128, 256)),
        kind="first_pos",
    )
    assert r3.status == "REFUTED_ASM", r3

    # AVX-512 EVEX k-mask + tzcnt
    dis_512 = [
        "vmovdqu xmm0, xmmword ptr [rdi]",
        "vpmovb2m k0, xmm0",
        "kmovd eax, k0",
        "or eax, 0x10000",
        "tzcnt eax, eax",
        "ret",
    ]
    r4 = verify_asm_against_spec(
        disasm=dis_512,
        raw_code_sha256="0" * 64,
        symbol="avx512_first",
        arch="x86_64",
        width_bytes=16,
        hit_set=set(range(128, 256)),
        kind="first_pos",
    )
    assert r4.status == "VERIFIED_ASM", r4

    # Astra P0 regressions:
    # (a) pointer overwrite invalidates integer state (`xor eax,eax; mov rax,rdi; ret` must NOT verify as 0!)
    r_ptr = verify_asm_against_spec(
        disasm=["xor eax, eax", "mov rax, rdi", "ret"],
        raw_code_sha256="0" * 64,
        symbol="ptr_clobber",
        arch="x86_64",
        width_bytes=16,
        hit_set=set(),
        kind="any_true",
    )
    assert r_ptr.status == "UNSUPPORTED_ASM", r_ptr

    # (b) legacy SSE write leaves upper 128b of YMM uninitialized -> reading YMM must fail closed
    r_sse_ymm = verify_asm_against_spec(
        disasm=["movdqu xmm0, xmmword ptr [rdi]", "vpmovmskb eax, ymm0", "ret"],
        raw_code_sha256="0" * 64,
        symbol="sse_ymm_undef",
        arch="x86_64",
        width_bytes=32,
        hit_set=set(range(128, 256)),
        kind="any_true",
    )
    assert r_sse_ymm.status == "UNSUPPORTED_ASM", r_sse_ymm

    # (c) bsf leaves CF undefined -> setc immediately after bsf must fail closed
    r_bsf_cf = verify_asm_against_spec(
        disasm=["xor ecx, ecx", "vmovdqu xmm0, xmmword ptr [rdi]", "vpmovmskb eax, xmm0", "bsf eax, eax", "setc cl", "mov eax, ecx", "ret"],
        raw_code_sha256="0" * 64,
        symbol="bsf_undef_cf",
        arch="x86_64",
        width_bytes=16,
        hit_set=set(range(128, 256)),
        kind="any_true",
    )
    assert r_bsf_cf.status == "UNSUPPORTED_ASM", r_bsf_cf

    # (d) vzeroupper preserves ZMM16..31 (32B AVX-512 using ymm16 after vzeroupper stays VERIFIED_ASM)
    r_zmm16 = verify_asm_against_spec(
        disasm=[
            "vmovdqu8 ymm16, ymmword ptr [rdi]",
            "vzeroupper",
            "vpmovb2m k0, ymm16",
            "kmovd eax, k0",
            "xor ecx, ecx",
            "test eax, eax",
            "setne cl",
            "mov eax, ecx",
            "ret",
        ],
        raw_code_sha256="0" * 64,
        symbol="zmm16_vzu",
        arch="x86_64",
        width_bytes=32,
        hit_set=set(range(128, 256)),
        kind="any_true",
    )
    assert r_zmm16.status == "VERIFIED_ASM", r_zmm16

    # (e) EVEX zero-mask {k1}{z} on vmovdqu8 with k1=0xFFFF matches 16B any_non_ascii
    r_evex_m = verify_asm_against_spec(
        disasm=[
            "mov eax, 0xffff",
            "kmovw k1, eax",
            "vmovdqu8 xmm0 {k1}{z}, xmmword ptr [rdi]",
            "vpmovmskb eax, xmm0",
            "xor ecx, ecx",
            "test eax, eax",
            "setne cl",
            "mov eax, ecx",
            "ret",
        ],
        raw_code_sha256="0" * 64,
        symbol="evex_zmask",
        arch="x86_64",
        width_bytes=16,
        hit_set=set(range(128, 256)),
        kind="any_true",
    )
    assert r_evex_m.status == "VERIFIED_ASM", r_evex_m
    print("OK   track3/x86_asm    : real ELF x86-64 + AVX-512 + EVEX {k1}{z} + ZMM16 VERIFIED_ASM; vzeroupper/bsf/ptr/SSE-YMM guarded")


def test_track4_integrations(tc) -> None:
    # 1. action.yml exists and is non-empty
    act = ROOT / "action.yml"
    assert act.is_file() and "pulse-superopt==" in act.read_text(encoding="utf-8")

    # 2. cargo-pulse-opt scan on a synthetic Cargo crate
    with tempfile.TemporaryDirectory(prefix="popt-t4-cargo-") as d:
        td = Path(d)
        (td / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
        (td / "src").mkdir()
        (td / "src" / "lib.rs").write_text(
            "pub fn has_non_ascii16(b: &[u8; 16]) -> bool {\n"
            "  let mut i = 0;\n"
            "  while i < 16 { if b[i] >= 128 { return true; } i += 1; }\n"
            "  false\n"
            "}\n",
            encoding="utf-8",
        )
        rc = cargo_main(["pulse-opt", "scan", "--manifest-path", str(td / "Cargo.toml"), "--json"])
        assert rc == 0
        # Verify leading-option delegation (`cargo pulse-opt replay --bundle ...`) works cleanly
        rc_rep = cargo_main(["pulse-opt", "replay", "--bundle", str(ROOT / "verification/golden_bundles/pair_ascii16_swar"), "--json"])
        assert rc_rep == 0

    # 3. LLVM 22 PassPlugin build + E2E test (when llvm-config is present)
    llvm_cfg = tc.clang.parent / "llvm-config"
    clangxx = tc.clang.parent / "clang++"
    if llvm_cfg.is_file() and clangxx.is_file():
        inc_dir = subprocess.run([str(llvm_cfg), "--includedir"], capture_output=True, text=True, check=True).stdout.strip()
        with tempfile.TemporaryDirectory(prefix="popt-t4-llvm-") as d:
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

            app_c = td / "app.c"
            rhs_c = td / "rhs.c"
            rhs_ll = td / "rhs.ll"
            app_c.write_text(
                "#include <stdint.h>\n#include <stdio.h>\n"
                "uint32_t f(const uint8_t *p){for(int i=0;i<16;i++)if(p[i]>=128)return 1;return 0;}\n"
                'int main(void){uint8_t a[16]="0123456789abcdef",b[16]="0123456789abcde\\x80";printf("%u %u\\n",f(a),f(b));return 0;}\n',
                encoding="utf-8",
            )
            rhs_c.write_text(
                "#include <stdint.h>\n"
                "uint32_t rhs_f(const uint8_t *p){uint64_t a,b;__builtin_memcpy(&a,p,8);__builtin_memcpy(&b,p+8,8);return ((a|b)&0x8080808080808080ULL)!=0U;}\n",
                encoding="utf-8",
            )
            subprocess.run(tc.clang_host_flags() + ["-O2", "-S", "-emit-llvm", str(rhs_c), "-o", str(rhs_ll)], check=True)
            rhs_sha = hashlib.sha256(rhs_ll.read_bytes()).hexdigest()
            rd = subprocess.run(
                tc.clang_host_flags() + ["-O3", f"-fpass-plugin={plugin}", str(app_c), "-o", str(td / "base")],
                env={**os.environ, "PULSE_OPT_DUMP_LHS_HASH": "f"},
                capture_output=True,
                text=True,
                check=True,
            )
            meta = json.loads(
                [l for l in rd.stderr.splitlines() if l.startswith("PULSE_OPT_LHS_META ")][0][len("PULSE_OPT_LHS_META "):]
            )
            binding = json.dumps(dict(schema="pequiv-bundle-v1", fn_a="f", fn_b="rhs_f", b_ll_sha256=rhs_sha, footprint="lhs-implied", bytes=16)).encode() + b"\n"
            (td / "manifest.json").write_bytes(binding)
            lhs = subprocess.run(tc.clang_host_flags() + ["-O3", "-S", "-emit-llvm", str(app_c), "-o", "-"],
                                 capture_output=True, check=True).stdout
            (td / "a.ll").write_bytes(lhs)
            man = td / "man.json"
            man.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "entries": [
                            {
                                **meta,
                                "bundle_dir": str(td),
                                "bundle_digest": hashlib.sha256(
                                    (f'm={hashlib.sha256(binding).hexdigest()}|a={hashlib.sha256(lhs).hexdigest()}'
                                     f'|b={hashlib.sha256(rhs_ll.read_bytes()).hexdigest()}|lhs={meta["lhs_ir_sha256"]}'
                                     f'|fn={meta["fn_name"]}').encode("utf-8")
                                ).hexdigest(),
                                "rhs_ll_path": str(rhs_ll),
                                "rhs_fn_name": "rhs_f",
                                "rhs_ir_sha256": rhs_sha,
                                "footprint": "lhs-implied",
                                "window_bytes": 16, "use_site": "none",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ro = subprocess.run(
                tc.clang_host_flags() + ["-O3", f"-fpass-plugin={plugin}", str(app_c), "-o", str(td / "opt")],
                env={**os.environ, "PULSE_OPT_MANIFEST": str(man)},
                capture_output=True,
                text=True,
                check=True,
            )
            assert "APPLIED verified replacement" in ro.stderr, ro.stderr
            out = subprocess.run([str(td / "opt")], capture_output=True, text=True, check=True).stdout.strip()
            assert out == "0 1", out
            # Rebind the digest so the plugin must inspect the parsed modules.
            manifest = man.read_text()
            rhs = rhs_ll.read_bytes()

            def expect_rejection(args, metadata, a, b, reason):
                proof = binding.replace(rhs_sha.encode(), hashlib.sha256(b).hexdigest().encode())
                entry_doc = json.loads(manifest)
                entry = entry_doc["entries"][0]
                entry.update(metadata)
                entry["rhs_ir_sha256"] = hashlib.sha256(b).hexdigest()
                entry["bundle_digest"] = hashlib.sha256(
                    (f'm={hashlib.sha256(proof).hexdigest()}|a={hashlib.sha256(a).hexdigest()}'
                     f'|b={entry["rhs_ir_sha256"]}|lhs={metadata["lhs_ir_sha256"]}|fn=f').encode()
                ).hexdigest()
                man.write_text(json.dumps(entry_doc))
                (td / "manifest.json").write_bytes(proof)
                (td / "a.ll").write_bytes(a)
                rhs_ll.write_bytes(b)
                rejected = subprocess.run(args, env={**os.environ, "PULSE_OPT_MANIFEST": str(man)},
                                          capture_output=True, text=True, check=True)
                assert "APPLIED" not in rejected.stderr and reason in rejected.stderr, (reason, rejected.stderr)

            for a, b, reason in (
                (lhs.replace(b'target triple = "', b'target triple = "bad-', 1), rhs, "incompatible bundle LHS"),
                (lhs.replace(b"nounwind", b"convergent nounwind"), rhs, "LHS semantic attribute mismatch"),
                (lhs, rhs.replace(b"@rhs_f(ptr ", b"@rhs_f(ptr dereferenceable_or_null(64) ", 1),
                 "stronger RHS argument precondition"),
            ):
                assert (a, b) != (lhs, rhs)
                expect_rejection(ro.args, meta, a, b, reason)

            # Inspect x86 IR without executing host-incompatible instructions.
            scalar = td / "scalar.ll"
            scalar.write_text('define float @f(float %x) nounwind "target-features"="+avx512f" { ret float %x }\n')
            cmd = [str(tc.clang), "--target=x86_64-linux-gnu", "-mavx512f", "-O3", "-S", "-emit-llvm",
                   f"-fpass-plugin={plugin}", str(scalar), "-o", "-"]
            dumped = subprocess.run(cmd, env={**os.environ, "PULSE_OPT_DUMP_LHS_HASH": "f"},
                                    capture_output=True, text=True, check=True)
            info = json.loads(next(line.split(" ", 1)[1] for line in dumped.stderr.splitlines()
                                   if line.startswith("PULSE_OPT_LHS_META ")))
            prefix = (f'target triple = "{info["target_triple"]}"\n'
                      f'target datalayout = "{info["data_layout"]}"\n')
            base = "define float @rhs_f(float %x) nounwind {\n  ret float %x\n}\n"
            expect_rejection(cmd, info, dumped.stdout.encode(),
                             (prefix + base.replace("float %x)", "float nofpclass(nan) %x)")).encode(),
                             "stronger RHS argument precondition")
            vec = "<16 x i32>"
            intrinsic = "@llvm.x86.avx512.vpdpbusd.512"
            args = ", ".join([vec + " zeroinitializer"] * 3)
            call = f"%v = call {vec} {intrinsic}({args})\n  ret"
            vnni = base.replace("ret float", call + " float") + f"declare {vec} {intrinsic}({vec}, {vec}, {vec})\n"
            expect_rejection(cmd, info, dumped.stdout.encode(), (prefix + vnni).encode(), "SIGILL guard")
            man.write_text(manifest)
            rhs_ll.write_bytes(rhs)
            # Moving a newline across the file boundary preserves raw concatenation.
            (td / "manifest.json").write_bytes(binding[:-1])
            (td / "a.ll").write_bytes(binding[-1:] + lhs)
            moved = subprocess.run(ro.args, env={**os.environ, "PULSE_OPT_MANIFEST": str(man)},
                                   capture_output=True, text=True, check=True)
            assert "APPLIED" not in moved.stderr and "invalid bundle binding" in moved.stderr, moved.stderr
            (td / "manifest.json").write_bytes(binding)
            (td / "a.ll").write_bytes(lhs)
            # Tamper RHS -> must reject
            rhs_ll.write_text(rhs_ll.read_text() + "\n; tamper\n")
            rt = subprocess.run(
                tc.clang_host_flags() + ["-O3", f"-fpass-plugin={plugin}", str(app_c), "-o", str(td / "tamper")],
                env={**os.environ, "PULSE_OPT_MANIFEST": str(man)},
                capture_output=True,
                text=True,
                check=True,
            )
            assert "rhs_ir_sha256 mismatch" in rt.stderr and "APPLIED" not in rt.stderr, rt.stderr
    print("OK   track4/integrate  : action.yml + cargo-pulse-opt + LLVM 22 PassPlugin (valid + tamper rejection)")


def test_asm_snapshots(tc) -> None:
    from pulse_opt import asm_verify

    code = ["xor eax, eax", "ret"]
    hits = set()
    original = tuple(code)

    def solve(*args, **kwargs):
        code.clear()
        hits.add(1)
        return subprocess.CompletedProcess(args, 0, "unsat", "")

    with patch.object(subprocess, "run", solve):
        result = verify_asm_against_spec(disasm=code, raw_code_sha256="0" * 64, symbol="f",
                                        arch="x86_64", width_bytes=16, hit_set=hits, kind="any_true")
    assert result.verified and result.disasm == original and result.hit_set_size == 0, result

    relocations = {0: ("PAGE", ("ro", "c", 0), bytes(16))}
    spec = asm_verify._spec_smt2_for_byte_class

    def clear_relocations(*args):
        relocations.clear()
        return spec(*args)

    with patch.object(asm_verify, "_spec_smt2_for_byte_class", clear_relocations):
        result = verify_asm_against_spec(disasm=list(original), raw_code_sha256="0" * 64, symbol="f",
                                        arch="x86_64", width_bytes=16, hit_set=set(), kind="any_true",
                                        const_pool_relocs=relocations)
    assert result.status == "UNSUPPORTED_ASM" and "relocations" in result.detail, result

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        target, other = root / "first.h", root / "second.h"
        target.write_text("#include <stdint.h>\nuint32_t f(const uint8_t *p) { return 0; }\n")
        other.write_bytes(target.read_bytes())
        for name in ("candidate", "reference"):
            link = root / (name + ".h")
            link.symlink_to(target)

            def swap(**kwargs):
                if link.resolve() == target.resolve():
                    link.unlink()
                    link.symlink_to(other)
                return verify_asm_against_spec(**kwargs)

            with patch.object(asm_verify, "verify_asm_against_spec", swap):
                result = asm_verify.verify_asm_from_source(
                    source_path=link if name == "candidate" else target, fn_name="f", tc=tc,
                    ref_source_path=link if name == "reference" else target)
            assert result.status == "UNPROVED_REF" and "changed" in result.detail, result


def main() -> int:
    tc = load_toolchain()
    test_asm_snapshots(tc)
    test_track1_supercoder(tc)
    test_track2_compute_kernels(tc)
    test_track3_x86_verify_asm(tc)
    test_track4_integrations(tc)
    print("PASS test_v20_frontier: all 4 v2.0 tracks verified end-to-end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
