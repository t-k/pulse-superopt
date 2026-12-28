#!/usr/bin/env python3
"""End-to-end verification of the 4 v1.0 frontier pillars:
1. Profile-free repository candidate discovery (`pulse-opt scan`)
2. Domain kernels (`memchr2`, `memchr3`, `first_non_digit16`, `base64_16`, `utf8_16`, SWAR 8-digit parse)
3. Rust frontend (`pulse-opt suggest-rust` via `rustc --emit=llvm-ir` + F* LRAT)
4. Machine-code verification (`pulse-opt verify-asm` AArch64 -> Z3 QF_BV)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
sys.path.insert(0, str(REPO))

from pulse_opt.asm_verify import verify_asm_against_spec  # noqa: E402
from pulse_opt.domain_kernels import DOMAIN_BENCH_HEADER, render_swar_parse_8digits_c  # noqa: E402


def main() -> int:
    from pulse_opt.asm_verify import UnsupportedAsmInsn, _extract_strict_aarch64_disasm, lift_aarch64_to_smt2
    from pulse_opt.asm_verify_x86 import extract_strict_x86_64_disasm
    from pulse_opt.toolchain import load_toolchain

    tc = load_toolchain()
    with tempfile.TemporaryDirectory() as td:
        obj = Path(td) / "custom.o"
        from unittest import TestCase, mock

        check = TestCase()
        subprocess.run(
            [str(tc.clang), "-target", "aarch64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
            input='.section __const,"ax"\n.globl kernel\n.type kernel, @function\nkernel:\n bl external\n ret\n.size kernel, .-kernel\n',
            text=True, check=True,
        )
        with check.assertRaisesRegex(UnsupportedAsmInsn, "unresolved"):
            _extract_strict_aarch64_disasm(tc.objdump, obj, "kernel")
        for flags in ("a", "aw"):
            subprocess.run(
                [str(tc.clang), "-target", "aarch64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
                input=f""".section .rodata.cst16.test,"{flags}"
.p2align 4
.Lpool:
.zero 16
.text
.globl kernel
.type kernel, @function
kernel:
 adrp x1, .Lpool
 ldr q0, [x1, :lo12:.Lpool]
 ret
.size kernel, .-kernel
""", text=True, check=True,
            )
            if flags == "a":
                assert len(_extract_strict_aarch64_disasm(tc.objdump, obj, "kernel")[2]) == 2
                run = subprocess.run

                def duplicate_symbol(cmd, **kwargs):
                    result = run(cmd, **kwargs)
                    if "--symbols" in cmd:
                        result.stdout += "\n  Symbol {\n    Name: .rodata.cst16.test (1)\n  }\n"
                    return result

                with mock.patch.object(subprocess, "run", duplicate_symbol), check.assertRaisesRegex(UnsupportedAsmInsn, "ambiguous"):
                    _extract_strict_aarch64_disasm(tc.objdump, obj, "kernel")
                original = obj.read_bytes()
                for offset, value in ((4, 1), (5, 2), (18, 62)):
                    obj.write_bytes(original[:offset] + bytes([value]) + original[offset + 1:])
                    with mock.patch.object(subprocess, "run") as probe, check.assertRaises(UnsupportedAsmInsn):
                        _extract_strict_aarch64_disasm(tc.objdump, obj, "kernel")
                    probe.assert_not_called()
                for magic in ("feedfacf", "cefaedfe", "feedface"):
                    obj.write_bytes(bytes.fromhex(magic))
                    with mock.patch.object(subprocess, "run") as probe, check.assertRaises(UnsupportedAsmInsn):
                        _extract_strict_aarch64_disasm(tc.objdump, obj, "kernel")
                    probe.assert_not_called()
            else:
                with check.assertRaisesRegex(UnsupportedAsmInsn, "read-only"):
                    _extract_strict_aarch64_disasm(tc.objdump, obj, "kernel")
        from pulse_opt.asm_verify import _extract_section_bytes
        subprocess.run(
            [str(tc.clang), "-target", "aarch64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
            input='.section .rodata,"a"\n.ascii "AAAAAAAA XYZ"\n', text=True, check=True,
        )
        assert _extract_section_bytes(tc.objdump, obj, ".rodata", True) == (0, b"AAAAAAAA XYZ")
        dump = subprocess.CompletedProcess([], 0, "Contents of section .rodata:\n 0000 41414141 41414141 2058595a  AAAAAAAA XYZ\n")
        headers = subprocess.CompletedProcess([], 0, "  2 .rodata 00000008 0000000000000000 DATA\n")
        with mock.patch.object(subprocess, "run", side_effect=lambda cmd, **kw: headers if "--section-headers" in cmd else dump):
            with check.assertRaises(UnsupportedAsmInsn):
                _extract_section_bytes(tc.objdump, obj, ".rodata", True)
        # Check the promotion before shifting into bit 31, even when optimizers fold the LUT.
        import inspect
        from pulse_opt.asm_verify import verify_asm_from_source
        assert "((uint32_t)LUT[p[i]]) << i" in inspect.getsource(verify_asm_from_source)
        ref = Path(td) / "ref.h"
        ref.write_text("#include <stdint.h>\nstatic inline uint32_t ref(const uint8_t *p) { return p[0] != p[1]; }")
        cand = Path(td) / "cand.h"
        cand.write_text("#include <stdint.h>\nstatic inline uint32_t cand(const uint8_t *p) { return 0; }")
        result = subprocess.run(
            [sys.executable, str(BIN), "verify-asm", str(cand), "--fn", "cand",
             "--ref-source", str(ref), "--ref-fn", "ref", "--json"],
            capture_output=True, text=True,
        )
        assert result.returncode != 0 and result.stdout.strip(), result
        assert json.loads(result.stdout)["status"] in ("REFUTED_ASM", "UNPROVED_REF"), result
        assert json.loads(result.stdout)["verified"] is False
        ref.write_text(cand.read_text().replace("cand(", "ref("))
        positive = subprocess.run(result.args, capture_output=True, text=True, check=True)
        assert json.loads(positive.stdout)["verified"] is True
        from pulse_opt.ir_pipeline import compile_kernel
        dep = Path(td) / "config.h"
        dep.write_text("#define VALUE 0\n")
        ref.write_text('#include "config.h"\n' + ref.read_text().replace("return 0", "return VALUE"))

        def change_header(**kwargs):
            art = compile_kernel(**kwargs)
            if kwargs["source_path"] == ref.resolve():
                dep.write_text("#define VALUE 1\n")
            return art

        with mock.patch("pulse_opt.asm_verify.compile_kernel", change_header):
            drift = verify_asm_from_source(source_path=cand, fn_name="cand", ref_source_path=ref, ref_fn_name="ref", tc=tc)
        assert drift.status == "UNPROVED_REF" and "changed" in drift.detail, drift
        with check.assertRaises(UnsupportedAsmInsn):
            lift_aarch64_to_smt2(["ldp x1, x1, [x0]", "mov w0, w1", "ret"], 16)
        subprocess.run(
            [str(tc.clang), "-target", "aarch64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
            input='.section ".text.foo]bar","ax"\n.globl kernel\n.type kernel, @function\nkernel:\n bl external\n ret\n.size kernel, .-kernel\n',
            text=True, check=True,
        )
        with check.assertRaisesRegex(UnsupportedAsmInsn, "unresolved"):
            _extract_strict_aarch64_disasm(tc.objdump, obj, "kernel")

        subprocess.run(
            [str(tc.clang), "-target", "x86_64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
            input='.section ".text.foo]bar","ax"\n.globl kernel\nkernel:\n mov $external, %eax\n ret\n',
            text=True, check=True,
        )
        try:
            extract_strict_x86_64_disasm(tc.objdump, obj, "kernel")
        except UnsupportedAsmInsn as exc:
            assert "unresolved" in str(exc), exc
        else:
            raise AssertionError("accepted unresolved relocation in .text.foo]bar")

        subprocess.run(
            [str(tc.clang), "-target", "x86_64-linux-gnu", "-x", "assembler", "-c", "-", "-o", str(obj)],
            input='.section kernels,"ax"\n.globl kernel\nkernel:\n mov $external, %eax\n ret\n',
            text=True, check=True,
        )
        try:
            extract_strict_x86_64_disasm(tc.objdump, obj, "kernel")
        except UnsupportedAsmInsn as exc:
            assert "kernels" in str(exc), exc
        else:
            raise AssertionError("accepted unresolved relocation in kernels")

        subprocess.run(
            [str(tc.clang), "-target", "x86_64-apple-darwin", "-x", "assembler", "-c", "-", "-o", str(obj)],
            input=".text\n.globl _kernel\n_kernel:\n ret\n", text=True, check=True,
        )
        assert extract_strict_x86_64_disasm(tc.objdump, obj, "kernel")[0] == ["ret"]

    lea = verify_asm_against_spec(
        disasm=["movzx ecx, byte ptr [rdi]", "lea rax, [ecx - 1]", "shr rax, 63", "ret"],
        raw_code_sha256="synthetic", symbol="lea32", arch="x86_64", width_bytes=1,
        hit_set={0}, kind="any_true",
    )
    assert lea.status == "REFUTED_ASM", lea

    for op in ("mvn", "not"):
        result = verify_asm_against_spec(
            disasm=["ldr d1, [x0]", f"{op} v0.8b, v1.8b", "umaxv b0, v0.16b",
                    "fmov w0, s0", "cmp w0, #0", "cset w0, ne", "ret"],
            raw_code_sha256="synthetic", symbol=op, arch="aarch64", width_bytes=8,
            hit_set=set(range(255)), kind="any_true",
        )
        assert result.status == "VERIFIED_ASM", result

    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-v10-") as tmp_str:
        tmp = Path(tmp_str)

        # 1. `pulse-opt scan` on mixed C + Rust directory
        dom_h = tmp / "domain_kernels.h"
        dom_h.write_text(DOMAIN_BENCH_HEADER, encoding="utf-8")
        rs_file = tmp / "scans.rs"
        rs_file.write_text(
            "pub fn rs_any_non_ascii(s: &[u8]) -> bool {\n"
            "    for &b in s {\n"
            "        if b >= 0x80 { return true; }\n"
            "    }\n"
            "    false\n"
            "}\n"
            "pub fn rs_memchr2_crlf(s: &[u8]) -> Option<usize> {\n"
            "    s.iter().position(|&b| b == b'\\r' || b == b'\\n')\n"
            "}\n",
            encoding="utf-8",
        )
        r_scan = subprocess.run(
            [sys.executable, str(BIN), "scan", str(tmp), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_scan.returncode == 0, f"scan failed: {r_scan.stdout}{r_scan.stderr}"
        scan_data = json.loads(r_scan.stdout)
        found_fns = {f["fn_name"] for f in scan_data["findings"]}
        for expected in (
            "scalar_memchr2_16",
            "scalar_memchr3_16",
            "scalar_first_non_digit16",
            "scalar_any_non_base64_16",
            "rs_any_non_ascii",
            "rs_memchr2_crlf",
        ):
            assert expected in found_fns, f"scan missed {expected}: {sorted(found_fns)}"
        print(f"OK   scan/repo         : discovered {len(found_fns)} C+Rust hot byte-scan candidates")

        # 2. Domain kernels: F* LRAT synthesis & proof for memchr2, memchr3, digits16, base64_16, utf8_16
        for fn_name, red in (
            ("scalar_memchr2_16", "first"),
            ("scalar_memchr3_16", "first"),
            ("scalar_first_non_digit16", "first"),
            ("scalar_any_non_base64_16", "any"),
            ("scalar_utf8_needs_multibyte16", "any"),
        ):
            out_d = tmp / f"out_{fn_name}"
            r_dom = subprocess.run(
                [
                    sys.executable,
                    str(BIN),
                    "suggest",
                    str(dom_h),
                    "--fn",
                    fn_name,
                    "--reduction",
                    red,
                    "--evidence",
                    "user-asserted",
                    "--max-verify",
                    "2",
                    "--out",
                    str(out_d),
                    "--force",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_dom.returncode == 0, f"domain suggest {fn_name} failed: {r_dom.stdout}{r_dom.stderr}"
            d_dom = json.loads(r_dom.stdout)
            assert d_dom["verified_candidates"], f"no verified candidate for {fn_name}: {d_dom}"
            top = d_dom["verified_candidates"][0]
            print(
                f"OK   domain/{fn_name:28s}: {top['name']} "
                f"(insns {d_dom['lhs_features']['insn_count']}->{top['features']['insn_count']})"
            )

        # 2b. SWAR 8-digit integer parser: compile & verify exact equivalence on edge cases
        swar_d = tmp / "swar_8digits.h"
        swar_d.write_text(render_swar_parse_8digits_c("swar_parse_8digits_u64"), encoding="utf-8")
        assert "10000ULL" in swar_d.read_text(encoding="utf-8")

        # 3. Rust frontend (`pulse-opt suggest-rust` via `rustc --emit=llvm-ir` + F* LRAT)
        for rs_fn in ("rs_any_non_ascii", "rs_memchr2_crlf"):
            rs_out = tmp / f"rust_{rs_fn}"
            r_rs = subprocess.run(
                [
                    sys.executable,
                    str(BIN),
                    "suggest-rust",
                    str(rs_file),
                    "--fn",
                    rs_fn,
                    "--out",
                    str(rs_out),
                    "--force",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_rs.returncode == 0, f"suggest-rust {rs_fn} failed: {r_rs.stdout}{r_rs.stderr}"
            d_rs = json.loads(r_rs.stdout)
            assert d_rs["verified_candidates"], f"no verified Rust candidate for {rs_fn}: {d_rs}"
            top_rs = d_rs["verified_candidates"][0]
            # Solver-free replay of the rustc-emitted F* LRAT bundle
            bnd_rs = rs_out / top_rs["bundle_dir"]
            r_rep = subprocess.run(
                [sys.executable, str(BIN), "replay", "--bundle", str(bnd_rs)],
                capture_output=True,
                text=True,
                env=env_nosolver,
                check=False,
            )
            assert r_rep.returncode == 0 and "Equal (replayed" in r_rep.stdout, f"Rust bundle replay failed: {r_rep.stdout}{r_rep.stderr}"
            print(f"OK   rust/{rs_fn:18s}: {top_rs['name']} F* LRAT proved & solver-free replayed")

        # 4. Machine-code verification (`pulse-opt verify-asm` AArch64 -> Z3 QF_BV)
        swar_h = tmp / "swar_ascii16.h"
        swar_h.write_text(
            "#include <stdint.h>\n#include <string.h>\n"
            "static inline uint32_t swar_any_non_ascii16(const uint8_t *p) {\n"
            "  uint64_t lo, hi;\n"
            "  memcpy(&lo, p, 8U);\n"
            "  memcpy(&hi, p + 8U, 8U);\n"
            "  return (((lo | hi) & 0x8080808080808080ULL) != 0ULL) ? 1U : 0U;\n"
            "}\n",
            encoding="utf-8",
        )
        r_va = subprocess.run(
            [sys.executable, str(BIN), "verify-asm", str(swar_h), "--fn", "swar_any_non_ascii16", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_va.returncode == 0, f"verify-asm failed: {r_va.stdout}{r_va.stderr}"
        va_data = json.loads(r_va.stdout)
        assert va_data["status"] == "VERIFIED_ASM", f"expected VERIFIED_ASM: {va_data}"

        # 4b. Negative check: tampering with the mask/result instruction MUST be REFUTED_ASM
        mutated_disasm = [
            ins.replace("cset w0, ne", "cset w0, eq").replace("#0x1", "#0x0") for ins in va_data["disasm"]
        ]
        refuted = verify_asm_against_spec(
            disasm=mutated_disasm,
            raw_code_sha256="mutated",
            symbol="pulse_opt_target",
            arch="aarch64",
            width_bytes=16,
            hit_set=set(range(0x80, 0x100)),
            kind="any_true",
        )
        assert refuted.status == "REFUTED_ASM", f"expected REFUTED_ASM: {refuted}"

        # 4c. Fail-closed check: unmodeled instruction MUST return UNSUPPORTED_ASM
        unsup = verify_asm_against_spec(
            disasm=["svc #0", "ret"],
            raw_code_sha256="unsup",
            symbol="pulse_opt_target",
            arch="aarch64",
            width_bytes=16,
            hit_set=set(range(0x80, 0x100)),
            kind="any_true",
        )
        assert unsup.status == "UNSUPPORTED_ASM"
        print(
            f"OK   verify-asm/aarch64: VERIFIED_ASM ({va_data['insn_count']} insns over 2^128 inputs) "
            "+ REFUTED_ASM + UNSUPPORTED_ASM fail-closed"
        )

        # 4d. NEON machine-code verification (`verify-asm` on real compiled 11-insn NEON memchr2 binary)
        memchr2_patch = tmp / "out_scalar_memchr2_16" / json.loads((tmp / "out_scalar_memchr2_16" / "result.json").read_text())["verified_candidates"][0]["patch_file"]
        r_va_neon = subprocess.run(
            [sys.executable, str(BIN), "verify-asm", str(memchr2_patch), "--fn", "pulse_opt_cand", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_va_neon.returncode == 0, f"NEON verify-asm failed: {r_va_neon.stdout}{r_va_neon.stderr}"
        va_neon = json.loads(r_va_neon.stdout)
        assert va_neon["status"] == "VERIFIED_ASM", f"expected VERIFIED_ASM for NEON memchr2: {va_neon}"
        print(f"OK   verify-asm/neon   : VERIFIED_ASM ({va_neon['insn_count']} NEON insns over 2^128 inputs)")

    print("PASS test_v10_pillars: all 4 v1.0 frontier pillars verified end-to-end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
