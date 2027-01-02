"""Fixed-window proof, machine-code audit and call-site integration tests."""
from unittest.mock import patch
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pulse_opt.toolchain import load_toolchain
from pulse_opt.f64_opt import prove_f64_kernel, synthesize_f64_c
from pulse_opt.ct_opt import prove_constant_time_kernel, audit_asm_constant_time
from pulse_opt.span_opt import _prove_generated_pair
from pulse_opt.supercoder import optimize_template_subexpr


class Expansion(unittest.TestCase):
    def setUp(self):
        self.tc = load_toolchain()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve()

    def test_f64(self):
        model = ROOT / "verification/pict/v32_expansion.pict"
        seed = model.with_suffix(".seed.tsv")
        rows = subprocess.check_output(["pict", str(model), f"/e:{seed}"], text=True)
        table = self.out / "rows.tsv"
        table.write_text(rows)
        subprocess.run(["pict-check", model, seed, table], check=True)
        for row in rows.splitlines()[1:]:
            op, count, threshold = row.split()
            with self.subTest(row=row):
                result = prove_f64_kernel(op, int(count), self.tc, self.out, thresh=float(threshold))
                self.assertTrue(result["verified"], result["verdict"])

    def test_invalid_threshold(self):
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ValueError):
                synthesize_f64_c("f64_count_gt", 2, thresh=value)

    def test_mutations(self):
        for op, bad in [("f64_any_nan", "p[0] < p[0] || p[1] < p[1]"),
                        ("f64_any_neg_sign", "(__builtin_signbit(p[0]) && p[0]!=0) | !!__builtin_signbit(p[1])")]:
            ref = synthesize_f64_c(op, 2, "kernel", reference=True)
            mutant = "unsigned kernel(const double *p){return " + bad + ";}"
            ok, msg = _prove_generated_pair(self.tc, ref, mutant, "kernel", 16, self.out / op)
            self.assertFalse(ok)
            self.assertIn("NotEqual", msg)

    def test_ct(self):
        for op, width in [("ct_memeq", 16), ("ct_memeq", 32), ("ct_select_u32", 4), ("ct_lookup16", 16)]:
            with self.subTest(op=op, width=width):
                result = prove_constant_time_kernel(op, width, self.tc, self.out)
                self.assertTrue(result["verified"], (result["contracts"], result["ct_audit"]))

    def test_reject(self):
        obj = self.out / "bad.o"
        src = """unsigned branch(volatile unsigned *p){if (*p) return 1; return p[1];}
        unsigned divide(unsigned a,unsigned b){return a/b;}
        unsigned lookup(unsigned *p,unsigned i){return p[i];}
        unsigned safe(unsigned a,unsigned b){return a ^ b;}"""
        for target in ("aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"):
            subprocess.run([self.tc.clang, "-target", target, "-O3", "-x", "c", "-", "-c", "-o", obj],
                           input=src, text=True, check=True)
            safe = audit_asm_constant_time(obj, "safe", self.tc)
            self.assertTrue(safe["constant_time_asm_verified"], safe)
            for name in ("branch", "divide", "lookup", "missing"):
                with self.subTest(target=target, name=name):
                    audit = audit_asm_constant_time(obj, name, self.tc)
                    self.assertFalse(audit["constant_time_asm_verified"], audit)
                    if name != "missing":
                        self.assertGreater(audit["insn_count"], 0)

    def test_instruction_audit(self):
        obj = self.out / "stub.o"
        obj.touch()
        with self.assertRaises(ValueError):
            audit_asm_constant_time(obj, "bad,name", self.tc)
        for arch, body, expected in (
            ("aarch64", "add x8, x0, x1;ldrb w9, [x8]", False),
            ("aarch64", "adrp x8, 0;ldr q1, [x8]", True),
            ("aarch64", "adrp x8, 0;add x8, x8, x1;ldr q1, [x8]", False),
            ("aarch64", "add x8, x0, #8;ldrb w9, [x8]", True),
            ("aarch64", "ldr w0, [x1];ldr w9, [x0]", False),
            ("aarch64", "fdiv d0, d1, d2", False),
            ("aarch64", "ld1 {v0.16b}, [x0], x1", False),
            ("x86-64", "divsd %xmm0, %xmm1", False),
            ("x86-64", "jmpq *%rax", False),
            ("x86-64", "nopw %cs:(%rax,%rax);leaq (%rax,%rax), %rdx", True),
            ("x86-64", "leaq (%rdi,%rsi), %rax;movl (%rax), %eax", False),
            ("x86-64", "movq %rdi, %rax;addq $8, %rax;movl (%rax), %eax", True),
        ):
            listing = f"file format elf64-{arch}\n0 <kernel>:\n" + "\n".join(
                f"{i:x}: {insn}" for i, insn in enumerate(body.split(";") + ["ret"]))
            with self.subTest(body=body), patch("pulse_opt.ct_opt.subprocess.run") as run:
                run.return_value = subprocess.CompletedProcess([], 0, listing, "")
                audit = audit_asm_constant_time(obj, "kernel", self.tc)
                self.assertEqual(audit["constant_time_asm_verified"], expected, audit)
                if body.startswith("add x8, x0, x1"):
                    self.assertIn("secret_derived_memory_access", audit["violations"])

    def test_failed_proof(self):
        with patch("pulse_opt.ct_opt._prove_generated_pair", return_value=(False, "failed")), patch(
                "pulse_opt.ct_opt.audit_asm_constant_time") as audit:
            result = prove_constant_time_kernel("ct_lookup16", 16, self.tc, self.out / "failed")
            audit.assert_not_called()
            self.assertEqual(result["ct_audit"]["violations"], ["lrat_proof_failed"])

    def test_manifest_cli(self):
        from pulse_opt import cli
        for site in ("ne_zero", "ne0"):
            with patch.object(cli, "emit_llvm_manifest", return_value={}) as emit:
                self.assertEqual(cli.main(["emit-llvm-manifest", "--replace-mode", "callsite",
                    "--use-site", site, "--bundle", "b", "--source", "s", "--fn", "f",
                    "--plugin", "p", "--out", "o", "--json"]), 0)
                self.assertEqual(emit.call_args.kwargs["use_site"], "ne_zero")
                self.assertEqual(emit.call_args.kwargs["replace_mode"], "callsite")

    def test_callsite(self):
        from pulse_opt.ir_pipeline import compile_kernel
        from pulse_opt.llvm_manifest import emit_llvm_manifest
        from pulse_opt.toolchain import prove_subprocess_env

        tc = self.tc
        if not all((tc.clang.parent / exe).is_file() for exe in ("llvm-config", "clang++")):
            self.skipTest("LLVM plugin development tools unavailable")
        plugin = self.out / "pass.so"
        inc = subprocess.check_output([tc.clang.parent / "llvm-config", "--includedir"], text=True).strip()
        flags = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
        if sys.platform == "darwin":
            flags += ["-undefined", "dynamic_lookup"]
        subprocess.run([tc.clang.parent / "clang++", *flags, "-std=c++17", "-fno-rtti", "-shared",
                        "-isystem", inc, ROOT / "llvm_plugin/PulseSuperoptPass.cpp", "-o", plugin], check=True)
        src = self.out / "app.c"
        cases = [("ne_zero", "ne0", "!=0"), ("eq_zero", "eq0", "==0"),
                 ("lt_16", "lt16", "<16"), ("ne_16", "ne16", "!=16"),
                 ("eq_zero", "none", "==0")]
        for site, wrapper, predicate in cases:
            src.write_text("""#include <stdint.h>
uint32_t read_byte(const uint8_t *p){return p[0];}
int match(const uint8_t *p){return read_byte(p)PRED;}
int other(const uint8_t *p){return read_byte(p)==7;}
""".replace("PRED", predicate))
            art = compile_kernel(src, "read_byte", wrapper, self.out / "lhs", tc)
            bundle = self.out / wrapper
            tool = tc.pulse_equiv_root / "tools/pequiv-bundle.py"
            subprocess.run([sys.executable, tool, "--root", tc.pulse_equiv_root, "prove-pair",
                            "--a", str(art.ll_path), "pulse_opt_target", "--b", str(art.ll_path), "pulse_opt_target",
                            "--bytes", "16", "--fuel", "256", "--footprint", "window", "--emit-bundle", bundle],
                           check=True, env=prove_subprocess_env())
            manifest = self.out / "manifest.json"
            cpu_flags = [f"--target={tc.target_triple()}", ("-mcpu=" if tc.arch == "aarch64" else "-march=") + tc.cpu]

            def emit(mode: str):
                return emit_llvm_manifest(bundle_dir=bundle, source_path=src, fn_name="read_byte", plugin_path=plugin,
                                          out_manifest=manifest, tc=tc, allow_window=True, use_site=site,
                                          replace_mode=mode, extra_cflags=cpu_flags)
            with self.assertRaisesRegex(ValueError, "use_site"):
                emit("body")
            entry = emit("callsite")["entries"][0]
            self.assertEqual((entry["replace_mode"], entry["use_site"]), ("callsite", site))
            proc = subprocess.run(tc.clang_host_flags() + ["-O3", *cpu_flags, f"-fpass-plugin={plugin}", "-S", "-emit-llvm",
                                  str(src), "-o", "-"], env=dict(os.environ, PULSE_OPT_ALLOW_WINDOW="1", PULSE_OPT_MANIFEST=str(manifest)),
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("APPLIED 1 verified callsite", proc.stderr)
            self.assertIn("@read_byte(", proc.stdout)
            self.assertEqual(entry["fused"], wrapper != "none")

    def test_expr(self):
        result = optimize_template_subexpr("((x | y) - (x & y))", ["x", "y"], tc=self.tc, out_dir=self.out)
        self.assertTrue(result["verified"], result)
        self.assertIn("^", result["winning_expr"])


if __name__ == "__main__":
    unittest.main()
