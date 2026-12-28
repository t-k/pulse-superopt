"""Tests for Z/2^32Z symbolic polynomial normal-form verifier (`pulse_opt.dot_verify`)."""

from __future__ import annotations

import io
import json
import platform
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt.cli import main as cli_main
from pulse_opt.dot_verify import (
    emit_q8_0_sdot_4way_c,
    verify_i8_mul_widening_lemma,
    verify_q8_0_sdot_equivalence,
    verify_sdot_llvm_ir,
)
from pulse_opt.toolchain import load_toolchain


class DotVerifyTest(unittest.TestCase):
    def test_llvm_quoted_boundaries(self) -> None:
        from pulse_opt.ir_pipeline import strip_llvm_comments

        for value in ('"x"', '"xy"', r'"a\22;b"', r'"abc\"'):
            self.assertEqual(strip_llvm_comments(value + ";z"), value + "  ")
        for sep in ("\r", "\n", "\r\n"):
            with self.assertRaisesRegex(ValueError, "Multiline LLVM string"):
                strip_llvm_comments('"x' + sep + 'y"')
        with self.assertRaisesRegex(ValueError, "Unterminated LLVM string"):
            strip_llvm_comments('"xy')

    def test_nonpositive_ir_size(self) -> None:
        ir = "define i32 @dot(ptr %a, ptr %b) {\n  ret i32 0\n}"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "dot.ll"
            path.write_text(ir)
            for n in (-1, 0):
                with self.assertRaises(ValueError):
                    verify_sdot_llvm_ir(ir, "dot", n)
                self.assertEqual(cli_main(["verify-dot-sdot", "--ir", str(path), "--fn", "dot", "--elems", str(n)]), 4)

    def test_i16_product_provenance(self) -> None:
        ir = """define i32 @dot(ptr %a, ptr %b) {
  %x = load i8, ptr %a
  %y = load i8, ptr %b
  %u = sext i8 %x to i16
  %v = sext i8 %y to i16
  %p = mul nsw i16 %u, %v
  %r = sext i16 %p to i32
  ret i32 %r
}"""
        from unittest.mock import patch
        from pulse_opt.dot_verify import Poly32

        with patch("pulse_opt.dot_verify.verify_i8_mul_widening_lemma", return_value=False):
            self.assertFalse(verify_sdot_llvm_ir(ir, "dot", 1).verified)
        for stmt in ("%p = mul nsw i16 %u, %v", "ret i32 %r", "%x = load i8, ptr %a"):
            bad = ir.replace(stmt, stmt + " #0") + "\nattributes #0 = { nounwind }"
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot", 1).status, "UNSUPPORTED_IR")
        dbg_meta = (
            '\n!llvm.dbg.cu = !{!997}'
            '\n!llvm.module.flags = !{!995}'
            '\n!995 = !{i32 2, !"Debug Info Version", i32 3}'
            '\n!999 = !DILocation(line: 1, scope: !998)'
            '\n!998 = distinct !DISubprogram(name: "dot", type: !994, unit: !997)'
            '\n!994 = !DISubroutineType(types: !{})'
            '\n!997 = distinct !DICompileUnit(language: DW_LANG_C11, file: !996)'
            '\n!996 = !DIFile(filename: "dot.c", directory: ".")'
        )
        for tag in ("dbg", "tbaa", "prof", "loop", "llvm.loop", "alias.scope", "noalias", "custom"):
            attached = ir.replace("ptr %a\n", f"ptr %a, !{tag} !999\n")
            if tag == "dbg":
                attached = attached.replace(") {", ") !dbg !998 {", 1)
            self.assertEqual(verify_sdot_llvm_ir(attached, "dot", 1).status, "UNSUPPORTED_IR")
            suffix = dbg_meta if tag == "dbg" else "\n!999 = !{}"
            result = verify_sdot_llvm_ir(attached + suffix, "dot", 1)
            self.assertEqual(result.verified, tag in ("dbg", "loop"), f"{tag}: {result.detail}")
        tbaa = ir.replace("ptr %a\n", "ptr %a, !tbaa !0\n")
        tbaa += '\n!0 = !{!1, !1, i64 0}\n!1 = !{!"char", !2, i64 0}\n!2 = !{!"root"}'
        for name in ("char", "omnipotent char", "int", "float"):
            tagged = tbaa.replace('!"char"', f'!"{name}"')
            expected = "VERIFIED_RING" if name in ("char", "omnipotent char") else "UNSUPPORTED_IR"
            self.assertEqual(verify_sdot_llvm_ir(tagged, "dot", 1).status, expected)
        mixed = tbaa.replace("  %x =", "  %unused = load i8, ptr %a, !tbaa !3\n  %x =")
        mixed += '\n!3 = !{!4, !4, i64 0}\n!4 = !{!"int", !2, i64 0}'
        self.assertEqual(verify_sdot_llvm_ir(mixed, "dot", 1).status, "UNSUPPORTED_IR")
        for bad in (ir.replace("%x", "%1bad"), ir.replace("{", "{\nentry:").replace("%x", "%entry"),
                    ir.replace("{", "{\na:"), ir.replace("%x", "%0"),
                    ir.replace("%a", "%0").replace("%b", "%1").replace("%x", "%2")):
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot", 1).status, "UNSUPPORTED_IR")
        debug = ir.replace("ret i32", "call void @llvm.dbg.label(metadata !0)\n  ret i32")
        debug += "\ndeclare void @llvm.dbg.label(metadata)\n!0 = !{}"
        self.assertTrue(verify_sdot_llvm_ir(debug, "dot", 1).verified)
        with patch("pulse_opt.dot_verify._llvm_as", return_value="llvm-as"), \
                patch("pulse_opt.dot_verify.subprocess.run", return_value=subprocess.CompletedProcess([], 1, stderr=b"invalid")):
            self.assertIn("llvm_as_rejected", verify_sdot_llvm_ir(ir, "dot", 1).detail)
        with patch("pulse_opt.dot_verify._llvm_as", return_value=None):
            missing = verify_sdot_llvm_ir(ir, "dot", 1)
            self.assertEqual(missing.status, "UNSUPPORTED_IR")
            self.assertIn("llvm_as_unavailable", missing.detail)
            for malformed in (debug.replace("metadata !0", "i32 %missing"),
                              debug.replace("metadata !0", "metadata i32 %missing"),
                              ir.replace("ptr %a,", "ptr captures(bogus) %a,"),
                              ir.replace("ptr %a\n", "ptr %a, !tbaa !0\n") + "\n!0 = !{}"):
                self.assertEqual(verify_sdot_llvm_ir(malformed, "dot", 1).status, "UNSUPPORTED_IR")
        square = ir.replace("mul nsw i16 %u, %v", "mul nsw i16 %u, %u")
        self.assertEqual(verify_sdot_llvm_ir(square, "dot", 1).status, "UNSUPPORTED_IR")
        # r*(r+1) is even for every input, despite its nonzero formal coefficients.
        null_term = ir.replace("ret i32 %r", """%next = add i32 %r, 1
  %pair = mul i32 %r, %next
  %zero = mul i32 %pair, -2147483648
  %sum = add i32 %r, %zero
  ret i32 %sum""")
        result = verify_sdot_llvm_ir(null_term, "dot", 1)
        self.assertEqual(result.status, "UNSUPPORTED_IR")
        self.assertIn("Non-multilinear", result.detail)
        self.assertEqual(verify_sdot_llvm_ir(ir, "dot", 65537).status, "UNSUPPORTED_IR")
        spaced = ir.replace("@dot(", "@dot (")
        self.assertTrue(verify_sdot_llvm_ir(spaced, "dot", 1).verified)
        self.assertEqual(verify_sdot_llvm_ir(spaced, "dot ", 1).status, "UNSUPPORTED_IR")
        wide = ir.replace("ret i32 %r", "%z = add <1025 x i32> zeroinitializer, zeroinitializer\n  ret i32 %r")
        self.assertEqual(verify_sdot_llvm_ir(wide, "dot", 1).status, "UNSUPPORTED_IR")
        full = Poly32({(str(i),): 1 for i in range(65536)})
        self.assertIsNotNone(full.diff_witness(Poly32.const(1)))
        x = Poly32.var("x")
        with self.assertRaises(ValueError):
            for _ in range(4):
                x = x * x
        for name in ("value", "declare", "addr", "assign", "label", "unknown", "value.extra"):
            debug = ir.replace("  ret", f"  call void @llvm.dbg.{name}()\n  ret")
            self.assertEqual(verify_sdot_llvm_ir(debug, "dot", 1).status, "UNSUPPORTED_IR")
        bad = ir[:ir.index("  %u =")] + "  %r = mul i32 %x, %y\n  ret i32 %r\n}"
        self.assertEqual(verify_sdot_llvm_ir(bad, "dot", 1).status, "UNSUPPORTED_IR")
        unknown = ir.replace("ret i32 %r", "ret i32 %missing")
        self.assertEqual(verify_sdot_llvm_ir(unknown, "dot", 1).status, "UNSUPPORTED_IR")
        for attr in ("dereferenceable", "dereferenceable_or_null"):
            for size in (0, 1, 2):
                annotated = ir.replace("ptr %a,", f"ptr noundef {attr}({size}) %a,", 1)
                self.assertEqual(verify_sdot_llvm_ir(annotated, "dot", 1).status,
                                 "VERIFIED_RING" if size == 1 else "UNSUPPORTED_IR")
        self.assertEqual(verify_sdot_llvm_ir(ir, "dot", 1).status, "VERIFIED_RING")
        for op in ("start", "end"):
            bad = ir.replace("%x =", f"call void @llvm.lifetime.{op}.p0(ptr %a)\n  %x =")
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot", 1).status, "UNSUPPORTED_IR")
        for bad in ('source_filename = "\n' + ir + '\n"', ir + '\n"open'):
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot", 1).status, "UNSUPPORTED_IR")
        for spec, expected in (("p:64:64:64:8", False), ("p:64:64:64:31", False), ("p0:64:64:64:32", True)):
            module = f'target datalayout = "e-{spec}"\n' + ir
            self.assertEqual(verify_sdot_llvm_ir(module, "dot", 1).verified, expected)
        layout = 'target datalayout = "e-i8:32:32"\n'
        self.assertEqual(verify_sdot_llvm_ir(layout + ir, "dot", 1).status, "UNSUPPORTED_IR")
        for spec in ("32:32", "24:24", "8:16", "8", "8:8"):
            aligned = ir.replace("ptr %", "ptr align 4 %", 2)
            result = verify_sdot_llvm_ir(layout.replace("32:32", spec) + aligned, "dot", 1, caller_align=4)
            self.assertEqual(result.status, "VERIFIED_RING" if spec in ("8", "8:8") else "UNSUPPORTED_IR")
        for attr in ("readnone", "writeonly", "dead_on_unwind", "inaccessiblememonly"):
            self.assertEqual(verify_sdot_llvm_ir(ir.replace("ptr %a", f"ptr {attr} %a", 1), "dot", 1).status, "UNSUPPORTED_IR")
        round_trip = ir.replace("  %x = load i8, ptr %a", """  %out = getelementptr inbounds i8, ptr %a, i64 2
  %back = getelementptr inbounds i8, ptr %out, i64 -2
  %x = load i8, ptr %back""")
        narrow = 'target datalayout = "e-p:64:64:64:32"\n'
        large = round_trip.replace("inbounds ", "").replace("i64 2", "i64 2147483648").replace("-2", "-2147483648")
        assert verify_sdot_llvm_ir(large, "dot", 1).verified
        self.assertEqual(verify_sdot_llvm_ir(narrow + large, "dot", 1).status, "UNSUPPORTED_IR")
        for case, bad in {
            "comment": ir.replace("@dot", "@other(ptr %a, ptr %b) { ; @dot"),
            "quoted": ir.replace("%b", "%0").replace("ptr %0)", 'ptr %")", ptr %0)'),
            "range": ir.replace("define", "define range(i32 0, 1)"),
            "noreturn": ir.replace(") {", ") noreturn {"),
            "group": ir.replace(") {", ") #0 {") + "\nattributes #0 = { noreturn }",
            "intermediate": round_trip,
        }.items():
            with self.subTest(case=case):
                self.assertEqual(verify_sdot_llvm_ir(bad, "dot", 1).status, "UNSUPPORTED_IR")
        self.assertTrue(verify_sdot_llvm_ir(round_trip.replace("i64 2", "i64 1").replace("-2", "-1"), "dot", 1).verified)
        alias = ir.replace("  %x =", "  %a. = getelementptr i8, ptr %b, i64 0\n  %x =").replace("ptr %a\n", "ptr %a.\n")
        self.assertEqual(verify_sdot_llvm_ir(alias, "dot", 1).status, "UNSUPPORTED_IR")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "alias.ll"
            path.write_text(alias)
            self.assertEqual(cli_main(["verify-dot-sdot", "--ir", str(path), "--fn", "dot", "--elems", "1"]), 4)
        for op in ("mul nuw i16", "mul nuw nsw i16"):
            self.assertEqual(verify_sdot_llvm_ir(ir.replace("mul nsw i16", op), "dot", 1).status, "UNSUPPORTED_IR")
        for flag in ("nsw", "nuw"):
            for expr in (f"add {flag} i32 %r, 2147483647", f"mul {flag} i32 %r, 2147483647"):
                bad = ir.replace("ret i32", f"%q = {expr}\n  ret i32")
                self.assertEqual(verify_sdot_llvm_ir(bad, "dot", 1).status, "UNSUPPORTED_IR")
        invalid = ir.replace("mul nsw i16", "mul i32")
        self.assertEqual(verify_sdot_llvm_ir(invalid, "dot", 1).status, "UNSUPPORTED_IR")
        # 257 * 4278255361 == 1 modulo 2^32, but the intermediate wraps in i16.
        wrapped = ir.replace("  %r =", "  %q = mul i16 %p, 257\n  %r =").replace(
            "sext i16 %p", "sext i16 %q"
        ).replace("ret i32 %r", "%s = mul i32 %r, 4278255361\n  ret i32 %s")
        self.assertEqual(verify_sdot_llvm_ir(wrapped, "dot", 1).status, "UNSUPPORTED_IR")
        for expr in ("mul i16 %p, 257", "mul i16 %u, 257", "mul i16 %p, %v"):
            bad = ir.replace("  %r =", f"  %q = {expr}\n  %r =").replace("sext i16 %p", "sext i16 %q")
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot", 1).status, "UNSUPPORTED_IR")

    def test_widening_lemma_exhaustive(self) -> None:
        self.assertTrue(verify_i8_mul_widening_lemma(signed=True))
        self.assertTrue(verify_i8_mul_widening_lemma(signed=False))

    def test_q8_0_sdot_4way_proved_and_tail(self) -> None:
        res_1k = verify_q8_0_sdot_equivalence(1024, ways=4)
        self.assertTrue(res_1k.verified)
        self.assertEqual(res_1k.status, "VERIFIED_RING")
        self.assertEqual(res_1k.input_bits_proved, 16384)
        self.assertEqual(res_1k.monomials_checked, 1024)
        self.assertTrue(res_1k.widening_lemma_proved)

        # Non-multiple of 64/16/4 exercises 64B loop + 16B tail + scalar tail
        res_tail = verify_q8_0_sdot_equivalence(83, ways=4)
        self.assertTrue(res_tail.verified)
        self.assertEqual(res_tail.status, "VERIFIED_RING")
        self.assertEqual(res_tail.monomials_checked, 83)

    def test_q8_0_sdot_bug_refuted(self) -> None:
        res_bug = verify_q8_0_sdot_equivalence(64, ways=4, inject_bug=True)
        self.assertFalse(res_bug.verified)
        self.assertEqual(res_bug.status, "REFUTED_RING")
        self.assertIn("monomial", res_bug.detail)

    def test_verify_sdot_llvm_ir_synthetic_and_fail_closed(self) -> None:
        ir_good = """
define i32 @dot16(ptr noundef readonly captures(none) %0, ptr noundef readonly captures(none) %1) {
  %3 = load <16 x i8>, ptr %0, align 1
  %4 = load <16 x i8>, ptr %1, align 1
  %5 = tail call <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32> zeroinitializer, <16 x i8> %3, <16 x i8> %4)
  %6 = tail call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %5)
  ret i32 %6
}
"""
        decl = "declare i32 @llvm.vector.reduce.add.v4i32(<4 x i32>)"
        sdot = "declare <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32>, <16 x i8>, <16 x i8>)"
        for suffix in ("", sdot, decl, decl + "\n" + decl + "\n" + sdot,
                       decl.replace("<4 x i32>", "i32") + "\n" + sdot):
            self.assertFalse(verify_sdot_llvm_ir(ir_good + suffix, "dot16", 16).verified)
        ir_good += sdot + "\n"
        for extra in ('target datalayout = "e-p:16:16"', decl.replace("i32 @", "noundef i32 @"),
                      decl.replace(">)", "> noundef)"), decl + " #2\nattributes #2 = { unknown }"):
            module = ir_good + (decl + "\n" if extra.startswith("target") else "") + extra
            self.assertEqual(verify_sdot_llvm_ir(module, "dot16", 16).status, "UNSUPPORTED_IR")
        ir_good += decl + "\n"
        for bad in (ir_good.replace("<4 x i32> %5", "<8 x i32> %5"),
                    ir_good.replace("v4i32(<4 x i32> %5", "v8i32(<8 x i32> %5")):
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot16", 16).status, "UNSUPPORTED_IR")
        res = verify_sdot_llvm_ir(ir_good, "dot16", 16)
        self.assertTrue(res.verified)
        self.assertEqual(res.status, "VERIFIED_RING")
        self.assertTrue(res.ir_verified)

        call = ir_good.replace("%5)\n", "%5) #1\n")
        for bad in ("/*" + ir_good + "*/", ir_good + "/*", call, call + "attributes #1 = { noreturn }"):
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot16", 16).status, "UNSUPPORTED_IR")
        self.assertTrue(verify_sdot_llvm_ir(call + "attributes #1 = { nounwind }", "dot16", 16).verified)
        for sep in "\u2028\u2029\v\f\x1c\x1d\x1e\x85":
            hidden = ";X" + ir_good.replace("\n", sep)
            self.assertEqual(verify_sdot_llvm_ir(hidden, "dot16", 16).status, "UNSUPPORTED_IR")
        for duplicate in (ir_good, ir_good.replace("@dot16", '@"dot16"')):
            self.assertEqual(verify_sdot_llvm_ir(ir_good + duplicate, "dot16", 16).status, "UNSUPPORTED_IR")
        for sep in ("\r", "\r\n"):
            self.assertTrue(verify_sdot_llvm_ir(ir_good.replace("\n", sep), "dot16", 16).verified)

        neon = ir_good.replace("vector.reduce.add.v4i32", "aarch64.neon.saddv.i32.v4i32")
        self.assertTrue(verify_sdot_llvm_ir(neon, "dot16", 16).verified)
        for name in ("addv.i32.v4i32", "saddv.i32.v8i32", "saddv.i64.v4i32"):
            bad = neon.replace("saddv.i32.v4i32", name)
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot16", 16).status, "UNSUPPORTED_IR")
        for strong in (ir_good.replace("ptr noundef", "ptr align 16 noundef"),
                       ir_good.replace("align 1", "align 16")):
            self.assertEqual(verify_sdot_llvm_ir(strong, "dot16", 16).status, "UNSUPPORTED_IR")
            self.assertTrue(verify_sdot_llvm_ir(strong, "dot16", 16, caller_align=16).verified)

        for base in (1, 16, 32):
            aligned = ir_good.replace("ptr noundef", f"ptr align {base} noundef", 1)
            for offset in (0, 16):
                for required in (1, 16, 32, 3, None):
                    suffix = "" if required is None else f", align {required}"
                    extra = (f"  %p = getelementptr i8, ptr %0, i64 {offset}\n"
                             f"  %v = load <16 x i8>, ptr %p{suffix}\n")
                    ir = aligned.replace("  %3 =", extra + "  %3 =")
                    result = verify_sdot_llvm_ir(ir, "dot16", 32, caller_align=base)
                    k = required
                    # N=32に対して先頭16要素しか集計しないため、整列を満たす場合は反例になる。
                    expected = "REFUTED_RING" if k and base % k == offset % k == 0 else "UNSUPPORTED_IR"
                    self.assertEqual(result.status, expected, (base, offset, required, result.detail))
        for suffix, expected in (("", True), (", align 1", True), (", align 2", False), (", align 0", False)):
            ir = ir_good.replace("  %3 =", f"  %s = load i8, ptr %0{suffix}\n  %3 =")
            self.assertEqual(verify_sdot_llvm_ir(ir, "dot16", 16).verified, expected)
        implicit = ir_good.replace(", align 1", "")
        self.assertFalse(verify_sdot_llvm_ir(implicit, "dot16", 16).verified)
        aligned = implicit.replace("ptr noundef", "ptr align 16 noundef")
        for layout in ("", 'target datalayout = "e-v128:256:256"\n'):
            self.assertEqual(verify_sdot_llvm_ir(layout + aligned, "dot16", 16).status, "UNSUPPORTED_IR")
            self.assertTrue(verify_sdot_llvm_ir(layout + ir_good, "dot16", 16).verified)

        named = ir_good.replace("%0", "%b").replace("%1", "%c")
        for case, ir in {
            "inline return": ir_good.replace("{", "{ ret i32 0"),
            "inline label": ir_good.replace("{", "{\n  ret i32 0 dead:"),
            "index width": ir_good.replace("  %3 =", "  %out = getelementptr i8, ptr %0, i32 4294967295\n  %back = getelementptr i8, ptr %out, i64 -4294967295\n  %3 =").replace("ptr %0, align", "ptr %back, align"),
            "load suffix": ir_good.replace("align 1", "align 1 ret i32 0", 1),
            "call suffix": ir_good.replace("%5)", "%5) ret i32 0"),
            "dead block": ir_good.replace("{", "{\n  ret i32 0\ndead:"),
            "second label": ir_good.replace("{", "{\nentry:\ndead:"),
            "after return": ir_good.replace("}", "  ret i32 0\n}"),
            "unnamed": named.replace("ptr noundef readonly captures(none) %b", "ptr, ptr %b"),
            "wrong type": named.replace("ptr noundef readonly captures(none) %b", "i64 %b"),
            "range": ir_good.replace("align 1", "align 1, !range !0", 1),
            "mixed metadata": ir_good.replace("align 1", "align 1, !nonnull !0, !dbg !1", 1),
        }.items():
            with self.subTest(case=case):
                self.assertEqual(verify_sdot_llvm_ir(ir, "dot16", 16).status, "UNSUPPORTED_IR")
        inline = (
            ir_good.replace("{\n", "!dbg !2 { ", 1).replace("align 1", "align 1, !dbg !1")
            + '\n!llvm.dbg.cu = !{!3}'
            + '\n!llvm.module.flags = !{!5}'
            + '\n!5 = !{i32 2, !"Debug Info Version", i32 3}'
            + '\n!1 = !DILocation(line: 1, scope: !2)'
            + '\n!2 = distinct !DISubprogram(name: "dot16", type: !6, unit: !3)'
            + '\n!6 = !DISubroutineType(types: !{})'
            + '\n!3 = distinct !DICompileUnit(language: DW_LANG_C11, file: !4)'
            + '\n!4 = !DIFile(filename: "dot16.c", directory: ".")'
        )
        res_inline = verify_sdot_llvm_ir(inline, "dot16", 16)
        self.assertTrue(res_inline.verified, res_inline.detail)

        alias = ir_good.replace("  %3 =", "  %a = getelementptr i8, ptr %0, i64 0\n  %a. = getelementptr i8, ptr %1, i64 0\n  %3 =").replace("ptr %0, align", "ptr %a., align")
        self.assertEqual(verify_sdot_llvm_ir(alias, "dot16", 16).status, "UNSUPPORTED_IR")
        for flag in ("nsw", "nuw"):
            bad = ir_good.replace("  %6 =", f"  %q = add {flag} <4 x i32> %5, %5\n  %6 =")
            self.assertEqual(verify_sdot_llvm_ir(bad, "dot16", 16).status, "UNSUPPORTED_IR")

        ir_unsupported = """
define i32 @dot_bad_op(ptr %0, ptr %1) {
  %3 = load i8, ptr %0, align 1
  %4 = sdiv i8 %3, 3
  %5 = sext i8 %4 to i32
  ret i32 %5
}
"""
        res_unsup = verify_sdot_llvm_ir(ir_unsupported, "dot_bad_op", 1)
        self.assertFalse(res_unsup.verified)
        self.assertEqual(res_unsup.status, "UNSUPPORTED_IR")

    @unittest.skipUnless(platform.machine() in ("arm64", "aarch64"), "ARM64 clang SDOT IR test")
    def test_verify_sdot_llvm_ir_real_clang_arm64(self) -> None:
        tc = load_toolchain()
        src = """
#include <arm_neon.h>
#include <stdint.h>
int32_t dot64_sdot4(const int8_t *a, const int8_t *b) {
    int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 0),  vld1q_s8(b + 0));
    int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 16), vld1q_s8(b + 16));
    int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 32), vld1q_s8(b + 32));
    int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 48), vld1q_s8(b + 48));
    return vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
}
int32_t dot64_sdot4_bug(const int8_t *a, const int8_t *b) {
    int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 0),  vld1q_s8(b + 0));
    int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 16), vld1q_s8(b + 16));
    int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 32), vld1q_s8(b + 32));
    int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 48), vld1q_s8(b + 32));
    return vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
}
"""
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "dot64.c"
            ll_path = Path(td) / "dot64.ll"
            c_path.write_text(src, encoding="utf-8")
            subprocess.run(
                [str(tc.clang), "-O3", "-march=armv8.2-a+dotprod", "-S", "-emit-llvm", str(c_path), "-o", str(ll_path)],
                check=True,
            )
            ir = ll_path.read_text(encoding="utf-8")
            good = verify_sdot_llvm_ir(ir, "dot64_sdot4", 64)
            self.assertTrue(good.verified, f"{good.status}: {good.detail}")
            self.assertEqual(good.status, "VERIFIED_RING")
            self.assertEqual(good.ways, 4)

            bug = verify_sdot_llvm_ir(ir, "dot64_sdot4_bug", 64)
            self.assertFalse(bug.verified)
            self.assertEqual(bug.status, "REFUTED_RING")
            self.assertIn("a48", bug.detail)

    def test_cli_verify_dot_sdot_and_emit_c(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_c = Path(td) / "q8_0_sdot4.c"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["verify-dot-sdot", "--elems", "128", "--ways", "4", "--emit-c", str(out_c), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["verified"])
            self.assertEqual(payload["status"], "VERIFIED_RING")
            self.assertEqual(payload["input_bits_proved"], 2048)
            self.assertTrue(out_c.exists())
            self.assertIn("vdotq_s32", out_c.read_text(encoding="utf-8"))
            self.assertIn("vdotq_s32", emit_q8_0_sdot_4way_c())


if __name__ == "__main__":
    unittest.main()
