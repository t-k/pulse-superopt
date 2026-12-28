#!/usr/bin/env python3
"""Tests for Extension 2 (drop-in `pulse-opt build` + ProofCache) and Extension 3 (Zen 5 AVX-512 + perf_linux.h).

Executes all rows of build/pict/build_avx512.tsv and additionally verifies:
- cryptographic cache binding: tampering `index.json` `c_code` (with valid bundle) is rejected
- `-D` macro / header change invalidates stale cache and proves the active branch
- comment/string `{` `}` inside C function bodies & local `#include "local_helper.h"`
- `--objective pareto` selection and `-E` preprocessor passthrough
- Zen 5 AVX-512 (`avx512_insns > 0`, EVEX) vs AVX2 (`x86-64-v3`, `avx512_insns == 0`)
- `benchmarks/perf_linux.h` compile/run + Linux `perf_event_open` `#HW` TSV parser
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
PICT_TSV = REPO / "build" / "pict" / "build_avx512.tsv"

sys.path.insert(0, str(REPO))
from pulse_opt.bench import _analyze_tsv  # noqa: E402
from pulse_opt.build_driver import parse_duration, parse_profile  # noqa: E402
from pulse_opt.toolchain import load_toolchain  # noqa: E402

LOCAL_HELPER_H = """\
#ifndef LOCAL_HELPER_H
#define LOCAL_HELPER_H
#ifndef ASCII_THRESH
#define ASCII_THRESH 0x80U
#endif
#endif
"""

SAMPLE_APP_C = """\
#include <stdint.h>
#include <stdio.h>
#include "local_helper.h"

/* comment with fake function: static uint32_t fake_fn(const uint8_t *p) { return 0; } */
static uint32_t app_scan_ascii16(const uint8_t *buf) {
  /* comment containing brace } and string "}" */
  const char *marker = "brace } inside string";
  (void)marker;
  for (int i = 0; i < 16; i++) {
    if (buf[i] >= ASCII_THRESH) return 1U;
  }
  return 0U;
}

static inline __attribute__((always_inline)) uint32_t app_scan_json16(const uint8_t *buf) {
  for (int i = 0; i < 16; i++) {
    uint8_t c = buf[i];
    if (c == 0x22U || c == 0x5CU || c < 0x20U) return 1U;
  }
  return 0U;
}

/* Keep the caller location stable across both generated intrinsic headers. */
#line 100
int main(void) {
  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};
  uint8_t non_ascii[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};
  uint8_t quote[16] = {'a','b','c','d','"','f','g','h','i','j','k','l','m','n','o','p'};
  if (app_scan_ascii16(clean) != 0U) return 1;
  if (app_scan_ascii16(non_ascii) != 1U) return 2;
  if (app_scan_json16(clean) != 0U) return 3;
  if (app_scan_json16(quote) != 1U) return 4;
  printf("APP_OK %s\\n", __FILE__);
  return 0;
}
"""


def _ensure_pict_rows() -> list[dict[str, str]]:
    if not PICT_TSV.is_file():
        PICT_TSV.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [
                "pict",
                str(REPO / "verification" / "pict" / "build_avx512.pict"),
                f"/e:{REPO / 'verification' / 'pict' / 'build_avx512.seed.tsv'}",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        PICT_TSV.write_text(res.stdout, encoding="utf-8")
    with PICT_TSV.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_generation_binding() -> None:
    from pulse_opt.build_driver import ProofCache

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        stage = root / "stage"
        stage.mkdir()
        cache = ProofCache(Path(os.path.relpath(root / "cache")))
        key = "a" * 24
        old, new = [str(cache.store(key, {}, stage).relative_to(cache.root)) for _ in range(2)]
        from unittest.mock import patch
        from unittest import TestCase

        write = cache._write_index_unlocked

        def fail_after_replace(data):
            write(data)
            raise OSError("after replace")

        with patch.object(cache, "_write_index_unlocked", fail_after_replace), TestCase().assertRaises(OSError):
            cache.store("d" * 24, {}, stage)
        d_entry = cache.lookup("d" * 24)
        assert d_entry is not None and (cache.root / d_entry["bundle_dir"]).is_dir()
        for readable in (True, False):
            key_failed = ("e" if readable else "f") * 24
            read = cache._read_index_unlocked
            reads = [read(), read() if readable else OSError("unreadable index")]
            with patch.object(cache, "_read_index_unlocked", side_effect=reads), patch.object(
                cache, "_write_index_unlocked", side_effect=OSError("before replace")
            ), TestCase().assertRaisesRegex(OSError, "before replace"):
                cache.store(key_failed, {}, stage)
            assert bool(list(cache.bundles_dir.glob(f"{key_failed}.gen-*"))) == (not readable)
        missing, invalid = "b" * 24, "c" * 24
        index = json.loads(cache.index_path.read_text())
        index["entries"][invalid] = {"bundle_dir": ""}
        cache.index_path.write_text(json.dumps(index))
        for generation, expected in ((old, False), (new, True)):
            cache.record_tv_result(
                orig_tu_sha256="a", orig_pp_sha256="b", patched_tu_sha256="c", patched_pp_sha256="d",
                compiler_flags_hash="e", checker_digest="f", fp_mode="lhs-implied", evidence="lhs-implied",
                width_bytes=16, tv_targets=["f"], tv_verified=True, cache_keys={key: generation, missing: old, invalid: ""},
            )
            k_entry = cache.lookup(key)
            assert k_entry is not None and k_entry.get("tv_verified", False) is expected
            assert cache.lookup(invalid) == {"bundle_dir": ""}


        from typing import Any
        context: dict[str, Any] = dict(orig_tu_sha256="a", orig_pp_sha256="b", patched_tu_sha256="c", patched_pp_sha256="d",
                       compiler_flags_hash="e", checker_digest="f", fp_mode="lhs-implied", evidence="lhs-implied",
                       width_bytes=16, tv_targets=["f"])
        tv_key = next(iter(json.loads(cache.index_path.read_text())["tv_records"]))
        proof = f"tv_bundles/{tv_key}.gen-{'a' * 32}"
        (cache.root / proof).mkdir(parents=True)
        files = ("manifest.json", "a.ll", "b.ll", "proof.lrat")
        bundle = cache.root / proof / "tv_bundle_f"
        bundle.mkdir()
        for file in files:
            (bundle / file).write_text("{}")
        cache.record_tv_result(**context, tv_verified=True, cache_keys={key: new}, tv_bundle_dir=proof, tv_kinds={"f": "bundle"})
        for index, name in enumerate(files):
            bundle = cache.root / proof / "tv_bundle_f"
            fresh = proof[:-1] + str(index)
            shutil.copytree(cache.root / proof, cache.root / fresh)
            (bundle / name).unlink()
            cache.record_tv_result(**context, tv_verified=True, tv_bundle_dir=fresh, tv_kinds={"f": "bundle"})
            assert not (cache.root / proof).exists()
            proof = fresh
        redundant = proof[:-1] + "9"
        shutil.copytree(cache.root / proof, cache.root / redundant)
        (cache.root / proof / "tv_bundle_f/manifest.json").write_text("{")
        cache.record_tv_result(**context, tv_verified=True, tv_bundle_dir=redundant, tv_kinds={"f": "bundle"})
        assert not (cache.root / proof).exists()
        proof = redundant
        assert json.loads(cache.index_path.read_text())["tv_records"][tv_key]["tv_bundle_dir"] == proof
        from unittest import TestCase
        with TestCase().assertRaisesRegex(ValueError, "missing verified TV generation"):
            cache.record_tv_result(**context, tv_verified=True, tv_bundle_dir=proof[:-1] + "8", tv_kinds={"f": "bundle"})
        cache.record_tv_result(**context, tv_verified=False, cache_keys={key: old})
        assert (cache.root / proof).is_dir()
        assert json.loads(cache.index_path.read_text())["tv_records"][tv_key]["tv_verified"]


def test_side_output_collisions() -> None:
    from unittest import TestCase
    from pulse_opt.build_driver import _check_side_outputs, run_build_driver

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for suffix in ("a", "so", "dylib", "tbd"):
            library = root / f"libfoo.{suffix}"
            library.write_text("keep")
            for flags in ([f"-L{root}", "-lfoo"], ["-l", "foo", "-L", str(root)],
                          ["-L", str(root), f"-l:{library.name}"]):
                with TestCase().assertRaisesRegex(ValueError, "collision"):
                    _check_side_outputs(["clang", *flags], library, None, cache_root=root / "cache", auxiliary=())
        for flag in ("-Wl,-Map,file", "-Wl,-Map=file", "-Wl,-T,file", "-Wl,-Tfile",
                     "-Wl,-o,file", "-Wl,--version-script=file"):
            with TestCase().assertRaisesRegex(ValueError, "collision"):
                _check_side_outputs(["clang", flag], Path("file"), None, cache_root=root / "cache", auxiliary=())
        from unittest.mock import patch
        cfg = root / "build.cfg"
        cfg.touch()
        wrapper = root / "ccache"
        wrapper.touch(mode=0o755)
        for flags, protected in (([f"--config={cfg}"], cfg), (["--config", str(cfg)], cfg),
                                 (["-ivfsoverlay", str(cfg)], cfg),
                                 (["-Xclang", "-ivfsoverlay", "-Xclang", str(cfg)], cfg),
                                 ([], wrapper), ([], Path(sys.executable))):
            cmd = [str(wrapper), sys.executable, *flags, "-c", "test.c"]
            for report, cert, extra in ((protected, None, []), (None, protected, []),
                                        (None, None, ["-o", str(protected)])):
                with TestCase().assertRaisesRegex(ValueError, "^build output collision:"):
                    _check_side_outputs(cmd + extra, report, cert, cache_root=root / "cache", auxiliary=())
        with patch("subprocess.run") as run:
            _check_side_outputs(["clang", "test.c", "-x", "c", "-"], None, None,
                                cache_root=root / "cache", auxiliary=())
            header = root / "config.h"
            header.write_text("keep")
            for report, cert in ((header, None), (None, header), (root / "report", None)):
                with TestCase().assertRaisesRegex(ValueError, "cannot safely combine stdin"):
                    _check_side_outputs(["clang", "-x", "c", "-c", "-", "-o", "out.o"], report, cert,
                                        cache_root=root / "cache", auxiliary=())
            run.assert_not_called()
        from pulse_opt import build_driver as driver
        a, b = root / "a.ll", root / "b.ll"
        a.touch()
        b.touch()
        for key in ("out_param", "out_bytes", "out_init"):
            manifest = dict(schema="pequiv-bundle-v1", bytes=1, footprint="exact", fn_a="f", fn_b="g")
            manifest[key] = 0
            (root / "manifest.json").write_text(json.dumps(manifest))
            with patch.object(driver, "_run_bounded", side_effect=AssertionError("unexpected replay")):
                assert not driver._replay_bound_snapshot(root, a, b, "exact", load_toolchain(), 1, "f", "g", 15)
        for flag, name in [("-ftime-trace", "obj.json"), ("-ftime-trace=custom", "custom"),
                           ("-fstack-usage", "obj.su"), ("-save-temps=obj", "test.i")]:
            with TestCase().assertRaisesRegex(ValueError, "collision"):
                _check_side_outputs(["clang", "-c", "test.c", "-o", "obj.o", flag], Path(name), None,
                                    cache_root=root / "cache", auxiliary=())
        coverage_src = root / "coverage.c"
        coverage_src.touch()
        for flag in ("--coverage", "-ftest-coverage", "-fprofile-arcs"):
            with TestCase().assertRaisesRegex(ValueError, r"^build output collision: .*obj[.]gcno"):
                _check_side_outputs([str(load_toolchain().clang), "-c", str(coverage_src), "-o", str(root / "obj.o"), flag],
                                    None, root / "obj.gcno", cache_root=root / "cache", auxiliary=())
        header = root / "forced.h"
        header.write_text("keep")
        alias = root / "alias"
        os.link(header, alias)
        rsp = root / "args.rsp"
        rsp.write_text(f"-c a.c -o {root / 'out'}")
        clang = str(load_toolchain().clang)
        src = root / "test.c"
        src.write_text('#include "generated.h"\n')
        for mode in (["-E"], ["-fsyntax-only"], []):
            for flag in ("-MD", "-MMD"):
                for report, cert in ((Path("test.d"), None), (None, Path("test.d"))):
                    with TestCase().assertRaisesRegex(ValueError, "build output collision: test.d"):
                        _check_side_outputs([clang, *mode, flag, str(src)], report, cert,
                                            cache_root=root / "cache", auxiliary=())
        for output, depfile in (("named.i", "named.d"), ("-", "-.d")):
            with TestCase().assertRaisesRegex(ValueError, "build output collision: " + depfile):
                _check_side_outputs([clang, "-E", "-MD", "-o", output, str(src)], Path(depfile), None,
                                    cache_root=root / "cache", auxiliary=())
        _check_side_outputs([clang, "-MM", "-MG", str(src)], None, None,
                            cache_root=root / "cache", auxiliary=())
        quoted = root / "gen'1' config#$.h"
        quoted.touch()
        src.write_text(f'#include "{quoted.name}"\n')
        with TestCase().assertRaisesRegex(ValueError, "collision"):
            _check_side_outputs([clang, "-c", str(src)], quoted, None, cache_root=root / "cache", auxiliary=())
        overlay = root / "overlay.json"
        patched = root / "patched.c"
        patched.write_text('#include "forced.h"')
        overlay.write_text(json.dumps({"version": 0, "use-external-names": False, "roots": [
            {"type": "file", "name": str(src), "external-contents": str(patched)}]}))
        for report, cert in ((header, None), (None, header)):
            with TestCase().assertRaisesRegex(ValueError, r"^build output collision: .*forced[.]h"):
                _check_side_outputs([clang, "-ivfsoverlay", str(overlay), "-c", str(src)], report, cert,
                                    cache_root=root / "cache", auxiliary=())
        (root / "outer.h").write_text('#include "forced.h"\n')
        _check_side_outputs([clang, "-I", str(root), "-include", "outer.h", str(src)], root / "safe", None,
                            cache_root=root / "cache", auxiliary=())
        from typing import Any, cast
        no_tc = cast(Any, None)
        for mode in (["-c"], ["-S"], ["-S", "-emit-llvm"], ["-c", "-emit-llvm"]):
            with TestCase().assertRaisesRegex(ValueError, "collision"):
                run_build_driver(["clang", *mode, str(src)], no_tc, cache_dir=Path.cwd())
        for flag in ("-o", "-MF", "-MJ"):
            with TestCase().assertRaisesRegex(ValueError, "collision"):
                run_build_driver(["clang", "-c", str(src), flag, str(root / "index.json")], no_tc, cache_dir=root)
        for dst in (header, root / "cache/index.json", src):
            for flags in (["-o", str(dst)], ["-MF", str(dst)], ["-MJ", str(dst)],
                          [f"-Wl,-Map,{dst}"], [f"-Wl,-Map={dst}"], ["-Xlinker", "-Map", "-Xlinker", str(dst)]):
                with TestCase().assertRaisesRegex(ValueError, "collision"):
                    _check_side_outputs([clang, str(src), *flags], None, None, cache_root=root / "cache", auxiliary=(header,))
        with TestCase().assertRaisesRegex(ValueError, "collision"):
            _check_side_outputs([clang, "-c", str(src), "-ftime-trace", "-o", str(root / "a.o")],
                                None, None, cache_root=root / "cache", auxiliary=(root / "a.json",))
        link = root / "link.json"
        link.symlink_to(header)
        for args, path, options in [
            ([], Path(str(header) + ".sig"), {"pgs_cert": link}),
            *[(["-MMD", opt, str(header), "-c", str(src)], header, {}) for opt in ("-MJ", "--serialize-diagnostics")],
            (["-MJ", str(header), str(src)], header, {}),
            ([], Path(str(header) + ".sig"), {"pgs_cert": header}),
            *[(["-I", str(root), opt, "outer.h", str(src)], header, {}) for opt in ("-include", "-imacros")],
            (["-include", str(header)], alias, {}),
            (["-imacros", str(header)], header, {}),
            ([f"@{rsp}"], root / "out", {}),
            ([f"@{rsp}"], rsp, {}),
            (["-S", "src/a.c"], Path("a.s"), {}),
            (["-c", "src/a.c"], Path("a.o"), {}),
            (["-S", "-emit-llvm", "src/a.c"], Path("a.ll"), {}),
            (["-c", "-emit-llvm", "src/a.c"], Path("a.bc"), {}),
            (["-c", "a.c"], root / "cache/index.json", {"cache_dir": root / "cache"}),
            *[([], alias, {name: header}) for name in ("profile_path", "pgs_cert", "pgs_key_file")],
        ]:
            for side in ("report_path", "emit_pgs_derived_cert_path"):
                with TestCase().assertRaisesRegex(ValueError, "collision|response"):
                    run_build_driver([clang, *args], no_tc, **cast(Any, options), **cast(Any, {side: path}))
        assert header.read_text() == "keep"


def test_build_guards() -> None:
    from pulse_opt import build_driver as bd
    from unittest import TestCase
    from unittest.mock import patch

    tc = load_toolchain()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        cc = root / "i686-linux-gnu-clang"
        cc.symlink_to(tc.clang)
        src = root / "a.c"
        src.touch()
        obj = root / "foo.o"
        cmd = [str(cc), "-c", str(src), "-o", str(obj)]
        assert bd._parse_compiler_argv_ex(cmd).driver_path == cc
        overlay = root / "vfs.yaml"
        overlay.write_text('{"version":0,"roots":[]}')
        rc, report = bd.run_build_driver([*cmd, "-ivfsoverlay", str(overlay)], tc, cache_dir=root / "cache")
        assert rc == 0 and "ivfsoverlay" in report["decisions"][0]["reason"]
        alias = root / "Foo.o"
        insensitive = alias.exists()
        obj.unlink()
        if insensitive:
            with TestCase().assertRaisesRegex(ValueError, "collision"):
                bd._check_side_outputs(cmd, alias, None, cache_root=root / "cache", auxiliary=())
        with TestCase().assertRaisesRegex(ValueError, "evidence"):
            bd.run_build_driver(cmd, tc, evidence="lhs_implied")
        include = root / "user-headers"
        include.mkdir()
        (root / "choice.h").write_text("#error wrong header")
        (include / "choice.h").write_text("int selected;")
        probe = root / "probe_flags.c"
        probe.write_text("#include <choice.h>\n#ifndef __OPTIMIZE__\n#error missing optimization\n#endif")
        parsed = bd._parse_compiler_argv_ex(["clang", "-O0", "-O2", "-I", str(include), str(probe)])
        assert parsed.pp_flags == ["-O0", "-O2"]
        assert bd._preprocessed_source_hash(probe, parsed.include_dirs, parsed.pp_flags, tc)
        pp = ["-includeconfig.h", "-iquotealt", "-isysteminc", "-imacrosdefs.h", "-idirafterlast",
              "-iprefix", "p", "-iwithprefix", "d", "-iwithprefixbefore", "b"]
        assert bd._parse_compiler_argv_ex(["clang", *pp, str(probe)]).pp_flags == pp
        stale = root / "old.o"
        stale.write_text("stale")
        for flags in ([], ["-isysroot", "/other"], ["-isysroot/other"], ["--sysroot=/other"], ["--sysroot", "/other"]):
            with patch.object(bd, "_run_bounded") as run:
                bd._preprocessed_source_text(src, [], flags, tc)
                assert run.call_args.args[0] == [str(tc.clang), *flags, "-E", "-P", str(src)]
        for mode in ("-fsyntax-only", "-E", "-M", "-MM"):
            rc, report = bd.run_build_driver([str(tc.clang), mode, str(src), "-o", str(stale)],
                                             tc, cache_dir=root / "cache")
            assert rc == 0 and report["output_artifact"] is None and report["output_sha256"] is None
        rc, report = bd.run_build_driver([str(tc.clang), "-c", str(src), "-o", str(stale), f"-o{obj}"],
                                         tc, cache_dir=root / "cache")
        assert rc == 0 and report["output_artifact"] == str(obj) and report["output_sha256"]
        broken = bd.ProofCache(root / "broken-cache")
        broken._ensure_dirs()
        broken.index_path.write_text(json.dumps({"schema": bd.CACHE_SCHEMA, "entries": {"bad": 5}}))
        with TestCase().assertRaises(ValueError):
            broken.lookup("bad")
        linked = root / "alias.c"
        linked.symlink_to(src)
        src.write_text("int f(const unsigned char *p) { return p[0]; }\nint main(void) { return 0; }")
        proof_inputs = []

        def inspect_lhs(**kwargs):
            proof_inputs.append(kwargs["source_path"].read_text())
            raise ValueError("stop after LHS")

        cwd = Path.cwd()
        try:
            os.chdir(root)
            with patch.object(bd, "compile_kernel", inspect_lhs):
                rc, report = bd.run_build_driver([str(tc.clang), "-c", str(linked)], tc, target_specs=["f"],
                                                 validate_tu=False, cache_dir=root / "cache")
            assert rc == 0 and report["output_artifact"] == "alias.o" and report["output_sha256"], report
            assert proof_inputs and "#define main" not in proof_inputs[0]
        finally:
            os.chdir(cwd)
        pal_src = root / "pal.c"
        pal_src.write_text("int f(const unsigned char *p) { return p[SIZE-1]; }")
        cert = root / "pal.json"
        flags = ["-DSIZE=16"]
        entry = {"sha256": hashlib.sha256(pal_src.read_bytes()).hexdigest(), "abi_flags": flags,
                 "preprocessed_sha256": bd._preprocessed_source_hash(pal_src, [], flags, tc)}
        for actual, mismatch in ((["-DSIZE=8"], "abi_flags"), (flags, "preprocessed_sha256")):
            if actual == flags:
                del entry["preprocessed_sha256"]
            cert.write_text(json.dumps({"schema_version": 3, "files": {str(pal_src): entry}}))
            rc, report = bd.run_build_driver(
                [str(tc.clang), *actual, "-c", str(pal_src), "-o", str(root / "pal.o")], tc,
                evidence="pal-derived", pgs_cert=cert, target_specs=["f"], cache_dir=root / "cache")
            decision = report["decisions"][0]
            assert rc == 0 and decision["status"] == "pal_contract_rejected" and mismatch in decision["reason"], decision
        report_file = root / "report"
        run = subprocess.run

        def compile_and_link(argv, **kwargs):
            result = run(argv, **kwargs)
            if argv == cmd:
                os.link(obj, report_file)
            return result

        with patch("subprocess.run", side_effect=compile_and_link), TestCase().assertRaisesRegex(ValueError, "collision"):
            bd.run_build_driver(cmd, tc, report_path=report_file, cache_dir=root / "cache")


def main() -> int:
    test_build_guards()
    test_generation_binding()
    test_side_output_collisions()
    tc_m5 = load_toolchain(cpu_override="apple-m5")
    tc_z5 = load_toolchain(cpu_override="znver5")
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    assert parse_duration("500ms") == 0.5
    assert parse_duration("10s") == 10.0
    assert parse_duration("5m") == 300.0
    assert parse_duration("2h") == 7200.0

    with tempfile.TemporaryDirectory(prefix="popt-ext23-") as tmp_str:
        tmp = Path(tmp_str)
        (tmp / "local_helper.h").write_text(LOCAL_HELPER_H, encoding="utf-8")
        app_c = tmp / "app.c"
        app_c.write_text(SAMPLE_APP_C, encoding="utf-8")
        orig_bytes = app_c.read_bytes()

        prof_json = tmp / "prof.json"
        prof_json.write_text(json.dumps({"functions": {"app_scan_json16": 92.5, "app_scan_ascii16": 7.5}}), encoding="utf-8")
        prof_perf = tmp / "perf.txt"
        prof_perf.write_text(
            "# Overhead  Command  Shared Object  Symbol\n"
            "    64.20%  app      app            [.] app_scan_ascii16\n"
            "    35.80%  app      app            [.] app_scan_json16\n",
            encoding="utf-8",
        )
        assert parse_profile(prof_json)["app_scan_json16"] == 92.5
        assert parse_profile(prof_perf)["app_scan_ascii16"] == 64.2

        # 1. Execute EVERY row of build_avx512.pict!
        pict_rows = _ensure_pict_rows()
        assert len(pict_rows) >= 5
        checked_apply = False
        for idx, row in enumerate(pict_rows):
            mode = row["Mode"]
            cache_cond = row["CacheCond"]
            prof = row["Profile"]
            cpu = row["Cpu"]
            obj = row["Objective"]
            row_cache = tmp / f"pict_cache_{idx}"
            row_tc = tc_z5 if cpu == "znver5" else tc_m5
            out_obj = tmp / f"pict_out_{idx}.o"
            cc_row = row_tc.clang_base_flags() + ["-c", str(app_c), "-o", str(out_obj)]
            prof_args = []
            if prof == "json_weights":
                prof_args = ["--profile", str(prof_json)]
            elif prof == "perf_stdio":
                prof_args = ["--profile", str(prof_perf)]

            tgt_args = ["--target-fn", "app_scan_ascii16", "--target-fn", "app_scan_json16"]
            if mode == "cached_only":
                # Pre-populate cache first so valid/tampered conditions can be tested deterministically
                subprocess.run(
                    [
                        sys.executable, str(BIN), "build",
                        "--budget", "25s", "--evidence", "user-asserted",
                        *tgt_args,
                        "--cpu", cpu, "--objective", obj,
                        "--cache-dir", str(row_cache), "--json",
                        "--", *cc_row,
                    ],
                    capture_output=True, text=True, check=True,
                )
                if cache_cond == "tampered_bundle":
                    # Tamper index.json c_code (leaving proof bundle intact!) to test cryptographic IR binding
                    idx_p = row_cache / "index.json"
                    idx_d = json.loads(idx_p.read_text(encoding="utf-8"))
                    first_k = next(iter(idx_d["entries"]))
                    idx_d["entries"][first_k]["c_code"] = (
                        "#include <stdint.h>\nstatic inline uint32_t pulse_opt_cand(const uint8_t *p) { (void)p; return 0U; }\n"
                    )
                    idx_p.write_text(json.dumps(idx_d), encoding="utf-8")

                r = subprocess.run(
                    [
                        sys.executable, str(BIN), "build",
                        "--cached-only", "--evidence", "user-asserted",
                        *tgt_args,
                        "--cpu", cpu, "--objective", obj,
                        "--cache-dir", str(row_cache), *prof_args, "--json",
                        "--", *cc_row,
                    ],
                    capture_output=True, text=True, env=env_nosolver, check=True,
                )
                d = json.loads(r.stdout)
                assert d["compiler_rc"] == 0 and out_obj.is_file()
                assert d["evidence"] == "user-asserted" and d["assumption_notice"]
                if cache_cond == "valid_bundle":
                    assert all(x["status"] == "cache_hit_applied" for x in d["decisions"]), f"row {idx}: {d['decisions']}"
                    if not checked_apply:
                        from unittest.mock import patch
                        from pulse_opt import build_driver

                        fp = build_driver._toolchain_fingerprint(row_tc)
                        run = subprocess.run
                        header = tmp / "local_helper.h"

                        def is_final_compile(cmd):
                            return ("-ivfsoverlay" in cmd and "-c" in cmd and "-o" in cmd
                                    and Path(cmd[cmd.index("-o") + 1]).name == out_obj.name)

                        def race(cmd, **kwargs):
                            if is_final_compile(cmd):
                                assert Path(cmd[cmd.index("-o") + 1]) != out_obj
                                header.write_text(late_change)
                            return run(cmd, **kwargs)

                        from unittest import TestCase
                        late_change = "#error late change"
                        with patch("subprocess.run", side_effect=race) as calls, TestCase().assertRaisesRegex(
                                ValueError, "cannot exclude build output collision"):
                            build_driver.run_build_driver(
                                cc_row, row_tc, cached_only=True, evidence="assume-window",
                                target_specs=tgt_args[1::2], objective=obj, cache_dir=row_cache, passthrough_io=False,
                            )
                        assert header.read_text() == late_change
                        assert all(call.args[0] != cc_row for call in calls.call_args_list)
                        header.write_text(LOCAL_HELPER_H)

                        # A syntax error still allows a safe dependency scan before fallback.
                        late_change = "int invalid = ;"
                        for final_fp in (fp, "changed"):
                            with patch.object(build_driver, "_toolchain_fingerprint", side_effect=[fp, final_fp]), patch(
                                "subprocess.run", side_effect=race
                            ) as calls:
                                rc, report = build_driver.run_build_driver(
                                    cc_row, row_tc, cached_only=True, evidence="assume-window",
                                    target_specs=tgt_args[1::2], objective=obj, cache_dir=row_cache, passthrough_io=False,
                                )
                            if fp == final_fp:
                                assert header.read_text() == late_change
                                header.write_text(LOCAL_HELPER_H)
                            assert calls.call_args.args[0] == cc_row
                            decision = report["decisions"][0]
                            if fp == final_fp:
                                assert rc != 0 and decision["status"] == "optimization_skipped"
                                assert "input changed" in decision["reason"]
                                assert "-M" in calls.call_args_list[-2].args[0]
                                applied, = [call.args[0] for call in calls.call_args_list
                                            if is_final_compile(call.args[0])]
                                assert "-ivfsoverlay" in applied and not any(t.startswith("-iquote") for t in applied)
                            else:
                                assert rc == 0 and "fingerprint" in decision["reason"]
                        for fresh in (True, False):
                            dest = tmp / "changed" if fresh else row_cache
                            with patch.object(build_driver, "_toolchain_fingerprint", side_effect=[fp, "changed"]), patch.object(
                                build_driver.ProofCache, "store" if fresh else "record_tv_result"
                            ) as publication:
                                rc, report = build_driver.run_build_driver(
                                    cc_row, row_tc, evidence="assume-window", budget_sec=25,
                                    target_specs=tgt_args[1::2], objective=obj, cache_dir=dest, passthrough_io=False,
                                )
                                publication.assert_not_called()
                                assert rc == 0 and "fingerprint" in report["decisions"][0]["reason"]
                        checked_apply = True
                else:
                    assert any(x["status"] == "cache_miss_skipped" for x in d["decisions"]), f"row {idx} tamper not caught: {d['decisions']}"
            elif mode == "zero_budget":
                r = subprocess.run(
                    [
                        sys.executable, str(BIN), "build",
                        "--budget", "0s", "--evidence", "user-asserted",
                        *tgt_args,
                        "--cpu", cpu, "--objective", obj,
                        "--cache-dir", str(row_cache), *prof_args, "--json",
                        "--", *cc_row,
                    ],
                    capture_output=True, text=True, check=True,
                )
                d = json.loads(r.stdout)
                assert d["compiler_rc"] == 0 and all(x["status"] == "budget_exhausted" for x in d["decisions"])
            else:
                r = subprocess.run(
                    [
                        sys.executable, str(BIN), "build",
                        "--budget", "25s", "--evidence", "user-asserted",
                        *tgt_args,
                        "--cpu", cpu, "--objective", obj,
                        "--cache-dir", str(row_cache), *prof_args, "--json",
                        "--", *cc_row,
                    ],
                    capture_output=True, text=True, check=True,
                )
                d = json.loads(r.stdout)
                assert d["compiler_rc"] == 0 and out_obj.is_file()
                assert all(x["status"] == "synthesized_applied" and x["insn_delta"] < 0 for x in d["decisions"]), (
                    f"row {idx} ({row}): {d['decisions']}"
                )
                if prof == "json_weights":
                    assert [x["fn_name"] for x in d["decisions"]] == ["app_scan_json16", "app_scan_ascii16"]
                elif prof == "perf_stdio":
                    assert [x["fn_name"] for x in d["decisions"]] == ["app_scan_ascii16", "app_scan_json16"]
        print(f"OK   pict/build_avx512 : all {len(pict_rows)} PICT rows executed & verified (incl. c_code tamper & znver5)")

        # 2. Full executable build on host (verifies local_helper.h, __FILE__, comments/strings with braces, --objective pareto)
        host_cache = tmp / "host_cache"
        app_exe = tmp / "app_opt"
        cc_host = tc_m5.clang_host_flags() + [str(app_c), "-o", str(app_exe)]
        r_pareto = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--budget", "25s", "--evidence", "user-asserted",
                "--target-fn", "app_scan_ascii16", "--target-fn", "app_scan_json16",
                "--objective", "pareto", "--cache-dir", str(host_cache), "--json",
                "--", *cc_host,
            ],
            capture_output=True, text=True, check=True,
        )
        p_data = json.loads(r_pareto.stdout)
        assert p_data["compiler_rc"] == 0 and app_c.read_bytes() == orig_bytes
        run_out = subprocess.check_output([str(app_exe)], text=True)
        assert "APP_OK" in run_out and str(app_c) in run_out, f"unexpected runtime output: {run_out}"
        print("OK   build/host_pareto : pareto objective, local_helper.h, __FILE__, brace-in-comment/string, binary APP_OK")

        # 3. `-DASCII_THRESH=0x7FU` invalidates cached 0x80U proof!
        cc_macro = tc_m5.clang_host_flags() + ["-DASCII_THRESH=0x7FU", "-c", str(app_c), "-o", str(tmp / "app_7f.o")]
        r_mac = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--cached-only", "--evidence", "user-asserted",
                "--target-fn", "app_scan_ascii16", "--target-fn", "app_scan_json16",
                "--objective", "pareto", "--cache-dir", str(host_cache), "--json",
                "--", *cc_macro,
            ],
            capture_output=True, text=True, env=env_nosolver, check=True,
        )
        m_data = json.loads(r_mac.stdout)
        assert all(x["status"] == "cache_miss_skipped" for x in m_data["decisions"]), f"-D did not invalidate cache: {m_data['decisions']}"

        # 3b. MF-2 guard: `--evidence user-asserted` without `--target-fn` MUST be rejected (exit 4)
        r_no_tgt = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--budget", "5s", "--evidence", "user-asserted",
                "--cache-dir", str(host_cache), "--", *cc_host,
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_no_tgt.returncode == 4 and "--target-fn" in r_no_tgt.stderr, f"MF-2 guard failed: rc={r_no_tgt.returncode} {r_no_tgt.stderr}"

        # 4. `-E` passthrough preserves stdout, and symlink --cache-dir rejected
        r_pp = subprocess.run(
            [sys.executable, str(BIN), "build", "--cached-only", "--cache-dir", str(host_cache), "--", *tc_m5.clang_host_flags(), "-E", str(app_c)],
            capture_output=True, text=True, check=True,
        )
        assert "app_scan_ascii16" in r_pp.stdout

        sym_cache = tmp / "sym_cache"
        sym_cache.symlink_to(host_cache)
        r_sym = subprocess.run(
            [sys.executable, str(BIN), "build", "--cached-only", "--cache-dir", str(sym_cache), "--", *cc_host],
            capture_output=True, text=True, check=False,
        )
        assert r_sym.returncode == 4
        print("OK   build/guards      : -D cache invalidation, -E stdout passthrough, symlink --cache-dir reject")

        # 5. Extension 3: Zen 5 AVX-512 (`avx512_insns > 0`) vs x86-64-v3 (`avx512_insns == 0`)
        z5_out = tmp / "z5_avx512"
        r_z5 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest",
                str(REPO / "test" / "fixtures" / "portable_scalar16.h"),
                "--fn", "portable_any_json_special16",
                "--evidence", "user-asserted", "--cpu", "znver5",
                "--out", str(z5_out), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        z5_data = json.loads(r_z5.stdout)
        top = z5_data["verified_candidates"][0]
        assert "avx512" in top["name"] and top["features"]["avx512_insns"] > 0
        rep_z5 = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", top["bundle_dir"]],
            capture_output=True, text=True, env=env_nosolver, check=False,
        )
        assert rep_z5.returncode == 0 and "Equal (replayed)" in rep_z5.stdout

        r_v3 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest",
                str(REPO / "test" / "fixtures" / "portable_scalar16.h"),
                "--fn", "portable_any_json_special16",
                "--evidence", "user-asserted", "--cpu", "x86-64-v3", "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        v3_data = json.loads(r_v3.stdout)
        assert v3_data["verified_candidates"][0]["features"]["avx512_insns"] == 0
        print(
            f"OK   znver5/avx512     : {top['name']} insns={z5_data['lhs_features']['insn_count']}->{top['features']['insn_count']} "
            f"avx512_insns={top['features']['avx512_insns']} (vs x86-64-v3 avx512_insns=0) [Equal (replayed)]"
        )

        # 6. Extension 3: benchmarks/perf_linux.h compile & runtime test + Linux #HW TSV parser check
        perf_c = tmp / "test_perf.c"
        perf_exe = tmp / "test_perf"
        perf_c.write_text(
            '#include <stdio.h>\n'
            '#include "perf_linux.h"\n'
            'int main(void) {\n'
            '  uint64_t t0 = popt_now_ns();\n'
            '  popt_perf_ctx_t ctx;\n'
            '  popt_perf_init(&ctx);\n'
            '  popt_perf_start(&ctx);\n'
            '  volatile uint64_t s = 0;\n'
            '  for (uint32_t i = 0; i < 10000U; i++) s += i;\n'
            '  popt_hw_sample_t smp;\n'
            '  popt_perf_stop(&ctx, &smp);\n'
            '  popt_perf_close(&ctx);\n'
            '  uint64_t t1 = popt_now_ns();\n'
            '  if (t1 < t0) return 1;\n'
            '  printf("PERF_OK avail=%d dt=%llu\\n", smp.available, (unsigned long long)(t1 - t0));\n'
            '  return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run(
            tc_m5.clang_host_flags() + [f"-I{REPO / 'benchmarks'}", str(perf_c), "-o", str(perf_exe)],
            check=True,
        )
        assert "PERF_OK" in subprocess.check_output([str(perf_exe)], text=True)

        fake_tsv = ["block\tcanary_pre\tcanary_post\tlhs_ns\trhs_ns"]
        for b in range(25):
            fake_tsv.append(f"{b}\t100000\t100000\t2000\t1500")
        fake_tsv.append("#HW\tlhs_cyc=40000\tlhs_ins=80000\tlhs_brm=12\tlhs_cm=3\trhs_cyc=25000\trhs_ins=75000\trhs_brm=1\trhs_cm=2\tpin=4")
        parsed = _analyze_tsv("\n".join(fake_tsv), seed=42)
        assert parsed["status"] == "WIN"
        assert parsed["counter_source"] == "linux_perf_event_open"
        assert parsed["hw_counters"]["lhs_ipc"] == 2.0 and parsed["hw_counters"]["rhs_ipc"] == 3.0
        assert parsed["hw_counters"]["pinned_cpu"] == 4
        print("OK   perf_linux/hw_tsv : perf_linux.h host compile+run & Linux perf_event_open #HW parser verified")

        # 7. MF-1 regression: end-to-end `pulse-opt bench` compile + run + perf_record.json generation
        bnc_out = tmp / "bnc_suggest"
        subprocess.run(
            [
                sys.executable, str(BIN), "suggest",
                str(REPO / "benchmarks" / "spike" / "spike_kernels.h"),
                "--fn", "baseline_first_non_ascii16", "--use-site", "ne16",
                "--out", str(bnc_out), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        r_bnc = subprocess.run(
            [
                sys.executable, str(BIN), "bench", str(bnc_out),
                "--blocks", "15", "--len", "256", "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        bnc_data = json.loads(r_bnc.stdout)
        assert (bnc_out / "perf_record.json").is_file()
        assert len(bnc_data["candidates"]) >= 1 and len(bnc_data["candidates"][0]["scenarios"]) == 3
        print("OK   bench/end_to_end  : pulse-opt bench compiled, executed, and wrote perf_record.json")

    print("PASS test_build_and_avx512: all 12 PICT rows + cache IR binding + pareto + -D/-E + MF-1/MF-2 + Zen 5 AVX-512 + perf_linux verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
