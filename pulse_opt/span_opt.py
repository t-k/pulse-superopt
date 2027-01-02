"""Phase 2: Automatic arbitrary-length early-exit loop SIMD synthesis & Span induction proof."""

from __future__ import annotations

import fcntl
import os
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .assurance import make_assurance
from .build_driver import _check_proof_bundle, _mask_c_comments_and_strings
from .g1_synth import CandidateSpec, synthesize_candidates
from .ir_pipeline import check_direct_target, missing_target_headers, normalize_ir_source, target_call_guard, validate_c_identifier, wrapper_macro_guard
from .repo_scan import _extract_feature_test_macros, _strip_if0_lines
from .reprove import validate_safe_out_dir
from .toolchain import Toolchain, prove_subprocess_env

SPAN_RESULT_SCHEMA = "popt-span-result-v1"


def _check_directory(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise FileExistsError(f"refusing to replace non-directory or symlink: {path}")


def _publish_directory(stage: Path, out: Path, force: bool, verify, *, allow_empty=False) -> None:
    _check_directory(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tmp-popt-", dir=out.parent) as tmp:
        ready = Path(tmp) / "ready"
        shutil.copytree(stage, ready)
        lock = out.parent / f".{out.name}.popt.lock"
        with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            verify()
            _check_directory(out)
            if not out.exists():
                ready.rename(out)
                return
            if not force and (not allow_empty or any(out.iterdir())):
                raise FileExistsError(f"output directory already exists (use --force): {out}")
            backup = Path(tempfile.mkdtemp(prefix=".old-popt-", dir=out.parent))
            backup.rmdir()
            out.rename(backup)
            try:
                ready.rename(out)
            except BaseException:
                backup.rename(out)
                raise
            shutil.rmtree(backup, ignore_errors=True)


class _CandidateDependencyError(ValueError):
    """A candidate dependency scan failed or publication would remove an input."""


def _parse_dependencies(output: str) -> list[Path]:
    if not output.startswith("deps:"):
        raise ValueError("invalid compiler dependency output")
    # Decode Clang's Make escaping without interpreting quotes as shell syntax.
    body = output[5:].replace("\\\n", " ").replace("$$", "$")
    return [Path(re.sub(r"\\([ #\t])", r"\1", word))
            for word in re.findall(r"(?:\\.|[^\s\\])+", body)]


def _protect_dependencies(out_dir: Path | None, flags: list[str], inputs: list[str]) -> list[Path]:
    from .cegis_plug import _run_bounded

    result = _run_bounded([*flags, "-M", "-MT", "deps", *inputs], timeout=20)
    if result.timed_out or result.returncode or not result.stdout.startswith("deps:"):
        raise ValueError(f"cannot determine C dependencies: {result.stderr.strip()[:300]}")
    paths = _parse_dependencies(result.stdout)
    if out_dir is not None:
        validate_safe_out_dir(out_dir, paths)
    return paths


def _check_time_macros(data: bytes) -> None:
    macro = re.search(rb"\b(__TIMESTAMP__|__DATE__|__TIME__)\b", re.sub(rb"\\\r?\n", b"", data))
    if macro:
        raise ValueError(f"unsupported time macro: {macro[0].decode()}")


def _check_span_context(path: Path, data: bytes, *, dependency=False) -> None:
    _check_time_macros(data)
    # Headers are intentionally compiled at include depth one.
    forbidden = rb"__BASE_FILE__|__FILE__"
    if dependency or path.suffix.lower() != ".h":
        forbidden += rb"|__INCLUDE_LEVEL__"
    macro = re.search(rb"\b(" + forbidden + rb")\b", re.sub(rb"\\\r?\n", b"", data))
    if macro:
        raise ValueError(f"unsupported translation-unit macro: {macro[0].decode()}")


class _CSource:
    def __init__(self, path: Path, tmp: Path, tc: Toolchain, include_dirs: list[Path] | None,
                 out_dir: Path | None, *, adapter: Path | None = None,
                 compilers: list[list[str]] | None = None):
        for directory in include_dirs or []:
            for name in ("immintrin.h", "x86intrin.h", "emmintrin.h", "tmmintrin.h", "smmintrin.h",
                         "avx2intrin.h", "avx512fintrin.h", "arm_neon.h", "arm_acle.h", "stdint.h", "stddef.h"):
                if (directory / name).is_file():
                    raise ValueError(f"user include shadows standard header: {directory / name}")
        self.original = path.resolve()
        data = self.original.read_bytes()
        _check_span_context(self.original, data)
        self.digest = hashlib.sha256(data).hexdigest()
        self.path = self.original
        self.frozen = tmp / "input" / self.original.name
        self.frozen.parent.mkdir()
        st = self.original.stat()
        self.frozen.write_bytes(data)
        os.utime(self.frozen, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.overlay_path = tmp / "source.json"
        self.copies = {self.original: self.frozen}
        self.write_overlay()
        self.overlay = ["-Werror=date-time", "-ivfsoverlay", str(self.overlay_path)]
        # compile_kernel adds its input directory to -I. Keep that directory isolated
        # and force-include the logical source first, at depth one.
        kernel_dir = tmp / "kernel-input"
        kernel_dir.mkdir()
        with tempfile.NamedTemporaryFile(dir=kernel_dir, delete=False) as empty:
            self.kernel_input = Path(empty.name)
        self.kernel_flags = [*self.overlay, "-include", str(self.original)]
        self.flags = [*self.overlay, *(f"-I{d.resolve()}" for d in include_dirs or [])]
        inputs = ["-include", str(self.path)]
        if adapter:
            inputs.extend(["-include", str(adapter.resolve())])
        self.dependencies = {}
        self.scans = []
        for base in compilers or [tc.clang_host_flags(), tc.clang_base_flags()]:
            self.capture(out_dir, base + self.flags, [*inputs, "-x", "c", "/dev/null"], Path("/dev/null"))
            self.check_context(base + self.flags)
        self.check()

    def check_candidate_macros(self, tc: Toolchain, code: str) -> None:
        """Compare candidate identifiers with the clean target header environment."""
        headers = "\n".join(re.findall(r"(?m)^\s*#\s*include\s*<[^>]+>", code))
        # The wrapper guard handles stdbool.h and tests for macro presence itself.
        body = code.replace(_span_wrapper_guard(), "")
        names = set(re.findall(r"\b[A-Za-z_]\w*\b", _mask_c_comments_and_strings(body)))

        def definitions(extra):
            cmd = tc.clang_base_flags() + extra + ["-dM", "-E", "-x", "c", "-"]
            result = subprocess.run(cmd, input=headers + "\n", capture_output=True, text=True, timeout=30)
            if result.returncode:
                raise ValueError(f"cannot check candidate macros: {result.stderr[:200]}")
            return dict(re.findall(r"(?m)^#define (\w+)(.*)$", result.stdout))

        clean = definitions([])
        actual = definitions([*self.flags, "-include", str(self.original)])
        for name in names:
            if actual.get(name) != clean.get(name):
                raise ValueError(f"source macro interferes with candidate: {name}")

    def write_overlay(self) -> None:
        self.overlay_path.write_text(json.dumps({
            "version": 0, "use-external-names": False,
            "roots": [{"type": "file", "name": str(path.absolute()), "external-contents": str(copy)}
                      for path, copy in self.copies.items()],
        }))

    def capture(self, out_dir, flags, inputs, wrapper):
        paths = _protect_dependencies(out_dir, flags, inputs)
        self.record_headers(paths, wrapper)
        if set(_protect_dependencies(None, flags, inputs)) != set(paths):
            raise ValueError("dependency set changed during snapshot")
        self.scans.append((list(flags), inputs, set(paths)))

    def check_context(self, flags: list[str]) -> None:
        cmd = [*flags, "-E", "-P", "-x", "c"]
        inputs = ["-include", str(self.original), "/dev/null"]
        included = subprocess.run(cmd + inputs, capture_output=True, timeout=30)
        # Perturb builtin expansions too, including identifiers formed by token pasting.
        alternate = subprocess.run(cmd + ["-Wno-builtin-macro-redefined", '-D__FILE__="popt-file"',
                                           '-D__BASE_FILE__="popt-base"', *inputs], capture_output=True, timeout=30)
        if included.returncode or alternate.returncode or included.stdout != alternate.stdout:
            raise ValueError(f"unsupported translation-unit macro context for {self.original}")
        if self.original.suffix.lower() != ".c":
            return
        standalone = subprocess.run([*cmd, str(self.original)], capture_output=True, timeout=30)
        # Clang emits an extra newline for the empty main file.
        if standalone.returncode or standalone.stdout.rstrip(b"\n") != included.stdout.rstrip(b"\n"):
            raise ValueError(f"cannot establish identical preprocessing context for {self.original}")

    def record_headers(self, paths: list[Path], wrapper: Path) -> None:
        for dep in paths:
            if dep not in (self.original, wrapper) and dep not in self.dependencies:
                data = dep.read_bytes()
                _check_time_macros(data)
                resolved = dep.resolve()
                if not (resolved.is_relative_to("/usr/include") or "MacOSX.sdk" in dep.parts
                        or re.search(r"/MacOSX[0-9.]*[.]sdk/|/lib/clang/", str(resolved))):
                    _check_span_context(dep, data, dependency=True)
                copy = self.frozen.parent / f"dep-{len(self.dependencies)}.snapshot"
                st = dep.stat()
                copy.write_bytes(data)
                os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns))
                self.copies[dep] = copy
                self.dependencies[dep] = hashlib.sha256(data).digest()

        self.write_overlay()

    def check(self) -> None:
        if hashlib.sha256(self.original.read_bytes()).hexdigest() != self.digest:
            raise RuntimeError(f"source changed during proof: {self.original}")
        for dep, digest in self.dependencies.items():
            if not dep.is_file() or hashlib.sha256(dep.read_bytes()).digest() != digest:
                raise RuntimeError(f"dependency changed during proof: {dep}")
        for flags, inputs, paths in self.scans:
            if set(_protect_dependencies(None, flags, inputs)) != paths:
                raise RuntimeError("dependency set changed during proof")


def _span_compiler(tc: Toolchain) -> str:
    import os as _os

    env_cc = _os.environ.get("PEQUIV_CC")
    if env_cc and Path(env_cc).is_file():
        return env_cc
    # On macOS, /usr/bin/clang (Apple Clang) preserves the 2-cut induction CFG expected by span-synth.py
    if _os.uname().sysname == "Darwin" and Path("/usr/bin/clang").is_file():
        return "/usr/bin/clang"
    return str(tc.clang)


def _span_target_triple(tc: Toolchain) -> str:
    import os as _os

    is_darwin = _os.uname().sysname == "Darwin"
    if tc.arch == "x86_64":
        return "x86_64-apple-macosx14.0" if is_darwin else "x86_64-unknown-linux-gnu"
    return "arm64-apple-macos14" if is_darwin else "aarch64-unknown-linux-gnu"


_LINK_ERR_MARKERS = (
    "undefined symbols",
    "undefined reference",
    "symbol(s) not found",
    "linker command failed",
    "ld: ",
    "ld.lld:",
)


def _format_probe_compile_error(err_txt: str, fn_name: str, label: str) -> str:
    """Format compiler/linker stderr for probe failures, preserving undefined symbols and adding a hint."""
    cleaned = err_txt.strip()
    if not cleaned:
        return f"failed to compile {label} for {fn_name}: compile failed"
    lines = cleaned.splitlines()
    low = cleaned.lower()
    is_link_err = any(marker in low for marker in _LINK_ERR_MARKERS)
    max_lines = 25
    max_chars = 1800
    truncated = False
    if len(lines) > max_lines or len(cleaned) > max_chars:
        if is_link_err:
            link_start = next(
                (idx for idx, ln in enumerate(lines) if any(m in ln.lower() for m in _LINK_ERR_MARKERS)),
                0,
            )
            if link_start > 0:
                lines = lines[link_start:]
                truncated = True
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            truncated = True
    body = "\n".join(lines)
    if len(body) > max_chars:
        body = body[:max_chars].rstrip()
        truncated = True
    if truncated:
        body += "\n... (truncated)"
    msg = f"failed to compile {label} for {fn_name}:\n{body}"
    if is_link_err:
        msg += (
            f"\nhint: the probe compiles only this single source file via -include; "
            f"if {fn_name} or the translation unit references external symbols from other TUs, "
            f"extract {fn_name} (and any static inline helpers it needs) into a self-contained header and retry."
        )
    return msg


def find_span_bridge(span_bundle: Path) -> tuple[Path, dict] | None:
    """Resolve sibling bundles by basename so a published result remains relocatable."""
    result_path = span_bundle.parent / "result.json"
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("schema") != SPAN_RESULT_SCHEMA:
        return None
    candidates = result.get("verified_candidates")
    if not isinstance(candidates, list) or not all(isinstance(c, dict) for c in candidates):
        raise ValueError("invalid verified_candidates in span result")
    matches = [c for c in candidates if c.get("bundle_dir") and Path(c["bundle_dir"]).name == span_bundle.name]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("ambiguous span bundle in result.json")
    candidate = matches[0]
    if candidate.get("proof_mode") == "direct_span" and "bridge_binding" not in candidate:
        return None
    if candidate.get("proof_mode") != "two_step_span_bridge":
        raise ValueError("invalid span proof mode")
    bridge_name = Path(candidate.get("lhs_bridge_bundle_dir") or "").name
    if not bridge_name or bridge_name in ("..", span_bundle.name):
        raise ValueError("invalid lhs_bridge_bundle_dir")
    return span_bundle.parent / bridge_name, candidate.get("bridge_binding")


SPAN_BRIDGE_ASSUMPTION = (
    "The two-step span bridge relies on the shared template generator for predicate equivalence "
    "between scalar1 and scalar2."
)


def _span_digest(manifest: dict) -> str:
    payload = {k: v for k, v in manifest.items() if k != "bundle_digest"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _bind_span_predicate(bundle: Path, predicate: dict) -> None:
    # PulseEquiv includes extension fields in its canonical digest. Replay the extended bundle.
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("bundle_digest") != _span_digest(manifest):
        raise ValueError("invalid original span bundle digest")
    manifest.update(predicate)
    manifest["bundle_digest"] = _span_digest(manifest)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def verify_span_bridge_binding(lhs_bridge_bundle: Path, span_bundle: Path, bridge_binding: dict,
                               tc: Toolchain | None = None) -> None:
    """Check both bundle inputs and the shared generator parameters."""
    if not isinstance(bridge_binding, dict):
        raise ValueError("bridge_binding must be a dict")
    req_str_keys = (
        "lhs_bridge_bundle_digest",
        "span_bundle_digest",
        "scalar1_ll_sha256",
        "scalar2_ll_sha256",
        "hit_set_sha256",
    )
    for k in req_str_keys:
        val = bridge_binding.get(k)
        if not isinstance(val, str) or not val:
            raise ValueError(f"missing required bridge_binding field: {k}")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", bridge_binding["hit_set_sha256"]):
        raise ValueError("invalid hit_set_sha256 in bridge_binding")
    if (type(bridge_binding.get("empty_ret")) is not int or bridge_binding["empty_ret"] not in (0, 1)
            or type(bridge_binding.get("width_bytes")) is not int or bridge_binding["width_bytes"] not in (16, 32)):
        raise ValueError("invalid empty_ret or width_bytes in bridge_binding")
    hits = bridge_binding.get("hit_set")
    if (not isinstance(hits, list) or len(hits) > 256
            or any(type(b) is not int or not 0 <= b <= 255 for b in hits)
            or hits != sorted(set(hits)) or hashlib.sha256(bytes(hits)).hexdigest() != bridge_binding["hit_set_sha256"]):
        raise ValueError("invalid span bridge hit_set")
    cpu = bridge_binding.get("cpu")
    if type(bridge_binding.get("toolchain_clang")) is not bool:
        raise ValueError("invalid span bridge compiler selection")
    if not isinstance(cpu, str) or not re.fullmatch(r"[a-zA-Z0-9_.+-]+", cpu):
        raise ValueError("invalid span bridge cpu")
    m1_path = lhs_bridge_bundle / "manifest.json"
    m2_path = span_bundle / "manifest.json"
    if not m1_path.is_file() or not m2_path.is_file():
        raise ValueError("missing manifest.json in span bridge bundles")
    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    m2 = json.loads(m2_path.read_text(encoding="utf-8"))
    if not isinstance(m1, dict) or not isinstance(m2, dict):
        raise ValueError("invalid span bundle manifest")
    if m1.get("bundle_digest") != bridge_binding["lhs_bridge_bundle_digest"]:
        raise ValueError("lhs_bridge_bundle digest mismatch (swapped or tampered bridge bundle)")
    if m2.get("bundle_digest") != bridge_binding["span_bundle_digest"]:
        raise ValueError("span_bundle digest mismatch (swapped or tampered span bundle)")
    if m1.get("a_ll_sha256") != bridge_binding["scalar1_ll_sha256"]:
        raise ValueError("lhs_bridge_bundle scalar1 IR digest mismatch")
    if m2.get("b_ll_sha256") != bridge_binding["scalar2_ll_sha256"]:
        raise ValueError("span_bundle scalar2 IR digest mismatch")
    for bundle, manifest in ((lhs_bridge_bundle, m1), (span_bundle, m2)):
        for key in ("empty_ret", "width_bytes", "hit_set_sha256", "hit_set", "cpu", "toolchain_clang"):
            if type(manifest.get(key)) is not type(bridge_binding[key]) or manifest[key] != bridge_binding[key]:
                raise ValueError(f"span bridge {key} mismatch in {bundle.name}")
        if manifest["bundle_digest"] != _span_digest(manifest):
            raise ValueError(f"invalid span bundle digest in {bundle.name}")
        for side in ("a", "b"):
            ir = bundle / f"{side}.ll"
            if not ir.is_file() or hashlib.sha256(ir.read_bytes()).hexdigest() != manifest.get(f"{side}_ll_sha256"):
                raise ValueError(f"{bundle.name} {ir.name} file digest mismatch")

    # The first proof places scalar1 on side A, the second places scalar2 on side B.
    if tc is None:
        from .toolchain import load_toolchain
        tc = load_toolchain(cpu_override=cpu)
    compiler = str(tc.clang) if bridge_binding.get("toolchain_clang") is True else _span_compiler(tc)
    empty = bridge_binding["empty_ret"]
    templates = (_build_scalar_1loop_ref_c(empty, set(hits)),
                 _build_scalar_2loop_ref_c(empty, set(hits), bridge_binding["width_bytes"]))
    with tempfile.TemporaryDirectory(prefix="popt-bridge-") as directory:
        for i, code in enumerate(templates, 1):
            header = Path(directory) / f"scalar{i}.h"
            header.write_text(code)
            ir = header.with_suffix(".ll")
            _emit_span_ll(header, f"pulse_opt_scalar_ref{i}", ir, tc, compiler=compiler)
            if hashlib.sha256(ir.read_bytes()).hexdigest() != bridge_binding[f"scalar{i}_ll_sha256"]:
                raise ValueError(f"scalar{i} template mismatch in span bridge")


def _extract_head_ftm_block(raw_text: str, fn_name: str) -> str:
    """Extract unconditional top-level feature-test macros appearing before `fn_name`."""
    cleaned = _strip_if0_lines(_mask_c_comments_and_strings(raw_text))
    m_fn = re.search(rf"\b{re.escape(fn_name)}\s*\(", cleaned)
    head = raw_text[: m_fn.start()] if m_fn else raw_text
    ftm_list = _extract_feature_test_macros(head)
    return "".join(
        f"#ifndef {name}\n#define {name}" + (f" {val}" if val else "") + "\n#endif\n"
        for name, val in ftm_list
    )


def _span_wrapper_guard() -> str:
    # C11 stdbool.h defines bool as _Bool. Keep that spelling available to candidates.
    return (
        "#if defined(bool) && !defined(__bool_true_false_are_defined)\n"
        '#error "pulse-opt: bool macro interferes with wrapper"\n'
        "#elif defined(bool)\n"
        + '_Static_assert(__builtin_types_compatible_p(bool, _Bool), "pulse-opt: bool macro interferes with wrapper");\n'
        + "#endif\n"
        + wrapper_macro_guard(*(
            "main pequiv_entry pulse_opt_target pulse_opt_cand pulse_opt_sep pulse_opt_cnt pulse_opt_cnt2 "
            "_popt_blk_xform _popt_orig_span_idx_blk _popt_cand_span_idx_blk "
            "pulse_opt_span_index pulse_opt_span_count pulse_opt_span_transform "
            "p n in out len restrict pos total idx b x r r0 rm rh hit_b miss_b buf lens li L hp i "
            "inb outb REF_T flatten always_inline _Generic default while printf __builtin_memset"
        ).split())
    )


def _span_call_guard(fn_name: str) -> str:
    return _span_wrapper_guard() + target_call_guard(fn_name, check_return=False)


def _span_size_guard(fn_name: str) -> str:
    return _span_call_guard(fn_name) + (
        f"_Static_assert(_Generic({fn_name}((const uint8_t *)0, (size_t)0), size_t: 1, default: 0), "
        '"pulse-opt: expected size_t return type");\n'
    )


def extract_span_loop_truth_table(
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    include_dirs: list[Path] | None = None,
    *, main_file: Path | None = None, overlay: list[str] | None = None,
) -> tuple[int, set[int]]:
    """Evaluate `_Bool` `(const uint8_t *p, size_t n)` predicate.

    Enforces at compile time via `_Generic` that `fn_name` strictly returns `_Bool`
    (rejecting `int` / `size_t` / other integer return types), and verifies at runtime
    across `len in {0, 1, 2, 16}` that every observed return value is in `{0, 1}`.
    Uses `-std=gnu11` consistently with IR emission.
    """
    validate_c_identifier(fn_name, "fn_name")
    data = source_path.read_bytes()
    _check_span_context(source_path, data)
    ftm_block = _extract_head_ftm_block(data.decode("utf-8"), fn_name)
    probe_c = (
        ftm_block
        + "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        + _span_call_guard(fn_name)
        + "int main(void) {\n"
        "  uint8_t b = 0;\n"
        f"  _Static_assert(_Generic({fn_name}(&b, 0), _Bool: 1, default: 0), \"span target must return bool\");\n"
        f"  unsigned long long r0 = (unsigned long long)({fn_name}(&b, 0));\n"
        "  if (r0 != 0ULL && r0 != 1ULL) return 5;\n"
        "  printf(\"%llu\\n\", r0);\n"
        "  int hit_b = -1, miss_b = -1;\n"
        "  for (unsigned x = 0; x < 256U; x++) {\n"
        "    b = (uint8_t)x;\n"
        f"    unsigned long long r = (unsigned long long)({fn_name}(&b, 1));\n"
        "    if (r != 0ULL && r != 1ULL) return 5;\n"
        "    if (r != r0 && hit_b < 0) hit_b = (int)x;\n"
        "    if (r == r0 && miss_b < 0) miss_b = (int)x;\n"
        "    printf(\"%llu\\n\", r);\n"
        "  }\n"
        "  uint8_t buf[16];\n"
        "  size_t lens[2] = {2U, 16U};\n"
        "  for (size_t li = 0; li < 2U; li++) {\n"
        "    size_t L = lens[li];\n"
        "    if (miss_b >= 0) {\n"
        "      for (size_t i = 0; i < L; i++) buf[i] = (uint8_t)miss_b;\n"
        f"      unsigned long long rm = (unsigned long long)({fn_name}(buf, L));\n"
        "      if (rm != 0ULL && rm != 1ULL) return 5;\n"
        "    }\n"
        "    if (hit_b >= 0) {\n"
        "      for (size_t i = 0; i < L; i++) buf[i] = (uint8_t)hit_b;\n"
        f"      unsigned long long rh = (unsigned long long)({fn_name}(buf, L));\n"
        "      if (rh != 0ULL && rh != 1ULL) return 5;\n"
        "    }\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="popt-span-probe-") as tmp_str:
        tmp = Path(tmp_str)
        src_c = main_file or tmp / "probe.c"
        bin_p = tmp / "probe"
        src_c.write_text(probe_c, encoding="utf-8")
        inc_flags = list(overlay or [])
        for d in include_dirs or []:
            inc_flags.append(f"-I{d.resolve()}")
        cmd = tc.clang_host_flags() + [
            "-std=gnu11",
            "-Werror=date-time",
            "-Wno-parentheses-equality",
            "-Wno-pointer-sign",
            *inc_flags,
            "-include",
            str(source_path.resolve()),
        ]
        comp = subprocess.run(cmd + [str(src_c), "-o", str(bin_p)], capture_output=True, text=True, check=False, timeout=30)
        if comp.returncode != 0:
            err_txt = (comp.stderr or comp.stdout or "").strip()
            if "span target must return bool" in err_txt:
                raise ValueError(
                    f"{fn_name}: suggest-span requires a bool-returning arbitrary-length predicate "
                    f"`bool {fn_name}(const uint8_t *p, size_t len)`; "
                    "for integer 0/1 predicates extract a bool wrapper first, "
                    "and for fixed-width or index-returning scans use `pulse-opt suggest`"
                )
            raise ValueError(_format_probe_compile_error(err_txt, fn_name, "span truth-table probe"))
        check_direct_target(cmd, str(src_c), "main", fn_name, probe=True)
        run_p = subprocess.run([str(bin_p)], capture_output=True, text=True, check=False, timeout=10)
        if run_p.returncode == 5:
            raise ValueError(
                f"{fn_name}: suggest-span requires a bool-returning arbitrary-length predicate "
                f"`bool {fn_name}(const uint8_t *p, size_t len)` (probe observed return value outside {{0, 1}}); "
                "for index-returning scans use `pulse-opt experimental suggest-span-index`"
            )
        if run_p.returncode != 0:
            raise ValueError(f"span truth-table probe failed for {fn_name} (rc={run_p.returncode})")
        out = run_p.stdout

    vals = [int(x) for x in out.strip().splitlines()]
    if len(vals) != 257:
        raise RuntimeError(f"expected 257 probe values, got {len(vals)}")
    empty_ret = vals[0]
    hit_set = {b for b, v in enumerate(vals[1:]) if v != empty_ret}
    return empty_ret, hit_set


def _build_scalar_byte_cond(hit_set: set[int], *, operand: str = "b", vector: bool = False) -> str:
    """Emit compact C boolean expression for scalar or vector membership tests."""
    if not hit_set:
        return "0"
    ordered = sorted(hit_set)
    ivs: list[tuple[int, int]] = []
    lo = hi = ordered[0]
    for b in ordered[1:]:
        if b == hi + 1:
            hi = b
        else:
            ivs.append((lo, hi))
            lo = hi = b
    ivs.append((lo, hi))
    conjunction = "&" if vector else "&&"
    parts: list[str] = []
    for a, b in ivs:
        if a == b:
            parts.append(f"({operand} == {a}U)")
        elif a == 0:
            parts.append(f"({operand} <= {b}U)")
        elif b == 255:
            parts.append(f"({operand} >= {a}U)")
        else:
            parts.append(f"({operand} >= {a}U {conjunction} {operand} <= {b}U)")
    if len(parts) == 1 and parts[0].startswith("(") and parts[0].endswith(")"):
        return parts[0][1:-1]
    return (" | " if vector else " || ").join(parts)


def _build_scalar_1loop_ref_c(
    empty_ret: int,
    hit_set: set[int],
    fn_name: str = "pulse_opt_scalar_ref1",
) -> str:
    """Emit canonical 1-loop scalar reference for bridging 1-loop user LHS to 2-cut Span candidates.

    Uses an explicit `if (pos < len) { do ... while (pos < len); }` guard so modern LLVM
    (including LLVM 22 on Linux/AArch64) enters the loop header only when `pos < len`,
    matching the inductive invariant expected by `span-synth.py`.
    """
    validate_c_identifier(fn_name, "fn_name")
    tail_cond = _build_scalar_byte_cond(hit_set)
    ret_hit = "false" if empty_ret == 1 else "true"
    ret_done = "true" if empty_ret == 1 else "false"
    return (
        "#include <stdbool.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        f"static inline bool {fn_name}(const uint8_t *p, size_t len) {{\n"
        "  size_t pos = 0U;\n"
        "  if (pos < len) {\n"
        "    do {\n"
        "      uint8_t b = p[pos];\n"
        f"      if ({tail_cond}) {{\n"
        f"        return {ret_hit};\n"
        "      }\n"
        "      pos++;\n"
        "    } while (pos < len);\n"
        "  }\n"
        f"  return {ret_done};\n"
        "}\n"
    )


def _build_scalar_2loop_ref_c(
    empty_ret: int,
    hit_set: set[int],
    width_bytes: int = 16,
    fn_name: str = "pulse_opt_scalar_ref2",
) -> str:
    """Emit canonical 2-loop tiled scalar reference (identical semantics to _build_scalar_1loop_ref_c)."""
    if width_bytes not in (16, 32):
        raise ValueError(f"Span width_bytes must be 16 or 32, got {width_bytes}")
    validate_c_identifier(fn_name, "fn_name")
    tail_cond = _build_scalar_byte_cond(hit_set)
    ret_hit = "false" if empty_ret == 1 else "true"
    ret_done = "true" if empty_ret == 1 else "false"
    return (
        "#include <stdbool.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        f"static inline bool {fn_name}(const uint8_t *p, size_t len) {{\n"
        "  size_t pos = 0U;\n"
        f"  while (len - pos >= {width_bytes}U) {{\n"
        f"    for (size_t k = 0U; k < {width_bytes}U; k++) {{\n"
        "      uint8_t b = p[pos + k];\n"
        f"      if ({tail_cond}) {{\n"
        f"        return {ret_hit};\n"
        "      }\n"
        "    }\n"
        f"    pos += {width_bytes}U;\n"
        "  }\n"
        "  if (pos < len) {\n"
        "    do {\n"
        "      uint8_t b = p[pos];\n"
        f"      if ({tail_cond}) {{\n"
        f"        return {ret_hit};\n"
        "      }\n"
        "      pos++;\n"
        "    } while (pos < len);\n"
        "  }\n"
        f"  return {ret_done};\n"
        "}\n"
    )


def build_span_candidate_c(
    cand: CandidateSpec,
    empty_ret: int,
    hit_set: set[int],
    fn_name: str = "pulse_opt_span_cand",
    width_bytes: int = 16,
) -> str:
    """Wrap a fixed-width presence kernel in the verified 2-cut Span template (width_bytes main + 1B tail)."""
    if width_bytes not in (16, 32):
        raise ValueError(f"Span width_bytes must be 16 or 32, got {width_bytes}")
    validate_c_identifier(fn_name, "fn_name")
    tail_cond = _build_scalar_byte_cond(hit_set)
    ret_hit = "false" if empty_ret == 1 else "true"
    ret_done = "true" if empty_ret == 1 else "false"
    return (
        "#include <stdbool.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        f"{cand.c_code}\n"
        f"static inline bool {fn_name}(const uint8_t *p, size_t len) {{\n"
        "  size_t pos = 0U;\n"
        f"  while (len - pos >= {width_bytes}U) {{\n"
        "    if (pulse_opt_cand(p + pos) != 0U) {\n"
        f"      return {ret_hit};\n"
        "    }\n"
        f"    pos += {width_bytes}U;\n"
        "  }\n"
        "  if (pos < len) {\n"
        "    do {\n"
        "      uint8_t b = p[pos];\n"
        f"      if ({tail_cond}) {{\n"
        f"        return {ret_hit};\n"
        "      }\n"
        "      pos++;\n"
        "    } while (pos < len);\n"
        "  }\n"
        f"  return {ret_done};\n"
        "}\n"
    )


def _emit_span_ll(
    source_path: Path,
    fn_name: str,
    out_ll: Path,
    tc: Toolchain,
    include_dirs: list[Path] | None = None,
    *, main_file: Path | None = None, snapshot: _CSource | None = None, out_dir: Path | None = None,
    compiler: str | None = None,
) -> None:
    """Emit Span-compatible LLVM IR for AArch64 or x86-64 (16B/32B)."""
    validate_c_identifier(fn_name, "fn_name")
    _check_span_context(source_path, source_path.read_bytes())
    cc = compiler or _span_compiler(tc)
    triple = _span_target_triple(tc)
    arch_flags: list[str] = []
    if tc.cpu:
        flag = f"-march={tc.cpu}" if tc.arch == "x86_64" else f"-mcpu={tc.cpu}"
        try:
            chk = subprocess.run(
                [cc, "-target", triple, flag, "-x", "c", "-fsyntax-only", "-"],
                input="int x;\n", capture_output=True, text=True, check=False, timeout=30,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise ValueError(f"failed to check {flag} for {triple}: {exc}") from exc
        if chk.returncode:
            raise ValueError(f"{cc} rejected {flag} for {triple}: {chk.stderr.strip()}")
        arch_flags.append(flag)
    if tc.sdk_path:
        arch_flags.extend(["-isysroot", tc.sdk_path])

    inc_flags = list(snapshot.overlay if snapshot else [])
    for d in include_dirs or []:
        inc_flags.append(f"-I{d.resolve()}")

    wrapper_src = (
        "\n#include <stddef.h>\n#include <stdint.h>\n"
        + _span_call_guard(fn_name)
        + "#include <stdbool.h>\n"
        + f"__attribute__((flatten)) _Bool pequiv_entry(const uint8_t *p, size_t n) {{ "
        f"_Static_assert(_Generic({fn_name}(p, n), _Bool: 1, default: 0), \"span target must return bool\"); "
        f"return {fn_name}(p, n); }}\n"
    )
    cmd = [
        cc,
        "-x",
        "c",
        "-std=gnu11",
        "-target",
        triple,
        *arch_flags,
        "-O2",
        "-Werror=date-time",
        "-Wno-parentheses-equality",
        "-Wno-pointer-sign",
        "-fno-strict-aliasing",
        "-fno-vectorize",
        "-fno-slp-vectorize",
        *inc_flags,
        "-include",
        str(source_path.resolve()),
    ]
    try:
        with tempfile.TemporaryDirectory(prefix="popt-span-ir-") as directory:
            wrapper = main_file or Path(directory) / "probe.c"
            wrapper.write_text(wrapper_src, encoding="utf-8")
            if snapshot is not None:
                snapshot.capture(out_dir, cmd, [str(wrapper)], wrapper)
                snapshot.check_context(cmd[:-2])
                snapshot.check()
            elif out_dir is not None:
                try:
                    _protect_dependencies(out_dir, cmd, [str(wrapper)])
                except (ValueError, OSError) as exc:
                    raise _CandidateDependencyError(str(exc)) from exc
            check_direct_target(cmd, str(wrapper), "pequiv_entry", fn_name)
            cmd.extend(["-S", "-emit-llvm", "-o", str(out_ll), str(wrapper)])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError(f"failed to emit LLVM IR for {fn_name} (target={triple}, cpu={tc.cpu}): {exc}") from exc
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        summary = " | ".join(ln.strip() for ln in err.splitlines() if ln.strip())[:600]
        if missing_target_headers(err):
            raise ValueError(
                f"cross-target headers missing for {triple} (cpu={tc.cpu}) while emitting IR for {fn_name}: {summary}"
            )
        raise ValueError(
            f"failed to emit LLVM IR for {fn_name} (target={triple}, cpu={tc.cpu}): {summary or f'exit code {proc.returncode}'}"
        )
    normalize_ir_source(out_ll, "pequiv_entry.c")


def suggest_span_loop(
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    out_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    max_verify: int = 2,
    force: bool = False,
    width_bytes: int = 16,
) -> dict:
    if width_bytes not in (16, 32):
        raise ValueError(f"Span width_bytes must be 16 or 32, got {width_bytes}")
    validate_c_identifier(fn_name, "fn_name")
    src_resolved = source_path.resolve()
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {bundle_tool}")

    if out_dir is not None:
        out_dir = validate_safe_out_dir(out_dir, [source_path, *(include_dirs or [])])
        _check_directory(out_dir)
        if out_dir.exists() and not force:
            raise FileExistsError(f"output directory already exists (use --force): {out_dir}")

    with tempfile.TemporaryDirectory(prefix="popt-span-suggest-") as tmp_str:
        tmp = Path(tmp_str)
        snapshot = _CSource(src_resolved, tmp, tc, include_dirs, out_dir,
                            compilers=[tc.clang_host_flags() + ["-std=gnu11"]])
        main_file = tmp / "probe.c"
        empty_ret, hit_set = extract_span_loop_truth_table(snapshot.path, fn_name, tc, include_dirs, main_file=main_file, overlay=snapshot.overlay)
        raw_cands = synthesize_candidates(
            "any_true",
            hit_set,
            fn_name="pulse_opt_cand",
            arch=tc.arch,
            cpu=tc.cpu,
            width_bytes=width_bytes,
        )

        lhs_ll = tmp / "lhs.ll"
        _emit_span_ll(snapshot.path, fn_name, lhs_ll, tc, include_dirs, main_file=main_file,
                      snapshot=snapshot, out_dir=out_dir)

        stage_dir = tmp / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        verified: list[dict] = []
        verifier_errors: list[dict] = []

        def _err_summary(proc: subprocess.CompletedProcess[str]) -> str:
            combined = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
            lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
            return lines[-1] if lines else f"exit code {proc.returncode}"

        predicate = {
            "hit_set": sorted(hit_set),
            "toolchain_clang": _span_compiler(tc) == str(tc.clang),
            "cpu": tc.cpu,
            "empty_ret": empty_ret,
            "width_bytes": width_bytes,
            "hit_set_sha256": hashlib.sha256(bytes(sorted(hit_set))).hexdigest(),
        }
        bridge_attempted = False
        bridge_ok = False
        bridge_err = ""
        bridge_b_rel = "lhs_bridge_bundle"
        scalar1_ll_sha256 = ""
        scalar2_ll_sha256 = ""
        bridge_bundle_digest = ""
        scalar2_ll = tmp / "scalar2.ll"

        def _ensure_1loop_bridge() -> bool:
            nonlocal bridge_attempted, bridge_ok, bridge_err, scalar1_ll_sha256, scalar2_ll_sha256, bridge_bundle_digest
            if bridge_attempted:
                return bridge_ok
            bridge_attempted = True
            s1_h = tmp / "scalar1.h"
            s1_ll = tmp / "scalar1.ll"
            s1_h.write_text(_build_scalar_1loop_ref_c(empty_ret, hit_set), encoding="utf-8")
            try:
                _emit_span_ll(s1_h, "pulse_opt_scalar_ref1", s1_ll, tc)
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                bridge_err = f"bridge emit_ll failed: {exc}"
                return False
            bridge_dir = stage_dir / bridge_b_rel
            bp_res = subprocess.run(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "prove-span",
                    "--a",
                    str(s1_ll),
                    "pequiv_entry",
                    "--b",
                    str(lhs_ll),
                    "pequiv_entry",
                    "--auto-synth",
                    "--emit-bundle",
                    str(bridge_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                env=prove_subprocess_env(),
            )
            if bp_res.returncode != 0 or "verdict: Equal (checked, len < 2^63)" not in bp_res.stdout:
                bridge_err = f"1-loop LHS bridge proof failed: {_err_summary(bp_res)}"
                shutil.rmtree(bridge_dir, ignore_errors=True)
                return False
            _bind_span_predicate(bridge_dir, predicate)
            br_res = subprocess.run(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "replay-span",
                    "--bundle",
                    str(bridge_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if br_res.returncode != 0 or "verdict: Equal (replayed, len < 2^63)" not in br_res.stdout:
                bridge_err = f"1-loop LHS bridge replay failed: {_err_summary(br_res)}"
                shutil.rmtree(bridge_dir, ignore_errors=True)
                return False
            _check_proof_bundle(bridge_dir, s1_ll, lhs_ll, "pequiv_entry", "pequiv_entry", None, None)
            s2_h = tmp / "scalar2.h"
            s2_h.write_text(
                _build_scalar_2loop_ref_c(empty_ret, hit_set, width_bytes=width_bytes),
                encoding="utf-8",
            )
            try:
                _emit_span_ll(s2_h, "pulse_opt_scalar_ref2", scalar2_ll, tc)
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                bridge_err = f"bridge scalar2 emit_ll failed: {exc}"
                shutil.rmtree(bridge_dir, ignore_errors=True)
                return False
            scalar1_ll_sha256 = hashlib.sha256(s1_ll.read_bytes()).hexdigest()
            scalar2_ll_sha256 = hashlib.sha256(scalar2_ll.read_bytes()).hexdigest()
            b_manifest = json.loads((bridge_dir / "manifest.json").read_text(encoding="utf-8"))
            bridge_bundle_digest = str(b_manifest.get("bundle_digest", ""))
            bridge_ok = True
            return True

        for idx, cand in enumerate(raw_cands):
            if len(verified) >= max_verify:
                break
            cand_c = build_span_candidate_c(cand, empty_ret, hit_set, fn_name="pulse_opt_span_cand", width_bytes=width_bytes)
            c_hdr = tmp / f"cand_{idx}.h"
            c_hdr.write_text(cand_c, encoding="utf-8")
            rhs_ll = tmp / f"rhs_{idx}.ll"
            try:
                _emit_span_ll(c_hdr, "pulse_opt_span_cand", rhs_ll, tc, include_dirs, out_dir=out_dir)
            except _CandidateDependencyError:
                raise
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                verifier_errors.append({"candidate": cand.name, "stage": "emit_ll", "detail": str(exc)})
                continue

            b_rel = f"span_bundle_{idx:02d}_{cand.name}"
            b_dir = stage_dir / b_rel
            used_bridge = False
            if bridge_attempted and bridge_ok:
                target_b_ll = scalar2_ll
                used_bridge = True
            else:
                target_b_ll = lhs_ll
            p_res = subprocess.run(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "prove-span",
                    "--a",
                    str(rhs_ll),
                    "pequiv_entry",
                    "--b",
                    str(target_b_ll),
                    "pequiv_entry",
                    "--auto-synth",
                    "--emit-bundle",
                    str(b_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                env=prove_subprocess_env(),
            )
            if p_res.returncode != 0 or "verdict: Equal (checked, len < 2^63)" not in p_res.stdout:
                err_detail = _err_summary(p_res)
                if not used_bridge and "loop count mismatch (A=2, B=1)" in err_detail:
                    shutil.rmtree(b_dir, ignore_errors=True)
                    if _ensure_1loop_bridge():
                        used_bridge = True
                        p_res = subprocess.run(
                            [
                                sys.executable,
                                str(bundle_tool),
                                "--root",
                                str(tc.pulse_equiv_root),
                                "prove-span",
                                "--a",
                                str(rhs_ll),
                                "pequiv_entry",
                                "--b",
                                str(scalar2_ll),
                                "pequiv_entry",
                                "--auto-synth",
                                "--emit-bundle",
                                str(b_dir),
                            ],
                            capture_output=True,
                            text=True,
                            check=False,
                            env=prove_subprocess_env(),
                        )
                        if p_res.returncode != 0 or "verdict: Equal (checked, len < 2^63)" not in p_res.stdout:
                            verifier_errors.append(
                                {"candidate": cand.name, "stage": "prove-span-bridge", "detail": _err_summary(p_res)}
                            )
                            shutil.rmtree(b_dir, ignore_errors=True)
                            continue
                    else:
                        verifier_errors.append({"candidate": cand.name, "stage": "prove-span-bridge", "detail": bridge_err})
                        continue
                else:
                    verifier_errors.append({"candidate": cand.name, "stage": "prove-span", "detail": err_detail})
                    shutil.rmtree(b_dir, ignore_errors=True)
                    continue

            if used_bridge:
                _bind_span_predicate(b_dir, predicate)
            r_res = subprocess.run(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "replay-span",
                    "--bundle",
                    str(b_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if r_res.returncode != 0 or "verdict: Equal (replayed, len < 2^63)" not in r_res.stdout:
                verifier_errors.append({"candidate": cand.name, "stage": "replay-span", "detail": _err_summary(r_res)})
                shutil.rmtree(b_dir, ignore_errors=True)
                continue

            from .assurance import verify_original_lhs_binding

            _check_proof_bundle(b_dir, rhs_ll, scalar2_ll if used_bridge else lhs_ll,
                                "pequiv_entry", "pequiv_entry", None, None)
            snapshot.check_candidate_macros(tc, cand_c)
            if used_bridge:
                lhs_binding = verify_original_lhs_binding(
                    stage_dir / bridge_b_rel, lhs_ll, role="b", fn_name=fn_name, source_path=snapshot.frozen
                )
            else:
                lhs_binding = verify_original_lhs_binding(
                    b_dir, lhs_ll, role="b", fn_name=fn_name, source_path=snapshot.frozen
                )

            patch_rel = f"span_candidate_{idx:02d}_{cand.name}.h"
            (stage_dir / patch_rel).write_text(cand_c, encoding="utf-8")
            cand_entry: dict = {
                "name": cand.name,
                "template": cand.template,
                "reduction": cand.reduction,
                "lhs_origin": "original_function",
                "lhs_binding": lhs_binding,
                "proof_verdict": (
                    "Equal (checked+replayed via 1-loop->2-loop tiled scalar bridge, every length < 2^63)"
                    if used_bridge
                    else "Equal (checked+replayed, every length < 2^63)"
                ),
                "proof_mode": "two_step_span_bridge" if used_bridge else "direct_span",
                "bundle_dir": str(out_dir / b_rel) if out_dir else None,
                "patch_file": str(out_dir / patch_rel) if out_dir else None,
            }
            if used_bridge:
                span_manifest = json.loads((b_dir / "manifest.json").read_text(encoding="utf-8"))
                cand_entry["lhs_bridge_bundle_dir"] = str(out_dir / bridge_b_rel) if out_dir else None
                cand_entry["bridge_binding"] = {
                    **predicate,
                    "scalar1_ll_sha256": scalar1_ll_sha256,
                    "scalar2_ll_sha256": scalar2_ll_sha256,
                    "lhs_bridge_bundle_digest": bridge_bundle_digest,
                    "span_bundle_digest": str(span_manifest.get("bundle_digest", "")),
                }
                verify_span_bridge_binding(stage_dir / bridge_b_rel, b_dir, cand_entry["bridge_binding"], tc)
                cand_entry["assurance"] = make_assurance(
                    "inductive_checked", "two_step_span_bridge", [SPAN_BRIDGE_ASSUMPTION],
                    verifier="PulseEquiv Span",
                )
            verified.append(cand_entry)

        if not verified and bridge_ok:
            shutil.rmtree(stage_dir / bridge_b_rel, ignore_errors=True)

        result = {
            "schema": SPAN_RESULT_SCHEMA,
            "compiler": _span_compiler(tc),
            "target_triple": _span_target_triple(tc),
            "source": str(src_resolved),
            "fn": fn_name,
            "empty_ret": empty_ret,
            "hit_set_size": len(hit_set),
            "length_contract": "len < 2^63 (initialized buffer)",
            "verified_candidates": verified,
            "verifier_errors": verifier_errors,
        }

        if out_dir is None:
            snapshot.check()
        else:
            (stage_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            _publish_directory(stage_dir, out_dir, force, snapshot.check)

    return result


def _transform_guard(fn_name: str) -> str:
    return _span_call_guard(fn_name) + (
        f"_Static_assert(__builtin_types_compatible_p(__typeof__({fn_name}((const uint8_t *)0, "
        "(uint8_t *)0, 0)), void), \"pulse-opt: expected void return type\");\n"
    )


def suggest_span_index(
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    *,
    width_bytes: int = 16,
    out_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    prove_composition: bool = False,
    force: bool = False,
) -> dict:
    """Synthesize arbitrary-length `size_t fn(const uint8_t *p, size_t len)` index scan (memchr/strcspn).

    Formally proves the fixed-width `first_pos` SIMD block (16/32/64B) via F* LRAT + solver-free replay
    and wraps it in a main+1B-tail arbitrary-length loop.
    """
    import os as _os
    from .cegis_plug import _check_no_symlinks_in_path, _run_bounded
    from .ir_pipeline import compile_kernel

    if prove_composition and width_bytes not in (16, 32):
        raise ValueError("composition proofs require width_bytes 16 or 32")
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    validate_c_identifier(fn_name, "fn_name")
    src_resolved = source_path.resolve()
    if out_dir is not None:
        _check_no_symlinks_in_path(out_dir)
        out_dir = validate_safe_out_dir(out_dir, [source_path, *(include_dirs or [])])
        _check_directory(out_dir)
        if out_dir.exists() and not force:
            raise FileExistsError(f"output directory already exists (use --force): {out_dir}")

    probe_c = (
        "#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n"
        + _span_size_guard(fn_name)
        + "int main(void) {\n"
        "  uint8_t b = 0;\n"
        f"  if ({fn_name}(&b, 0) != 0U) return 2;\n"
        "  for (unsigned x = 0; x < 256U; x++) {\n"
        "    b = (uint8_t)x;\n"
        f"    size_t r = {fn_name}(&b, 1);\n"
        "    if (r != 0U && r != 1U) return 3;\n"
        '    printf("%zu\\n", r);\n'
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="popt-span-idx-") as tmp_str:
        tmp = Path(tmp_str)
        snapshot = _CSource(src_resolved, tmp, tc, include_dirs, out_dir,
                            compilers=[tc.clang_host_flags() + ["-std=gnu11"], tc.clang_base_flags()])
        inc_flags = snapshot.flags
        (tmp / "probe.c").write_text(probe_c, encoding="utf-8")
        probe_flags = tc.clang_host_flags() + ["-std=gnu11", *inc_flags, "-include", str(snapshot.path)]
        check_direct_target(probe_flags, str(tmp / "probe.c"), "main", fn_name, probe=True)
        r_cc = _run_bounded(
            probe_flags + [str(tmp / "probe.c"), "-o", str(tmp / "probe")],
            timeout=20,
        )
        if r_cc.timed_out or r_cc.returncode != 0:
            raise RuntimeError(_format_probe_compile_error(r_cc.stderr or r_cc.stdout, fn_name, "span-index probe"))
        r_run = _run_bounded([str(tmp / "probe")], timeout=10)
        if r_run.timed_out or r_run.returncode != 0:
            raise RuntimeError(f"span-index probe failed (rc={r_run.returncode})")
        vals = [int(x) for x in r_run.stdout.strip().splitlines()]
        if len(vals) != 256:
            raise RuntimeError(f"expected 256 probe values, got {len(vals)}")
        hit_set = {b for b, v in enumerate(vals) if v == 0}

        # Multi-length / multi-position consistency check against original function (rejects length/position-dependent fns)
        safe_b = next((b for b in range(ord("a"), ord("z") + 1) if b not in hit_set), None)
        if safe_b is None:
            safe_b = next((b for b in range(256) if b not in hit_set), 0)
        hit_b = next(iter(sorted(hit_set)), safe_b)
        cons_c = (
            "#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n"
            + _span_size_guard(fn_name)
            + "int main(void) {\n"
            f"  size_t lens[] = {{0, 1, 2, 3, {width_bytes - 1}, {width_bytes}, {width_bytes + 1}, {2 * width_bytes + 1}}};\n"
            f"  uint8_t buf[{2 * width_bytes + 16}];\n"
            "  for (size_t li = 0; li < sizeof(lens)/sizeof(lens[0]); li++) {\n"
            "    size_t L = lens[li];\n"
            f"    __builtin_memset(buf, {safe_b}, sizeof(buf));\n"
            f"    if ({fn_name}(buf, L) != L) return 10;\n"
            "    for (size_t hp = 0; hp < L; hp++) {\n"
            f"      __builtin_memset(buf, {safe_b}, sizeof(buf));\n"
            f"      buf[hp] = (uint8_t){hit_b}U;\n"
            f"      if ({fn_name}(buf, L) != hp) return 11;\n"
            "    }\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
        )
        if hit_set and len(hit_set) < 256:
            (tmp / "cons.c").write_text(cons_c, encoding="utf-8")
            check_direct_target(probe_flags, str(tmp / "cons.c"), "main", fn_name, probe=True)
            rc_c = _run_bounded(
                probe_flags + [str(tmp / "cons.c"), "-o", str(tmp / "cons")],
                timeout=20,
            )
            if rc_c.timed_out or rc_c.returncode != 0:
                raise ValueError(
                    _format_probe_compile_error(rc_c.stderr or rc_c.stdout, fn_name, "span-index consistency probe")
                )
            rc_r = _run_bounded([str(tmp / "cons")], timeout=10)
            if rc_r.timed_out or rc_r.returncode != 0:
                raise ValueError(
                    f"source function {fn_name!r} is length- or position-dependent (failed multi-length byte-predicate check)"
                )

        tail_cond = _build_scalar_byte_cond(hit_set)
        # Compile the user's ORIGINAL function at fixed width W (never a synthetic probe-reconstructed reference).
        orig_blk_h = tmp / "orig_blk.h"
        orig_blk_h.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            + _span_size_guard(fn_name)
            + f"__attribute__((always_inline, flatten)) static inline size_t _popt_orig_span_idx_blk(const uint8_t *p) {{\n"
            f"  return (size_t){fn_name}(p, {width_bytes}U);\n"
            f"}}\n",
            encoding="utf-8",
        )
        lhs_blk = compile_kernel(
            snapshot.kernel_input,
            "_popt_orig_span_idx_blk",
            "none",
            tmp / "lhs_blk",
            tc,
            wrapper_sym="pulse_opt_target",
            sig="ptr_size",
            include_dirs=include_dirs,
            adapter_target=fn_name,
            extra_flags=[*snapshot.kernel_flags, "-include", str(orig_blk_h.resolve()), "-fno-vectorize", "-fno-slp-vectorize"],
        )

        raw_cands = synthesize_candidates("first_pos", hit_set, fn_name="pulse_opt_cand", arch=tc.arch, cpu=tc.cpu, width_bytes=width_bytes)
        bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
        env_ns = dict(_os.environ)
        env_ns["PATH"] = "/usr/bin:/bin"
        fuel = max(256, width_bytes * 16)

        stage = tmp / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        block_verified: list[dict] = []
        verifier_errors: list[dict] = []
        for idx, cand in enumerate(raw_cands):
            c_hdr = tmp / f"cand_{idx}.h"
            c_hdr.write_text(
                "#include <stddef.h>\n#include <stdint.h>\n"
                + _span_wrapper_guard()
                + f"{cand.c_code}\n"
                "static inline size_t _popt_cand_span_idx_blk(const uint8_t *p) {\n"
                "  return (size_t)pulse_opt_cand(p);\n"
                "}\n",
                encoding="utf-8",
            )
            try:
                rhs_blk = compile_kernel(
                    c_hdr,
                    "_popt_cand_span_idx_blk",
                    "none",
                    tmp / f"rhs_{idx}",
                    tc,
                    wrapper_sym="pulse_opt_target",
                    sig="ptr_size",
                )
            except Exception:
                continue
            b_rel = f"block_bundle_{idx:02d}_{cand.name}"
            b_stage = stage / b_rel
            p_res = _run_bounded(
                [
                    sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root),
                    "prove-pair", "--a", str(lhs_blk.ll_path), "pulse_opt_target",
                    "--b", str(rhs_blk.ll_path), "pulse_opt_target",
                    "--bytes", str(width_bytes), "--fuel", str(fuel), "--footprint", "window",
                    "--emit-bundle", str(b_stage),
                ],
                timeout=60,
            )
            if p_res.timed_out or p_res.returncode != 0 or "verdict: Equal (checked)" not in p_res.stdout:
                verifier_errors.append(
                    {"candidate": cand.name, "stage": "block_prove", "detail": (p_res.stderr or p_res.stdout).strip()[-160:]}
                )
                shutil.rmtree(b_stage, ignore_errors=True)
                continue
            r_res = _run_bounded(
                [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(b_stage)],
                env=env_ns, timeout=30,
            )
            if r_res.timed_out or r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
                verifier_errors.append({"candidate": cand.name, "stage": "block_replay", "detail": "replay failed"})
                shutil.rmtree(b_stage, ignore_errors=True)
                continue

            from .assurance import verify_original_lhs_binding

            assert lhs_blk.ll_path is not None and rhs_blk.ll_path is not None
            _check_proof_bundle(b_stage, Path(lhs_blk.ll_path), Path(rhs_blk.ll_path), "pulse_opt_target",
                                "pulse_opt_target", width_bytes, "window")
            lhs_binding = verify_original_lhs_binding(
                b_stage, Path(lhs_blk.ll_path), role="a", fn_name=fn_name, source_path=snapshot.frozen
            )

            span_c = (
                "#include <stddef.h>\n#include <stdint.h>\n"
                + _span_wrapper_guard()
                + f"{cand.c_code}\n"
                f"static inline size_t pulse_opt_span_index(const uint8_t *p, size_t len) {{\n"
                "  size_t pos = 0U;\n"
                f"  while (len - pos >= {width_bytes}U) {{\n"
                "    uint32_t idx = pulse_opt_cand(p + pos);\n"
                f"    if (idx < {width_bytes}U) return pos + (size_t)idx;\n"
                f"    pos += {width_bytes}U;\n"
                "  }\n"
                "  while (pos < len) {\n"
                "    uint8_t b = p[pos];\n"
                f"    if ({tail_cond}) return pos;\n"
                "    pos++;\n"
                "  }\n"
                "  return len;\n"
                "}\n"
            )
            patch_rel = f"span_index_{idx:02d}_{cand.name}.h"
            snapshot.check_candidate_macros(tc, span_c)
            (stage / patch_rel).write_text(span_c, encoding="utf-8")
            block_verified.append(
                {
                    "name": cand.name,
                    "width_bytes": width_bytes,
                    "proved_lengths": [width_bytes],
                    "lhs_origin": "original_function",
                    "lhs_binding": lhs_binding,
                    "full_length_verified": False,
                    "block_lhs_insns": lhs_blk.features.insn_count,
                    "block_rhs_insns": rhs_blk.features.insn_count,
                    "avx512_insns": rhs_blk.features.avx512_insns,
                    "proof_scope": "block_only",
                    "proof_verdict": (
                        f"BLOCK-ONLY (F* LRAT checked+replayed for original function at {width_bytes}B; "
                        "arbitrary-length equivalence is UNPROVED)"
                    ),
                    "bundle_dir": str(out_dir / b_rel) if out_dir else None,
                    "patch_file": str(out_dir / patch_rel) if out_dir else None,
                }
            )
            break

        verdict = "BLOCK-ONLY" if block_verified else "UNPROVED"
        result = {
            "schema": "popt-span-index-v2",
            "verdict": verdict,
            "full_length_verified": False,
            "proof_scope": "block_only",
            "guarantee_scope": "block_only",
            "lhs_origin": "original_function",
            "cpu": tc.cpu,
            "arch": tc.arch,
            "width_bytes": width_bytes,
            "source": str(src_resolved),
            "fn": fn_name,
            "hit_set_size": len(hit_set),
            "assurance": (
                make_assurance(
                    "certificate_checked",
                    f"fixed_width_{width_bytes}B_block_only",
                    [
                        "lhs_ir_mode=scalar_no_vectorize (original function compiled at fixed width W with -fno-vectorize -fno-slp-vectorize)",
                        f"footprint=window (initialized {width_bytes}B read window)",
                        f"UNPROVED: arbitrary-length equivalence beyond {width_bytes}B is NOT proved",
                    ],
                )
                if block_verified
                else None
            ),
            "assumption_notice": (
                f"BLOCK-ONLY: F* LRAT proved original function at fixed length {width_bytes}B only; "
                "arbitrary-length equivalence is UNPROVED."
                if block_verified
                else f"UNPROVED: no {width_bytes}B block-level equivalence was proved against original function."
            ),
            "verified_candidates": [],
            "block_verified_candidates": block_verified,
            "verifier_errors": verifier_errors,
        }
        if prove_composition:
            induction = prove_composable_span_induction(hit_set, "first", width_bytes, tc, stage, tc.cpu)
            induction["bundles"] = {
                key: str(out_dir / Path(path).relative_to(stage)) if out_dir else None
                for key, path in induction["bundles"].items()
            }
            result["composable_induction"] = induction
        if out_dir is None:
            snapshot.check()
        else:
            (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            _publish_directory(stage, out_dir, force, snapshot.check)
        return result


def suggest_span_transform(
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    *,
    width_bytes: int = 16,
    out_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    force: bool = False,
) -> dict:
    """Synthesize arbitrary-length `void fn(const uint8_t *restrict in, uint8_t *restrict out, size_t len)` transform."""
    from .cegis_plug import _check_no_symlinks_in_path, _run_bounded
    from .outbuf_opt import classify_byte_transform, _suggest_transform

    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    validate_c_identifier(fn_name, "fn_name")
    src_resolved = source_path.resolve()
    if out_dir is not None:
        _check_no_symlinks_in_path(out_dir)
        out_dir = validate_safe_out_dir(out_dir, [source_path, *(include_dirs or [])])
        _check_directory(out_dir)
        if out_dir.exists() and not force:
            raise FileExistsError(f"output directory already exists (use --force): {out_dir}")

    probe_c = (
        "#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n"
        + _transform_guard(fn_name)
        + "int main(void) {\n"
        "  for (unsigned x = 0; x < 256U; x++) {\n"
        "    uint8_t inb = (uint8_t)x, outb = 0;\n"
        f"    {fn_name}(&inb, &outb, 1U);\n"
        '    printf("%u\\n", (unsigned)outb);\n'
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="popt-span-xf-") as tmp_str:
        tmp = Path(tmp_str)
        snapshot = _CSource(src_resolved, tmp, tc, include_dirs, out_dir,
                            compilers=[tc.clang_host_flags() + ["-std=gnu11"], tc.clang_host_flags(), tc.clang_base_flags()])
        inc_flags = snapshot.flags
        (tmp / "probe.c").write_text(probe_c, encoding="utf-8")
        probe_flags = tc.clang_host_flags() + ["-std=gnu11", *inc_flags, "-include", str(snapshot.path)]
        check_direct_target(probe_flags, str(tmp / "probe.c"), "main", fn_name, probe=True)
        r_cc = _run_bounded(
            probe_flags + [str(tmp / "probe.c"), "-o", str(tmp / "probe")],
            timeout=20,
        )
        if r_cc.timed_out or r_cc.returncode != 0:
            raise RuntimeError(_format_probe_compile_error(r_cc.stderr or r_cc.stdout, fn_name, "span-transform probe"))
        r_run = _run_bounded([str(tmp / "probe")], timeout=10)
        if r_run.timed_out or r_run.returncode != 0:
            raise RuntimeError(f"span-transform probe failed (rc={r_run.returncode})")
        table = [int(x) for x in r_run.stdout.strip().splitlines()]
        spec = classify_byte_transform(table)
        if spec is None:
            return {
                "schema": "popt-span-transform-v2",
                "verdict": "UNPROVED",
                "full_length_verified": False,
                "proof_scope": "block_only",
                "guarantee_scope": "block_only",
                "lhs_origin": "original_function",
                "fn": fn_name,
                "width_bytes": width_bytes,
                "verified_candidates": [],
                "block_verified_candidates": [],
            }

        # Multi-length & position-independence check on original function (rejects index- or length-dependent transforms)
        tbl_lit = ", ".join(f"{x}U" for x in table)
        cons_xf = (
            "#include <stddef.h>\n#include <stdint.h>\n"
            + _transform_guard(fn_name)
            + f"static const uint8_t REF_T[256] = {{{tbl_lit}}};\n"
            + "int main(void) {\n"
            f"  size_t lens[] = {{1, 2, 17, {width_bytes}, {width_bytes + 1}, {2 * width_bytes + 1}}};\n"
            f"  uint8_t inb[{2 * width_bytes + 16}], outb[{2 * width_bytes + 16}];\n"
            "  for (size_t li = 0; li < sizeof(lens)/sizeof(lens[0]); li++) {\n"
            "    size_t L = lens[li];\n"
            "    for (size_t i = 0; i < L; i++) inb[i] = (uint8_t)((i * 37U + li * 13U) & 0xFFU);\n"
            f"    {fn_name}(inb, outb, L);\n"
            "    for (size_t i = 0; i < L; i++) if (outb[i] != REF_T[inb[i]]) return 12;\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
        )
        (tmp / "cons_xf.c").write_text(cons_xf, encoding="utf-8")
        check_direct_target(probe_flags, str(tmp / "cons_xf.c"), "main", fn_name, probe=True)
        r_xc = _run_bounded(
            probe_flags + [str(tmp / "cons_xf.c"), "-o", str(tmp / "cons_xf")],
            timeout=20,
        )
        if r_xc.timed_out or r_xc.returncode != 0:
            raise ValueError(
                _format_probe_compile_error(r_xc.stderr or r_xc.stdout, fn_name, "span-transform consistency probe")
            )
        r_xr = _run_bounded([str(tmp / "cons_xf")], timeout=10)
        if r_xr.timed_out or r_xr.returncode != 0:
            raise ValueError(
                f"source transform {fn_name!r} is position- or length-dependent (failed multi-length separability check)"
            )

        blk_h = tmp / "blk_wrap.h"
        blk_h.write_text(
            _transform_guard(fn_name)
            + f"static inline void _popt_blk_xform(const uint8_t *in, uint8_t *out) {{ {fn_name}(in, out, {width_bytes}U); }}\n",
            encoding="utf-8",
        )
        stage = tmp / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        blk_out = stage / "block_proof"
        blk_res = _suggest_transform(
            blk_h, "_popt_blk_xform", width_bytes, tc, adapter_target=fn_name,
            snapshot=snapshot, original_source=snapshot.path, include_dirs=include_dirs, out_dir=blk_out, force=True,
        )

        block_verified: list[dict] = []
        for idx, cand in enumerate(blk_res.get("verified_candidates", [])):
            cand_code = str(cand["c_code"])
            span_c = (
                "#include <stddef.h>\n#include <stdint.h>\n"
                + _transform_guard(fn_name)
                + f"{cand_code}\n"
                f"/* Contract: disjoint restrict in/out buffers of `len` bytes; out must be 16-byte aligned */\n"
                f"static inline void pulse_opt_span_transform(const uint8_t *restrict in, uint8_t *restrict out, size_t len) {{\n"
                "  size_t pos = 0U;\n"
                f"  while (len - pos >= {width_bytes}U) {{\n"
                "    pulse_opt_cand(in + pos, out + pos);\n"
                f"    pos += {width_bytes}U;\n"
                "  }\n"
                "  if (pos < len) {\n"
                f"    {fn_name}(in + pos, out + pos, len - pos);\n"
                "  }\n"
                "}\n"
            )
            # A-5: Machine-check 2-block separability T(x ++ y) == T(x) ++ T(y) via F* LRAT when 2*W <= 64
            sep_proved = False
            sep_verdict = "skipped(2*W > 64)"
            if 2 * width_bytes <= 64:
                two_w = 2 * width_bytes
                lhs_2w_c = tmp / f"lhs_2w_{idx}.c"
                rhs_2w_c = tmp / f"rhs_2w_{idx}.c"
                lhs_2w_ll = tmp / f"lhs_2w_{idx}.ll"
                rhs_2w_ll = tmp / f"rhs_2w_{idx}.ll"
                lhs_2w_c.write_text(
                    _transform_guard(fn_name)
                    + f"void pulse_opt_sep(const uint8_t *restrict in, uint8_t *restrict out) {{ {fn_name}(in, out, {two_w}U); }}\n",
                    encoding="utf-8",
                )
                rhs_2w_c.write_text(
                    _span_wrapper_guard()
                    + f"{cand_code}\n"
                    f"void pulse_opt_sep(const uint8_t *restrict in, uint8_t *restrict out) {{\n"
                    f"  pulse_opt_cand(in, out);\n"
                    f"  pulse_opt_cand(in + {width_bytes}U, out + {width_bytes}U);\n"
                    f"}}\n",
                    encoding="utf-8",
                )
                cc_flags = tc.clang_base_flags() + ["-fno-vectorize", "-fno-slp-vectorize", "-S", "-emit-llvm"]
                lhs_flags = cc_flags + [*inc_flags, "-include", str(snapshot.path)]
                check_direct_target(lhs_flags, str(lhs_2w_c), "pulse_opt_sep", fn_name)
                c_a = _run_bounded(lhs_flags + [str(lhs_2w_c), "-o", str(lhs_2w_ll)], timeout=20)
                c_b = _run_bounded(cc_flags + inc_flags + [str(rhs_2w_c), "-o", str(rhs_2w_ll)], timeout=20)
                if c_a.returncode == 0 and c_b.returncode == 0:
                    sep_bundle = stage / f"sep_2block_{idx:02d}_{cand['name']}"
                    b_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
                    p_sep = _run_bounded(
                        [
                            sys.executable,
                            str(b_tool),
                            "--root",
                            str(tc.pulse_equiv_root),
                            "prove-pair",
                            "--a",
                            str(lhs_2w_ll),
                            "pulse_opt_sep",
                            "--b",
                            str(rhs_2w_ll),
                            "pulse_opt_sep",
                            "--bytes",
                            str(two_w),
                            "--out-param",
                            "1",
                            "--out-bytes",
                            str(two_w),
                            "--out-init",
                            "poison",
                            "--fuel",
                            str(max(128, two_w * 4)),
                            "--emit-bundle",
                            str(sep_bundle),
                        ],
                        timeout=45,
                    )
                    if (not p_sep.timed_out) and p_sep.returncode == 0 and "verdict: Equal (checked)" in p_sep.stdout:
                        import os as _os
                        env_ns = dict(_os.environ)
                        env_ns["PATH"] = "/usr/bin:/bin"
                        r_sep = _run_bounded(
                            [sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(sep_bundle)],
                            timeout=20,
                            env=env_ns,
                        )
                        if (not r_sep.timed_out) and r_sep.returncode == 0 and "verdict: Equal (replayed)" in r_sep.stdout:
                            from .assurance import verify_original_lhs_binding

                            _check_proof_bundle(sep_bundle, lhs_2w_ll, rhs_2w_ll, "pulse_opt_sep",
                                                "pulse_opt_sep", two_w, "none", 1, two_w, "poison")
                            verify_original_lhs_binding(
                                sep_bundle, lhs_2w_ll, role="a", fn_name=fn_name, source_path=snapshot.frozen
                            )
                            sep_proved = True
                            sep_verdict = f"Equal (checked+replayed, {two_w}B 2-block separability)"
                        else:
                            shutil.rmtree(sep_bundle, ignore_errors=True)
                            sep_verdict = "replay_failed"
                    elif "verdict: NotEqual" in (p_sep.stdout + "\n" + p_sep.stderr):
                        # A counterexample refutes separability for every candidate of this width.
                        shutil.rmtree(sep_bundle, ignore_errors=True)
                        break
                    else:
                        shutil.rmtree(sep_bundle, ignore_errors=True)
                        sep_verdict = "not_proved"

            # Only emit patch AFTER 2-block separability check passes (prevents leaking rejected patches).
            patch_rel = f"span_transform_{idx:02d}_{cand['name']}.h"
            snapshot.check_candidate_macros(tc, span_c)
            (stage / patch_rel).write_text(span_c, encoding="utf-8")
            proved_lengths = [width_bytes, 2 * width_bytes] if sep_proved else [width_bytes]
            block_verified.append(
                {
                    "name": cand["name"],
                    "transform_kind": spec.kind,
                    "width_bytes": width_bytes,
                    "proved_lengths": proved_lengths,
                    "lhs_origin": "original_function",
                    "lhs_binding": cand.get("lhs_binding"),
                    "full_length_verified": False,
                    "block_proof_verdict": cand["proof_verdict"],
                    "separability_2block_proved": sep_proved,
                    "separability_2block_verdict": sep_verdict,
                    "bundle_dir": str(out_dir / "block_proof" / Path(cand["bundle_dir"]).name) if (out_dir and cand.get("bundle_dir")) else None,
                    "patch_file": str(out_dir / patch_rel) if out_dir else None,
                }
            )
            break

        if not block_verified and blk_out.exists():
            shutil.rmtree(blk_out, ignore_errors=True)
        any_sep = any(v.get("separability_2block_proved") for v in block_verified)
        verdict = "BLOCK-ONLY" if block_verified else "UNPROVED"
        if not block_verified:
            xf_notice = f"UNPROVED: no {width_bytes}B block-level transform equivalence was proved."
        elif any_sep:
            xf_notice = (
                f"BLOCK-ONLY: fixed-width ({width_bytes}B) and 2-block ({2*width_bytes}B) separability are F* LRAT proved; "
                "arbitrary-length equivalence is UNPROVED (assumes general separability, disjoint restrict, and 16B-aligned out)."
            )
        else:
            xf_notice = (
                f"BLOCK-ONLY: F* LRAT proof covers {width_bytes}-byte chunks only; "
                "arbitrary-length equivalence is UNPROVED (assumes separability, disjoint restrict, and 16B-aligned out)."
            )
        result = {
            "schema": "popt-span-transform-v2",
            "verdict": verdict,
            "full_length_verified": False,
            "guarantee_scope": "block_only",
            "lhs_origin": "original_function",
            "cpu": tc.cpu,
            "arch": tc.arch,
            "width_bytes": width_bytes,
            "source": str(src_resolved),
            "fn": fn_name,
            "transform_kind": spec.kind,
            "proof_scope": "block_and_2block_separability_fstar_lrat" if any_sep else "block_only",
            "assurance": (
                make_assurance(
                    "certificate_checked",
                    f"fixed_width_{width_bytes}B_and_{2*width_bytes}B_block_only" if any_sep else f"fixed_width_{width_bytes}B_block_only",
                    [
                        "disjoint restrict in/out buffers",
                        "16-byte aligned out buffer",
                        "arbitrary-length tail delegates to original function",
                        f"UNPROVED: arbitrary-length separability beyond {2*width_bytes if any_sep else width_bytes}B is NOT proved",
                    ],
                )
                if block_verified
                else None
            ),
            "assumption_notice": xf_notice,
            "verified_candidates": [],
            "block_verified_candidates": block_verified,
        }
        if out_dir is None:
            snapshot.check()
        else:
            (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            _publish_directory(stage, out_dir, force, snapshot.check)
        return result


def suggest_span_count(
    source_path: Path,
    fn_name: str,
    width_bytes: int,
    tc: Toolchain,
    *,
    include_dirs: list[Path] | None = None,
    out_dir: Path | None = None,
    prove_composition: bool = False,
    force: bool = False,
    max_verify: int = 2,
    assume_additive: bool = False,
) -> dict:
    """Synthesize arbitrary-length byte-class counting loop (`size_t fn(const uint8_t *p, size_t len)`)
    with F* LRAT block equivalence + 2-block additivity proof (`count(x++y) == count(x) + count(y)`)."""
    from .assurance import make_assurance
    from .cegis_plug import _run_bounded

    if prove_composition and width_bytes not in (16, 32):
        raise ValueError("composition proofs require width_bytes 16 or 32")
    if width_bytes not in (16, 32):
        raise ValueError(f"suggest-span-count supports width_bytes 16 or 32, got {width_bytes}")
    validate_c_identifier(fn_name, "fn_name")
    src_resolved = source_path.resolve()
    if out_dir is not None:
        out_dir = validate_safe_out_dir(out_dir, [source_path, *(include_dirs or [])])
        _check_directory(out_dir)
    if not src_resolved.is_file():
        raise FileNotFoundError(f"source file not found: {src_resolved}")
    b_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not b_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {b_tool}")


    with tempfile.TemporaryDirectory(prefix="popt-span-cnt-") as tmp_str:
        tmp = Path(tmp_str)
        snapshot = _CSource(src_resolved, tmp, tc, include_dirs, out_dir,
                            compilers=[tc.clang_host_flags() + ["-std=gnu11"], tc.clang_base_flags(), tc.clang_base_flags() + ["-std=gnu11"]])
        inc_flags = snapshot.flags
        # 1. Probe len=0 and all 256 1-byte inputs to extract hit_set
        probe_c = (
            "#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n"
            + _span_size_guard(fn_name)
            + "int main(void) {\n"
            "  uint8_t b = 0;\n"
            f"  printf(\"%zu\\n\", (size_t){fn_name}(&b, 0U));\n"
            "  for (unsigned x = 0; x < 256U; x++) {\n"
            "    b = (uint8_t)x;\n"
            f"    printf(\"%zu\\n\", (size_t){fn_name}(&b, 1U));\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
        )
        p_c = tmp / "probe.c"
        p_bin = tmp / "probe"
        p_c.write_text(probe_c, encoding="utf-8")
        probe_flags = tc.clang_host_flags() + ["-std=gnu11", *inc_flags, "-include", str(snapshot.path)]
        check_direct_target(probe_flags, str(p_c), "main", fn_name, probe=True)
        c_res = _run_bounded(
            probe_flags + [str(p_c), "-o", str(p_bin)],
            timeout=20,
        )
        if c_res.returncode != 0:
            raise ValueError(_format_probe_compile_error(c_res.stderr or c_res.stdout, fn_name, "span-count probe"))
        r_res = _run_bounded([str(p_bin)], timeout=10)
        if r_res.returncode != 0:
            raise ValueError(f"span-count probe failed for {fn_name}: {r_res.stderr.strip()[:200]}")
        vals = [int(x) for x in r_res.stdout.strip().splitlines()]
        if len(vals) != 257 or vals[0] != 0 or not (set(vals[1:]) <= {0, 1}):
            raise ValueError(
                f"{fn_name}: suggest-span-count requires `fn(p, 0) == 0` and 1-byte outputs in {{0, 1}} "
                f"(got empty={vals[0] if vals else None}, 1B_set={sorted(set(vals[1:]))[:6]})"
            )
        hit_set = {b for b, v in enumerate(vals[1:]) if v == 1}
        raw_cands = synthesize_candidates(
            "count_match", hit_set, fn_name="pulse_opt_cand", arch=tc.arch, cpu=tc.cpu, width_bytes=width_bytes
        )

        stage = tmp / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        verified: list[dict] = []
        verifier_errors: list[dict] = []

        import os as _os
        env_ns = dict(_os.environ)
        env_ns["PATH"] = "/usr/bin:/bin"

        two_w = 2 * width_bytes
        lhs_w_c = tmp / "lhs_w.c"
        lhs_2w_c = tmp / "lhs_2w.c"
        lhs_w_ll = tmp / "lhs_w.ll"
        lhs_2w_ll = tmp / "lhs_2w.ll"
        lhs_w_c.write_text(
            _span_size_guard(fn_name)
            + f"size_t pulse_opt_cnt(const uint8_t *p) {{ return {fn_name}(p, {width_bytes}U); }}\n",
            encoding="utf-8",
        )
        lhs_2w_c.write_text(
            _span_size_guard(fn_name)
            + f"size_t pulse_opt_cnt2(const uint8_t *p) {{ return {fn_name}(p, {two_w}U); }}\n",
            encoding="utf-8",
        )
        lhs_cc = tc.clang_base_flags() + ["-fno-vectorize", "-fno-slp-vectorize", *inc_flags, "-include", str(snapshot.path), "-S", "-emit-llvm"]
        check_direct_target(lhs_cc, str(lhs_w_c), "pulse_opt_cnt", fn_name)
        check_direct_target(lhs_cc, str(lhs_2w_c), "pulse_opt_cnt2", fn_name)
        if _run_bounded(lhs_cc + [str(lhs_w_c), "-o", str(lhs_w_ll)], timeout=20).returncode != 0:
            raise ValueError(f"failed to emit {width_bytes}B LLVM IR for {fn_name}")
        if _run_bounded(lhs_cc + [str(lhs_2w_c), "-o", str(lhs_2w_ll)], timeout=20).returncode != 0:
            raise ValueError(f"failed to emit {two_w}B LLVM IR for {fn_name}")

        for idx, cand in enumerate(raw_cands):
            if len(verified) >= max_verify:
                break
            rhs_w_c = tmp / f"rhs_w_{idx}.c"
            rhs_2w_c = tmp / f"rhs_2w_{idx}.c"
            rhs_w_ll = tmp / f"rhs_w_{idx}.ll"
            rhs_2w_ll = tmp / f"rhs_2w_{idx}.ll"
            rhs_w_c.write_text(
                f"#include <stddef.h>\n{_span_wrapper_guard()}{cand.c_code}\nsize_t pulse_opt_cnt(const uint8_t *p) {{ return (size_t)pulse_opt_cand(p); }}\n",
                encoding="utf-8",
            )
            rhs_2w_c.write_text(
                f"#include <stddef.h>\n{_span_wrapper_guard()}{cand.c_code}\n"
                f"size_t pulse_opt_cnt2(const uint8_t *p) {{ return (size_t)pulse_opt_cand(p) + (size_t)pulse_opt_cand(p + {width_bytes}U); }}\n",
                encoding="utf-8",
            )
            rhs_cc = tc.clang_base_flags() + ["-S", "-emit-llvm"]
            if _run_bounded(rhs_cc + [str(rhs_w_c), "-o", str(rhs_w_ll)], timeout=20).returncode != 0:
                continue
            if _run_bounded(rhs_cc + [str(rhs_2w_c), "-o", str(rhs_2w_ll)], timeout=20).returncode != 0:
                continue

            blk_bundle = stage / f"block_{idx:02d}_{cand.name}"
            p_blk = _run_bounded(
                [
                    sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root),
                    "prove-pair", "--a", str(lhs_w_ll), "pulse_opt_cnt", "--b", str(rhs_w_ll), "pulse_opt_cnt",
                    "--bytes", str(width_bytes), "--fuel", str(max(256, width_bytes * 8)),
                    "--emit-bundle", str(blk_bundle),
                ],
                timeout=45,
            )
            if p_blk.returncode != 0 or "verdict: Equal (checked)" not in p_blk.stdout:
                verifier_errors.append({"candidate": cand.name, "stage": "block_prove", "detail": (p_blk.stderr or p_blk.stdout).strip()[-160:]})
                continue
            r_blk = _run_bounded(
                [sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(blk_bundle)],
                timeout=20, env=env_ns,
            )
            if r_blk.returncode != 0 or "verdict: Equal (replayed)" not in r_blk.stdout:
                verifier_errors.append({"candidate": cand.name, "stage": "block_replay", "detail": "replay failed"})
                continue

            add_bundle = stage / f"add2_{idx:02d}_{cand.name}"
            p_add = _run_bounded(
                [
                    sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root),
                    "prove-pair", "--a", str(lhs_2w_ll), "pulse_opt_cnt2", "--b", str(rhs_2w_ll), "pulse_opt_cnt2",
                    "--bytes", str(two_w), "--fuel", str(max(512, two_w * 12)),
                    "--emit-bundle", str(add_bundle),
                ],
                timeout=60,
            )
            add_proved = False
            add_verdict = "not_proved"
            if (not p_add.timed_out) and p_add.returncode == 0 and "verdict: Equal (checked)" in p_add.stdout:
                r_add = _run_bounded(
                    [sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(add_bundle)],
                    timeout=20, env=env_ns,
                )
                if (not r_add.timed_out) and r_add.returncode == 0 and "verdict: Equal (replayed)" in r_add.stdout:
                    add_proved = True
                    add_verdict = f"Equal (checked+replayed, {two_w}B 2-block additivity)"
            if not add_proved:
                shutil.rmtree(blk_bundle, ignore_errors=True)
                shutil.rmtree(add_bundle, ignore_errors=True)
                verifier_errors.append(
                    {
                        "candidate": cand.name,
                        "stage": "additivity_2block",
                        "detail": (p_add.stderr or p_add.stdout).strip()[-160:] or "2-block additivity proof/replay failed",
                    }
                )
                if "verdict: NotEqual" in (p_add.stdout + "\n" + p_add.stderr):
                    for patch in stage.glob("span_count_*.h"):
                        patch.unlink()
                    verified.clear()
                    break
                continue

            span_c = (
                "#include <stddef.h>\n#include <stdint.h>\n"
                + _span_size_guard(fn_name)
                + f"{cand.c_code}\n"
                f"/* Arbitrary-length SIMD count loop ({width_bytes}B blocks + scalar tail) */\n"
                f"static inline size_t pulse_opt_span_count(const uint8_t *p, size_t len) {{\n"
                "  size_t pos = 0U;\n"
                "  size_t total = 0U;\n"
                f"  while (len - pos >= {width_bytes}U) {{\n"
                "    total += (size_t)pulse_opt_cand(p + pos);\n"
                f"    pos += {width_bytes}U;\n"
                "  }\n"
                "  if (pos < len) {\n"
                f"    total += (size_t){fn_name}(p + pos, len - pos);\n"
                "  }\n"
                "  return total;\n"
                "}\n"
            )
            import platform as _plat
            host_arch = "x86_64" if _plat.machine().lower() in ("x86_64", "amd64") else "aarch64"
            if tc.arch == host_arch:
                chk_c = tmp / f"chk_{idx}.c"
                chk_bin = tmp / f"chk_{idx}"
                chk_c.write_text(
                    f"{span_c}\n"
                    "int main(void) {\n"
                    f"  uint8_t buf[{two_w + 8}];\n"
                    f"  for (size_t i = 0; i < {two_w + 8}; i++) buf[i] = (uint8_t)((i * 37U + 11U) & 0xFFU);\n"
                    f"  for (size_t n = 0; n <= {two_w + 3}; n++) {{\n"
                    f"    if (pulse_opt_span_count(buf, n) != (size_t){fn_name}(buf, n)) return 3;\n"
                    "  }\n"
                    "  return 0;\n"
                    "}\n",
                    encoding="utf-8",
                )
                check_flags = tc.clang_base_flags() + ["-std=gnu11", *inc_flags, "-include", str(snapshot.path)]
                check_direct_target(check_flags, str(chk_c), "main", fn_name, probe=True)
                cc_chk = _run_bounded(
                    check_flags + [str(chk_c), "-o", str(chk_bin)],
                    timeout=20,
                )
                if cc_chk.returncode != 0 or _run_bounded([str(chk_bin)], timeout=10).returncode != 0:
                    shutil.rmtree(blk_bundle, ignore_errors=True)
                    shutil.rmtree(add_bundle, ignore_errors=True)
                    verifier_errors.append({"candidate": cand.name, "stage": "boundary_check", "detail": "concrete boundary check failed"})
                    continue

            from .assurance import verify_original_lhs_binding

            _check_proof_bundle(blk_bundle, lhs_w_ll, rhs_w_ll, "pulse_opt_cnt", "pulse_opt_cnt", width_bytes, "none")
            _check_proof_bundle(add_bundle, lhs_2w_ll, rhs_2w_ll, "pulse_opt_cnt2", "pulse_opt_cnt2", two_w, "none")
            lhs_binding = verify_original_lhs_binding(
                blk_bundle, lhs_w_ll, role="a", fn_name=fn_name, source_path=snapshot.frozen
            )
            if add_proved:
                verify_original_lhs_binding(
                    add_bundle, lhs_2w_ll, role="a", fn_name=fn_name, source_path=snapshot.frozen
                )

            patch_rel = f"span_count_{idx:02d}_{cand.name}.h"
            snapshot.check_candidate_macros(tc, span_c)
            (stage / patch_rel).write_text(span_c, encoding="utf-8")
            verified.append(
                {
                    "name": cand.name,
                    "width_bytes": width_bytes,
                    "proved_lengths": [width_bytes, two_w] if add_proved else [width_bytes],
                    "lhs_origin": "original_function",
                    "lhs_binding": lhs_binding,
                    "full_length_verified": False,
                    "block_proof_verdict": f"Equal (checked+replayed, {width_bytes}B block, lhs=-fno-vectorize)",
                    "additivity_2block_proved": add_proved,
                    "additivity_2block_verdict": add_verdict,
                    "c_code": span_c,
                    "bundle_dir": str(out_dir / blk_bundle.name) if out_dir else None,
                    "additivity_bundle_dir": str(out_dir / add_bundle.name) if (out_dir and add_proved) else None,
                    "patch_file": str(out_dir / patch_rel) if out_dir else None,
                }
            )

        any_add = any(v.get("additivity_2block_proved") for v in verified)
        verdict = "BLOCK-ONLY" if verified else "UNPROVED"
        guarantee_scope = "full_length_user_assumed" if assume_additive else "block_only"
        assumptions = [
            "lhs_ir_mode=scalar_no_vectorize (proved against -fno-vectorize -fno-slp-vectorize LHS IR)",
            "arbitrary-length tail delegates to original function",
        ]
        if assume_additive:
            assumptions.append(
                "USER-ASSERTED ASSUMPTION: arbitrary-length count additivity (count(x++y) == count(x) + count(y))"
            )
        else:
            assumptions.append(
                f"UNPROVED: arbitrary-length count additivity beyond {two_w if any_add else width_bytes}B "
                "(e.g. saturating counters can diverge on longer inputs; pass --assume-additive only if additivity is guaranteed)"
            )
        result = {
            "schema": "popt-span-count-v2",
            "verdict": verdict,
            "cpu": tc.cpu,
            "arch": tc.arch,
            "width_bytes": width_bytes,
            "source": str(src_resolved),
            "fn": fn_name,
            "hit_set_size": len(hit_set),
            "proof_scope": "block_and_2block_additivity_fstar_lrat" if any_add else "block_only",
            "guarantee_scope": guarantee_scope,
            "lhs_origin": "original_function",
            "full_length_verified": False,
            "assume_additive": assume_additive,
            "assurance": (
                make_assurance(
                    "certificate_checked",
                    (
                        f"arbitrary_length_under_user_assumed_additivity({width_bytes}B)"
                        if assume_additive
                        else (
                            f"fixed_width_{width_bytes}B_and_{two_w}B_block_only"
                            if any_add
                            else f"fixed_width_{width_bytes}B_block_only"
                        )
                    ),
                    assumptions,
                )
                if verified
                else None
            ),
            "assumption_notice": (
                f"UNPROVED: no {width_bytes}B block-level count equivalence was proved."
                if not verified
                else (
                    (
                        f"BLOCK-ONLY: fixed-width ({width_bytes}B) and 2-block additivity ({two_w}B) are F* LRAT proved over full size_t width; "
                        if any_add
                        else f"BLOCK-ONLY: fixed-width ({width_bytes}B) block is F* LRAT proved over full size_t width; "
                    )
                    + (
                        "full-length loop relies on USER-ASSERTED arbitrary-length additivity (--assume-additive)."
                        if assume_additive
                        else "arbitrary-length additivity is UNPROVED (saturating/non-additive counters are not ruled out)."
                    )
                )
            ),
            "verified_candidates": [],
            "block_verified_candidates": verified,
            "verifier_errors": verifier_errors,
        }
        if prove_composition:
            induction = prove_composable_span_induction(hit_set, "count", width_bytes, tc, stage, tc.cpu)
            induction["bundles"] = {
                key: str(out_dir / Path(path).relative_to(stage)) if out_dir else None
                for key, path in induction["bundles"].items()
            }
            result["composable_induction"] = induction
        if out_dir is None:
            snapshot.check()
        else:
            (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            _publish_directory(stage, out_dir, force, snapshot.check)
        return result


def _prove_generated_pair(tc, lhs, rhs, symbol, n, bundle, *, output=False, deadline=None):
    """Compile fixed-window specializations and bind both IR files and output contract."""
    from .cegis_plug import _run_bounded
    from .codec_opt import _stage_timeout

    tool = [sys.executable, str(tc.pulse_equiv_root / "tools/pequiv-bundle.py"),
            "--root", str(tc.pulse_equiv_root)]
    extra = ["--out-param", "1", "--out-bytes", str(n), "--out-init", "poison"] if output else []
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a.ll", Path(tmp) / "b.ll"
        for path, src in ((a, lhs), (b, rhs)):
            flags = ["-fno-vectorize"] if path == a else []
            subprocess.run(tc.clang_base_flags() + flags + [
                "-fno-slp-vectorize", "-mllvm", "-inline-threshold=10000",
                "-S", "-emit-llvm", "-x", "c", "-", "-o", str(path)],
                input=src, text=True, check=True, timeout=_stage_timeout(deadline, 30))
        proof = _run_bounded(tool + ["prove-pair", "--a", str(a), symbol, "--b", str(b), symbol,
                                    "--bytes", str(n), "--fuel", str(max(1024, n * 32)),
                                    "--footprint", "none", *extra, "--emit-bundle", str(bundle)], env=prove_subprocess_env(),
                             timeout=_stage_timeout(deadline, 90))
        if proof.timed_out or proof.returncode or "verdict: Equal (checked)" not in proof.stdout:
            return False, (proof.stdout + proof.stderr)[-800:] or "proof failed"
        replay = _run_bounded(tool + ["replay-pair", "--bundle", str(bundle)],
                              env=dict(os.environ, PATH="/usr/bin:/bin"), timeout=_stage_timeout(deadline, 45))
        if replay.timed_out or replay.returncode or "verdict: Equal (replayed)" not in replay.stdout:
            return False, "replay failed"
        contract = dict(out_param=1, out_bytes=n, out_init="poison") if output else {}
        _check_proof_bundle(bundle, a, b, symbol, symbol, n, "none", **contract)
        return True, "Equal (checked+replayed)"


def _boundary_oracle(tc, code, lengths, hits, check):
    import ctypes

    hit = bytes([min(hits, default=0)])
    miss = bytes([min(set(range(256)) - hits, default=0)])
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "scan.so"
        subprocess.run(tc.clang_host_flags() + ["-shared", "-fPIC", "-x", "c", "-", "-o", str(lib)],
                       input=code, text=True, check=True, timeout=30)
        scan = ctypes.CDLL(str(lib)).scan
        passed = []
        for n in lengths:
            samples = [miss*n, hit*n, ((hit+miss)*n)[:n]]
            samples.extend(miss*i + hit + miss*(n-i-1) for i in range(n))
            samples.extend(hit*i + miss + hit*(n-i-1) for i in range(n))
            if all(check(scan, p) for p in samples):
                passed.append(n)
        return passed


def prove_composable_span_induction(hit_set: set[int], reduction: str, width_bytes: int,
                                    tc: Toolchain, out_dir: Path, cpu: str = "apple-m5") -> dict:
    """Check generated scan lemmas only. No induction hypothesis about user source."""
    import ctypes
    from .hybrid_opt import _reference, synthesize_overlap_tail_c

    if reduction not in ("first", "count"):
        raise ValueError("expected first or count")
    w = width_bytes
    code = synthesize_overlap_tail_c(hit_set, reduction, w, cpu, "scan")
    if hit_set == set(range(128, 256)):
        # Reuse the lane mask to avoid LLVM 22's unsupported range on vector umax.
        code = code.replace("scan_any(h0)", "scan_mask(h0)")
    ref = _reference(hit_set, reduction)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=out_dir, prefix="span-"))
    bundles, verdicts, ok = {}, {}, {}
    for key, n in (("base", w), ("composition", 2*w), ("tail", w+1)):
        body = f"return scan(p, {n});"
        if key == "composition":
            combine = f"x < {w} ? x : {w} + y" if reduction == "first" else "x + y"
            body = f"size_t x = scan(p, {w}), y = scan(p + {w}, {w}); return {combine};"
        sig = "size_t target(const uint8_t *p)"
        lhs = ref + f"{sig} {{ return reference(p, {n}); }}"
        rhs = code + f"{sig} {{ {body} }}"
        bundle = root / key
        ok[key], verdicts[key] = _prove_generated_pair(tc, lhs, rhs, "target", n, bundle)
        if ok[key]:
            bundles[key] = str(bundle)

    def check(scan, p):
        scan.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        scan.restype = ctypes.c_size_t
        indices = [i for i, b in enumerate(p) if b in hit_set]
        expected = len(indices) if reduction == "count" else next(iter(indices), len(p))
        return scan(p, len(p)) == expected

    lengths = sorted({0, 1, w-1, w, w+1, 2*w-1, 2*w, 2*w+1, 40, 2*w+8})
    passed = _boundary_oracle(tc, code, lengths, hit_set, check)
    return dict(schema="popt-composable-span-v1", reduction=reduction, width_bytes=w,
                proof_scope="fixed_width_composition_and_oracle_only", full_length_verified=False,
                composition_lemmas_verified=all(ok.values()) and passed == lengths,
                base_verified=ok["base"], composition_verified=ok["composition"],
                tail_verified=ok["tail"] and passed == lengths, bundles=bundles,
                oracle_lengths_verified=passed, verdicts=verdicts, c_code=code)
