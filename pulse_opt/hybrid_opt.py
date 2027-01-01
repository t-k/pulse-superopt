"""Generate bounded byte scans and verify individual fixed-length specializations."""
from __future__ import annotations

import ctypes
import math
import subprocess
import tempfile
from pathlib import Path

from .bench import DRIVER_TEMPLATE, _analyze_tsv
from .build_driver import _ProofInput, _prove_and_stage_candidate
from .g1_synth import _decompose_cmp_terms, _neon_shrn_mask16_lines, _neon_term_expr, _x86_term_expr
from .ir_pipeline import validate_c_identifier


def _validate(hits, op, width, cpu, name):
    if not isinstance(hits, set) or any(type(b) is not int or not 0 <= b <= 255 for b in hits):
        raise ValueError("expected a set of bytes")
    if op not in ("any", "count", "first") or type(width) is not int or width not in (16, 32):
        raise ValueError("expected any/first/count and width 16/32")
    if not isinstance(cpu, str) or not cpu.strip() or not isinstance(name, str):
        raise ValueError("invalid cpu or name")
    validate_c_identifier(name, "fn_name")


def _scalar(hits, op):
    pred = " || ".join(f"p[i] == {b}U" for b in sorted(hits)) or "0"
    action = {"any": "return 1U;", "first": "return i;", "count": "++total;"}[op]
    result = {"any": "0U", "first": "n", "count": "total"}[op]
    init = "size_t total = 0;" if op == "count" else ""
    return f"""{init}
    for (size_t i = 0; i < n; ++i)
      if ({pred}) {{ {action} }}
    return {result};"""


def _short_scan(hits, op):
    if hits != set(range(128, 256)) or op != "any":
        return _scalar(hits, op)
    # The G1 MSB predicate needs neither byte ordering nor alignment assumptions.
    return """size_t i = 0;
    for (; n - i >= 8; i += 8) {
      uint64_t word;
      __builtin_memcpy(&word, p + i, 8);
      if (word & 0x8080808080808080ULL) return 1U;
    }
    for (; i < n; ++i) if (p[i] >= 128U) return 1U;
    return 0U;"""


def _blocks(hits, name):
    terms = _decompose_cmp_terms(hits)
    neon = " | ".join(_neon_term_expr(*t) for t in terms)
    sse = " | ".join(_x86_term_expr(*t) for t in terms)
    constant = 255 if hits else 0
    extract = "\n".join(_neon_shrn_mask16_lines("h", "bits"))
    pred = " || ".join(f"p[i] == {b}U" for b in sorted(hits)) or "0"
    return f"""
#include <stdint.h>
#include <stddef.h>
#if defined(__ARM_NEON) && !defined(__ARM_BIG_ENDIAN)
#include <arm_neon.h>
typedef uint8x16_t {name}_vec;
static inline {name}_vec {name}_load(const uint8_t *p) {{
  uint8x16_t v = vld1q_u8(p);
  return {neon or f'vdupq_n_u8({constant})'};
}}
static inline uint32_t {name}_mask({name}_vec h) {{
{extract}
  return (uint32_t)bits;
}}
#elif defined(__SSE2__)
#include <emmintrin.h>
typedef __m128i {name}_vec;
static inline {name}_vec {name}_load(const uint8_t *p) {{
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  return {sse or f'_mm_set1_epi8((char){constant})'};
}}
static inline uint32_t {name}_mask({name}_vec h) {{ return (uint32_t)_mm_movemask_epi8(h); }}
#else
typedef uint32_t {name}_vec;
static inline uint32_t {name}_load(const uint8_t *p) {{
  uint32_t bits = 0;
  for (unsigned i = 0; i < 16; ++i) bits |= (uint32_t)({pred}) << i;
  return bits;
}}
static inline uint32_t {name}_mask(uint32_t h) {{ return h; }}
#endif
static inline uint32_t {name}_any({name}_vec h) {{
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_BIG_ENDIAN)
  return vmaxvq_u8(h) != 0;
#else
  return {name}_mask(h) != 0;
#endif
}}
"""


def _wide_mask(hits, name):
    terms = _decompose_cmp_terms(hits)
    avx = " | ".join(_x86_term_expr(*t, prefix="_mm256") for t in terms)
    if not avx:
        avx = "_mm256_set1_epi8((char)255)" if hits else "_mm256_setzero_si256()"
    return f"""
#if defined(__AVX2__)
#include <immintrin.h>
#endif
static inline uint32_t {name}_wide(const uint8_t *p) {{
#if defined(__AVX2__)
  __m256i v = _mm256_loadu_si256((const __m256i *)p);
  return (uint32_t)_mm256_movemask_epi8({avx});
#else
  return {name}_mask({name}_load(p)) | ({name}_mask({name}_load(p + 16)) << 16);
#endif
}}
"""


def _chunk(name, op, k, threshold):
    chunk = 16*k
    lines = [f"  if (n >= {threshold}ULL) {{", f"    while (n - pos >= {chunk}U) {{"]
    for i in range(k):
        lines.append(f"      {name}_vec h{i} = {name}_load(p + pos + {16*i}U);")
    if op == "count":
        for i in range(k):
            lines.append(f"      c{i} += __builtin_popcount({name}_mask(h{i}));")
    else:
        union = " | ".join(f"h{i}" for i in range(k))
        lines.append(f"      if ({name}_any({union})) {{")
        if op == "any":
            lines.append("        return 1U;")
        else:
            for i in range(k):
                lines.append(f"        uint32_t m{i} = {name}_mask(h{i});")
                lines.append(f"        if (m{i}) return pos + {16*i}U + __builtin_ctz(m{i});")
        lines.append("      }")
    lines.extend([f"      pos += {chunk}U;", "    }", "  }"])
    return "\n".join(lines)


def _generate(hits, op, width, name, small, large, k):
    ret = "uint32_t" if op == "any" else "size_t"
    counters = [f"c{i}" for i in range(k)]
    init = " ".join(f"size_t {c} = 0;" for c in counters) if op == "count" else ""
    helpers = _blocks(hits, name)
    if width == 32:
        helpers += _wide_mask(hits, name)
        action = {"any": "if (m) return 1U;", "first": "if (m) return pos + __builtin_ctz(m);",
                  "count": "c0 += __builtin_popcount(m);"}[op]
        main = f"""  while (n - pos >= 32U) {{
    uint32_t m = {name}_wide(p + pos);
    {action}
    pos += 32U;
  }}"""
        mask = f"{name}_wide(p + (n - 32U))"
    else:
        main = _chunk(name, op, k, large) + "\n" if k > 1 else ""
        main += _chunk(name, op, 1, 16)
        mask = f"{name}_mask({name}_load(p + (n - 16U)))"
    # The low width-rem lanes of the last window have already been visited.
    tail = {"any": "if (tail_mask) return 1U;",
            "first": f"if (tail_mask) return n - {width}U + __builtin_ctz(tail_mask);",
            "count": f"""size_t rem = n - pos;
    tail_mask >>= ({width}U - rem);
    c0 += __builtin_popcount(tail_mask);"""}[op]
    result = {"any": "0U", "first": "n", "count": " + ".join(counters)}[op]
    return helpers + f"""
{ret} {name}(const uint8_t *p, size_t n) {{
  if (n < {small}ULL) {{
    {_short_scan(hits, op)}
  }}
  size_t pos = 0;
  {init}
{main}
  if (pos < n) {{
    uint32_t tail_mask = {mask};
    {tail}
  }}
  return {result};
}}
"""


def synthesize_overlap_tail_c(hit_set: set[int], reduction: str, width_bytes: int = 16,
                              cpu: str = "apple-m5", fn_name: str = "pulse_opt_overlap") -> str:
    _validate(hit_set, reduction, width_bytes, cpu, fn_name)
    return _generate(hit_set, reduction, width_bytes, fn_name, width_bytes, width_bytes, 1)


def synthesize_kway_candidates(hit_set: set[int], reduction: str, width_bytes: int = 16,
                               cpu: str = "apple-m5", ks: tuple[int, ...] = (1, 2, 4)) -> list[dict]:
    """K always counts 16-byte vectors, independently of the target register width."""
    _validate(hit_set, reduction, width_bytes, cpu, "kway")
    if not isinstance(ks, tuple) or not ks or any(type(k) is not int or k not in (1, 2, 4) for k in ks):
        raise ValueError("expected K in 1, 2, 4")
    rows = []
    for k in ks:
        name = f"kway_{k}x16_{reduction}"
        rows.append(dict(k=k, chunk_bytes=16*k, name=name,
                         c_code=_generate(hit_set, reduction, 16, name, 16, 16*k, k)))
    return rows


def synthesize_hybrid_dispatch_c(hit_set: set[int], reduction: str, t_small: int = 16,
                                 t_large: int = 64, k_large: int = 4, cpu: str = "apple-m5",
                                 fn_name: str = "pulse_opt_hybrid") -> str:
    _validate(hit_set, reduction, 16, cpu, fn_name)
    if (any(type(x) is not int for x in (t_small, t_large, k_large)) or k_large not in (1, 2, 4)
            or not 16 <= t_small <= t_large < 2**64 or t_large < k_large*16):
        raise ValueError("invalid hybrid thresholds or K")
    return _generate(hit_set, reduction, 16, fn_name, t_small, t_large, k_large)


def _reference(hits, op):
    ret = "uint32_t" if op == "any" else "size_t"
    return f"""#include <stdint.h>
#include <stddef.h>
{ret} reference(const uint8_t *p, size_t n) {{
    {_scalar(hits, op)}
}}
"""


def _lengths(lengths, minimum=0):
    try:
        values = tuple(lengths)
    except TypeError as exc:
        raise ValueError("expected an iterable of lengths") from exc
    if not values or any(type(n) is not int or not minimum <= n <= 2**24 for n in values):
        raise ValueError("expected nonempty lengths up to 16 MiB")
    return values


def _verify(hits, op, code, lengths, tc, out_dir):
    if tc is None or out_dir is None:
        raise ValueError("verification requires tc and out_dir")
    lengths = _lengths(lengths)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=out_dir, prefix="scan-")).resolve()
    ref = _reference(hits, op)
    lib = root / "oracle.so"
    subprocess.run(tc.clang_host_flags() + ["-shared", "-fPIC", "-x", "c", "-", "-o", str(lib)],
                   input=ref + code, text=True, check=True, timeout=30)
    dll = ctypes.CDLL(str(lib))
    for fn in (dll.reference, dll.scan):
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        fn.restype = ctypes.c_uint32 if op == "any" else ctypes.c_size_t
    miss = bytes([min(set(range(256)) - hits, default=0)])
    hit = bytes([min(hits, default=0)])
    rows, bundles = [], []
    for n in dict.fromkeys(lengths):
        probes = [miss*n, hit*n, (miss+hit)*(n//2)+miss*(n%2)]
        if n:
            probes.extend([hit+miss*(n-1), miss*(n-1)+hit])
        native = all(dll.reference(p, n) == dll.scan(p, n) for p in probes)
        mode = None
        proved, verdict = False, "native only"
        if n:
            artifacts = []
            for name, src in (("reference", ref), ("scan", code)):
                ll = root / f"{name}-{n}.ll"
                ret = "uint32_t" if op == "any" else "size_t"
                wrapper = f"{ret} target(const uint8_t *p) {{ return {name}(p, {n}U); }}"
                subprocess.run(tc.clang_base_flags() + ["-mllvm", "-inline-threshold=10000", "-fno-slp-vectorize", "-S", "-emit-llvm", "-x", "c", "-", "-o", str(ll)],
                               input=src + wrapper, text=True, check=True, timeout=30)
                artifacts.append(_ProofInput(ll_path=ll, wrapper_symbol="target"))
            bundle = root / f"bundle-{n}"
            # The optional footprint precheck requires a straight-line RHS. Early exits
            # use the exact n-byte memory semantics (out-of-bounds loads are UB).
            mode = "window" if op == "count" else "none"
            lhs, rhs = artifacts
            proved, verdict = _prove_and_stage_candidate(lhs, rhs, mode, tc, bundle, width_bytes=n)
            if proved:
                bundles.append(str(bundle))
        rows.append(dict(length=n, native_equal=native, proved=proved, verdict=verdict, footprint=mode,
                         equal=native and (n == 0 or proved)))
    return dict(fixed_lengths_verified=all(r["equal"] for r in rows), full_length_verified=False,
                proof_scope="fixed_lengths_only",
                proved_lengths=[r["length"] for r in rows if r["proved"]],
                oracle_only_lengths=[r["length"] for r in rows if r["footprint"] is None],
                per_length=rows, bundle_dirs=bundles)


def verify_overlap_tail_fixed_lengths(hit_set, reduction, width_bytes=16, lengths=None, tc=None,
                                      out_dir=None, cpu="apple-m5"):
    code = synthesize_overlap_tail_c(hit_set, reduction, width_bytes, cpu, "scan")
    w = width_bytes
    if lengths is None:
        lengths = (0, 1, w-1, w, w+1, 2*w-1, 2*w, 2*w+1)
    return _verify(hit_set, reduction, code, lengths, tc, out_dir)


def verify_hybrid_dispatch(hit_set, reduction, tc, out_dir, t_small=16, t_large=64,
                           k_large=4, cpu="apple-m5", lengths=None):
    code = synthesize_hybrid_dispatch_c(hit_set, reduction, t_small, t_large, k_large, cpu, "scan")
    if lengths is None:
        lengths = [0, 1, *(t+d for t in (t_small, t_large) for d in (-1, 0, 1))]
    return _verify(hit_set, reduction, code, lengths, tc, out_dir)


def _benchmark_source(hits, op, code):
    # Reuse the ABBA/BAAB harness, including its whole-scan equality check.
    driver = DRIVER_TEMPLATE.format(
        length=4096, step_bytes=1, safe_byte=min(set(range(256))-hits), hit_byte=min(hits),
        lhs_expr="reference(p, 1)", fill_hit_block=0, sweep_expected_expr="got_lhs",
        scan_lhs_body="  return reference(buf, len);", scan_rhs_body="  return scan(buf, len);",
    )
    driver = driver.replace("pulse_opt_cand(p)", "scan(p, 1)")
    # Nonempty short inputs must also exercise both hit distributions.
    driver = driver.replace("short_runs && buf_len >= 16U", "short_runs")
    driver = driver.replace("mixed && buf_len >= 32U", "mixed")
    return _reference(hits, op) + code + driver


def select_hybrid_thresholds(hit_set, reduction, tc, work_dir,
                             lengths=(8, 16, 32, 64, 128, 512, 4096),
                             candidate_t_large=(64, 128, 256)) -> dict:
    """Weight each supplied length (including duplicates) and workload equally."""
    _validate(hit_set, reduction, 16, tc.cpu, "scan")
    if not 0 < len(hit_set) < 256:
        raise ValueError("benchmark requires both a hit and a miss")
    lengths = _lengths(lengths, 1)
    thresholds = _lengths(candidate_t_large, 32)
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        binary = Path(tmp).resolve() / "bench"
        for large in thresholds:
            for small in (16, 32):
                for k in (2, 4):
                    if k * 16 > large:
                        continue
                    code = synthesize_hybrid_dispatch_c(hit_set, reduction, small, large, k, tc.cpu, "scan")
                    src = _benchmark_source(hit_set, reduction, code)
                    subprocess.run(tc.clang_base_flags() + ["-D_GNU_SOURCE", "-I", str(Path(__file__).parent / "data"),
                                   "-x", "c", "-", "-o", str(binary)], input=src, text=True, check=True, timeout=30)
                    samples: list[dict] = []
                    for n in lengths:
                        for mode in ("--short-runs", "--mixed", ""):
                            cmd = [str(binary), "--len", str(n), "--blocks", "21", "--seed", "1337"]
                            res = subprocess.run(cmd + ([mode] if mode else []), capture_output=True,
                                                 text=True, check=True, timeout=20)
                            stats = _analyze_tsv(res.stdout, seed=1337)
                            samples.append(dict(stats, length=n, workload=mode.lstrip("-") or "clean"))
                    accepted = all(s["status"] in ("WIN", "NO_WIN") and math.isfinite(s["speedup_pct"])
                                   and s["speedup_pct"] > -2 for s in samples)
                    score = None
                    if accepted:
                        score = 100 * math.expm1(sum(math.log1p(s["speedup_pct"]/100) for s in samples)/len(samples))
                    rows.append(dict(t_small=small, t_large=large, k_large=k, speedup_pct=score,
                                     accepted=accepted, measurements=samples))
    best = max((r for r in rows if r["accepted"]), key=lambda r: r["speedup_pct"], default=None)
    if best is None:
        return dict(status="perf_rejected", candidates=rows)
    return dict(status="selected", candidates=rows, **best)
