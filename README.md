# pulse-superopt

**Formally verified targeted superoptimizer with F\* LRAT proofs, solver-free CI replay, and hardware-confirmed benchmarking.**

`pulse-superopt` (CLI: `pulse-superopt` / `pulse-opt`) discovers faster and smaller machine code beyond `-O3` for hot C and Rust kernels, use-site fused predicates, arbitrary-length early-exit loops, and bitwise/hash expressions across **Apple Silicon (AArch64/NEON)** and **AMD Zen 5 (x86-64/SSE2/AVX2/AVX-512)**. Every accepted optimization is proved by an F\*-extracted proof checker (or auditable QF_BV refinement miter), can be checked down to AArch64 scalar/NEON machine code via `verify-asm`, and can be re-verified in CI **without running any SAT solver**.

---

## Architecture & Trust Boundary

All candidate search (G1 SIMD/SWAR synthesis, G3 arithmetic mutation, E-Graph equality saturation, CEGIS adapters, and K2 cross-project transfer) lives **strictly outside the Trusted Computing Base (TCB)**. Nothing is adopted unless it passes machine-checked verification and (for performance claims) statistical hardware confirmation.

```mermaid
flowchart LR
    subgraph Untrusted["Untrusted Search & Cache (Outside TCB)"]
        SRC["Hot C Kernel / Loop / Expr"]
        G1["G1 SIMD & SWAR Synth<br/>(AArch64 NEON / Zen 5 AVX-512)"]
        EG["E-Graph & CEGIS<br/>(32/64-bit Bitvectors)"]
        K2["K2 Cross-Project Rules<br/>& Persistent ProofCache"]
        SRC --> G1
        SRC --> EG
        SRC --> K2
    end

    subgraph TCB["Minimal TCB (Machine-Checked Verification)"]
        IR["Pinned Clang -> LLVM IR"]
        FP["F* Footprint & Alignment Gate<br/>(PEquiv.Footprint.fst)"]
        LRAT["F* LRAT Proof & Span Induction<br/>(pair-checker / span-checker)"]
        R1["R1 Directional Refinement<br/>(PEquiv.Refine.fst / QF_BV)"]
        G1 --> IR
        EG --> IR
        K2 --> IR
        IR --> FP --> LRAT
        IR --> R1
    end

    subgraph Output["Verified Artifacts & CI"]
        BND["Proof Bundle<br/>(Solver-Free CI Replay)"]
        BNC["Statistical Hardware Gate<br/>(ABBA/BAAB + Linux perf_event_open)"]
        LRAT --> BND
        R1 --> BND
        BND --> BNC
    end
```

### Drop-in `pulse-opt build` & Persistent ProofCache

```mermaid
flowchart TD
    CMD["pulse-opt build --budget 10s --profile perf.txt -- clang -O3 app.c -o app"]
    PP["Hash Preprocessed TU<br/>(-D / -I / headers bound into key)"]
    HIT{"ProofCache Hit?"}
    BIND["Solver-Free F* LRAT Replay<br/>+ Verify LHS/RHS IR == bundle a.ll/b.ll"]
    SYNTH["Synthesize & Prove within --budget<br/>(Skipped under --cached-only)"]
    PATCH["Apply Verified Patch to Temp Copy<br/>(#line + -iquote; original file untouched)"]
    CC["Run Wrapped Compiler"]

    CMD --> PP --> HIT
    HIT -- Yes --> BIND
    BIND -- Valid --> PATCH
    BIND -- Tampered/Mismatch --> SYNTH
    HIT -- No --> SYNTH
    SYNTH -- Proved --> PATCH
    SYNTH -- Budget/Miss --> CC
    PATCH --> CC
```

---

## Measured Results

All numbers below are from formally verified (`Equal (checked+replayed)`) optimizations with original-function LHS IR binding.

### 1. Head-to-Head vs Strong Hand-Written Baselines (`memchr`, `simdutf`, `llama.cpp`, HW CRC32C)

Comparing against `-O3` scalar code measures automatic lifting, **not** beating hand-tuned production libraries. Below are direct Apple M5 Max ABBA/BAAB comparisons against strong hand-written baselines (including **wins, ties, and losses**) — see [`benchmarks/strong_baselines/README.md`](benchmarks/strong_baselines/README.md) for full details and reproduction:

| Workload | Strong Hand-Written Baseline | `pulse-superopt` (F\* LRAT) | Ratio vs Baseline | Verdict |
|---|---|---|---:|---|
| **Rust `memchr2` / `memchr3` (4096B)** | `memchr = 2.7.4` (64B unrolled NEON) | F\* LRAT 64B (4x16B) NEON | **1.09x / 1.06x** (`+8.6%` / `+5.6%`) | **WIN** |
| **Rust `memchr2` / `memchr3` (512B)** | `memchr = 2.7.4` (64B unrolled NEON) | F\* LRAT 64B (4x16B) NEON | **1.03x / 1.03x** (`+2.6%` / `+3.0%`) | **WIN** |
| **Real `simdutf v9.5.1` ASCII (32B / 512B / 4KB)** | Linked C++ `simdutf::validate_ascii` | F\* LRAT 4-accum 64B NEON + 16B SWAR | **1.25x / 1.20x / 1.03x** | **WIN / WIN / TIE** |
| **Real `simdutf v9.5.1` UTF-8 (4KB ASCII)** | Linked C++ `simdutf::validate_utf8` | F\* LRAT 4-accum 64B NEON (ASCII path) | **1.14x** (`+14.2%`) | **WIN** |
| **`llama.cpp` Q8_0 dot (1K / 4K)** | Upstream ARMv8.2 2-way `vdotq_s32` | Z/2^32Z-proved 4-way `vdotq_s32` (`experimental verify-dot-sdot`) | **1.00x / 1.14x** (`+14.5%` @ 4K) | **TIE / WIN** (beats 2-way `sdot` + ring proof) |
| **CRC32C (4096B / 16KB)** | Hand-written 1-way 64-bit HW `__crc32cd` | GF(2) model-proved 3-way pipelined `__crc32cd` (model proof; C requires `stripe % 8 == 0`, `bytes >= 3*stripe`) | **1.82x / 2.15x** (`+82%` / `+115%`) | **WIN** (beats 1-way HW + GF(2) model proof) |
| **`llama.cpp` Q4_0 unpack** | Upstream ARM64 NEON (`vsubq_s8`) | NEON `dequant_q4_0_i8x32` | **TIE** (full NEON parity) | **TIE** (parity + F\* proof) |
| **Base64 (4096B)** | `simdutf`-style 64B `vqtbl1q_u8` | F\* LRAT 64B (4x16B) NEON `vqtbl1q_u8` | **1.01x** (`[1.00x, 1.02x]`) | **TIE** (parity + F\* proof) |

### 2. Real Downstream Caller-Confirmed Win (`fireemu-fstar`)

End-to-end workflow (`scan` -> `extract-kernel` -> `suggest` -> `replay` -> `bench-caller --require-win`) on real downstream C-with-PAL code (`fireemu-fstar` `native/base/femu_decimal_scan.h:femu_decimal_end`, Apple M5 Max, LLVM 22 `-O3 -mcpu=apple-m5`, 15 interleaved ABBA/BAAB pairs on opaque runtime buffers):

| Downstream Function | Proof | Kernel Size | Caller Speedup (`bench-caller --require-win`) | Gate |
|---|---|---:|---:|---|
| **`fireemu-fstar` `femu_decimal_end`** | F\* LRAT `Equal (checked+replayed)` (16B `first_pos` block) | 96 -> 10 insns (384 B -> 40 B, **-89.6%**) | **+359.70%** (4.60x, 95% CI `[+357.86%, +361.39%]`, `406.2 ms -> 88.3 ms`) | **WIN** (`gate_passed=True`) |

> **Adoption rule**: Always gate adoption with `pulse-opt bench-caller --require-win --min-speedup-pct 2.0`. Even a formally equivalent kernel can regress caller latency on short inputs or when the caller already uses SIMD (e.g., `femu_bytes_has_control` measured `-5.06%` `LOSS`, rejected by `--require-win`).

### 3. Proof Scope & Exit Codes

Every command reports its exact verification scope and never labels a fixed-width block proof as full-length `VERIFIED`:

| Verdict | Exit Code | Meaning |
|---|---:|---|
| `VERIFIED` | `0` | Full requested contract proved against original function IR + solver-free replay (`suggest`, `suggest-span` for all `len < 2^63`) |
| `BLOCK-ONLY` / `TIE` | `3` | Fixed-width block (and optional 2-block property) proved against original function IR; arbitrary-length equivalence is **UNPROVED** (`experimental suggest-span-index`, `suggest-span-transform`, `suggest-span-count`). Also returned by `bench-caller --require-win` when 95% CI is `TIE` |
| `UNPROVED` / `LOSS` | `2` | No candidate proved, counterexample found, or `bench-caller --require-win` measured regression (`LOSS`) |
| `ERROR` | `4` | Invalid input, compile error, or unsupported signature |

### 4. Kernel & External OSS Lifting Benchmarks (vs `-O3` Scalar)

| Kernel / Workload | Target CPU | Speedup (4KB) | Instructions | Code Size (`code_bytes`) | Proof Class |
|---|---|---:|---:|---:|---|
| `pulsetok` `ptok_simd_first_non_ascii16 != 16` | Apple M5 Max | **+8.32% WIN** | 6 -> 5 | 24 B -> 20 B (-16.7%) | Class U (Use-site fusion) |
| `any_non_ascii16` (NEON -> SWAR) | Apple M5 Max | **+20.80% WIN** | 9 -> 5 | 36 B -> 20 B (-44.4%) | Class U (Use-site fusion) |
| `any_json_special16` | Apple M5 Max | **+5.25% WIN** | 16 -> 13 | 64 B -> 52 B (-18.8%) | Class U (Use-site fusion) |
| `scalar_any_non_ascii16` (PAL window) | Apple M5 Max | **+394.27% WIN** | 35 -> 5 | 140 B -> 20 B (-85.7%) | Class S (PAL-derived) |
| `portable_any_json_special16` (Scalar -> AVX-512) | AMD Ryzen 9 9950X (`znver5`) | **+512.86% WIN** (6.1x) | 134 -> 12 | 486 B -> 54 B (-88.9%) | F\* LRAT (`avx512_insns=5`) |
| `scalar_ascii64` (Scalar -> AVX-512 ZMM64) | AMD Ryzen 9 9950X (`znver5`) | **+1972.85% WIN** (20.7x) | 133 -> 10 | 563 B -> 29 B (-94.8%) | F\* LRAT (64B ZMM) |
| `scalar_json64` (Scalar -> AVX-512 ZMM64) | AMD Ryzen 9 9950X (`znver5`) | **+2028.32% WIN** (21.3x) | 518 -> 13 | 2118 B -> 61 B (-97.1%) | F\* LRAT (64B ZMM) |
| `scalar_tolower16` (Scalar -> NEON / AVX-512) | M5 Max / Ryzen 9950X | Output-buffer transform | 97->10 / 116->9 | 404->40 B / 356->43 B | F\* LRAT (`--out-bytes`) |
| `scalar_swapcase16` (Scalar -> NEON / AVX-512) | M5 Max / Ryzen 9950X | Output-buffer transform | 238->16 / 214->13 | — | F\* LRAT (`multi_range_add`) |
| `scalar_any_lower32` (Scalar -> Pure AVX2 32B) | x86-64-v3 (`avx512=0`) | Pure AVX2 YMM32 | 134 -> 13 | — | F\* LRAT (`vpmovmskb`) |
| `scalar_is_pure_ascii` (arbitrary length 16B/32B) | M5 Max / x86-64-v3 | Span loop | Scalar -> SWAR/SIMD | — | F\* Span (`len < 2^63`) |
| `fuse-scans` 3-scan (`ascii`+`quote`+`newline`, 16B) | Apple M5 Max | Single-pass NEON | 193 -> 30 (-84.5%) | 772 B -> 120 B | F\* LRAT (3 projections) |
| `fuse-scans` 2-scan (`ascii`+`quote`, 64B) | AMD Ryzen 9 9950X (`znver5`) | Single-pass AVX-512 | 267 -> 14 (-94.8%) | — | F\* LRAT (2 projections) |

### External OSS Challenge (`cJSON`, `picohttpparser`, `simdjson`)

Head-to-head ABBA/BAAB confirmation benchmarks on Apple M5 Max (`clang -O3 -mcpu=apple-m5`, 35 blocks, 95% bootstrap CI) against pinned upstream kernels — see [`benchmarks/oss_challenge/README.md`](benchmarks/oss_challenge/README.md) for exact SHAs and reproduction steps:

| Upstream OSS Kernel | Baseline | `pulse-superopt` F\* LRAT Winner | Clean 4KB Speedup | Break-Even / Short-Hit | Code Size |
|---|---|---|---:|---:|---:|
| **`cJSON`** `print_string_ptr` (`6d9f2443`) | `-O3` scalar | NEON `multi_cmp_or__any_shrn` | **+893.18%** (9.93x) | `>= 8 B` (`+150.4%` at 8B) | 532 B -> 52 B (-90.2%) |
| **`picohttpparser`** `get_token_to_eol` (`dd573d8f`) | Upstream 8x-unrolled ARM64 scalar | NEON `multi_cmp_or__any_umaxv` | **+393.16%** (4.93x) | **`+71.39%` at 16B** | 716 B -> 60 B (-91.6%) |
| **`picohttpparser`** `ADVANCE_TOKEN` (`dd573d8f`) | `-O3` scalar | NEON `multi_cmp_or__any_umaxv` | **+735.14%** (8.35x) | `>= 8 B` (`+106.5%` at 8B) | 332 B -> 40 B (-88.0%) |
| **`simdjson`** 32B clean-block check (`f46c7b0d`) | Upstream NEON `vpaddq_u8` bitmask (clean-block path only; not full `stringparsing_defs.h` copy+mask) | NEON `neon32_multi__any_umaxv` (`vmaxvq_u8`) | **+44.14%** (1.44x) | `+22.74%` at 32B | 80 B -> 56 B (-30.0%) |
| **`cJSON`** `print_string_ptr` escape count 32B (`6d9f2443`) | `-O3` scalar (`--reduction count`) | NEON `neon32_multi__count_addv` | **+957.87%** (10.58x) | `+845.03%` mixed | 1194 B -> 80 B (-93.3%) |
| **`cJSON`** `print_string_ptr` first escape 16B (`6d9f2443`) | `-O3` scalar (`--reduction first`) | NEON `multi_cmp_or__first_pos` | **+1446.59%** (15.47x) | `>= 0 B` (`+35.3%` at 0B) | 1020 B -> 56 B (-94.5%) |
| **`simdjson`** structural+WS mask 16B (`f46c7b0d`) | `-O3` scalar (`--reduction mask`) | NEON `two_nibble_lut__match_mask_shrn` | **+569.83%** (6.70x) | `+666.79%` mixed | 1128 B -> 88 B (-92.2%) |
| **`yyjson`** `hex_conv_table[256]` 16B (`2dce7471`) | `-O3` 256B table lookup (`experimental suggest-transform`) | NEON `piecewise_affine_default` (`vbslq_u8`) | **+300.80%** (4.01x) | Table-free | 205 B -> 96 B (-53.2%) |
| **`cJSON`** escape count 32B (**Ryzen 9 9950X**) | `-O3 -march=znver5` scalar (`--reduction count`) | AVX-512 `avx512_ymm32__avx512_count_popcnt` | **+1006.68%** (11.07x) | 0.0% drop | 801 B -> 62 B (-92.3%) |
| **`cJSON`** first escape 16B (**Ryzen 9 9950X**) | `-O3 -march=znver5` scalar (`--reduction first`) | AVX-512 `x86_avx512_multi_mask__avx512_first_pos` | **+686.51%** (7.87x) | 0.0% drop | 893 B -> 62 B (-93.1%) |
| **`yyjson`** `hex_conv_table[256]` 16B (**Ryzen 9 9950X**) | `-O3 -march=znver5` 256B LUT (`experimental suggest-transform`) | AVX-512 `avx512_xmm16_piecewise_affine_default` | **+373.60%** (4.74x) | Table-free | 187 B -> 107 B (-42.8%) |
| **`stateful_xor16`** carry-state scan (**Ryzen 9 9950X**) | `-O3 -march=znver5` scalar (`experimental suggest-stateful`) | AVX-512/XMM vectorized XOR reduce | **+327.78%** (4.28x) | 0.0% drop | Scalar -> AVX-512 |

### Scalar `-O3` Lifting Benchmarks (Domain & Compute Kernels)

These tables measure automatic lifting from **portable scalar `-O3` C/Rust** (not production hand-written SIMD/HW libraries) — see [`benchmarks/domain_challenge/README.md`](benchmarks/domain_challenge/README.md) and [`benchmarks/compute_challenge/README.md`](benchmarks/compute_challenge/README.md):

| Kernel | Domain | Instructions (LHS -> RHS) | vs Scalar `-O3` (M5 Max) | Proof |
|---|---|---:|---:|---|
| `crc32c_u32` (vs 1-bit scalar loop) | CRC | **106 -> 2** (-98.1%) | **21.15x** (`+2015.1%`) | F\* LRAT (`__crc32cw`) |
| `memchr3_16` / `memchr2_16` (C & Rust) | Scan | — | **18.81x / 8.10x** (C), **7.53x** (Rust) | F\* LRAT + `verify-asm` |
| `any_non_base64_16` / `first_non_digit16` | Scan | — | **10.02x / 5.73x** | F\* LRAT + replay |
| `dot_q8_0_i8x4` / `unpack_q4_k_scales` / `dequant_q4_0_i8x32` | Quant | 7->5 / 42->16 / 8->8 | **3.27x / 1.53x / 1.34x** | F\* LRAT + replay |
| `bitunpack_4bit_16` / `varint_len_u32` | Compress | 41->8 / 11->10 | **2.69x / 2.51x** | F\* LRAT + replay |

---

## Installation

`pulse-superopt` has **zero third-party Python dependencies** (Python 3.10+ stdlib only) and installs both `pulse-superopt` and `pulse-opt` CLI commands.

```sh
# Install from PyPI (recommended)
pip install pulse-superopt

# Or with uv / pipx
uv tool install pulse-superopt
pipx install pulse-superopt

# Verify CLI & download SHA-256-pinned PulseEquiv v0.10.2 binaries (pequiv + pair-checker + span-checker)
pulse-superopt --version
pulse-superopt setup-checkers
pulse-superopt doctor
```

Environment overrides when using custom local toolchains:
- `PULSE_OPT_CLANG=/path/to/clang`
- `PULSE_OPT_OBJDUMP=/path/to/llvm-objdump`
- `PULSE_EQUIV_ROOT=/path/to/pulse-equiv`

### External Verification Tools

Depending on which subcommands you use:
- **`clang` / `llvm-objdump`** (LLVM 22 recommended) — IR lowering and machine-code inspection
- **[PulseEquiv](https://github.com/t-k/pulse-equiv)** (`PULSE_EQUIV_ROOT=/path/to/pulse-equiv`) + **CaDiCaL** (3.1.0 recommended; CaDiCaL `< 2.0` such as Ubuntu 24.04 apt `1.7.3` is automatically wrapped with `--no-binary` ASCII LRAT, and `pulse-opt doctor` runs a live prove+replay self-check) — F\*-extracted LRAT equivalence & Span induction proofs (`suggest`, `suggest-span`, `build`, `egraph`, `cegis`)
- **Z3** — R1 directional refinement miter (`refine`) and CEGIS formal counterexample extraction

---

## Quick Start (Core Workflow: `scan` -> `suggest` -> `bench-caller` -> `replay`)

```sh
# 1. Scan a C/C++/Rust repo (Clang AST typing + compile-check + optional -I / --compile-commands / --profile)
pulse-opt scan path/to/repo -I path/to/include --compile-commands build/compile_commands.json --top 10 --profile perf.json

# 2. Extract a 3-param (p, len, start) kernel if needed, then synthesize & F* LRAT prove
pulse-opt extract-kernel native/base/femu_decimal_scan.h --fn femu_decimal_end \
  --fixed-width 16 --start-arg 0 --out build/kernel.h
pulse-opt suggest build/kernel.h --fn femu_decimal_end_blk16 \
  --reduction first --evidence user-asserted --out build/out_dec

# 3. Confirm real caller-level speedup (adoption gate: exits 0 only on 95% CI WIN > +2%)
pulse-opt bench-caller --cmd-old "./bench_old" --cmd-new "./bench_new" \
  --runs 15 --require-win --min-speedup-pct 2.0

# 4. Replay the proof bundle in CI without any SAT solver or Clang
pulse-opt replay --bundle build/out_dec/bundle_00_single_cmp__first_pos

# 5. Auto-vectorize arbitrary-length early-exit loops (proved for all len < 2^63)
pulse-opt suggest-span my_loops.h --fn scalar_is_pure_ascii --out build/out_span
pulse-opt replay-span --bundle build/out_span/span_bundle_00_swar_msb__any_swar

# 6. Drop-in verified build wrapper (budget, profile, persistent ProofCache, --cached-only)
# Note: default TU Translation Validation requires `-fno-strict-aliasing` (no `!tbaa` metadata)
pulse-opt build --budget 10s --profile perf.txt --cpu znver5 --objective size -- \
  clang -O3 -fno-strict-aliasing -march=znver5 app.c -o app
```

Specialized & experimental subcommands (`supercode`, `k2-*`, `cegis`, `egraph`, `suggest-span-index`, `suggest-span-transform`, `suggest-span-count`, `verify-crc32c-3way`, `verify-dot-sdot`, etc.) are grouped under `pulse-opt experimental <subcmd>` (run `pulse-opt experimental --help` for the full list; top-level aliases remain deprecated in v2.6.0).

```sh
# 7. Cross-project K2 knowledge transfer (every match re-proved by F* LRAT)
pulse-opt k2-learn build/out_u1 --store build/k2.json
pulse-opt suggest unseen_project.h --fn unseen_scan --evidence user-asserted \
  --k2-store build/k2.json --k2-only --objective size --out build/out_k2

# 8. E-Graph equality saturation & built-in zero-dependency CEGIS adapter
pulse-opt egraph --expr '((x | y) - (x & y))' --width 32 --out build/out_eg
pulse-opt cegis --expr '((x & m) | (y & (~m)))' --params x,y,m \
  --adapter builtin --max-rounds 4 --out build/out_cegis

# 9. Wide SIMD (32B AVX2 / 64B ZMM), 2-nibble NEON TBL LUT, & output-buffer transforms
pulse-opt suggest my_wide.h --fn scalar_json64 --bytes 64 --evidence user-asserted --cpu znver5
pulse-opt suggest my_wide.h --fn scalar_any_lower32 --bytes 32 --evidence user-asserted --cpu x86-64-v3
pulse-opt suggest-transform my_xform.h --fn scalar_swapcase16 --bytes 16 --cpu znver5

# 10. Re-prove existing proof bundles under a newer checker without re-searching
pulse-opt reprove --bundle verification/golden_bundles/pair_ascii16_swar --out build/reproved

# 11. K2 proved conditional rewrite rules (PGS precondition-guarded) + E-Graph Backend-Undo
pulse-opt k2-prove-rule --lhs '(x & 255)' --rhs 'x' --params x --width 32 \
  --precond 'x <= 255' --verify-precond-necessity --store build/k2.json
pulse-opt egraph --expr '((a & b) + (a ^ b))' --width 32 --k2-store build/k2.json

# 12. Multi-ISA multiversioning, mutant equivalence, Span-Index/Transform, ternlog & narrow-div
pulse-opt multiversion test/fixtures/portable_scalar16.h --fn portable_any_json_special16 --cpus x86-64,x86-64-v3,znver5 --evidence user-asserted
pulse-opt prove-mutant --orig orig.c fn --mutant mut.c fn --bytes 16
pulse-opt suggest-span-index my_scan.h --fn first_non_ascii_span --bytes 32 --cpu x86-64-v3
pulse-opt suggest-span-transform my_xform.h --fn tolower_span --bytes 16 --cpu apple-m5
pulse-opt ternlog --expr '((a & b) | ((~a) & c))' --params a,b,c --cpu apple-m5
pulse-opt narrow-div --divisor 10 --max-val 65535

# 13. Final-artifact Translation Validation, runtime-guarded optimization, multi-scan fusion, & cache maintenance
pulse-opt build --validate-tu --evidence user-asserted --target-fn scan_ascii16 -- clang -O3 -fno-strict-aliasing app.c -o app
pulse-opt tv-validate --orig orig.c --patched patched.c --fn scan_ascii16 --flag -O3 --flag -fno-strict-aliasing
pulse-opt guarded-opt --divisor 10 --max-val 65535 --fn-name div10_fast --out build/out_guarded
pulse-opt fuse-scans my_scans.h --fns any_non_ascii16,any_quote16,any_newline16 --bytes 16 --evidence user-asserted --out build/out_fused
pulse-opt maintain --cache-dir .pulse-opt-cache --apply --prune-retired

# 14. R1 directional refinement miter (PEquiv.Refine.fst: UB / poison / concrete)
pulse-opt refine --a signed_vs_wrap.c signed_add2 --b signed_vs_wrap.c wrap_add2 --out build/r1_cert
z3 -smt2 build/r1_cert/miter.smt2   # prints `unsat` and exits 0

# 15. Exact first-match index, byte-class counting, dense bitmask, & piecewise-affine transforms (v0.7.0)
pulse-opt suggest my_scan.h --fn scalar_first_json_special16 --reduction first --evidence user-asserted
pulse-opt suggest my_scan.h --fn scalar_count_utf8_noncont16 --reduction count --evidence user-asserted
pulse-opt suggest my_scan.h --fn scalar_mask_non_ascii16 --reduction mask --evidence user-asserted
pulse-opt suggest-transform my_xform.h --fn scalar_hex_nibble16 --bytes 16

# 16. Arbitrary-length span-count, simultaneous multi-mask fusion, & stateful carry-in/out block scans (v0.8.0)
pulse-opt suggest-span-count my_scan.h --fn utf8_count_noncont_span --bytes 16
pulse-opt fuse-scans my_json.h --fns json_mask_quote16,json_mask_backslash16,json_mask_structural16 --mode mask --evidence user-asserted
pulse-opt suggest-stateful my_json.h --fn json_in_string_block16
pulse-opt suggest-stateful my_json.h --fn json_escape_parity_block16

# 17. Profile-free discovery, Rust LLVM IR frontend, & AArch64/x86-64 machine-code verification (v1.0.0–v2.0.0)
pulse-opt scan path/to/repo --top 10
pulse-opt suggest-rust path/to/scan.rs --fn memchr2_16 --bytes 16 --out build/out_rust
pulse-opt verify-asm my_scan.h --fn my_scan16 --bytes 16

# 18. Verified SuperCoder (MCMC / LLM), Compute Kernels, GF(2) 3-way CRC32C, Cargo, & LLVM 22 PassPlugin (v2.0–v2.1)
pulse-opt supercode --expr '((x | y) - (x & y))' --params x,y --width 32 --engine mcmc --steps 2000
pulse-opt compute-verify --domain all --arch arm64
pulse-opt experimental verify-crc32c-3way --bytes 1024 --stripe 256 --emit-c build/crc32c_3way.c
# Streaming update signature (`uint32_t fn(uint32_t state, const uint8_t *p, size_t n)`, raw CRC register value, 8x16 GF(2) nibble LUT):
pulse-opt experimental verify-crc32c-3way --bytes 1024 --stripe 256 --state-arg --fn crc32c_update_arm64 --emit-c build/crc32c_3way_stream.c
# PassPlugin manifest (only `use_site=none` and `footprint=lhs-implied`, or explicitly opted-in `--allow-window`)
pulse-opt emit-llvm-manifest --bundle build/out_window/bundle_00 --source app.c --fn my_scan --allow-window --plugin llvm_plugin/build/libPulseSuperoptPass.dylib --out build/manifest.json
# Apply with PassPlugin (set PULSE_OPT_ALLOW_WINDOW=1 when using a `footprint=window` manifest)
PULSE_OPT_MANIFEST=build/manifest.json PULSE_OPT_STRICT=1 PULSE_OPT_ALLOW_WINDOW=1 clang -O3 -fpass-plugin=llvm_plugin/build/libPulseSuperoptPass.dylib app.c -o app_opt
cargo pulse-opt scan --top 10

# 19. Multi-length perf selection, hybrid/overlap tail, multi-loop Span, partial eval, two-buf, multibyte/codec/CRC (v3.0.0)
pulse-opt build --objective speed --require-perf -- clang -O3 -fno-strict-aliasing app.c -o app
pulse-opt maintain --cache-dir .pulse-opt-cache --reselect-perf
pulse-opt experimental hybrid --hit-bytes 34 --reduction first --out build/out_hybrid
pulse-opt experimental prove-span-multiloop --reduction count --bytes 16 --hit-bytes 34 --out build/out_mlspan
pulse-opt experimental guarded-buffer --preset json_escape --mode copy_if_clean --bytes 16 --out build/out_gbuf
pulse-opt experimental partial-eval --pattern "GET " --mode eq --out build/out_peval
pulse-opt experimental vertical-fuse --transform ascii_tolower --mode scan_and_transform --bytes 16 --out build/out_vfuse
pulse-opt experimental two-buf --op ascii_ieq --bytes 16 --out build/out_twobuf
pulse-opt experimental multibyte --op prefix_sum --type u32 --count 4 --out build/out_mb
pulse-opt experimental subseq --op first_subseq --needle $'\r\n' --bytes 16 --out build/out_subseq
pulse-opt experimental codec --op hex_decode --bytes 16 --out build/out_codec
pulse-opt experimental verify-crc-generic --poly crc32_ieee --k-ways 3 --bytes 256 --pmull-fold
pulse-opt experimental suggest-rust-two-slice path/to/cmp.rs --fn eq16 --op bytes_eq --bytes 16 --out build/out_rust2

# 20. IEEE 754 f64 SIMD, constant-time dual verification, call-site PassPlugin, & C++ extern "C" opt-in (v3.1.0)
pulse-opt experimental f64 --op f64_count_gt --count 4 --thresh 0.0 --out build/out_f64
pulse-opt experimental ct-prove --op ct_memeq --bytes 16 --out build/out_ct
pulse-opt experimental prove-span-multiloop --reduction first --bytes 16 --opt-level -O3 --verify-naive-bridge --out build/out_mlspan_o3
pulse-opt experimental emit-llvm-manifest --bundle build/out_use/bundle_00 --source app.c --fn my_scan --replace-mode callsite --use-site ne_zero --out build/callsite_manifest.json
pulse-opt build --allow-cpp-extern-c -- clang++ -O3 app.cpp -o app
```

> Note: `pulse-opt build` runs post-patch Translation Validation (`--validate-tu`) **by default** (pass `--no-validate-tu` only to opt out explicitly; `--cached-only` always requires a matching persisted TV pass record), skips C++ TUs/drivers fail-closed (`extract-kernel` / `suggest` / `build` operate on C kernels; use `experimental suggest-rust` for Rust), and automatically reverts any TU to the original source if pre-compilation fails under the user's flags.

> **Trust boundary for `pulse-opt cegis --generator`**: The `--generator` executable is a **trusted local adapter** running with the caller's OS privileges. Its emitted candidate expression (`rhs_expr`) is **untrusted**: it is parsed into a pure bitvector AST under total masked-shift semantics, filtered concretely, and gated by F\*-extracted LRAT proof + solver-free replay in an isolated staging directory before publishing.

### PAL / Proof-Guided Optimization (`--evidence pal-derived`)

When a [Proof-Guided Sanitizer](https://github.com/t-k/proof-guided-sanitizer) v3 certificate (`pgs.cert.json`, optionally HMAC-SHA256 signed) certifies a constant read window, `pulse-opt` unlocks optimizations that `-O3` cannot legally emit:

```sh
pulse-opt suggest my_kernels.h --fn my_scalar_scan \
  --evidence pal-derived --pgs-cert build/kernels.cert.json --pgs-key-file pgs.key --out build/out_pal
```

---

## Development & Verification

```sh
make doctor  # Verify pinned toolchain.lock (LLVM 22, PulseEquiv, CaDiCaL, Z3)
make test    # doctor + PICT (18 models) + TLA+ TLC (BundlePublish + CarrySpan positive & negative cfgs) + all 52 test suites
make spike   # Pre-Phase 0 proof & M5 Max A/A + confirmation benchmark suite
```

## License

[Apache-2.0](LICENSE)
