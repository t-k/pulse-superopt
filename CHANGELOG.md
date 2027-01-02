# Changelog

All notable changes to `pulse-superopt` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.1.0] - 2027-01-02

### Added
- **IEEE 754 `f64` SIMD optimization (`pulse_opt/f64_opt.py`, `pulse_opt/cli.py`)**:
  - Added `pulse-opt experimental f64` supporting `f64_any_nan`, `f64_any_neg_sign`, `f64_count_gt`, `f64_abs_buf`, and `f64_copysign_neg_buf` proved via F\* LRAT + solver-free replay using `PulseEquiv`'s `PEquiv.Sym.F64.fst` binary64 semantics (strict NaN and `±0.0` preservation).
- **Constant-time (CT) dual verification & optimization (`pulse_opt/ct_opt.py`, `pulse_opt/cli.py`)**:
  - Added `pulse-opt experimental ct-prove` (`ct_memeq`, `ct_select_u32`, `ct_lookup16`) combining F\* LRAT functional equivalence with static machine-code constant-time auditing (`audit_asm_constant_time`: rejects branches, indirect/PAC jumps, integer/FP divisions and square roots, `rep*` string ops, and secret-derived memory base addresses while permitting x86 `nop` padding and `lea`).
- **Call-Site `use_site` LLVM 22 PassPlugin specialization & template subexpression MCMC (`llvm_plugin/PulseSuperoptPass.cpp`, `pulse_opt/llvm_manifest.py`, `pulse_opt/supercoder.py`)**:
  - Added `emit-llvm-manifest --replace-mode callsite --use-site ne_zero|eq_zero|lt_16|ne_16` (preserving strict `use_site == "none"` enforcement in default `body` mode) with direct `CallInst` function-type checks, single `ICmpInst` user matching, `samesign` clearing, and post-rewrite `verifyFunction(*Caller)`.
  - Added `optimize_template_subexpr()` in `pulse_opt/supercoder.py` for F\* LRAT-gated MCMC simplification of scalar template subexpressions.
- **Expanded optimization coverage (`pulse_opt/span_multiloop.py`, `pulse_opt/two_buf_opt.py`, `pulse_opt/codec_opt.py`, `pulse_opt/build_driver.py`, `pulse_opt/gf2_verify.py`, `pulse_opt/dot_verify.py`)**:
  - Added naive 1-byte loop bridge proof (`--verify-naive-bridge`) and `-O3` IR verification (`--opt-level -O3`) to `prove-span-multiloop`.
  - Added two-buffer `hamming_dist`, `sad_u8`, and `xor_buf`, plus ASCII-only UTF-8↔UTF-16LE codecs (`utf8_ascii_to_utf16`, `utf16_to_utf8_ascii`) with F\* LRAT proofs.
  - Added `try_synthesize_two_buf_patch`, `try_synthesize_multibyte_patch`, `pulse-opt build --allow-cpp-extern-c` (advisory C++ `extern "C"` subset discovery while keeping default fail-closed `skipped_cpp`), and compiled C boundary execution verifiers for PMULL CRC and generic int8/int16 dot kernels.

### Fixed
- **AArch64 `ccmp`/`ccmn` and conditional select modeling in `verify-asm` (`pulse_opt/asm_verify.py`)**:
  - Modeled AArch64 `ccmp`, `ccmn` (register and 5-bit immediate, 32/64-bit exact NZCV flag updates), and `csinc`/`csinv`/`csneg`/`csetm`/`cinc`/`cinv`/`cneg` in QF_BV so Clang-generated multi-value scalar reference functions verify cleanly against NEON implementations.
- **Linux CaDiCaL `< 2.0` compatibility in `codec_opt` and `span_opt`**:
  - Propagated `prove_subprocess_env()` to `codec_opt._prove` and `span_opt._prove_generated_pair`.

## [3.0.0] - 2027-01-02

### Added
- **Multi-length perf-driven selection, overlapping tail loads, K-way & hybrid dispatch (`pulse_opt/hybrid_opt.py`, `pulse_opt/build_driver.py`, `pulse_opt/cli.py`)**:
  - Added boundary-safe overlapping tail loads (`p + n - W`, `n >= W`) for `any`, `first`, and masked `count`, K-way (1x/2x/4x16B) dependency-chain splitting, length-adaptive hybrid dispatch (`SWAR` / `1x16B` / `K-way`), and `pulse-opt experimental hybrid`.
  - Extended `pulse-opt build --objective speed --require-perf` (with `--no-perf-select` opt-out) to prove up to 6 candidates (including statically non-improving throughput candidates) and select by multi-length geometric-mean speedup with `perf_policy`-keyed caching and deadline propagation.
- **Asymmetric multi-loop F\* Span proofs & guarded buffer fast-paths (`pulse_opt/span_multiloop.py`, `pulse_opt/span_opt.py`, `pulse_opt/stateful_opt.py`, `pulse_opt/guarded_opt.py`)**:
  - Added `pulse-opt experimental prove-span-multiloop` synthesizing multi-cut certificates verified directly by unmodified F\* `span-checker` (`Equal (checked, every length)`, `len < 2^63`) for `any`, `first`, and `count` (16B/32B) with private IR snapshotting and SHA-256 recording.
  - Added composable fixed-width lemma verification (`--prove-composition`), arbitrary-length stateful SIMD streaming, `CarrySpan.tla` positive/negative TLC verification, and `pulse-opt experimental guarded-buffer` (`copy_if_clean` / `skip_if_clean`).
- **Caller-driven reverse synthesis (`pulse_opt/partial_eval.py`, `pulse_opt/cli.py`)**:
  - Added constant-argument partial evaluation (`eq` / `ascii_ieq` for 1–32B patterns, `experimental partial-eval`), sparse-mask `first_and_class`, vertical pass fusion (`scan+transform` / `transform+checksum`, `experimental vertical-fuse`), and table-free/in-register multiclass (`0..7`) SIMD classification, all proved by F\* LRAT + solver-free replay.
- **Two-input memory contract verification & Rust 2-slice frontend (`pulse_opt/two_buf_opt.py`, `pulse_opt/rust_frontend.py`)**:
  - Added `pulse-opt experimental two-buf` (`bytes_eq`, `first_diff`, `ascii_ieq`) proving `disjoint`, `identical`, and `overlap` contracts via zero-TCB single-buffer slice mappings with F\* LRAT + solver-free replay.
  - Added `pulse-opt experimental suggest-rust-two-slice` with symlink/comment-stripped macro/`dep-info` fail-closed checks.
- **Multibyte SIMD, 2–4B subseq/delta, Hex/Base64/block compact (`pulse_opt/multibyte_opt.py`, `pulse_opt/codec_opt.py`)**:
  - Added `experimental multibyte` (`u16`/`i16`/`u32`/`i32`/`u64`: `sum`, `min`, `max`, `argmin`, `argmax`, `clamp`, `count_if`, `prefix_sum`, `rgba_swap_rb`) and `experimental subseq` (`first_subseq` 2–4B, `delta_encode_u8`, `delta_decode_u8`).
  - Added `experimental codec` (`hex_encode_lower`, `hex_encode_upper`, `hex_decode`, `base64_encode`, `base64_decode`, branchless `compact_remove`) with output-buffer + return-value F\* LRAT proofs.
- **Generic CRC/PMULL GF(2), generic int8/int16 Poly32 dot, multi-arg scalar PGS, Backend-Undo repair & NEON `asm_verify` (`pulse_opt/gf2_verify.py`, `pulse_opt/dot_verify.py`, `pulse_opt/precond_prove.py`, `pulse_opt/ir_pipeline.py`, `pulse_opt/asm_verify.py`, `pulse_opt/maintain.py`)**:
  - Generalized GF(2) verification to `crc32c`, `crc32_ieee`, `crc16_ccitt`, `crc64_ecma` (2/3/4-way) and 64B PMULL/PCLMULQDQ folding (`experimental verify-crc-generic`).
  - Generalized `Z/2^32Z` `Poly32` verification and codegen (`arm64_sdot`, `arm64_i8mm`, `x86_avx2_i16`, `x86_avx512_vnni`), multi-argument (1–4 `uint32_t`) PGS precondition F\* LRAT proofs (`precond_prove.py`), Backend-Undo C repair (`repair_backend_undo_c`), AArch64 NEON `ext` / 2-reg `tbl` / `zip1/2` / `uzp1/2` lifting in `asm_verify.py`, and `pulse-opt maintain --reselect-perf`.

### Changed
- **Strict benchmark width validation & baseline comparison scoping (`pulse_opt/bench.py`, `benchmarks/strong_baselines/run_real_simdutf_bench.py`)**:
  - `render_driver_c` and `confirm_bench_dir` now fail closed (`ValueError` and runtime exit `2`) when benchmark length `< step_bytes`, preventing empty 0-iteration loops.
  - Separated same-spec comparisons (`same_spec`) from different-workload / ASCII-only reference entries (`REFERENCE_ONLY`, `same_spec_claim: false`) in `run_real_simdutf_bench.py`.
- **Explicit proof-scope metadata & CLI exit codes**:
  - Standardized `proof_scope`, `assumptions`, `full_length_verified` / `span_verified` across all new verification JSON outputs, enforced `validate_safe_out_dir` on all new `--out` options, and rejected `--bytes 64 --prove-composition` upfront with exit `4`.

### Fixed
- **Variadic function crash in `pulse-opt scan` (`pulse_opt/repo_scan.py`)**:
  - Safely skipped C variadic (`...`) functions and guarded empty third-parameter token extraction to prevent `IndexError` crashes during repository scans.

## [2.9.0] - 2026-12-29

### Added
- **Streaming `state` argument & custom function name for `verify-crc32c-3way` (`pulse_opt/gf2_verify.py`, `pulse_opt/cli.py`)**:
  - Added `--state-arg` (and `render_crc32c_3way_arm64_c(..., state_arg=True)`) to emit streaming ARM64 CRC32C kernels with signature `uint32_t fn(uint32_t state, const uint8_t *p, size_t n)` accepting a raw CRC32C register value (no pre/post `^ 0xFFFFFFFFU` XOR).
  - Added `--fn <name>` with fail-closed validation rejecting C/C++ keywords, standard `<stdint.h>`/`<stddef.h>` identifiers, `main`, `__`-prefixed reserved names, and `_popt_gf2_mul_*` helper collisions.
  - Added `crc32c_gf2_nibble_lut()` and independent pre-emission verification of all 128 LUT entries against both the GF(2) zero-extension matrix and `crc32c_serial()`.
- **Explicit include paths & compilation database support in `pulse-opt scan` (`pulse_opt/repo_scan.py`, `pulse_opt/cli.py`)**:
  - Added repeatable `-I` / `--include <dir>` and `--compile-commands` / `--compdb <path>` options to `pulse-opt scan` (and `include_dirs` / `compile_commands_path` parameters to `scan_repository()`), applied consistently across Clang AST inspection, compile-check, and emitted `recommended_argv` / `recommended_cmd`.
  - Unified include search order across AST and compile-check (`explicit -I` -> source parent -> `compile_commands.json` -> auto-detected dirs -> header index), preserving prior default order when `-I` is omitted.
  - Enforced fail-closed validation (CLI exit `4`) on empty paths, missing/non-directory/symlink `-I` paths, and missing/non-file/symlink/oversized/malformed explicit `compile_commands.json` inputs (including invalid entries and malformed `command` quoting).

### Performance
- **8x16 nibble-LUT GF(2) combine in `verify-crc32c-3way` (`pulse_opt/gf2_verify.py`)**:
  - Replaced the 32-iteration bit loop in `_popt_gf2_mul_<stripe>` with a compact 512-byte `static const uint32_t T[8][16]` nibble lookup table, eliminating the 17% regression at `--stripe 64` on Apple M5 (now `1.25x–1.48x` faster than 1-way `__crc32cd`) and lifting the default `--stripe 256` to `1.76x–2.32x` (`1–64 KiB`) and `--stripe 1024` to `2.38x` (`64 KiB`).

### Changed
- **CLI option parsing (`pulse_opt/cli.py`)**: Because `pulse-opt scan` now defines `--include` (taking a directory argument), the ambiguous prefix `--include` no longer abbreviates `--include-simd`; pass `--include-simd` explicitly.

## [2.8.1] - 2026-12-28

### Security & Soundness
- **Comprehensive 19-round soundness audit & fail-closed hardening (379 P0 + 19 P1 findings resolved across the full repository)**:
  - **TU Translation Validation (`pulse_opt/tv_validate.py`)**: Hardened compiler option parsing (atomic option+arg handling, fail-closed on ambiguous flags), `#line` logical line tracking, cross-directory `#include` resolution order, value-passed `struct` ABI layout checks, section-ordered globals (e.g. `.init_array`), unnamed formal parameters (`%0`/`%1`) and `named_types` collision avoidance in `_external_calls`, direct proof enforcement for changed callers (removing `exempt_callers`), and unwrapped IR cross-checks for `static` targets to catch constant-argument specialization drift.
  - **LLVM PassPlugin (`llvm_plugin/PulseSuperoptPass.cpp`)**: Enforced `LhsMod` target triple/DataLayout and semantic attribute checks, pre-clone `verifyFunction` and parameter precondition checks on bundle LHS (`AF`), explicit allowlisting of LLVM intrinsics (rejecting unknown target-specific intrinsics), per-intrinsic AVX-512 and NEON extension checks with negative-feature prerequisite validation, return/argument contract attribute preservation (`captures`, `returned`, `noundef`, `range`, `NoFPClass`, `DereferenceableOrNullBytes`), and rejection of `noimplicitfloat` targets.
  - **Build Driver & Mutant Prover (`pulse_opt/build_driver.py`, `pulse_opt/mutant_prove.py`)**: Staged final patched compile outputs atomically and only published after snapshot verification (skipping unstageable outputs such as `-MJ`), verified full system-header dependencies even under `-MMD`, unified `-Wl,-l`/`-Xlinker -l` library collision protection against `--report`, pinned input snapshots before candidate search and cache key generation with pre-publication re-verification, stripped/isolated PGO and coverage instrumentation from internal probes/benchmarks, fixed `-x c` vs `.o` precedence and `-l`-only link `a.out` protection, and suppressed `-MD -MF` side effects during AST dumps.
  - **SDOT & Assembly Verifiers (`pulse_opt/dot_verify.py`, `pulse_opt/asm_verify.py`)**: Added fail-closed `llvm-as` IR syntax verification, restricted `!tbaa` to single compatible char tags, restricted NEON horizontal add to exact verified `saddv` signatures, enforced caller-guaranteed alignment (`caller_align=1`), added single-read private snapshots for AArch64 object disassembly, re-checked original symlink resolution targets on completion, and snapshotted mutable `disasm`/`hit_set`/relocations before Z3 verification.
  - **Core Verifiers & Storage (`pulse_opt/pal_contract.py`, `pulse_opt/span_opt.py`, `pulse_opt/outbuf_opt.py`, `pulse_opt/precond_prove.py`, `pulse_opt/llvm_manifest.py`, `pulse_opt/k2_store.py`, `pulse_opt/cli.py`, `pulse_opt/maintain.py`)**: Bound PGS v3 certificates to `preprocessed_sha256` and `abi_flags`, hardened bundle/cache locking and tamper detection, and closed remaining fail-open edges across all core modules.

### Changed
- **Safer output file handling (`pulse_opt/cli.py`)**: `tv-validate`, `verify-gf2`, and `verify-dot-sdot` now refuse to overwrite existing proof bundles or regular C output files unless `--force` is passed.
- **Build evidence alias (`pulse_opt/cli.py`)**: `pulse-opt build --evidence` now accepts `assume-window` alongside `lhs-implied`, `user-asserted`, and `pal-derived`.

## [2.8.0] - 2026-12-27

### Security & Soundness
- **Deepened TU Translation Validation (`tv-validate`) and `pulse-opt build` soundness** (`pulse_opt/tv_validate.py`, `pulse_opt/build_driver.py`, `pulse_opt/assurance.py`, `verification/tla/BundlePublish.tla`):
  - Replaced regex-based return-type extraction in `_emit_tu_ir` / `_stub_functions_in_c` with Clang AST inspection, added quoted IR symbol (`@"..."`), definition-count, `module asm`, and target-symbol linkage/visibility/ABI comparisons, and rejected non-C language flags (`-x c++`, `-std=c++*`) fail-closed.
  - Hardened modular stubbing against preprocessor side effects (`#define`, `%:define`, `??=`, `__COUNTER__`, `#line` / `__builtin_LINE()`, and same-line `__builtin_COLUMN()` shifts) by requiring byte-identical non-target `-E` output (with line markers preserved) before stubbing and refusing stubbing on same-line trailing tokens.
  - Bound `ProofCache` and TV records to `pulse-opt` version, `pequiv-bundle.py`, resolved checker binaries, and `-E` (line-marker-preserving) preprocessing hashes; regenerated and exact-matched cached candidate C code against `synthesize_candidates` on all cache hits; verified `schema`, `fn_a`, `fn_b`, and `bytes` on bundle replay; and extended `BundlePublish.tla` with `BundlePublish_Broken_StaleTVVersion.cfg`.
  - Applied patches via Clang `-ivfsoverlay` (preserving original source names in `-MMD` `.d` files, `-S` outputs, and relative `__FILE__`), checked both unmodified siblings and patched TUs for VFS overlay interference, rejected self/mutual `#include` of patched `.c` files, compared post-patch preprocessing between the real driver and TV Clang, and re-verified preprocessing hashes immediately before final compilation.
  - Distinguished LRAT-verified TV results (`certificate_checked`) from IR-identity fast paths (`ir_identical` / `mixed`) instead of labeling unproved IR identity as `certificate_checked`.
- **Hardened LLVM PassPlugin, manifest generation, and bundle replay against TOCTOU and macro shadowing** (`llvm_plugin/PulseSuperoptPass.cpp`, `pulse_opt/llvm_manifest.py`, `pulse_opt/ir_pipeline.py`, `pulse_opt/cli.py`, `pulse_opt/span_opt.py`, `pulse_opt/stateful_opt.py`, `pulse_opt/outbuf_opt.py`):
  - Included referenced named `StructType` definitions recursively in the PassPlugin LHS function hash.
  - Snapshotted proof bundles before replay/binding across `llvm_manifest`, `replay`, `replay-span`, and `ProofCache`, and unified direct IR emission with `PULSE_OPT_DUMP_LHS_FILE` capture in a single Clang invocation.
  - Rejected macro-shadowed target/wrapper symbols and keyword/type macro interference across `suggest`, `suggest-span*`, `suggest-stateful`, `suggest-transform`, and `tv-validate`; enforced direct-target verification by default; rejected `>32`-bit integer returns in `suggest`/`suggest-stateful` and non-`void` returns in `suggest-transform`/`suggest-span-transform`; unified `-include` depth across Span probes and proofs; and fixed LHS `--prove-drift` proof direction (`A' -> A`).
- **Hardened R1, SDOT, and x86-64/AArch64 verifiers** (`pulse_opt/r1_refine.py`, `pulse_opt/dot_verify.py`, `pulse_opt/asm_verify_x86.py`, `pulse_opt/asm_verify.py`):
  - `r1_refine`: rejected `returned` parameter attributes, required matching `signext`/`zeroext` across LHS/RHS, fixed LLVM unnamed argument numbering, stripped comments with string-literal awareness, ignored fake `@fn` inside string attributes and COMDAT names, and accepted only standalone LLVM labels.
  - `dot_verify`: guarded `mul i16` against 16-bit overflow, rejected unproven `nuw`/`nsw`/`!range`/return attributes/out-of-bounds `inbounds` GEP intermediates/non-positive `n_elems`/out-of-range GEP indices, fixed pointer-name boundary matching (`%a.`), header-line instruction parsing, and unnamed/quoted parameter parsing.
  - `asm_verify_x86` / `asm_verify`: rejected unaligned legacy (non-VEX) SSE memory operands, modeled 32-bit `lea` effective-address width before destination extension, rejected custom non-`.text` sections and fixed `]`-containing relocation section headers, and fixed AArch64 `mvn.8b`/`not.8b` 64-bit extraction.

### Changed
- **Aligned CLI exit codes with the documented contract (`README.md`)** (`pulse_opt/cli.py`, `pulse_opt/repo_scan.py`, `pulse_opt/llvm_manifest.py`):
  - Unified unproved / 0-verified-candidate / counterexample exits to `2` (`suggest`, `suggest-span`, `suggest-stateful`, `suggest-rust`, `ternlog`, `refine`, `verify-asm`, `verify-dot-sdot`, `emit-llvm-manifest` drift failure) and invalid-input / toolchain / unsupported-IR errors to `4` (`EXIT_ERROR`).
  - Preserved `--fail-on-improvement` exit code `10` over `2` in batch `suggest` runs (`4 > 10 > 2 > 0`).
  - Existing proof caches and LLVM manifests for named-struct functions must be regenerated due to strengthened fingerprints and struct-definition hashing.

### Added
- **Two-step `replay-span` verification & `scan --all-candidates`** (`pulse_opt/cli.py`, `pulse_opt/span_opt.py`, `pulse_opt/repo_scan.py`):
  - Extended `replay-span` to auto-detect and replay both bundles plus `verify_span_bridge_binding` for `two_step_span_bridge` results and clearly report partial scope on standalone span-bundle replay; displayed `SPAN_BRIDGE_ASSUMPTION` in text output as well as JSON.
  - Added `--all-candidates` to `pulse-opt scan` and reported `scan_truncated` / `unchecked_candidates` in both JSON and text output.
  - Preserved `lhs_ir_mode.json` across `suggest`, `reprove`, and `replay --bind-side lhs`.

### Fixed
- **Build fallback, performance gate, CBMC harness, footprint reporting, LLM timeout, and GitHub Actions** (`pulse_opt/build_driver.py`, `pulse_opt/caller_harness.py`, `pulse_opt/stateful_opt.py`, `pulse_opt/compute_kernels.py`, `pulse_opt/supercoder.py`, `action.yml`, `.github/actions/replay-bundles/action.yml`, `.github/workflows/ci.yml`):
  - Fell back cleanly to the original compiler invocation when `pulse-opt build` encounters non-UTF-8 sources, corrupted cache indexes, or unwritable cache directories.
  - Keyed performance cache entries by `--perf-policy`, propagated the extracted kernel `kind` to `_quick_perf_gate`, searched all 256 byte values for `safe_byte`, and preserved empty `hit_set` on cache re-measurement.
  - Fixed inverted `all_false` logic in generated CBMC caller harnesses, surfaced required read-footprint assumptions in `stateful_opt` and `compute-verify --json`, fixed blocking stdout/stderr timeout in `supercoder.py`, fixed `action.yml` scan summary keys/`total_matches`/`--all-candidates`, failed on unknown manifest schemas or `find` errors in `replay-bundles/action.yml`, resolved all `ty check` type errors, and expanded CI coverage (`BundlePublish_Broken_StaleTVVersion`, `test_footprint.py`, `test_g1_suggest.py`, `test_span_phase2.py`, `test_v07_reductions_and_transforms.py`, `test_v10_pillars.py`).

## [2.7.0] - 2026-12-23

### Security & Soundness
- **Eliminated `--cached-only` TU Translation Validation bypass and C/C++ language-mode confusion in `pulse-opt build`** (`pulse_opt/build_driver.py`, `pulse_opt/tv_validate.py`, `verification/tla/BundlePublish.tla`, `test/test_v27_build_soundness.py`):
  - Detected C++ compiler drivers (`clang++`, `g++`, `em++`, `mpicxx`, `zig c++`, `ccache`/`env` wrappers, `--driver-mode=g++`), `-x c++` / `-x objective-c++`, and C++ source extensions (`.cpp`, `.cc`, `.cxx`, `.hpp`), failing closed (`skipped_cpp`) even when `-x c` is combined with a C++ driver.
  - Persisted TU Translation Validation (`tv_records`) in `ProofCache` bound to 10 fields (`orig_tu_sha256`, `orig_pp_sha256`, `patched_tu_sha256`, `patched_pp_sha256`, `compiler_flags_hash`, `checker_digest` including Clang version + binary SHA-256, `fp_mode`, `evidence`, `width_bytes`, and `sorted(set(tv_targets))`). Preprocessing hashes use the exact `tv_validate.extract_ir_build_flags` (including `-pthread`, `-ffast-math`, `-imacros`, `-Wp,...`), and failed preprocessing never writes or reuses a TV pass record.
  - Required an exact `tv_verified=True` record under `--cached-only`, rejected `--cached-only --no-validate-tu` fail-closed, rejected response files (`@file` in any argument position) fail-closed (`skipped_response_file`), and skipped patching when mixed-language multi-TU inputs span multiple source directories (preventing `-iquote` search-order drift in untouched C++ TUs).
  - Extended `verification/tla/BundlePublish.tla` with `CachedOnlyTVBypass` and `TVContextDrift` models (4.96M states explored, 4 negative configs verified in TLC) and added `verification/pict/dogfood_v27.pict`.
- **Hardened `extract-kernel` against macro scope corruption and uncompilable output** (`pulse_opt/kernel_workflow.py`, `test/test_v27_scan_extract.py`):
  - Carried over `#include`s (deduplicated from raw lines rather than string-masked text), `#define`s, `#undef`s, `#pragma pack`, and `typedef`s strictly preceding extracted functions; failed closed (`ValueError`) on inter-function `#define`/`#undef`/`#include`/`#pragma pack` and replaced name-based include-guard skipping with structural `#ifndef X` / `#define X` detection.
  - Added fail-closed post-generation `clang -fsyntax-only -Werror=macro-redefined` validation before writing output headers.
- **Hardened `suggest-rust` IR normalization and proof-scope reporting** (`pulse_opt/rust_frontend.py`, `pulse_opt/cli.py`, `test/test_v27_span_rust.py`):
  - Restricted `!range !N` stripping in `_sanitize_rustc_ll` to `@llvm.cttz.*` / `@llvm.ctlz.*` calls whose resolved `!N = !{iW lo, iW hi}` metadata covers the full natural bit-width range; narrower ranges and unresolved metadata IDs are preserved untouched.
  - Added `Proved scope: Fixed-width <N>-byte kernel equivalence only` and `Caller checks` output to `pulse-opt experimental suggest-rust`.

### Added
- **Automatic CaDiCaL `< 2.0` ASCII LRAT compatibility and real-proof `pulse-opt doctor` self-check** (`pulse_opt/toolchain.py`, `pulse_opt/cli.py`, `pulse_opt/cegis_plug.py`, `test/test_v27_toolchain_cli_misc.py`):
  - Added thread-safe `prove_subprocess_env()` that transparently wraps CaDiCaL `< 2.0` (e.g. Ubuntu 24.04 apt `1.7.3`, whose binary LRAT clause-ID encoding differs from CaDiCaL 3.x) with `--no-binary` for `--lrat` / `--lrat=*` invocations across all `prove-pair` and `prove-span` call sites.
  - Upgraded `pulse-opt doctor` to display `cadical`, `z3`, and `rustc` versions and execute a live non-trivial UNSAT `prove-pair` + solver-free `replay-pair` self-check before reporting `prove_ready: True`.
- **Linux/AArch64 (LLVM 22) `suggest-span` CFG compatibility** (`pulse_opt/span_opt.py`, `test/test_v27_span_rust.py`):
  - Guarded 1-byte reference/candidate loops with `if (pos < len) { do { ... } while (pos < len); }` so LLVM 22 on Linux/AArch64 preserves the induction CFG expected by `span-synth.py`, preserved leading feature-test macros (`_POSIX_C_SOURCE`/`_GNU_SOURCE`) before standard headers, and unified internal compilation to `-std=gnu11`.
- **Faster, typedef-aware, explainable `pulse-opt scan`** (`pulse_opt/repo_scan.py`, `pulse_opt/cargo_subcommand.py`, `pulse_opt/cli.py`, `test/test_v27_scan_extract.py`):
  - Added loop/indexing pre-filtering and `ThreadPoolExecutor` parallelism for C/C++ AST scanning (reducing include-only test-heavy repos from ~41s / 1.7 GB RSS to <0.2s).
  - Added `TypedefDecl` resolution for byte pointers, feature-test macro preservation (`_POSIX_C_SOURCE`) in compile-checks, C++ `.cxx`/`.hh` and class/method/template discovery (marked `extraction_needed=True`), Rust `.chars().all`/`.any` and `&[u8; N]` discovery with return-type filtering, and `format_scan_text()` showing `ast_failed_details` and `filtered_reasons`.

### Fixed
- **Build wrapper diagnostics, extern-TU probes, and lazy cache** (`pulse_opt/build_driver.py`, `pulse_opt/maintain.py`, `pulse_opt/cli.py`):
  - Surfaced `BuildDecision.reason` (including `!tbaa` `-fno-strict-aliasing` hints and `target_fn_not_found`) on stdout, enabled extern-symbol-referencing C TUs to probe via dead-stripping / IR fallback, suppressed `PROVED` notices when 0 patches are applied, avoided creating empty `.pulse-opt-cache/` directories, and handled missing cache directories cleanly in `pulse-opt maintain`.
- **Rust frontend `rustc 1.75` NEON compatibility & `cargo pulse-opt scan`** (`pulse_opt/rust_frontend.py`, `pulse_opt/cargo_subcommand.py`):
  - Rewrote `@llvm.aarch64.neon.{umaxv,uaddv}.i8.v16i8` to `@llvm.vector.reduce.{umax,add}.v16i8`, materialized `@pulse_opt_target = ... alias ...` definitions for `#[no_mangle] pub unsafe extern "C" fn`, supported lifetime generics and `&[u8; N]` array references, and fixed `cargo pulse-opt scan` text output keys (`None:29 None (None)`).
- **CLI error handling, `suggest-transform`, `ir_pipeline`, `asm_verify`, and packaging** (`pulse_opt/cli.py`, `pulse_opt/outbuf_opt.py`, `pulse_opt/ir_pipeline.py`, `pulse_opt/asm_verify.py`, `pulse_opt/span_opt.py`, `pyproject.toml`):
  - Replaced raw Python tracebacks with 1-line errors (exit 4) in `inspect`, `replay --source *.rs`, and cross-target `suggest-span`; fixed `stage` directory creation in `suggest-span-transform --out`.
  - Surfaced `verifier_errors` (e.g. `noalias.scope.decl` on `restrict` functions) in `suggest-transform`.
  - Fixed `ir_pipeline.py` `insn_pat` misparsing AArch64 `add` mnemonics as hex machine-code bytes (non-multiple-of-4 `code_bytes`).
  - Scoped `asm_verify.py` relocation checks to the target symbol's address range and modeled AArch64 NEON `cnt` (`vcntq_u8`).
  - Aligned `bench-caller` `verdict` and `status` (`ci_hi < 0` -> `LOSS`/`REGRESSION` exit 2, `ci_lo > min_sp` -> `WIN`/`WIN` exit 0, else `TIE`/`NO_WIN`).
  - Updated `pyproject.toml` (`setuptools>=68.0`, `license = { text = "Apache-2.0" }`) for Ubuntu 24.04 system `setuptools` compatibility.

## [2.6.0] - 2026-12-22

### Security & Soundness
- **Eliminated false `VERIFIED` claims in `suggest-span-index`, `suggest-span-transform`, and `suggest-span-count`** (`pulse_opt/span_opt.py`, `pulse_opt/cli.py`, `pulse_opt/assurance.py`, `pulse_opt/ir_pipeline.py`):
  - Removed the probe-reconstructed synthetic `ref_first_pos` LHS in `suggest-span-index`; it now compiles the user's original function directly at fixed width `W` with full `size_t` return preservation (`sig="ptr_size"`, `__attribute__((always_inline, flatten))`) and proves equivalence against the original function's IR.
  - Unified `suggest-span-index`, `suggest-span-transform`, and `suggest-span-count` under a strict `BLOCK-ONLY` contract: they never print `VERIFIED`, always set `full_length_verified: false` and `verified_candidates: []` (placing block-proved candidates in `block_verified_candidates`), and exit with code `3` (`EXIT_BLOCK_ONLY`) on block-only proofs or `2` (`EXIT_UNPROVED`) on rejection/counterexample.
  - Added fail-closed `verify_original_lhs_binding()` across `suggest`, `suggest-span`, `suggest-transform`, `suggest-stateful`, `suggest-rust`, `suggest-span-index`, `suggest-span-transform`, and `suggest-span-count`, verifying byte-for-byte SHA-256 identity of the proof bundle's LHS IR file AND `manifest.json` (`a_ll_sha256` / `b_ll_sha256`).
  - Fixed a stage-leak bug in `suggest-span-transform` and `suggest-span-count` where rejected 2-block counterexamples could leave intermediate patches or block proof bundles in the output directory.
  - Added `test/test_span_soundness.py` covering `len == 40` divergence counterexamples, `len == W` byte-pair and upper-32-bit divergence, 2W separability non-leak, and manifest tamper/missing-manifest rejection.

### Changed
- **Narrowed top-level CLI surface (`pulse-opt experimental <subcmd>`)** (`pulse_opt/cli.py`, `README.md`):
  - Focused the top-level CLI on the 12 core workflow commands (`scan`, `suggest`, `suggest-span`, `bench`, `bench-caller`, `replay`, `replay-span`, `build`, `inspect`, `extract-kernel`, `doctor`, `setup-checkers`) plus `experimental`.
  - Moved 28 specialized/experimental subcommands (`supercode`, `k2-*`, `cegis`, `egraph`, `suggest-span-index`, `suggest-span-transform`, `suggest-span-count`, `verify-crc32c-3way`, `verify-dot-sdot`, etc.) under `pulse-opt experimental <subcmd>`. Backward-compatible top-level aliases remain active in v2.6.0 with a deprecation note on stderr.
  - Reordered `README.md` to lead with strong hand-written baselines (`memchr`, `simdutf`, `llama.cpp`, HW CRC32C), real downstream caller-confirmed results (`fireemu-fstar` `femu_decimal_end`: `+359.70%` / `4.60x` via `bench-caller --require-win`), and the proof-scope/exit-code contract.

### Added
- **Clang AST-typed, compile-checked `pulse-opt scan` with `(p, len, start)` and `--profile`** (`pulse_opt/repo_scan.py`, `pulse_opt/cli.py`, `test/test_scan_ast.py`):
  - Replaced regex signature guessing with Clang JSON AST (`-Xclang -ast-dump=json -fsyntax-only`) supporting C11 and C++17 (including `namespace`, `extern "C"`, and UTF-8/CRLF byte-offset accuracy).
  - Added parallel compile+link verification before emitting C/C++ candidates, filtering out `main` collisions, missing headers, and unresolved externals automatically.
  - Added native 3-parameter `(p, len, start)` detection (emitting runnable `pulse-opt extract-kernel ... --fixed-width 16 --start-arg 0` commands while filtering out `(p, len, needle)` / `(p, start, len)` mismatches).
  - Added `--profile <file>` (JSON or `perf report --stdio`) to rank candidates by execution time share.
- **Caller-level adoption gate in `pulse-opt bench-caller`** (`pulse_opt/cli.py`, `pulse_opt/caller_harness.py`):
  - Added `--require-win` and `--min-speedup-pct` (default `2.0`, validated finite and `>= 0`) emitting `popt-bench-caller-v2` with `verdict` (`WIN`/`TIE`/`LOSS`) and `gate_passed` (exit `0` on `WIN`, `3` on `TIE`, `2` on `LOSS`, `4` on invalid input/error).
- **Hardened GitHub Actions CI** (`.github/workflows/ci.yml`, `Makefile`, `scripts/check_pict_seeds.py`):
  - Added dedicated `formal` job running TLA+ TLC (positive + 2 negative configs on `BundlePublish.tla`) and Microsoft PICT (all 13 models with seed verification).
  - Added `soundness-linux` and expanded `linux-x86-64` and `macos-arm64` jobs (with Homebrew LLVM on macOS) running `test_span_soundness.py`, `test_audit_soundness.py`, `test_scan_ast.py`, `test_v04_carbon_part2.py`, and portable integration suites in parallel.

## [2.5.0] - 2026-12-22

### Security
- **Fail-closed proof-to-application binding in `emit-llvm-manifest` and `PulseSuperoptPass`** (`pulse_opt/llvm_manifest.py`, `llvm_plugin/PulseSuperoptPass.cpp`, `pulse_opt/cli.py`):
  - Propagates `--flag` (`extra_cflags`) to LHS canonical IR verification and enforces preprocessing context consistency (`-include` proof context vs. direct host compilation) to block `-D` drift, CPU-macro drift, and `__INCLUDE_LEVEL__` divergence.
  - Unconditionally rejects `use_site != "none"` (preventing body replacement with a use-site-fused proof).
  - Rejects `footprint="none"` and missing `footprint`/`schema_version` in both the manifest builder and PassPlugin; requires explicit `--allow-window` at manifest creation and `PULSE_OPT_ALLOW_WINDOW=1` at PassPlugin apply time for `footprint="window"` bundles. In `PULSE_OPT_STRICT=1`, any malformed entry in a manifest now fails compilation.
- **Poisoned proof-cache hardening & default Translation Validation (`--validate-tu`)** (`pulse_opt/build_driver.py`, `pulse_opt/tv_validate.py`, `pulse_opt/cli.py`):
  - Enabled post-patch Translation Validation (`--validate-tu`) **by default** in `pulse-opt build` (added `--no-validate-tu` for explicit opt-out).
  - Hardened cached `c_code` validation to reject non-allowlisted preprocessor directives, `__INCLUDE_LEVEL__` and other context-sensitive macros, line continuations, digraphs (`%:`), trigraphs (`??`), and leading/trailing declarations outside a single `pulse_opt_cand` definition, blocking context-dependent cache tampering in both default and `--cached-only` modes.
  - `--cached-only` no longer reports `verified: true` for unexecuted full-TU TV and fails closed if `require_proof=False`.

### Changed
- **Pinned PulseEquiv upgraded to `v0.10.2`** (`pulse_opt/checker_setup.py`, `toolchain.lock`, `pulse_opt/cli.py`, `README.md`, `.github/workflows/ci.yml`):
  - Updated SHA-256-pinned `setup-checkers` archives (`linux-x86_64` and `macos-arm64`) and `toolchain.lock` to PulseEquiv `v0.10.2`.
- **Strict input validation for `verify-crc32c-3way` and `verify-dot-sdot`** (`pulse_opt/gf2_verify.py`, `pulse_opt/dot_verify.py`, `pulse_opt/cli.py`, `README.md`):
  - `verify-crc32c-3way` now requires `stripe > 0`, `stripe % 8 == 0` (matching 8-byte `__crc32cd` loads), and `bytes >= 3 * stripe` (preventing vacuous proofs that skip the 3-way split/combine path), and documents that GF(2) verification proves the Python algorithm model.
  - `verify-dot-sdot` now requires `elems >= 16 * ways`, refuses `--emit-c` when verification fails or when combined with `--ir` or `--ways != 4`, and uses unsigned `uint32_t` accumulation in the scalar tail to avoid signed overflow UB.

### Fixed
- **Safe `pulse-opt build` patching and automatic compile fallback** (`pulse_opt/build_driver.py`, `pulse_opt/ast_usesite.py`, `pulse_opt/tv_validate.py`):
  - Eliminated parameter/local variable name collisions (e.g. `v`, `hits`, `m`) via `_popt_p` aliasing and local identifier renaming (verified under `-Wall -Wextra -Wshadow -Werror`).
  - Added pre-compilation validation under the user's flags (stripping dependency-output flags such as `-MMD`/`-MF`) that automatically reverts a TU to its original source (`compile_fallback_reverted`) if patching would break a valid build (e.g. `--cpu znver5` without `-march` in the user command).
  - Inserted `#include` directives after `#define _GNU_SOURCE` / `#ifndef _GNU_SOURCE ... #endif` / `#define _POSIX_C_SOURCE` and outside platform `#if` conditionals, preserving `__LINE__` via `#line` restoration.
  - Added modular congruence checking (preserving line counts and checking attribute groups) and higher default `--fuel` in `tv_validate.py` so `static` target functions inlined by `-O3` validate cleanly.
- **Explicit assumption header in `emit-kernel`** (`pulse_opt/kernel_workflow.py`):
  - Emitted multi-backend C headers now explicitly document `evidence` (`user-asserted` vs. `lhs-implied`), `footprint`, and the required readable byte window at `p`.
- **Formal verification, test registry lint, and CI coverage** (`verification/tla/BundlePublish.tla`, `Makefile`, `scripts/check_test_registry.py`, `.github/workflows/ci.yml`):
  - Upgraded `BundlePublish.tla` to a 3-step concurrent protocol checked without `-deadlock`, plus two negative `.cfg` models (`StaleChecker`, `ContextDrift`) enforced in `make verify-formal`.
  - Registered all 30 `test/test_*.py` suites in `Makefile`, added `scripts/check_test_registry.py` lint to `Makefile` and CI, fixed stale expectations in `test_v03_lut_avx2.py` and `test_build_and_avx512.py`, and added end-to-end `suggest`+`prove` verification to Linux CI.

## [2.4.1] - 2026-12-21

### Fixed
- **3-parameter `(ptr, len, start)` PAL scan functions in `pulse-opt extract-kernel --fixed-width`** (`pulse_opt/kernel_workflow.py`, `pulse_opt/cli.py`):
  - `extract-kernel --fixed-width <16|32|64>` now accepts 3-parameter `(const uint8_t *p, size_t len, size_t start)` PAL range-scan functions (such as `rtbdata_escape_end`) and emits `<fn>(p, <W>U, <start_arg>U)` with optional `--start-arg` (default `0`), while rejecting non-byte-pointer first arguments, pointer/array 3rd arguments, and `--start-arg` without `--fixed-width`.
- **Automatic `undef`-free LHS IR fallback for early-return helper wrappers in `emit-kernel` and `suggest`** (`pulse_opt/kernel_workflow.py`, `pulse_opt/cli.py`):
  - When Clang `-O3` introduces `phi [... undef ...]` on early-return helper wrappers (causing `prove-pair` to return `Refused: 'undef' operands are not supported`), `emit-kernel` (NEON, x86-64, and scalar fallback proofs) and `suggest` now automatically re-lower the LHS via `-O3 -E` preprocessing (preserving `__OPTIMIZE__` and `-mcpu`/`-march` macros identically) followed by `-O0 -Xclang -disable-O0-optnone` and `opt -passes=always-inline,inline,mem2reg,instcombine,globaldce`, reporting `lhs_ir_mode: "scalar_undef_free"` / `lhs=undef-free-ir` in the verdict.

## [2.4.0] - 2026-12-20

### Added
- **PAL-friendly kernel extraction (`pulse-opt extract-kernel`)** (`pulse_opt/kernel_workflow.py`, `pulse_opt/cli.py`):
  - Extracts a target C function and its transitive same-file `static inline` helpers into a self-contained header, skipping `#if 0` blocks, rejecting ambiguous duplicate definitions, and stripping PAL contract clauses (`_requires`, `_ensures`, `_invariant`, `_decreases`, `_assert`, `_assume`) and type-position qualifiers (`_array`, `_nullable`, `_out`) without touching normal C identifiers or control flow.
  - Supports `--fixed-width 16|32|64` to emit a flattened `__attribute__((always_inline, flatten))` fixed-width scalar wrapper (`<fn>_blk<W>`) ready for `suggest` / `emit-kernel`.
- **Single-command multi-backend SIMD header emission (`pulse-opt emit-kernel`)** (`pulse_opt/kernel_workflow.py`, `pulse_opt/cli.py`):
  - Synthesizes and formally proves (F\* LRAT `prove-pair` + solver-free `replay-pair`) ARM64 NEON, x86-64 SSE2/AVX2/AVX-512, **and** the canonical scalar fallback against the reference LHS in one command.
  - Emits a self-contained multi-backend header (`#if !defined(<SCALAR_MACRO>) && defined(<NEON_MACRO>) ... #elif ... #else ... #endif` with `<string.h>` for SWAR and exact ISA guards), a PAL-compatible caller chunk loop snippet, and optional `--merge-suite <pequiv.json>` registration.
- **Idempotent `pequiv.json` merging (`pulse-opt emit-suite --merge <pequiv.json>`)** (`pulse_opt/suite_gen.py`, `pulse_opt/cli.py`):
  - Atomically merges new/updated kernel `builds` and `checks` into an existing `verification/pequiv.json` while preserving unrelated entries and top-level keys, rebasing relative header paths when `base_dir` or output directory changes, passing x86 ISA flags (`-mavx2` / `-mavx512bw -mavx512vl`) when needed, and removing stale cross-arch checks under `--no-cross-arch`.
  - Added 18-row PICT matrix (`verification/pict/kernel_workflow.pict`) and end-to-end `extract-kernel` -> `emit-kernel` -> `emit-suite --merge` -> `pequiv-suite.py` verification.
- **CLI binary path visibility in `pulse-opt doctor`** (`pulse_opt/cli.py`):
  - Reports the resolved running CLI binary path, `argv0`, `package_dir`, and version in both text and `popt-doctor-v1` JSON output to make stale `uv tool` installations immediately visible.

## [2.3.0] - 2026-12-20

### Added
- **Signed `int8` wraparound interval synthesis across ARM64 NEON, x86-64 SSE2/AVX2, and AVX-512** (`pulse_opt/g1_synth.py`):
  - Added `_decompose_cmp_terms`, which fuses signed wraparound intervals `[0..K-1] ∪ [128..255]` (`1 <= K <= 127`) into a single signed `< K` comparison (`vcltq_s8`, `_mm*_cmpgt_epi8(K, v)`, `_mm*_cmplt_epi8_mask`), fuses `[0..127] ∪ [lo..255]` (`129 <= lo <= 255`) into a single signed `> K` comparison (`vcgtq_s8`, `_mm*_cmpgt_epi8(v, K)`, `_mm*_cmpgt_epi8_mask`), and lowers `[0..127]`, `[lo..127]`, and `[128..hi]` to 1-instruction signed compares across all 5 reductions (`any_true`, `all_false`, `first_pos`, `count_match`, `match_mask`) and 16B/32B/64B widths.
  - Enables LUT-free fused JSON-escape + UTF-8 non-ASCII scans (`b < 32 || b == '"' || b == '\\' || b >= 128`, `|S|=162`) to synthesize 3-term `multi_cmp_or` kernels without 32B LUT constant loads (Apple M5: 13 insns / 52B vs 15 insns / 60B + 32B LUT; x86-64-v3: 15 insns; Zen 5 AVX-512: 12 insns, 0 vec-to-GPR transfers), F* LRAT proved and solver-free replayed.
  - Added 47-row PICT matrix (`verification/pict/signed_wrap_synth.pict`), exhaustive 256-byte decomposition tests, and end-to-end F* LRAT regression tests.

## [2.2.3] - 2026-12-20

### Fixed
- **1-loop scalar targets in `pulse-opt suggest-span`** (`pulse_opt/span_opt.py`):
  - Single-loop arbitrary-length scalar scans (e.g. `while (j < len)`) previously failed `prove-span --auto-synth` with `loop count mismatch (A=2, B=1); manual certificate required` against 2-loop SIMD+tail candidates. `suggest-span` now automatically bridges `A=2, B=1` via a verified 2-step Span proof (`lhs == scalar1` via 1-loop `prove-span` + `replay-span`, canonical 1-loop->2-loop tiled scalar identity, and `rhs == scalar2` via 2-loop `prove-span` + `replay-span`), persisting `lhs_bridge_bundle` with cryptographic `bridge_binding` digests (`verify_span_bridge_binding`).
- **Read-only 2-pointer comparisons, `bool` scan dispatch, and `-I` include inference in `pulse-opt scan`** (`pulse_opt/repo_scan.py`):
  - Replaced naive parameter matching with balanced-parenthesis parsing (stripping trailing PAL `_requires`/`_ensures` contracts) and pointer/array `const` + actual write-site analysis (`dst[i] = ...`, `*dst = ...`, `memcpy`/`memmove`/`memset`), preventing read-only 2-pointer comparisons (`femu_bytes_eq`, `wire_ascii_ieq`, `wire_prefix_matches`) from being misclassified as `output_buffer` / `byte_transform` / `suggest-span-transform`.
  - Non-`void` write functions are now flagged with `extraction_needed` since `suggest-transform` / `suggest-span-transform` generate `void` kernels.
  - `bool`/`_Bool`-returning arbitrary-length scans now recommend `suggest-span` instead of `suggest-span-index`, even when `multi_byte_eq` triggers.
  - Auto-infers relative `-I` include flags for subdirectory scans (`scan <subdir>`) from `compile_commands.json` (preserving `-I` / `-iquote` / `-isystem` search order and rejecting intermediate symlinks) and repo-root `#include "..."` header resolution.
  - Added 21-row PICT matrix (`verification/pict/scan_span_diag.pict`) and regression tests.
- **Silent exit 2 in `pulse-opt suggest --fn-regex` / `--all-fns` on verifier errors** (`pulse_opt/cli.py`):
  - Non-JSON batch runs now print per-function `Target:` / `Contract:` / `LHS:` / `Result:` and verifier error diagnostics instead of exiting `2` silently.
  - When `footprint contract violated: lhs-implied` occurs, emits an actionable hint (both in text `stderr` and JSON `verifier_hints`) explaining when to re-run with `--evidence user-asserted` or `--evidence pal-derived --pgs-cert <path>`.
  - Invalid/excessive `--fn-regex` patterns now exit cleanly with code `4` instead of raising an uncaught exception.
- **Probe linker diagnostics and `bench-caller` error handling** (`pulse_opt/span_opt.py`, `pulse_opt/cli.py`):
  - Span probe compile/link failures (`suggest-span`, `suggest-span-index`, `suggest-span-transform`, `suggest-span-count`) now preserve undefined symbol diagnostics (prioritizing linker markers over leading warnings) and append a hint to extract the target into a self-contained header when external TU symbols are unresolved.
  - `pulse-opt bench-caller` now catches `FileNotFoundError`, `PermissionError`, `OSError`, and `shlex.split` `ValueError` (including missing shebang interpreters) and exits cleanly with code `4` and a 1-line stderr message instead of a raw Python traceback.

## [2.2.2] - 2026-12-18

### Changed
- **Pinned `PulseEquiv v0.10.0`** (`pulse_opt/checker_setup.py`, `.github/workflows/ci.yml`, `README.md`):
  - Updated pinned Linux x86-64 and macOS ARM64 verifier archives to `PulseEquiv v0.10.0` with SHA-256 verification, adding support for packed struct constant byte LUTs (up to 256B, including zero-tailed `clang -O2`/`-O3` tables) and same-module `internal`/`private` helper inlining (`ccc`/`fastcc`/`coldcc`).

## [2.2.1] - 2026-12-18

### Fixed
- **Non-`static inline` target functions in `pulse-opt suggest` / `inspect` wrappers** (`pulse_opt/ir_pipeline.py`, `pulse_opt/cli.py`):
  - Generated C wrappers (`ptr16`, `u32_u32`, `outbuf`) now emit a guarded `[[clang::always_inline]]` statement attribute (`__has_c_attribute(clang::always_inline)` with `#pragma clang diagnostic` guards for `-Wignored-attributes` and `-Wc23-extensions`, compatible with strict `-std=c11 -pedantic-errors`), ensuring external-linkage and `noinline` functions are inlined into the wrapper instead of being lowered to a 1-instruction tail-call (`insns=1`) or failing verification with `Refused: call to '@fn'`.
  - Added fail-closed LLVM IR inspection (`_extract_define_symbol`, `_extract_non_intrinsic_call_callee`, `_find_wrapper_non_intrinsic_calls`) that rejects any remaining non-intrinsic direct or indirect `call`/`invoke` inside the generated wrapper (including `__asm__`-renamed symbols, recursive functions, and `extern`-only declarations) with an explicit `WrapperInlineError` diagnostic and CLI exit code `2`, while ignoring LLVM intrinsics (`@llvm.*`), inline assembly, and operand-bundle metadata.
  - Added 23-row PICT matrix (`verification/pict/wrapper_inline.pict`) and regression tests covering external-linkage, `extern inline`, `noinline`, `extern`-only, recursive, `__asm__`-renamed, indirect-call, and `-std=c11 -pedantic-errors` cases.

## [2.2.0] - 2026-12-17

### Added
- **Z/2^32Z symbolic polynomial normal-form verifier for ARM64 SDOT (`pulse-opt verify-dot-sdot`)** (`pulse_opt/dot_verify.py`, `test/test_dot_verify.py`):
  - Exhaustively checks the 65,536-pair `i8 -> i16 -> i32` widening lemma and proves arbitrary-length multi-way `vdotq_s32` kernels bit-exact over all `2^(16*N)` inputs in milliseconds (including non-multiple-of-64 tails).
  - Supports direct fail-closed symbolic verification of clang-compiled LLVM IR (`@llvm.aarch64.neon.sdot.v4i32.v16i8` / `v2i32.v8i8`) and emits a proved 4-way independent `vdotq_s32` C kernel (`--emit-c`).
  - Closes the `llama.cpp` Q8_0 gap on Apple M5 Max: **`0.13x LOSS` -> `1.00x TIE` (1K) / `1.14x (+14.5%) WIN` (4K)** against 2-way `vdotq_s32` (`95% CI [1.14x, 1.22x]`).
- **Real upstream `simdutf v9.5.1` linked C++ head-to-head benchmark** (`benchmarks/strong_baselines/run_real_simdutf_bench.py`, `results_real_simdutf_m5max.json`):
  - Downloads and SHA-256-verifies official `simdutf v9.5.1` (`simdutf.h` + `simdutf.cpp`), links with `-O3 -mcpu=apple-m5`, and benchmarks 4-independent-accumulator 64B NEON + 16B SWAR (`32B: 1.25x WIN`, `64B: 1.01x TIE`, `512B: 1.20x WIN`, `4KB: 1.03x TIE`, `UTF-8 4KB ASCII: 1.14x WIN`).

### Changed
- **Pinned `PulseEquiv v0.9.2`** (`pulse_opt/checker_setup.py`, `.github/workflows/ci.yml`, `README.md`):
  - Updated pinned Linux x86-64 and macOS ARM64 verifier archives to `PulseEquiv v0.9.2` with SHA-256 verification, including 16-bit multiplier lowering for `llvm.aarch64.neon.sdot` (single-lane `vdot_s32` now proves via F* LRAT in `1.66s`).
- **Base64 4KB 64B (4x16B) NEON unrolling + delayed reduction** (`benchmarks/strong_baselines/run_c_strong_baselines.py`):
  - Improved Base64 4KB validation from `0.84x LOSS` to **`1.01x TIE` (`95% CI [1.00x, 1.02x]`)** vs 64B NEON baseline; zero losses remain across all 4KB strong hand-written baselines.

## [2.1.0] - 2026-12-17

### Added
- **AArch64 `verify-asm` read-only constant-pool resolution & `tbl`/`ushr`/`cmlt`/`mvn` lifting** (`pulse_opt/asm_verify.py`):
  - Resolves AArch64 `PAGE21`/`PAGEOFF12` (Mach-O) and `ADR_PREL_PG_HI21`/`LDST128_ABS_LO12_NC` (ELF) relocations targeting local symbols inside verified read-only constant sections (`__TEXT,__literal16`, `__TEXT,__const`, `.rodata`, `.rodata.cst16`, strictly rejecting `__DATA,__const` and reloc-bearing constant sections), tracks `adrp` results as typed constant-pool pointers, enforces exact 1-time consumption of all relocations, and binds resolved 16B constants into `raw_code_sha256`.
  - Adds NEON `tbl.16b` (single-register table; out-of-range indices yield 0), `ushr.16b`, `cmlt.16b #0`, `cmle.16b #0`, and `mvn`/`not`, enabling `VERIFIED_ASM` on `pulse-superopt`'s own 2-nibble NEON TBL classifiers (e.g. Base64 / JSON).
  - Adds `--ref-source` / `--ref-fn` to `pulse-opt verify-asm` so specs can be bound to a separate scalar reference implementation instead of self-probing, and adds symmetric Mach-O x86-64 frame-pointer (`push rbp; mov rbp, rsp; ...; pop rbp; ret`) support.
- **GF(2) affine normal-form verifier & 3-way pipelined CRC32C (`pulse-opt verify-crc32c-3way`)** (`pulse_opt/gf2_verify.py`, `pulse_opt/compute_kernels.py`):
  - Proves 3-way parallel pipelined `__crc32cd` + GF(2) combine equivalent to serial Castagnoli CRC32C across all $2^{32 + 8N}$ inputs in linear time (Apple M5 Max: **1.82x** at 4KB / **2.15x** at 16KB over 1-way 64-bit HW `__crc32cd`).
  - Adds chained F\* LRAT-proved 64-bit `crc32c_u64` (`__crc32cw` x2 -> `__crc32cd`).
- **Chain-of-evidence LLVM 22 PassPlugin manifest CLI (`pulse-opt emit-llvm-manifest`) & plugin hardening** (`pulse_opt/llvm_manifest.py`, `llvm_plugin/PulseSuperoptPass.cpp`):
  - Replays the F\* LRAT bundle solver-free, proves `--source`/`--fn` matches bundle `a.ll`, and captures early-pipeline metadata via dedicated `PULSE_OPT_DUMP_LHS_FILE` (eliminating `#line` stderr spoofing).
  - Hardens `PulseSuperoptPass` (v2.1.0) to preserve LHS function/hardening attributes (`branch-target-enforcement`, `sign-return-address`, stack-protector, visibility, section), enforce RHS `target-features` subset of LHS (SIGILL guard), and add `PULSE_OPT_STRICT=1` fail-loud mode.
- **Head-to-head benchmarks vs strong hand-written baselines** (`benchmarks/strong_baselines/`):
  - Added transparent ABBA/BAAB comparisons against Rust `memchr 2.7.4` (**1.09x / 1.06x WIN** at 4KB with 64B 4x16B NEON), `llama.cpp` ARM64 NEON / SDOT, `simdutf`-style 64B NEON (**0.99x TIE** at 4KB / **4.88x WIN** at 32B), and 64-bit HW `__crc32cd` (**1.00x TIE** 1-way / **1.82x–2.15x WIN** 3-way).

### Fixed
- **pulsetok DX & diagnostics** (`pulse_opt/cli.py`, `pulse_opt/repo_scan.py`):
  - `pulse-opt suggest` now prints concise clang diagnostics + actionable hints (`suggest-span` / `-I`) with exit code `2` instead of a raw Python traceback on compile failure.
  - `pulse-opt scan` auto-detects project include directories (`include`/`runtime`/`src`/`generated`), marks multi-arg signatures as `extraction_needed`, and notes short-run `bench-caller` verification.
  - `pulse-opt replay` distinguishes same-OS/arch checker upgrades from cross-OS/arch differences, and `--prove-drift` reports `PERF DRIFT: X -> Y insns` warnings when instruction count increases.

## [2.0.0] - 2026-12-17

### Added
- **Track 1 — Verified SuperCoder (`pulse-opt supercode`)** (`pulse_opt/supercoder.py`, `pulse_opt/cli.py`):
  - Adds a zero-dependency STOKE-style Metropolis-Hastings MCMC bitvector synthesizer (`--engine mcmc`) and a pluggable untrusted LLM adapter (`--engine llm` / `--engine hybrid`) with strict pure-AST gating (zero arbitrary C execution), bounded stdout/stderr & candidate caps, Z3 QF_BV CEGIS counterexample feedback, and F\* LRAT + solver-free replay verification.
- **Track 2 — Compute Kernel Library & Benchmarks (`pulse-opt compute-verify`, `benchmarks/compute_challenge/`)** (`pulse_opt/compute_kernels.py`, `pulse_opt/cli.py`):
  - Expands beyond byte scanning to 12 F\* LRAT-verified compute kernels across 3 domains with reproducible Apple M5 Max ABBA/BAAB confirmation benchmarks:
    - Integer compression: `varint_len_u32` (**2.51x WIN**), `varint_decode_u32` (branchless 5B LEB128 decode), `bitunpack_4bit_16` (**2.69x WIN**, `41 -> 8 insns`), `delta_decode_u32x4`.
    - Quantization (`llama.cpp` integer cores): `dequant_q4_0_i8x32` (**1.34x WIN**), `unpack_q4_k_scales` (**1.53x WIN**, `42 -> 16 insns`), `dot_q8_0_i8x4` (**3.27x WIN**, `7 -> 5 insns`).
    - Hashing, checksums & crypto: `crc32c_u32` (**21.15x WIN**, `106 -> 2 insns`), `xxh32_avalanche`, `xxh64_avalanche`, `chacha20_qr`, `siphash_round`.
- **Track 3 — x86-64 Machine-Code Verification (`verify-asm` for Scalar + SSE2/AVX2/AVX-512)** (`pulse_opt/asm_verify_x86.py`, `pulse_opt/asm_verify.py`):
  - Adds proof-grade x86-64 ELF/Mach-O disassembly and QF_BV lifting (strict variable-length instruction contiguity, zero `.text` relocations, callee-saved + `rsp` protection, mutually exclusive pointer/integer register tracking, architectural partial-register rules, unconstrained `bsf`/`bsr` zero-input UB detection, exact `tzcnt`/`lzcnt` flags, ZMM0..15-scoped `vzeroupper`, 128-bit lane-independent `pshufb`/`vpshufb`, and 8/32/64-bit EVEX `{kN}`/`{kN}{z}` opmasks).
- **Track 4 — Zero-Friction Integrations** (`action.yml`, `pulse_opt/cargo_subcommand.py`, `llvm_plugin/`):
  - **GitHub Action (`action.yml`)**: Composite Action supporting `mode: scan | replay` with pinned `pulse-superopt` version, SHA-pinned `actions/setup-python`, and `$GITHUB_STEP_SUMMARY` Markdown reports.
  - **`cargo-pulse-opt`**: Cargo subcommand (`cargo pulse-opt scan | suggest | replay`) installed alongside `pulse-superopt` / `pulse-opt`.
  - **LLVM 22 New Pass Manager PassPlugin (`llvm_plugin/PulseSuperoptPass.cpp`, `llvm_plugin/CMakeLists.txt`)**: Fail-closed early-pipeline (`registerPipelineEarlySimplificationEPCallback`) replacement plugin requiring exact SHA-256 matches on both LHS IR and non-mmap owned RHS bytes, strict triple/DataLayout/CallingConv/ABI checks, zero external global dependencies, and pre-commit staged verification.

## [1.0.0] - 2026-12-17

### Added
- **Profile-free candidate discovery (`pulse-opt scan`)** (`pulse_opt/repo_scan.py`, `pulse_opt/cli.py`):
  - Statically scans C, C++, and Rust repositories/files without runtime profiling to rank high-leverage byte-scan and classifier loops, rejecting symlinks (`lstat`) and enforcing a 1 MiB per-file cap, and emitting ready-to-run `pulse-opt suggest` / `suggest-rust` commands (`recommended_argv`, `shlex.join`).
- **Domain kernel library & benchmarks (`memchr2`/`memchr3`, digits, Base64, UTF-8)** (`pulse_opt/domain_kernels.py`, `benchmarks/domain_challenge/`):
  - Added reference C kernels and SWAR/SIMD synthesis targets for `memchr2_16`, `memchr3_16`, `first_non_digit16`, `any_non_base64_16`, `utf8_needs_multibyte16`, SWAR 8-digit decimal parsing (with little-endian guard), and SWAR 16B UTF-8 ASCII checks.
  - Added reproducible Apple M5 Max ABBA/BAAB domain benchmarks comparing scalar, `pulse-superopt` F\* LRAT NEON, and Rust `rustc` LLVM IR optimizations (`memchr2` 8.10x, `memchr3` 18.81x, digits 5.73x, Base64 10.02x, UTF-8 4.95x; Rust `memchr2` 7.53x, Rust UTF-8 4.66x).
- **Rust LLVM IR frontend (`pulse-opt suggest-rust`)** (`pulse_opt/rust_frontend.py`, `pulse_opt/cli.py`):
  - Lowers Rust `fn(&[u8]) -> bool | u32 | Option<usize>` (and fixed-width array references) via `rustc --edition=2021 --emit=llvm-ir`, synthesizes F\* LRAT-verified SWAR/NEON (including 2-nibble NEON TBL LUT) replacements, and emits solver-free replayable proof bundles with strict ABI/EH rejection and sanitized LHS/RHS IR hashes.
- **AArch64 machine-code verification (`pulse-opt verify-asm`)** (`pulse_opt/asm_verify.py`, `pulse_opt/cli.py`):
  - Bridges the IR-to-machine-code trust gap by disassembling compiled Mach-O and ELF object files (strict magic-byte detection, 4B instruction contiguity, zero `.text`/`__text` relocations, little-endian `raw_code_sha256`, uninitialized register/flag fail-closed, callee-saved register protection) and symbolically lifting both scalar AArch64 and AArch64 NEON instructions (`ldr`/`ld1`, `cmeq`/`cmgt`/`cmhi`/`cmhs`/`cmge`, `orr`/`and`/`eor`/`bic`/`orn`/`bsl`, `umaxv`/`uminv`/`addv`, `shrn`, `tbl`, `mov`/`fmov`, `cnt`, `rbit`, `clz`, `umin`/`umax`/`smin`/`smax`) to QF_BV SMT for Z3 equivalence verification against the proved IR.

### Changed
- **Pinned `PulseEquiv v0.8.0`** (`pulse_opt/checker_setup.py`, `.github/workflows/ci.yml`, `README.md`):
  - Updated pinned Linux x86-64 and macOS ARM64 verifier archives to `PulseEquiv v0.8.0` with SHA-256 verification (including native `rustc` LLVM IR attribute/metadata compatibility).

## [0.9.0] - 2026-12-17

### Added
- **Caller-side verification checklist & `bench-caller` command in `suggest` output** (`pulse_opt/caller_harness.py`, `pulse_opt/cli.py`):
  - `suggest` now emits `caller_checklist` (both in CLI output and `result.json`) explicitly stating the proved scope (fixed-width `W`-byte kernel only), caller obligations (remaining buffer length `>= W`, pointer advancement / tail handling, end-to-end perf confirmation), and a ready-to-run `pulse-opt bench-caller` command.
- **CBMC caller harness generation (`pulse-opt suggest --emit-cbmc-harness`)** (`pulse_opt/caller_harness.py`, `pulse_opt/cli.py`):
  - Emits a standalone, portable C11 `caller_cbmc_harness.c` tailored to the kernel's reduction kind (`any` / `first` / `count` / `mask`) with exact `malloc(len)` bounds so `cbmc --bounds-check --pointer-check --unwinding-assertions` verifies both over-read safety and scalar-tail equivalence.
- **Automatic `CHANGELOG.md` release notes in GitHub Releases** (`.github/workflows/release.yml`):
  - `release.yml` now extracts the version's section from `CHANGELOG.md` and publishes it directly as the GitHub Release body instead of an empty link-only note.

### Changed
- **Clearer `replay` and `bench` diagnostic messages** (`pulse_opt/cli.py`):
  - `replay` cross-OS/arch message now explains clearly: `Equal (replayed; verified by current checker — binary differs from proving host, expected across OS/arch)` (plus `checker_id_differs_note` in `--json`).
  - `bench` `INCONCLUSIVE` lines now explain `canary_drop=XX.X%: host CPU noisy/throttled; re-run under lower load or higher --blocks` and remind users to confirm end-to-end gains with `bench-caller`.

## [0.8.2] - 2026-12-17

### Fixed
- **P1 `build --require-perf` crash (`KeyError: 'scan_lhs_body'`)** (`pulse_opt/build_driver.py`):
  - Unified benchmark driver rendering in `build_driver.py` onto `bench.render_driver_c()` instead of formatting `DRIVER_TEMPLATE` directly with legacy arguments; added cold and warm-cache CLI regression tests.
- **P1 `suggest-span-count` guarantee scope & `--assume-additive`** (`pulse_opt/span_opt.py`, `pulse_opt/cli.py`):
  - Default output now clearly reports `BLOCK-VERIFIED ONLY (full-length additivity UNPROVED)` with `guarantee_scope: "block_only"`, `full_length_verified: false`, and explicit `UNPROVED` assumptions in `assurance` so saturating or non-additive counters are never misreported as full-length verified.
  - Added `--assume-additive` for callers that explicitly assert arbitrary-length count additivity.
- **Clang-free & solver-free `replay` / `replay-span` in CI** (`pulse_opt/toolchain.py`, `pulse_opt/cli.py`, `README.md`):
  - Pure bundle replay (`replay` without `--source` and `replay-span`) now resolves `PulseEquiv` via `resolve_pulse_equiv_root()` without probing for `clang` or `llvm-objdump`, and isolates child `PATH=/usr/bin:/bin` internally; updated `README.md` so venv installations are not shadowed.
- **Portable relative paths & sanitized LLVM `source_filename`** (`pulse_opt/ir_pipeline.py`, `pulse_opt/cli.py`, `pulse_opt/bench.py`):
  - Normalized `ModuleID` and `source_filename` in emitted `.ll` files to logical names (`pulse_opt_target.c`) and made on-disk `result.json` / `perf_record.json` store output-relative paths and compiler basenames so committed bundles never leak host/home/temp paths.

### Added
- **Semantic drift verification (`pulse-opt replay --source ... --fn ... --prove-drift`)** (`pulse_opt/cli.py`):
  - When `--source` IR hash differs due to a semantics-preserving refactor (e.g. extracting an inline `ctz` helper), `--prove-drift` proves F\* LRAT equivalence against the bundle IR (`source_bound_mode: "semantic_lrat"`), while still rejecting non-equivalent edits fail-closed.
- **Short-run regression detection in `bench` & `any`-vs-`first` guidance** (`pulse_opt/bench.py`, `pulse_opt/cli.py`):
  - Added `short_runs_1_16B` (`--short-runs`) to default `bench` scenarios and added `caller_guidance` for `any` kernels advising `--reduction first` + `bench-caller` for short-string callers.
- **R1 fail-closed regression matrix, `suggest` `timings_ms`, Astral `ty` CI type checking, & Zen 5 AVX-512 native confirmation** (`pulse_opt/`, `.github/workflows/ci.yml`, `benchmarks/oss_challenge/`):
  - Added 11-case R1 unsupported-IR fail-closed matrix, per-phase `timings_ms` in `suggest`, `ty check` (0 errors) in CI, `tmtpy` mutation coverage (0 survivors on `r1_refine`/`k2_store`/`tv_validate`), native AMD Ryzen 9 9950X AVX-512 confirmation benchmarks, and clarified the `simdjson` 32B clean-block comparison scope.

## [0.8.1] - 2026-12-17

### Changed
- **Pinned `PulseEquiv v0.7.0`** (`pulse_opt/checker_setup.py`, `README.md`, `benchmarks/oss_challenge/README.md`):
  - Updated pinned Linux x86-64 and macOS ARM64 verifier archives to `PulseEquiv v0.7.0` with SHA-256 verification (`@llvm.aarch64.neon.addp.*` and constant-lane `extractelement` support).
  - Enables direct F\* LRAT equivalence proofs (`Equal (checked+replayed)`) against hand-written `simdjson` ARM64 NEON (`vpaddq_u8` bitmask) kernels (`20 -> 14 insns`, `-30%` code size, `+44.14%` throughput).

## [0.8.0] - 2026-12-17

### Added
- **Arbitrary-length SIMD byte-class counting (`pulse-opt suggest-span-count`)** (`pulse_opt/span_opt.py`, `pulse_opt/cli.py`):
  - Synthesizes arbitrary-length `size_t fn(const uint8_t *p, size_t len)` count loops (16B/32B SIMD blocks + scalar tail) with F\* LRAT block equivalence proof + F\* LRAT 2-block additivity proof (`count(x ++ y) == count(x) + count(y)`) + concrete boundary checks.
- **Single-load simultaneous multi-mask fusion (`pulse-opt fuse-scans --mode mask`)** (`pulse_opt/fuse_scans.py`, `pulse_opt/cli.py`):
  - Fuses 2..4 16B lane-mask functions (e.g. JSON `quote`, `backslash`, `structural`) into one single-load `uint64_t` kernel (16 bits per mask) and F\* LRAT proves every 16-bit lane projection (`322 -> 51 insns`, `-84.2%` on 3 JSON Stage-1 masks).
- **Stateful carry-in/carry-out SIMD block synthesis (`pulse-opt suggest-stateful`)** (`pulse_opt/stateful_opt.py`, `pulse_opt/cli.py`):
  - Automatically classifies and synthesizes branchless 16B stateful block scanners returning `(carry_out << 16) | lane_mask16` for `toggle_prefix_xor` (JSON `in_string` / CSV quotes, `83 -> 23 insns`) and `escape_parity` (JSON backslash escape chains, `84 -> 31 insns`), proving both 16B block equivalence and 32B 2-block state-transition composition via F\* LRAT + solver-free replay.

## [0.7.0] - 2026-12-17

### Added
- **Unified reduction synthesis (`pulse-opt suggest --reduction auto|any|first|count|mask`)** (`pulse_opt/g1_synth.py`, `pulse_opt/cli.py`):
  - Mixed-lane truth-table probing disambiguates `first(P)` vs `count(!P)` vs `match_mask(P)` vs `any_true(P)` / `all_false(P)` automatically.
  - Added **byte-class counting (`count_match`)** SIMD synthesis for 16B/32B/64B: AArch64 NEON (`vandq_u8(..., 1) + vaddvq_u8` and `vshrn_n_u16 + popcountll >> 2`) and x86-64 SSE2/AVX2/AVX-512 (`popcount(movemask/k-mask)`), all F\* LRAT verified.
  - Added **dense bitmask (`match_mask`)** SIMD synthesis for 16B/32B: AArch64 NEON (`vshrn_n_u16` bit-gather) and x86-64 (`movemask` / `k-mask`), all F\* LRAT verified.
  - Expanded **32B/64B AArch64 NEON** synthesis with separated per-chunk classifiers (`single`, `multi`, `two_nibble_lut`) x reductions (`any_umaxv`, `any_shrn`, `first_pos`, `count_addv`, `count_shrn_popcnt`, `match_mask_shrn`) without premature OR-collapsing.
  - Automatic `-fno-vectorize -fno-slp-vectorize` LHS IR fallback when Clang `-O3` auto-vectorization injects `poison` shufflevector operands into scalar LHS loops (preserving `-O3` machine-code metrics and recording `lhs_ir_mode`).
- **Piecewise-affine + constant-default output-buffer transforms** (`pulse_opt/outbuf_opt.py`):
  - `suggest-transform` now classifies and synthesizes up to 3 disjoint `(b + delta) mod 256` intervals with a constant default (e.g. Hex char -> nibble `0..15` / `0xFF`) via NEON `vbslq_u8`, AVX-512 `mask_add`, and pure SSE2/AVX2 bit-select, F\* LRAT verified.

### Fixed
- **Reduction-aware `bench` drivers (`any` / `first` / `count` / `mask`)** (`pulse_opt/bench.py`):
  - Fixed `first_pos` benchmarking semantics (`if (r < W) return pos + r;` with exact-byte sweep assertion instead of boolean interpretation) and added full-buffer accumulation drivers for `count_match` and `match_mask`.
- **Explicit constant-folding branches & higher default symbolic fuel** (`pulse_opt/g1_synth.py`, `pulse_opt/cli.py`):
  - Constant-folding now handles all 5 reduction kinds explicitly and rejects unknown kinds; default `suggest` symbolic fuel raised to `max(256, bytes * 8)`.

## [0.6.2] - 2026-12-17

### Fixed
- **Clean `suggest-span` diagnostics & exit codes** (`pulse_opt/span_opt.py`, `pulse_opt/cli.py`):
  - Non-`bool` arbitrary-length targets (e.g. `size_t`-returning index scans) now exit cleanly with code `4` and an actionable message instead of a raw Python traceback.
  - `suggest-span` now records `emit_ll` / `prove-span` / `replay-span` failures in `verifier_errors` and exits with code `2` when 0 candidates verify due to verifier errors.
- **Cold-start `clang --version` probe timeout** (`pulse_opt/toolchain.py`):
  - Raised `_probe_executable` timeout from `5s` to `20s` to prevent false `no working clang found` failures on cold-start CI containers.

### Added
- **Reproducible External OSS Benchmark Challenge** (`benchmarks/oss_challenge/`, `README.md`):
  - Added pinned, visually audited kernel extractions and ABBA/BAAB head-to-head benchmarks for `cJSON`, `picohttpparser`, and `simdjson` (including F\* LRAT-proved 32B NEON `+44.14%` over `simdjson`'s hand-written ARM64 `vpaddq_u8` bitmask fast path and `+393.16%` over `picohttpparser`'s 8x-unrolled ARM64 scalar loop).

## [0.6.1] - 2026-12-17

### Added
- **Hit-distance run-length sweep & break-even reporting in `pulse-opt bench`** (`pulse_opt/bench.py`, `pulse_opt/cli.py`):
  - Added `--sweep-runs [0,4,8,16,32,64,4096]` to sweep clean run lengths before a hit byte using ABBA/BAAB confirmation, emitting per-run speedup/95% CI and automatically computing `break_even_run_bytes`.
- **Multi-backend `pequiv-suite.py` config generator (`pulse-opt emit-suite`)** (`pulse_opt/suite_gen.py`, `pulse_opt/cli.py`):
  - Automatically discovers scan functions and scalar fallback macros (e.g. `FEMU_SCALAR_SCANS`, `PTOK_SCALAR_SCANS`) in multi-backend SIMD headers and emits a `schema_version: 1` JSON suite (`neon=scalar`, `sse2=scalar`, `neon=sse2`) directly consumable by `PulseEquiv`'s `tools/pequiv-suite.py`.

## [0.6.0] - 2026-12-17

### Added
- **Pinned `PulseEquiv v0.6.2` with bundled `pair-checker` & `span-checker`** (`pulse_opt/checker_setup.py`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`):
  - Updated pinned Linux x86-64 and macOS ARM64 verifier archives to `PulseEquiv v0.6.2` (`replay_ready: true`, `span_replay_ready: true` out of the box) and updated `verification/golden_bundles/pair_ascii16_swar`.
  - Clean-environment release smoke test in `release.yml` now installs the built wheel, runs `setup-checkers`, `doctor`, solver-free golden `replay`, and asserts `>= 1` verified candidate on Zen 5 `suggest`.
- **Clang AST-based use-site discovery & caller-level Translation Validation** (`pulse_opt/ast_usesite.py`, `pulse_opt/build_driver.py`):
  - Uses `clang -Xclang -ast-dump=json` (zero third-party deps) to match direct `FunctionDecl` calls, rejecting shadowed local function pointers, member calls, chained comparisons, and macro expansions, and passes enclosing caller function names to `build --validate-tu` for caller-level F\* LRAT Translation Validation.
- **Multiversion final dispatcher ISA audit (SF-4)** (`pulse_opt/multiversion.py`):
  - Recompiles the generated multiversion dispatcher header under baseline `x86-64` and disassembles the resolver and every clone via `llvm-objdump` to verify zero AVX/AVX-512 leakage (`dispatcher_verified: true`, `isa_audit`).
- **Unified assurance-level schema (SF-3)** (`pulse_opt/assurance.py`):
  - Standardized `assurance: {level, scope, verifier, assumptions}` (`sampled` / `solver_checked` / `certificate_checked` / `inductive_checked`) across `suggest`, `replay`, `multiversion`, `tv-validate`, `guarded-opt`, `fuse-scans`, and `suggest-span-transform`.
- **2-block separability F\* LRAT proof for Span-Transform** (`pulse_opt/span_opt.py`):
  - Machine-checks `T(x ++ y) == T(x) ++ T(y)` over `2*W` bytes via F\* LRAT + solver-free replay (`separability_2block_proved: true`).
- **Real-world DX & CI workflow upgrades** (`pulse_opt/toolchain.py`, `pulse_opt/cli.py`):
  - `pulse-opt doctor`: inspects resolved `clang`, `llvm-objdump`, `PulseEquiv`, `pair-checker`, `span-checker`, `cadical`, and `z3` paths/versions.
  - `pulse-opt bench-caller --cmd-old ... --cmd-new ...`: interleaved ABBA/BAAB end-to-end caller benchmarking with 95% bootstrap CI.
  - `pulse-opt suggest --all-fns / --fn-regex / --fail-on-improvement`: batch-scan headers in CI and exit `10` when verified improvements are found; accepts existing empty `--out` directories without `--force`.
  - `pulse-opt replay`: re-verifies LRAT under the current checker when `checker_id` differs (strict pinning via `--pin-checker` with `reprove` hint), adds `--source FILE --fn FN` IR source-drift detection (exit `3`), and prints target triple.
  - Robust toolchain discovery: probes `clang --version` / `llvm-objdump --version` to skip broken PATH shims (e.g. stale `~/.swiftly/bin/clang`), adds `PULSE_OPT_OBJDUMP`, and reports clean 2-line `ToolchainError` messages (exit `2`).

## [0.5.1] - 2026-12-16

### Fixed
- **R1 directional refinement `noreturn` UB soundness** (`pulse_opt/r1_refine.py`): parse trailing function attributes and module-level `attributes #N = { ... }` groups, modeling returning from a `noreturn` function as immediate UB so adding `noreturn` on RHS is always `Refuted (sat)` (and unresolved `#N` references fail closed).
- **Translation Validation private literal/constant & attribute preservation** (`pulse_opt/tv_validate.py`): stop skipping `@.str*` / `@__const.*` in `_extract_module_globals` and verify referenced `#N` attribute groups for non-target functions so unintended output changes in non-target functions are reliably rejected.
- **First-run checker diagnostics & non-zero exit codes** (`pulse_opt/checker_setup.py`, `pulse_opt/cli.py`): report `status: "incomplete_missing_checkers"` (with `replay_ready: false`, `missing_checkers`, and exit code `2` unless `--allow-partial`) when `pair-checker`/`span-checker` are absent from the downloaded `PulseEquiv` archive, and make `pulse-opt suggest` exit non-zero (`2`) when verifier errors leave zero verified candidates.

## [0.5.0] - 2026-12-16

### Added
- **Final-Artifact Translation Validation (`pulse_opt/tv_validate.py`, `pulse-opt tv-validate`, `pulse-opt build --validate-tu`)**:
  - Compiles both the original and patched translation units under the exact normalized user compiler flags (without silently disabling strict aliasing), proves function-level IR equivalence via F\* LRAT + solver-free replay, verifies that non-target functions and module-level globals are unchanged, and records `output_sha256` in `popt-build-report-v1`.
  - Fail-closed fallback: if TU validation fails (including unsupported use-site-only rewrites), reverts to the unpatched source and downgrades build decisions to `tv_rejected` so derived PGS certificates never claim unvalidated patches.
- **Runtime-Guarded Conditional Optimization (`pulse_opt/guarded_opt.py`, `pulse-opt guarded-opt`)**:
  - Synthesizes `if (guard) return fast; else return orig;` for explicit bitvector expressions or narrow-division shortcuts (`--divisor D --max-val M`) and proves **unconditional full-domain equivalence** via F\* LRAT + solver-free replay.
  - Reports static instruction/byte costs and expected cost across hit rates (0%–100%) with break-even hit rate, rejecting undeclared variables and unsound guards.
- **Proved Multi-Scan Fusion (`pulse_opt/fuse_scans.py`, `pulse-opt fuse-scans`)**:
  - Fuses 2–4 read-only byte-scan predicates on the same buffer into a single-pass shared-load SIMD kernel (AArch64 NEON, x86-64 SSE2/AVX2/AVX-512) returning a packed bitmask (`193 -> 30` insns on M5 Max 3-scan 16B; `267 -> 14` insns on Zen 5 2-scan 64B).
  - Independently proves every projection `((fused(p) >> i) & 1U) == (scan_i(p) != 0U)` via F\* LRAT + solver-free replay, and emits an overflow-safe arbitrary-length `_span` wrapper with a scalar tail loop.
- **Compiler-Upgrade Optimization Maintenance (`pulse_opt/maintain.py`, `pulse-opt maintain`)**:
  - Audits persistent `ProofCache` entries against the current Clang/PulseEquiv toolchain, verifying stored `c_code` IR binding and classifying every entry as `KEEP`, `REPROVE` (with atomic `--apply`), `RETIRE` (Backend-Undo / non-improving, with safe `--prune-retired` archival), `RESEARCH`, or `INVALID`.

## [0.4.0] - 2026-12-16

### Added
- **Pure SSE2 16B & AVX2 32B output-buffer transforms** (`pulse_opt/outbuf_opt.py`):
  - Synthesizes pure SSE2 (`__m128i`) and pure AVX2 (`__m256i`, `avx512_insns == 0`) SIMD output-buffer transforms (`range_add`, `multi_range_add`, `xor_const`, `low_nibble_lut16`, `high_nibble_lut16`) proved via F\* LRAT `--out-param 1 --out-bytes 16|32 --out-init poison`.
- **Verified Multi-ISA Function Multiversioning** (`pulse_opt/multiversion.py`, `pulse-opt multiversion`):
  - Synthesizes & F\* LRAT-proves SSE2 / AVX2 / AVX-512 clones from a single portable scalar C kernel and emits a self-contained portable runtime dispatcher (`__builtin_cpu_supports`) with per-ISA solver-free proof bundles.
- **Conditional K2 E-Graph Rewriting** (`pulse_opt/egraph.py`, `pulse_opt/cli.py`):
  - `pulse-opt egraph --k2-store ... --precond 'x <= 255'` fires precondition-guarded K2 rules only with identity variable binding and proves the final rewrite under the exact `--precond` contract.
- **TMT-C Mutant Equivalence Prover & Counterexample Extractor** (`pulse_opt/mutant_prove.py`, `pulse-opt prove-mutant`):
  - Proves mutant equivalence via F\* LRAT (emitting a replayable bundle) or extracts a minimal concrete counterexample (`bytes_hex` + raw seed file) directly consumable by `targeted-fuzzing`.
- **Span-Index & Span-Transform Synthesis** (`pulse_opt/span_opt.py`, `pulse-opt suggest-span-index`, `pulse-opt suggest-span-transform`):
  - Arbitrary-length `size_t fn(const uint8_t *p, size_t len)` index scans (16B/32B/64B `first_pos` across NEON, SSE2, AVX2, AVX-512) and `void fn(const uint8_t *in, uint8_t *out, size_t len)` output-buffer transforms with F\* LRAT fixed-width block proofs and explicit `proof_scope` / `assumption_notice` / `block_verified_candidates`.
- **Ternary Logic & Narrow Division Synthesis** (`pulse_opt/ternlog_opt.py`, `pulse-opt ternlog`, `pulse-opt narrow-div`):
  - 3-input Boolean truth-table synthesis (`imm8` for `vpternlog` + NEON `vbslq_u8` `Ch`/`Maj` with F\* LRAT proof) and bounded unsigned division `x / d => (x * m) >> s` for `x <= max_val` proved via F\* LRAT.
- **PGS Bridge Derived Certificate & PMU-Feedback K2 Store** (`pulse_opt/pgs_bridge.py`, `pulse_opt/k2_store.py`):
  - `pulse-opt build --evidence pal-derived --emit-pgs-derived-cert` chains verified PAL contracts with F\* LRAT bundle hashes (`popt-pgs-bridge-v1`) for downstream `pgs-cc`.
  - `k2-learn --perf` records hardware speedup/IPC/branch-miss PMU metrics and ranks K2 rules by empirical win rate.
- **Performance gate policy** (`pulse-opt build --perf-policy reject-regression|non-inferior|win`).

### Fixed
- **Use-site call-site patching precedence safety** (`pulse_opt/build_driver.py`): replaced left-boundary blacklist with a strict syntactic allowlist so chained/higher-precedence expressions such as `x < fn(p) != 16`, `x == fn(p) != 16`, or `obj.fn(p) != 16` are never mis-rewritten.
- **Semantic compiler flag propagation & cache binding** (`pulse_opt/build_driver.py`): capture `-funsigned-char`, `-fsigned-char`, `-fwrapv`, `-fno-wrapv`, `-fstrict-aliasing`, `-fno-strict-aliasing`, `-fshort-enums`, `-fshort-wchar`, and `-std=...` into `pp_flags`, hash them into the preprocessed source cache key, and forward them to `_quick_perf_gate`.
- **Performance gate cache-hit distribution & negated use-site consistency** (`pulse_opt/build_driver.py`): persist `hit_set` in `ProofCache` and restore it on cache-hit `--require-perf`, and swap `safe_byte`/`hit_byte` for negated predicates (`eq16`/`eq0`).
- **Span-Transform proof-scope clarity** (`pulse_opt/span_opt.py`): explicitly label fixed-width block proof scope (`block_verified_candidates` + `assumption_notice`) so arbitrary-length separability assumptions are never overstated.
- **Multi-TU `-iquote` index shift, 64B `n_bytes` bench UB, `ne0`/`eq0` use-site wiring, `restrict` parameter matching, and atomic `reprove` publishing** (`pulse_opt/build_driver.py`, `pulse_opt/cli.py`, `pulse_opt/ir_pipeline.py`, `pulse_opt/reprove.py`, `pulse_opt/toolchain.py`).

## [0.3.0] - 2026-12-16

### Added
- **Pinned verifier setup, golden proof bundle, and solver-free `reprove`** (`pulse_opt/checker_setup.py`, `pulse_opt/reprove.py`):
  - `pulse-opt setup-checkers`: downloads and SHA-256 verifies pinned `PulseEquiv v0.5.0` binaries (`linux-x86_64`, `macos-arm64`) with strict tar traversal/symlink rejection and staged layout checks, auto-discovered by `toolchain.py`.
  - `pulse-opt reprove`: re-proves existing `pequiv-bundle-v1` / `pequiv-span-bundle-v1` bundles directly from `a.ll`/`b.ll` (preserving existing `cert.fst` when present) without re-searching, rejecting overlapping/ancestor output paths and symlinked IRs.
  - Tracked golden proof bundle (`verification/golden_bundles/pair_ascii16_swar`) and reusable `.github/actions/replay-bundles` Composite Action.
- **Arbitrary byte-set LUT & pure AVX2 32B synthesis** (`pulse_opt/g1_synth.py`, `pulse_opt/outbuf_opt.py`):
  - AArch64 simdjson-style 2-nibble NEON TBL bitmask LUT (`solve_two_nibble_lut`, `vtstq_u8(tbl(lo), tbl(hi))`) for arbitrary byte sets up to 8 row patterns.
  - Arbitrary x86-64 unsigned interval synthesis `[lo, hi]` across SSE2, AVX2, and AVX-512 (`[a-z]`, `isxdigit`, `isalnum`).
  - Pure AVX2 32-byte synthesis (`x86_avx2_ymm32__movemask`, `avx512_insns == 0`, gated to AVX2-capable CPUs such as `x86-64-v3`).
  - New output-buffer SIMD transform families: `low_nibble_lut16` / `high_nibble_lut16` (NEON `vqtbl1q_u8`, e.g. hex encoding) and `multi_range_add` (up to 4 disjoint ranges, e.g. `swapcase` 238->16 insns on M5 Max, 214->13 insns on Zen 5).
- **Generalized Span induction** (`pulse_opt/span_opt.py`, `pulse_opt/pal_contract.py`):
  - Cross-architecture Span synthesis for both AArch64 and x86-64 (`--bytes 16|32`, `len < 2^63` F\* Span proof + solver-free replay).
  - PGS v3 `len_kind: "param"` region contract parsing (`ParamRegion`) and `suggest-span --pgs-cert` validation.
- **Drop-in `pulse-opt build` real-world upgrades** (`pulse_opt/build_driver.py`):
  - Automatic use-site fusion call-site patching (`--target-fn fn:ne16|eq16|lt16|ne0|eq0`) with strict operator-precedence boundary checks.
  - Wide kernel support (`--bytes 16|32|64`), `--evidence pal-derived --pgs-cert`, and fail-closed `--require-perf` hardware confirmation gate (applied on both synthesis and cache-hit paths).
- **K2 proved conditional rewrite rules & E-Graph Backend-Undo** (`pulse_opt/k2_store.py`, `pulse_opt/egraph.py`):
  - `pulse-opt k2-prove-rule`: proves unconditional or PGS-precondition-guarded bitvector rewrite rules via F\* LRAT + solver-free replay, with optional `--verify-precond-necessity` (distinguishing explicit `NotEqual` counterexamples from tool errors) and strict `validate_params` + bound-variable checks.
  - `pulse-opt egraph --k2-store`: applies proved rewrite rules via structural e-matching and reports real `clang -O3` `backend_undo`, `insn_delta`, and `code_bytes_delta`.

### Fixed
- `pulse_opt/k2_store.py`: track exact `total_insn_delta` and `samples` for `avg_insn_delta` instead of last-write-wins or stepwise rounding drift.

## [0.2.1] - 2026-12-16

### Fixed
- **`pulse-opt bench` driver compilation** (`pulse_opt/bench.py`): removed a duplicated `perf_event_open` summary block accidentally placed inside the `MISMATCH` branch before `iters` was declared, and parameterized the benchmark scan stride (`step_bytes`) from `result.json` `n_bytes` (16/32/64B).
- **`pulse-opt build --evidence user-asserted` safety guard** (`pulse_opt/build_driver.py`, `pulse_opt/cli.py`): refuse `--evidence user-asserted` unless at least one explicit `--target-fn` is provided (preventing silent window-read assumptions on auto-discovered functions), and always record/print `evidence`, `footprint_mode`, and `assumption_notice` in reports and stdout.
- Documentation alignment in `README.md` (benchmark table header and test suite count).

## [0.2.0] - 2026-12-16

### Added
- **32B / 64B Wide SIMD synthesis** (`pulse-opt suggest --bytes 16|32|64`):
  - AMD Zen 5 (`znver5`) AVX2 YMM32 (`32B`) and AVX-512 ZMM64 (`64B`) candidate families for ASCII and JSON-special byte predicates (`ascii64_avx512_zmm`: +1972.85% / 20.7x, `json64_avx512_zmm`: +2028.32% / 21.3x confirmed on Ryzen 9 9950X).
  - Apple Silicon (`apple-m5`) SWAR64 (`64B`) candidate synthesis.
- **Output-buffer SIMD transformation synthesis** (`pulse-opt suggest-transform`, `--bytes 16|64`):
  - Synthesizes and proves SIMD byte-buffer transforms (`tolower16` on M5 Max NEON / Zen 5 XMM16, `tolower64` on Zen 5 ZMM64, `xor16` on M5 Max NEON) using PulseEquiv `--out-param 1 --out-bytes N --out-init poison` F\* LRAT proofs and solver-free replay.
  - Enforces an explicit disjoint `restrict` input/output and 16-byte-aligned output contract.
- **Zero-dependency built-in CEGIS adapter** (`pulse-opt cegis --adapter builtin`):
  - Local bitvector candidate generator (`pulse_opt/cegis_adapter.py`) requiring no external LLM API or third-party packages; synthesizes e.g. `(y ^ ((x ^ y) & m))` from `((x & m) | (y & (~m)))` in 1 round with F\* LRAT proof and solver-free replay.
- **AMD Ryzen 9 9950X real hardware confirmation results** documented in `README.md` (`json16_avx512_xmm` +512.86%, `ascii64_avx512_zmm` +1972.85%, `json64_avx512_zmm` +2028.32%).

### Fixed
- Release workflow (`release.yml`): pass `-R "$GITHUB_REPOSITORY"` to `gh release create` so the `github-release` job succeeds without a `.git` checkout.
- `pulse-opt cegis --adapter builtin`: works from outside the repository directory with an empty `PYTHONPATH` by invoking `sys.executable -m pulse_opt.cegis_adapter`.

## [0.1.1] - 2026-12-16

### Fixed
- Release workflow (`release.yml`): generate `SHA256SUMS.txt` outside `dist/` so `pypa/gh-action-pypi-publish` only sees wheel and sdist artifacts.

## [0.1.0] - 2026-12-16

### Added
- Initial public release of `pulse-superopt` (Apache-2.0, zero third-party Python dependencies, exposes `pulse-superopt` and `pulse-opt` CLI commands).
- **Kernel inspection & G1 SIMD/SWAR synthesis** (`inspect`, `suggest`, `replay`): F\*-extracted LRAT equivalence proofs and solver-free CI bundle replay for Apple Silicon (AArch64/NEON) and AMD Zen 5 (x86-64/SSE2/AVX2/AVX-512), including use-site fusion and PAL/PGS v3 proof-unlocked optimizations.
- **Arbitrary-length Span loop auto-SIMD** (`suggest-span`, `replay-span`): F\* Span induction proofs covering all lengths `len < 2^63` with solver-free replay.
- **Cross-project K2 knowledge transfer** (`k2-learn`): generalized rule extraction and reuse with mandatory F\* LRAT re-verification on every match.
- **E-Graph equality saturation & pluggable CEGIS** (`egraph`, `cegis`): symmetric 32/64-bit bitvector E-Graph and bounded subprocess CEGIS loop with AST sanitization, isolated staging, and Z3 formal counterexample fallback.
- **Drop-in verified build wrapper** (`build`): `--budget`, `--cached-only`, `--profile`, `--cpu`, `--objective pareto|size|speed`, and cryptographically bound persistent `ProofCache`.
- **Statistical hardware confirmation** (`bench --confirm`): ABBA/BAAB interleaved benchmarking with bootstrap CI and Linux `perf_event_open` hardware counter support (`pulse_opt/data/perf_linux.h`).
- **R1 directional refinement miter** (`refine`): `PEquiv.Refine.fst`-aligned QF\_BV miter (`unsat` checkable with standalone `z3 -smt2`).

[0.3.0]: https://github.com/t-k/pulse-superopt/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/t-k/pulse-superopt/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/t-k/pulse-superopt/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/t-k/pulse-superopt/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/t-k/pulse-superopt/releases/tag/v0.1.0
