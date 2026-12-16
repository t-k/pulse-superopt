# Changelog

All notable changes to `pulse-superopt` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[0.2.1]: https://github.com/t-k/pulse-superopt/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/t-k/pulse-superopt/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/t-k/pulse-superopt/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/t-k/pulse-superopt/releases/tag/v0.1.0
