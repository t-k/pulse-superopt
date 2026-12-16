# pulse-opt

**pulse-opt** is a formally verified, targeted superoptimizer built on top of [PulseEquiv](https://github.com/t-k/pulse-equiv) and [Proof-Guided Sanitizer](https://github.com/t-k/proof-guided-sanitizer).

It synthesizes faster or smaller implementations for hot 16-byte kernels, use-site fused predicates, and arbitrary-length early-exit loops across **Apple Silicon (AArch64/NEON)** and **AMD Zen 5 (x86-64/SSE2/AVX2)**, verifies soundness with F*-extracted machine-checked LRAT proofs (`PEquiv.Footprint`, `PEquiv.Refine`, and Span strong induction for `len < 2^63`), confirms real hardware speedups via statistical ABBA/BAAB benchmarking, and transfers generalized optimization knowledge across projects (`K2`).

## CLI Workflow

```sh
# 1. Verify pinned toolchain (LLVM 22, PulseEquiv, CaDiCaL, Z3)
make doctor

# 2. Inspect a kernel or check for Backend-Undo against a candidate
./bin/pulse-opt inspect benchmarks/spike/spike_kernels.h \
  --fn baseline_first_non_ascii16 --use-site ne16

# 3. Automatically synthesize, filter, and prove optimizations (AArch64 or x86-64)
./bin/pulse-opt suggest benchmarks/spike/spike_kernels.h \
  --fn baseline_first_non_ascii16 --use-site ne16 --objective pareto --out build/out_u1

./bin/pulse-opt suggest test/fixtures/portable_scalar16.h \
  --fn portable_any_json_special16 --evidence user-asserted --cpu znver5 --out build/out_z5

# 4. Run independent hardware confirmation benchmarks (writes perf_record.json)
./bin/pulse-opt bench build/out_u1 --confirm

# 5. Replay a proof bundle in CI without any SAT solver
PATH=/usr/bin:/bin ./bin/pulse-opt replay \
  --bundle build/out_u1/bundle_00_swar_msb__any_swar

# 6. Automatically SIMD-vectorize arbitrary-length early-exit loops (proved for len < 2^63)
./bin/pulse-opt suggest-span my_loops.h --fn scalar_is_pure_ascii --out build/out_span
PATH=/usr/bin:/bin ./bin/pulse-opt replay-span --bundle build/out_span/span_bundle_00_swar_msb__any_swar

# 7. Cross-project K2 knowledge learning & transfer (every match re-proved by F* LRAT)
./bin/pulse-opt k2-learn build/out_u1 --store build/k2.json
./bin/pulse-opt suggest unseen_project.h --fn unseen_scan --evidence user-asserted \
  --k2-store build/k2.json --k2-only --objective size --out build/out_k2

# 8. E-Graph equality saturation for 32/64-bit bitvector & hash expressions (F* LRAT-proved)
./bin/pulse-opt egraph --expr '((x | y) - (x & y))' --width 32 --out build/out_eg

# 9. CEGIS loop with a pluggable local generator adapter (JSON stdin/stdout, F* LRAT-gated)
./bin/pulse-opt cegis --expr '((x & m) | (y & (~m)))' --params x,y,m \
  --generator './my_local_adapter.py' --max-rounds 4 --out build/out_cegis

# 10. Drop-in verified superoptimization build wrapper (persistent ProofCache, budget, profile, Zen 5 AVX-512)
./bin/pulse-opt build --budget 10s --profile perf.txt --cpu znver5 --objective pareto -- \
  clang -O3 -march=znver5 app.c -o app
PATH=/usr/bin:/bin ./bin/pulse-opt build --cached-only --require-proof -- \
  clang -O3 -march=znver5 app.c -o app

# 11. R1 directional refinement miter (PEquiv.Refine.fst: UB / poison / concrete, emits auditable miter.smt2)
./bin/pulse-opt refine --a signed_vs_wrap.c signed_add2 --b signed_vs_wrap.c wrap_add2 --out build/r1_cert
z3 -smt2 build/r1_cert/miter.smt2   # prints `unsat` and exits 0
```

> **Trust boundary for `pulse-opt cegis --generator`**: The `--generator` executable is a **trusted local adapter** running with the caller's OS privileges. Its emitted candidate expression (`rhs_expr`) is **untrusted**: it is parsed into a pure bitvector AST under total masked-shift semantics, filtered on concrete inputs, and gated by F*-extracted PulseEquiv LRAT proof + solver-free replay in an isolated staging directory before any bundle is published.

### PAL / Proof-Guided Optimization (`--evidence pal-derived`)

When a Proof-Guided Sanitizer v3 certificate (`pgs.cert.json`, optionally HMAC-SHA256 signed) certifies a constant read window, `pulse-opt` unlocks optimizations that standard `-O3` cannot legally emit:

```sh
./bin/pulse-opt suggest my_kernels.h --fn my_scalar_scan \
  --evidence pal-derived --pgs-cert build/kernels.cert.json --pgs-key-file pgs.key --out build/out_pal
```

## Verification & Testing

```sh
make test   # doctor + PICT (8 models) + TLA+ TLC + all 13 test suites (Phase 0..4 + Ext 1..5)
make spike  # Pre-Phase 0 proof & M5 Max A/A + confirmation benchmark suite
```
