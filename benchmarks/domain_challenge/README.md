# Domain Kernel Benchmarks (`memchr2/3`, Digits, Base64, UTF-8 — C & Rust)

Self-contained Apple M5 Max (`clang -O3 -mcpu=apple-m5` / `rustc -C opt-level=3 -C target-cpu=native`, ABBA/BAAB 35 blocks, canary-gated, 95% bootstrap CI) benchmarks comparing `-O3` scalar C and idiomatic Rust baselines against F\* LRAT-proved `pulse-superopt` NEON/SWAR candidates.

| Kernel | Language | `pulse-superopt` Winner | Machine-Code Proof (`verify-asm`) | 4096B Clean Speedup (95% CI) | Drop |
| --- | --- | --- | --- | --- | ---: |
| `c_memchr2_16` (`\r`/`\n`) | C (`-O3`) | `multi_cmp_or__first_pos` (11 NEON insns) | **`VERIFIED_ASM`** ($2^{128}$ inputs, 0.79s) | **+710.05%** (`[+704.46%, +716.58%]`, 8.10x) | 0.0% |
| `c_memchr3_16` (`"`/`\`/`\n`) | C (`-O3`) | `multi_cmp_or__first_pos` (12 NEON insns) | F\* LRAT (`Equal`) | **+1780.52%** (`[+1770.88%, +1792.21%]`, 18.81x) | 0.0% |
| `c_first_non_digit16` (`'0'..'9'`) | C (`-O3`) | `single_cmp__first_pos` (10 NEON insns) | **`VERIFIED_ASM`** ($2^{128}$ inputs, 0.78s) | **+472.50%** (`[+471.39%, +473.59%]`, 5.73x) | 0.0% |
| `c_any_non_base64_16` (`[A-Za-z0-9+/]`) | C (`-O3`) | `two_nibble_lut__any_umaxv` (15 NEON insns) | F\* LRAT (`Equal`) | **+901.55%** (`[+892.18%, +912.16%]`, 10.02x) | 2.9% |
| `c_utf8_ascii16` (UTF-8 ASCII fast-path) | C (`-O3`) | `swar_msb__any_swar` (5 SWAR insns) | **`VERIFIED_ASM`** ($2^{128}$ inputs) | **+395.21%** (`[+393.59%, +396.41%]`, 4.95x) | 0.0% |
| `rust_memchr2_16` (`s.iter().position(...)`) | Rust (`-C opt-level=3`) | `rust_neon_memchr2_first` (F\* LRAT) | F\* LRAT (`rustc` LLVM IR) | **+652.71%** (`[+645.00%, +663.21%]`, 7.53x) | 0.0% |
| `rust_utf8_ascii16` (`s.iter().any(...)`) | Rust (`-C opt-level=3`) | `rust_swar_msb16` (F\* LRAT) | F\* LRAT (`rustc` LLVM IR) | **+365.58%** (`[+363.03%, +370.08%]`, 4.66x) | 2.9% |

## Reproduce

```bash
python3 benchmarks/domain_challenge/run_domain_bench.py
```
