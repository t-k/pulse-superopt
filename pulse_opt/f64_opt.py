"""Fixed-size binary64 kernels checked by PulseEquiv."""
from dataclasses import replace
import math
import struct
from pathlib import Path
import tempfile

from .cegis_plug import proof_input_paths
from .ir_pipeline import validate_c_identifier
from .reprove import validate_safe_out_dir
from .span_opt import _prove_generated_pair
from .toolchain import Toolchain, arch_for_cpu

OPS = ("f64_any_nan", "f64_any_neg_sign", "f64_count_gt", "f64_abs_buf", "f64_copysign_neg_buf")


def synthesize_f64_c(op: str, count: int, fn_name: str = "kernel", *,
                     thresh: float = 0.0, reference: bool = False) -> str:
    validate_c_identifier(fn_name, "fn_name")
    if op not in OPS or type(count) is not int or count not in (2, 4):
        raise ValueError("expected a binary64 operation and 2 or 4 elements")
    if not math.isfinite(thresh):
        raise ValueError("threshold must be finite")
    buf = op.endswith("_buf")
    sig = (f"void {fn_name}(const double *p, double *out)" if buf else
           f"uint32_t {fn_name}(const double *p)")
    lines = ["#include <stdint.h>", sig + " {"]
    if buf:
        mask = "& 0x7fffffffffffffffULL" if op == "f64_abs_buf" else "| 0x8000000000000000ULL"
        n = 1 if reference else 2
        if n == 2:
            lines.append("typedef uint64_t word __attribute__((vector_size(16)));")
        for i in range(0, count, n):
            lines.extend([f"{'word' if n == 2 else 'uint64_t'} v{i};",
                          f"__builtin_memcpy(&v{i}, p+{i}, sizeof v{i});",
                          f"v{i} = v{i} {mask};",
                          f"__builtin_memcpy(out+{i}, &v{i}, sizeof v{i});"])
    else:
        terms = []
        for i in range(count):
            if reference and op == "f64_count_gt":
                terms.append(f"(p[{i}] > {float(thresh).hex()})")
            elif reference:
                terms.append(f"(p[{i}] != p[{i}])" if op == "f64_any_nan" else f"!!__builtin_signbit(p[{i}])")
            else:
                lines.append(f"uint64_t v{i}; __builtin_memcpy(&v{i}, p+{i}, 8);")
                if op == "f64_count_gt":
                    # Negative encodings run backwards. Normalize a zero threshold
                    # and exclude the positive NaN interval in both cases.
                    bits = struct.unpack(">Q", struct.pack(">d", thresh or 0.0))[0]
                    if thresh < 0:
                        terms.append(f"((v{i} < {bits}ULL) & ((v{i} <= 0x7ff0000000000000ULL) | (v{i} >> 63)))")
                    else:
                        terms.append(f"((v{i} > {bits}ULL) & (v{i} <= 0x7ff0000000000000ULL))")
                elif op == "f64_any_nan":
                    terms.append(f"((v{i} << 1) > 0xffe0000000000000ULL)")
                else:
                    terms.append(f"v{i}")
        expr = (" + " if op == "f64_count_gt" else " | ").join(terms)
        if op == "f64_any_neg_sign" and not reference:
            expr = f"({expr}) >> 63"
        lines.append(f"return {expr};")
    return "\n".join([*lines, "}", ""])


def prove_f64_kernel(op: str, count: int, tc: Toolchain, out_dir: Path, *,
                     thresh: float = 0.0, cpu: str = "apple-m5") -> dict:
    tc = replace(tc, cpu=cpu, arch=arch_for_cpu(cpu))
    code = synthesize_f64_c(op, count, thresh=thresh)
    ref = synthesize_f64_c(op, count, thresh=thresh, reference=True)
    out = validate_safe_out_dir(out_dir, proof_input_paths(tc))
    out.mkdir(parents=True, exist_ok=True)
    bundle = Path(tempfile.mkdtemp(dir=out, prefix="f64-")) / "pair"
    ok, verdict = _prove_generated_pair(tc, ref, code, "kernel", count * 8, bundle, output=op.endswith("_buf"))
    return dict(op=op, count=count, thresh=thresh, verified=ok, lrat_verified=ok, verdict=verdict,
                bundle_dir=str(bundle) if ok else None, c_code=code, reference_c=ref,
                proof_scope="fixed_binary64_window", full_length_verified=False,
                assumptions=["IEEE binary64, default FP environment, exceptions unobserved",
                             "Readable aligned input and disjoint writable output of count doubles when applicable"])
