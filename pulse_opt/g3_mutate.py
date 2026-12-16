"""G3 constant & mask mutation synthesizer for narrow arithmetic and byte-range kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class MulShiftCandidate:
    divisor: int
    max_input: int
    multiplier: int
    shift: int
    c_expr: str


def synth_narrow_udiv_mul_shift(divisor: int, max_input: int = 65535) -> MulShiftCandidate | None:
    """Synthesize `(x * M) >> S` exact for all 0 <= x <= max_input via shift/multiplier search."""
    if divisor <= 1 or max_input < 1 or max_input > 0xFFFF:
        return None
    for shift in range(16, 32):
        base_m = (1 << shift) // divisor
        for delta in (0, 1, 2):
            m = base_m + delta
            if m <= 0 or m * max_input >= (1 << 32):
                continue
            # Fast domain-safe boundary screen
            if ((max_input * m) >> shift) != (max_input // divisor):
                continue
            if divisor <= max_input:
                if (((divisor - 1) * m) >> shift) != 0 or ((divisor * m) >> shift) != 1:
                    continue
            if all(((x * m) >> shift) == (x // divisor) for x in range(max_input + 1)):
                return MulShiftCandidate(
                    divisor=divisor,
                    max_input=max_input,
                    multiplier=m,
                    shift=shift,
                    c_expr=f"((x * {m}U) >> {shift}U)",
                )
    return None


def mutate_affine_byte_filter(
    target_fn: Callable[[int], bool],
    max_shift: int = 7,
) -> tuple[str, int, int, int] | None:
    """Search `((b >> sh) & mask) == val` or `(((b + add) & 0xff) & mask) == val` on 0..255."""
    if not (0 <= max_shift <= 7):
        raise ValueError(f"max_shift must be in [0, 7], got {max_shift}")
    truth = [bool(target_fn(b)) for b in range(256)]
    first_true = next((b for b in range(256) if truth[b]), None)
    if first_true is None:
        return None

    for sh in range(0, max_shift + 1):
        max_m = (1 << (8 - sh)) - 1
        for mask in range(0, max_m + 1):
            val = (first_true >> sh) & mask
            if all((((b >> sh) & mask) == val) == truth[b] for b in range(256)):
                return ("shr_mask_eq", sh, mask, val)

    for add in range(1, 256):
        for mask in range(1, 256):
            val = ((first_true + add) & 0xFF) & mask
            if all(((((b + add) & 0xFF) & mask) == val) == truth[b] for b in range(256)):
                return ("add_mask_eq", add, mask, val)

    return None
