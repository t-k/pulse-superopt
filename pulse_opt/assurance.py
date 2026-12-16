"""Unified assurance-level schema (SF-3) shared across all pulse-superopt commands.

Standardizes machine-readable proof/verification guarantees into four explicit tiers:
- `sampled`             : Finite concrete input testing only.
- `solver_checked`      : SMT/SAT solver verdict (e.g., Z3 QF_BV miter) without an independent proof checker.
- `certificate_checked` : Independent F*-extracted proof checker (LRAT) verified the fixed-width/bounded scope.
- `inductive_checked`   : Independent F*-extracted inductive proof checker (Span induction for all `len < 2^63`).
"""

from __future__ import annotations

ASSURANCE_LEVELS = frozenset({
    "sampled",
    "solver_checked",
    "certificate_checked",
    "inductive_checked",
})


def make_assurance(
    level: str,
    scope: str,
    assumptions: list[str] | None = None,
    *,
    verifier: str = "PulseEquiv F* LRAT",
) -> dict:
    """Construct a standardized `assurance` metadata block for JSON reports."""
    if level not in ASSURANCE_LEVELS:
        raise ValueError(f"invalid assurance level {level!r}; expected one of {sorted(ASSURANCE_LEVELS)}")
    return {
        "level": level,
        "scope": scope,
        "verifier": verifier,
        "assumptions": list(assumptions or []),
    }
