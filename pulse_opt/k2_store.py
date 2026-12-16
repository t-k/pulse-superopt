"""Phase 4: K2 Cross-Project Generalized Rule Store, Precondition Minimization, and Pareto Selection.

Trust model: K2 is strictly OUTSIDE the TCB. K2 rules propose concrete candidate C code for
unseen projects; every matched candidate MUST still pass F* Footprint + LRAT proof and
solver-free replay before adoption.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from .g1_synth import CandidateSpec, synthesize_candidates
from .pal_contract import ScalarPrecond
from .precond_prove import prove_guarded_u32_pair
from .toolchain import Toolchain, arch_for_cpu

K2_SCHEMA = "popt-k2-store-v1"
VALID_ARCHS = {"aarch64", "x86_64"}
VALID_SEM_KINDS = {"any_true", "all_false", "first_pos"}
VALID_HIT_CLASSES = {"empty", "full", "msb_only", "interval_le_3", "nibble_unique", "general"}


@dataclass(frozen=True)
class K2Rule:
    rule_id: str
    arch: str
    semantics_kind: str
    template: str
    reduction: str
    hit_set_class: str
    origin_fn: str
    avg_insn_delta: int

    def to_dict(self) -> dict:
        return asdict(self)


def classify_hit_set(hit_set: set[int]) -> str:
    if not hit_set:
        return "empty"
    if len(hit_set) == 256:
        return "full"
    if hit_set == set(range(0x80, 0x100)):
        return "msb_only"
    ordered = sorted(hit_set)
    ivs = 0
    prev = -2
    for b in ordered:
        if b != prev + 1:
            ivs += 1
        prev = b
    if 1 <= ivs <= 3:
        return "interval_le_3"
    if 1 <= len(hit_set) <= 16 and len({b & 0x0F for b in hit_set}) == len(hit_set):
        return "nibble_unique"
    return "general"


def _read_regular_nofollow_path(path: Path) -> bytes:
    if path.is_symlink():
        raise ValueError(f"refusing symlink K2 file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ValueError(f"cannot open regular file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _validate_rule_dict(item: object) -> K2Rule:
    if not isinstance(item, dict):
        raise ValueError("K2 rule entry must be a JSON object")
    required = {
        "rule_id",
        "arch",
        "semantics_kind",
        "template",
        "reduction",
        "hit_set_class",
        "origin_fn",
        "avg_insn_delta",
    }
    if not required.issubset(item.keys()):
        raise ValueError(f"K2 rule missing required fields: {sorted(required - set(item.keys()))}")
    for k in ("rule_id", "arch", "semantics_kind", "template", "reduction", "hit_set_class", "origin_fn"):
        if not isinstance(item[k], str) or not item[k]:
            raise ValueError(f"K2 rule field {k!r} must be a non-empty string")
    if item["arch"] not in VALID_ARCHS:
        raise ValueError(f"unsupported K2 arch: {item['arch']!r}")
    if item["semantics_kind"] not in VALID_SEM_KINDS:
        raise ValueError(f"unsupported K2 semantics_kind: {item['semantics_kind']!r}")
    if item["hit_set_class"] not in VALID_HIT_CLASSES:
        raise ValueError(f"unsupported K2 hit_set_class: {item['hit_set_class']!r}")
    delta = item["avg_insn_delta"]
    if not isinstance(delta, int) or isinstance(delta, bool):
        raise ValueError(f"K2 avg_insn_delta must be an int, got {delta!r}")
    return K2Rule(
        rule_id=item["rule_id"],
        arch=item["arch"],
        semantics_kind=item["semantics_kind"],
        template=item["template"],
        reduction=item["reduction"],
        hit_set_class=item["hit_set_class"],
        origin_fn=item["origin_fn"],
        avg_insn_delta=delta,
    )


def load_k2_store(store_path: Path, require_exists: bool = True) -> list[K2Rule]:
    if store_path.is_symlink():
        raise ValueError(f"refusing symlink K2 store: {store_path}")
    if not store_path.exists():
        if require_exists:
            raise ValueError(f"K2 store not found: {store_path}")
        return []
    raw = _read_regular_nofollow_path(store_path)
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid K2 store JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != K2_SCHEMA:
        raise ValueError(f"unsupported K2 store schema in {store_path}")
    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list):
        raise ValueError("K2 store 'rules' must be a JSON array")
    return [_validate_rule_dict(item) for item in raw_rules]


def save_k2_store(store_path: Path, rules: list[K2Rule]) -> None:
    if store_path.is_symlink():
        raise ValueError(f"refusing to write K2 store to symlink: {store_path}")
    parent = store_path.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / store_path.name
    if target.is_symlink():
        raise ValueError(f"refusing to write K2 store to symlink: {target}")
    payload = {
        "schema": K2_SCHEMA,
        "rules": [r.to_dict() for r in sorted(rules, key=lambda x: x.rule_id)],
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-k2-", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp_name, target)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def learn_rules_from_result(result_json_path: Path, store_path: Path) -> list[K2Rule]:
    """Extract generalized K2 rules from a verified `popt-result-v1` and merge under flock."""
    raw = _read_regular_nofollow_path(result_json_path)
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid result JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != "popt-result-v1":
        raise ValueError(f"expected popt-result-v1 object in {result_json_path}")

    cpu = data.get("cpu", "apple-m5")
    sem_kind = data.get("semantics_kind")
    origin_fn = data.get("fn")
    hclass = data.get("hit_set_class")
    verified = data.get("verified_candidates")
    if (
        not isinstance(cpu, str)
        or sem_kind not in VALID_SEM_KINDS
        or not isinstance(origin_fn, str)
        or not isinstance(verified, list)
    ):
        raise ValueError("malformed popt-result-v1 fields")

    arch = arch_for_cpu(cpu)
    if hclass not in VALID_HIT_CLASSES:
        # Backward compatibility for result.json created before hit_set_class was recorded
        hit_size = data.get("hit_set_size", -1)
        hclass = "msb_only" if hit_size == 128 else "interval_le_3"

    if store_path.is_symlink():
        raise ValueError(f"refusing symlink K2 store: {store_path}")
    store_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = store_path.parent.resolve() / f".{store_path.name}.lock"

    with lock_path.open("a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            existing = {r.rule_id: r for r in load_k2_store(store_path, require_exists=False)}
            added: list[K2Rule] = []
            for w in verified:
                if not isinstance(w, dict) or not isinstance(w.get("comparison"), dict):
                    raise ValueError("malformed verified_candidates entry")
                tmpl = w.get("template")
                red = w.get("reduction")
                delta = w["comparison"].get("insn_delta")
                if not isinstance(tmpl, str) or not isinstance(red, str) or not isinstance(delta, int) or isinstance(delta, bool):
                    raise ValueError("malformed candidate template/reduction/insn_delta")
                rid = f"{arch}:{sem_kind}:{hclass}:{tmpl}:{red}"
                rule = K2Rule(
                    rule_id=rid,
                    arch=arch,
                    semantics_kind=sem_kind,
                    template=tmpl,
                    reduction=red,
                    hit_set_class=hclass,
                    origin_fn=origin_fn,
                    avg_insn_delta=delta,
                )
                existing[rid] = rule
                added.append(rule)
            save_k2_store(store_path, list(existing.values()))
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    return added


def instantiate_k2_candidates(
    rules: list[K2Rule],
    arch: str,
    kind: str,
    hit_set: set[int],
    fn_name: str = "pulse_opt_cand",
) -> list[CandidateSpec]:
    """Instantiate only candidates authorized by matching K2 rules (for `--k2-only` transfer)."""
    hclass = classify_hit_set(hit_set)
    allowed_pairs = {
        (r.template, r.reduction)
        for r in rules
        if r.arch == arch
        and r.semantics_kind == kind
        and (r.hit_set_class == hclass or (hclass == "msb_only" and r.hit_set_class == "interval_le_3"))
    }
    if not allowed_pairs:
        return []
    all_cands = synthesize_candidates(kind, hit_set, fn_name=fn_name, arch=arch)
    return [c for c in all_cands if (c.template, c.reduction) in allowed_pairs]


def minimize_scalar_preconditions(
    source_path: Path,
    lhs_fn: str,
    rhs_fn: str,
    preconds: list[ScalarPrecond],
    tc: Toolchain,
    fuel: int = 32,
) -> list[ScalarPrecond]:
    """Inclusion-minimal precondition minimization (Astra MF-7 deletion-trial + fresh LRAT re-proof)."""
    kept = list(preconds)
    with tempfile.TemporaryDirectory(prefix="popt-k2-min-") as tmp_str:
        tmp = Path(tmp_str)
        ok0, _ = prove_guarded_u32_pair(source_path, lhs_fn, rhs_fn, kept, tmp / "full", tc, fuel=fuel)
        if not ok0:
            raise ValueError("initial precondition set did not prove equivalence")

        idx = 0
        trial_n = 0
        while idx < len(kept):
            trial = kept[:idx] + kept[idx + 1 :]
            trial_n += 1
            ok, _ = prove_guarded_u32_pair(source_path, lhs_fn, rhs_fn, trial, tmp / f"t_{trial_n}", tc, fuel=fuel)
            if ok:
                kept = trial
            else:
                idx += 1
    return kept


def pareto_frontier(items: list[tuple[tuple[int, int, int], object]]) -> list[tuple[tuple[int, int, int], object]]:
    """Return non-dominated items minimizing 3 objectives: (insn_count, vec_gpr_xfers, code_bytes).
    Equal objective tuples are both retained in deterministic order.
    """
    front: list[tuple[tuple[int, int, int], object]] = []
    for i, (obj_i, payload_i) in enumerate(items):
        dominated = False
        for j, (obj_j, _) in enumerate(items):
            if i == j:
                continue
            if (
                obj_j[0] <= obj_i[0]
                and obj_j[1] <= obj_i[1]
                and obj_j[2] <= obj_i[2]
                and obj_j != obj_i
            ):
                dominated = True
                break
        if not dominated:
            front.append((obj_i, payload_i))
    front.sort(key=lambda x: x[0])
    return front
