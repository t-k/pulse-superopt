"""Phase 4: K2 Cross-Project Generalized Rule Store, Precondition Minimization, and Pareto Selection.

Trust model: K2 is strictly OUTSIDE the TCB. K2 rules propose concrete candidate C code for
unseen projects; every matched candidate MUST still pass F* Footprint + LRAT proof and
solver-free replay before adoption.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeVar

_T = TypeVar("_T")

from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir, validate_params
from .egraph import C_BV_HELPERS, Expr, expr_vars, parse_expr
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
    samples: int = 1
    total_insn_delta: int | None = None
    confirmed_speedup_pct: float | None = None
    rhs_ipc: float | None = None
    perf_status: str | None = None
    bundle_dir: str | None = None

    def __post_init__(self) -> None:
        if self.total_insn_delta is None:
            object.__setattr__(self, "total_insn_delta", self.avg_insn_delta * self.samples)

    def to_dict(self) -> dict:
        item = asdict(self)
        if self.bundle_dir is None:
            del item["bundle_dir"]
        return item


@dataclass(frozen=True)
class ProvedRewriteRule:
    rule_id: str
    lhs_expr: str
    rhs_expr: str
    params: list[str]
    width: int
    preconds: list[str]
    bundle_dir: str | None
    bundle_digest: str | None
    preconds_necessary: bool = False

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


def _read_regular_nofollow_path(path: Path, *, dir_fd: int | None = None) -> bytes:
    if dir_fd is None and path.is_symlink():
        raise ValueError(f"refusing symlink K2 file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path if dir_fd is None else path.name, flags, dir_fd=dir_fd)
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
        if not isinstance(item[k], str) or not item[k].strip():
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
    samples = item.get("samples", 1)
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError(f"K2 samples must be a positive int, got {samples!r}")
    total_delta = item.get("total_insn_delta", delta * samples)
    if not isinstance(total_delta, int) or isinstance(total_delta, bool):
        raise ValueError(f"K2 total_insn_delta must be an int, got {total_delta!r}")
    return K2Rule(
        rule_id=item["rule_id"],
        arch=item["arch"],
        semantics_kind=item["semantics_kind"],
        template=item["template"],
        reduction=item["reduction"],
        hit_set_class=item["hit_set_class"],
        origin_fn=item["origin_fn"],
        avg_insn_delta=delta,
        samples=samples,
        total_insn_delta=total_delta,
        confirmed_speedup_pct=float(item["confirmed_speedup_pct"]) if item.get("confirmed_speedup_pct") is not None else None,
        rhs_ipc=float(item["rhs_ipc"]) if item.get("rhs_ipc") is not None else None,
        bundle_dir=_bundle_path(item.get("bundle_dir")),
        perf_status=str(item["perf_status"]) if item.get("perf_status") is not None else None,
    )


def _check_store_name(path: Path) -> None:
    if not path.name or path.name.startswith(".") or path.name.lower().endswith((".lock", ".tmp")):
        raise ValueError(f"reserved K2 store name: {path.name}")


def _store_bytes(store_path: Path, require_exists: bool, dir_fd: int | None) -> bytes | None:
    _check_store_name(store_path)
    try:
        info = os.stat(store_path if dir_fd is None else store_path.name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        if require_exists:
            raise ValueError(f"K2 store not found: {store_path}")
        return None
    if stat.S_ISLNK(info.st_mode):
        raise ValueError(f"refusing symlink K2 store: {store_path}")
    return _read_regular_nofollow_path(store_path, dir_fd=dir_fd)


def load_k2_store(store_path: Path, require_exists: bool = True, *, dir_fd: int | None = None) -> list[K2Rule]:
    raw = _store_bytes(store_path, require_exists, dir_fd)
    if raw is None:
        return []
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid K2 store JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != K2_SCHEMA:
        raise ValueError(f"unsupported K2 store schema in {store_path}")
    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list):
        raise ValueError("K2 store 'rules' must be a JSON array")
    _validate_rewrite_rules(data.get("rewrite_rules", []))
    return _validate_rules(raw_rules)


def _rule_key(rule: K2Rule) -> tuple[str, ...]:
    return rule.arch, rule.semantics_kind, rule.hit_set_class, rule.template, rule.reduction


def _validate_rules(items: list) -> list[K2Rule]:
    rules = [_validate_rule_dict(item) for item in items]
    if len({rule.rule_id for rule in rules}) != len(rules):
        raise ValueError("duplicate K2 rule ID")
    seen = set()
    for rule in rules:
        key = _rule_key(rule)
        if rule.rule_id not in (json.dumps(key, separators=(",", ":")), ":".join(key)) or key in seen:
            raise ValueError("mismatched or duplicate K2 rule identity")
        seen.add(key)
    return rules


def _bundle_path(value: str | None) -> str | None:
    if value is None:
        return None
    # Legacy relative paths have no recorded working directory.
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"expected absolute K2 bundle path: {value!r}")
    _check_no_symlinks_in_path(Path(value))
    return str(Path(value).resolve())


@contextmanager
def _locked_store(path: Path):
    _check_store_name(path)
    # Resolve only the parent. A symlink at the store itself must still be rejected.
    target = path.parent.resolve() / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
        with os.fdopen(os.open(f".{target.name}.lock", flags, 0o600, dir_fd=dir_fd), "r+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield target, dir_fd
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    finally:
        os.close(dir_fd)


def save_k2_store(
    store_path: Path,
    rules: list[K2Rule],
    rewrite_rules: list[ProvedRewriteRule] | None = None,
) -> None:
    with _locked_store(store_path) as (store_path, dir_fd):
        _save_k2_store_unlocked(store_path, rules, rewrite_rules, dir_fd=dir_fd)


def _save_k2_store_unlocked(
    store_path: Path,
    rules: list[K2Rule],
    rewrite_rules: list[ProvedRewriteRule] | None = None,
    *,
    dir_fd: int,
) -> None:
    prior = load_k2_store(store_path, require_exists=False, dir_fd=dir_fd)
    stored = load_rewrite_rules(store_path, require_exists=False, dir_fd=dir_fd)
    if rewrite_rules is None:
        rewrite_rules = stored
    if not isinstance(rules, list) or not all(isinstance(r, K2Rule) for r in rules):
        raise ValueError("invalid K2 rules")
    if rewrite_rules is not None and (not isinstance(rewrite_rules, list)
                                     or not all(isinstance(r, ProvedRewriteRule) for r in rewrite_rules)):
        raise ValueError("invalid K2 rewrite rules")
    items = [r.to_dict() for r in rules]
    previous_keys = {r.rule_id: _rule_key(r) for r in prior}
    for rule in _validate_rules(items):
        if rule.rule_id in previous_keys and previous_keys[rule.rule_id] != _rule_key(rule):
            raise ValueError("conflicting K2 rule identity")
    payload = {"schema": K2_SCHEMA, "rules": sorted(items, key=lambda item: item["rule_id"])}
    if rewrite_rules:
        validated = _validate_rewrite_rules([r.to_dict() for r in rewrite_rules])
        previous = {r.rule_id: r for r in stored}
        for rule in validated:
            if rule.rule_id in previous:
                _check_rewrite_update(previous[rule.rule_id], rule)
        payload["rewrite_rules"] = [r.to_dict() for r in sorted(validated, key=lambda r: r.rule_id)]
    tmp_name = f".tmp-k2-{uuid.uuid4().hex}"
    fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp_name, store_path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except FileNotFoundError:
            pass
        raise


def load_rewrite_rules(store_path: Path, require_exists: bool = False, *, dir_fd: int | None = None) -> list[ProvedRewriteRule]:
    """Load proved algebraic/conditional rewrite rules from a K2 store JSON."""
    raw = _store_bytes(store_path, require_exists, dir_fd)
    if raw is None:
        return []
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("schema") != K2_SCHEMA:
        raise ValueError(f"unsupported K2 store schema in {store_path}")
    if not isinstance(data.get("rules"), list):
        raise ValueError("invalid K2 rules")
    _validate_rules(data["rules"])
    return _validate_rewrite_rules(data.get("rewrite_rules", []))


def _rewrite_id(width: int, params: list[str], preconds: list[str], lhs: str, rhs: str) -> str:
    raw = json.dumps([width, params, preconds, lhs, rhs], separators=(",", ":"))
    return "rw_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _legacy_rewrite_id(width: int, params: list[str], preconds: list[str], lhs: str, rhs: str) -> str | None:
    # Valid guards cannot contain either delimiter. Bitwise OR is legal in expressions.
    if any(not _PRECOND_RE.fullmatch(cond) for cond in preconds) or "=>" in lhs or "=>" in rhs:
        return None
    raw = f"{width}|{','.join(params)}|{';'.join(preconds)}|{lhs}=>{rhs}"
    return "rw_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _check_rewrite_update(old: ProvedRewriteRule, new: ProvedRewriteRule) -> None:
    if (old.width, old.params, old.preconds, old.lhs_expr, old.rhs_expr) != (
            new.width, new.params, new.preconds, new.lhs_expr, new.rhs_expr):
        raise ValueError("conflicting K2 rewrite rule identity")


def _validate_rewrite_rules(items: object) -> list[ProvedRewriteRule]:
    out: list[ProvedRewriteRule] = []
    if not isinstance(items, list):
        raise ValueError("K2 rewrite_rules must be a JSON array")
    seen = set()
    for item in items:
        if not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key].strip() for key in ("rule_id", "lhs_expr", "rhs_expr")
        ):
            raise ValueError("invalid K2 rewrite rule or missing rule_id/lhs_expr/rhs_expr")
        params = item.get("params")
        preconds = item.get("preconds", [])
        if (not isinstance(params, list) or not isinstance(preconds, list)
                or not all(isinstance(x, str) and x.strip() for x in params + preconds)
                or type(item.get("width")) is not int or item["width"] not in (32, 64)
                or not isinstance(item.get("preconds_necessary", False), bool)
                or (item.get("bundle_digest") is not None and not isinstance(item["bundle_digest"], str))):
            raise ValueError("invalid K2 rewrite rule fields")
        validate_params(params)
        fields = (item["width"], params, preconds, item["lhs_expr"], item["rhs_expr"])
        rid = _rewrite_id(*fields)
        if item["rule_id"] != rid and item["rule_id"] != _legacy_rewrite_id(*fields):
            raise ValueError("mismatched K2 rewrite rule ID")
        if rid in seen:
            raise ValueError(f"duplicate K2 rewrite rule: {rid}")
        seen.add(rid)
        out.append(ProvedRewriteRule(
            rule_id=rid, lhs_expr=item["lhs_expr"], rhs_expr=item["rhs_expr"],
            params=params, width=item["width"], preconds=preconds,
            bundle_dir=_bundle_path(item.get("bundle_dir")), bundle_digest=item.get("bundle_digest"),
            preconds_necessary=item.get("preconds_necessary", False),
        ))
    return out


_PRECOND_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|<|>=|>|==|!=)\s*([A-Za-z_][A-Za-z0-9_]*|0x[0-9a-fA-F]+|[0-9]+)\s*$"
)


def _precond_to_c(cond: str, var_map: dict[str, str], width: int) -> str:
    m = _PRECOND_RE.match(cond)
    if not m:
        raise ValueError(f"invalid precondition syntax (expected `<param> <op> <const|param>`): {cond!r}")
    lhs, op, rhs = m.group(1), m.group(2), m.group(3)
    if lhs not in var_map:
        raise ValueError(f"unknown parameter in precondition: {lhs!r}")
    lhs_c = var_map[lhs]
    if rhs[0].isalpha() or rhs[0] == "_":
        if rhs not in var_map:
            raise ValueError(f"unknown RHS parameter in precondition: {rhs!r}")
        rhs_c = var_map[rhs]
    else:
        val = int(rhs, 0)
        max_v = (1 << width) - 1
        if val < 0 or val > max_v:
            raise ValueError(f"precondition constant out of {width}-bit range: {rhs!r}")
        rhs_c = f"{val}ULL" if width == 64 else f"{val}U"
    return f"({lhs_c} {op} {rhs_c})"


def _valid_bundle_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _prove_conditional_expr_pair(
    lhs: Expr,
    rhs: Expr,
    params: list[str],
    width: int,
    preconds: list[str],
    tc: Toolchain,
    bundle_out: Path | None = None,
    force: bool = False,
) -> tuple[str, str | None]:
    """Prove `preconds => (lhs == rhs)` via PulseEquiv F* LRAT + solver-free replay.

    Returns `("equal", digest)` if proved+replayed, `("not_equal", None)` if a counterexample
    was explicitly found by PulseEquiv, or `("error", None)` on compile/timeout/tool errors.
    """
    var_map = validate_params(params)
    ctype = "uint64_t" if width == 64 else "uint32_t"
    zero_lit = "0ULL" if width == 64 else "0U"
    guard_parts = [_precond_to_c(c, var_map, width) for c in preconds]
    guard_c = f"  if (!({' && '.join(guard_parts)})) return {zero_lit};\n" if guard_parts else ""
    sig = ", ".join(f"{ctype} {var_map[p]}" for p in params)
    a_c = f"#include <stdint.h>\n{C_BV_HELPERS}{ctype} popt_rule_fn({sig}) {{\n{guard_c}  return {lhs.to_c(width=width, var_map=var_map)};\n}}\n"
    b_c = f"#include <stdint.h>\n{C_BV_HELPERS}{ctype} popt_rule_fn({sig}) {{\n{guard_c}  return {rhs.to_c(width=width, var_map=var_map)};\n}}\n"

    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    with tempfile.TemporaryDirectory(prefix="popt-k2rule-") as tmp_str:
        tmp = Path(tmp_str)
        (tmp / "a.c").write_text(a_c, encoding="utf-8")
        (tmp / "b.c").write_text(b_c, encoding="utf-8")
        base = tc.clang_base_flags()
        for tag in ("a", "b"):
            r_cc = _run_bounded(base + ["-S", "-emit-llvm", str(tmp / f"{tag}.c"), "-o", str(tmp / f"{tag}.ll")], timeout=20)
            if r_cc.timed_out or r_cc.returncode != 0:
                return "error", None
        stage = tmp / "bundle"
        r_p = _run_bounded(
            [
                sys.executable,
                str(bundle_tool),
                "--root",
                str(tc.pulse_equiv_root),
                "prove-pair",
                "--a",
                str(tmp / "a.ll"),
                "popt_rule_fn",
                "--b",
                str(tmp / "b.ll"),
                "popt_rule_fn",
                "--bytes",
                "0",
                "--fuel",
                "64",
                "--emit-bundle",
                str(stage),
            ],
            timeout=60,
        )
        if r_p.timed_out:
            return "error", None
        verdicts = [line.strip() for line in r_p.stdout.splitlines() if line.strip().startswith("verdict:")]
        if r_p.returncode == 0 and verdicts == ["verdict: Equal (checked)"]:
            env_ns = dict(os.environ)
            env_ns["PATH"] = "/usr/bin:/bin"
            r_v = _run_bounded(
                [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(stage)],
                env=env_ns,
                timeout=30,
            )
            replay = [line.strip() for line in r_v.stdout.splitlines() if line.strip().startswith("verdict:")]
            if r_v.timed_out or r_v.returncode != 0 or replay != ["verdict: Equal (replayed)"]:
                return "error", None
            try:
                manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return "error", None
            digest = manifest.get("bundle_digest") if isinstance(manifest, dict) else None
            if not _valid_bundle_digest(digest):
                return "error", None
            if bundle_out is not None:
                publish_bundle_dir(stage, bundle_out, force=force)
            return "equal", digest
        # PulseEquiv exits with 1 for a replayed counterexample.
        if r_p.returncode == 1 and verdicts in (["verdict: NotEqual"], ["verdict: NotEqual (replayed)"]):
            return "not_equal", None
        return "error", None


_GENERATION = re.compile(r"rw_[0-9a-f]{16}(?:\.[0-9a-f]{32})?\.gen-[0-9a-f]{32}")


def _remove_unused_generation(directory: Path, rules: Sequence[K2Rule | ProvedRewriteRule]) -> None:
    try:
        if directory.is_symlink():
            return
        for rule in rules:
            if rule.bundle_dir is None:
                continue
            other = Path(rule.bundle_dir).resolve()
            # Compare identities to cover case aliases on case-insensitive volumes.
            if any(directory.samefile(p) for p in (other, *other.parents) if p.exists()):
                return
            if other.exists() and any(other.samefile(p) for p in directory.parents):
                return
        for child in directory.iterdir():
            if (child.name not in {"a.ll", "b.ll", "manifest.json", "proof.lrat"}
                    or child.is_symlink() or not child.is_file()):
                return
        shutil.rmtree(directory, ignore_errors=True)
    except (OSError, RuntimeError):
        # Cleanup must never compromise a published generation.
        return


def prove_and_store_rewrite_rule(
    lhs_str: str,
    rhs_str: str,
    params: list[str],
    width: int,
    preconds: list[str],
    store_path: Path,
    tc: Toolchain,
    *,
    bundles_dir: Path | None = None,
    verify_precond_necessity: bool = False,
) -> ProvedRewriteRule:
    """Prove a (possibly conditional) bitvector rewrite rule via F* LRAT and store in K2 store."""
    params = list(params)
    preconds = list(preconds)
    if width not in (32, 64):
        raise ValueError(f"width must be 32 or 64, got {width}")
    validate_params(params)
    lhs = parse_expr(lhs_str)
    rhs = parse_expr(rhs_str)
    lhs_vars = expr_vars(lhs)
    rhs_vars = expr_vars(rhs)
    used = lhs_vars | rhs_vars
    if not used.issubset(set(params)):
        raise ValueError(f"expression uses undeclared params: {sorted(used - set(params))}")
    if not rhs_vars.issubset(lhs_vars):
        raise ValueError(f"RHS introduces unbound variable(s) not present in LHS: {sorted(rhs_vars - lhs_vars)}")

    rid = _rewrite_id(width, params, preconds, lhs_str, rhs_str)
    with _locked_store(store_path) as (store_path, dir_fd):
        existing_k2 = load_k2_store(store_path, require_exists=False, dir_fd=dir_fd)
        existing_rw = {r.rule_id: r for r in load_rewrite_rules(store_path, require_exists=False, dir_fd=dir_fd)}
        owner = hashlib.sha256(os.fsencode(store_path)).hexdigest()[:32]
        prefix = f"{rid}.{owner}.gen-"
        if bundles_dir is not None:
            _check_no_symlinks_in_path(bundles_dir)
            bundles_dir = bundles_dir.resolve()
            if any(_GENERATION.fullmatch(part) for part in bundles_dir.parts):
                raise ValueError("cannot nest bundles inside a managed generation")
        b_out = bundles_dir / f"{prefix}{uuid.uuid4().hex}" if bundles_dir is not None else None
        created_dir = False
        try:
            status, digest = _prove_conditional_expr_pair(lhs, rhs, params, width, preconds, tc, bundle_out=b_out, force=False)
            if status != "equal":
                raise ValueError(f"rewrite rule could not be proved equal under F* LRAT ({status}): {lhs_str} => {rhs_str}")

            # Equal with force=False means exclusive publication succeeded.
            created_dir = b_out is not None
            previous = existing_rw.get(rid)
            if not _valid_bundle_digest(digest):
                raise ValueError("invalid proof bundle digest")
            if b_out is None and previous and previous.bundle_dir is not None:
                if not _valid_bundle_digest(previous.bundle_digest):
                    raise ValueError("invalid stored bundle digest")
                digest = previous.bundle_digest
            necessary = previous.preconds_necessary if previous else False
            if verify_precond_necessity and preconds:
                necessary = True
                for i in range(len(preconds)):
                    dropped = preconds[:i] + preconds[i + 1 :]
                    drop_status, _ = _prove_conditional_expr_pair(lhs, rhs, params, width, dropped, tc, bundle_out=None)
                    if drop_status != "not_equal":
                        necessary = False
                        break

            rule = ProvedRewriteRule(
                rule_id=rid,
                lhs_expr=lhs_str,
                rhs_expr=rhs_str,
                params=list(params),
                width=width,
                preconds=list(preconds),
                bundle_dir=str(b_out.resolve()) if b_out is not None else (previous.bundle_dir if previous else None),
                bundle_digest=digest,
                preconds_necessary=necessary,
            )

            if rid in existing_rw:
                _check_rewrite_update(existing_rw[rid], rule)
            existing_rw[rid] = rule
            _save_k2_store_unlocked(store_path, existing_k2, list(existing_rw.values()), dir_fd=dir_fd)
        except BaseException:
            if created_dir and b_out is not None:
                # A signal can arrive after replace committed but before save returned.
                try:
                    published = load_rewrite_rules(store_path, require_exists=True, dir_fd=dir_fd)
                    _remove_unused_generation(b_out, [*existing_k2, *published])
                except Exception:
                    pass
            raise
        # Published generations may still be referenced by other stores.
        return rule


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
        or not isinstance(origin_fn, str) or not origin_fn
        or not isinstance(verified, list)
    ):
        raise ValueError("malformed popt-result-v1 fields")

    arch = arch_for_cpu(cpu)
    if hclass not in VALID_HIT_CLASSES:
        # Backward compatibility for result.json created before hit_set_class was recorded
        hit_size = data.get("hit_set_size", -1)
        hclass = "msb_only" if hit_size == 128 else "interval_le_3"

    # Optionally ingest sibling `perf_record.json` (PMU / ABBA-BAAB hardware confirmation feedback)
    # Strictly binds perf_record cpu & fn to result.json and rejects NaN/Inf or mixed-regression candidates.
    perf_by_name: dict[str, tuple[float | None, float | None, str | None]] = {}
    perf_p = result_json_path.parent / "perf_record.json"
    if perf_p.is_file() and not perf_p.is_symlink():
        try:
            pdata = json.loads(_read_regular_nofollow_path(perf_p).decode("utf-8"))
            if (
                isinstance(pdata, dict)
                and pdata.get("schema") == "popt-perf-v1"
                and (pdata.get("cpu") is None or pdata.get("cpu") == cpu)
                and (pdata.get("fn") is None or pdata.get("fn") == origin_fn)
            ):
                for c in pdata.get("candidates", []):
                    cname = c.get("name")
                    scens = c.get("scenarios", [])
                    if not isinstance(cname, str) or not scens:
                        continue
                    has_regression = any(
                        isinstance(s.get("ci95_hi_pct"), (int, float))
                        and math.isfinite(float(s["ci95_hi_pct"]))
                        and float(s["ci95_hi_pct"]) < 0.0
                        for s in scens
                    )
                    wins = [
                        s
                        for s in scens
                        if s.get("status") == "WIN"
                        and isinstance(s.get("speedup_pct"), (int, float))
                        and math.isfinite(float(s["speedup_pct"]))
                    ]
                    if wins and not has_regression:
                        # Conservative worst-case WIN speedup across scenarios
                        chosen = min(wins, key=lambda s: float(s["speedup_pct"]))
                        pstat = "WIN"
                    else:
                        valid = [
                            s
                            for s in scens
                            if isinstance(s.get("speedup_pct"), (int, float))
                            and math.isfinite(float(s["speedup_pct"]))
                        ]
                        if not valid:
                            continue
                        chosen = min(valid, key=lambda s: float(s["speedup_pct"]))
                        pstat = "REGRESSION" if has_regression else str(chosen.get("status") or "NO_WIN")
                    hw = chosen.get("hw_counters") or {}
                    ipc_raw = hw.get("rhs_ipc")
                    ipc_val = float(ipc_raw) if isinstance(ipc_raw, (int, float)) and math.isfinite(float(ipc_raw)) else None
                    perf_by_name[cname] = (float(chosen["speedup_pct"]), ipc_val, pstat)
        except Exception:
            pass

    with _locked_store(store_path) as (store_path, dir_fd):
        existing = {r.rule_id: r for r in load_k2_store(store_path, require_exists=False, dir_fd=dir_fd)}
        added: list[K2Rule] = []
        for w in verified:
            if not isinstance(w, dict) or not isinstance(w.get("comparison"), dict):
                raise ValueError("malformed verified_candidates entry")
            tmpl = w.get("template")
            red = w.get("reduction")
            delta = w["comparison"].get("insn_delta")
            if not isinstance(tmpl, str) or not isinstance(red, str) or not isinstance(delta, int) or isinstance(delta, bool):
                raise ValueError("malformed candidate template/reduction/insn_delta")
            key = (arch, sem_kind, hclass, tmpl, red)
            rid = json.dumps(key, separators=(",", ":"))
            prev = existing.get(rid)
            if prev is None:
                legacy = existing.get(":".join(key))
                if legacy and _rule_key(legacy) == key:
                    rid, prev = legacy.rule_id, legacy
            if prev is not None:
                new_samples = prev.samples + 1
                prev_total = prev.total_insn_delta if prev.total_insn_delta is not None else prev.avg_insn_delta * prev.samples
                new_total = prev_total + delta
                avg_delta = round(new_total / new_samples)
            else:
                new_samples = 1
                new_total = delta
                avg_delta = delta
            cand_name = w.get("name")
            spd, ipc, pstat = perf_by_name.get(cand_name, (None, None, None)) if isinstance(cand_name, str) else (None, None, None)
            if prev is not None:
                if spd is None:
                    spd = prev.confirmed_speedup_pct
                if ipc is None:
                    ipc = prev.rhs_ipc
                if pstat is None:
                    pstat = prev.perf_status
            rule = K2Rule(
                rule_id=rid,
                arch=arch,
                semantics_kind=sem_kind,
                template=tmpl,
                reduction=red,
                hit_set_class=hclass,
                origin_fn=origin_fn,
                avg_insn_delta=avg_delta,
                samples=new_samples,
                total_insn_delta=new_total,
                confirmed_speedup_pct=spd,
                rhs_ipc=ipc,
                perf_status=pstat,
                bundle_dir=prev.bundle_dir if prev else None,
            )
            existing[rid] = rule
            added.append(rule)
        _save_k2_store_unlocked(store_path, list(existing.values()), dir_fd=dir_fd)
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
    matched_rules = {
        (r.template, r.reduction): r
        for r in rules
        if r.arch == arch
        and r.semantics_kind == kind
        and (r.hit_set_class == hclass or (hclass == "msb_only" and r.hit_set_class == "interval_le_3"))
    }
    if not matched_rules:
        return []
    all_cands = synthesize_candidates(kind, hit_set, fn_name=fn_name, arch=arch)
    selected = [c for c in all_cands if (c.template, c.reduction) in matched_rules]
    # Rank hardware-confirmed WIN rules with higher measured speedup first, then by avg_insn_delta
    def _rank_key(c: CandidateSpec) -> tuple[int, float, int]:
        r = matched_rules[(c.template, c.reduction)]
        is_win = 0 if r.perf_status == "WIN" else 1
        spd = -(r.confirmed_speedup_pct if r.confirmed_speedup_pct is not None else -1e9)
        return (is_win, spd, r.avg_insn_delta)

    selected.sort(key=_rank_key)
    return selected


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


def pareto_frontier(items: Sequence[tuple[tuple[int, int, int], _T]]) -> list[tuple[tuple[int, int, int], _T]]:
    """Return non-dominated items minimizing 3 objectives: (insn_count, vec_gpr_xfers, code_bytes).
    Equal objective tuples are both retained in deterministic order.
    """
    front: list[tuple[tuple[int, int, int], _T]] = []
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
