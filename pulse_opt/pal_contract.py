"""Fail-closed reader for Proof-Guided Sanitizer (PGS) v3 certificates (`pgs.cert.json`).

Extracts verified constant read window contracts and scalar preconditions
(`Range`, `NonZero`) for `--evidence pal-derived`, with optional HMAC-SHA256 signature
verification and strict schema/type/digest checks.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAX_UINT64 = (1 << 64) - 1
MAX_REGION_BYTES = 1 << 48


@dataclass(frozen=True)
class ScalarPrecond:
    kind: str  # "nonzero" | "range" | "known_bits"
    param: int
    lo: int | None = None
    hi: int | None = None
    zero_mask: int | None = None
    one_mask: int | None = None
    source_text: str = ""


@dataclass(frozen=True)
class ParamRegion:
    ptr_param: int
    len_param: int
    elem_size: int
    is_write: bool
    align: int


@dataclass(frozen=True)
class PalContract:
    cert_path: str
    cert_sha256: str
    hmac_verified: bool
    source_path: str
    fn_name: str
    read_window_bytes: int
    read_align: int
    scalar_preconds: list[ScalarPrecond]
    param_regions: list[ParamRegion] = field(default_factory=list)

    def has_param_len_read(self, ptr_param: int = 0, len_param: int = 1, elem_size: int = 1) -> bool:
        return any(
            r.ptr_param == ptr_param and r.len_param == len_param and r.elem_size == elem_size and not r.is_write
            for r in self.param_regions
        )

    def to_dict(self) -> dict:
        return {
            "cert_path": self.cert_path,
            "cert_sha256": self.cert_sha256,
            "hmac_verified": self.hmac_verified,
            "source_path": self.source_path,
            "fn_name": self.fn_name,
            "read_window_bytes": self.read_window_bytes,
            "read_align": self.read_align,
            "scalar_preconds": [asdict(p) for p in self.scalar_preconds],
            "param_regions": [asdict(r) for r in self.param_regions],
        }


class PalContractError(ValueError):
    """Raised when a PGS v3 certificate cannot soundly justify the requested contract."""


def _is_strict_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def certificate_signatures(cert_path: Path) -> tuple[Path, Path]:
    """Protect both the supplied name and the name used for verification."""
    return Path(f"{cert_path}.sig"), Path(f"{cert_path.resolve()}.sig")


def _verify_hmac_sig(cert_bytes: bytes, cert_path: Path, key_file: Path) -> None:
    _, sig_path = certificate_signatures(cert_path)
    if not sig_path.is_file():
        raise PalContractError(f"missing HMAC signature file: {sig_path}")
    if not key_file.is_file():
        raise PalContractError(f"HMAC key file not found: {key_file}")
    key = key_file.read_bytes().strip()
    if not key:
        raise PalContractError("empty HMAC key file")
    expected_sig = hmac.new(key, cert_bytes, hashlib.sha256).hexdigest()
    actual_sig = sig_path.read_bytes().strip().lower()
    if not re.fullmatch(rb"[0-9a-f]{64}", actual_sig):
        raise PalContractError("invalid HMAC-SHA256 signature format")
    if not hmac.compare_digest(expected_sig.encode("ascii"), actual_sig):
        raise PalContractError("PGS certificate HMAC-SHA256 signature mismatch")


def _parse_scalar_preconds(raw_list: object, param_count: int | None) -> list[ScalarPrecond]:
    if not isinstance(raw_list, list):
        raise PalContractError("scalar_preconds must be a JSON array")
    out: list[ScalarPrecond] = []
    for item in raw_list:
        if not isinstance(item, dict):
            raise PalContractError("scalar_preconds entry must be an object")
        rhs_kind = item.get("rhs_kind")
        if rhs_kind not in ("param", "const"):
            raise PalContractError(f"unsupported scalar_preconds rhs_kind: {rhs_kind!r}")
        param = item.get("lhs_param")
        op = item.get("op")
        val = item.get("rhs_const")
        txt = str(item.get("text", ""))
        if not _is_strict_int(param) or param < 0:
            raise PalContractError(f"invalid lhs_param in scalar_preconds: {param!r}")
        if param_count is not None and param >= param_count:
            raise PalContractError(f"lhs_param {param} out of range (param_count={param_count})")
        if rhs_kind == "param":
            rhs = item.get("rhs_param")
            if (param_count is None or not _is_strict_int(rhs) or not 0 <= rhs < param_count
                    or op not in ("eq", "ne", "ult", "ule", "ugt", "uge")):
                raise PalContractError("invalid parameter comparison in scalar_preconds")
            # Relational facts cannot be projected onto a single scalar range.
            continue
        if not _is_strict_int(val) or val < 0 or val > MAX_UINT64:
            raise PalContractError(f"invalid rhs_const in scalar_preconds: {val!r}")
        if op == "ne" and val == 0:
            out.append(ScalarPrecond(kind="nonzero", param=param, source_text=txt))
        elif op == "ugt" and val == 0:
            out.append(ScalarPrecond(kind="nonzero", param=param, source_text=txt))
        elif op == "uge" and val == 1:
            out.append(ScalarPrecond(kind="nonzero", param=param, source_text=txt))
        elif op == "ule":
            out.append(ScalarPrecond(kind="range", param=param, lo=0, hi=val, source_text=txt))
        elif op == "ult" and val > 0:
            out.append(ScalarPrecond(kind="range", param=param, lo=0, hi=val - 1, source_text=txt))
        elif op == "uge":
            out.append(ScalarPrecond(kind="range", param=param, lo=val, hi=MAX_UINT64, source_text=txt))
        elif op == "eq":
            out.append(ScalarPrecond(kind="range", param=param, lo=val, hi=val, source_text=txt))
        else:
            raise PalContractError(f"unsupported scalar_precond op/value: {op!r} {val!r}")
    return out


def load_pal_contract(
    cert_path: Path,
    source_path: Path,
    fn_name: str,
    required_window_bytes: int = 16,
    key_file: Path | str | None = None,
    expected_abi_flags: list[str] | None = None,
    expected_pp_sha256: str | None = None,
) -> PalContract:
    cert_resolved = cert_path.resolve()
    src_resolved = source_path.resolve()
    if not cert_resolved.is_file():
        raise PalContractError(f"PGS certificate not found: {cert_resolved}")
    if not src_resolved.is_file():
        raise PalContractError(f"source file not found: {src_resolved}")

    # Read certificate bytes once so HMAC, SHA-256, and JSON parse operate on the same snapshot.
    cert_bytes = cert_resolved.read_bytes()
    hmac_ok = False
    if key_file is not None:
        if not str(key_file).strip():
            raise PalContractError("empty HMAC key file path")
        _verify_hmac_sig(cert_bytes, cert_resolved, Path(key_file).resolve())
        hmac_ok = True

    try:
        data = json.loads(cert_bytes.decode("utf-8"))
    except Exception as exc:
        raise PalContractError(f"invalid PGS certificate JSON: {exc}") from exc

    if not isinstance(data, dict) or data.get("schema_version") != 3:
        sv = data.get("schema_version") if isinstance(data, dict) else type(data).__name__
        raise PalContractError(f"unsupported PGS certificate schema_version: {sv!r} (expected 3)")

    files = data.get("files")
    if not isinstance(files, dict):
        raise PalContractError("PGS certificate missing 'files' map")

    file_entry = files.get(str(src_resolved))
    if file_entry is None:
        for k, v in files.items():
            if isinstance(k, str) and Path(k).resolve() == src_resolved:
                file_entry = v
                break
    if not isinstance(file_entry, dict):
        raise PalContractError(f"source file not certified in PGS certificate: {src_resolved}")

    # Verify source digest against PGS v3 `sha256` field (mandatory when present or required).
    expected_src_sha = file_entry.get("sha256")
    if expected_src_sha is None:
        expected_src_sha = file_entry.get("source_sha256")
    if not isinstance(expected_src_sha, str) or len(expected_src_sha) != 64:
        raise PalContractError("PGS certificate file entry missing valid 64-hex 'sha256' source digest")
    actual_src_sha = _sha256_bytes(src_resolved.read_bytes())
    if actual_src_sha != expected_src_sha.lower():
        raise PalContractError(f"source file SHA-256 mismatch against PGS certificate: {src_resolved}")

    flags = file_entry.get("abi_flags", [])
    if (not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags)
            or flags != ([] if expected_abi_flags is None else expected_abi_flags)):
        raise PalContractError("PGS certificate abi_flags mismatch")
    if "preprocessed_sha256" in file_entry or expected_pp_sha256 is not None:
        digest = file_entry.get("preprocessed_sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdefABCDEF" for c in digest)
                or not isinstance(expected_pp_sha256, str) or digest.lower() != expected_pp_sha256.lower()):
            raise PalContractError("PGS certificate preprocessed_sha256 mismatch")

    funcs = file_entry.get("functions")
    if not isinstance(funcs, dict) or fn_name not in funcs:
        raise PalContractError(f"function {fn_name!r} not found in PGS certificate")

    fmeta = funcs[fn_name]
    if not isinstance(fmeta, dict) or fmeta.get("status") != "verified":
        reason = fmeta.get("reason", "unverified") if isinstance(fmeta, dict) else "invalid"
        raise PalContractError(f"function {fn_name!r} is not verified in PGS certificate (reason={reason})")

    raw_proven = fmeta.get("proven_classes")
    if not isinstance(raw_proven, list) or not all(isinstance(x, str) for x in raw_proven):
        raise PalContractError("proven_classes must be a list of strings")
    if not {"memory_safety", "bounds_ub"}.issubset(set(raw_proven)):
        raise PalContractError(f"function {fn_name!r} missing required proven_classes (memory_safety, bounds_ub)")

    param_count = fmeta.get("param_count")
    if param_count is not None and (not _is_strict_int(param_count) or param_count < 0):
        raise PalContractError(f"invalid param_count: {param_count!r}")

    raw_regions = fmeta.get("regions", [])
    if not isinstance(raw_regions, list):
        raise PalContractError("regions must be a JSON array")

    read_window = 0
    read_align = 1
    param_regions: list[ParamRegion] = []
    for reg in raw_regions:
        if not isinstance(reg, dict):
            raise PalContractError("region entry must be a JSON object")
        ptr_param = reg.get("ptr_param")
        is_write = reg.get("is_write")
        len_kind = reg.get("len_kind")
        elem_sz = reg.get("elem_size")
        len_c = reg.get("len_const")
        align = reg.get("align")
        if (not _is_strict_int(ptr_param) or ptr_param < 0
                or (param_count is not None and ptr_param >= param_count) or not isinstance(is_write, bool)):
            raise PalContractError("invalid ptr_param/is_write in region entry")
        if not _is_strict_int(elem_sz) or elem_sz <= 0 or not _is_strict_int(align) or not _is_power_of_two(align):
            raise PalContractError("invalid elem_size/align in region entry")
        if len_kind not in ("const", "param"):
            raise PalContractError("invalid len_kind in region entry")
        if len_kind == "const":
            if not _is_strict_int(len_c) or len_c <= 0:
                raise PalContractError("invalid len_const in region entry")
            total = elem_sz * len_c
            if total > MAX_REGION_BYTES:
                raise PalContractError("region size exceeds maximum bound")
            if ptr_param == 0 and is_write is False and total > read_window:
                read_window = total
                read_align = align
        elif len_kind == "param":
            len_param = reg.get("len_param")
            if not _is_strict_int(len_param) or len_param < 0 or (param_count is not None and len_param >= param_count):
                raise PalContractError(f"invalid len_param in region entry: {len_param!r}")
            param_regions.append(
                ParamRegion(
                    ptr_param=ptr_param,
                    len_param=len_param,
                    elem_size=elem_sz,
                    is_write=is_write,
                    align=align,
                )
            )

    scalar_preconds = _parse_scalar_preconds(fmeta.get("scalar_preconds", []), param_count)
    if required_window_bytes > 0 and read_window < required_window_bytes:
        raise PalContractError(
            f"PGS certificate only justifies {read_window}B constant read window on param 0 "
            f"(need >= {required_window_bytes}B)"
        )

    return PalContract(
        cert_path=str(cert_resolved),
        cert_sha256=_sha256_bytes(cert_bytes),
        hmac_verified=hmac_ok,
        source_path=str(src_resolved),
        fn_name=fn_name,
        read_window_bytes=read_window,
        read_align=read_align,
        scalar_preconds=scalar_preconds,
        param_regions=param_regions,
    )
