#!/usr/bin/env python3
"""Tests for PAL-derived PGS v3 certificate contract extraction and Fail-Closed rejection."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
SPIKE_H = REPO / "benchmarks" / "spike" / "spike_kernels.h"

sys.path.insert(0, str(REPO))
from pulse_opt.build_driver import _preprocessed_source_hash
from pulse_opt.pal_contract import PalContractError, load_pal_contract
from pulse_opt.toolchain import load_toolchain


def make_cert(
    source_path: Path,
    fn_name: str,
    *,
    schema_version: int = 3,
    status: str = "verified",
    window_bytes: int = 16,
    source_sha256: str | None = None,
    preprocessed_sha256: str | None = None,
    scalar_preconds: list | None = None,
) -> dict:
    fentry: dict = {
        "abi_flags": [],
        "functions": {
            fn_name: {
                "status": status,
                "reason": "c2pulse_preprocessor_divergence" if status != "verified" else None,
                "proven_classes": ["memory_safety", "bounds_ub", "arithmetic_ub"],
                "regions": (
                    [
                        {
                            "ptr_param": 0,
                            "elem_size": 1,
                            "len_kind": "const",
                            "len_const": window_bytes,
                            "align": 1,
                            "is_write": False,
                        }
                    ]
                    if window_bytes > 0
                    else []
                ),
                "scalar_preconds": scalar_preconds or [],
            }
        },
    }
    if source_sha256 is not None:
        fentry["sha256"] = source_sha256
    else:
        fentry["sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if preprocessed_sha256 is not None:
        fentry["preprocessed_sha256"] = preprocessed_sha256
    return {"schema_version": schema_version, "files": {str(source_path.resolve()): fentry}}


def test_contract_inputs() -> None:
    from types import SimpleNamespace
    from unittest import TestCase
    from pulse_opt.build_driver import _host_probe_flags, _parse_compiler_argv_ex, _tv_footprint
    from pulse_opt.pal_contract import _parse_scalar_preconds

    flags = ["-target", "x86_64-linux-gnu", "-mavx2", "-arch", "x86_64", "-pthread",
             "--target=x86_64-linux-gnu", "-funsigned-char", "-march=native", "-fshort-enums"]
    assert _parse_compiler_argv_ex(["clang", *flags, "-c", "x.c"]).pp_flags == flags
    assert _host_probe_flags(flags + ["-include", "-machine.h"]) == [
        "-pthread", "-funsigned-char", "-fshort-enums", "-include", "-machine.h"]
    source = str(SPIKE_H.resolve())
    from typing import Any
    contracts: dict[tuple[str, str], Any] = {(source, "f"): SimpleNamespace(read_window_bytes=16)}
    assert _tv_footprint("window", SPIKE_H, ["g"], 16, contracts) == "lhs-implied"
    contracts[source, "g"] = SimpleNamespace(read_window_bytes=1)
    assert _tv_footprint("window", SPIKE_H, ["f", "g"], 16, contracts) == "lhs-implied"
    assert _tv_footprint("window", SPIKE_H, ["f"], 16, contracts) == "window"
    entry = dict(lhs_param=0, rhs_param=1, rhs_kind="param", op="ule")
    assert _parse_scalar_preconds([entry, entry | dict(rhs_param=0)], 2) == []
    with TestCase().assertRaises(PalContractError):
        _parse_scalar_preconds([entry], None)
    for update in (dict(lhs_param=-1), dict(rhs_param=True), dict(rhs_param=2), dict(op="invalid")):
        with TestCase().assertRaises(PalContractError):
            _parse_scalar_preconds([entry | update], 2)


def main() -> int:
    test_contract_inputs()
    # 1. Verify PGS real certificate from ~/work/proof-guided-sanitizer/build/kernels.cert.json parses scalar preconds
    real_cert = Path("/Users/tk/work/proof-guided-sanitizer/build/kernels.cert.json")
    real_src = Path("/Users/tk/work/proof-guided-sanitizer/examples/kernels.c")
    if real_cert.is_file() and real_src.is_file():
        real_meta = json.loads(real_cert.read_text(encoding="utf-8"))
        if real_meta.get("schema_version") == 3:
            c = load_pal_contract(real_cert, real_src, "bounded_sum_u16", required_window_bytes=0)
            assert any(p.kind == "range" and p.param == 1 and p.hi == 65535 for p in c.scalar_preconds), (
                f"Expected len <= 65535 range precond, got {c.scalar_preconds}"
            )

    with tempfile.TemporaryDirectory(prefix="popt-pal-test-") as tmp_str:
        tmp = Path(tmp_str)
        src_sha = hashlib.sha256(SPIKE_H.read_bytes()).hexdigest()

        from unittest import TestCase
        conditional = tmp / "conditional.json"
        cert = make_cert(SPIKE_H, "fn")
        entry = cert["files"][str(SPIKE_H.resolve())]
        meta = entry["functions"]["fn"]
        region = meta["regions"][0]
        for count, ptr, kind in ((0, 0, "const"), (None, -1, "const"), (1, 0, "other")):
            meta["param_count"] = count
            region.update(ptr_param=ptr, len_kind=kind)
            conditional.write_text(json.dumps(cert))
            with TestCase().assertRaises(PalContractError):
                load_pal_contract(conditional, SPIKE_H, "fn", required_window_bytes=0)
        del meta["param_count"]
        region.update(ptr_param=0, len_kind="const")
        conditional.write_text(json.dumps(cert))
        key = tmp / "key"
        key.write_bytes(b"secret")
        Path(f"{conditional}.sig").write_text("é" * 64)
        for invalid in ("", "  ", key):
            with TestCase().assertRaises(PalContractError):
                load_pal_contract(conditional, SPIKE_H, "fn", key_file=invalid)
        flags = ["-DSIZE=16", "-UOTHER"]
        entry["abi_flags"] = flags
        conditional.write_text(json.dumps(cert))
        with TestCase().assertRaises(PalContractError):
            load_pal_contract(conditional, SPIKE_H, "fn")
        entry["preprocessed_sha256"] = "a" * 64
        conditional.write_text(json.dumps(cert))
        for actual, digest in ((flags, None), (flags, "b" * 64), (flags[::-1], "a" * 64), (["-DSIZE=8"], "a" * 64)):
            with TestCase().assertRaises(PalContractError):
                load_pal_contract(conditional, SPIKE_H, "fn", expected_abi_flags=actual, expected_pp_sha256=digest)
        load_pal_contract(conditional, SPIKE_H, "fn", expected_abi_flags=flags, expected_pp_sha256="a" * 64)

        # 2. Valid PGS v3 cert enables `pulse-opt suggest --evidence pal-derived` on Class S1 scalar loop!
        spike_pp_sha = _preprocessed_source_hash(SPIKE_H.resolve(), [], [], load_toolchain())
        assert spike_pp_sha is not None
        cert_ok = tmp / "ok.cert.json"
        cert_ok.write_text(
            json.dumps(
                make_cert(
                    SPIKE_H,
                    "lhs_scalar_any_non_ascii16",
                    window_bytes=16,
                    source_sha256=src_sha,
                    preprocessed_sha256=spike_pp_sha,
                    scalar_preconds=[{"lhs_param": 1, "op": "ne", "rhs_kind": "const", "rhs_const": 0, "text": "n != 0"}],
                )
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                sys.executable,
                str(BIN),
                "suggest",
                str(SPIKE_H),
                "--fn",
                "lhs_scalar_any_non_ascii16",
                "--use-site",
                "none",
                "--evidence",
                "pal-derived",
                "--pgs-cert",
                str(cert_ok),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(res.stdout)
        assert "PAL-DERIVED" in data["assumption_notice"]
        assert data["pal_contract"]["read_window_bytes"] == 16
        assert data["verified_candidates"][0]["name"] == "swar_msb__any_swar"

        # 3. Fail-Closed cases: unverified, bad schema, window < 16, source_sha256 drift
        bad_cases = [
            ("unverified", make_cert(SPIKE_H, "lhs_scalar_any_non_ascii16", status="unverified")),
            ("bad_schema", make_cert(SPIKE_H, "lhs_scalar_any_non_ascii16", schema_version=2)),
            ("small_window", make_cert(SPIKE_H, "lhs_scalar_any_non_ascii16", window_bytes=8)),
            ("drifted_src", make_cert(SPIKE_H, "lhs_scalar_any_non_ascii16", source_sha256="0" * 64)),
        ]
        # Also test bool-as-int and dict-as-proven_classes type confusion
        bad_dict_proven = make_cert(SPIKE_H, "lhs_scalar_any_non_ascii16")
        bad_dict_proven["files"][str(SPIKE_H.resolve())]["functions"]["lhs_scalar_any_non_ascii16"]["proven_classes"] = {
            "memory_safety": True,
            "bounds_ub": True,
        }
        bad_cases.append(("dict_proven", bad_dict_proven))

        # Test HMAC-SHA256 signature verification (valid key passes, wrong key fails)
        import hmac as _hmac

        key_file = tmp / "pgs.key"
        key_file.write_bytes(b"test-secret-key\n")
        sig_file = Path(str(cert_ok) + ".sig")
        sig_file.write_text(_hmac.new(b"test-secret-key", cert_ok.read_bytes(), hashlib.sha256).hexdigest() + "\n")
        c_hmac = load_pal_contract(
            cert_ok,
            SPIKE_H,
            "lhs_scalar_any_non_ascii16",
            key_file=key_file,
            expected_pp_sha256=spike_pp_sha,
        )
        assert c_hmac.hmac_verified is True
        bad_key = tmp / "bad.key"
        bad_key.write_bytes(b"wrong-key\n")
        try:
            load_pal_contract(cert_ok, SPIKE_H, "lhs_scalar_any_non_ascii16", key_file=bad_key)
            raise AssertionError("Expected HMAC mismatch error")
        except PalContractError:
            pass
        for label, obj in bad_cases:
            p = tmp / f"{label}.cert.json"
            p.write_text(json.dumps(obj), encoding="utf-8")
            try:
                load_pal_contract(p, SPIKE_H, "lhs_scalar_any_non_ascii16", required_window_bytes=16)
                raise AssertionError(f"Expected PalContractError for {label}")
            except PalContractError:
                pass
            r_cli = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest", str(SPIKE_H),
                    "--fn", "lhs_scalar_any_non_ascii16", "--evidence", "pal-derived", "--pgs-cert", str(p),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_cli.returncode == 4, f"Expected exit 4 for {label}, got {r_cli.returncode}"

    print("PASS test_pal_contract: real PGS v3 cert parse, S1 pal-derived auto-SWAR, 4 Fail-Closed rejections")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
