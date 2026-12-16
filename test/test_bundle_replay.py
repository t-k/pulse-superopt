#!/usr/bin/env python3
"""E2E & PICT-driven tamper-detection tests for pulse-equiv pequiv-bundle-v1."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PULSE_EQUIV = Path(os.environ.get("PULSE_EQUIV_ROOT", "/Users/tk/work/pulse-equiv"))
BUNDLE_TOOL = PULSE_EQUIV / "tools" / "pequiv-bundle.py"
PICT_TABLE = REPO / "build" / "pict" / "bundle_tamper.tsv"
SPIKE_LL = REPO / "build" / "spike" / "spike_wrappers.ll"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_bundle(args: list[str], strip_path: bool = False) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if strip_path:
        env["PATH"] = "/usr/bin:/bin"
    return subprocess.run(
        [sys.executable, str(BUNDLE_TOOL), "--root", str(PULSE_EQUIV), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def ensure_spike_ll() -> None:
    if not SPIKE_LL.is_file():
        subprocess.run([sys.executable, str(REPO / "scripts" / "spike_prove.py")], check=True)


def ensure_pict_table() -> list[dict[str, str]]:
    if not PICT_TABLE.is_file():
        PICT_TABLE.parent.mkdir(parents=True, exist_ok=True)
        out = subprocess.check_output(
            [
                "pict",
                str(REPO / "verification" / "pict" / "bundle_tamper.pict"),
                f"/e:{REPO / 'verification' / 'pict' / 'bundle_tamper.seed.tsv'}",
            ],
            text=True,
        )
        PICT_TABLE.write_text(out, encoding="utf-8")
    lines = PICT_TABLE.read_text(encoding="utf-8").strip().splitlines()
    headers = lines[0].split("\t")
    return [dict(zip(headers, line.split("\t"))) for line in lines[1:]]


def apply_mutation(bundle: Path, other_bundle: Path, field: str, mut: str) -> None:
    manifest_p = bundle / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    if field == "none":
        return

    if field in ("a_ll", "b_ll", "proof_lrat"):
        fname = {"a_ll": "a.ll", "b_ll": "b.ll", "proof_lrat": "proof.lrat"}[field]
        target = bundle / fname
        if mut == "missing_file":
            if target.exists():
                target.unlink()
            return
        if mut == "swap_other_pair":
            src = other_bundle / fname
            if src.exists():
                shutil.copyfile(src, target)
            else:
                target.write_bytes(b"swapped-invalid\n")
            return
        if not target.exists():
            # e.g. trivial_empty + bitflip on proof_lrat -> plant spurious proof.lrat
            target.write_bytes(b"1 0\n")
            return
        data = bytearray(target.read_bytes())
        if mut == "truncate":
            target.write_bytes(bytes(data[: max(1, len(data) // 2)]))
        elif mut == "bitflip":
            data[len(data) // 2] ^= 0x01
            target.write_bytes(bytes(data))
        return

    if field == "bytes":
        manifest["bytes"] = manifest["bytes"] + 1 if mut == "bitflip" else 8
    elif field == "fuel":
        manifest["fuel"] = manifest["fuel"] + 1 if mut == "bitflip" else 1
    elif field == "checker_id":
        orig = manifest["checker_id"]["pair_checker_sha256"]
        flipped = ("0" if orig[0] != "0" else "1") + orig[1:]
        manifest["checker_id"]["pair_checker_sha256"] = flipped
    manifest_p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    ensure_spike_ll()
    rows = ensure_pict_table()

    with tempfile.TemporaryDirectory(prefix="popt-bundle-test-") as tmp_str:
        tmp = Path(tmp_str)
        b_lrat = tmp / "bundle_u1"
        b_other = tmp / "bundle_u2"
        b_triv = tmp / "bundle_triv"
        b_neg = tmp / "bundle_neg"

        # 1. Produce valid LRAT bundles (U1 and U2) + trivial empty-clause bundle (U1 vs U1)
        r1 = run_bundle(
            [
                "prove-pair",
                "--a", str(SPIKE_LL), "fn_lhs_any_non_ascii16",
                "--b", str(SPIKE_LL), "fn_rhs_any_non_ascii16_swar",
                "--bytes", "16", "--fuel", "64",
                "--emit-bundle", str(b_lrat),
            ]
        )
        assert r1.returncode == 0 and "Equal (checked)" in r1.stdout, f"U1 prove failed: {r1.stdout} {r1.stderr}"
        m1 = json.loads((b_lrat / "manifest.json").read_text(encoding="utf-8"))
        assert m1["trivial_empty_clause"] is False and (b_lrat / "proof.lrat").is_file()

        other_ll = tmp / "other_module.ll"
        other_ll.write_bytes(SPIKE_LL.read_bytes() + b"\n; distinct module for swap_other_pair test\n")
        r2 = run_bundle(
            [
                "prove-pair",
                "--a", str(other_ll), "fn_lhs_any_zero_or_slash16",
                "--b", str(other_ll), "fn_rhs_any_zero_or_slash16_umaxv",
                "--bytes", "16", "--fuel", "64",
                "--emit-bundle", str(b_other),
            ]
        )
        assert r2.returncode == 0, f"U2 prove failed: {r2.stdout} {r2.stderr}"

        r3 = run_bundle(
            [
                "prove-pair",
                "--a", str(SPIKE_LL), "fn_rhs_any_non_ascii16_swar",
                "--b", str(SPIKE_LL), "fn_rhs_any_non_ascii16_swar",
                "--bytes", "16", "--fuel", "64",
                "--emit-bundle", str(b_triv),
            ]
        )
        assert r3.returncode == 0, f"trivial prove failed: {r3.stdout} {r3.stderr}"
        m3 = json.loads((b_triv / "manifest.json").read_text(encoding="utf-8"))
        assert m3["trivial_empty_clause"] is True and not (b_triv / "proof.lrat").exists()

        # 2. Negative control: NotEqual pair MUST NOT create a bundle directory
        r_neg = run_bundle(
            [
                "prove-pair",
                "--a", str(SPIKE_LL), "fn_lhs_any_non_ascii16",
                "--b", str(SPIKE_LL), "fn_bad_any_non_ascii16_missing_byte15",
                "--bytes", "16", "--fuel", "64",
                "--emit-bundle", str(b_neg),
            ]
        )
        assert r_neg.returncode == 1 and not b_neg.exists(), f"NEG1 unexpectedly passed or created dir: {r_neg.returncode}"

        # 3. Execute all 22 PICT rows
        for idx, row in enumerate(rows):
            src = b_lrat if row["ProofKind"] == "lrat" else b_triv
            case_dir = tmp / f"pict_{idx:02d}"
            shutil.copytree(src, case_dir)
            apply_mutation(case_dir, b_other, row["TargetField"], row["MutationType"])

            strip_path = row["SolverInPath"] == "absent"
            res = run_bundle(["replay-pair", "--bundle", str(case_dir)], strip_path=strip_path)
            if row["TargetField"] == "none":
                assert res.returncode == 0 and "Equal (replayed)" in res.stdout, (
                    f"PICT row {idx} ({row}) expected accept, got rc={res.returncode}: {res.stdout} {res.stderr}"
                )
            else:
                assert res.returncode != 0 and "Equal" not in res.stdout, (
                    f"PICT row {idx} ({row}) expected reject, got rc={res.returncode}: {res.stdout}"
                )

        # 4. Adversarial test: re-hash manifest + bundle_digest after corrupting proof.lrat -> F* Kern.check MUST reject!
        adv_dir = tmp / "adv_rehashed_lrat"
        shutil.copytree(b_lrat, adv_dir)
        lrat_p = adv_dir / "proof.lrat"
        lrat_data = lrat_p.read_bytes()
        lrat_p.write_bytes(lrat_data[: max(1, len(lrat_data) // 2)])
        adv_m = json.loads((adv_dir / "manifest.json").read_text(encoding="utf-8"))
        adv_m["lrat_sha256"] = sha256_file(lrat_p)
        payload = {k: v for k, v in adv_m.items() if k != "bundle_digest"}
        adv_m["bundle_digest"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        (adv_dir / "manifest.json").write_text(json.dumps(adv_m, indent=2) + "\n", encoding="utf-8")
        r_adv = run_bundle(["replay-pair", "--bundle", str(adv_dir)], strip_path=True)
        assert r_adv.returncode != 0 and "pair-checker rejected" in r_adv.stdout, (
            f"Adversarial re-hashed LRAT was NOT rejected by pair-checker! {r_adv.stdout}"
        )

        # 5. Symlink inside bundle must be rejected (exit 2)
        sym_dir = tmp / "sym_bundle"
        shutil.copytree(b_lrat, sym_dir)
        (sym_dir / "a.ll").unlink()
        os.symlink(b_lrat / "a.ll", sym_dir / "a.ll")
        r_sym = run_bundle(["replay-pair", "--bundle", str(sym_dir)], strip_path=True)
        assert r_sym.returncode == 2 and "Rejected" in r_sym.stdout, f"Symlink not rejected: {r_sym.returncode} {r_sym.stdout}"

        # 6. Malformed JSON (top-level array & bad types) must cleanly exit 2 without traceback
        bad_json_dir = tmp / "bad_json_bundle"
        shutil.copytree(b_lrat, bad_json_dir)
        (bad_json_dir / "manifest.json").write_text("[]\n", encoding="utf-8")
        r_bad = run_bundle(["replay-pair", "--bundle", str(bad_json_dir)], strip_path=True)
        assert r_bad.returncode == 2 and "Rejected" in r_bad.stdout and "Traceback" not in r_bad.stderr, (
            f"Malformed JSON array crashed or accepted: {r_bad.returncode} {r_bad.stdout} {r_bad.stderr}"
        )

        # 7. Trivial empty-clause bundle forged as trivial_empty_clause=False must be rejected (stub_invoked check)
        forged_triv = tmp / "forged_triv"
        shutil.copytree(b_triv, forged_triv)
        (forged_triv / "proof.lrat").write_bytes(b"1 0\n")
        fm = json.loads((forged_triv / "manifest.json").read_text(encoding="utf-8"))
        fm["trivial_empty_clause"] = False
        fm["cnf_sha256"] = "0" * 64
        fm["lrat_sha256"] = sha256_file(forged_triv / "proof.lrat")
        payload = {k: v for k, v in fm.items() if k != "bundle_digest"}
        fm["bundle_digest"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        (forged_triv / "manifest.json").write_text(json.dumps(fm, indent=2) + "\n", encoding="utf-8")
        r_ft = run_bundle(["replay-pair", "--bundle", str(forged_triv)], strip_path=True)
        assert r_ft.returncode == 2 and "bypassed replay stub" in r_ft.stdout, (
            f"Forged non-trivial bundle was not caught by stub_invoked check: {r_ft.returncode} {r_ft.stdout}"
        )

        # 8. Trivial prove-pair works even when cadical is absent from PATH
        b_triv_nosolver = tmp / "bundle_triv_nosolver"
        r_tns = run_bundle(
            [
                "prove-pair",
                "--a", str(SPIKE_LL), "fn_rhs_any_non_ascii16_swar",
                "--b", str(SPIKE_LL), "fn_rhs_any_non_ascii16_swar",
                "--bytes", "16", "--fuel", "64",
                "--emit-bundle", str(b_triv_nosolver),
            ],
            strip_path=True,
        )
        assert r_tns.returncode == 0 and "Equal (checked)" in r_tns.stdout, (
            f"Trivial prove without solver failed: {r_tns.returncode} {r_tns.stdout} {r_tns.stderr}"
        )

    print(f"PASS test_bundle_replay: 4 valid bundles, 1 negative prove, {len(rows)} PICT rows, 4 security/adversarial tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
