#!/usr/bin/env python3
"""Verify that every mandatory seed row in a PICT `.seed.tsv` appears in the generated `.tsv` table."""

from __future__ import annotations

import sys
from pathlib import Path


def _read_rows(path: Path) -> list[list[str]]:
    text = path.read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return [[cell.strip() for cell in ln.split("\t")] for ln in lines]


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: check_pict_seeds.py <seeds.tsv> <table.tsv>", file=sys.stderr)
        return 2
    seeds_path = Path(sys.argv[1])
    table_path = Path(sys.argv[2])
    seed_rows = _read_rows(seeds_path)
    table_rows = _read_rows(table_path)
    if not seed_rows or not table_rows:
        print(f"FAIL empty PICT seed or table: {seeds_path} / {table_path}", file=sys.stderr)
        return 1
    if seed_rows[0] != table_rows[0]:
        print(f"FAIL header mismatch: {seed_rows[0]} != {table_rows[0]}", file=sys.stderr)
        return 1
    body = table_rows[1:]
    for idx, want in enumerate(seed_rows[1:], start=1):
        matched = any(
            len(cells) == len(want) and all(v == "" or v == cells[i] for i, v in enumerate(want))
            for cells in body
        )
        if not matched:
            print(f"FAIL missing mandatory seed row #{idx} in {table_path}: {want}", file=sys.stderr)
            return 1
    print(f"OK   {table_path.name}: {len(body)} rows cover all {len(seed_rows) - 1} mandatory seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
