#!/usr/bin/env python3
"""Lint: verify every test/test_*.py file is registered in Makefile's `test:` target recipe."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _extract_test_target_files(makefile_text: str) -> set[str]:
    in_test = False
    registered: set[str] = set()
    for line in makefile_text.splitlines():
        if re.match(r"^test\s*:", line):
            in_test = True
            continue
        if in_test:
            if line.startswith("\t"):
                registered.update(re.findall(r"test/(test_[A-Za-z0-9_]+\.py)", line))
            elif line.strip() == "" or line.lstrip().startswith("#"):
                continue
            else:
                break
    return registered


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    test_dir = root / "test"
    actual = sorted(p.name for p in test_dir.glob("test_*.py"))
    registered = _extract_test_target_files(makefile)

    missing = [name for name in actual if name not in registered]
    stale = sorted(name for name in registered if name not in actual)

    if missing or stale:
        if missing:
            print(f"FAIL unregistered test files in Makefile test: target: {', '.join(missing)}", file=sys.stderr)
        if stale:
            print(f"FAIL stale test files in Makefile test: target (missing on disk): {', '.join(stale)}", file=sys.stderr)
        return 1

    print(f"OK   test registry: all {len(actual)} test/test_*.py files are registered in Makefile test: target")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
