#!/usr/bin/env python3
"""Fail fast when a release tree contains obvious secrets or oversized files."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 95 * 1024 * 1024
FORBIDDEN_NAMES = {".env", ".env.local"}
SECRET_PATTERNS = (
    re.compile(rb"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(rb"AIza[A-Za-z0-9_-]{16,}"),
)


def main() -> int:
    failures: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.name in FORBIDDEN_NAMES or path.name.startswith(".env."):
            failures.append(f"credential-like file: {path.relative_to(ROOT)}")
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            failures.append(f"oversized file: {path.relative_to(ROOT)}")
            continue
        try:
            content = path.read_bytes()
        except OSError:
            failures.append(f"unreadable file: {path.relative_to(ROOT)}")
            continue
        if any(pattern.search(content) for pattern in SECRET_PATTERNS):
            failures.append(f"credential-like value: {path.relative_to(ROOT)}")

    if failures:
        print("Release tree check failed:", file=sys.stderr)
        print("\n".join(f"  - {item}" for item in failures), file=sys.stderr)
        return 1

    print("Release tree check passed: no obvious credentials or files above 95 MiB.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
