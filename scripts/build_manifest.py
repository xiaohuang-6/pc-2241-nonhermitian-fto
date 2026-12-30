#!/usr/bin/env python3
"""Build deterministic SHA-256 manifest.json for PC-2241 repository."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python (-O / PYTHONOPTIMIZE) is refused.\n")
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".git", "__pycache__"}
EXCLUDE_FILES = {"manifest.json", "cpp/crosscheck"}


def main() -> None:
    files: dict[str, str] = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if any(part in EXCLUDE_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if rel in EXCLUDE_FILES or rel.endswith(".pyc") or rel.endswith(".pyo"):
            continue
        files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    out = {"algorithm": "sha256", "count": len(files), "files": files}
    (ROOT / "manifest.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"[MANIFEST] Wrote {len(files)} entries to manifest.json")


if __name__ == "__main__":
    main()
