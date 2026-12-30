#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python flags / environment
if [[ "${PYTHONOPTIMIZE:-}" != "" && "${PYTHONOPTIMIZE:-}" != "0" ]]; then
  echo "ERROR: PYTHONOPTIMIZE is refused." >&2
  exit 2
fi
for arg in "$@"; do
  if [[ "$arg" == "-O" || "$arg" == "-OO" ]]; then
    echo "ERROR: -O/-OO is refused." >&2
    exit 2
  fi
done

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FLINT_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== [1/6] Running T1..T5 + Transcribed-Literature Consistency Check ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py
python3 -B scripts/audit_literature.py

echo "=== [2/6] Compiling & Running Zero-Warning ISO C++17 Cross-Check ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o cpp/crosscheck cpp/crosscheck.cpp
./cpp/crosscheck

echo "=== [3/6] Verifying manifest.json SHA-256 ==="
python3 -B - <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(".")
man = json.loads((root / "manifest.json").read_text())
missing = []
bad = []
for rel, exp in man["files"].items():
    p = root / rel
    if not p.is_file():
        missing.append(rel)
    elif hashlib.sha256(p.read_bytes()).hexdigest() != exp:
        bad.append(rel)
if missing or bad:
    print(f"MANIFEST FAIL missing={missing} bad={bad}", file=sys.stderr)
    sys.exit(1)
print(f"[MANIFEST] OK ({len(man['files'])} files verified)")
PY

echo "=== [4/6] Running Adversarial Tamper Suite ==="
python3 -B tests/test_tamper.py

echo "=== [5/6] Checking Bytecode & Forbidden Artifact Hygiene ==="
PYC_COUNT=$(python3 -B -c '
from pathlib import Path
root = Path(".")
print(sum(1 for p in root.rglob("*") if p.suffix in (".pyc", ".pyo") or "__pycache__" in p.parts))
')
echo "PYC_COUNT=${PYC_COUNT}"
if [[ "$PYC_COUNT" != "0" ]]; then
  echo "FAIL: bytecode files found" >&2
  exit 1
fi

LEAK_HITS=$(python3 -B -c '
import re
from pathlib import Path
root = Path(".")
bad_ext = {".pdf", ".tex", ".png", ".jpg"}
hits = 0
for p in root.rglob("*"):
    if ".git" in p.parts or not p.is_file():
        continue
    if p.suffix.lower() in bad_ext:
        print("FORBIDDEN_EXT:", p)
        hits += 1
pat = re.compile(
    "|".join([
        "/psc" + "ratch/",
        "/global/" + "homes/",
        "gh" + "o_",
        "gh" + "p_",
        "s" + "k-[A-Za-z0-9]{16,}",
        "BEGIN [A-Z ]*" + "PRIVATE KEY",
        "xhu" + "ang6@",
        "ner" + "sc\\.gov",
        "answer_" + "keys",
    ]),
    re.I,
)
for p in root.rglob("*"):
    if ".git" in p.parts or not p.is_file() or p.name == "crosscheck":
        continue
    try:
        txt = p.read_text(errors="ignore")
    except Exception:
        continue
    if pat.search(txt):
        print("LEAK_MATCH:", p)
        hits += 1
print(hits)
' | tail -n 1)
echo "LEAK_HITS=${LEAK_HITS}"
if [[ "$LEAK_HITS" != "0" ]]; then
  echo "FAIL: leak/artifact hits found" >&2
  exit 1
fi

echo "=== [6/6] Checking -O and PYTHONOPTIMIZE=1 Refusal ==="
set +e
python3 -O -B scripts/prove_theorem_1.py >/dev/null 2>&1; rc1=$?
PYTHONOPTIMIZE=1 python3 -B scripts/prove_theorem_1.py >/dev/null 2>&1; rc2=$?
set -e
if [[ "$rc1" != "2" || "$rc2" != "2" ]]; then
  echo "FAIL: expected exit 2 under -O / PYTHONOPTIMIZE=1, got rc1=$rc1 rc2=$rc2" >&2
  exit 1
fi
echo "OPT_REFUSE=PASS (rc1=$rc1 rc2=$rc2)"
echo "=== VERIFY.SH PASS ==="
