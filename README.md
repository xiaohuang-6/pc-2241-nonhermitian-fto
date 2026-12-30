# PC-2241 — Intrinsic Fractional Topological Order in Interacting Non-Hermitian Hamiltonians (Partial Result)

This repository contains the reproducible analytical, arbitrary-precision interval (`python-flint` 80-dps Arb), exact-diagonalization, and zero-dependency ISO C++17 verification code supporting our **partial result** on OpenRSI Physics Commons problem **PC-2241** (`PC-002241`).

It explicitly builds on and credits the earlier accepted submission **PCR-3061** (`#3061`, Qingyun Qian) and the primary literature (`arXiv:1106.3267`, `arXiv:1902.11241`, `arXiv:2108.05730v3`, `arXiv:2512.11084v2`, `arXiv:2007.04329v2`, `arXiv:1912.10048`, `arXiv:1812.09133`, `arXiv:1001.0344`, `arXiv:2005.09668`, and related works). No PDFs, `.tex` sources, or third-party data files are redistributed here.

## Headline Results

| Component | Script | Key Verified Result |
|---|---|---|
| **T1** — $\mathbb{Q}(\sqrt{5})$ Galois duality & non-unitary invariants | `scripts/prove_theorem_1.py` | $\min_{c\neq 0}\|F_{\mathrm{YL}}(c)^\dagger F_{\mathrm{YL}}(c)-I\|_F = 2\sqrt{2}\phi^2 = 7.404918347287664$; $\mathrm{DYL}$ has unique Verlinde vacuum `(1,1)`, $\mathcal{I}_{\mathrm{NU}}=1$, $\rho_{\mathrm{FP}}=\phi^{-4}=0.145898033750$ (vs `0` and `1` for all unitary MTCs & trivial state); $\mathrm{Re}[S_{\mathrm{top}}] = -0.323507131157$ (vs $\mathrm{DFib}$ `-1.285930781277`) |
| **T2** — Exact $\mathrm{DYL}$ Levin–Wen torus models | `scripts/prove_theorem_2.py` | $2\times 2$ 80-dps Arb (`idemp=3.80e-79`, `Tr(P_GS)=4`), Krein metric $\eta_3=(-1)^{n_{3\tau}/2}$ signature `(83,92)`, biorthogonal TQO-1 `9.03e-14` vs right-only/`H†H` `0.0133`; $Q$-breaking string-tension sweep stays real up to $\lambda=0.25$ on $2\times 3$ (`dim=2250`, $\delta E_4(0.10)=0.078971$, $\Delta_{\mathrm{Re}}=0.7461$) |
| **T3** — $Q$-breaking non-Hermitian $\mathbb{Z}_2$ toric code | `scripts/prove_theorem_3.py` | Reproduces PCR-3061 $I(P_{\mathrm{triv}})=0$; exact 1D JW thermodynamic gap $2\sqrt{1-h^2}>0$ ($0\le h<1$, EP exp `0.500000` at $h=1$); 2D ED on $2\times 2$, $2\times 3$, $3\times 3$ (`2×2` $\mathcal{PT}$-protected to $\gamma=1.0$ vs $2\times 3$/$3\times 3$ immediate $\mathcal{O}(\gamma^3)$ splitting; nilpotent $i\gamma\sum\sigma^+$ retains `gap_c=3.8144` at $\gamma=0.2$) |
| **T4** — Audits of `2512.11084v2` & `2007.04329v2` | `scripts/prove_theorem_4.py` | KM cyl sim err `3.95e-16`; torus `κ=0.6` ideal QGT err `(1.11e-16, 5.55e-17)`, $|C^{LR}|=1$, Pauli count `112`, interacting $4\times 4$ ED `κ_c=0.598065` (Fig. 4a `~0.60`); Kitaev `4` EPs (`sqrt_exp=0.500006`, gapless) |
| **T5** — Unified 7-class atlas | `scripts/prove_theorem_5.py` | Only $\mathrm{DYL}$ combines gapped contour + fractional order + non-unitary MTC obstruction; generic 2D $Q$-breaking TD stability remains **open** |
| **Audit** — Dynamic printed-PDF audit | `scripts/audit_literature.py` | `11` `checked_by_calculation` (**`3` flagged**: `AUD-01`, `AUD-03`, `AUD-04`; zero hardcoded booleans), `14` `manual_reading_only` |
| **C++17** — Zero-dependency cross-check | `cpp/crosscheck.cpp` | `g++ -std=c++17 -O2 -Wall -Wextra -Werror`: `T1=1.41e-15`, `T2=3.91e-13`, `T3=1.81e-10`, `T4=6.68e-16` |

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./verify.sh
```

Requires Python 3 with `sympy`, `python-flint`, `numpy`, `scipy`, and `g++` supporting `-std=c++17`. `./verify.sh` runs T1–T5, `audit_literature.py`, zero-warning C++17 build/execution, SHA-256 `manifest.json` verification, `34/34` adversarial tamper tests (`tests/test_tamper.py`), hygiene checks (`PYC_COUNT=0`, `LEAK_HITS=0`), and verifies `-O` / `PYTHONOPTIMIZE=1` exit literally with code `2`.

See [proof.md](proof.md) for the full mathematical exposition, [log.md](log.md) for the chronological verification and bug-catch record, and [trace/events.jsonl](trace/events.jsonl) for the redacted provenance log.
