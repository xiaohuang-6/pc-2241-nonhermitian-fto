# PC-2241 — Intrinsic Fractional Topological Order in Interacting Non-Hermitian Hamiltonians (Partial Result)

This repository contains the reproducible analytical, arbitrary-precision interval (`python-flint` 80-dps Arb), exact-diagonalization, and zero-dependency ISO C++17 verification code supporting our **partial result** on OpenRSI Physics Commons problem **PC-2241** (`PC-002241`).

It explicitly builds on and credits the earlier accepted submission **PCR-3061** (`#3061`, Qingyun Qian) and the primary literature — including **H. Yang (`arXiv:2601.06821v3`, Thm. 2.5)** for Yang–Lee $F$-matrix gauge minimization, **Etingof–Nikshych–Ostrik (`arXiv:math/0203060v11`, Sec. 8.4)** for the pseudo-unitarity ratio $\rho_{\mathrm{FP}} = \dim(\mathcal{C})/\operatorname{FPdim}(\mathcal{C})$, **Freedman et al. (`arXiv:1106.3267`, Sec. III)** for the $\mathrm{DYL}$ generalized code property, its loss under Hermitianization, and string-tension comparison, as well as `arXiv:1902.11241`, `arXiv:2108.05730v3`, `arXiv:2512.11084v2`, `arXiv:2007.04329v2`, `arXiv:1912.10048`, `arXiv:1812.09133`, `arXiv:1001.0344`, `arXiv:2005.09668`, and related works. No PDFs, `.tex` sources, or third-party data files are redistributed here.

## Headline Results

| Component | Script | Key Verified Result |
|---|---|---|
| **T1** — $\mathbb{Q}(\sqrt{5})$ Galois duality, Yang–Lee corollary & ENO $\rho_{\mathrm{FP}}$ | `scripts/prove_theorem_1.py` | Frobenius-norm corollary to H. Yang (`2601.06821v3` Thm. 2.5): $\min_{c\neq 0}\|F_{\mathrm{YL}}(c)^\dagger F_{\mathrm{YL}}(c)-I\|_F = 2\sqrt{2}\phi^2 = 7.404918347287664$ (bridge $\sqrt{(\mu-1)^2+(1-\mu^{-1})^2}=2\sqrt{2}\phi^2$); $\mathrm{DYL}$ has unique Verlinde vacuum `(1,1)` and ENO $\rho_{\mathrm{FP}}=\phi^{-4}=0.145898033750$ (vs `1` for all unitary/pseudo-unitary MTCs & trivial state); $\mathcal{I}_{\mathrm{NU}}$ dropped as an obstruction (semion $d_s=-1$ gives $\mathcal{I}_{\mathrm{NU}}=1, \rho_{\mathrm{FP}}=1$); $\mathrm{Re}[S_{\mathrm{top}}] = -0.323507131157$ (vs $\mathrm{DFib}$ `-1.285930781277`) |
| **T2** — Explicit $\mathrm{DYL}$ Levin–Wen torus reproduction | `scripts/prove_theorem_2.py` | Independently reproduces `1106.3267` Sec. III code property, Hermitianization loss, and string-tension comparison: $2\times 2$ 80-dps Arb (`idemp=3.80e-79`, `Tr(P_GS)=4`), Krein metric $\eta_3=(-1)^{n_{3\tau}/2}$ signature `(83,92)`, biorthogonal TQO-1 `9.03e-14` vs right-only/`H†H` `0.0133`; $Q$-breaking string-tension sweep stays real up to $\lambda=0.25$ on $2\times 3$ (`dim=2250`, $\delta E_4(0.10)=0.078971$, $\Delta_{\mathrm{Re}}=0.7461$) |
| **T3** — $Q$-breaking non-Hermitian $\mathbb{Z}_2$ toric code | `scripts/prove_theorem_3.py` | Reproduces PCR-3061 $I(P_{\mathrm{triv}})=0$; exact **1D single-line-of-edges** JW thermodynamic gap at **$J_0=0$** ($2\sqrt{1-h^2}>0$ for $0\le h<1$, EP exp `0.500000`; **not** PCR-3061's $J_0\neq 0$ model; all-edge field gives a 2D TFIM, TD gap open); finite-size 2D ED on $2\times 2$, $2\times 3$ ($J_0=0$ and illustrative $J_0=0.2$), and $3\times 3$ (`2×2` $\mathcal{PT}$-protected to $\gamma=1.0$ vs $2\times 3$/$3\times 3$ immediate $\mathcal{O}(\gamma^3)$ splitting; nilpotent $i\gamma\sum\sigma^+$ retains `gap_c=3.8144` at $\gamma=0.2$) |
| **T4** — Audits of `2512.11084v2` & `2007.04329v2` | `scripts/prove_theorem_4.py` | KM cyl sim err `3.95e-16`; torus `κ=0.6` ideal QGT err `(1.11e-16, 5.55e-17)`, $|C^{LR}|=1$, Pauli count `112`, interacting $4\times 4$ ED `κ_c=0.598065` (Fig. 4a `~0.60`); Kitaev `4` EPs (`sqrt_exp=0.500006`, gapless) |
| **T5** — Unified 7-class atlas | `scripts/prove_theorem_5.py` | Only $\mathrm{DYL}$ combines gapped contour + fractional order + ENO $\rho_{\mathrm{FP}}<1$ obstruction (Thm. IV.5 under its topological-phase/local-normalizer hypotheses); TD stability for PCR-3061's $J_0\neq 0$ model and 2D $\mathrm{DYL}$ remains **open** |
| **Lit-Check** — Transcribed-literature consistency check | `scripts/audit_literature.py` | Compares manually transcribed PDF values against T1–T4 JSON (opens no PDFs at runtime): `13` `checked_by_calculation` (**`3` flagged**: `AUD-01`, `AUD-03`, `AUD-04`), `16` `manual_reading_only` |
| **C++17** — Zero-dependency cross-check | `cpp/crosscheck.cpp` | `g++ -std=c++17 -O2 -Wall -Wextra -Werror` (includes Yang Thm. 2.5 bridge & semion $d_s=-1$ check) |

## Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FLINT_NUM_THREADS=1
./verify.sh
```

Requires Python 3 with `sympy`, `python-flint`, `numpy`, `scipy`, and `g++` supporting `-std=c++17`. `./verify.sh` runs T1–T5, `audit_literature.py`, zero-warning C++17 build/execution, SHA-256 `manifest.json` verification, `36/36` adversarial tamper tests (`tests/test_tamper.py`), hygiene checks (`PYC_COUNT=0`, `LEAK_HITS=0`), and verifies `-O` / `PYTHONOPTIMIZE=1` exit literally with code `2`.

See [proof.md](proof.md) for the full mathematical exposition, [log.md](log.md) for the chronological verification and bug-catch record, and [trace/events.jsonl](trace/events.jsonl) for the redacted provenance log.
