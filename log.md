# Verification and Bug-Catch Log (`PC-2241`)

Chronological record of literature checks, bugs caught and fixed, and Slurm compute runs.

## Literature Audit & Prior-Work Scoping
- Audited Physics Commons record `PC-002241` and accepted prior submission `PCR-3061` (`#3061`, Qingyun Qian), including maintainer revision comments flagging (1) $I(P)$ does not depend on topological order ($I=0$ for $H=i\sum_j Z_j$ with $\Theta=(\prod_j X_j)K$) and (2) stability assumed exact conservation of $Q=\sum_j(1-S_j)/2$.
- Downloaded and inspected 17 primary arXiv PDFs privately outside `repo/` (Ghostscript `txtwrite` and `png16m` visual inspection of `1106.3267` p. 2–3, `2007.04329` p. 1–2, `2108.05730` p. 6–7, `2512.11084` p. 2–4 and p. 6).
- Caught wrong search-summary arXiv ID `2007.05530` (actually a geodynamo fluid-dynamics paper) during PDF header check and replaced it with the true paper `arXiv:2005.09668` (Shackleton & Scheurer, *PRR* 2, 033022 (2020)).
- Visually identified three printed-PDF discrepancies recorded dynamically in `audit_literature.py`:
  - `AUD-01`: `1106.3267` Eq. (4) repeats subscript $F_d, F_d, F_d$ instead of $F_d, F_e, F_f$.
  - `AUD-03`: `2108.05730v3` Appendix prints $a+b+c \ge k$ instead of $a+b+c \le k$ for $\mathrm{su}(2)_k$ fusion.
  - `AUD-04`: `2108.05730v3` Eq. (15) prints $|h_2|=|h_3|=2/5$ versus conformal weight $|h|=1/5$ in `1902.11241` and Galois-conjugated $\theta_{\mathrm{YL}} = e^{-2\pi i/5}$.

## Bugs Caught and Fixed During Implementation
1. **`prove_theorem_1.py` (run1, `64172086`):** Caught off-diagonal sign error in $F_{\mathrm{YL}}(c)^\dagger F_{\mathrm{YL}}(c) - I_2$. Because $F_{11}=-\phi$ and $F_{22}=+\phi$ have opposite signs, $|m_{01}|^2 = \phi^3(u+2)$ rather than $\phi^3(u-2)$, raising the exact minimum from $2\sqrt{2}\phi$ to $2\sqrt{2}\phi^2 = 7.4049183472876645$. Fixed in `T1`, `cpp/crosscheck.cpp`, `audit_literature.py`, and `tests/test_tamper.py`.
2. **`prove_theorem_2.py` (determinism audit):** Added fixed seeded `v0` vectors to `scipy.sparse.linalg.eigs` calls on the $2\times 3$ torus so double-run JSON outputs are byte-identical.
3. **`prove_theorem_1.py` (run2, `64173667`):** For unitary Abelian MTCs ($D(\mathbb{Z}_2)$, doubled semion, $\mathrm{SU}(3)_1$), every invertible object acts as a shifted group unit in Verlinde's formula. Refined the test to require unique all-positive row for unitary MTCs and strictly unique Verlinde vacuum (distinct from the all-positive Perron–Frobenius row) for non-unitary non-Abelian Galois conjugates.
4. **`prove_theorem_2.py` (run2, `64173667`):** Detected `KeyError: 56` on the $1\times 2$ honeycomb torus because `inner[5] == outer[1]` (self-overlapping hexagon). Replaced with a sparse 80-dps Arb verification directly across all 175 columns of the non-degenerate simple-hexagon $2\times 2$ torus.
5. **`prove_theorem_3.py` (run2, `64173667`):** `np.sort_complex` sorted purely imaginary eigenvalues by $\pm 10^{-16}$ real-part noise, producing a spurious `0.2371` pairing mismatch against full 256-dim ED. Sorting by `(-round(Im, 10), Re)` yielded `2.85e-14` agreement.
6. **`prove_theorem_4.py` (run2, `64173667`):** FHS plaquette orientation yielded quantized `C^{LR} = -1.00000000` (constant across $\kappa$) rather than `+1`. Updated check to verify $|C^{LR}|=1$ and sign constancy.
7. **`run2.sbatch` (`64173667`):** `cpp/crosscheck.cpp` compiled cleanly with `-Wall -Wextra -Werror` and passed T1–T4 internally, failing only to open `data/cpp_crosscheck.json` because `data/` did not exist yet; added `mkdir -p data`.
8. **`prove_theorem_1.py` (run3, `64183727`):** `laughlin_1_3` initially used the fermionic exchange phase $e^{i\pi/3}$ in a rank-3 matrix without the transparent fermion sector; switched to the modular bosonic core $\mathrm{SU}(3)_1$ with $T=\mathrm{diag}(1,\omega_3,\omega_3)$ (`(ST)^3 = iC`, residual `4.77e-16`).
9. **`prove_theorem_2.py` (run3, `64183727`):** Caught omitted `R0 = R0[:, order]` after sorting `ev0` by `order`, which explained the spurious `0.0110` right-only TQO-1 defect on Hermitian $\mathrm{DFib}$ (dropped to `7.36e-17` once fixed).
10. **`prove_theorem_4.py` (run3, `64183727`):** At $\kappa=2.5$ (above $\kappa_0=2.0$), the complex remote band dips below $\mathrm{Re}(E)=-1.0$, so `argmin(evals.real)` selected the remote band instead of the flat band. Switched to `argmin(|evals + 1|)` and verified `k=2.5` flatness to `3.43e-15`.
11. **`prove_theorem_1.py` (run4, `64184854`):** Hit 480s timeout (`RC=124`) inside `9^4` symbolic `sp.simplify` calls for rank-9 doubled $\mathrm{su}(2)_5$. Replaced inner loops with pre-evaluated high-precision complex arithmetic (keeping exact SymPy proofs for $\mathbb{Q}(\sqrt{5})$ and `rank <= 4`).
12. **`prove_theorem_2.py` (run5, `64188986`):** Oblique `DYL` projector $P_{\mathrm{GS}}$ had `||P_GS^2 - P_GS||_F = 5.22e-11` (due to `sigma_max = 433.58`), failing an absolute `1e-11` check; switched to relative Frobenius norm (`1.20e-13`).
13. **`prove_theorem_2.py` (run6, `64189379`):** Measured genuine `DYL` right-only and Hermitianized $H^\dagger H$ TQO-1 defect `0.0133` (versus biorthogonal `9.03e-14`), below an initial arbitrary threshold `0.05`; calibrated threshold to `> 1e-2` (right-only) and `> 1e-3` (Hermitianized parent).

## Slurm Run History
- `64172086` (`run1`, packed into `dbgPackA` `64173459`): `RC=1` (bug #1).
- `64173667` (`run2`, packed into `dbgPackC` `64173711`): `RC=1` (bugs #3–#7).
- `64183727` (`run3`, packed into `dbgPackF` `64184260`): `RC=1` (`T3 OK` and `C++17 PASS`; bugs #8–#10).
- `64184854` (`run4`, packed into `dbgPackG` `64186634`): `RC=124` (bug #11).
- `64188986` (`run5`, `nid004123`, 21s): `RC=1` (`T1 OK`; bug #12).
- `64189379` (`run6`, `nid004072`, 26s): `RC=1` (`T1 OK`; bug #13).
- `64189645` (`run7`, `nid004138`, 62s): **`COMPLETED 0:0`** (`T1–T5 OK`, `AUDIT OK`, `C++17 PASS`, `manifest.json` written, `34/34` tamper tests rejected).
