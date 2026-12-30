# Partial Result for PC-2241: Intrinsic Fractional Topological Order in Interacting Non-Hermitian Hamiltonians

## Problem Statement and Honest Scope

OpenRSI Physics Commons problem **PC-2241** asks whether local interacting two-dimensional effective non-Hermitian Hamiltonians, with a fixed symmetry class and an isolating complex-energy contour for a many-body multiplet persisting in the thermodynamic limit, can host robust fractional topological order (topological degeneracy and fractional quasiparticle statistics) while lacking any local symmetry- and gap-preserving deformation to a Hermitian Hamiltonian, and asks for a many-body invariant distinguishing intrinsically non-Hermitian order from a deformation of known fractional Hall order.

This submission delivers a **partial result** — we explicitly do **not** claim to resolve the full open question, because proving (or disproving) stability of an intrinsically non-unitary 2D topological order such as doubled Yang–Lee ($\mathrm{DYL}$) under generic $Q$-breaking local perturbations in the thermodynamic limit $L \to \infty$ remains **open**.

Instead, this work directly addresses **Limitation 1** of the earlier accepted submission **PCR-3061** (`#3061`, Qingyun Qian, 2026-12-18) and **partially probes Limitation 2** (explicitly **without** removing Limitation 2 for PCR-3061's $J_0 \neq 0$ model or for $\mathrm{DYL}$ in the 2D thermodynamic limit), establishing **five verified calculations/benchmarks** plus a **transcribed-literature consistency check**:

1. **Addressing PCR-3061 Limitation 1 (topological-order-blind invariant $I(P)$):** We replace the antiunitary spectral-cluster index $I(P)=\operatorname{Tr}(P\Theta P\Theta^{-1})$ (which vanishes on the trivial product state $H = i\sum_j Z_j$ with $\Theta = (\prod_j X_j)K$) with **basis-independent categorical data** $(\mathrm{GSD}(T^2),\, \rho_{\mathrm{FP}})$, anchored by the Verlinde-vacuum test, where $\rho_{\mathrm{FP}}(\mathcal{C}) = \dim(\mathcal{C})/\operatorname{FPdim}(\mathcal{C})$ is the **pseudo-unitarity ratio of Etingof–Nikshych–Ostrik (`arXiv:math/0203060v11`, Sec. 8.4)**. This ratio equals `1` on all unitary/pseudo-unitary MTCs (including all fractional quantum Hall orders, toric code, doubled semion, $\mathrm{DFib}$, and the unitarizable semion equipped with non-positive spherical structure $d_s=-1$) and on the trivial product state, yet falls strictly below `1` on Galois-conjugate non-pseudo-unitary topological orders ($\mathrm{DYL}$ and doubled $\mathrm{su}(2)_{5,\mathrm{int}}^{(g=2,3)}$). (We also compute the sign diagnostic $\mathcal{I}_{\mathrm{NU}}$, but explicitly **drop** it as an obstruction to unitarizability because it depends on the chosen spherical structure; see Section 1.2.)
2. **Probing PCR-3061 Limitation 2 ($Q$-conservation restriction; remains open for $J_0 \neq 0$ and 2D TD limit):** We analyze genuine **$Q$-breaking** local perturbations in both (a) the non-Hermitian $\mathbb{Z}_2$ toric code — an exact **1D single-line-of-edges** Jordan–Wigner thermodynamic-limit theorem at **$J_0 = 0$** ($H_0 = i\sum_j S_j$, **not** PCR-3061's $J_0 \neq 0$ model), plus finite-size 2D ED on $2\times 2$ and $2\times 3$ tori at $J_0 = 0$ and illustratively at $J_0 = 0.2$ (star–star + plaquette–plaquette adjacency), as well as Case B ($2\times 2, 2\times 3, 3\times 3$) and non-normal nilpotent Case C ($2\times 2$) — and (b) the non-Hermitian $\mathrm{DYL}$ Levin–Wen string-net model (explicit $2\times 2$ and $2\times 3$ simple-hexagon torus benchmarks reproducing the generalized code property, its loss on Hermitianization, and string-tension stability comparison from `arXiv:1106.3267` Sec. III).

All scripts refuse `-O` / `PYTHONOPTIMIZE=1` with exit code `2`, avoid `assert` for validation, and are cross-checked against an independent zero-dependency ISO C++17 binary (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`).

---

## Theorem 1 — Exact $\mathbb{Q}(\sqrt{5})$ Galois Duality, Yang–Lee $F$-Symbol Frobenius-Norm Corollary, Verlinde-Vacuum Test, and ENO Pseudo-Unitarity Ratio

**Code:** `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json` (SymPy 1.14.0 + 80-dps `python-flint` 0.9.0 Arb + C++17 cross-check).

### 1.1 Galois duality and Frobenius-norm corollary to Yang (`arXiv:2601.06821v3`, Theorem 2.5)

**Prior work credited:** Optimization of the Yang–Lee $F$-matrix over its one-parameter gauge family is established prior work of **H. Yang** (*Associator Defects in Non-Unitary String-Nets*, `arXiv:2601.06821v3`, Sec. 2.1, Theorem 2.5), who proved that the operator-norm associator defect attains its unique minimum $D_{\mathrm{assoc}}(\mathrm{YL}) = M^2 - 1$ with $M = \phi + \sqrt{\phi}$ at $r = v^2/u = 1$ ($|c|=1$), where the squared singular values of $F^{\tau\tau\tau}_\tau$ are $\mu = M^2$ and $\mu^{-1}$.

Let $\phi = (1+\sqrt{5})/2 = 1.6180339887498948\dots$ and its $\mathbb{Q}(\sqrt{5})$ Galois conjugate $d_\tau = (1-\sqrt{5})/2 = -\phi^{-1} = -0.6180339887498948\dots$, both roots of $d^2 = 1 + d$. Their total chiral squared quantum dimensions are $D_{\mathrm{Fib}}^2 = 1 + \phi^2 = 3.6180339887498948\dots$ and $D_{\mathrm{YL}}^2 = 1 + d_\tau^2 = 1.3819660112501052\dots$, satisfying $D_{\mathrm{Fib}}^2 D_{\mathrm{YL}}^2 = 5$. Both satisfy the full Fibonacci/Yang–Lee pentagon equation (max residuals `1.29e-172` and `5.18e-172`).

For the full one-parameter gauge family of Yang–Lee $F$-matrices (Freedman et al., `arXiv:1106.3267`, Eq. (5)),
$$
F^{\tau\tau\tau}_\tau(c) = \begin{pmatrix} -\phi & i c \phi^{1/2} \\ i c^{-1} \phi^{1/2} & \phi \end{pmatrix}, \qquad c = \sqrt{r}\,e^{i\theta} \in \mathbb{C}\setminus\{0\},
$$
SymPy checks $F^{\tau\tau\tau}_\tau(c)^2 = I_2$ for all $c\neq 0$, complex symmetry and complex orthogonality ($F^T = F$, $F^T F = I_2$) at $c=1$, and the $\theta$-independent Frobenius-norm unitarity defect in terms of $u = r + r^{-1} \ge 2$:
$$
\|F^{\tau\tau\tau}_\tau(c)^\dagger F^{\tau\tau\tau}_\tau(c) - I_2\|_F^2 = \phi^2(u^2 + 2u) + 2\phi^3(u + 2).
$$
As a **Frobenius-norm corollary** of Yang's optimization, the unique minimum lies on the same circle $|c|=1$ ($u=2$), where $8\phi^2 + 8\phi^3 = 8\phi^2(1+\phi) = 8\phi^4$, giving
$$
\inf_{c\in\mathbb{C}\setminus\{0\}} \|F^{\tau\tau\tau}_\tau(c)^\dagger F^{\tau\tau\tau}_\tau(c) - I_2\|_F = 2\sqrt{2}\,\phi^2 = \sqrt{10} + 3\sqrt{2} = 7.4049183472876645\dots > 0.
$$
This links directly to Yang's Theorem 2.5 operator-norm defect $D_{\mathrm{assoc}}(\mathrm{YL}) = \mu - 1 = 7.352410032042774\dots$ ($\mu = (\phi + \sqrt{\phi})^2$) via the exact identity (verified symbolically in SymPy and to 80-dps Arb, residual `0.0`)
$$
\sqrt{(\mu - 1)^2 + (1 - \mu^{-1})^2} = 2\sqrt{2}\,\phi^2.
$$
(An earlier mental sign error $u-2$ gave $2\sqrt{2}\phi$; SymPy caught the opposite signs of $F_{11}=-\phi$ and $F_{22}=+\phi$, giving $|m_{01}|^2 = \phi^3(u+2)$ and the true minimum $2\sqrt{2}\phi^2$.)

### 1.2 Verlinde-vacuum test, spherical-structure dependence of $\mathcal{I}_{\mathrm{NU}}$, and ENO pseudo-unitarity ratio $\rho_{\mathrm{FP}}$

Given a modular $S$-matrix (satisfying $S^T=S$, $S^\dagger S=I$, $C=S^2$ a permutation, and $(ST)^3 = \xi C$), define the candidate Verlinde fusion tensor for each simple object $b$:
$$
N^{(b)\,c}_{xy} = \sum_a \frac{S_{xa} S_{ya} S_{ca}^*}{S_{ba}}.
$$
- For **unitary Abelian** MTCs in their positive spherical structure ($D(\mathbb{Z}_2)$, doubled semion, $\mathrm{SU}(3)_1$), every invertible object shifts the group law and yields valid non-negative integer fusion rules, **but** the vacuum row $0$ is the **unique** row with all strictly positive real entries.
- For **non-pseudo-unitary non-Abelian** Galois conjugates ($\mathrm{YL}$, $\mathrm{DYL}$, $\mathrm{su}(2)_{5,\mathrm{int}}^{(g=2,3)}$), exhaustive evaluation verifies that the fusion unit `0` is the **unique** valid Verlinde vacuum, and it is **never** all-positive — the all-positive Perron–Frobenius row (e.g., $(\tau,\bar\tau)$ in $\mathrm{DYL}$, or $(1,1)$ / $(2,2)$ in doubled $\mathrm{su}(2)_{5,\mathrm{int}}^{(g=2,3)}$) fails the Verlinde test.

**Prior work credited and revision of $\mathcal{I}_{\mathrm{NU}}$:** We define the **pseudo-unitarity ratio** (Etingof–Nikshych–Ostrik [ENO], *On Fusion Categories*, `arXiv:math/0203060v11`, Sec. 8.4):
$$
\rho_{\mathrm{FP}}(\mathcal{C}) = \frac{\dim(\mathcal{C})}{\operatorname{FPdim}(\mathcal{C})} = \frac{\sum_a d_a^2}{\sum_a \mathrm{FPdim}(a)^2},
$$
where ENO define a fusion category to be *pseudo-unitary* when $\rho_{\mathrm{FP}}(\mathcal{C}) = 1$ (which holds for every unitary fusion category and fails for Yang–Lee), and prove in Proposition 8.23 that every pseudo-unitary fusion category admits a unique pivotal/spherical structure in which all categorical dimensions are strictly positive ($d_a = \operatorname{FPdim}(a) > 0$). By contrast, the sign quantity
$$
\mathcal{I}_{\mathrm{NU}}(\mathcal{C}) = 1 - \frac{1}{|\mathrm{Irr}(\mathcal{C})|}\sum_{a \in \mathrm{Irr}(\mathcal{C})} \mathrm{sgn}(S_{0,a})
$$
**depends on the chosen spherical structure and is explicitly dropped as an obstruction to unitarizability**. As pointed out in review (`#14669`), the unitarizable semion modular data equipped with the non-positive spherical structure $d_s = -1$,
$$
S = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 & -1 \\ -1 & -1 \end{pmatrix}, \qquad T = \operatorname{diag}(1, -i),
$$
satisfies $S^T=S$, $S^\dagger S=I$, $S^2=I$, and $(ST)^3 = e^{-i\pi/4}I$, yet yields $\mathcal{I}_{\mathrm{NU}} = 1$ even though the underlying braided fusion category is unitarizable and ENO pseudo-unitary ($\rho_{\mathrm{FP}} = (1^2+(-1)^2)/(1^2+1^2) = 1$). Accordingly, $\mathcal{I}_{\mathrm{NU}}$ is retained solely as a spherical-structure-dependent sign diagnostic (nonzero whenever the chosen spherical structure assigns negative $d_a$), while the categorical obstruction is strictly ENO's $\rho_{\mathrm{FP}} < 1$.

Computed results across 12 modular data sets (all verified to satisfy $S^T=S$, $S^\dagger S=I$, $T^\dagger T=I$, $(ST)^3 = \xi C$ to $<10^{-12}$):

| Theory | $\mathrm{GSD}(T^2)$ | $\mathcal{I}_{\mathrm{NU}}$ *(diag.)* | $\rho_{\mathrm{FP}}$ *(ENO)* | $D^2$ | $c_- \bmod 8$ | Valid Verlinde vacua | All-positive $S$ rows | $\mathrm{Re}[S_{\mathrm{top}}]=-\ln D$ |
|---|---:|---:|---:|---:|---:|---|---|---:|
| Trivial $\mathbf{1}$ | 1 | 0 | 1 | 1.000000 | 0 | `['1']` | `['1']` | 0.000000 |
| Toric code $D(\mathbb{Z}_2)$ | 4 | 0 | 1 | 4.000000 | 0 | `['1','e','m','f']` | `['1']` | -0.693147 |
| Doubled semion | 4 | 0 | 1 | 4.000000 | 0 | all 4 | `['(1,1)']` | -0.693147 |
| Semion ($d_s=-1$ spherical) | 2 | **1** | **1** | 2.000000 | -1 | `['1','s']` | `[]` | -0.346574 |
| $\mathrm{SU}(3)_1$ (bosonic $\nu=1/3$ core) | 3 | 0 | 1 | 3.000000 | 2 | `['1','a','a^2']` | `['1']` | -0.549306 |
| Chiral $\mathrm{Fib}$ | 2 | 0 | 1 | 3.618034 | 2.8 | `['1']` | `['1']` | -0.642965 |
| Doubled $\mathrm{DFib}$ | 4 | 0 | 1 | 13.090170 | 0 | `['(1,1)']` | `['(1,1)']` | -1.285931 |
| Chiral $\mathrm{YL}$ | 2 | 1 | $\phi^{-2}\approx 0.381966$ | 1.381966 | -0.4 | `['1']` | `[]` | -0.161754 |
| **Doubled $\mathrm{DYL}$** | **4** | **1** | $\phi^{-4}\approx 0.145898$ | **1.909830** | **0** | **`['(1,1)']`** | **`['(tau,taubar)']`** | **-0.323507** |
| Doubled $\mathrm{su}(2)_{5,\mathrm{int}}^{(g=1)}$ | 9 | 0 | 1 | — | 0 | `['(0,0)']` | `['(0,0)']` | — |
| Doubled $\mathrm{su}(2)_{5,\mathrm{int}}^{(g=2)}$ | 9 | 8/9 | 0.094851 | — | 0 | `['(0,0)']` | `['(1,1)']` | — |
| Doubled $\mathrm{su}(2)_{5,\mathrm{int}}^{(g=3)}$ | 9 | 8/9 | 0.039229 | — | 0 | `['(0,0)']` | `['(2,2)']` | — |

On a boundary cut crossing $n \in \{2,\dots,6\}$ string-net legs (generalizing `arXiv:2108.05730v3` Eq. (20)), the exact biorthogonal entropy scales linearly in $n$ with intercept $\mathrm{Re}[S_{\mathrm{top}}] = -\ln D_{\mathrm{YL}}^2 = -0.323507131157$ (shifted by $+2\ln\phi = +0.962423650119$ relative to $\mathrm{DFib}$'s $-1.285930781277$) and an exact imaginary slope $-\pi d_\tau^2 / D_{\mathrm{YL}}^2 = -0.868314853691$ (intercept $-1.78\times 10^{-15}$). Note that fermionic Laughlin $\nu=1/3$ extends the rank-3 modular core $\mathrm{SU}(3)_1$ (here $T=\mathrm{diag}(1,\omega_3,\omega_3)$, $(ST)^3 = iC$) by the transparent fermion $\{1,\psi\}$; in both cases all quantum dimensions equal $+1$ so $\rho_{\mathrm{FP}}=1$ (and $\mathcal{I}_{\mathrm{NU}}=0$ in the standard positive spherical structure).

By Freedman–Gukelberger–Hastings–Trebst–Troyer–Wang (`arXiv:1106.3267v3`, Theorem IV.5), fixing $n \ge 5$ and particle type $\tau \otimes \bar{\tau}$ of $\mathrm{DFib}$ anyons on $S^2$ and any vertex normalization $f$, there is no continuous uniform $\Gamma$-family of (ground-state-weakly) local normalizer operators $O_\Gamma : \mathcal{H} \to \mathcal{H}$ mapping the Galois-conjugated ground-state manifold $\mathcal{G}^G_{n,\Gamma,f}$ to the ground-state manifold of a uniformly Lieb–Robinson and uniformly gapped family of Hermitian Hamiltonians $H(\Gamma)$ defining a topological phase (their Eq. (1)). Crucially, Theorem IV.5 does **not** rule out arbitrary local Hermitian Lieb–Robinson Hamiltonians sharing the same right ground-state subspace: for instance, the Hermitian parent $\sum_p (1 - B_p)^\dagger(1 - B_p)$ is local, Hermitian, and contains the $\mathrm{DYL}$ right ground-state manifold, yet fails the topological-phase / code-property hypotheses (cf. `arXiv:1106.3267`, Sec. III).

---

## Theorem 2 — Independent Finite-Torus Reproduction of $\mathrm{DYL}$ Levin–Wen Code Property, Hermitianization Loss, Krein Metric, and $Q$-Breaking String Tension

**Code:** `scripts/prove_theorem_2.py` $\to$ `data/results_t2.json` (80-dps Arb + dense/sparse ED + C++17 cross-check).

**Prior work credited:** The generalized (biorthogonal) topological code property of the non-Hermitian $\mathrm{DYL}$ string-net model, its loss upon Hermitianization ($H^\dagger H$, $H_p^\dagger H_p$, and the projector parent $H_{\mathrm{herm}} = J_p \sum_p P_p$), and the string-tension stability comparison between $\mathrm{DFib}$, $\mathrm{DYL}$, and Hermitianized $\mathrm{DYL}$ are **established prior results** of Freedman–Gukelberger–Hastings–Trebst–Troyer–Wang (`arXiv:1106.3267`, Sec. III). Below we present an independent explicit lattice verification and finite-torus benchmark (adding 80-dps Arb checks across all 175 columns of the $2\times 2$ torus, the explicit diagonal Krein metric $\eta_3 = (-1)^{n_{3\tau}/2}$, and $2\times 2$ vs $2\times 3$ real/imaginary string-tension numbers).

We construct the exact trivalent honeycomb torus Levin–Wen Hamiltonian $H_0 = -\sum_p B_p$ on the minimal simple-hexagon $2\times 2$ torus ($N_p=4$, 8 vertices, 12 edges, $\dim \mathcal{H}_{\mathrm{SN}}=175$, zero inner/outer edge overlap; note the smaller $1\times 2$ torus has self-overlapping hexagon legs `inner[5] == outer[1]`) and the $2\times 3$ torus ($N_p=6$, 12 vertices, 18 edges, $\dim \mathcal{H}_{\mathrm{SN}}=2250$, `nnz(H_0) = 81786`).

1. **Exact 80-dps Arb plaquette algebra ($2\times 2$, all 175 columns):**
   - $\mathrm{DFib}$: $\|B_0^2-B_0\|_{\max}=5.27\times 10^{-81}$, $\|[B_0,B_1]\|_{\max}=7.91\times 10^{-82}$, $\|B_0^T-B_0\|_{\max}=5.27\times 10^{-82}$, $\|B_0-B_0^\dagger\|_{\max}=5.27\times 10^{-82}$, $|\operatorname{Tr} P_{\mathrm{GS}} - 4| = 2.70\times 10^{-79}$.
   - $\mathrm{DYL}$: $\|B_0^2-B_0\|_{\max}=3.80\times 10^{-79}$, $\|[B_0,B_1]\|_{\max}=2.32\times 10^{-80}$, $\|B_0^T-B_0\|_{\max}=8.43\times 10^{-81}$, **$\max_{ij}|(B_0-B_0^\dagger)_{ij}| = 7.798110$** (`||H-H†||_F = 69.8726`), $|\operatorname{Tr} P_{\mathrm{GS}} - 4| = 1.55\times 10^{-78}$.
2. **Exact real integer spectrum, $\mathrm{GSD}=4$, and indefinite Krein metric:** On $2\times 2$, $H_{\mathrm{DYL}}$ has exact integer levels $\{-4:4,\, -3:4,\, -2:54,\, -1:64,\, 0:49\}$ (matching the real algebraic gauge `1106.3267` Eq. (7) to `1.06e-12` with `alg_max_imag = 0.0`). On any trivalent graph, $n_{3\tau}$ (number of $(\tau,\tau,\tau)$ vertices) is even, and the diagonal indefinite Krein metric $\eta_3 = (-1)^{n_{3\tau}/2}$ — signature **`(83, 92)`** on $2\times 2$ — satisfies exact $\eta_3$-pseudo-Hermiticity $\|\eta_3 H - H^\dagger \eta_3\|_F/\|H\|_F = 9.05\times 10^{-17}$ and exact antiunitary symmetry $\Theta = \eta_3 K$ (`err = 0.0`). The oblique biorthogonal ground-state projector $P_{\mathrm{GS}}$ has relative idempotency error `1.20e-13` and largest singular value `433.58` (vs `1.0` for Hermitian $\mathrm{DFib}$).
3. **Code-property (TQO-1) separation across all 12 single-edge $n_{\tau,e}$ operators:**
   - $\mathrm{DFib}$: biorthogonal `4.02e-17`, right-only `7.36e-17`.
   - $\mathrm{DYL}$ biorthogonal $P_{\mathrm{GS}}$: **`9.03e-14`** (exact code property).
   - $\mathrm{DYL}$ right-only orthogonal $P_R$: **`0.0133`** (`1.47×10^11×` worse).
   - Hermitianized parent $(H_{\mathrm{DYL}}+4)^\dagger(H_{\mathrm{DYL}}+4)$ (per `1106.3267` Sec. III): **`0.0133`** (identical right ground-state subspace, immediately loses the code property!).
4. **$Q$-breaking local string-tension perturbation $V = \lambda \sum_e n_{\tau,e}$ ($[V, B_p] \neq 0$, $[V, Q] \neq 0$):**
   - Small-$\lambda$ splitting scaling ratio $\delta E_4(0.02)/\delta E_4(0.01)$: Hermitianized $H^\dagger H$ gives **`1.767`** (nearly linear, gap collapses to `0.0` by $\lambda=0.02$), whereas $\mathrm{DFib}$ gives **`4.097`** and $\mathrm{DYL}$ gives **`4.114`** (quadratic $\mathcal{O}(\lambda^2)$ scaling on the $2\times 2$ torus whose minimal non-contractible loop has length 2).
   - Finite-size comparison (real $\lambda$, which preserves $\Theta=\eta_3 K$): at $\lambda = 0.05$, $\delta E_4^{\mathrm{DYL}}$ drops from `0.022565` ($2\times 2$, $\Delta_{\mathrm{Re}}=0.8544$) to `0.017718` ($2\times 3$, $\Delta_{\mathrm{Re}}=0.8115$); at $\lambda = 0.10$, from `0.086728` ($2\times 2$, $\Delta_{\mathrm{Re}}=0.8628$, $\max|\mathrm{Im}\,E_4|=2.73\times 10^{-14}$) to `0.078971` ($2\times 3$, $\Delta_{\mathrm{Re}}=0.7461$, $\max|\mathrm{Im}\,E_4|=4.18\times 10^{-13}$). All four lowest levels remain real up to $\lambda=0.25$ on $2\times 3$ (`max_im = 7.34e-15`).
   - Breaking $\Theta=\eta_3 K$ via imaginary string tension $V = i\gamma\sum_e n_{\tau,e}$ immediately lifts the low-4 eigenvalues off the real axis (`max_im = 0.0665` at $\gamma=0.02$, `0.1695` at $\gamma=0.05$, `0.3797` at $\gamma=0.10$ on $2\times 2$).

**Honest limitation:** Finite $2\times 2$ and $2\times 3$ tori do **not** prove asymptotic stability in the thermodynamic limit $L\to\infty$ under arbitrary $Q$-breaking local perturbations (including $\Theta$-breaking ones); that remains **open**.

---

## Theorem 3 — $Q$-Breaking Local Perturbations in Non-Hermitian $\mathbb{Z}_2$ Toric Codes

**Code:** `scripts/prove_theorem_3.py` $\to$ `data/results_t3.json` (SymPy + 80-dps Arb + 2D ED + C++17 cross-check `T3_max_err = 1.81e-10`).

1. **PCR-3061 limitation check:** Direct calculation confirms $I(P) = \operatorname{Tr}(P\Theta P\Theta^{-1}) = 0.0$ for $H_{\mathrm{triv}} = i\sum_{j=1}^{n_q} Z_j$ with $\Theta = (\prod_j X_j) K$ at $n_q = 1, 2, 4$ ($\mathrm{GSD}=1$).
2. **Exact 1D single-line-of-edges Jordan–Wigner thermodynamic-limit theorem at $J_0 = 0$ (not PCR-3061's $J_0 \neq 0$ model):** Consider the **$J_0 = 0$** stabilizer Hamiltonian $H_0 = i\sum_j S_j$ — explicitly **not** PCR-3061's interacting model $H_0^{\mathrm{PCR}} = i\sum_j S_j + J_0\sum_{\langle jk\rangle} S_j S_k$ with real nonzero $J_0$ (adding star–star couplings $A_j A_{j+1} = \tau_{j-1}^z\tau_{j+1}^z$ yields next-nearest-neighbor four-fermion interactions and breaks free-fermion integrability; accordingly, this item does **not** remove PCR-3061's $Q$-conservation limitation for its $J_0 \neq 0$ model). Perturb $H_0 = i\sum_j S_j$ by a real $Q$-breaking field $V_{\mathrm{line}} = h\sum_{e\in\mathcal{L}} Z_e$ acting **only along a single closed horizontal line $\mathcal{L}$ of edges** (leaving all off-line stars $A_v$, $v\notin\mathcal{L}$, and all plaquettes $B_p$ unperturbed; contrast with turning on $h\sum_e Z_e$ on **all** edges, which maps the $B_p=+1$ sector of the toric code to a **2D** non-Hermitian transverse-field Ising model, treated only by finite-size 2D ED in item 3 below). In the fixed $B_p=+1$, $A_{v\notin\mathcal{L}}=+1$ sector, dropping the constant off-line terms leaves
   $$
   -i(H_0|_{\mathcal{L}} + hV_{\mathrm{line}}) = \sum_{v\in\mathcal{L}} A_v - ih\sum_{e\in\mathcal{L}} Z_e.
   $$
   Writing $A_{v_j} = \sigma_j^x$ and $Z_{e_j} = s_{x,j}\sigma_j^z\sigma_{j+1}^z$ (with boundary twist fixed by $W_x^Z = \prod_{e\in\mathcal{L}} Z_e = s_x = \pm 1$, global constraint $\prod_{v\in\mathcal{L}} A_v = \prod_{v\notin\mathcal{L}} A_v = +1$, and decoupled $W_y^Z = \pm 1$), Kramers–Wannier duality ($\sigma_j^x = \tau_{j-1}^z\tau_j^z$, $s_{x,j}\sigma_j^z\sigma_{j+1}^z = \tau_j^x$, followed by $\prod_{j\,\mathrm{even}}\tau_j^x$ on even $L$) maps this 1D slice to the **1D chain**
   $$
   H_{1\mathrm{D}}(h) = -\sum_{j=1}^L \tau_j^z\tau_{j+1}^z - ih\sum_{j=1}^L \tau_j^x,
   $$
   with periodic boundary conditions on $\tau_j^z$ and fermion parity $\prod_j \tau_j^x = s_x$. SymPy verifies the exact Bogoliubov dispersion $\epsilon_k = 2\sqrt{1 - h^2 - 2ih\cos k}$, whose real part satisfies $\min_k \mathrm{Re}\,\epsilon_k = 2\sqrt{1-h^2} > 0$ uniformly in $L$ for all $0 \le h < 1$ (attained at $k=\pi/2$), with an exact 2nd-order exceptional point at $(h_c, k_c) = (1, \pi/2)$ (scaling exponent `0.500000`, $L=8$ even-parity ED agreement `2.31e-14` at $h=0.4$ and `3.00e-14` at $h=1.0$). Thus, **for this $J_0 = 0$ 1D single-line-of-edges perturbation**, a centered isolating contour stays gapped without $Q$-conservation up to $h_c=1$. This does **not** prove a thermodynamic-limit gap for PCR-3061's $J_0 \neq 0$ model or for the 2D all-edge TFIM.
3. **Finite-size 2D exact diagonalization (`2×2` full 256-dim vs dual-Ising sector error `2.85e-14`, exact $\Theta$-invariance error `0.00e+00`):**
   - **Case A at $J_0 = 0$** ($i\sum_j S_j + h\sum_e s_e Z_e$, $\Theta$-preserving, $Q$-breaking; **not** PCR-3061's $J_0 \neq 0$ model): stays isolated on $2\times 3$ with `gap_c = 3.9601` ($h=0.1$), `3.8410` ($h=0.2$), `3.3779` ($h=0.4$), `2.5533` ($h=0.6$), closing at $h=1.0$.
   - **Case A, illustrative nonzero $J_0 = 0.2$** (nearest-neighbor star–star + plaquette–plaquette adjacency, $2M$ bonds each; one finite-size choice within PCR-3061's bounded-degree family, **not** a thermodynamic-limit proof): on $2\times 2$ ($\dim_{\mathrm{sec}}=8$), `gap_c = 4.2495` ($h=0.1$), `4.1004` ($h=0.2$), `3.6465` ($h=0.4$, `split4 = 0.4525`, unit-radius contour isolates), `3.0386` ($h=0.6$, `split4 = 1.0346`), closing at $h=1.5$; on $2\times 3$ ($\dim_{\mathrm{sec}}=32$), `gap_c = 4.2811` ($h=0.1$), `4.1989` ($h=0.2$), `3.8560` ($h=0.4$, `split4 = 0.4688`, unit-radius contour isolates), `3.1308` ($h=0.6$, `split4 = 1.0611`), closing at $h=1.0$.
   - **Case B** (Hermitian toric code $-\sum S_j + i\gamma\sum_e Z_e$, cf. Shackleton & Scheurer `arXiv:2005.09668`): exact $\mathcal{PT}$ protection ($\max|\mathrm{Im}\,E_4| = 0.0$) on even×even $2\times 2$ up to the exact EP at $\gamma=1.0$ (jumping to `2.6533` at $\gamma=1.2$), contrasted with immediate $\mathcal{O}(\gamma^3)$ complex splitting on $2\times 3$ (`0.0008, 0.0061, 0.0503` at $\gamma=0.1, 0.2, 0.4$) and $3\times 3$ (`0.0021, 0.0147, 0.0623`), while the 4-fold complex splitting at $\gamma=0.1$ drops **`9.2×`** from `0.0394` ($2\times 2$) to `0.0043` ($3\times 3$).
   - **Case C** (non-normal nilpotent $i\gamma\sum_e \sigma_e^+$ on $2\times 2$): breaks $A_v, B_p, Q$ completely, yet retains `gap_c = 3.9619` ($\gamma=0.05$), `3.9183` ($\gamma=0.1$), `3.8144` ($\gamma=0.2$), `2.8325` ($\gamma=0.8$) with quadratic $\delta E_4 \approx \gamma^2$ (`0.0025, 0.0100, 0.0394`).

Still, the $\mathbb{Z}_2$ toric code has $\rho_{\mathrm{FP}}=1$ (Hermitian-realizable anyon theory; $\mathcal{I}_{\mathrm{NU}}=0$ in the standard positive spherical structure), and full 2D analytic proof for **PCR-3061's $J_0 \neq 0$ model**, the **all-edge 2D TFIM**, and non-integrable mixed complex fields $(h_x, h_z)$ remains **open**.

---

## Theorem 4 — Independent Audit of Generalized Ideal Chern Bands (`arXiv:2512.11084v2`) and Exceptional Kitaev Spin Liquid (`arXiv:2007.04329v2`)

**Code:** `scripts/prove_theorem_4.py` $\to$ `data/results_t4.json` (80-dps Arb + FHS + bosonic ED + C++17 cross-check `T4_max_err = 6.68e-16`).

### 4A. Non-Hermitian Kapit–Mueller model (`arXiv:2512.11084v2`, May 2026)

Using Eqs. (1)–(5) and the End Matter hopping $J_{ij} = (-1)^{x_{ij}+y_{ij}+x_{ij}y_{ij}} e^{-(\pi/2)(1-\phi)(x_{ij}^2+y_{ij}^2)} e^{-i\pi y_{ij}(x_i+x_j)\phi}$ at $\phi=1/2$ ($q=2$):
- **Cylinder similarity transform:** $H_0(\kappa) = S H_0(0) S^{-1}$ holds to **`3.95e-16`**, giving boundary amplification $S(x=5)/S(0) = 1739.38$ ($\kappa=1.9$) and $18351.69$ ($\kappa=2.5$), matching Fig. 1(c). Thus the cylinder skin-Laughlin phase is similarity-equivalent to Hermitian Laughlin $\nu=1/2$.
- **Torus generalized ideal Chern band:** Across $\kappa \in \{0.0, 0.6, 1.9\}$, the flat band stays pinned at $E=-1$ (max error $\le 9.55\times 10^{-15}$; also `3.43e-15` at $\kappa=2.5$ above the single-particle gap closing $\kappa_0 \approx 2.0$, where $\min|E_{\mathrm{remote}}+1|=1.49\times 10^{-8}$), the remote band turns complex (`max Im = 0.2044` at $\kappa=0.6$, `1.8523` at $\kappa=1.9$, `4.7563` at $\kappa=2.5$), the biorthogonal Chern number remains quantized at $C^{LR} = -1.00000000$ (CCW MBZ convention), and the complex quantum geometric tensor satisfies $\mathrm{Tr}(g^{LR}) = \Omega_{xy}^{LR}$ to `1.11e-16` (Re) and `5.55e-17` (Im) at $\kappa=0.6$ (`max Im Ω = 0.1937`).
- **Interacting bosonic Laughlin $\nu=1/2$:** Brute-force circular $(1,2)$-admissible enumeration reproduces Fig. 3(c)'s exact generalized Pauli count $N_{\mathrm{PES}}(12, 3, p=2) = (12/3)\binom{8}{2} = \mathbf{112}$. Exact biorthogonal band-projected ED on the $L_x=4, L_y=4$ torus ($N_\phi=8, n_b=4$, Fock dim `330`) yields two exact zero modes and locates the negative-collective-mode crossing at **`κ_c = 0.598065`**, agreeing to `0.00193` (`0.32%`) with the visually inspected Fig. 4(a) value `~0.60` (`κ_c ≪ κ_0 = 2.0`).

### 4B. Exceptional Kitaev honeycomb spin liquid (`arXiv:2007.04329v2`, card source 2)

At Fig. 1's parameters $G_x = 2$, $G_y = 1$, $G_z = 2.5 e^{i\pi/3}$, exact 80-dps Arb law-of-cosines inversion solves $A(\mathbf{q})A(-\mathbf{q}) = 0$ for **4** exceptional points (residuals $\le 2.63\times 10^{-79}$): $(\pm 1.704634, \pm 2.957607)$ and $(\pm 2.484156, \pm 1.231183)$, with square-root dispersion exponent `0.500006` and `234` bulk Fermi-arc hits ($\mathrm{Re}\,E=0$). Because it is strictly **gapless**, no isolating contour surrounds a finite many-body multiplet.

---

## Theorem 5 — Unified 7-Class Diagnostic Atlas

**Code:** `scripts/prove_theorem_5.py` $\to$ `data/results_t5.json`.

Dynamically combining T1–T4 separates all seven candidate classes in the PC-2241 literature:
- Only **`C7` ($\mathrm{DYL}$ string-net)** simultaneously exhibits a gapped real-spectrum isolating contour (on $2\times 2, 2\times 3$ tori), fractional non-Abelian topological order ($\mathrm{GSD}=4$, exact biorthogonal TQO-1 `9.03e-14`), separation from trivial product states ($\mathrm{GSD}=4$ vs $1$), and intrinsic non-pseudo-unitary MTC obstruction (**ENO $\rho_{\mathrm{FP}} = 0.1458980338 < 1$**, Freedman et al. Theorem IV.5 no-go under its local-normalizer / uniform-gap topological-phase hypotheses).
- Classes `C1` (trivial product), `C2`/`C3` ($\mathbb{Z}_2$ toric code), `C5` (dissipative/Zeno FQH $\nu=1/3$), and `C6` (skin-Laughlin KM $\nu=1/2$) all have ENO $\rho_{\mathrm{FP}}=1$, while `C4` (exceptional Kitaev) is gapless.
- All seven classes honestly carry `satisfies_all_PC2241_criteria: false` because generic $Q$-breaking thermodynamic-limit stability of $\mathrm{DYL}$ remains **open**.

---

## Transcribed-Literature Consistency Check

**Code:** `scripts/audit_literature.py` $\to$ `data/audit_report.json`.

*Methodology note:* `scripts/audit_literature.py` does **not** open or parse PDF files at runtime. It compares manually transcribed reference values from primary PDFs (inspected separately outside `repo/` via Ghostscript `txtwrite` and `png16m`) against the computed JSON outputs `data/results_t1..t4.json`, computing `abs_diff`, `rel_diff`, and `flagged = (abs_diff > tol_abs)` arithmetically for every entry.

- `13` `checked_by_calculation` entries (**`3` flagged**):
  - **`AUD-01` [flagged]:** `arXiv:1106.3267` p. 2, Eq. (4) (PNG inspected) prints outer-leg subscripts $F_a, F_b, F_c, F_d, F_d, F_d$ (4 distinct instead of 6: last two should be $F_e, F_f$).
  - **`AUD-03` [flagged]:** `arXiv:2108.05730v3` p. 6, Appendix prints the $\mathrm{su}(2)_k$ truncation rule as $a+b+c \ge k$ instead of $a+b+c \le k$ (giving `1` admissible integer-spin triple at $k=3$ instead of `5`, excluding the vacuum triple $(0,0,0)$).
  - **`AUD-04` [flagged]:** `arXiv:2108.05730v3` p. 4, Eq. (15) prints $|h_2|=|h_3|=2/5$ whereas `arXiv:1902.11241` p. 1 and Galois conjugation $\sigma(e^{4\pi i/5})=e^{-2\pi i/5}$ give conformal weight $|h|=1/5$ (a factor-of-2 convention/typo, $\Delta=2h$ or $\theta=e^{i\pi h}$, while their Eq. (8) correctly writes $e^{\pm 2\pi i/5}$).
  - Unflagged agreements: `AUD-02` ($2\sqrt{2}\phi^2 = 7.404918$, Frobenius corollary of H. Yang `2601.06821v3` Thm 2.5), `AUD-05` ($-\ln D_{\mathrm{YL}}^2 = -0.323507$, diff `1.67e-16`), `AUD-06` (Pauli count `112`), `AUD-07` (`κ_c = 0.598065` vs `~0.60`), `AUD-08` (ideal QGT residual `1.11e-16`, $|C^{LR}|=1$), `AUD-09` (`4` Kitaev EPs), `AUD-10` (PCR-3061 $I(P_{\mathrm{triv}})=0$), `AUD-11` ($\mathrm{DYL}$ torus $\mathrm{GSD}=4$, code property/Hermitianization loss per `1106.3267` Sec. III), `AUD-12` (exact 80-dps Arb bridge between Yang Thm 2.5 operator-norm defect and $2\sqrt{2}\phi^2$), `AUD-13` (non-positive spherical semion $d_s=-1$ has ENO $\rho_{\mathrm{FP}}=1.0$ despite $\mathcal{I}_{\mathrm{NU}}=1.0$).
- `16` `manual_reading_only` background/scoping entries (`1912.10048`, `1812.09133`, `1001.0344`, `1907.07596`, `2005.12635`, `1907.06699`, `2001.04209`, `2005.09668`, `2202.02548`, `2403.03259`, `2607.06934`, `1012.1337`, `2208.01803`, `2409.05852v2`, `2601.06821v3`, `math/0203060v11`).

---

## Independent Cross-Check and Open Questions

Zero-dependency ISO C++17 (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) reproduces T1–T4 independently: `T1 = 1.41018e-15`, `T2 = 3.90799e-13`, `T3 = 1.80938e-10`, `T4 = 6.67659e-16`.

**Remaining open problems:**
1. Proving or disproving thermodynamic-limit ($L \to \infty$) stability of the non-Hermitian $\mathrm{DYL}$ string-net model under generic $Q$-breaking local perturbations (both $\Theta$-preserving and $\Theta$-breaking, without imposing stabilizer conservation).
2. Extending 2D $Q$-breaking stability beyond the $J_0=0$ 1D single-line-of-edges chain slice to **PCR-3061's $J_0 \neq 0$ model**, the **2D all-edge TFIM**, generic non-integrable complex fields $(h_x, h_z)$, and non-normal dissipators.
3. Constructing a 2D interacting non-Hermitian lattice model realizing a **chiral** non-unitary topological order (or proving a Lieb–Robinson no-go theorem for generic non-Hermitian Hamiltonians with finite resolvent bounds).
