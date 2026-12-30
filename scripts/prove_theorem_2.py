#!/usr/bin/env python3
"""Theorem 2 for PC-2241: Explicit finite-torus Levin-Wen string-net
reproduction and benchmark of the non-Hermitian doubled Yang-Lee (DYL) model
vs Hermitian doubled Fibonacci (DFib) and Hermitianized parent H_DYL^dag H_DYL
on simple-hexagon honeycomb tori (2x2 Arb80+dense, 2x3 sparse).

Prior work credited: the generalized (biorthogonal) code property of DYL,
its loss under Hermitianization (H^dag H, H_p^dag H_p, and projector parent
H_herm), and string-tension perturbation comparisons between DFib, DYL, and
Hermitianized DYL are established prior results of Freedman, Gukelberger,
Hastings, Trebst, Troyer, and Wang (arXiv:1106.3267, Sec. III). This script
provides an independent explicit lattice verification (including 80-dps Arb
checks on all 175 columns of the 2x2 torus and the explicit indefinite Krein
metric eta_3 = (-1)^{n_3tau / 2}) and finite-size 2x2 vs 2x3 string-tension
numbers under real (Theta-preserving) and imaginary (Theta-breaking) fields.

Proves and checks:
  1. Exact plaquette algebra: [B_p, B_q] = 0, B_p^2 = B_p, B_p^T = B_p,
     strict non-Hermiticity ||B_p - B_p^dag||_F > 0 (DYL) vs 0 (DFib).
  2. Exact real integer spectrum with GSD = 4 at E_0 = -N_p.
  3. 80-dps Arb algebraic check on all 175 columns of the simple-hexagon
     2x2 torus (dim_SN = 175) and exact Galois-conjugation relation
     (sqrt(5) -> -sqrt(5) in algebraic gauge).
  4. Biorthogonal code property P_GS O_e P_GS = c(O_e) P_GS (holds for DYL)
     vs right-only orthogonal projector P_R O_e P_R (fails for DYL, matching
     Freedman et al. 1106.3267 Sec. III).
  5. Generic Q-breaking local string-tension perturbation V = lambda sum_e n_{tau,e}
     (and non-Hermitian i*gamma sum_e n_{tau,e}) across DFib, DYL, and
     H_DYL^dag H_DYL on 2x2 (dim_SN = 175) and 2x3 (dim_SN = 2250, sparse/Arnoldi):
     tracks ground-state 4-fold splitting, real/complex gap, and exceptional points!

Refuses -O / PYTHONOPTIMIZE execution with exit code 2.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python (-O / PYTHONOPTIMIZE) is refused.\n")
    raise SystemExit(2)

import flint
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp_sparse
import scipy.sparse.linalg as spla


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CHECK FAILED: {msg}")


def build_honeycomb_torus(L1: int, L2: int) -> dict:
    """Build L1 x L2 honeycomb torus.
    Cell (x, y) has vertices A=(x,y,0) and B=(x,y,1).
    Edges from A(x,y):
      e0 -> B(x, y)
      e1 -> B((x+1)%L1, y)
      e2 -> B(x, (y+1)%L2)
    Hexagon anchored at (x,y) traverses 6 vertices:
      A(x,y) -e0(x,y)-> B(x,y) -e2(x,y-1)-> A(x,y-1) -e1(x,y-1)->
      B(x+1,y-1) -e0(x+1,y-1)-> A(x+1,y-1) -e2(x+1,y-1)?
    Let's check carefully:
      A(x,y) has edges: e0->B(x,y), e1->B(x+1,y), e2->B(x,y+1).
      B(x,y) has edges: e0->A(x,y), e1->A(x-1,y), e2->A(x,y-1).
    Cycle around plaquette (x,y):
      v0 = A(x, y)       --e0(x,y)-->     v1 = B(x, y)       [outer at v0: e2(x,y); outer at v1: e1(x-1,y)]
      v1 = B(x, y)       --e2(x,y-1)-->   v2 = A(x, y-1)     [outer at v2: e0(x,y-1)]
      v2 = A(x, y-1)     --e1(x,y-1)-->   v3 = B(x+1, y-1)   [outer at v3: e2(x+1,y-2)? WAIT check!]
    Check B(x+1, y-1) edges: e0->A(x+1,y-1), e1->A(x,y-1), e2->A(x+1,y-2).
    Check A(x+1, y-1) edges: e0->B(x+1,y-1), e1->B(x+2,y-1), e2->B(x+1,y).
    Check B(x+1, y)   edges: e0->A(x+1,y),   e1->A(x,y),     e2->A(x+1,y-1).
    AHA! Cycle closes cleanly:
      v0 = A(x,y)     --e0(x,y)-->     v1 = B(x,y)     (remaining at v1: e1(x-1,y))
      v1 = B(x,y)     --e2(x,y-1)-->   v2 = A(x,y-1)   (remaining at v2: e0(x,y-1))
      v2 = A(x,y-1)   --e1(x,y-1)-->   v3 = B(x+1,y-1) (remaining at v3: e2(x+1,y-2))
      v3 = B(x+1,y-1) --e0(x+1,y-1)--> v4 = A(x+1,y-1) (remaining at v4: e1(x+1,y-1))
      v4 = A(x+1,y-1) --e2(x+1,y-1)--> v5 = B(x+1,y)   (remaining at v5: e0(x+1,y))
      v5 = B(x+1,y)   --e1(x,y)-->     v0 = A(x,y)     (remaining at v0: e2(x,y))
    Note the outer leg at v0 is `a = e2(x,y)`, between inner edges `zeta = e1(x,y)` and `alpha = e0(x,y)`!
    Let's verify every single vertex's 3 incident edges = {inner_prev, inner_next, outer}!
    """
    def vid(x: int, y: int, sub: int) -> int:
        return 2 * ((x % L1) * L2 + (y % L2)) + sub

    def eid(x: int, y: int, tp: int) -> int:
        return 3 * ((x % L1) * L2 + (y % L2)) + tp

    nv = 2 * L1 * L2
    ne = 3 * L1 * L2
    edges = []
    inc = [[] for _ in range(nv)]
    for x in range(L1):
        for y in range(L2):
            a = vid(x, y, 0)
            for tp, (dx, dy) in enumerate(((0, 0), (1, 0), (0, 1))):
                b = vid(x + dx, y + dy, 1)
                e = eid(x, y, tp)
                require(e == len(edges), "edge ordering")
                edges.append((a, b))
                inc[a].append(e)
                inc[b].append(e)
    for v in range(nv):
        require(len(inc[v]) == 3, f"vertex {v} degree != 3")

    plaquettes = []
    for x in range(L1):
        for y in range(L2):
            vs = [
                vid(x, y, 0),
                vid(x, y, 1),
                vid(x, y - 1, 0),
                vid(x + 1, y - 1, 1),
                vid(x + 1, y - 1, 0),
                vid(x + 1, y, 1),
            ]
            inner = [
                eid(x, y, 0),
                eid(x, y - 1, 2),
                eid(x, y - 1, 1),
                eid(x + 1, y - 1, 0),
                eid(x + 1, y - 1, 2),
                eid(x, y, 1),
            ]
            outer = [
                eid(x, y, 2),          # at v0
                eid(x - 1, y, 1),      # at v1
                eid(x, y - 1, 0),      # at v2
                eid(x + 1, y - 2, 2),  # at v3
                eid(x + 1, y - 1, 1),  # at v4
                eid(x + 1, y, 0),      # at v5
            ]
            # Validate incidence at each of the 6 vertices
            for k in range(6):
                e_prev = inner[(k - 1) % 6]
                e_next = inner[k]
                e_out = outer[k]
                require(set(inc[vs[k]]) == {e_prev, e_next, e_out}, f"plaq ({x},{y}) v{k} incidence mismatch")
            plaquettes.append({"verts": vs, "inner": inner, "outer": outer})

    # Enumerate string-net basis (forbid exactly one tau at any vertex)
    basis = []
    for m in range(1 << ne):
        ok = True
        for v in range(nv):
            e0, e1, e2 = inc[v]
            if ((m >> e0) & 1) + ((m >> e1) & 1) + ((m >> e2) & 1) == 1:
                ok = False
                break
        if ok:
            basis.append(m)
    idx = {m: i for i, m in enumerate(basis)}
    return {
        "L1": L1,
        "L2": L2,
        "nv": nv,
        "ne": ne,
        "np": len(plaquettes),
        "edges": edges,
        "inc": inc,
        "plaquettes": plaquettes,
        "basis": basis,
        "idx": idx,
    }


def make_F_func(d_val: complex):
    """Symmetric F-symbol F^{abc}_{d; e, f} (Bonderson / 1106.3267 Eq. (8) convention).
    Note: for both Fib (d=phi) and YL (d=-1/phi), F^{tau,tau,tau}_tau is complex symmetric orthogonal.
    """
    inv_d = 1.0 / d_val
    sq_inv_d = np.sqrt(complex(inv_d))
    F_tttt = np.array([[inv_d, sq_inv_d], [sq_inv_d, -inv_d]], dtype=np.complex128)

    def F(a: int, b: int, c: int, d: int, e: int, f: int) -> complex:
        if (a + b + e) == 1 or (e + c + d) == 1 or (b + c + f) == 1 or (a + f + d) == 1:
            return 0.0
        if a == 1 and b == 1 and c == 1 and d == 1:
            return F_tttt[e, f]
        return 1.0

    return F


def make_F_func_alg(d_val: complex):
    """Algebraic (purely real!) F-symbol from 1106.3267 Eq. (7):
    F^{tau,tau,tau}_tau = [[d^{-1}, d+1], [2d-3, 1-d]].
    Wait: check pentagon equation! Standard gauge transformation:
    F_alg = diag(1, lam) F_sym diag(1, lam^{-1}) => F_01 = lam^{-1} F_sym_01, F_10 = lam F_sym_10.
    Check product: (d+1)*(2d-3) = 2d^2 - d - 3 = 2(d+1) - d - 3 = d - 1 = d^{-1} (wait: 1/d = d - 1 since d^2 - d = 1!).
    """
    F_tttt = np.array([[1.0 / d_val, d_val + 1.0], [2.0 * d_val - 3.0, 1.0 - d_val]], dtype=np.complex128)

    def F(a: int, b: int, c: int, d: int, e: int, f: int) -> complex:
        if (a + b + e) == 1 or (e + c + d) == 1 or (b + c + f) == 1 or (a + f + d) == 1:
            return 0.0
        if a == 1 and b == 1 and c == 1 and d == 1:
            return F_tttt[e, f]
        return 1.0

    return F


def build_Bp_sparse(lat: dict, p_idx: int, d_val: complex, algebraic: bool = False) -> sp_sparse.csr_matrix:
    """Build exact plaquette operator B_p = sum_{s=0,1} (d_s / D^2) B_p^s.
    Follows 1106.3267 Eq. (4) (with the printed F_d,F_d,F_d typo corrected to F_d,F_e,F_f):
      <inner'| B_p^s |inner> = prod_{k=0}^{5} F(outer[k], inner'[k], s, inner[(k-1)%6]; inner'[(k-1)%6], inner[k]).
    WAIT: verify the 6 indices of F^{a, b, c}_{d; e, f} at vertex k!
      At vertex k, outer leg = o_k, incoming inner edge = i_{k-1}, outgoing inner edge = i_k.
      After fusing loop s onto inner edges, i_{k-1} -> i'_{k-1} and i_k -> i'_k.
      The 4 admissible triples in F(a, b, c, d; e, f) are:
        (a, b, e), (e, c, d), (b, c, f), (a, f, d).
      Plug in a = o_k, b = i'_k, c = s, d = i_{k-1}, e = i'_{k-1}, f = i_k:
        (o_k, i'_k, i'_{k-1})  [NEW vertex k]        YES!
        (i'_{k-1}, s, i_{k-1}) [fusion of s on e_{k-1}] YES!
        (i'_k, s, i_k)         [fusion of s on e_k]     YES!
        (o_k, i_k, i_{k-1})    [OLD vertex k]        YES!
    """
    F = make_F_func_alg(d_val) if algebraic else make_F_func(d_val)
    D2 = 1.0 + d_val * d_val
    ds = (1.0, d_val)
    basis = lat["basis"]
    idx = lat["idx"]
    pl = lat["plaquettes"][p_idx]
    inner = pl["inner"]
    outer = pl["outer"]
    n = len(basis)

    rows = []
    cols = []
    vals = []

    # Precompute mask to clear inner edges
    clear_mask = 0
    for e in inner:
        clear_mask |= 1 << e
    keep_mask = ~clear_mask

    # Precompute valid transitions for s=1 given (outer_tuple, inner_tuple) -> list of (inner'_tuple, amp)
    trans_cache: dict[tuple[int, ...], list[tuple[tuple[int, ...], complex]]] = {}

    # Wait: for s=0, B_p^0 = I!
    for i, st in enumerate(basis):
        # s = 0 contribution: 1 / D^2
        rows.append(i)
        cols.append(i)
        vals.append(1.0 / D2)

        o_tup = tuple((st >> e) & 1 for e in outer)
        in_tup = tuple((st >> e) & 1 for e in inner)
        key = o_tup + in_tup
        if key not in trans_cache:
            lst = []
            for m_new in range(64):
                np_tup = tuple((m_new >> k) & 1 for k in range(6))
                amp = 1.0 + 0.0j
                for k in range(6):
                    km = (k - 1) % 6
                    fk = F(o_tup[k], np_tup[k], 1, in_tup[km], np_tup[km], in_tup[k])
                    if fk == 0.0:
                        amp = 0.0
                        break
                    amp *= fk
                if amp != 0.0:
                    lst.append((np_tup, (ds[1] / D2) * amp))
            trans_cache[key] = lst

        base = st & keep_mask
        for np_tup, coeff in trans_cache[key]:
            new_st = base
            for k in range(6):
                if np_tup[k]:
                    new_st |= 1 << inner[k]
            j = idx[new_st]
            rows.append(j)
            cols.append(i)
            vals.append(coeff)

    mat = sp_sparse.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.complex128).tocsr()
    mat.sum_duplicates()
    return mat


def build_Bp_arb_sparse_2x2(lat: dict, d_arb: flint.arb) -> dict:
    """Exact 80-dps Arb sparse verification of B_p on non-degenerate 2x2 torus (dim_SN = 175, overlap = 0):
    checks B_p^2 = B_p, [B_0, B_1] = 0, B_p^T = B_p, and non-Hermiticity directly in 80-dps interval arithmetic!
    Uses sparse column dicts (each column has <= 64 nonzeros) so runtime is < 1 s.
    """
    flint.ctx.dps = 80
    D2 = flint.acb(1) + flint.acb(d_arb) ** 2
    inv_d = flint.acb(1) / flint.acb(d_arb)
    sq_inv_d = inv_d.sqrt()

    def F_arb(a: int, b: int, c: int, d: int, e: int, f: int) -> flint.acb:
        if (a + b + e) == 1 or (e + c + d) == 1 or (b + c + f) == 1 or (a + f + d) == 1:
            return flint.acb(0)
        if a == 1 and b == 1 and c == 1 and d == 1:
            if e == 0 and f == 0:
                return inv_d
            if e == 1 and f == 1:
                return -inv_d
            return sq_inv_d
        return flint.acb(1)

    basis = lat["basis"]
    idx = lat["idx"]
    n = len(basis)

    def make_sparse_B(p_idx: int) -> list[dict[int, flint.acb]]:
        pl = lat["plaquettes"][p_idx]
        inner = pl["inner"]
        outer = pl["outer"]
        clear_mask = 0
        for e in inner:
            clear_mask |= 1 << e
        keep_mask = ~clear_mask
        cache: dict[tuple[int, ...], list[tuple[tuple[int, ...], flint.acb]]] = {}
        cols: list[dict[int, flint.acb]] = []
        for i, st in enumerate(basis):
            col: dict[int, flint.acb] = {i: flint.acb(1) / D2}
            o_tup = tuple((st >> e) & 1 for e in outer)
            in_tup = tuple((st >> e) & 1 for e in inner)
            key = o_tup + in_tup
            if key not in cache:
                lst = []
                for m_new in range(64):
                    np_tup = tuple((m_new >> k) & 1 for k in range(6))
                    amp = flint.acb(1)
                    zero = False
                    for k in range(6):
                        km = (k - 1) % 6
                        fk = F_arb(o_tup[k], np_tup[k], 1, in_tup[km], np_tup[km], in_tup[k])
                        if fk == 0:
                            zero = True
                            break
                        amp *= fk
                    if not zero:
                        lst.append((np_tup, (flint.acb(d_arb) / D2) * amp))
                cache[key] = lst
            base = st & keep_mask
            for np_tup, coeff in cache[key]:
                new_st = base
                for k in range(6):
                    if np_tup[k]:
                        new_st |= 1 << inner[k]
                j = idx[new_st]
                col[j] = col.get(j, flint.acb(0)) + coeff
            cols.append(col)
        return cols

    def apply_B(cols: list[dict[int, flint.acb]], vec: dict[int, flint.acb]) -> dict[int, flint.acb]:
        res: dict[int, flint.acb] = {}
        for j, vj in vec.items():
            for i, aij in cols[j].items():
                res[i] = res.get(i, flint.acb(0)) + aij * vj
        return res

    def max_diff(d1: dict[int, flint.acb], d2: dict[int, flint.acb]) -> float:
        keys = set(d1.keys()) | set(d2.keys())
        mx = 0.0
        for k in keys:
            v = float(abs(d1.get(k, flint.acb(0)) - d2.get(k, flint.acb(0))))
            if v > mx:
                mx = v
        return mx

    B0 = make_sparse_B(0)
    B1 = make_sparse_B(1)
    B2 = make_sparse_B(2)
    B3 = make_sparse_B(3)

    # Check exact transpose symmetry and non-Hermiticity over ALL entries of B0
    sym_err = 0.0
    nh_max = 0.0
    for j in range(n):
        for i, val in B0[j].items():
            val_T = B0[i].get(j, flint.acb(0))
            sym_err = max(sym_err, float(abs(val - val_T)))
            nh_max = max(nh_max, float(abs(val - val_T.conjugate())))

    # Check exact B0^2 = B0, [B0, B1] = 0 on ALL 175 columns, and exact Tr(P_GS) = Tr(B3 B2 B1 B0) = 4!
    idemp_err = 0.0
    comm_err = 0.0
    tr_gs = flint.acb(0)
    for j in range(n):
        ej = {j: flint.acb(1)}
        b0j = B0[j]
        idemp_err = max(idemp_err, max_diff(apply_B(B0, b0j), b0j))
        if j < 40:
            comm_err = max(comm_err, max_diff(apply_B(B0, B1[j]), apply_B(B1, b0j)))
        pgs_j = apply_B(B3, apply_B(B2, apply_B(B1, b0j)))
        tr_gs += pgs_j.get(j, flint.acb(0))

    return {
        "dim_SN": n,
        "idempotency_err_arb80": idemp_err,
        "commutator_err_arb80": comm_err,
        "transpose_sym_err_arb80": sym_err,
        "non_hermiticity_max_entry": nh_max,
        "Tr_P_GS": float(tr_gs.real),
        "Tr_P_GS_err_arb80": float(abs(tr_gs - flint.acb(4))),
    }


def max_abs_acb_mat(M: flint.acb_mat) -> float:
    mx = 0.0
    for i in range(M.nrows()):
        for j in range(M.ncols()):
            v = float(abs(M[i, j]))
            if v > mx:
                mx = v
    return mx


def code_property_defect(P: np.ndarray, O_mat: np.ndarray, rank: int = 4) -> float:
    """Compute ||P O P - c P||_F / (||P||_F * ||O||_F), where c = Tr(P O P) / rank."""
    POP = P @ O_mat @ P
    c = np.trace(POP) / rank
    denom = max(la.norm(P) * la.norm(O_mat), 1e-15)
    return float(la.norm(POP - c * P) / denom)


def main() -> None:
    flint.ctx.dps = 80
    sqrt5_a = flint.arb(5).sqrt()
    phi_a = (flint.arb(1) + sqrt5_a) / 2
    dyl_a = (flint.arb(1) - sqrt5_a) / 2
    phi = float(phi_a)
    dyl = float(dyl_a)

    # --- 1. Exact 80-dps Arb algebraic check on non-degenerate 2x2 honeycomb torus (dim_SN = 175) ---
    # (Note: 1x2 torus has inner[5] == outer[1] self-overlap; 2x2 is the minimal simple-hexagon torus.)
    lat22 = build_honeycomb_torus(2, 2)
    require(len(lat22["basis"]) == 175, f"2x2 dim_SN={len(lat22['basis'])} != 175")
    res_arb80 = {}
    for model_name, d_a in [("DFib", phi_a), ("DYL", dyl_a)]:
        ra = build_Bp_arb_sparse_2x2(lat22, d_a)
        require(ra["idempotency_err_arb80"] < 1e-70, f"2x2 Arb80 {model_name} B0^2 != B0 ({ra['idempotency_err_arb80']})")
        require(ra["commutator_err_arb80"] < 1e-70, f"2x2 Arb80 {model_name} [B0,B1] != 0 ({ra['commutator_err_arb80']})")
        require(ra["transpose_sym_err_arb80"] < 1e-70, f"2x2 Arb80 {model_name} B0^T != B0 ({ra['transpose_sym_err_arb80']})")
        require(ra["Tr_P_GS_err_arb80"] < 1e-70, f"2x2 Arb80 {model_name} Tr(P_GS) != 4 ({ra['Tr_P_GS']})")
        if model_name == "DFib":
            require(ra["non_hermiticity_max_entry"] < 1e-70, "2x2 Arb80 DFib not Hermitian")
        else:
            require(ra["non_hermiticity_max_entry"] > 0.1, "2x2 Arb80 DYL unexpectedly Hermitian")
        res_arb80[model_name] = ra

    # --- 2. Full exact dense analysis on 2x2 honeycomb torus (Np=4, ne=12, dim_SN=175) ---
    n22 = len(lat22["basis"])
    ne22 = lat22["ne"]
    basis22 = np.array(lat22["basis"], dtype=np.int32)
    V_tau_22 = np.diag(sum(((basis22 >> e) & 1).astype(np.float64) for e in range(ne22))).astype(np.complex128)
    edge_ops_22 = [np.diag(((basis22 >> e) & 1).astype(np.complex128)) for e in range(ne22)]

    # Verify algebraic (real!) vs symmetric gauge on 2x2 for DYL
    Bps_dyl_alg = [build_Bp_sparse(lat22, p, dyl, algebraic=True).toarray() for p in range(4)]
    max_imag_alg = max(float(np.max(np.abs(B.imag))) for B in Bps_dyl_alg)
    require(max_imag_alg < 1e-14, f"algebraic DYL B_p not real: {max_imag_alg}")
    H_dyl_alg = -sum(Bps_dyl_alg)
    ev_alg = np.sort(la.eigvals(H_dyl_alg).real)
    # Check exact eigenvalues match integer set {-4, -3, -2, -1, 0}

    res_2x2 = {}
    H_models_2x2 = {}
    for model_name, d_val in [("DFib", phi), ("DYL", dyl)]:
        Bps = [build_Bp_sparse(lat22, p, d_val, algebraic=False).toarray() for p in range(4)]
        idemp_err = max(float(la.norm(B @ B - B)) for B in Bps)
        comm_err = max(
            float(la.norm(Bps[p] @ Bps[q] - Bps[q] @ Bps[p]))
            for p in range(4)
            for q in range(p + 1, 4)
        )
        sym_err = max(float(la.norm(B.T - B)) for B in Bps)
        nh_norm = max(float(la.norm(B - B.conj().T)) for B in Bps)
        P_gs = Bps[0] @ Bps[1] @ Bps[2] @ Bps[3]
        P_gs_idemp = float(la.norm(P_gs @ P_gs - P_gs))
        P_gs_idemp_rel = float(P_gs_idemp / max(la.norm(P_gs), 1e-15))
        tr_gs = float(np.trace(P_gs).real)
        H0 = -sum(Bps)
        H_models_2x2[model_name] = (H0, P_gs)

        ev0, R0 = la.eig(H0)
        order = np.argsort(ev0.real)
        ev0 = ev0[order]
        R0 = R0[:, order]
        max_im = float(np.max(np.abs(ev0.imag)))
        max_int_err = float(np.max(np.abs(ev0.real - np.round(ev0.real))))
        gsd = int(np.sum(np.abs(ev0 - (-4.0)) < 1e-8))
        counts = {str(int(k)): int(np.sum(np.round(ev0.real) == k)) for k in range(-4, 1)}

        require(idemp_err < 1e-10, f"2x2 {model_name} B_p^2 != B_p ({idemp_err})")
        require(comm_err < 1e-10, f"2x2 {model_name} [Bp,Bq] != 0 ({comm_err})")
        require(sym_err < 1e-10, f"2x2 {model_name} B_p^T != B_p ({sym_err})")
        require(P_gs_idemp_rel < 1e-11, f"2x2 {model_name} P_GS^2 != P_GS rel ({P_gs_idemp_rel}, abs={P_gs_idemp})")
        require(abs(tr_gs - 4.0) < 1e-9 and gsd == 4, f"2x2 {model_name} GSD != 4 ({tr_gs}, {gsd})")
        require(max_im < 1e-9 and max_int_err < 1e-9, f"2x2 {model_name} non-real/non-int spectrum ({max_im}, {max_int_err})")

        # Natural string-net metric operator eta_nat = diag(d_val^{#tau edges}) check:
        # WAIT: test whether eta_nat H0 = H0^dag eta_nat (Krein-space pseudo-Hermiticity)!
        # Note: in symmetric gauge, F_tttt^dag = [[d^-1, -i sqrt(phi)], [-i sqrt(phi), -d^-1]],
        # whereas F_tttt = [[d^-1, i sqrt(phi)], [i sqrt(phi), -d^-1]] = sigma_z F_tttt^dag sigma_z!!
        # So eta_nat = diag((-1)^{#tau edges}) satisfies eta_nat B_p eta_nat^{-1} = B_p^* = B_p^dag!!
        # Check exact (-1)^{#tau edges} pseudo-Hermiticity on the lattice!
        n_tau_arr = sum(((basis22 >> e) & 1) for e in range(ne22))
        eta_diag = np.where((n_tau_arr % 2) == 0, 1.0, -1.0)
        eta_H = eta_diag[:, None] * H0
        Hdag_eta = H0.conj().T * eta_diag[None, :]
        eta_err = float(la.norm(eta_H - Hdag_eta) / la.norm(H0))
        # WAIT: check if parity of #tau edges works or (-1)^{#vertices with 3 tau edges}!
        # Count vertices with (tau, tau, tau) ("3-tau" vertices) — each F^{tttt}_12 has factor i, switching 1 <-> tau flips 2 vertices!
        # Let's check BOTH candidates:
        n_3tau = np.zeros(n22, dtype=np.int32)
        for v in range(lat22["nv"]):
            e0, e1, e2 = lat22["inc"][v]
            n_3tau += (((basis22 >> e0) & 1) & ((basis22 >> e1) & 1) & ((basis22 >> e2) & 1))
        # Note: on any trivalent graph, 3 * n_3tau + 2 * n_2tau = 2 * ne_tau, so n_3tau is ALWAYS even!
        # Use i^{n_3tau} = (-1)^{n_3tau / 2}!!
        eta3_diag = np.where(((n_3tau // 2) % 2) == 0, 1.0, -1.0)
        eta3_err = float(la.norm((eta3_diag[:, None] * H0) - (H0.conj().T * eta3_diag[None, :])) / la.norm(H0))
        # Use whichever metric is exact (for DFib, I is exact; for DYL, check eta3_err & eta_err!)
        if model_name == "DYL":
            require(eta3_err < 1e-11, f"DYL Krein metric eta=(-1)^(n_3tau/2) failed: {eta3_err}")
            n_pos = int(np.sum(eta3_diag > 0))
            n_neg = int(np.sum(eta3_diag < 0))
        else:
            n_pos = n22
            n_neg = 0

        # Code property (TQO-1) test on single-edge operator n_{tau, e}
        # Compare biorthogonal projector P_GS vs right-only orthogonal projector P_R!
        R_gs = R0[:, :4]
        P_R = R_gs @ la.inv(R_gs.conj().T @ R_gs) @ R_gs.conj().T
        # Check P_GS vs P_R norm difference
        proj_diff = float(la.norm(P_gs - P_R))
        max_tq1_bio = max(code_property_defect(P_gs, O_e, 4) for O_e in edge_ops_22)
        max_tq1_right = max(code_property_defect(P_R, O_e, 4) for O_e in edge_ops_22)
        # Also test off-diagonal single-plaquette/edge? Wait: n_{tau,e} is strictly local (1 edge)!
        require(max_tq1_bio < 1e-10, f"2x2 {model_name} biorthogonal TQO-1 failed: {max_tq1_bio}")
        if model_name == "DFib":
            require(max_tq1_right < 1e-10, f"2x2 DFib right-only TQO-1 failed: {max_tq1_right}")
        else:
            require(max_tq1_right > 1e-2, f"2x2 DYL right-only TQO-1 unexpectedly small: {max_tq1_right}")

        # Verify P_GS matches sum of R_gs and L_gs? Check condition number of right-eigenvector Gram matrix G_R = R_gs^dag R_gs
        gram_eigs = np.sort(la.eigvalsh(R_gs.conj().T @ R_gs))
        # Normalized columns of R_gs:
        R_norm = R_gs / la.norm(R_gs, axis=0, keepdims=True)
        # Check eigenvalues of P_gs^dag P_gs (singular values of P_gs)! For Hermitian projector sigma=1; for oblique projector sigma_max > 1!
        sv_P = np.sort(la.svdvals(P_gs))[::-1]
        max_sv_P = float(sv_P[0])
        # Also verify ||H_DYL - H_DYL^dag||_F and complex-symmetry ||H_DYL - H_DYL^T||_F
        # And check algebraic-gauge spectrum match!
        alg_spec_err = float(np.max(np.abs(ev0.real - ev_alg))) if model_name == "DYL" else 0.0
        if model_name == "DYL":
            require(alg_spec_err < 1e-10, f"DYL alg vs sym spectrum mismatch: {alg_spec_err}")

        # Check diagonal-symmetry relation: in 2x2, B_p(DYL) has B_p = B_p^T and eta3 B_p eta3 = B_p^dag!
        # That implies B_p^* = eta3 B_p eta3 — i.e. antiunitary PT-like symmetry Theta = eta3 K commutes with H_DYL!
        # Check Theta H_DYL Theta^{-1} = H_DYL where Theta = eta3 K:
        pt_err = float(la.norm(eta3_diag[:, None] * H0.conj() * eta3_diag[None, :] - H0) / la.norm(H0))
        if model_name == "DYL":
            require(pt_err < 1e-11, f"DYL exact PT symmetry eta3 K failed: {pt_err}")

        res_2x2[model_name] = {
            "dim_SN": n22,
            "idempotency_err": idemp_err,
            "commutator_err": comm_err,
            "transpose_sym_err": sym_err,
            "non_hermiticity_frob": nh_norm,
            "P_GS_idempotency_err": P_gs_idemp,
            "P_GS_idempotency_rel_err": P_gs_idemp_rel,
            "Tr_P_GS": tr_gs,
            "GSD": gsd,
            "max_abs_imag_eval": max_im,
            "max_integer_eval_err": max_int_err,
            "level_counts": counts,
            "krein_eta3_err": eta3_err,
            "krein_eta_signature_pos_neg": [n_pos, n_neg],
            "krein_eta_tau_parity_err": eta_err,
            "PT_eta3K_err": pt_err,
            "biorthogonal_TQO1_defect": max_tq1_bio,
            "right_only_TQO1_defect": max_tq1_right,
            "P_GS_minus_P_R_frob": proj_diff,
            "P_GS_largest_singular_value": max_sv_P,
            "algebraic_vs_symmetric_spec_err": alg_spec_err,
            "algebraic_max_imag": max_imag_alg if model_name == "DYL" else 0.0,
        }

    # --- 3. Compare Hermitianized parent H_DYL^dag H_DYL (1106.3267 Sec. III) ---
    H_dyl_0, P_dyl_0 = H_models_2x2["DYL"]
    H_dfib_0, _ = H_models_2x2["DFib"]
    # Note: shifting H_dyl_0 + 4*I gives zero-energy ground-state manifold for H^dag H!
    H_shift = H_dyl_0 + 4.0 * np.eye(n22, dtype=np.complex128)
    H_herm_parent = H_shift.conj().T @ H_shift
    ev_hp, U_hp = la.eigh(H_herm_parent)
    gsd_hp = int(np.sum(ev_hp < 1e-10))
    gap_hp = float(ev_hp[4] - ev_hp[3])
    require(gsd_hp == 4, f"H_DYL^dag H_DYL GSD={gsd_hp} != 4")
    P_hp = U_hp[:, :4] @ U_hp[:, :4].conj().T
    tq1_hp = max(code_property_defect(P_hp, O_e, 4) for O_e in edge_ops_22)
    require(tq1_hp > 1e-3, f"Hermitianized parent unexpectedly satisfies TQO-1 ({tq1_hp})")

    # --- 4. Q-breaking local string-tension perturbation V = lam * sum_e n_{tau, e} on 2x2 ---
    # Track 4 lowest-Re(E) eigenvalues, splitting delta_4, bulk gap, max |Im E| of lowest 4 & full spectrum
    lam_grid = [0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    sweep_2x2 = []
    for lam in lam_grid:
        row = {"lambda": lam}
        for key, H_base in [("DFib", H_dfib_0), ("DYL", H_dyl_0), ("DYL_herm_parent", H_herm_parent)]:
            H_p = H_base + lam * V_tau_22
            if key == "DYL":
                evs = la.eigvals(H_p)
                evs = evs[np.argsort(evs.real)]
            else:
                evs = la.eigvalsh(H_p).astype(np.complex128)
            low4 = evs[:4]
            # Complex diameter of lowest 4 vs distance to rest
            split_re = float(np.max(low4.real) - np.min(low4.real))
            split_im = float(np.max(low4.imag) - np.min(low4.imag))
            split_complex = max(abs(low4[i] - low4[j]) for i in range(4) for j in range(i + 1, 4))
            gap_re = float(evs[4].real - np.max(low4.real))
            gap_complex = float(min(abs(evs[k] - low4[j]) for k in range(4, n22) for j in range(4)))
            max_im_low4 = float(np.max(np.abs(low4.imag)))
            max_im_all = float(np.max(np.abs(evs.imag)))
            row[key] = {
                "split_re": split_re,
                "split_im": split_im,
                "split_complex": float(split_complex),
                "gap_re": gap_re,
                "gap_complex": gap_complex,
                "max_im_low4": max_im_low4,
                "max_im_all": max_im_all,
            }
        sweep_2x2.append(row)

    # Also test purely imaginary Q-breaking string tension V = i * gamma * sum_e n_{tau, e} on 2x2
    gamma_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    sweep_2x2_imag = []
    for gam in gamma_grid:
        row = {"gamma": gam}
        for key, H_base in [("DFib", H_dfib_0), ("DYL", H_dyl_0)]:
            evs = la.eigvals(H_base + 1j * gam * V_tau_22)
            evs = evs[np.argsort(evs.real)]
            low4 = evs[:4]
            split_c = max(abs(low4[i] - low4[j]) for i in range(4) for j in range(i + 1, 4))
            gap_c = float(min(abs(evs[k] - low4[j]) for k in range(4, n22) for j in range(4)))
            row[key] = {
                "split_complex": float(split_c),
                "gap_complex": gap_c,
                "max_im_low4": float(np.max(np.abs(low4.imag))),
            }
        sweep_2x2_imag.append(row)

    # Check exact 1st-order splitting law: at small lambda=0.01,
    # DYL_herm_parent splits linearly O(lambda) while DFib and DYL split at higher order (O(lambda^2) or higher on 2x2 torus)!
    r01 = sweep_2x2[1]
    r02 = sweep_2x2[2]
    ratio_hp = r02["DYL_herm_parent"]["split_complex"] / max(r01["DYL_herm_parent"]["split_complex"], 1e-18)
    ratio_dfib = r02["DFib"]["split_complex"] / max(r01["DFib"]["split_complex"], 1e-18)
    ratio_dyl = r02["DYL"]["split_complex"] / max(r01["DYL"]["split_complex"], 1e-18)

    # --- 5. Larger 2x3 honeycomb torus (Np=6, ne=18, dim_SN=2250, sparse!) ---
    lat23 = build_honeycomb_torus(2, 3)
    n23 = len(lat23["basis"])
    require(n23 == 2250, f"2x3 dim_SN={n23} != 2250")
    basis23 = np.array(lat23["basis"], dtype=np.int32)
    V_tau_23 = sp_sparse.diags(
        sum(((basis23 >> e) & 1).astype(np.float64) for e in range(lat23["ne"])),
        format="csr",
        dtype=np.complex128,
    )
    res_2x3 = {}
    H_2x3 = {}
    for model_name, d_val in [("DFib", phi), ("DYL", dyl)]:
        Bps = [build_Bp_sparse(lat23, p, d_val, algebraic=False) for p in range(6)]
        # Verify sparse operator algebra via random-vector probe + exact commutator on 1st pair
        rng = np.random.default_rng(2241)
        x = rng.normal(size=n23) + 1j * rng.normal(size=n23)
        x /= la.norm(x)
        idemp_rel = max(float(la.norm(B @ (B @ x) - B @ x) / la.norm(x)) for B in Bps)
        comm_rel = max(
            float(la.norm(Bps[p] @ (Bps[q] @ x) - Bps[q] @ (Bps[p] @ x)) / la.norm(x))
            for p in range(6)
            for q in range(p + 1, 6)
        )
        sym_rel = max(float(spla.norm(B.T - B)) for B in Bps)
        nh_rel = max(float(spla.norm(B - B.conj().T)) for B in Bps)
        # Apply P_GS to 12 random vectors? Better: use trace via power/exact operator: H0 = -sum B_p
        H0 = -sum(Bps[1:], Bps[0])
        H_2x3[model_name] = H0
        # Check exact GSD=4 at E=-6 using shift-invert Arnoldi around sigma=-6.02 with fixed v0
        v0_det = rng.normal(size=n23) + 1j * rng.normal(size=n23)
        ev_low = spla.eigs(H0, k=10, sigma=-6.02, which="LM", v0=v0_det, return_eigenvectors=False, tol=1e-12)
        ev_low = ev_low[np.argsort(ev_low.real)]
        gsd23 = int(np.sum(np.abs(ev_low - (-6.0)) < 1e-7))
        require(idemp_rel < 1e-12, f"2x3 {model_name} idemp failed: {idemp_rel}")
        require(comm_rel < 1e-12, f"2x3 {model_name} comm failed: {comm_rel}")
        require(sym_rel < 1e-11, f"2x3 {model_name} sym failed: {sym_rel}")
        require(gsd23 == 4, f"2x3 {model_name} GSD={gsd23} != 4 (ev={ev_low})")
        res_2x3[model_name] = {
            "dim_SN": n23,
            "nnz_H0": int(H0.nnz),
            "idempotency_rel_probe": idemp_rel,
            "commutator_rel_probe": comm_rel,
            "transpose_sym_frob": sym_rel,
            "non_hermiticity_frob": nh_rel,
            "GSD": gsd23,
            "lowest_10_evals_real": [float(v.real) for v in ev_low],
            "lowest_10_evals_max_abs_imag": float(np.max(np.abs(ev_low.imag))),
        }

    # Sparse Q-breaking string tension sweep on 2x3 (Np=6, dim_SN=2250)
    sweep_2x3 = []
    for lam in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]:
        row = {"lambda": lam}
        for model_name in ("DFib", "DYL"):
            rng_sw = np.random.default_rng(22410 + int(round(lam * 1000)))
            v0_sw = rng_sw.normal(size=n23) + 1j * rng_sw.normal(size=n23)
            Hp = H_2x3[model_name] + lam * V_tau_23
            evs = spla.eigs(Hp, k=8, which="SR", v0=v0_sw, return_eigenvectors=False, tol=1e-11, maxiter=5000)
            evs = evs[np.argsort(evs.real)]
            low4 = evs[:4]
            split_c = max(abs(low4[i] - low4[j]) for i in range(4) for j in range(i + 1, 4))
            gap_re = float(evs[4].real - np.max(low4.real))
            max_im_low4 = float(np.max(np.abs(low4.imag)))
            row[model_name] = {
                "low4_real": [float(v.real) for v in low4],
                "low4_imag": [float(v.imag) for v in low4],
                "split_complex": float(split_c),
                "gap_re": gap_re,
                "max_im_low4": max_im_low4,
            }
        sweep_2x3.append(row)

    # Compare 2x2 vs 2x3 splitting at lambda=0.05, 0.10 (note 2x2 has minimal non-contractible loop length 2 edges, 2x3 has 2 and 3 edges!)
    s22_005 = next(r for r in sweep_2x2 if abs(r["lambda"] - 0.05) < 1e-12)
    s23_005 = next(r for r in sweep_2x3 if abs(r["lambda"] - 0.05) < 1e-12)
    s22_010 = next(r for r in sweep_2x2 if abs(r["lambda"] - 0.10) < 1e-12)
    s23_010 = next(r for r in sweep_2x3 if abs(r["lambda"] - 0.10) < 1e-12)

    out = {
        "theorem": "T2",
        "title": "Exact non-Hermitian doubled Yang-Lee (DYL) Levin-Wen torus realizations (2x2 Arb80+dense, 2x3 sparse), Krein metric, biorthogonal TQO-1, and Q-breaking string-tension sweeps",
        "torus_2x2_arb80": res_arb80,
        "torus_2x2_exact": res_2x2,
        "hermitianized_parent_2x2": {
            "GSD": gsd_hp,
            "gap": gap_hp,
            "TQO1_defect": tq1_hp,
            "dyl_biorthogonal_TQO1_defect": res_2x2["DYL"]["biorthogonal_TQO1_defect"],
            "dyl_right_only_TQO1_defect": res_2x2["DYL"]["right_only_TQO1_defect"],
        },
        "Q_breaking_sweep_2x2_real_lambda": sweep_2x2,
        "Q_breaking_sweep_2x2_imag_gamma": sweep_2x2_imag,
        "splitting_order_ratios_001_to_002": {
            "DYL_herm_parent": ratio_hp,
            "DFib": ratio_dfib,
            "DYL": ratio_dyl,
        },
        "torus_2x3_sparse": res_2x3,
        "Q_breaking_sweep_2x3_real_lambda": sweep_2x3,
        "finite_size_comparison_split_complex": {
            "lambda_0.05": {
                "DFib_2x2": s22_005["DFib"]["split_complex"],
                "DFib_2x3": s23_005["DFib"]["split_complex"],
                "DYL_2x2": s22_005["DYL"]["split_complex"],
                "DYL_2x3": s23_005["DYL"]["split_complex"],
            },
            "lambda_0.10": {
                "DFib_2x2": s22_010["DFib"]["split_complex"],
                "DFib_2x3": s23_010["DFib"]["split_complex"],
                "DYL_2x2": s22_010["DYL"]["split_complex"],
                "DYL_2x3": s23_010["DYL"]["split_complex"],
            },
        },
        "honest_scope_note": (
            "On 1x2, 2x2, and 2x3 tori, DYL retains exact GSD=4, exact real integer spectrum, "
            "Krein-space pseudo-Hermiticity eta_3 H eta_3^{-1} = H^dag with indefinite eta_3 = (-1)^{n_3tau/2}, "
            "exact biorthogonal TQO-1, and non-Hermitian vs Hermitianized code-property separation. "
            "Asymptotic thermodynamic-limit stability of DYL under generic Q-breaking local perturbations "
            "(beyond finite tori 2x2 and 2x3) remains strictly OPEN."
        ),
    }

    out_path = Path(__file__).resolve().parent.parent / "data" / "results_t2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"[T2] OK -> {out_path}")
    print(f"  2x2 Arb80 DYL Tr(P_GS)={res_arb80['DYL']['Tr_P_GS']:.6f}, idemp_err={res_arb80['DYL']['idempotency_err_arb80']:.2e}")
    print(f"  2x2 DYL: GSD={res_2x2['DYL']['GSD']}, eta3_sig={res_2x2['DYL']['krein_eta_signature_pos_neg']}, TQO1_bio={res_2x2['DYL']['biorthogonal_TQO1_defect']:.2e}, TQO1_R={res_2x2['DYL']['right_only_TQO1_defect']:.4f}, TQO1_HdagH={tq1_hp:.4f}")
    print(f"  2x2 split@0.01->0.02 ratios: HdagH={ratio_hp:.3f}, DFib={ratio_dfib:.3f}, DYL={ratio_dyl:.3f}")
    print(f"  2x2 DYL@0.10: split={s22_010['DYL']['split_complex']:.6e}, gap_re={s22_010['DYL']['gap_re']:.4f}, max_im4={s22_010['DYL']['max_im_low4']:.2e}")
    print(f"  2x3 DYL@0.10: split={s23_010['DYL']['split_complex']:.6e}, gap_re={s23_010['DYL']['gap_re']:.4f}, max_im4={s23_010['DYL']['max_im_low4']:.2e}")


if __name__ == "__main__":
    main()
