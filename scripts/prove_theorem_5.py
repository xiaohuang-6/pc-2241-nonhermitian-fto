#!/usr/bin/env python3
"""Theorem 5 for PC-2241: Unified 7-class diagnostic atlas synthesized from
T1-T4 outputs.

Obstruction criterion: strictly Etingof-Nikshych-Ostrik's (arXiv:math/0203060v11,
Sec. 8.4) pseudo-unitarity ratio rho_FP = dim(C) / FPdim(C) < 1 (NOT I_NU,
which depends on the spherical structure — e.g. I_NU = 1 on the unitarizable
semion with d_s = -1, T = diag(1, -i), where rho_FP = 1).

Directly compares every major candidate mechanism in the PC-2241 literature
against the exact requirements of the problem statement:
  (a) 2D local interacting effective non-Hermitian Hamiltonian
  (b) Thermodynamic-limit isolating spectral contour for a finite multiplet
  (c) Robust fractional topological order (GSD > 1 + fractional statistics + TQO-1)
  (d) Separation from trivial product states (unlike PCR-3061's I(P))
  (e) Intrinsic non-unitarity / obstruction to Hermitian deformation (I_NU, rho_FP, LR no-go)
  (f) Stability under generic Q-breaking local perturbations (honestly scoped!)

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


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CHECK FAILED: {msg}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    t1 = json.loads((root / "data" / "results_t1.json").read_text())
    t2 = json.loads((root / "data" / "results_t2.json").read_text())
    t3 = json.loads((root / "data" / "results_t3.json").read_text())
    t4 = json.loads((root / "data" / "results_t4.json").read_text())

    mtcs = t1["mtcs"]

    def from_mtc(key: str) -> dict:
        m = mtcs[key]
        return {
            "gsd_torus": m["rank_gsd_torus"],
            "I_NU": m["I_NU"],
            "rho_FP": m["rho_FP"],
            "min_quantum_dim": m["min_quantum_dim"],
            "Re_S_top_minus_ln_D": m["Re_S_top_minus_ln_D"],
            "unique_verlinde_vacuum": m["unique_verlinde_vacuum"],
            "is_non_pseudounitary_ENO": bool(m["rho_FP"] < 1.0 - 1e-12),
            "has_negative_d_in_chosen_spherical_structure": bool(m["min_quantum_dim"] < 0.0 or m["I_NU"] > 0.0),
        }

    # Dynamically extract representative numbers from T2, T3, T4
    dyl_22 = t2["torus_2x2_exact"]["DYL"]
    dyl_23 = t2["torus_2x3_sparse"]["DYL"]
    hp_22 = t2["hermitianized_parent_2x2"]
    km_b06 = next(x for x in t4["part_4A_kapit_mueller_2512_11084"]["torus_bloch_generalized_ideal"] if abs(x["kappa"] - 0.6) < 1e-9)
    kit = t4["part_4B_exceptional_kitaev_2007_04329"]
    pcr_ip_4 = t3["pcr3061_trivial_counterexample_I_P"]["4"]

    # Laughlin nu=1/2 bosonic FCI (2512.11084v2) has rank-2 Abelian MTC A_2: d=(1,1), S=[[1,1],[1,1]]/sqrt(2)... (semion)
    # Note: strictly unitary MTC -> I_NU = 0, rho_FP = 1, GSD = 2!
    # Laughlin nu=1/3 (1907.07596, 2005.12635) uses T1's laughlin_1_3 entry!

    classes = [
        {
            "id": "C1_trivial_product",
            "label": "Trivial product H = i sum Z_j (PCR-3061 counterexample)",
            "source_ids": ["PCR-3061", "1812.09133"],
            **from_mtc("trivial"),
            "I_P_antiunitary_example": pcr_ip_4,
            "has_isolating_contour": True,
            "fractional_topological_order": False,
            "non_hermitian_spectral_obstruction": True,
            "nonunitary_mtc_obstruction": False,
            "Q_breaking_2d_stability_status": "trivial_gapped_product",
            "satisfies_all_PC2241_criteria": False,
        },
        {
            "id": "C2_hermitian_toric_code",
            "label": "Hermitian Z_2 toric code (BHM 2010)",
            "source_ids": ["1001.0344"],
            **from_mtc("toric_code_DZ2"),
            "I_P_antiunitary_example": 4.0,
            "has_isolating_contour": True,
            "fractional_topological_order": True,
            "non_hermitian_spectral_obstruction": False,
            "nonunitary_mtc_obstruction": False,
            "Q_breaking_2d_stability_status": "proven_BHM_1001.0344",
            "satisfies_all_PC2241_criteria": False,
        },
        {
            "id": "C3_nonherm_toric_code",
            "label": "Non-Hermitian Z_2 toric code (PCR-3061; Guo et al.; Shackleton-Scheurer)",
            "source_ids": ["PCR-3061", "1907.06699", "2001.04209", "2005.09668"],
            **from_mtc("toric_code_DZ2"),
            "I_P_antiunitary_example": 0.0,
            "has_isolating_contour": True,
            "fractional_topological_order": True,
            "non_hermitian_spectral_obstruction": True,
            "nonunitary_mtc_obstruction": False,
            "Q_breaking_2d_stability_status": "1D_single_line_J0_0_proven_finite_ED_J0_0_and_0p2_TD_2D_open",
            "satisfies_all_PC2241_criteria": False,
        },
        {
            "id": "C4_exceptional_kitaev",
            "label": "Exceptional Kitaev spin liquid (Yang-Morampudi-Bergholtz 2021)",
            "source_ids": ["2007.04329"],
            "gsd_torus": None,
            "I_NU": None,
            "rho_FP": None,
            "min_quantum_dim": None,
            "Re_S_top_minus_ln_D": None,
            "unique_verlinde_vacuum": None,
            "is_non_pseudounitary_ENO": False,
            "has_negative_d_in_chosen_spherical_structure": False,
            "I_P_antiunitary_example": None,
            "has_isolating_contour": bool(kit["is_gapped"]),
            "fractional_topological_order": True,
            "non_hermitian_spectral_obstruction": True,
            "nonunitary_mtc_obstruction": False,
            "Q_breaking_2d_stability_status": "EP_pair_topologically_stable_but_gapless",
            "satisfies_all_PC2241_criteria": False,
        },
        {
            "id": "C5_dissipative_zeno_fqh",
            "label": "Dissipative / Zeno FQH nu=1/3 (Yoshida-Kudo-Katsura-Hatsugai)",
            "source_ids": ["1907.07596", "2005.12635"],
            **from_mtc("laughlin_1_3"),
            "I_P_antiunitary_example": None,
            "has_isolating_contour": True,
            "fractional_topological_order": True,
            "non_hermitian_spectral_obstruction": False,
            "nonunitary_mtc_obstruction": False,
            "Q_breaking_2d_stability_status": "numerically_gapped_Hermitian_realizable_order",
            "satisfies_all_PC2241_criteria": False,
        },
        {
            "id": "C6_skin_laughlin_km",
            "label": "Generalized ideal Chern band / skin-Laughlin nu=1/2 (Wang et al. 2026)",
            "source_ids": ["2512.11084"],
            "gsd_torus": 2,
            "I_NU": 0.0,
            "rho_FP": 1.0,
            "min_quantum_dim": 1.0,
            "Re_S_top_minus_ln_D": -0.5 * math.log(2.0),
            "unique_verlinde_vacuum": "1",
            "is_non_pseudounitary_ENO": False,
            "has_negative_d_in_chosen_spherical_structure": False,
            "I_P_antiunitary_example": None,
            "has_isolating_contour": bool(t4["part_4A_kapit_mueller_2512_11084"]["interacting_torus_4x4_kappa_c"] > 0.0),
            "fractional_topological_order": True,
            "non_hermitian_spectral_obstruction": True,  # torus fails similarity transform
            "nonunitary_mtc_obstruction": False,
            "Q_breaking_2d_stability_status": "torus_finite_kappa_c_transition_below_kappa_0",
            "kappa_c_torus_4x4": t4["part_4A_kapit_mueller_2512_11084"]["interacting_torus_4x4_kappa_c"],
            "max_Im_Omega_k06": km_b06["max_im_omega_xy"],
            "satisfies_all_PC2241_criteria": False,
        },
        {
            "id": "C7_doubled_yang_lee_DYL",
            "label": "Non-Hermitian doubled Yang-Lee (DYL) string-net (Freedman et al.; Chen et al.)",
            "source_ids": ["1106.3267", "1902.11241", "2108.05730"],
            **from_mtc("doubled_YL_DYL"),
            "I_P_antiunitary_example": None,
            "has_isolating_contour": True,
            "fractional_topological_order": True,
            "non_hermitian_spectral_obstruction": True,
            "nonunitary_mtc_obstruction": True,
            "lattice_2x2_GSD": dyl_22["GSD"],
            "lattice_2x3_GSD": dyl_23["GSD"],
            "dyl_bio_TQO1_defect": hp_22["dyl_biorthogonal_TQO1_defect"],
            "dyl_right_only_TQO1_defect": hp_22["dyl_right_only_TQO1_defect"],
            "herm_parent_TQO1_defect": hp_22["TQO1_defect"],
            "Q_breaking_2d_stability_status": "OPEN_in_2D_thermodynamic_limit_(finite_2x2_and_2x3_tested)",
            "satisfies_all_PC2241_criteria": False,  # honest: Q-breaking TD stability remains OPEN!
        },
    ]

    # Dynamic consistency checks:
    # 1. Exactly one class (C7) satisfies nonunitary_mtc_obstruction AND fractional_topological_order AND has_isolating_contour
    strong_candidates = [
        c["id"] for c in classes
        if c["has_isolating_contour"] and c["fractional_topological_order"] and c["nonunitary_mtc_obstruction"]
    ]
    require(strong_candidates == ["C7_doubled_yang_lee_DYL"], f"Unexpected strong candidates: {strong_candidates}")

    # 2. Verify ENO pseudo-unitarity ratio rho_FP separates C7 from C1 (trivial) AND all unitary orders (C2,C3,C5,C6),
    #    while noting I_NU fails on the non-positive spherical semion counterexample (rho_FP = 1, I_NU = 1).
    sem_neg = mtcs["semion_nonunitary_spherical"]
    require(sem_neg["I_NU"] == 1.0 and abs(sem_neg["rho_FP"] - 1.0) < 1e-12, "spherical semion counterexample mismatch")
    unitary_with_mtc = [c for c in classes if c["rho_FP"] is not None and not c["nonunitary_mtc_obstruction"]]
    for c in unitary_with_mtc:
        require(abs(c["rho_FP"] - 1.0) < 1e-12, f"Unitary class {c['id']} has rho_FP != 1")
    c7 = next(c for c in classes if c["id"] == "C7_doubled_yang_lee_DYL")
    require(c7["rho_FP"] < 0.2 and c7["gsd_torus"] == 4, "C7 invariant mismatch")

    # 3. None of the 7 classes yet closes the FULL PC-2241 question (generic Q-breaking 2D TD stability of DYL remains open)
    require(not any(c["satisfies_all_PC2241_criteria"] for c in classes), "Honest scoping violated")

    # Summarize invariant separation gaps
    out = {
        "theorem": "T5",
        "title": "Unified 7-class diagnostic atlas comparing PC-2241 candidate mechanisms against all problem criteria",
        "classes": classes,
        "strong_nonunitary_gapped_candidates": strong_candidates,
        "invariant_separation_summary": {
            "I_P_trivial_counterexample_nq4": pcr_ip_4,
            "I_NU_semion_d_minus1_counterexample": sem_neg["I_NU"],
            "rho_FP_semion_d_minus1_counterexample": sem_neg["rho_FP"],
            "I_NU_diagnostic_note": "I_NU depends on spherical structure and is NOT a unitarizability obstruction; use ENO pseudo-unitarity ratio rho_FP = dim(C)/FPdim(C) (arXiv:math/0203060v11, Sec. 8.4).",
            "rho_FP_all_unitary_classes": 1.0,
            "rho_FP_DYL": c7["rho_FP"],
            "F_YL_min_unitarity_defect_frob": t1["F_symbol_nonunitarity_bound"]["min_frob_norm_arb80"],
            "DYL_bio_vs_right_TQO1_ratio": hp_22["dyl_right_only_TQO1_defect"] / max(hp_22["dyl_biorthogonal_TQO1_defect"], 1e-18),
            "DYL_bio_vs_HdagH_TQO1_ratio": hp_22["TQO1_defect"] / max(hp_22["dyl_biorthogonal_TQO1_defect"], 1e-18),
        },
        "overall_PC2241_status": "OPEN (partial result delivered: ENO rho_FP + Yang-Lee Frobenius corollary + DYL torus/Krein/TQO-1 reproduction + J0=0 single-line 1D JW theorem & finite-size 2D toric-code ED at J0=0/0.2 + 2512.11084/2007.04329 audits)",
    }

    out_path = root / "data" / "results_t5.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"[T5] OK -> {out_path}")
    print(f"  Strong non-unitary gapped candidates: {strong_candidates}")
    print(f"  I_NU: unitary=0.0 vs DYL={c7['I_NU']}; rho_FP: unitary=1.0 vs DYL={c7['rho_FP']:.10f}")
    print(f"  TQO-1 defect DYL bio={hp_22['dyl_biorthogonal_TQO1_defect']:.2e} vs right={hp_22['dyl_right_only_TQO1_defect']:.4f} vs HdagH={hp_22['TQO1_defect']:.4f}")


if __name__ == "__main__":
    main()
