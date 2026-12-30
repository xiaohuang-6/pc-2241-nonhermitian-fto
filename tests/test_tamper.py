#!/usr/bin/env python3
"""Adversarial tamper suite for PC-2241 (36 independent checks).

Verifies that tampering with:
  - -O / PYTHONOPTIMIZE=1 runtime policy (must exit literally 2)
  - T1 algebraic/modular/Galois/Verlinde/F-symbol invariants, Yang 2601.06821 bridge,
    and spherical-structure semion counterexample (I_NU=1, rho_FP=1)
  - T2 DYL Levin-Wen plaquette/Krein/TQO-1/GSD invariants
  - T3 PCR-3061 counterexample, 1D single-line JW EP, 2D toric-code dual-Ising checks
  - T4 Kapit-Mueller flat band/ideal QGT/Chern/Pauli-112 & Kitaev 4-EP checks
  - T5 unified 7-class atlas honest-scoping constraints (anchored on ENO rho_FP)
  - audit_literature.py transcribed-value arithmetic flagging
  - manifest.json SHA-256 integrity
is reliably detected and rejected.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python (-O / PYTHONOPTIMIZE) is refused.\n")
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parent.parent


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def check_manifest_dict(root: Path, manifest: dict) -> bool:
    for rel, expected in manifest["files"].items():
        p = root / rel
        if not p.is_file():
            return False
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != expected:
            return False
    return True


def validate_t1(d: dict) -> bool:
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    if abs(float(d["F_symbol_nonunitarity_bound"]["min_frob_norm_arb80"]) - math.sqrt(8.0) * (phi**2)) > 1e-10:
        return False
    if float(d["F_symbol_nonunitarity_bound"]["frob_from_yang_bridge_err_arb80"]) > 1e-75:
        return False
    dyl = d["mtcs"]["doubled_YL_DYL"]
    dfib = d["mtcs"]["doubled_Fib_DFib"]
    triv = d["mtcs"]["trivial"]
    sem_neg = d["mtcs"]["semion_nonunitary_spherical"]
    if dyl["rank_gsd_torus"] != 4 or dyl["I_NU"] != 1.0 or not dyl["is_non_pseudounitary_ENO"]:
        return False
    if abs(dyl["rho_FP"] - phi**-4) > 1e-10:
        return False
    if sem_neg["I_NU"] != 1.0 or abs(sem_neg["rho_FP"] - 1.0) > 1e-10 or sem_neg["is_non_pseudounitary_ENO"]:
        return False
    if dyl["unique_verlinde_vacuum"] != "(1,1)":
        return False
    if dyl["min_quantum_dim"] >= 0.0:
        return False
    if dfib["I_NU"] != 0.0 or abs(dfib["rho_FP"] - 1.0) > 1e-10:
        return False
    if triv["rank_gsd_torus"] != 1 or triv["I_NU"] != 0.0 or abs(triv["rho_FP"] - 1.0) > 1e-10:
        return False
    if d["galois_Qsqrt5"]["pentagon_YL_err"] > 1e-30:
        return False
    if d["galois_Qsqrt5"]["pentagon_Fib_err"] > 1e-30:
        return False
    gap = d["biorthogonal_tee_scaling"]["DYL_minus_DFib_gamma_gap"]
    if abs(gap - (-2.0 * math.log(phi))) > 1e-10:
        return False
    if d["su2_5_integer_spin_family"][1]["doubled"]["I_NU"] <= 0.0:
        return False
    return True


def validate_t2(d: dict) -> bool:
    if d["torus_2x2_arb80"]["DYL"]["idempotency_err_arb80"] > 1e-65:
        return False
    if d["torus_2x2_arb80"]["DYL"]["Tr_P_GS_err_arb80"] > 1e-65:
        return False
    if d["torus_2x2_arb80"]["DYL"]["non_hermiticity_max_entry"] <= 0.1:
        return False
    dyl22 = d["torus_2x2_exact"]["DYL"]
    if dyl22["GSD"] != 4 or dyl22["max_abs_imag_eval"] > 1e-9:
        return False
    if dyl22["krein_eta3_err"] > 1e-10 or dyl22["PT_eta3K_err"] > 1e-10:
        return False
    if dyl22["biorthogonal_TQO1_defect"] > 1e-10 or dyl22["right_only_TQO1_defect"] <= 1e-2:
        return False
    if d["hermitianized_parent_2x2"]["TQO1_defect"] <= 1e-3:
        return False
    if d["torus_2x3_sparse"]["DYL"]["GSD"] != 4 or d["torus_2x3_sparse"]["DFib"]["GSD"] != 4:
        return False
    if d["torus_2x3_sparse"]["DYL"]["commutator_rel_probe"] > 1e-11:
        return False
    return True


def validate_t3(d: dict) -> bool:
    if abs(d["pcr3061_trivial_counterexample_I_P"]["4"]) > 1e-12:
        return False
    if not d["exact_1d_jw_theorem"]["dispersion_identity_verified"]:
        return False
    if abs(d["exact_1d_jw_theorem"]["EP_location"]["exponent"] - 0.5) > 1e-3:
        return False
    if d["exact_1d_jw_theorem"]["ed_L8_vs_jw_err_h04"] > 1e-10:
        return False
    if d["cross_checks"]["toric_2x2_full_vs_dual_ising_err"] > 1e-11:
        return False
    if d["cross_checks"]["toric_2x2_theta_invariance_err"] > 1e-12:
        return False
    if not d["cross_checks"]["toric_2x3_theta_flips_all"]:
        return False
    if len(d.get("case_A_pcr3061_2x3_J0_0p2", [])) < 5 or d["exact_1d_jw_theorem"].get("J0") != 0.0:
        return False
    return True


def validate_t4(d: dict) -> bool:
    km = d["part_4A_kapit_mueller_2512_11084"]
    if km["cylinder_similarity_err"] > 1e-11:
        return False
    if km["generalized_pauli_count_N12_nA3_p2"] != 112:
        return False
    b06 = next(x for x in km["torus_bloch_generalized_ideal"] if abs(x["kappa"] - 0.6) < 1e-9)
    if b06["max_flat_band_err_from_minus1"] > 1e-9 or abs(abs(b06["chern_LR"]) - 1.0) > 1e-5:
        return False
    if b06["max_Re_ideal_err"] > 1e-5 or b06["max_Im_ideal_err"] > 1e-5 or b06["max_im_omega_xy"] <= 0.05:
        return False
    if not (0.4 < km["interacting_torus_4x4_kappa_c"] < 1.0):
        return False
    kit = d["part_4B_exceptional_kitaev_2007_04329"]
    if kit["num_EPs"] != 4 or abs(kit["sqrt_dispersion_exponent"] - 0.5) > 1e-3 or kit["is_gapped"]:
        return False
    return True


def validate_t5(d: dict) -> bool:
    strong = [
        c["id"] for c in d["classes"]
        if c["has_isolating_contour"] and c["fractional_topological_order"] and c["nonunitary_mtc_obstruction"]
    ]
    if strong != ["C7_doubled_yang_lee_DYL"]:
        return False
    if any(c["satisfies_all_PC2241_criteria"] for c in d["classes"]):
        return False
    for c in d["classes"]:
        if c["rho_FP"] is not None and not c["nonunitary_mtc_obstruction"]:
            if abs(c["rho_FP"] - 1.0) > 1e-12 or c["is_non_pseudounitary_ENO"]:
                return False
    iss = d["invariant_separation_summary"]
    if iss["I_NU_semion_d_minus1_counterexample"] != 1.0 or abs(iss["rho_FP_semion_d_minus1_counterexample"] - 1.0) > 1e-12:
        return False
    return True


def validate_audit(d: dict) -> bool:
    checked = d["checked_by_calculation"]
    if len(checked) < 12:
        return False
    re_flags = 0
    for e in checked:
        diff = abs(float(e["computed_value"]) - float(e["printed_value"]))
        expected_flag = diff > float(e["tol_abs"])
        if bool(e["flagged"]) != expected_flag:
            return False
        if abs(float(e["abs_diff"]) - diff) > 1e-12:
            return False
        if expected_flag:
            re_flags += 1
    if re_flags != d["summary"]["total_flagged"] or re_flags < 3:
        return False
    return True


def main() -> None:
    t1 = load_json("data/results_t1.json")
    t2 = load_json("data/results_t2.json")
    t3 = load_json("data/results_t3.json")
    t4 = load_json("data/results_t4.json")
    t5 = load_json("data/results_t5.json")
    aud = load_json("data/audit_report.json")
    cpp = load_json("data/cpp_crosscheck.json")

    if not (validate_t1(t1) and validate_t2(t2) and validate_t3(t3) and validate_t4(t4) and validate_t5(t5) and validate_audit(aud)):
        raise RuntimeError("Baseline validation failed before tamper suite!")
    if cpp["status"] != "PASS":
        raise RuntimeError("Baseline C++17 crosscheck not PASS!")

    passed = 0
    total = 0

    def expect_reject(name: str, fn) -> None:
        nonlocal passed, total
        total += 1
        ok = False
        try:
            ok = not fn()
        except Exception:
            ok = True
        if not ok:
            raise RuntimeError(f"TAMPER TEST FAILED (not rejected!): {name}")
        passed += 1

    # --- 1-5: Runtime -O / PYTHONOPTIMIZE refusal (literal exit 2) ---
    for i, script in enumerate([
        "scripts/prove_theorem_1.py",
        "scripts/prove_theorem_2.py",
        "scripts/prove_theorem_3.py",
        "scripts/prove_theorem_4.py",
        "scripts/prove_theorem_5.py",
    ]):
        def _run_opt(s=script) -> bool:
            r = subprocess.run([sys.executable, "-O", "-B", str(ROOT / s)], capture_output=True, text=True)
            return r.returncode != 2
        expect_reject(f"opt_flag_refused_{i+1}_{Path(script).name}", _run_opt)

    def _run_env_opt() -> bool:
        env = dict(os.environ, PYTHONOPTIMIZE="1")
        r = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/audit_literature.py")], capture_output=True, text=True, env=env)
        return r.returncode != 2
    expect_reject("pythonoptimize_env_refused_audit", _run_env_opt)

    # --- 7-14: T1 tampers ---
    def mutate_t1(fn):
        c = copy.deepcopy(t1)
        fn(c)
        return validate_t1(c)

    expect_reject("t1_wrong_F_unitarity_bound", lambda: mutate_t1(lambda c: c["F_symbol_nonunitarity_bound"].__setitem__("min_frob_norm_arb80", "1.0")))
    expect_reject("t1_fake_DYL_I_NU_zero", lambda: mutate_t1(lambda c: c["mtcs"]["doubled_YL_DYL"].__setitem__("I_NU", 0.0)))
    expect_reject("t1_fake_DYL_rho_FP_one", lambda: mutate_t1(lambda c: c["mtcs"]["doubled_YL_DYL"].__setitem__("rho_FP", 1.0)))
    expect_reject("t1_wrong_Verlinde_vacuum", lambda: mutate_t1(lambda c: c["mtcs"]["doubled_YL_DYL"].__setitem__("unique_verlinde_vacuum", "(tau,taubar)")))
    expect_reject("t1_positive_DYL_min_d", lambda: mutate_t1(lambda c: c["mtcs"]["doubled_YL_DYL"].__setitem__("min_quantum_dim", 0.5)))
    expect_reject("t1_broken_pentagon_YL", lambda: mutate_t1(lambda c: c["galois_Qsqrt5"].__setitem__("pentagon_YL_err", 1e-3)))
    expect_reject("t1_wrong_TEE_gap", lambda: mutate_t1(lambda c: c["biorthogonal_tee_scaling"].__setitem__("DYL_minus_DFib_gamma_gap", 0.0)))
    expect_reject("t1_fake_trivial_GSD_4", lambda: mutate_t1(lambda c: c["mtcs"]["trivial"].__setitem__("rank_gsd_torus", 4)))
    expect_reject("t1_semion_neg_d_misclassified_obstructed", lambda: mutate_t1(lambda c: c["mtcs"]["semion_nonunitary_spherical"].__setitem__("is_non_pseudounitary_ENO", True)))
    expect_reject("t1_yang_2601_06821_bridge_broken", lambda: mutate_t1(lambda c: c["F_symbol_nonunitarity_bound"].__setitem__("frob_from_yang_bridge_err_arb80", 1e-3)))

    # --- 15-20: T2 tampers ---
    def mutate_t2(fn):
        c = copy.deepcopy(t2)
        fn(c)
        return validate_t2(c)

    expect_reject("t2_2x2_arb80_idemp_broken", lambda: mutate_t2(lambda c: c["torus_2x2_arb80"]["DYL"].__setitem__("idempotency_err_arb80", 1e-2)))
    expect_reject("t2_2x2_arb80_hermitian_DYL", lambda: mutate_t2(lambda c: c["torus_2x2_arb80"]["DYL"].__setitem__("non_hermiticity_max_entry", 0.0)))
    expect_reject("t2_2x2_wrong_GSD", lambda: mutate_t2(lambda c: c["torus_2x2_exact"]["DYL"].__setitem__("GSD", 2)))
    expect_reject("t2_2x2_broken_Krein_eta3", lambda: mutate_t2(lambda c: c["torus_2x2_exact"]["DYL"].__setitem__("krein_eta3_err", 0.1)))
    expect_reject("t2_2x2_broken_bio_TQO1", lambda: mutate_t2(lambda c: c["torus_2x2_exact"]["DYL"].__setitem__("biorthogonal_TQO1_defect", 0.2)))
    expect_reject("t2_2x3_wrong_GSD", lambda: mutate_t2(lambda c: c["torus_2x3_sparse"]["DYL"].__setitem__("GSD", 3)))

    # --- 21-24: T3 tampers ---
    def mutate_t3(fn):
        c = copy.deepcopy(t3)
        fn(c)
        return validate_t3(c)

    expect_reject("t3_fake_trivial_IP_nonzero", lambda: mutate_t3(lambda c: c["pcr3061_trivial_counterexample_I_P"].__setitem__("4", 4.0)))
    expect_reject("t3_wrong_1D_EP_exponent", lambda: mutate_t3(lambda c: c["exact_1d_jw_theorem"]["EP_location"].__setitem__("exponent", 1.0)))
    expect_reject("t3_bad_1D_ED_vs_JW", lambda: mutate_t3(lambda c: c["exact_1d_jw_theorem"].__setitem__("ed_L8_vs_jw_err_h04", 0.05)))
    expect_reject("t3_bad_2x2_full_vs_dual", lambda: mutate_t3(lambda c: c["cross_checks"].__setitem__("toric_2x2_full_vs_dual_ising_err", 1e-2)))

    # --- 25-29: T4 tampers ---
    def mutate_t4(fn):
        c = copy.deepcopy(t4)
        fn(c)
        return validate_t4(c)

    expect_reject("t4_broken_cyl_similarity", lambda: mutate_t4(lambda c: c["part_4A_kapit_mueller_2512_11084"].__setitem__("cylinder_similarity_err", 1e-2)))
    expect_reject("t4_wrong_pauli_112", lambda: mutate_t4(lambda c: c["part_4A_kapit_mueller_2512_11084"].__setitem__("generalized_pauli_count_N12_nA3_p2", 110)))
    expect_reject("t4_broken_Chern_LR", lambda: mutate_t4(lambda c: c["part_4A_kapit_mueller_2512_11084"]["torus_bloch_generalized_ideal"][1].__setitem__("chern_LR", 0.0)))
    expect_reject("t4_broken_ideal_QGT_imag", lambda: mutate_t4(lambda c: c["part_4A_kapit_mueller_2512_11084"]["torus_bloch_generalized_ideal"][1].__setitem__("max_Im_ideal_err", 0.1)))
    expect_reject("t4_wrong_kitaev_EP_count", lambda: mutate_t4(lambda c: c["part_4B_exceptional_kitaev_2007_04329"].__setitem__("num_EPs", 2)))

    # --- 30-31: T5 tampers ---
    def mutate_t5(fn):
        c = copy.deepcopy(t5)
        fn(c)
        return validate_t5(c)

    expect_reject("t5_overclaim_all_criteria", lambda: mutate_t5(lambda c: c["classes"][6].__setitem__("satisfies_all_PC2241_criteria", True)))
    expect_reject("t5_fake_unitary_rho_FP", lambda: mutate_t5(lambda c: c["classes"][1].__setitem__("rho_FP", 0.5)))

    # --- 32-33: Dynamic audit tampers ---
    def mutate_aud(fn):
        c = copy.deepcopy(aud)
        fn(c)
        return validate_audit(c)

    expect_reject("audit_hardcoded_false_flag", lambda: mutate_aud(lambda c: c["checked_by_calculation"][0].__setitem__("flagged", False)))
    expect_reject("audit_tampered_abs_diff", lambda: mutate_aud(lambda c: c["checked_by_calculation"][1].__setitem__("abs_diff", 99.0)))

    # --- 34: Manifest SHA-256 tamper ---
    def _tamper_manifest() -> bool:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            f = p / "sample.txt"
            f.write_text("clean\n")
            man = {"files": {"sample.txt": hashlib.sha256(f.read_bytes()).hexdigest()}}
            if not check_manifest_dict(p, man):
                raise RuntimeError("clean manifest failed!")
            f.write_text("tampered\n")
            return check_manifest_dict(p, man)
    expect_reject("manifest_sha256_mismatch", _tamper_manifest)

    # --- 35: Actual repo manifest check (if present) ---
    man_path = ROOT / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text())
        if not check_manifest_dict(ROOT, man):
            raise RuntimeError("ACTUAL REPO manifest.json SHA-256 verification failed!")

    print(f"[TAMPER] {passed}/{total} adversarial tamper tests rejected OK.")


if __name__ == "__main__":
    main()
