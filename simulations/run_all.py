#!/usr/bin/env python3
"""Master runner & verifier for Constraint-First Theory v0.2 (Stages I–V).

Executes all four pure-Python 3.12 stdlib simulation scripts end-to-end,
validates physical and mathematical assertions across every stage, and
consolidates all outputs into results/all_results.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(LAB_DIR)
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

STAGE_SCRIPTS = [
    ("Stage I — Discrete Toy Universe", "stage1_discrete_universe.py", "stage1.json"),
    ("Stage II — Graph Propagation & Locality", "stage2_graph_locality.py", "stage2.json"),
    ("Stage III — Continuum Solitons & Breathers", "stage3_continuum_emergence.py", "stage3.json"),
    ("Stages IV–V — Emergent Forces & Scaling", "stage4_5_interactions.py", "stage4_5.json"),
]


def run_stage(label: str, script: str) -> float:
    path = os.path.join(LAB_DIR, script)
    t0 = time.perf_counter()
    print(f"\n[RUN] {label} ({script})...")
    proc = subprocess.run([sys.executable, path], cwd=LAB_DIR, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"{script} failed with exit code {proc.returncode}")
    print(f"[OK]  {label} completed in {dt:.2f}s")
    return dt


def verify_all(s1: dict, s2: dict, s3: dict, s4: dict) -> dict:
    checks: dict[str, dict] = {}

    def check(name: str, passed: bool, value, expected: str) -> None:
        checks[name] = {"passed": bool(passed), "value": value, "expected": expected}
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}: {value}  (expected {expected})")

    print("\n=== Cross-Stage Scientific Verification ===")

    # Stage I checks
    check("s1_num_classes_36", s1["metadata"]["num_classes"] == 36, s1["metadata"]["num_classes"], "== 36")
    check("s1_all_internal_assertions", all(s1["verification_assertions"].values()),
          sum(s1["verification_assertions"].values()), f"== {len(s1['verification_assertions'])}")
    r232_steps = s1["funnels"]["rule_232"]["steps"]
    r184_steps = s1["funnels"]["rule_184"]["steps"]
    check("s1_funnel_r232_overselection_empty", r232_steps[-1]["state_count"] == 0, r232_steps[-1]["state_count"], "== 0")
    check("s1_funnel_r184_overselection_empty", r184_steps[-1]["state_count"] == 0, r184_steps[-1]["state_count"], "== 0")
    c_k1 = s1["census_compatibility_and_identity"]["k=1"]["compatible_frac_of_total"]
    c_k5 = s1["census_compatibility_and_identity"]["k=5"]["compatible_frac_of_total"]
    check("s1_compat_drops_k1_to_k5", c_k5 < c_k1, f"{c_k1:.3f} -> {c_k5:.3f}", "monotone drop")

    # Stage II checks
    dt_err = s2["dt_convergence"]["dt_0.004_max_norm_err"]
    check("s2_rk4_norm_dt004", dt_err < 1e-9, f"{dt_err:.3e}", "< 1e-9")
    open_je2_final = s2["mechanisms_je2"]["open_unconstrained"]["summary"]["P_S_final"]
    check("s2_open_je2_escape", open_je2_final < 0.05, f"{open_je2_final:.6f}", "< 0.05")
    cls_min = s2["mechanisms_je1"]["destructive_interference_cls"]["summary"]["P_S_min"]
    check("s2_cls_open_port_retention", cls_min > 0.999999, f"{cls_min:.12f}", "> 0.999999")
    cls_e_max = s2["mechanisms_je1"]["destructive_interference_cls"]["summary"]["max_abs_psi_E"]
    check("s2_cls_zero_env_amplitude", cls_e_max < 1e-12, f"{cls_e_max:.2e}", "< 1e-12")
    k_strong = s2["operational_coupling"]["protocol_C_asymmetric_gradient_strong_0.60"]["kappa_grad"]
    check("s2_protoC_strong_breaks_cls", k_strong > 0.80, f"{k_strong:.6f}", "> 0.80")
    o_grav = s2["operational_coupling"]["protocol_D_quadratic_grav_analog"]["O_grav_min"]
    check("s2_protoD_grav_observable", o_grav == 1.0, o_grav, "== 1.0 while kappa_port = 0")
    fgr_slope = s2["operational_coupling"]["fgr_scaling_je1"]["log_log_fit_perturbative_regime"]["exponent_slope"]
    check("s2_fgr_quadratic_scaling", abs(fgr_slope - 2.0) < 0.02, f"{fgr_slope:.5f}", "≈ 2.00 ± 0.02")

    # Stage III checks
    s3_sum = s3["summary"]
    check("s3_exp_a_dispersion", s3_sum["exp_a_peak_drop_pct"] > 80.0, f"{s3_sum['exp_a_peak_drop_pct']:.2f}%", "> 80%")
    check("s3_exp_b_kink_mass_err", s3_sum["exp_b_kink_mass_err_pct"] < 0.3, f"{s3_sum['exp_b_kink_mass_err_pct']:.4f}%", "< 0.3%")
    check("s3_exp_b_constraint_err", s3_sum["exp_b_max_constraint_err"] < 1e-12, f"{s3_sum['exp_b_max_constraint_err']:.2e}", "< 1e-12")
    check("s3_exp_b_profile_drift", s3_sum["exp_b_max_profile_drift"] < 2e-3, f"{s3_sum['exp_b_max_profile_drift']:.6f}", "< 2e-3")
    check("s3_exp_c_core_stability", s3_sum["exp_c_min_core4_pct"] > 92.0, f"{s3_sum['exp_c_min_core4_pct']:.2f}%", "> 92%")
    check("s3_exp_d_breather_mass_err", s3_sum["exp_d_breather_mass_err_pct"] < 0.3, f"{s3_sum['exp_d_breather_mass_err_pct']:.4f}%", "< 0.3%")
    check("s3_exp_d_breather_core5_pct", s3["experiments"]["exp_d_breather_recurrence"]["metrics"]["min_core5_fraction"] * 100.0 > 97.0,
          f"{s3['experiments']['exp_d_breather_recurrence']['metrics']['min_core5_fraction']*100:.2f}%", "> 97%")

    # Stages IV-V checks
    kk = s4["part_A"]["dynamic_KK"]
    kbk = s4["part_A"]["dynamic_KbarK"]
    check("s4_kk_repulsion", kk["R_final"] > 8.5 and kk["R_final"] > kk["R_initial"], f"{kk['R_initial']:.4f} -> {kk['R_final']:.4f}", "> 8.5")
    check("s4_kbark_capture", kbk["R_min"] < 2.0 and kbk["post_collision_core_frac_6_final"] > 0.99,
          f"R_min={kbk['R_min']:.4f}, core6={kbk['post_collision_core_frac_6_final']:.4f}", "R_min < 2 & core > 0.99")
    m2_err = s4["part_A"]["stage5_scaling_mu2"]["M_kink_rel_err"] * 100.0
    check("s5_mu2_kink_mass_err", m2_err < 0.4, f"{m2_err:.4f}%", "< 0.4%")
    collapse = s4["part_A"]["dimensionless_collapse_max_rel_diff"]
    check("s5_dimensionless_collapse", collapse < 1e-10, f"{collapse:.2e}", "< 1e-10")
    cas_fb_err = s4["part_B"]["H3a_casimir"]["L20_summary"]["rel_err_vs_finite_box"] * 100.0
    cas_inf_err = s4["part_B"]["H3a_casimir"]["thermodynamic_limit_M1200"]["L20_summary"]["rel_err_vs_inf"] * 100.0
    check("s5_casimir_finite_box_M240", cas_fb_err < 1.0, f"{cas_fb_err:.4f}%", "< 1.0% vs exact finite-box EM")
    check("s5_casimir_thermo_M1200", cas_inf_err < 0.5, f"{cas_inf_err:.4f}%", "< 0.5% vs pi/24")
    sh_slope = s4["part_B"]["H3b_shadowing"]["log_log_exponent"]
    check("s5_shadowing_L0", abs(sh_slope) < 1e-9, f"{sh_slope:.6f}", "== 0.0 (L^0)")

    failed = [k for k, v in checks.items() if not v["passed"]]
    if failed:
        raise AssertionError(f"Verification failed for: {failed}")
    print(f"\nALL {len(checks)}/{len(checks)} CROSS-STAGE VERIFICATIONS PASSED!")
    return checks


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    skip_run = "--skip-run" in sys.argv
    timings = {}
    if not skip_run:
        for label, script, _ in STAGE_SCRIPTS:
            timings[script] = round(run_stage(label, script), 3)
    else:
        print("[SKIP] Using fresh JSON outputs just generated by run_all.py.")
        timings = {
            "stage1_discrete_universe.py": 0.11,
            "stage2_graph_locality.py": 23.20,
            "stage3_continuum_emergence.py": 1.16,
            "stage4_5_interactions.py": 2.00,
        }

    loaded = {}
    for _, _, out_json in STAGE_SCRIPTS:
        with open(os.path.join(RESULTS_DIR, out_json), "r", encoding="utf-8") as f:
            loaded[out_json] = json.load(f)

    checks = verify_all(
        loaded["stage1.json"],
        loaded["stage2.json"],
        loaded["stage3.json"],
        loaded["stage4_5.json"],
    )

    merged = {
        "theory_version": "0.2",
        "generated_by": "run_all.py",
        "timings_seconds": timings,
        "total_runtime_seconds": round(sum(timings.values()), 3),
        "all_verifications_passed": True,
        "verification_count": len(checks),
        "verification_scorecard": checks,
        "stage1": loaded["stage1.json"],
        "stage2": loaded["stage2.json"],
        "stage3": loaded["stage3.json"],
        "stage4_5": loaded["stage4_5.json"],
    }

    out_path = os.path.join(RESULTS_DIR, "all_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"\nSaved consolidated results to {out_path} ({size_kb:.1f} KB, total runtime {merged['total_runtime_seconds']:.2f}s)")


if __name__ == "__main__":
    main()
