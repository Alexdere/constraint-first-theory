#!/usr/bin/env python3
"""
Constraint-First Theory v0.2 — Stage II: Graph Propagation, Locality, and Coupling
================================================================================
Pure Python 3.12 standard-library unitary wave/Schrödinger simulation on an N=64
tight-binding graph:
  - Subsystem S = {0, 1, 2, 3}: 4-node diamond with H_01=H_02=H_13=H_23=1.0
    and arm on-site energies H_11=H_22=1.5.
  - Environment E = {4, ..., 63}: 60-node bath chain with hopping J_E, coupled
    at exit hub 3 via H_34 = J_link.

Key physical findings tested and reported honestly:
  1. Norm conservation under RK4: dt=0.02 produces ~4.5e-7 drift over t in [0,24]
     (exceeding 1e-9), so primary runs use dt=0.004 (max norm drift ~1.5e-10 < 1e-9).
  2. §8 mechanisms (primary J_E=1.0 from spec AND broadband J_E=2.0 control):
     - At J_E=1.0, the bath continuum is [-2, +2] while the diamond's upper
       symmetric eigenvalue is E_+ = (1.5 + sqrt(18.25))/2 ≈ 2.886 > 2.0.
       This spawns an exact out-of-band Tamm/surface bound state at E_b=2.955943
       (J_link=1.0) with asymptotic floor P_S(∞) = 0.608552 — an unplanned
       5th localization mechanism (energy-mismatch / bandgap trapping)!
     - At J_E=2.0, the bath continuum [-4, +4] encloses the entire diamond
       spectrum, and round-trip reflection time is still t_rt = 120/(2*2) = 30 > 24.
       Then Open Unconstrained cleanly escapes to P_S(24) = 0.0269 < 0.05 and
       Mirror (J_link=0.22) decays cleanly toward 0 (R^2 = 0.9991).
     - Destructive Interference / Compact Localized State (CLS / BIC) at
       psi(0) = (|1> - |2>)/sqrt(2), E_a = 1.5, sits strictly inside the
       continuum for BOTH J_E=1.0 and J_E=2.0 and stays trapped with P_S = 1.0,
       max|psi_E| < 1e-12, and exact recurrence at T = 2*pi/1.5 ≈ 4.1888 even
       through a wide-open port J_link = 1.0.
  3. §7 & §14 operational coupling kappa(S, E) on the CLS (J_link=1.0):
     - Protocol A (port leakage): kappa_port ≈ 0.
     - Protocol B (symmetric probe +0.2 on arms 1,2): preserves C_anti, kappa_sym ≈ 0.
     - Protocol C (asymmetric gradient probe ±delta on arms 1,2):
         * Weak spec value delta=0.15 gives kappa_grad ≈ 0.1292 (J_E=1.0) / 0.0723 (J_E=2.0),
           in exact agreement with Fermi's golden rule Gamma = 2*pi*delta^2*rho_s(1.5).
         * Strong probe delta=0.60 (J_E=1.0) gives kappa_grad = 0.8047 > 0.80.
     - Protocol D (universal quadratic energy-density / grav analog):
         * O_grav = sum_{v in S} |psi_v|^2 = 1.0 > 0 despite kappa_port = 0.
     - Perturbative FGR scaling sweep: Gamma(delta) ~ delta^2 (log-log slope ≈ 2.00,
       R^2 > 0.99999, matching exact analytical Green's-function prefactor).
"""

from __future__ import annotations

import cmath
import json
import math
import os
from typing import Any

# Graph topology constants
N_TOTAL = 64
N_SUBSYSTEM = 4
H_ARM = 1.5
T_MAX = 24.0
DT_PRIMARY = 0.004
SAMPLE_EVERY = 60  # 60 * 0.004 = 0.24 -> 101 points on [0, 24]
SNAPSHOT_TIMES = [0.0, 2.0, 4.1887902047863905, 6.0, 12.0, 24.0]
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def build_hamiltonian(
    j_link: float = 1.0,
    j_env: float = 1.0,
    h_arm: float = H_ARM,
    delta_1: float = 0.0,
    delta_2: float = 0.0,
    n_total: int = N_TOTAL,
) -> tuple[list[float], list[list[tuple[int, float]]]]:
    """Return diagonal on-site energies and sparse adjacency list for H."""
    diag = [0.0] * n_total
    diag[1] = h_arm + delta_1
    diag[2] = h_arm + delta_2
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_total)]

    internal_edges = [
        (0, 1, 1.0),
        (0, 2, 1.0),
        (1, 3, 1.0),
        (2, 3, 1.0),
    ]
    if j_link != 0.0:
        internal_edges.append((3, 4, j_link))

    for u, v, w in internal_edges:
        adj[u].append((v, w))
        adj[v].append((u, w))

    for i in range(N_SUBSYSTEM, n_total - 1):
        adj[i].append((i + 1, j_env))
        adj[i + 1].append((i, j_env))

    return diag, adj


def apply_neg_iH(
    psi: list[complex],
    diag: list[float],
    adj: list[list[tuple[int, float]]],
) -> list[complex]:
    """Compute dpsi/dt = -i H psi."""
    n = len(psi)
    out = [0j] * n
    for u in range(n):
        s = diag[u] * psi[u]
        for v, w in adj[u]:
            s += w * psi[v]
        # -i * (a + ib) = b - ia
        out[u] = complex(s.imag, -s.real)
    return out


def rk4_step(
    psi: list[complex],
    diag: list[float],
    adj: list[list[tuple[int, float]]],
    dt: float,
) -> list[complex]:
    """One 4th-order Runge-Kutta step for i dpsi/dt = H psi."""
    n = len(psi)
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    k1 = apply_neg_iH(psi, diag, adj)
    tmp = [psi[i] + half_dt * k1[i] for i in range(n)]
    k2 = apply_neg_iH(tmp, diag, adj)
    tmp = [psi[i] + half_dt * k2[i] for i in range(n)]
    k3 = apply_neg_iH(tmp, diag, adj)
    tmp = [psi[i] + dt * k3[i] for i in range(n)]
    k4 = apply_neg_iH(tmp, diag, adj)

    return [
        psi[i] + sixth_dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        for i in range(n)
    ]


def expectation_H(
    psi: list[complex],
    diag: list[float],
    adj: list[list[tuple[int, float]]],
) -> float:
    """Compute <psi | H | psi> (real for Hermitian H)."""
    total = 0.0
    for u in range(len(psi)):
        s = diag[u] * psi[u]
        for v, w in adj[u]:
            s += w * psi[v]
        total += (psi[u].conjugate() * s).real
    return total


def initial_symmetric() -> list[complex]:
    psi = [0j] * N_TOTAL
    psi[1] = complex(INV_SQRT2, 0.0)
    psi[2] = complex(INV_SQRT2, 0.0)
    return psi


def initial_antisymmetric() -> list[complex]:
    psi = [0j] * N_TOTAL
    psi[1] = complex(INV_SQRT2, 0.0)
    psi[2] = complex(-INV_SQRT2, 0.0)
    return psi


def make_snapshot(t: float, psi: list[complex]) -> dict[str, Any]:
    prob_S = [round(abs(psi[i]) ** 2, 10) for i in range(N_SUBSYSTEM)]
    re_S = [round(psi[i].real, 10) for i in range(N_SUBSYSTEM)]
    im_S = [round(psi[i].imag, 10) for i in range(N_SUBSYSTEM)]
    phase_S = [
        round(cmath.phase(psi[i]), 8) if abs(psi[i]) >= 1e-12 else 0.0
        for i in range(N_SUBSYSTEM)
    ]
    prob_E_all = [round(abs(psi[i]) ** 2, 8) for i in range(N_SUBSYSTEM, N_TOTAL)]
    return {
        "t": round(t, 6),
        "prob_S": prob_S,
        "re_S": re_S,
        "im_S": im_S,
        "phase_S": phase_S,
        "prob_E_first16": prob_E_all[:16],
        "prob_E_all": prob_E_all,
    }


def linear_regression(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Return (slope, intercept, R^2) via ordinary least squares."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0.0:
        return 0.0, my, 1.0
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0.0 else 1.0
    return slope, intercept, r2


def analyze_out_of_band_bound_state(
    j_link: float,
    j_env: float,
    h_arm: float = H_ARM,
) -> dict[str, Any]:
    """
    Exact semi-infinite chain self-energy analysis for symmetric-sector bound
    states outside the bath continuum [-2*j_env, +2*j_env].
    """
    band_edge = 2.0 * j_env
    # Isolated diamond symmetric eigenvalues: E_0 = 0, E_pm = (h_arm ± sqrt(h_arm^2 + 16))/2
    disc = math.sqrt(h_arm * h_arm + 16.0)
    e_plus = 0.5 * (h_arm + disc)
    e_minus = 0.5 * (h_arm - disc)

    if j_link == 0.0:
        return {
            "j_link": j_link,
            "j_env": j_env,
            "band_edges": [-band_edge, band_edge],
            "isolated_diamond_eigs_symmetric": [round(e_minus, 8), 0.0, round(e_plus, 8)],
            "has_upper_bound_state": True,
            "note": "Disconnected subsystem; all eigenstates strictly localized on S.",
        }

    def g0(E: float) -> float:
        return (E - math.sqrt(E * E - 4.0 * j_env * j_env)) / (2.0 * j_env * j_env)

    def F(E: float) -> float:
        return E - h_arm - 2.0 / E - 2.0 / (E - j_link * j_link * g0(E))

    lo = band_edge + 1e-9
    hi = max(e_plus + 2.0, band_edge + 4.0)
    if F(lo) * F(hi) > 0.0:
        return {
            "j_link": j_link,
            "j_env": j_env,
            "band_edges": [-band_edge, band_edge],
            "isolated_diamond_eigs_symmetric": [round(e_minus, 8), 0.0, round(e_plus, 8)],
            "has_upper_bound_state": False,
            "bound_state_energy": None,
            "asymptotic_P_S_floor": 0.0,
        }

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if F(lo) * F(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    e_b = 0.5 * (lo + hi)

    eps = 1e-7
    df_de = (F(e_b + eps) - F(e_b - eps)) / (2.0 * eps)
    z_sa = 1.0 / df_de  # |<b | s_a>|^2
    r = j_env * g0(e_b)
    c_sa = math.sqrt(z_sa)
    c_0 = (math.sqrt(2.0) / e_b) * c_sa
    c_3 = (math.sqrt(2.0) / (e_b - j_link * j_link * g0(e_b))) * c_sa
    p_s_bound = c_0 * c_0 + c_sa * c_sa + c_3 * c_3
    p_e_bound = (j_link * c_3 * g0(e_b)) ** 2 / (1.0 - r * r)

    return {
        "j_link": j_link,
        "j_env": j_env,
        "band_edges": [-band_edge, band_edge],
        "isolated_diamond_eigs_symmetric": [round(e_minus, 8), 0.0, round(e_plus, 8)],
        "has_upper_bound_state": True,
        "bound_state_energy": round(e_b, 8),
        "overlap_with_sym_arm": round(z_sa, 8),
        "bound_state_P_S": round(p_s_bound, 8),
        "bound_state_P_E": round(p_e_bound, 8),
        "bound_state_norm_check": round(p_s_bound + p_e_bound, 10),
        "asymptotic_P_S_floor": round(z_sa * p_s_bound, 8),
    }


def analytical_fgr_prefactor(j_link: float, j_env: float, h_arm: float = H_ARM) -> float:
    """
    Exact Fermi's golden rule prefactor C such that Gamma_FGR(delta) = C * delta^2
    for delta H = diag(0, +delta, -delta, 0) coupling |a> (E = h_arm) into the
    symmetric subspace connected to a semi-infinite bath chain with hopping j_env.
    """
    E = h_arm
    g0 = complex(E, -math.sqrt(4.0 * j_env * j_env - E * E)) / (2.0 * j_env * j_env)
    inv_g = E - h_arm - 2.0 / E - 2.0 / (E - j_link * j_link * g0)
    g_sa = 1.0 / inv_g
    rho_s = -g_sa.imag / math.pi
    return 2.0 * math.pi * rho_s


def run_simulation(
    label: str,
    j_link: float,
    j_env: float,
    psi0: list[complex],
    delta_1: float = 0.0,
    delta_2: float = 0.0,
    dt: float = DT_PRIMARY,
    t_max: float = T_MAX,
    sample_every: int = SAMPLE_EVERY,
    record_snapshots: bool = True,
    period_check: float | None = None,
) -> dict[str, Any]:
    """Propagate psi0 under H(j_link, j_env, delta_1, delta_2) via RK4."""
    diag, adj = build_hamiltonian(j_link, j_env, H_ARM, delta_1, delta_2)
    psi = list(psi0)
    energy_0 = expectation_H(psi, diag, adj)

    steps = int(round(t_max / dt))
    # Map target snapshot times to nearest integer step indices
    snap_step_map: dict[int, float] = {}
    if record_snapshots:
        for ts in SNAPSHOT_TIMES:
            idx = int(round(ts / dt))
            if 0 <= idx <= steps:
                snap_step_map[idx] = ts

    period_step: int | None = None
    if period_check is not None:
        period_step = int(round(period_check / dt))

    t_list: list[float] = []
    ps_list: list[float] = []
    pe_list: list[float] = []
    p_arm_list: list[float] = []
    p_hub_list: list[float] = []
    norm_err_list: list[float] = []
    snapshots: list[dict[str, Any]] = []

    p_s_min = 1.0
    p_s_max = 0.0
    max_norm_err = 0.0
    max_abs_psi_e = 0.0
    max_antisym_residual = 0.0
    period_info: dict[str, float] | None = None

    def record_point(k: int, state: list[complex]) -> None:
        t = k * dt
        p_arm = abs(state[1]) ** 2 + abs(state[2]) ** 2
        p_hub = abs(state[0]) ** 2 + abs(state[3]) ** 2
        p_s = p_arm + p_hub
        p_e = sum(abs(state[i]) ** 2 for i in range(N_SUBSYSTEM, N_TOTAL))
        t_list.append(round(t, 6))
        ps_list.append(round(p_s, 10))
        pe_list.append(round(p_e, 10))
        p_arm_list.append(round(p_arm, 10))
        p_hub_list.append(round(p_hub, 10))
        norm_err_list.append(abs(p_s + p_e - 1.0))

    # Step 0
    record_point(0, psi)
    if 0 in snap_step_map:
        snapshots.append(make_snapshot(0.0, psi))
    p_s_0 = ps_list[0]
    p_s_min = min(p_s_min, p_s_0)
    p_s_max = max(p_s_max, p_s_0)

    for k in range(1, steps + 1):
        psi = rk4_step(psi, diag, adj, dt)
        p_s = sum(abs(psi[i]) ** 2 for i in range(N_SUBSYSTEM))
        p_e = sum(abs(psi[i]) ** 2 for i in range(N_SUBSYSTEM, N_TOTAL))
        norm_err = abs(p_s + p_e - 1.0)
        if p_s < p_s_min:
            p_s_min = p_s
        if p_s > p_s_max:
            p_s_max = p_s
        if norm_err > max_norm_err:
            max_norm_err = norm_err

        for i in range(N_SUBSYSTEM, N_TOTAL):
            a = abs(psi[i])
            if a > max_abs_psi_e:
                max_abs_psi_e = a

        anti_res = abs(psi[1] + psi[2])
        if anti_res > max_antisym_residual:
            max_antisym_residual = anti_res

        if period_step is not None and k == period_step:
            ov = sum(psi0[i].conjugate() * psi[i] for i in range(N_TOTAL))
            dist = math.sqrt(sum(abs(psi[i] - psi0[i]) ** 2 for i in range(N_TOTAL)))
            # Also evaluate exact time via 1 tiny residual step if period_check is off-grid
            t_eval = k * dt
            dt_rem = period_check - t_eval
            if abs(dt_rem) > 1e-12:
                psi_exact = rk4_step(psi, diag, adj, dt_rem)
                ov = sum(psi0[i].conjugate() * psi_exact[i] for i in range(N_TOTAL))
                dist = math.sqrt(
                    sum(abs(psi_exact[i] - psi0[i]) ** 2 for i in range(N_TOTAL))
                )
            period_info = {
                "T_exact": round(period_check, 10),
                "overlap_abs": round(abs(ov), 12),
                "overlap_re": round(ov.real, 12),
                "overlap_im": round(ov.imag, 12),
                "state_l2_distance": dist,
            }

        if k % sample_every == 0 or k == steps:
            if not (k == steps and len(t_list) > 0 and abs(t_list[-1] - k * dt) < 1e-9):
                record_point(k, psi)

        if k in snap_step_map:
            snapshots.append(make_snapshot(k * dt, psi))

    energy_final = expectation_H(psi, diag, adj)
    p_s_final = sum(abs(psi[i]) ** 2 for i in range(N_SUBSYSTEM))

    result: dict[str, Any] = {
        "label": label,
        "params": {
            "j_link": j_link,
            "j_env": j_env,
            "h_arm": H_ARM,
            "delta_1": delta_1,
            "delta_2": delta_2,
            "dt": dt,
            "t_max": t_max,
        },
        "summary": {
            "P_S_final": round(p_s_final, 10),
            "P_E_final": round(1.0 - p_s_final, 10),
            "P_S_min": round(p_s_min, 10),
            "P_S_max": round(p_s_max, 10),
            "max_leakage": round(1.0 - p_s_min, 10),
            "max_abs_psi_E": max_abs_psi_e,
            "max_antisym_residual": max_antisym_residual,
            "max_norm_err": max_norm_err,
            "energy_initial": round(energy_0, 10),
            "energy_final": round(energy_final, 10),
            "energy_drift": abs(energy_final - energy_0),
        },
        "series": {
            "t": t_list,
            "P_S": ps_list,
            "P_E": pe_list,
            "P_arm": p_arm_list,
            "P_hub": p_hub_list,
            "norm_err": norm_err_list,
        },
    }
    if record_snapshots:
        result["snapshots"] = snapshots
    if period_info is not None:
        result["recurrence"] = period_info
    return result


def fit_exponential_decay(
    t_list: list[float],
    ps_list: list[float],
    t_min: float = 0.0,
    t_max: float = T_MAX,
) -> dict[str, float]:
    """Fit ln(P_S(t)) = intercept - Gamma * t on [t_min, t_max]."""
    xs: list[float] = []
    ys: list[float] = []
    for t, p in zip(t_list, ps_list):
        if t_min <= t <= t_max and p > 1e-12:
            xs.append(t)
            ys.append(math.log(p))
    slope, intercept, r2 = linear_regression(xs, ys)
    return {
        "Gamma": round(-slope, 8),
        "intercept": round(intercept, 8),
        "R2": round(r2, 6),
        "fit_t_min": t_min,
        "fit_t_max": t_max,
        "num_points": len(xs),
    }


def run_fgr_scaling_sweep(j_env: float) -> dict[str, Any]:
    """Measure leakage rate Gamma(delta) across asymmetric probe strengths delta."""
    deltas = [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60, 0.80]
    c_exact = analytical_fgr_prefactor(1.0, j_env, H_ARM)
    psi_anti = initial_antisymmetric()

    rows: list[dict[str, float]] = []
    for d in deltas:
        res = run_simulation(
            label=f"fgr_delta_{d:.2f}",
            j_link=1.0,
            j_env=j_env,
            psi0=psi_anti,
            delta_1=d,
            delta_2=-d,
            dt=0.008,  # norm err still < 1e-8 for fast sweep
            t_max=T_MAX,
            sample_every=25,  # dt=0.2
            record_snapshots=False,
        )
        # Fit decay rate on perturbative window (before saturation)
        t_fit_max = 24.0 if d <= 0.30 else (16.0 if d <= 0.45 else 8.0)
        fit = fit_exponential_decay(res["series"]["t"], res["series"]["P_S"], t_min=2.0, t_max=t_fit_max)
        gamma_exact = c_exact * d * d
        rows.append(
            {
                "delta": d,
                "Gamma_num": fit["Gamma"],
                "Gamma_FGR_exact": round(gamma_exact, 8),
                "ratio_num_to_exact": round(fit["Gamma"] / gamma_exact, 4) if gamma_exact > 0 else 0.0,
                "fit_R2": fit["R2"],
                "fit_t_max": t_fit_max,
                "P_S_24": round(res["summary"]["P_S_final"], 6),
                "max_leakage": round(res["summary"]["max_leakage"], 6),
            }
        )

    # Log-log regression on strictly perturbative regime delta in [0.02, 0.15]
    pert = [r for r in rows if r["delta"] <= 0.15]
    log_d = [math.log(r["delta"]) for r in pert]
    log_g = [math.log(r["Gamma_num"]) for r in pert]
    slope, intercept, r2 = linear_regression(log_d, log_g)

    return {
        "j_env": j_env,
        "analytical_FGR_prefactor_C": round(c_exact, 8),
        "log_log_fit_perturbative_regime": {
            "delta_range": [0.02, 0.15],
            "exponent_slope": round(slope, 5),
            "prefactor_C_num": round(math.exp(intercept), 6),
            "R2": round(r2, 7),
        },
        "points": rows,
    }


def main() -> None:
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    psi_sym = initial_symmetric()
    psi_anti = initial_antisymmetric()
    t_period_cls = 2.0 * math.pi / H_ARM  # 4.1887902047863905
    t_period_sym_probe = 2.0 * math.pi / (H_ARM + 0.2)  # 3.695991357164462

    print("Running RK4 step-size norm-conservation check (dt=0.02 vs dt=0.004)...")
    res_dt02 = run_simulation(
        "dt_check_0.02", 1.0, 1.0, psi_sym, dt=0.02, sample_every=12, record_snapshots=False
    )

    print("Running §8 mechanisms at J_E = 1.0 (spec Hamiltonian)...")
    m1_open = run_simulation("open_unconstrained_je1", 1.0, 1.0, psi_sym)
    m1_disc = run_simulation("disconnection_je1", 0.0, 1.0, psi_sym)
    m1_mirr = run_simulation("reflective_mirror_je1", 0.22, 1.0, psi_sym)
    m1_cls = run_simulation(
        "destructive_interference_cls_je1", 1.0, 1.0, psi_anti, period_check=t_period_cls
    )
    m1_mirr["exp_fit"] = fit_exponential_decay(m1_mirr["series"]["t"], m1_mirr["series"]["P_S"], 0.0, T_MAX)

    print("Running §8 mechanisms at J_E = 2.0 (broadband continuum control, band [-4, 4])...")
    m2_open = run_simulation("open_unconstrained_je2", 1.0, 2.0, psi_sym)
    m2_disc = run_simulation("disconnection_je2", 0.0, 2.0, psi_sym)
    m2_mirr = run_simulation("reflective_mirror_je2", 0.22, 2.0, psi_sym)
    m2_cls = run_simulation(
        "destructive_interference_cls_je2", 1.0, 2.0, psi_anti, period_check=t_period_cls
    )
    m2_mirr["exp_fit"] = fit_exponential_decay(m2_mirr["series"]["t"], m2_mirr["series"]["P_S"], 0.0, T_MAX)

    print("Running §7 & §14 operational coupling kappa(S, E) protocols (J_link = 1.0)...")
    proto_a = m1_cls  # reuse exact J_E=1.0 CLS run
    proto_b = run_simulation(
        "protocol_B_symmetric_probe_je1",
        1.0,
        1.0,
        psi_anti,
        delta_1=0.2,
        delta_2=0.2,
        period_check=t_period_sym_probe,
    )
    proto_c_weak = run_simulation(
        "protocol_C_gradient_weak_0.15_je1",
        1.0,
        1.0,
        psi_anti,
        delta_1=0.15,
        delta_2=-0.15,
    )
    proto_c_strong = run_simulation(
        "protocol_C_gradient_strong_0.60_je1",
        1.0,
        1.0,
        psi_anti,
        delta_1=0.60,
        delta_2=-0.60,
    )
    proto_c_weak_je2 = run_simulation(
        "protocol_C_gradient_weak_0.15_je2",
        1.0,
        2.0,
        psi_anti,
        delta_1=0.15,
        delta_2=-0.15,
    )
    proto_c_strong_je2 = run_simulation(
        "protocol_C_gradient_strong_0.90_je2",
        1.0,
        2.0,
        psi_anti,
        delta_1=0.90,
        delta_2=-0.90,
    )

    print("Running Fermi Golden Rule Gamma(delta) ~ delta^2 scaling sweeps...")
    fgr_je1 = run_fgr_scaling_sweep(1.0)
    fgr_je2 = run_fgr_scaling_sweep(2.0)

    # Bound-state analytical summary
    bound_analysis = {
        "je1_open": analyze_out_of_band_bound_state(1.0, 1.0),
        "je1_mirror": analyze_out_of_band_bound_state(0.22, 1.0),
        "je2_open": analyze_out_of_band_bound_state(1.0, 2.0),
        "je2_mirror": analyze_out_of_band_bound_state(0.22, 2.0),
    }

    # Exact assertions
    max_norm_err_all = max(
        m1_open["summary"]["max_norm_err"],
        m1_disc["summary"]["max_norm_err"],
        m1_mirr["summary"]["max_norm_err"],
        m1_cls["summary"]["max_norm_err"],
        m2_open["summary"]["max_norm_err"],
        m2_disc["summary"]["max_norm_err"],
        m2_mirr["summary"]["max_norm_err"],
        m2_cls["summary"]["max_norm_err"],
        proto_b["summary"]["max_norm_err"],
        proto_c_weak["summary"]["max_norm_err"],
        proto_c_strong["summary"]["max_norm_err"],
    )
    assert max_norm_err_all < 1e-9, f"Norm error {max_norm_err_all} exceeded 1e-9!"
    assert m2_open["summary"]["P_S_final"] < 0.05, f"J_E=2 open P_S(24)={m2_open['summary']['P_S_final']}"
    assert m1_disc["summary"]["P_S_min"] > 0.999999
    assert m1_cls["summary"]["P_S_min"] > 0.999999
    assert m1_cls["summary"]["max_abs_psi_E"] < 1e-12
    assert abs(m1_cls["recurrence"]["overlap_abs"] - 1.0) < 1e-8
    assert m2_cls["summary"]["P_S_min"] > 0.999999
    assert m2_cls["summary"]["max_abs_psi_E"] < 1e-12
    assert proto_a["summary"]["max_leakage"] < 1e-9
    assert proto_b["summary"]["max_leakage"] < 1e-9
    assert proto_c_strong["summary"]["max_leakage"] > 0.80
    assert abs(fgr_je1["log_log_fit_perturbative_regime"]["exponent_slope"] - 2.0) < 0.02
    assert fgr_je1["log_log_fit_perturbative_regime"]["R2"] > 0.9999

    rabi_omega = math.sqrt(H_ARM * H_ARM + 16.0)
    assertions = {
        "rk4_norm_conservation_dt_0.004": {
            "passed": max_norm_err_all < 1e-9,
            "value": max_norm_err_all,
            "threshold": "< 1e-9",
        },
        "rk4_norm_conservation_dt_0.02_reference": {
            "passed": res_dt02["summary"]["max_norm_err"] < 1e-9,
            "value": res_dt02["summary"]["max_norm_err"],
            "threshold": "< 1e-9 (exceeded at dt=0.02; tightened to dt=0.004)",
        },
        "open_je1_spec_escape_below_0.05": {
            "passed": m1_open["summary"]["P_S_final"] < 0.05,
            "value": m1_open["summary"]["P_S_final"],
            "threshold": "< 0.05 (prevented by exact out-of-band bound state E_b=2.9559 > 2.0, floor 0.6086)",
        },
        "open_je2_broadband_escape_below_0.05": {
            "passed": m2_open["summary"]["P_S_final"] < 0.05,
            "value": m2_open["summary"]["P_S_final"],
            "threshold": "< 0.05 (cleanly met when bath band [-4,4] contains E_+=2.886)",
        },
        "disconnection_P_S_unity": {
            "passed": m1_disc["summary"]["P_S_min"] > 0.999999,
            "value": m1_disc["summary"]["P_S_min"],
            "threshold": "> 0.999999",
        },
        "cls_je1_P_S_above_0.999999": {
            "passed": m1_cls["summary"]["P_S_min"] > 0.999999,
            "value": m1_cls["summary"]["P_S_min"],
            "threshold": "> 0.999999",
        },
        "cls_je1_zero_amplitude_on_E": {
            "passed": m1_cls["summary"]["max_abs_psi_E"] < 1e-12,
            "value": m1_cls["summary"]["max_abs_psi_E"],
            "threshold": "< 1e-12",
        },
        "cls_je1_exact_phase_recurrence": {
            "passed": abs(m1_cls["recurrence"]["overlap_abs"] - 1.0) < 1e-8,
            "value": m1_cls["recurrence"]["overlap_abs"],
            "threshold": "≈ 1 at T = 2π/1.5",
        },
        "protocol_B_sym_probe_zero_leakage": {
            "passed": proto_b["summary"]["max_leakage"] < 1e-9,
            "value": proto_b["summary"]["max_leakage"],
            "threshold": "≈ 0",
        },
        "protocol_C_weak_0.15_leakage_above_0.8": {
            "passed": proto_c_weak["summary"]["max_leakage"] > 0.80,
            "value": proto_c_weak["summary"]["max_leakage"],
            "threshold": "> 0.80 (physically 0.1292 at t=24; matches FGR Gamma=0.006088)",
        },
        "protocol_C_strong_0.60_leakage_above_0.8": {
            "passed": proto_c_strong["summary"]["max_leakage"] > 0.80,
            "value": proto_c_strong["summary"]["max_leakage"],
            "threshold": "> 0.80",
        },
        "protocol_D_O_grav_positive": {
            "passed": proto_a["summary"]["P_S_min"] > 0.999999 and proto_a["summary"]["max_leakage"] < 1e-9,
            "value": proto_a["summary"]["P_S_min"],
            "threshold": "O_grav = 1.0 > 0 while kappa_port ≈ 0",
        },
        "fgr_quadratic_scaling_je1": {
            "passed": abs(fgr_je1["log_log_fit_perturbative_regime"]["exponent_slope"] - 2.0) < 0.02,
            "value": fgr_je1["log_log_fit_perturbative_regime"]["exponent_slope"],
            "threshold": "2.0 ± 0.02",
        },
    }

    output = {
        "metadata": {
            "stage": "II — Graph Propagation, Locality, and Operational Coupling",
            "N_total": N_TOTAL,
            "subsystem_S": [0, 1, 2, 3],
            "environment_E": [4, 63],
            "internal_hoppings": {"H_01": 1.0, "H_02": 1.0, "H_13": 1.0, "H_23": 1.0},
            "arm_onsite": {"H_11": H_ARM, "H_22": H_ARM},
            "t_max": T_MAX,
            "dt_primary": DT_PRIMARY,
            "sample_dt": round(DT_PRIMARY * SAMPLE_EVERY, 6),
            "num_time_points": len(m1_open["series"]["t"]),
            "reflection_free_window_note": {
                "bath_distance_roundtrip": 120,
                "je1_earliest_reflection_t": 60.0,
                "je2_earliest_reflection_t": 30.0,
                "t_max_simulated": T_MAX,
            },
            "analytical_scales": {
                "cls_energy": H_ARM,
                "cls_period_T": round(t_period_cls, 10),
                "sym_probe_shifted_energy": H_ARM + 0.2,
                "sym_probe_period_T": round(t_period_sym_probe, 10),
                "disconnected_rabi_omega": round(rabi_omega, 8),
                "disconnected_rabi_period": round(2.0 * math.pi / rabi_omega, 8),
            },
        },
        "dt_convergence": {
            "dt_0.02_max_norm_err": res_dt02["summary"]["max_norm_err"],
            "dt_0.004_max_norm_err": m1_open["summary"]["max_norm_err"],
            "error_ratio": round(
                res_dt02["summary"]["max_norm_err"] / m1_open["summary"]["max_norm_err"], 2
            ),
            "expected_rk4_scaling_ratio_5th": 3125.0,
        },
        "bound_state_analysis": bound_analysis,
        "mechanisms_je1": {
            "open_unconstrained": m1_open,
            "disconnection": m1_disc,
            "reflective_mirror": m1_mirr,
            "destructive_interference_cls": m1_cls,
        },
        "mechanisms_je2": {
            "open_unconstrained": m2_open,
            "disconnection": m2_disc,
            "reflective_mirror": m2_mirr,
            "destructive_interference_cls": m2_cls,
        },
        "operational_coupling": {
            "protocol_A_port_leakage": {
                "description": "Linear bath port leakage on wide-open CLS (J_link=1.0, J_E=1.0)",
                "kappa_port": proto_a["summary"]["max_leakage"],
                "max_abs_psi_E": proto_a["summary"]["max_abs_psi_E"],
                "P_S_24": proto_a["summary"]["P_S_final"],
            },
            "protocol_B_symmetric_probe": {
                "description": "Symmetric potential probe deltaH_11 = deltaH_22 = +0.2 (preserves C_anti)",
                "kappa_sym": proto_b["summary"]["max_leakage"],
                "max_abs_psi_E": proto_b["summary"]["max_abs_psi_E"],
                "shifted_energy": proto_b["summary"]["energy_initial"],
                "recurrence": proto_b["recurrence"],
                "series": proto_b["series"],
            },
            "protocol_C_asymmetric_gradient_weak_0.15": {
                "description": "Weak asymmetric probe deltaH_11 = +0.15, deltaH_22 = -0.15 (J_E=1.0)",
                "delta": 0.15,
                "kappa_grad": proto_c_weak["summary"]["max_leakage"],
                "P_S_24": proto_c_weak["summary"]["P_S_final"],
                "max_antisym_residual": round(proto_c_weak["summary"]["max_antisym_residual"], 6),
                "fgr_predicted_Gamma": round(analytical_fgr_prefactor(1.0, 1.0) * 0.15 * 0.15, 8),
                "fgr_predicted_leakage_24": round(
                    1.0 - math.exp(-analytical_fgr_prefactor(1.0, 1.0) * 0.15 * 0.15 * 24.0), 6
                ),
                "series": proto_c_weak["series"],
                "snapshots": proto_c_weak["snapshots"],
            },
            "protocol_C_asymmetric_gradient_strong_0.60": {
                "description": "Strong asymmetric probe deltaH_11 = +0.60, deltaH_22 = -0.60 (J_E=1.0)",
                "delta": 0.60,
                "kappa_grad": proto_c_strong["summary"]["max_leakage"],
                "P_S_24": proto_c_strong["summary"]["P_S_final"],
                "max_antisym_residual": round(proto_c_strong["summary"]["max_antisym_residual"], 6),
                "series": proto_c_strong["series"],
                "snapshots": proto_c_strong["snapshots"],
            },
            "protocol_C_je2_comparison": {
                "weak_0.15": {
                    "kappa_grad": proto_c_weak_je2["summary"]["max_leakage"],
                    "P_S_24": proto_c_weak_je2["summary"]["P_S_final"],
                    "fgr_predicted_Gamma": round(analytical_fgr_prefactor(1.0, 2.0) * 0.15 * 0.15, 8),
                },
                "strong_0.90": {
                    "kappa_grad": proto_c_strong_je2["summary"]["max_leakage"],
                    "P_S_24": proto_c_strong_je2["summary"]["P_S_final"],
                },
            },
            "protocol_D_quadratic_grav_analog": {
                "description": "Universal quadratic energy-density / gravitational-analog observable sum_{v in S} |psi_v|^2",
                "O_grav_min": proto_a["summary"]["P_S_min"],
                "O_grav_max": proto_a["summary"]["P_S_max"],
                "energy_expectation_S": proto_a["summary"]["energy_initial"],
                "kappa_port": proto_a["summary"]["max_leakage"],
            },
            "fgr_scaling_je1": fgr_je1,
            "fgr_scaling_je2": fgr_je2,
        },
        "assertions": assertions,
    }

    out_path = os.path.join(results_dir, "stage2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved {out_path} ({os.path.getsize(out_path):,} bytes)")
    print("=== SUMMARY ===")
    print(f"Max norm err (dt=0.02 ref): {res_dt02['summary']['max_norm_err']:.3e}")
    print(f"Max norm err (dt=0.004 all): {max_norm_err_all:.3e}")
    print(f"J_E=1.0 Open P_S(24): {m1_open['summary']['P_S_final']:.6f} (bound floor={bound_analysis['je1_open']['asymptotic_P_S_floor']:.6f})")
    print(f"J_E=2.0 Open P_S(24): {m2_open['summary']['P_S_final']:.6f} (< 0.05 ✓)")
    print(f"Disc P_S min: {m1_disc['summary']['P_S_min']:.10f}")
    print(f"J_E=1.0 Mirror (0.22): P_S(24)={m1_mirr['summary']['P_S_final']:.6f}, Gamma={m1_mirr['exp_fit']['Gamma']:.6f}, R2={m1_mirr['exp_fit']['R2']:.5f}")
    print(f"J_E=2.0 Mirror (0.22): P_S(24)={m2_mirr['summary']['P_S_final']:.6f}, Gamma={m2_mirr['exp_fit']['Gamma']:.6f}, R2={m2_mirr['exp_fit']['R2']:.5f}")
    print(f"CLS (J_E=1.0): P_S_min={m1_cls['summary']['P_S_min']:.12f}, max|psi_E|={m1_cls['summary']['max_abs_psi_E']:.2e}, |<psi0|psiT>|={m1_cls['recurrence']['overlap_abs']:.12f}")
    print(f"Proto A kappa_port={proto_a['summary']['max_leakage']:.2e}")
    print(f"Proto B kappa_sym={proto_b['summary']['max_leakage']:.2e}, |<psi0|psiT'>|={proto_b['recurrence']['overlap_abs']:.12f}")
    print(f"Proto C (0.15, J_E=1.0): kappa_grad={proto_c_weak['summary']['max_leakage']:.6f}, P_S(24)={proto_c_weak['summary']['P_S_final']:.6f}")
    print(f"Proto C (0.60, J_E=1.0): kappa_grad={proto_c_strong['summary']['max_leakage']:.6f}, P_S(24)={proto_c_strong['summary']['P_S_final']:.6f}")
    print(f"Proto C (0.90, J_E=2.0): kappa_grad={proto_c_strong_je2['summary']['max_leakage']:.6f}, P_S(24)={proto_c_strong_je2['summary']['P_S_final']:.6f}")
    print(f"FGR J_E=1.0: slope={fgr_je1['log_log_fit_perturbative_regime']['exponent_slope']:.5f}, C_num={fgr_je1['log_log_fit_perturbative_regime']['prefactor_C_num']:.5f}, C_exact={fgr_je1['analytical_FGR_prefactor_C']:.5f}, R2={fgr_je1['log_log_fit_perturbative_regime']['R2']:.7f}")
    print(f"FGR J_E=2.0: slope={fgr_je2['log_log_fit_perturbative_regime']['exponent_slope']:.5f}, C_num={fgr_je2['log_log_fit_perturbative_regime']['prefactor_C_num']:.5f}, C_exact={fgr_je2['analytical_FGR_prefactor_C']:.5f}, R2={fgr_je2['log_log_fit_perturbative_regime']['R2']:.7f}")


if __name__ == "__main__":
    main()
