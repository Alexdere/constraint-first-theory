#!/usr/bin/env python3
"""
Stage III Continuum Emergence Verification for Constraint-First Theory v0.2.

Executes v0.1 §19's "Next Decisive Move":
  Start with TWO completely free, linear, non-interacting 1D Klein-Gordon fields
    Psi = (psi_1, psi_2) in R^2
  with masses m_1 = 1.0, m_2 = sqrt(2.0), so emergent scale
    mu = sqrt(m_2^2 - m_1^2) = 1.0.
  Unconstrained linear acceleration:
    F_free_a = d_xx psi_a - m_a^2 psi_a.
  Impose SOLELY the pointwise algebraic holonomic restriction C_circle:
    psi_1(x, t)^2 + psi_2(x, t)^2 = 1.

CRITICAL: The integrator evolves (psi_1, psi_2) directly in R^2 using the exact
symplectic RATTLE Lagrange-multiplier algorithm on S^1. It NEVER integrates a
scalar Sine-Gordon phi equation.

Runs four controlled continuum experiments on x in [-20, 20], N_x = 401
(dx = 0.1, Neumann BCs d_x Psi = 0 at endpoints), dt = 0.02:
  - Exp A: Unconstrained Linear Dispersion Control (C_circle OFF), t in [0, 16]
  - Exp B: Constrained Non-Oscillating Kink (C_circle ON), t in [0, 20]
  - Exp C: Kink Perturbation Stability along S^1 (§6), t in [0, 25]
  - Exp D: Self-Localizing Oscillating Breather in Trivial Vacuum (H2), t in [0, 3*T_B]

Writes structured results to ../results/stage3.json.
Uses ONLY Python 3.12 standard library.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Grid and physical parameters
# ---------------------------------------------------------------------------
M1 = 1.0
M2 = math.sqrt(2.0)
M1_SQ = M1 * M1
M2_SQ = M2 * M2
MU = math.sqrt(M2_SQ - M1_SQ)  # 1.0

X_MIN = -20.0
X_MAX = 20.0
N_X = 401
DX = (X_MAX - X_MIN) / (N_X - 1)  # 0.1
INV_DX2 = 1.0 / (DX * DX)
INV_DX = 1.0 / DX
DT = 0.02

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "stage3.json")

# Precompute spatial grid and trapezoidal weights (for exact Neumann symmetry)
XS: List[float] = [X_MIN + j * DX for j in range(N_X)]
WEIGHTS: List[float] = [0.5 if (j == 0 or j == N_X - 1) else 1.0 for j in range(N_X)]

# Downsample indices: 101 points (every 4th grid point: dx_sample = 0.4)
DS_STEP = 4
DS_INDICES: List[int] = list(range(0, N_X, DS_STEP))
DS_XS: List[float] = [round(XS[j], 6) for j in DS_INDICES]


# ---------------------------------------------------------------------------
# Core discrete operators (pure R^2 Klein-Gordon + Neumann BCs)
# ---------------------------------------------------------------------------
def compute_free_force(
    p1: List[float], p2: List[float], f1: List[float], f2: List[float]
) -> None:
    """Compute F_free_a = d_xx psi_a - m_a^2 psi_a with ghost-point Neumann BCs."""
    n = N_X
    inv_dx2 = INV_DX2
    m1s = M1_SQ
    m2s = M2_SQ

    # Left boundary j = 0 (ghost: p[-1] = p[1])
    f1[0] = 2.0 * (p1[1] - p1[0]) * inv_dx2 - m1s * p1[0]
    f2[0] = 2.0 * (p2[1] - p2[0]) * inv_dx2 - m2s * p2[0]

    # Interior 1 .. n - 2
    for j in range(1, n - 1):
        f1[j] = (p1[j + 1] - 2.0 * p1[j] + p1[j - 1]) * inv_dx2 - m1s * p1[j]
        f2[j] = (p2[j + 1] - 2.0 * p2[j] + p2[j - 1]) * inv_dx2 - m2s * p2[j]

    # Right boundary j = n - 1 (ghost: p[n] = p[n-2])
    last = n - 1
    f1[last] = 2.0 * (p1[last - 1] - p1[last]) * inv_dx2 - m1s * p1[last]
    f2[last] = 2.0 * (p2[last - 1] - p2[last]) * inv_dx2 - m2s * p2[last]


def compute_energy_density(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
) -> Tuple[List[float], float]:
    """
    Compute excess energy density E_j above the (+1, 0) vacuum and exact total
    discrete Hamiltonian H = sum_j w_j E_j dx.

    Local gradient energy is split symmetrically across adjacent bonds so that
    with trapezoidal weights w_0 = w_{N-1} = 0.5, w_j = 1 otherwise:
      H = sum_j w_j [0.5*(V^2 + m_a^2 psi_a^2) - 0.5*m_1^2] dx
          + (1/(2*dx)) sum_{j=0}^{N-2} |Psi_{j+1} - Psi_j|^2
    is strictly conserved by RATTLE.
    """
    n = N_X
    inv_dx2 = INV_DX2
    m1s = M1_SQ
    m2s = M2_SQ
    vac = 0.5 * m1s

    e_dens = [0.0] * n
    total_e = 0.0

    # Precompute bond squared gradients g_j = |Psi_{j+1} - Psi_j|^2 / dx^2
    # Handle j = 0
    d1 = p1[1] - p1[0]
    d2 = p2[1] - p2[0]
    g_right = (d1 * d1 + d2 * d2) * inv_dx2
    kin_pot = 0.5 * (v1[0] * v1[0] + v2[0] * v2[0] + m1s * p1[0] * p1[0] + m2s * p2[0] * p2[0]) - vac
    e_dens[0] = kin_pot + 0.5 * g_right
    total_e += 0.5 * e_dens[0]

    g_left = g_right
    for j in range(1, n - 1):
        d1 = p1[j + 1] - p1[j]
        d2 = p2[j + 1] - p2[j]
        g_right = (d1 * d1 + d2 * d2) * inv_dx2
        kin_pot = (
            0.5 * (v1[j] * v1[j] + v2[j] * v2[j] + m1s * p1[j] * p1[j] + m2s * p2[j] * p2[j]) - vac
        )
        e_dens[j] = kin_pot + 0.25 * (g_left + g_right)
        total_e += e_dens[j]
        g_left = g_right

    last = n - 1
    kin_pot = (
        0.5
        * (
            v1[last] * v1[last]
            + v2[last] * v2[last]
            + m1s * p1[last] * p1[last]
            + m2s * p2[last] * p2[last]
        )
        - vac
    )
    e_dens[last] = kin_pot + 0.5 * g_left
    total_e += 0.5 * e_dens[last]

    return e_dens, total_e * DX


def core_energy(e_dens: List[float], half_width: float) -> float:
    """Integrate excess energy density over |x| <= half_width using trapezoidal weights."""
    total = 0.0
    eps = 1e-12
    for j in range(N_X):
        if abs(XS[j]) <= half_width + eps:
            total += WEIGHTS[j] * e_dens[j]
    return total * DX


def max_constraint_error(p1: List[float], p2: List[float]) -> float:
    """Return max_j |psi_1^2 + psi_2^2 - 1|."""
    err = 0.0
    for j in range(N_X):
        c = abs(p1[j] * p1[j] + p2[j] * p2[j] - 1.0)
        if c > err:
            err = c
    return err


def compute_exact_lambda(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
    f1: List[float],
    f2: List[float],
) -> List[float]:
    """
    Continuous Lagrange multiplier enforcing d^2/dt^2 (|Psi|^2 - 1) = 0 under
      d_tt Psi = F_free(Psi) + lambda * Psi:
    lambda(x, t) = -|V|^2 - Psi . F_free(Psi).
    """
    lam = [0.0] * N_X
    for j in range(N_X):
        v2_j = v1[j] * v1[j] + v2[j] * v2[j]
        pf_j = p1[j] * f1[j] + p2[j] * f2[j]
        lam[j] = -v2_j - pf_j
    return lam


def step_verlet_free(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
    f1: List[float],
    f2: List[float],
    dt: float,
) -> None:
    """Standard symplectic velocity-Verlet step with C_circle OFF."""
    half_dt = 0.5 * dt
    half_dt2 = 0.5 * dt * dt
    n = N_X
    for j in range(n):
        p1[j] += dt * v1[j] + half_dt2 * f1[j]
        p2[j] += dt * v2[j] + half_dt2 * f2[j]
        v1[j] += half_dt * f1[j]
        v2[j] += half_dt * f2[j]

    compute_free_force(p1, p2, f1, f2)
    for j in range(n):
        v1[j] += half_dt * f1[j]
        v2[j] += half_dt * f2[j]


def step_rattle_s1(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
    f1: List[float],
    f2: List[float],
    dt: float,
    lam_pos: List[float] | None = None,
    lam_vel: List[float] | None = None,
) -> Tuple[float, float]:
    """
    Exact symplectic RATTLE step on S^1 for two free linear Klein-Gordon fields.
    Given current (p1, p2, v1, v2) and precomputed f = F_free(p), updates them
    in place to step n+1 and recomputes f = F_free(p^{n+1}).

    Returns (max_pos_constraint_err, max_vel_orthogonality_err).
    """
    half_dt = 0.5 * dt
    inv_dt = 1.0 / dt
    inv_half_dt2 = 2.0 / (dt * dt)
    inv_half_dt = 2.0 / dt
    n = N_X
    sqrt = math.sqrt

    new_p1 = [0.0] * n
    new_p2 = [0.0] * n
    vb1 = [0.0] * n
    vb2 = [0.0] * n

    max_pos_err = 0.0
    for j in range(n):
        p1j = p1[j]
        p2j = p2[j]
        w1 = p1j + dt * (v1[j] + half_dt * f1[j])
        w2 = p2j + dt * (v2[j] + half_dt * f2[j])

        # Exact positive root ensuring |W + alpha * Psi^n|^2 = 1
        b = w1 * p1j + w2 * p2j
        c = w1 * w1 + w2 * w2 - 1.0
        # Discriminant b^2 - c; when |Psi^n|^2 = 1, disc = b^2 - (|W|^2 - 1) >= 0
        disc = b * b - c
        if disc < 0.0:
            disc = 0.0
        # Use numerically stable formula when b > 0: alpha = -c / (b + sqrt(disc))
        # Equivalent identically to -b + sqrt(b^2 - c) without catastrophic cancellation!
        if b >= 0.0:
            alpha = -c / (b + sqrt(disc))
        else:
            alpha = -b + sqrt(disc)

        np1 = w1 + alpha * p1j
        np2 = w2 + alpha * p2j
        new_p1[j] = np1
        new_p2[j] = np2
        vb1[j] = (np1 - p1j) * inv_dt
        vb2[j] = (np2 - p2j) * inv_dt

        if lam_pos is not None:
            lam_pos[j] = alpha * inv_half_dt2

        err = abs(np1 * np1 + np2 * np2 - 1.0)
        if err > max_pos_err:
            max_pos_err = err

    # Swap positions and evaluate F_free(Psi^{n+1})
    p1[:] = new_p1
    p2[:] = new_p2
    compute_free_force(p1, p2, f1, f2)

    max_vel_err = 0.0
    for j in range(n):
        np1 = p1[j]
        np2 = p2[j]
        vt1 = vb1[j] + half_dt * f1[j]
        vt2 = vb2[j] + half_dt * f2[j]
        dot = vt1 * np1 + vt2 * np2
        nv1 = vt1 - dot * np1
        nv2 = vt2 - dot * np2
        v1[j] = nv1
        v2[j] = nv2
        if lam_vel is not None:
            lam_vel[j] = -dot * inv_half_dt
        verr = abs(nv1 * np1 + nv2 * np2)
        if verr > max_vel_err:
            max_vel_err = verr

    return max_pos_err, max_vel_err


def downsample(arr: List[float], digits: int = 8) -> List[float]:
    return [round(arr[j], digits) for j in DS_INDICES]


def max_abs_diff(a: List[float], b: List[float]) -> float:
    m = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > m:
            m = d
    return m


def l2_diff(a: List[float], b: List[float]) -> float:
    s = 0.0
    for j in range(N_X):
        d = a[j] - b[j]
        s += WEIGHTS[j] * d * d
    return math.sqrt(s * DX)


# ---------------------------------------------------------------------------
# Experiment A: Unconstrained Linear Dispersion Control (C_circle OFF)
# ---------------------------------------------------------------------------
def run_exp_a() -> Dict:
    p1 = [1.0] * N_X
    p2 = [math.exp(-0.5 * x * x) for x in XS]
    v1 = [0.0] * N_X
    v2 = [0.0] * N_X
    f1 = [0.0] * N_X
    f2 = [0.0] * N_X
    compute_free_force(p1, p2, f1, f2)

    e0_dens, e0_tot = compute_energy_density(p1, p2, v1, v2)
    peak_e0 = max(e0_dens)
    core0 = core_energy(e0_dens, 4.0)

    t_end = 16.0
    n_steps = int(round(t_end / DT))
    sample_every = 20  # dt_sample = 0.4 -> 41 samples
    snapshot_steps = {0: "t0", n_steps // 2: "t8", n_steps: "t16"}

    ts_t: List[float] = []
    ts_peak_e: List[float] = []
    ts_core4_frac: List[float] = []
    ts_energy_drift: List[float] = []
    ts_max_c_err: List[float] = []
    snapshots: Dict[str, Dict] = {}

    def record(step: int) -> None:
        t = step * DT
        ed, et = compute_energy_density(p1, p2, v1, v2)
        pk = max(ed)
        cf = core_energy(ed, 4.0) / e0_tot
        ce = max_constraint_error(p1, p2)
        ts_t.append(round(t, 4))
        ts_peak_e.append(round(pk, 6))
        ts_core4_frac.append(round(cf, 6))
        ts_energy_drift.append(round(abs(et - e0_tot) / e0_tot, 10))
        ts_max_c_err.append(round(ce, 6))
        if step in snapshot_steps:
            snapshots[snapshot_steps[step]] = {
                "t": round(t, 4),
                "psi1": downsample(p1, 6),
                "psi2": downsample(p2, 6),
                "energy_density": downsample(ed, 6),
                "lambda": [0.0] * len(DS_INDICES),
            }

    record(0)
    max_energy_drift = 0.0
    for step in range(1, n_steps + 1):
        step_verlet_free(p1, p2, v1, v2, f1, f2, DT)
        if step % sample_every == 0 or step in snapshot_steps:
            record(step)
            if ts_energy_drift[-1] > max_energy_drift:
                max_energy_drift = ts_energy_drift[-1]

    ed_end, et_end = compute_energy_density(p1, p2, v1, v2)
    peak_e_end = max(ed_end)
    peak_drop_frac = 1.0 - (peak_e_end / peak_e0)
    core4_end = core_energy(ed_end, 4.0) / e0_tot
    c_err_end = max_constraint_error(p1, p2)
    max_c_err_overall = max(ts_max_c_err)

    passed = peak_drop_frac > 0.80
    assert passed, f"Exp A failed: peak excess energy drop {peak_drop_frac:.4f} <= 0.80"

    return {
        "name": "Exp A: Unconstrained Linear Dispersion Control (C_circle OFF)",
        "constraint_enabled": False,
        "t_end": t_end,
        "n_steps": n_steps,
        "metrics": {
            "initial_total_energy": round(e0_tot, 8),
            "final_total_energy": round(et_end, 8),
            "max_relative_energy_drift": max_energy_drift,
            "initial_peak_energy_density": round(peak_e0, 8),
            "final_peak_energy_density": round(peak_e_end, 8),
            "peak_energy_drop_fraction": round(peak_drop_frac, 6),
            "initial_core4_fraction": round(core0 / e0_tot, 6),
            "final_core4_fraction": round(core4_end, 6),
            "final_max_constraint_error": round(c_err_end, 6),
            "max_constraint_error_sampled": round(max_c_err_overall, 6),
        },
        "assertions": {
            "peak_drop_gt_80pct": bool(passed),
        },
        "time_series": {
            "t": ts_t,
            "peak_E": ts_peak_e,
            "core4_fraction": ts_core4_frac,
            "rel_energy_drift": ts_energy_drift,
            "max_constraint_error": ts_max_c_err,
        },
        "snapshots": snapshots,
    }


# ---------------------------------------------------------------------------
# Experiment B: Constrained Non-Oscillating Kink (C_circle ON)
# ---------------------------------------------------------------------------
def run_exp_b() -> Dict:
    p1 = [-math.tanh(MU * x) for x in XS]
    p2 = [1.0 / math.cosh(MU * x) for x in XS]
    v1 = [0.0] * N_X
    v2 = [0.0] * N_X
    f1 = [0.0] * N_X
    f2 = [0.0] * N_X
    p1_0 = p1[:]
    p2_0 = p2[:]

    compute_free_force(p1, p2, f1, f2)
    e0_dens, e0_tot = compute_energy_density(p1, p2, v1, v2)
    peak_e0 = max(e0_dens)
    lam0_exact = compute_exact_lambda(p1, p2, v1, v2, f1, f2)
    lam_analytic = [M1_SQ + 2.0 * MU * MU / (math.cosh(MU * x) ** 2) for x in XS]

    m_kink_exact = 2.0 * MU  # 2.0000
    mass_rel_err = abs(e0_tot - m_kink_exact) / m_kink_exact

    t_end = 20.0
    n_steps = int(round(t_end / DT))
    sample_every = 25  # 41 samples
    snapshot_steps = {0: "t0", n_steps // 2: "t10", n_steps: "t20"}

    lam_pos = [0.0] * N_X
    lam_vel = [0.0] * N_X

    ts_t: List[float] = []
    ts_peak_e: List[float] = []
    ts_core4_frac: List[float] = []
    ts_energy_drift: List[float] = []
    ts_max_c_err: List[float] = []
    ts_profile_drift: List[float] = []
    ts_lam_peak: List[float] = []
    snapshots: Dict[str, Dict] = {}

    def record(step: int, lam_vec: List[float]) -> None:
        t = step * DT
        ed, et = compute_energy_density(p1, p2, v1, v2)
        pk = max(ed)
        cf = core_energy(ed, 4.0) / e0_tot
        ce = max_constraint_error(p1, p2)
        pdrift = max(max_abs_diff(p1, p1_0), max_abs_diff(p2, p2_0))
        ts_t.append(round(t, 4))
        ts_peak_e.append(round(pk, 8))
        ts_core4_frac.append(round(cf, 8))
        ts_energy_drift.append(abs(et - e0_tot) / e0_tot)
        ts_max_c_err.append(ce)
        ts_profile_drift.append(round(pdrift, 8))
        ts_lam_peak.append(round(max(lam_vec), 8))
        if step in snapshot_steps:
            snapshots[snapshot_steps[step]] = {
                "t": round(t, 4),
                "psi1": downsample(p1, 8),
                "psi2": downsample(p2, 8),
                "energy_density": downsample(ed, 8),
                "lambda": downsample(lam_vec, 8),
            }

    record(0, lam0_exact)

    global_max_c_err = max_constraint_error(p1, p2)
    global_max_v_err = 0.0
    max_energy_drift = 0.0
    max_lam_rattle_vs_analytic = 0.0

    for step in range(1, n_steps + 1):
        cerr, verr = step_rattle_s1(p1, p2, v1, v2, f1, f2, DT, lam_pos, lam_vel)
        if cerr > global_max_c_err:
            global_max_c_err = cerr
        if verr > global_max_v_err:
            global_max_v_err = verr
        if step == 1:
            lam_sym = [0.5 * (lam_pos[j] + lam_vel[j]) for j in range(N_X)]
            max_lam_rattle_vs_analytic = max_abs_diff(lam_sym, lam_analytic)
        if step % sample_every == 0 or step in snapshot_steps:
            lam_ex = compute_exact_lambda(p1, p2, v1, v2, f1, f2)
            record(step, lam_ex)
            if ts_energy_drift[-1] > max_energy_drift:
                max_energy_drift = ts_energy_drift[-1]

    ed_end, et_end = compute_energy_density(p1, p2, v1, v2)
    lam_end = compute_exact_lambda(p1, p2, v1, v2, f1, f2)
    final_profile_drift = max(max_abs_diff(p1, p1_0), max_abs_diff(p2, p2_0))
    l2_profile_drift = math.sqrt(l2_diff(p1, p1_0) ** 2 + l2_diff(p2, p2_0) ** 2)
    lam_err_t0 = max_abs_diff(lam0_exact, lam_analytic)
    lam_err_end = max_abs_diff(lam_end, lam_analytic)

    ok_c = global_max_c_err < 1e-12
    ok_m = mass_rel_err < 0.003
    ok_d = final_profile_drift < 2e-3

    assert ok_c, f"Exp B failed: max constraint err {global_max_c_err:.3e} >= 1e-12"
    assert ok_m, f"Exp B failed: kink mass rel err {mass_rel_err:.5f} >= 0.003"
    assert ok_d, f"Exp B failed: max profile drift {final_profile_drift:.5e} >= 2e-3"

    return {
        "name": "Exp B: Constrained Non-Oscillating Kink (C_circle ON)",
        "constraint_enabled": True,
        "t_end": t_end,
        "n_steps": n_steps,
        "metrics": {
            "analytic_kink_mass": m_kink_exact,
            "numerical_kink_mass_t0": round(e0_tot, 8),
            "numerical_kink_mass_t20": round(et_end, 8),
            "mass_relative_error": round(mass_rel_err, 8),
            "max_relative_energy_drift": max_energy_drift,
            "max_constraint_error": global_max_c_err,
            "max_velocity_orthogonality_error": global_max_v_err,
            "final_max_profile_drift": round(final_profile_drift, 8),
            "final_l2_profile_drift": round(l2_profile_drift, 8),
            "initial_peak_energy_density": round(peak_e0, 8),
            "final_peak_energy_density": round(max(ed_end), 8),
            "final_core4_fraction": round(core_energy(ed_end, 4.0) / et_end, 8),
            "lambda_center_t0": round(lam0_exact[N_X // 2], 8),
            "lambda_center_analytic": round(lam_analytic[N_X // 2], 8),
            "lambda_vacuum_boundary": round(lam0_exact[0], 8),
            "lambda_max_err_vs_analytic_t0": round(lam_err_t0, 8),
            "lambda_max_err_vs_analytic_t20": round(lam_err_end, 8),
            "lambda_rattle_step1_max_err_vs_analytic": round(max_lam_rattle_vs_analytic, 8),
        },
        "assertions": {
            "max_constraint_err_lt_1e-12": bool(ok_c),
            "kink_mass_err_lt_0.3pct": bool(ok_m),
            "max_profile_drift_lt_2e-3": bool(ok_d),
        },
        "analytic_profiles": {
            "lambda_kink_analytic": downsample(lam_analytic, 8),
        },
        "time_series": {
            "t": ts_t,
            "peak_E": ts_peak_e,
            "core4_fraction": ts_core4_frac,
            "rel_energy_drift": ts_energy_drift,
            "max_constraint_error": ts_max_c_err,
            "max_profile_drift": ts_profile_drift,
            "lambda_peak": ts_lam_peak,
        },
        "snapshots": snapshots,
    }


# ---------------------------------------------------------------------------
# Experiment C: Perturbation Stability Along S^1 (§6)
# ---------------------------------------------------------------------------
def run_exp_c() -> Dict:
    # Unperturbed kink reference
    k1 = [-math.tanh(MU * x) for x in XS]
    k2 = [1.0 / math.cosh(MU * x) for x in XS]
    vk = [0.0] * N_X
    e_kink_dens, e_kink_tot = compute_energy_density(k1, k2, vk, vk)
    e_kink_core4 = core_energy(e_kink_dens, 4.0)

    # Perturbed initial condition along S^1: phi = 2*theta, dphi = 0.25 => dtheta = 0.125
    dtheta_amp = 0.125
    p1 = []
    p2 = []
    for x in XS:
        theta0 = 2.0 * math.atan(math.exp(MU * x))
        dtheta = dtheta_amp * math.exp(-(x * x) / 9.0) * math.sin(2.5 * x)
        th = theta0 + dtheta
        p1.append(math.cos(th))
        p2.append(math.sin(th))
    v1 = [0.0] * N_X
    v2 = [0.0] * N_X
    f1 = [0.0] * N_X
    f2 = [0.0] * N_X

    compute_free_force(p1, p2, f1, f2)
    e0_dens, e0_tot = compute_energy_density(p1, p2, v1, v2)
    e0_core4 = core_energy(e0_dens, 4.0)
    excess0_total = e0_tot - e_kink_tot
    excess0_core4 = e0_core4 - e_kink_core4

    t_end = 25.0
    n_steps = int(round(t_end / DT))
    sample_every = 25  # 51 samples
    snapshot_steps = {0: "t0", n_steps // 5: "t5", (3 * n_steps) // 5: "t15", n_steps: "t25"}

    ts_t: List[float] = []
    ts_peak_e: List[float] = []
    ts_core4_frac: List[float] = []
    ts_core4_excess_frac: List[float] = []
    ts_outer_rad_e: List[float] = []
    ts_dist_to_kink_l2: List[float] = []
    ts_energy_drift: List[float] = []
    ts_max_c_err: List[float] = []
    snapshots: Dict[str, Dict] = {}

    def record(step: int) -> None:
        t = step * DT
        ed, et = compute_energy_density(p1, p2, v1, v2)
        ec4 = core_energy(ed, 4.0)
        cf = ec4 / e0_tot
        exc_core = ec4 - e_kink_core4
        exc_frac = exc_core / excess0_core4 if excess0_core4 > 0 else 0.0
        outer_e = et - ec4
        dist_kink = math.sqrt(l2_diff(p1, k1) ** 2 + l2_diff(p2, k2) ** 2)
        ce = max_constraint_error(p1, p2)

        ts_t.append(round(t, 4))
        ts_peak_e.append(round(max(ed), 6))
        ts_core4_frac.append(round(cf, 6))
        ts_core4_excess_frac.append(round(exc_frac, 6))
        ts_outer_rad_e.append(round(outer_e, 6))
        ts_dist_to_kink_l2.append(round(dist_kink, 6))
        ts_energy_drift.append(abs(et - e0_tot) / e0_tot)
        ts_max_c_err.append(ce)
        if step in snapshot_steps:
            lam = compute_exact_lambda(p1, p2, v1, v2, f1, f2)
            snapshots[snapshot_steps[step]] = {
                "t": round(t, 4),
                "psi1": downsample(p1, 6),
                "psi2": downsample(p2, 6),
                "energy_density": downsample(ed, 6),
                "lambda": downsample(lam, 6),
            }

    record(0)
    global_max_c_err = max_constraint_error(p1, p2)
    min_core4_frac = e0_core4 / e0_tot
    max_energy_drift = 0.0

    for step in range(1, n_steps + 1):
        cerr, _ = step_rattle_s1(p1, p2, v1, v2, f1, f2, DT)
        if cerr > global_max_c_err:
            global_max_c_err = cerr
        if step % sample_every == 0 or step in snapshot_steps:
            record(step)
            if ts_core4_frac[-1] < min_core4_frac:
                min_core4_frac = ts_core4_frac[-1]
            if ts_energy_drift[-1] > max_energy_drift:
                max_energy_drift = ts_energy_drift[-1]

    ed_end, et_end = compute_energy_density(p1, p2, v1, v2)
    ec4_end = core_energy(ed_end, 4.0)
    final_core4_frac = ec4_end / et_end
    min_excess_frac = min(ts_core4_excess_frac)
    final_excess_frac = (ec4_end - e_kink_core4) / excess0_core4
    final_dist_to_kink_l2 = math.sqrt(l2_diff(p1, k1) ** 2 + l2_diff(p2, k2) ** 2)
    dist0_to_kink_l2 = ts_dist_to_kink_l2[0]

    # Note: because the odd perturbation sin(2.5x) can excite internal/radiation modes,
    # check retention of total core energy AND measure decay of excess perturbation energy.
    # Also compute core energy ratio relative to unperturbed kink core energy.
    ok_core = min_core4_frac > 0.92
    ok_c = global_max_c_err < 1e-12
    assert ok_core, f"Exp C failed: min core4 energy fraction {min_core4_frac:.5f} <= 0.92"
    assert ok_c, f"Exp C failed: max constraint err {global_max_c_err:.3e} >= 1e-12"

    return {
        "name": "Exp C: Perturbation Stability Along S^1 (§6)",
        "constraint_enabled": True,
        "perturbation": "dtheta = 0.125 * exp(-x^2/9) * sin(2.5*x)  (equiv. dphi = 0.25)",
        "t_end": t_end,
        "n_steps": n_steps,
        "metrics": {
            "unperturbed_kink_energy": round(e_kink_tot, 8),
            "unperturbed_kink_core4_energy": round(e_kink_core4, 8),
            "initial_total_energy": round(e0_tot, 8),
            "initial_excess_perturbation_energy": round(excess0_total, 8),
            "initial_core4_excess_energy": round(excess0_core4, 8),
            "initial_core4_fraction": round(e0_core4 / e0_tot, 6),
            "min_core4_fraction": round(min_core4_frac, 6),
            "final_core4_fraction": round(final_core4_frac, 6),
            "final_core4_excess_energy": round(ec4_end - e_kink_core4, 6),
            "min_core4_excess_fraction": round(min_excess_frac, 6),
            "final_core4_excess_fraction": round(final_excess_frac, 6),
            "radiated_excess_fraction": round(1.0 - final_excess_frac, 6),
            "initial_l2_distance_to_kink": round(dist0_to_kink_l2, 6),
            "final_l2_distance_to_kink": round(final_dist_to_kink_l2, 6),
            "max_relative_energy_drift": max_energy_drift,
            "max_constraint_error": global_max_c_err,
        },
        "assertions": {
            "core4_retention_gt_92pct": bool(ok_core),
            "max_constraint_err_lt_1e-12": bool(ok_c),
        },
        "time_series": {
            "t": ts_t,
            "peak_E": ts_peak_e,
            "core4_fraction": ts_core4_frac,
            "core4_excess_fraction": ts_core4_excess_frac,
            "outer_radiation_energy": ts_outer_rad_e,
            "l2_distance_to_kink": ts_dist_to_kink_l2,
            "rel_energy_drift": ts_energy_drift,
            "max_constraint_error": ts_max_c_err,
        },
        "snapshots": snapshots,
    }


# ---------------------------------------------------------------------------
# Experiment D: Self-Localizing Oscillating Breather in Trivial Vacuum (H2)
# ---------------------------------------------------------------------------
def breather_exact_psi(x: float, t: float, omega: float, eta: float) -> Tuple[float, float]:
    ratio = eta / (omega / MU)
    arg = ratio * math.cos(omega * t) / math.cosh(eta * MU * x)
    theta = 2.0 * math.atan(arg)
    return math.cos(theta), math.sin(theta)


def run_exp_d() -> Dict:
    omega = 0.6
    eta = math.sqrt(1.0 - (omega / MU) ** 2)  # 0.8
    t_b = 2.0 * math.pi / omega  # ~10.4719755
    m_b_exact = 4.0 * MU * eta  # 3.2000

    p1 = []
    p2 = []
    for x in XS:
        c, s = breather_exact_psi(x, 0.0, omega, eta)
        p1.append(c)
        p2.append(s)
    v1 = [0.0] * N_X
    v2 = [0.0] * N_X
    f1 = [0.0] * N_X
    f2 = [0.0] * N_X
    p1_0 = p1[:]
    p2_0 = p2[:]

    compute_free_force(p1, p2, f1, f2)
    e0_dens, e0_tot = compute_energy_density(p1, p2, v1, v2)
    mass_rel_err = abs(e0_tot - m_b_exact) / m_b_exact

    # Boundary vacuum verification (both ends in (+1, 0))
    vac_err_left = math.hypot(p1[0] - 1.0, p2[0])
    vac_err_right = math.hypot(p1[-1] - 1.0, p2[-1])

    # Choose exact integer steps to hit 3*T_B (and near-exact T_B, 2*T_B)
    t_target = 3.0 * t_b
    n_steps = int(round(t_target / DT))
    t_end = n_steps * DT
    period_steps = {
        int(round(t_b / DT)): 1,
        int(round(2.0 * t_b / DT)): 2,
        n_steps: 3,
    }
    # Key snapshots across first cycle + final cycle: t=0, T_B/4, T_B/2, T_B, 3*T_B
    snapshot_steps = {
        0: "t0",
        int(round(0.25 * t_b / DT)): "t_quarter",
        int(round(0.5 * t_b / DT)): "t_half",
        int(round(t_b / DT)): "t_1T",
        n_steps: "t_3T",
    }
    sample_every = 26  # ~61 samples

    ts_t: List[float] = []
    ts_peak_e: List[float] = []
    ts_core5_frac: List[float] = []
    ts_psi2_center: List[float] = []
    ts_psi1_center: List[float] = []
    ts_energy_drift: List[float] = []
    ts_max_c_err: List[float] = []
    ts_dist_to_t0: List[float] = []
    snapshots: Dict[str, Dict] = {}
    recurrence_records: List[Dict] = []

    mid = N_X // 2

    def record(step: int) -> None:
        t = step * DT
        ed, et = compute_energy_density(p1, p2, v1, v2)
        cf5 = core_energy(ed, 5.0) / e0_tot
        ce = max_constraint_error(p1, p2)
        d0 = max(max_abs_diff(p1, p1_0), max_abs_diff(p2, p2_0))
        ts_t.append(round(t, 4))
        ts_peak_e.append(round(max(ed), 6))
        ts_core5_frac.append(round(cf5, 8))
        ts_psi1_center.append(round(p1[mid], 6))
        ts_psi2_center.append(round(p2[mid], 6))
        ts_energy_drift.append(abs(et - e0_tot) / e0_tot)
        ts_max_c_err.append(ce)
        ts_dist_to_t0.append(round(d0, 6))
        if step in snapshot_steps:
            lam = compute_exact_lambda(p1, p2, v1, v2, f1, f2)
            snapshots[snapshot_steps[step]] = {
                "t": round(t, 4),
                "psi1": downsample(p1, 6),
                "psi2": downsample(p2, 6),
                "energy_density": downsample(ed, 6),
                "lambda": downsample(lam, 6),
            }

    record(0)
    global_max_c_err = max_constraint_error(p1, p2)
    min_core5_frac = core_energy(e0_dens, 5.0) / e0_tot
    max_energy_drift = 0.0

    for step in range(1, n_steps + 1):
        cerr, _ = step_rattle_s1(p1, p2, v1, v2, f1, f2, DT)
        if cerr > global_max_c_err:
            global_max_c_err = cerr

        if step in period_steps:
            k = period_steps[step]
            t = step * DT
            # Compare against initial state Ψ(x, 0) AND exact analytic Ψ_exact(x, t)
            ex1 = [breather_exact_psi(x, t, omega, eta)[0] for x in XS]
            ex2 = [breather_exact_psi(x, t, omega, eta)[1] for x in XS]
            err_vs_t0_max = max(max_abs_diff(p1, p1_0), max_abs_diff(p2, p2_0))
            err_vs_t0_l2 = math.sqrt(l2_diff(p1, p1_0) ** 2 + l2_diff(p2, p2_0) ** 2)
            err_vs_exact_max = max(max_abs_diff(p1, ex1), max_abs_diff(p2, ex2))
            err_vs_exact_l2 = math.sqrt(l2_diff(p1, ex1) ** 2 + l2_diff(p2, ex2) ** 2)
            ed_k, et_k = compute_energy_density(p1, p2, v1, v2)
            recurrence_records.append(
                {
                    "period_index": k,
                    "t": round(t, 4),
                    "t_over_TB": round(t / t_b, 6),
                    "max_waveform_err_vs_t0": round(err_vs_t0_max, 6),
                    "l2_waveform_err_vs_t0": round(err_vs_t0_l2, 6),
                    "max_waveform_err_vs_analytic_t": round(err_vs_exact_max, 6),
                    "l2_waveform_err_vs_analytic_t": round(err_vs_exact_l2, 6),
                    "core5_fraction": round(core_energy(ed_k, 5.0) / et_k, 8),
                }
            )

        if step % sample_every == 0 or step in snapshot_steps:
            record(step)
            if ts_core5_frac[-1] < min_core5_frac:
                min_core5_frac = ts_core5_frac[-1]
            if ts_energy_drift[-1] > max_energy_drift:
                max_energy_drift = ts_energy_drift[-1]

    ed_end, et_end = compute_energy_density(p1, p2, v1, v2)
    final_core5_frac = core_energy(ed_end, 5.0) / et_end

    ok_mass = mass_rel_err < 0.003
    ok_core = min_core5_frac > 0.97
    ok_c = global_max_c_err < 1e-12
    assert ok_mass, f"Exp D failed: breather mass rel err {mass_rel_err:.5f} >= 0.003"
    assert ok_core, f"Exp D failed: min core5 fraction {min_core5_frac:.5f} <= 0.97"
    assert ok_c, f"Exp D failed: max constraint err {global_max_c_err:.3e} >= 1e-12"

    return {
        "name": "Exp D: Self-Localizing Oscillating Breather in Trivial Vacuum (H2)",
        "constraint_enabled": True,
        "parameters": {
            "omega": omega,
            "eta": round(eta, 8),
            "T_B": round(t_b, 8),
            "binding_energy_analytic": round(4.0 * MU * (1.0 - eta), 8),
            "topological_charge": 0,
        },
        "t_end": round(t_end, 6),
        "n_steps": n_steps,
        "metrics": {
            "analytic_breather_mass": round(m_b_exact, 8),
            "numerical_breather_mass_t0": round(e0_tot, 8),
            "numerical_breather_mass_end": round(et_end, 8),
            "mass_relative_error": round(mass_rel_err, 8),
            "boundary_vacuum_err_left": vac_err_left,
            "boundary_vacuum_err_right": vac_err_right,
            "initial_core5_fraction": round(core_energy(e0_dens, 5.0) / e0_tot, 8),
            "min_core5_fraction": round(min_core5_frac, 8),
            "final_core5_fraction": round(final_core5_frac, 8),
            "max_relative_energy_drift": max_energy_drift,
            "max_constraint_error": global_max_c_err,
            "recurrence_at_periods": recurrence_records,
        },
        "assertions": {
            "breather_mass_err_lt_0.3pct": bool(ok_mass),
            "core5_fraction_gt_97pct": bool(ok_core),
            "max_constraint_err_lt_1e-12": bool(ok_c),
        },
        "time_series": {
            "t": ts_t,
            "peak_E": ts_peak_e,
            "core5_fraction": ts_core5_frac,
            "psi1_center": ts_psi1_center,
            "psi2_center": ts_psi2_center,
            "max_dist_to_t0": ts_dist_to_t0,
            "rel_energy_drift": ts_energy_drift,
            "max_constraint_error": ts_max_c_err,
        },
        "snapshots": snapshots,
    }


def main() -> None:
    t_start = time.time()
    print("=== Stage III: Continuum Emergence (2 Free Klein-Gordon Fields + C_circle) ===")
    print(f"m_1 = {M1:.6f}, m_2 = {M2:.6f}, emergent mu = {MU:.6f}")
    print(f"Domain [{X_MIN}, {X_MAX}], N_x = {N_X}, dx = {DX:.4f}, dt = {DT:.4f}")

    exp_a = run_exp_a()
    print(
        f"[Exp A PASS] peak E drop = {exp_a['metrics']['peak_energy_drop_fraction']*100:.2f}%, "
        f"core4(16) = {exp_a['metrics']['final_core4_fraction']*100:.2f}%, "
        f"energy drift = {exp_a['metrics']['max_relative_energy_drift']:.2e}"
    )

    exp_b = run_exp_b()
    print(
        f"[Exp B PASS] M_kink = {exp_b['metrics']['numerical_kink_mass_t0']:.6f} "
        f"(err {exp_b['metrics']['mass_relative_error']*100:.4f}%), "
        f"max drift(20) = {exp_b['metrics']['final_max_profile_drift']:.3e}, "
        f"max |Psi^2-1| = {exp_b['metrics']['max_constraint_error']:.2e}, "
        f"lam(0) = {exp_b['metrics']['lambda_center_t0']:.6f} (analytic {exp_b['metrics']['lambda_center_analytic']:.6f})"
    )

    exp_c = run_exp_c()
    print(
        f"[Exp C PASS] min core4 = {exp_c['metrics']['min_core4_fraction']*100:.2f}%, "
        f"final core4 = {exp_c['metrics']['final_core4_fraction']*100:.2f}%, "
        f"excess core frac: 1.00 -> {exp_c['metrics']['final_core4_excess_fraction']:.4f} "
        f"(radiated {exp_c['metrics']['radiated_excess_fraction']*100:.1f}%), "
        f"max |Psi^2-1| = {exp_c['metrics']['max_constraint_error']:.2e}"
    )

    exp_d = run_exp_d()
    rec_str = ", ".join(
        f"{r['period_index']}T: max_err={r['max_waveform_err_vs_t0']:.4f} (exact={r['max_waveform_err_vs_analytic_t']:.4f})"
        for r in exp_d["metrics"]["recurrence_at_periods"]
    )
    print(
        f"[Exp D PASS] M_B = {exp_d['metrics']['numerical_breather_mass_t0']:.6f} "
        f"(err {exp_d['metrics']['mass_relative_error']*100:.4f}%), "
        f"min core5 = {exp_d['metrics']['min_core5_fraction']*100:.2f}%, "
        f"vac err = {exp_d['metrics']['boundary_vacuum_err_left']:.2e}, "
        f"max |Psi^2-1| = {exp_d['metrics']['max_constraint_error']:.2e}"
    )
    print(f"             Recurrence: {rec_str}")

    all_passed = (
        all(exp_a["assertions"].values())
        and all(exp_b["assertions"].values())
        and all(exp_c["assertions"].values())
        and all(exp_d["assertions"].values())
    )

    elapsed = time.time() - t_start
    result = {
        "stage": "III",
        "title": "Continuum Emergence from Two Free Linear Klein-Gordon Fields + C_circle",
        "elapsed_seconds": round(elapsed, 3),
        "all_assertions_passed": all_passed,
        "parameters": {
            "m1": M1,
            "m2": round(M2, 12),
            "mu_emergent": round(MU, 12),
            "x_min": X_MIN,
            "x_max": X_MAX,
            "N_x": N_X,
            "dx": DX,
            "dt": DT,
            "boundary_conditions": "Neumann (d_x Psi = 0 via ghost points)",
            "integrator": "Symplectic RATTLE on S^1 directly in R^2 (velocity-Verlet when C_circle OFF)",
            "constraint": "C_circle: psi_1(x,t)^2 + psi_2(x,t)^2 = 1",
            "energy_formula": "E_j = 0.5*sum_a[V_{a,j}^2 + (d_x psi_{a,j})^2 + m_a^2 psi_{a,j}^2] - 0.5*m_1^2",
            "effective_mapping": "Psi = (cos theta, sin theta), phi = 2*theta => phi_tt - phi_xx + mu^2 sin(phi) = 0",
            "downsample_x": DS_XS,
        },
        "summary": {
            "exp_a_peak_drop_pct": round(exp_a["metrics"]["peak_energy_drop_fraction"] * 100.0, 2),
            "exp_a_final_core4_pct": round(exp_a["metrics"]["final_core4_fraction"] * 100.0, 2),
            "exp_b_kink_mass": exp_b["metrics"]["numerical_kink_mass_t0"],
            "exp_b_kink_mass_err_pct": round(exp_b["metrics"]["mass_relative_error"] * 100.0, 4),
            "exp_b_max_profile_drift": exp_b["metrics"]["final_max_profile_drift"],
            "exp_b_max_constraint_err": exp_b["metrics"]["max_constraint_error"],
            "exp_b_lambda_center": exp_b["metrics"]["lambda_center_t0"],
            "exp_c_min_core4_pct": round(exp_c["metrics"]["min_core4_fraction"] * 100.0, 2),
            "exp_c_final_core4_pct": round(exp_c["metrics"]["final_core4_fraction"] * 100.0, 2),
            "exp_c_radiated_excess_pct": round(exp_c["metrics"]["radiated_excess_fraction"] * 100.0, 2),
            "exp_d_breather_mass": exp_d["metrics"]["numerical_breather_mass_t0"],
            "exp_d_breather_mass_err_pct": round(exp_d["metrics"]["mass_relative_error"] * 100.0, 4),
            "exp_d_min_core5_pct": round(exp_d["metrics"]["min_core5_fraction"] * 100.0, 2),
            "exp_d_final_core5_pct": round(exp_d["metrics"]["final_core5_fraction"] * 100.0, 2),
            "exp_d_max_constraint_err": exp_d["metrics"]["max_constraint_error"],
            "exp_d_recurrence_3T_max_err": exp_d["metrics"]["recurrence_at_periods"][-1][
                "max_waveform_err_vs_t0"
            ],
        },
        "experiments": {
            "exp_a_linear_dispersion": exp_a,
            "exp_b_static_kink": exp_b,
            "exp_c_perturbation_stability": exp_c,
            "exp_d_breather_recurrence": exp_d,
        },
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"Saved results to {OUTPUT_PATH} ({elapsed:.2f}s). All assertions passed: {all_passed}")


if __name__ == "__main__":
    main()
